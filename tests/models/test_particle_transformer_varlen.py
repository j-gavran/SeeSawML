"""Unit tests of :class:`ParticleTransformer` on packed batches, without MET pair channels.

* `_extract_kinematics` puts the packed particles in a `(B, max_combined)`
  layout following the permutation of the dataloader.
* The pair bias lies on the particles of the stream, the prepended side
  tokens have none.
* Each event of a pack gets the logits it gets alone, as in the
  one-event ONNX export.

The CUDA-gated tests need the varlen Triton kernel, the others also run without CUDA, on the `math` kernel.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import pytest
import torch
from f9columnar.utils.array_utils import torch_compute_varlen_reorder_perm
from lightning.fabric.utilities import move_data_to_device
from omegaconf import OmegaConf
from seesawml.models.attention.attend import PairBias
from seesawml.models.attention.config import AttentionBlockConfig, AttentionEncoderConfig
from seesawml.models.attention.particle_attention.config import (
    METInjectionConfig,
    PairwiseEmbedderConfig,
    ParticleAttentionConfig,
    ParticleFeatureSpec,
    ParticleTransformerConfig,
)
from seesawml.models.attention.particle_attention.particle_transformer import ParticleTransformer
from seesawml.models.attention.pooling import PoolingConfig
from seesawml.models.components.moe import MoEConfig
from seesawml.models.components.stream_fuser import ClassAttentionConfig, StreamFuser, build_model_stream_fuser
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.config import FieldSpec
from seesawml.models.embeddings.embedders import EventEmbedder, ParticleEmbedder
from seesawml.models.model_builder import compile_backbone
from seesawml.models.tasks.base import HeadConfig
from seesawml.models.tasks.classification import ClassificationTask
from seesawml.training.batch import CombinedLayout, ModalityInputs, ModelInputs, SourceBatchView
from seesawml.utils.varlen_ops import varlen_seq_index
from torch._dynamo.backends.distributed import DDPOptimizer

from tests.filler import FillerCollate, batch_sizes
from tests.models.test_pairwise_features import matrix_bias, pair_matrix
from tests.pair_bias import full_table

FIELDS_PER_OBJ = {"jets": "jet", "electrons": "el", "muons": "mu"}

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the varlen Triton kernel requires CUDA")


# ---------------------------------------------------------------------------
# Construction helpers
# ---------------------------------------------------------------------------


def _make_particle_embedder(short: str, dim: int) -> ParticleEmbedder:
    fields = [
        FieldSpec(name=f"{short}_pt", kind="continuous", transform="none"),
        FieldSpec(name=f"{short}_eta", kind="continuous", transform="none"),
        FieldSpec(name=f"{short}_phi", kind="continuous", transform="none"),
        FieldSpec(name=f"{short}_e", kind="continuous", transform="none"),
    ]
    return ParticleEmbedder(fields=fields, dim=dim, modality_name=short)


def _make_specs(only_modalities: list[str] | None = None, kinematics_dtype: str = "float32") -> ParticleAttentionConfig:
    """Build a `ParticleAttentionConfig` with no MET, full or partial participation."""
    if only_modalities is None:
        only_modalities = list(FIELDS_PER_OBJ.keys())
    specs = [
        ParticleFeatureSpec(
            object_name=name,
            pt=f"{short}_pt",
            eta=f"{short}_eta",
            phi=f"{short}_phi",
            energy=f"{short}_e",
            quantities=("delta_r", "kt", "z", "m2"),
        )
        for name, short in FIELDS_PER_OBJ.items()
        if name in only_modalities
    ]
    return ParticleAttentionConfig(specs=specs, kinematics_dtype=kinematics_dtype)


def _make_model(
    *,
    only_modalities: list[str] | None = None,
    kinematics_dtype: str = "float32",
    per_layer_bias: bool = False,
) -> ParticleTransformer:
    """Build a model with a cross pool, whose logits read every encoded particle, and so the pair bias."""
    embedders: dict[str, torch.nn.Module] = {
        name: _make_particle_embedder(short, 32) for name, short in FIELDS_PER_OBJ.items()
    }
    attn_block = AttentionBlockConfig(
        embedding_dim=32,
        heads=2,
        dim_head=16,
        attn_dropout=0.0,
        ff_hidden_mult=2,
        ff_dropout=0.0,
        ff_block_variant="SwiGLU",
        norm_type="RMSNorm",
        qk_norm_type="RMSNorm",
    )
    particle_attention = _make_specs(only_modalities, kinematics_dtype)
    particle_attention.pairwise_embedder = PairwiseEmbedderConfig(per_layer_bias=per_layer_bias)
    model = ParticleTransformer(
        attn_config=AttentionEncoderConfig(block=attn_block, depth=2),
        tasks=ClassificationTask(n_classes=3),
        model_config=ParticleTransformerConfig(particle_attention=particle_attention),
        composer=Composer(embedders=embedders, dim=32, add_cls=False),
        pooling_config=PoolingConfig(kind="cross"),
    )
    return model.eval()


# ---------------------------------------------------------------------------
# Synthetic varlen batch
# ---------------------------------------------------------------------------


def _lengths_to_culens(lengths: list[int]) -> torch.Tensor:
    out = torch.zeros(len(lengths) + 1, dtype=torch.int32)
    out[1:] = torch.tensor(lengths, dtype=torch.int32).cumsum(0)
    return out


def _make_varlen_batch(
    jet_lens: list[int],
    el_lens: list[int],
    mu_lens: list[int],
    seed: int = 0,
    with_events: bool = False,
) -> ModelInputs:
    """Return a packed batch as the dataloader gives it, from the number of objects per event.

    Each modality has the columns `pt`, `eta`, `phi` and `e` of its objects. With `with_events`, the modality
    `events` has one `met` and `metphi` per event.
    """
    torch.manual_seed(seed)
    B = len(jet_lens)
    assert len(el_lens) == B and len(mu_lens) == B

    lens = {"jets": jet_lens, "electrons": el_lens, "muons": mu_lens}
    modalities: dict[str, ModalityInputs] = {}
    for name, short in FIELDS_PER_OBJ.items():
        T = sum(lens[name])
        pt = torch.rand(T) * 100.0 + 1.0
        eta = torch.randn(T) * 2.0
        phi = torch.rand(T) * 2.0 * math.pi - math.pi
        energy = pt * torch.cosh(eta)

        columns = {f"{short}_pt": pt, f"{short}_eta": eta, f"{short}_phi": phi, f"{short}_e": energy}
        modalities[name] = ModalityInputs(columns, _lengths_to_culens(lens[name]))

    if with_events:
        met = torch.rand(B) * 100.0
        modalities["events"] = ModalityInputs({"met": met, "metphi": torch.rand(B) * 2.0 * math.pi - math.pi})

    return ModelInputs(modalities, combined_layout(modalities))


def combined_layout(modalities: dict[str, ModalityInputs]) -> CombinedLayout:
    """Return the layout that `combine_varlen_objects` gives for the packed modalities, in their order."""
    culens = [modality.cu_seqlens for modality in modalities.values() if modality.cu_seqlens is not None]

    # the routine of the dataloader
    perm, cu_seqlens = torch_compute_varlen_reorder_perm(culens)
    lens = cu_seqlens.diff()

    return CombinedLayout(
        perm=perm,
        cu_seqlens=cu_seqlens,
        max_seqlen=int(lens.max()) if len(lens) > 0 else 0,
        num_pairs=int((lens * (lens + 1) // 2).sum()),
    )


def _event_batch(batch: ModelInputs, b: int) -> ModelInputs:
    """Cut event `b` out of a batch, as a batch of one event with its own layout."""
    modalities: dict[str, ModalityInputs] = {}
    for name, modality in batch.modalities.items():
        start, stop = b, b + 1
        culens = None
        if modality.cu_seqlens is not None:
            start, stop = modality.cu_seqlens[b : b + 2].tolist()
            culens = _lengths_to_culens([stop - start])

        columns = {key: column[start:stop] for key, column in modality.columns.items()}
        modalities[name] = ModalityInputs(columns, culens)

    return ModelInputs(modalities, combined_layout(modalities))


def _expected_compact_kin(
    batch: ModelInputs,
    jet_lens: list[int],
    el_lens: list[int],
    mu_lens: list[int],
) -> dict[str, torch.Tensor]:
    """Build the expected `(B, max_combined)` compact kinematics directly
    from the per-modality packed tensors, in `[jets | electrons | muons]`
    modality-major-within-event order that the dataloader perm produces.
    """
    B = len(jet_lens)
    combined_lens = [jet_lens[b] + el_lens[b] + mu_lens[b] for b in range(B)]
    N = max(combined_lens) if combined_lens else 0

    pt = torch.zeros(B, N)
    eta = torch.zeros(B, N)
    phi = torch.zeros(B, N)
    energy = torch.zeros(B, N)
    invalid = torch.ones(B, N, dtype=torch.bool)

    for b in range(B):
        pos = 0
        for name, lens_list in (("jets", jet_lens), ("electrons", el_lens), ("muons", mu_lens)):
            short = FIELDS_PER_OBJ[name]
            modality = batch.modalities[name]
            assert modality.cu_seqlens is not None
            start = int(modality.cu_seqlens[b].item())
            n = lens_list[b]
            if n == 0:
                continue
            pt[b, pos : pos + n] = modality.columns[f"{short}_pt"][start : start + n]
            eta[b, pos : pos + n] = modality.columns[f"{short}_eta"][start : start + n]
            phi[b, pos : pos + n] = modality.columns[f"{short}_phi"][start : start + n]
            energy[b, pos : pos + n] = modality.columns[f"{short}_e"][start : start + n]
            invalid[b, pos : pos + n] = False
            pos += n

    return {"pt": pt, "eta": eta, "phi": phi, "energy": energy, "invalid": invalid}


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


def test_varlen_extract_kinematics_matches_compact_layout() -> None:
    """Varlen kinematics densify into the `(B, max_combined)` per-event-compact
    layout that the dataloader perm produces - modality-major within event.
    """
    jet_lens = [3, 1, 4, 2]
    el_lens = [1, 2, 0, 1]
    mu_lens = [0, 1, 2, 2]

    model = _make_model()
    batch = _make_varlen_batch(jet_lens, el_lens, mu_lens, seed=7)

    kin = model._extract_kinematics([batch])

    expected = _expected_compact_kin(batch, jet_lens, el_lens, mu_lens)
    B = len(jet_lens)
    N = max(jl + el + ml for jl, el, ml in zip(jet_lens, el_lens, mu_lens))

    assert kin.pt.shape == (B, N)
    assert kin.invalid.dtype == torch.bool
    assert kin.modality_ids.shape == (B, N)
    assert kin.modality_ids.dtype == torch.long
    assert kin.lens.tolist() == [4, 4, 6, 5]
    assert [len(index) for index in kin.pairs] == [10 + 10 + 21 + 15] * 3

    torch.testing.assert_close(kin.pt, expected["pt"])
    torch.testing.assert_close(kin.eta, expected["eta"])
    torch.testing.assert_close(kin.phi, expected["phi"])
    torch.testing.assert_close(kin.energy, expected["energy"])
    assert torch.equal(kin.invalid, expected["invalid"])


@pytest.mark.parametrize("only_modalities", [None, ["jets", "electrons"]])
def test_varlen_extract_kinematics_in_float64(only_modalities: list[str] | None) -> None:
    """With `kinematics_dtype: float64` the layout holds the kinematics in float64."""
    jet_lens = [3, 1, 4, 2]
    el_lens = [1, 2, 0, 1]
    mu_lens = [0, 1, 2, 2]

    model = _make_model(only_modalities=only_modalities, kinematics_dtype="float64")
    batch = _make_varlen_batch(jet_lens, el_lens, mu_lens, seed=7)

    kin = model._extract_kinematics([batch])

    assert kin.pt.dtype == torch.float64
    assert kin.energy.dtype == torch.float64

    # the kinematics of the participating modalities are the float32 columns, exact in float64
    expected = _expected_compact_kin(batch, jet_lens, el_lens, mu_lens)
    valid = ~kin.invalid
    torch.testing.assert_close(kin.pt[valid], expected["pt"][valid].double())
    torch.testing.assert_close(kin.energy[valid], expected["energy"][valid].double())


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("column", ["jet_pt", "jet_eta", "jet_phi", "jet_e"])
def test_an_object_with_invalid_kinematics_has_no_pair_features(column: str, value: float) -> None:
    model = _make_model()
    batch = _make_varlen_batch(jet_lens=[3, 2], el_lens=[1, 0], mu_lens=[0, 2], seed=5)
    expected = model(batch)["classification"]

    batch.modalities["jets"].columns[column][0] = value
    logits = model(batch)["classification"]

    assert model._extract_kinematics([batch]).invalid.tolist() == [[True, False, False, False], [False] * 4]
    assert torch.isfinite(logits).all()
    torch.testing.assert_close(logits[1], expected[1])


# ---------------------------------------------------------------------------
# Pairwise bias (CPU-safe)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_pre", [0, 1])
def test_varlen_pairwise_bias_is_the_one_of_the_matrix(n_pre: int) -> None:
    """The pair bias of the encoder equals the one from the matrix of all pairs of the padded events, shifted by
    the `n_pre` tokens in front of the particles, with zeros outside.
    """
    jet_lens = [3, 1, 4, 2]
    el_lens = [1, 2, 0, 1]
    mu_lens = [0, 1, 2, 2]

    model = _make_class_attention_model(prepend_events=True) if n_pre else _make_model()
    batch = _make_varlen_batch(jet_lens, el_lens, mu_lens, seed=3, with_events=n_pre > 0)

    with torch.no_grad():
        inputs = model.eval()._encoder_inputs([batch])

    kin, packed = inputs.kin, inputs.bias
    assert kin is not None and isinstance(packed, PairBias)
    lens = [n_pre + j + e + m for j, e, m in zip(jet_lens, el_lens, mu_lens)]
    bias = full_table(packed, lens)
    assert bias.shape == (len(lens), model.pairwise_embedder.output_dim, max(lens), max(lens))

    # `n_pre` columns / rows at the front are prepended-token slots - nothing lands in them
    if n_pre > 0:
        assert torch.all(bias[:, :, :n_pre, :] == 0.0)
        assert torch.all(bias[:, :, :, :n_pre] == 0.0)

    # The block behind them should equal the raw bias on every pair of two real
    # particles. Padded pairs are skipped by the embedder and stay at zero, where
    # `matrix_bias` instead leaves the feed-forward stack's bias applied to zeroed
    # features.
    pair_raw, pair_mask = pair_matrix(model.pairwise_calculator, kin.pt, kin.eta, kin.phi, kin.energy, kin.invalid)
    per_token = model._quantity_modality_mask[kin.modality_ids]  # (B, N, C)
    gate = per_token.unsqueeze(2) | per_token.unsqueeze(1)
    (expected_core,) = matrix_bias(model.pairwise_embedder, pair_raw * gate.to(pair_raw.dtype), channel_gate=gate)

    core = bias[:, :, n_pre:, n_pre:]
    valid = (~pair_mask).unsqueeze(1)  # (B, 1, N, N)

    torch.testing.assert_close(core * valid, expected_core * valid)
    assert torch.all(core[valid.expand_as(core).logical_not()] == 0.0)


@pytest.mark.parametrize("with_events", [True, False])
def test_the_pair_bias_lies_on_the_particles_of_the_stream(with_events: bool) -> None:
    """The batch of a source without `events` has no token in front of its particles."""
    model = _make_class_attention_model(prepend_events=True).eval()
    batch = _make_varlen_batch([3, 1, 4], [1, 2, 0], [0, 1, 2], seed=3, with_events=with_events)

    seen: dict[str, Any] = {}
    model.main_encoder.register_forward_pre_hook(
        lambda _, args, kwargs: seen.update(stream=args[0], bias=kwargs["bias"]), with_kwargs=True
    )
    with torch.no_grad():
        model(batch)

    # every particle has at least the pair with itself, the event token has none
    stream = seen["stream"]
    bias = full_table(seen["bias"], stream.cu_seqlens.diff().tolist())
    event, position = varlen_seq_index(stream.cu_seqlens, stream.tokens.shape[0])
    is_particle = stream.modality_ids != model.composer.modality_registry["events"]
    assert torch.equal(bias[event, 0, position, position] != 0.0, is_particle)
    assert int((~is_particle).sum()) == (3 if with_events else 0)


# ---------------------------------------------------------------------------
# Partial participation now supported on varlen (was previously rejected
# at __init__ - this test enshrines the new behavior).
# ---------------------------------------------------------------------------


def test_varlen_partial_participation_constructs_and_runs_extract() -> None:
    """Partial participation: the kinematics extractor walks *all* combined
    modalities of the combined layout, zero-fills the positions of the
    non-participating ones, and marks them invalid so they contribute zero
    to the pairwise bias.
    """
    model = _make_model(only_modalities=["jets"])
    assert [s.object_name for s in model._particle_attention_specs] == ["jets"]

    batch = _make_varlen_batch(jet_lens=[3, 4], el_lens=[1, 0], mu_lens=[0, 2], seed=99)
    kin = model._extract_kinematics([batch])

    # Every non-invalid position must be a jet (modality_index["jets"] == 0).
    jet_idx = model._modality_index["jets"]
    valid_mask = ~kin.invalid
    valid_modalities = kin.modality_ids[valid_mask]
    assert (valid_modalities == jet_idx).all(), "non-jet positions leaked into the kinematics with valid=True"

    # Each event has the expected number of valid jet positions.
    n_valid_per_event = valid_mask.sum(dim=1)
    assert torch.equal(n_valid_per_event, torch.tensor([3, 4]))


def test_varlen_partial_participation_zeroes_nonparticipating_pairs() -> None:
    """Pairs that touch a non-participating modality carry no bias.

    The pair enumeration walks every token of the pack, so tokens of a modality
    without a `particle_attention` spec do reach the embedder and have to be
    zeroed there. The feed-forward stack maps a zeroed feature row to its own
    bias rather than to zero, and those tokens are real in the pack so attention
    never masks them - dropping that zeroing would leak a constant into the
    attention logits of every pair that touches an electron or a muon.
    """
    model = _make_model(only_modalities=["jets"])
    assert model.particle_attention is not None
    batch = _make_varlen_batch(jet_lens=[3, 1, 4, 2], el_lens=[1, 2, 0, 1], mu_lens=[0, 1, 2, 2], seed=3)

    with torch.no_grad():
        inputs = model._encoder_inputs([batch])

    kin, bias = inputs.kin, inputs.bias
    assert kin is not None and isinstance(bias, PairBias)
    batch_idx, row_idx, col_idx = kin.pairs
    pair_invalid = kin.invalid[batch_idx, row_idx] | kin.invalid[batch_idx, col_idx]  # (P,)
    assert torch.equal((bias.rows == 0.0).all(dim=1), pair_invalid)

    # the fixture has to exercise the case, otherwise the assertion above is vacuous
    assert pair_invalid.any() and not pair_invalid.all()

    # a zeroed feature row does not come out of the stack as zero, so the zeros above
    # can only come from the mask, not from the features
    with torch.no_grad():
        embedded_zero = model.pairwise_embedder.head_projs[0](
            model.pairwise_embedder.shared_lin(torch.zeros(1, model.particle_attention.feature_dim))
        )
    assert embedded_zero.abs().max() > 0.0


# ---------------------------------------------------------------------------
# Whole model
# ---------------------------------------------------------------------------


def _make_class_attention_model(
    dim: int = 32,
    heads: int = 2,
    dim_head: int = 16,
    class_attention: ClassAttentionConfig | None = None,
    prepend_events: bool = False,
    met_injection: bool = False,
    moe_config: MoEConfig | None = None,
    embedding_residual: bool = False,
    gradient_checkpointing: bool = False,
    kinematics_dtype: str = "float32",
) -> ParticleTransformer:
    """CLS-token variant: a class-attention tail reads the encoder output into the CLS token.

    `class_attention` replaces the default tail settings. With `prepend_events`, an `events` token
    of `met` and `metphi` is prepended to the particles, as the analysis models do. With
    `met_injection`, each particle token also gets the embedding of its MET features. `moe_config`
    gives the layers it lists one FFN per modality. With `embedding_residual`, the head also reads
    the mean of the embedding tokens of the event.
    """
    embedders: dict[str, torch.nn.Module] = {
        name: _make_particle_embedder(short, dim) for name, short in FIELDS_PER_OBJ.items()
    }
    if prepend_events:
        events_fields = [
            FieldSpec(name="met", kind="continuous", transform="none"),
            FieldSpec(name="metphi", kind="continuous", transform="none"),
        ]
        embedders["events"] = EventEmbedder(fields=events_fields, dim=dim, n_tokens=1, modality_name="events")
    composer = Composer(
        embedders=embedders,
        dim=dim,
        add_cls=True,
        n_registers=0,
    )
    attn_block = AttentionBlockConfig(
        embedding_dim=dim,
        heads=heads,
        dim_head=dim_head,
        attn_dropout=0.0,
        ff_hidden_mult=2,
        ff_dropout=0.0,
        ff_block_variant="SwiGLU",
        norm_type="RMSNorm",
        qk_norm_type="RMSNorm",
    )
    if class_attention is None:
        class_attention = ClassAttentionConfig(
            heads=heads,
            dim_head=dim_head,
            attn_dropout=0.0,
            ff_dropout=0.0,
            qk_norm_type="RMSNorm",
        )
    stream_fuser = StreamFuser(
        dim=dim,
        pre_backbone_groups=("events",) if prepend_events else (),
        class_attn_groups=["cls"],
        class_attn_depths=2,
        class_attention=class_attention,
    )
    particle_attention = _make_specs(kinematics_dtype=kinematics_dtype)
    if met_injection:
        particle_attention.met_injection = METInjectionConfig(
            event_modality="events", pt="met", phi="metphi", quantities=("cos_dphi", "ln_m_t"), mode="add"
        )

    return ParticleTransformer(
        attn_config=AttentionEncoderConfig(block=attn_block, depth=2, gradient_checkpointing=gradient_checkpointing),
        tasks=ClassificationTask(n_classes=3, head_config=HeadConfig(embedding_residual=embedding_residual)),
        model_config=ParticleTransformerConfig(particle_attention=particle_attention),
        composer=composer,
        stream_fuser=stream_fuser,
        moe_config=moe_config,
        pooling_config=PoolingConfig(kind="class"),
    )


@pytest.mark.parametrize(
    "make_model",
    [
        _make_model,
        partial(_make_model, only_modalities=["jets"]),
        _make_class_attention_model,
        partial(_make_class_attention_model, prepend_events=True),
        partial(_make_class_attention_model, prepend_events=True, met_injection=True),
        partial(_make_class_attention_model, prepend_events=True, moe_config=MoEConfig(layers=[0, 1])),
    ],
    ids=[
        "cross-pool",
        "partial-participation",
        "class-attention",
        "prepended-events",
        "met-injection",
        "modality-moe",
    ],
)
def test_a_batch_gives_each_event_the_logits_it_gets_alone(make_model: Callable[[], ParticleTransformer]) -> None:
    """Each event of a pack, empty ones included, gets the logits it gets alone, as in the one-event ONNX export."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = make_model().to(device).eval()
    lens = ([3, 1, 0, 2, 4], [1, 0, 0, 1, 2], [0, 2, 0, 1, 1])
    batch = _make_varlen_batch(*lens, seed=13, with_events=True)

    with torch.no_grad():
        logits = model(move_data_to_device(batch, device))
        for b in range(len(lens[0])):
            alone = model(move_data_to_device(_event_batch(batch, b), device))
            for name, task_logits in logits.items():
                torch.testing.assert_close(alone[name], task_logits[b : b + 1], atol=1e-6, rtol=0.0)


@pytest.mark.parametrize(
    "make_model",
    [
        partial(_make_model, only_modalities=["jets"], per_layer_bias=True),
        partial(_make_class_attention_model, embedding_residual=True),
        partial(_make_class_attention_model, prepend_events=True, met_injection=True),
        partial(_make_class_attention_model, prepend_events=True, moe_config=MoEConfig(layers=[0, 1])),
    ],
    ids=["cross-pool", "embedding-residual", "met-injection", "modality-moe"],
)
def test_one_pass_over_all_sources_gives_what_each_gets_alone(make_model: Callable[..., ParticleTransformer]) -> None:
    """The batches of all sources, each with its filler, give the logits and gradients of a pass per source."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    alone, joint = (make_model(kinematics_dtype="float64").to(device).eval() for _ in range(2))
    joint.load_state_dict(alone.state_dict())

    views: list[SourceBatchView] = []
    for seed, lens in enumerate(
        [
            ([3, 1, 0, 2], [1, 0, 0, 1], [0, 2, 0, 1]),
            ([2, 7], [0, 0], [0, 0]),
            ([1, 1, 2], [0, 1, 0], [1, 0, 2]),
        ]
    ):
        batch = _make_varlen_batch(*lens, seed=seed, with_events=True)
        if not any(lens[1]):  # a source without leptons does not have their modalities
            batch = ModelInputs({name: batch.modalities[name] for name in ("jets", "events")})

        y = torch.zeros(len(lens[0]), dtype=torch.long, device=device)
        views.append(SourceBatchView(move_data_to_device(FillerCollate()(batch), device), {"y": y}, seed))

    logits_alone = [alone(view.inputs) for view in views]
    logits_joint = joint.forward_sources(views)
    for outputs in (logits_alone, logits_joint):
        torch.cat([value.square().flatten() for output in outputs for value in output.values()]).sum().backward()

    for got, want in zip(logits_joint, logits_alone, strict=True):
        assert got.keys() == want.keys()
        for name in want:
            torch.testing.assert_close(got[name], want[name], atol=1e-6, rtol=1e-6)

    for (name, p), q in zip(alone.named_parameters(), joint.parameters(), strict=True):
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            torch.testing.assert_close(q.grad, p.grad, atol=1e-5, rtol=1e-5, msg=lambda m: f"{name}: {m}")  # noqa: B023 - called in this iteration


def test_a_source_adds_two_sizes_to_the_pass_over_all_sources() -> None:
    """Its objects and its events, not every modality: PyTorch cannot compile a length that sums more than 20 sizes."""
    views: list[SourceBatchView] = []
    for i in range(3):
        n_events = 3 + 2 * i
        # no two sizes are equal, because PyTorch takes equal ones for the same size
        jets, electrons, muons = ([101 + 10 * (3 * i + k)] + [0] * (n_events - 1) for k in range(3))
        batch = _make_varlen_batch(jets, electrons, muons, seed=i, with_events=True)
        views.append(SourceBatchView(batch, {"y": torch.zeros(n_events, dtype=torch.long)}, i))

    n_sizes: list[int] = []

    def count_sizes(graph: torch.fx.GraphModule, inputs: list[torch.Tensor]) -> torch.fx.GraphModule:
        for node in graph.graph.nodes:
            value = node.meta.get("example_value")
            if isinstance(value, torch.Tensor):
                shape: tuple[Any, ...] = value.shape
                n_sizes.extend(len(size.node.expr.free_symbols) for size in shape if not isinstance(size, int))

        return graph

    model = _make_class_attention_model(prepend_events=True).eval()
    torch.compile(model.forward_sources, backend=count_sizes, fullgraph=True, dynamic=True)(views)
    assert 0 < max(n_sizes) <= 2 * len(views)


class _DoubledTransformer(ParticleTransformer):
    """A model with a `forward` of its own, as a plugin can have."""

    def forward(self, batch: ModelInputs) -> dict[str, torch.Tensor]:
        pooled = self._pool_cross(self.encode(batch))[:, 0]
        return {name: 2.0 * self._apply_head(name, head, pooled) for name, head in self.heads.items()}


def test_a_subclass_with_its_own_forward_trains_with_it() -> None:
    model = _make_model().eval()
    batches = [_make_varlen_batch([3, 1], [1, 0], [0, 2], seed=seed) for seed in range(2)]
    views = [SourceBatchView(batch, {"y": torch.zeros(2, dtype=torch.long)}, i) for i, batch in enumerate(batches)]

    with torch.no_grad():
        expected = model.forward_sources(views)
        model.__class__ = _DoubledTransformer
        got = model.forward_sources(views)

    for want, output in zip(expected, got, strict=True):
        torch.testing.assert_close(output["classification"], 2.0 * want["classification"])


def test_talking_heads_raise_when_the_model_is_built() -> None:
    """No varlen kernel can mix the heads, so the encoder and the class-attention tail refuse the key."""
    block = AttentionBlockConfig(embedding_dim=32, heads=2, dim_head=16, talking_heads=True)
    with pytest.raises(ValueError, match=r"backbone\.attention\.talking_heads has no varlen kernel"):
        ParticleTransformer(
            attn_config=AttentionEncoderConfig(block=block, depth=1),
            tasks=ClassificationTask(n_classes=3),
            model_config=ParticleTransformerConfig(),
            composer=Composer(embedders={"jets": _make_particle_embedder("jet", 32)}, dim=32),
        )

    fuser = {"dim": 32, "class_attn_groups": ["cls"], "class_attention": {"talking_heads": True}}
    with pytest.raises(ValueError, match=r"class_attention\.talking_heads has no varlen kernel"):
        build_model_stream_fuser(OmegaConf.create({"stream_fuser": fuser}))


@pytest.mark.usefixtures("compiler_settings")
@pytest.mark.parametrize("tail_backend, fullgraph", [("triton", True), ("math", True), ("mem_efficient", False)])
def test_compile_checks_the_kernel_of_the_class_attention_tail(
    monkeypatch: pytest.MonkeyPatch, tail_backend: str, fullgraph: bool
) -> None:
    """Only the triton and math kernels hold in one graph, so a tail on another kernel turns `fullgraph` off."""
    class_attention = ClassAttentionConfig(heads=2, dim_head=16, varlen_backend=tail_backend)
    model = _make_class_attention_model(class_attention=class_attention)

    # record the kwargs instead of compiling
    compile_kwargs: dict[str, Any] = {}
    monkeypatch.setattr(model, "compile", lambda **kwargs: compile_kwargs.update(kwargs))

    compile_backbone(model, {"fullgraph": True, "dynamic": True}, recompile_limit=8)
    assert compile_kwargs["fullgraph"] is fullgraph


@requires_cuda
@pytest.mark.parametrize(
    "make_model",
    [_make_model, _make_class_attention_model],
    ids=["cross-pool", "class-attention"],
)
def test_varlen_model_compiles_fullgraph(make_model: Callable[[], ParticleTransformer]) -> None:
    """The whole varlen forward compiles as one graph (kernel custom op, static pair enumeration)
    and matches eager on two batches of different lengths."""
    device = torch.device("cuda")
    model = make_model().to(device).train()

    torch._dynamo.reset()
    compiled = torch.compile(model, fullgraph=True, dynamic=True)

    for lens, seed in ((([3, 1, 4, 2], [1, 2, 0, 1], [0, 1, 2, 2]), 7), (([2, 5, 1], [0, 1, 2], [1, 0, 0]), 8)):
        batch = move_data_to_device(_make_varlen_batch(*lens, seed=seed), device)

        # a training forward moves the running statistics of the pair norm, so both forwards start from the same ones
        buffers = {name: buffer.clone() for name, buffer in model.named_buffers()}

        model.zero_grad()
        logits = next(iter(model(batch).values()))
        logits.square().sum().backward()
        grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

        for name, buffer in model.named_buffers():
            buffer.copy_(buffers[name])

        model.zero_grad()
        logits_compiled = next(iter(compiled(batch).values()))
        logits_compiled.square().sum().backward()

        torch.testing.assert_close(logits_compiled, logits, atol=1e-4, rtol=1e-4)
        for name, want in grads.items():
            got = dict(model.named_parameters())[name].grad
            assert got is not None, f"no grad for {name} under torch.compile"
            torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4, msg=lambda m: f"{name}: {m}")  # noqa: B023 - called in this iteration

    torch._dynamo.reset()


@pytest.mark.usefixtures("compiler_settings")
@pytest.mark.parametrize(
    ("device", "mode"),
    [
        ("cpu", None),
        pytest.param("cuda", None, marks=requires_cuda),
        pytest.param("cuda", "reduce-overhead", marks=requires_cuda),
    ],
    ids=["math-kernel", "triton-kernel", "cuda-graphs"],
)
@pytest.mark.parametrize(
    "make_model",
    [
        partial(_make_model, only_modalities=["jets"], per_layer_bias=True),
        partial(_make_class_attention_model, embedding_residual=True),
        partial(_make_class_attention_model, prepend_events=True, met_injection=True),
        partial(_make_class_attention_model, prepend_events=True, moe_config=MoEConfig(layers=[0, 1])),
        partial(_make_class_attention_model, prepend_events=True, gradient_checkpointing=True),
    ],
    ids=["cross-pool", "embedding-residual", "met-injection", "modality-moe", "checkpointing"],
)
def test_filler_changes_no_step(make_model: Callable[..., ParticleTransformer], device: str, mode: str | None) -> None:
    """Batches with filler give the logits, the gradients and the running statistics of the batches without it."""
    # a model that cannot be recorded would run without CUDA graphs, only slower
    torch._inductor.config.triton.cudagraph_or_error = True
    torch._dynamo.reset()
    # in float32, a compiled graph rounds the pair masses differently
    exact, filled = (make_model(kinematics_dtype="float64").to(device).train() for _ in range(2))
    filled.load_state_dict(exact.state_dict())
    if mode is not None:
        compile_backbone(filled, {"fullgraph": True, "dynamic": True, "mode": mode}, recompile_limit=8)

    lengths = [
        ([3, 1, 4, 2], [1, 2, 0, 1], [0, 1, 2, 2]),
        ([2, 5, 1, 0], [0, 1, 2, 0], [1, 0, 0, 0]),  # no particle in the last event
        ([1, 2, 0, 4], [0, 0, 1, 1], [0, 0, 0, 1]),  # and the largest event last
        ([1, 1, 2, 1], [0, 0, 0, 0], [1, 0, 0, 2]),  # a modality without particles
        ([2, 3, 1, 3], [1, 0, 1, 0], [0, 1, 1, 1]),
        ([2, 1, 1, 9], [1, 0, 1, 1], [0, 1, 1, 1]),  # an event larger than all before it
        ([3, 1, 4, 2], [1, 2, 0, 1], [0, 1, 2, 2]),
    ]
    if mode is None:
        lengths.append(([2], [0], [1]))  # one event, for which torch compiles the model again

    add_filler = FillerCollate()
    sizes: list[dict[str, int]] = []
    for seed, lens in enumerate(lengths):
        batch = move_data_to_device(_make_varlen_batch(*lens, seed=seed, with_events=True), device)
        batch_with_filler = add_filler(batch)
        logits = []
        for model, inputs in ((exact, batch), (filled, batch_with_filler)):
            model.zero_grad()
            result = model(inputs)
            torch.stack([value.float().square().sum() for value in result.values()]).sum().backward()
            logits.append(result)

        for name in logits[0]:
            torch.testing.assert_close(logits[1][name], logits[0][name], atol=1e-5, rtol=1e-5)
        for (name, p), q in zip(exact.named_parameters(), filled.parameters(), strict=True):
            assert (p.grad is None) == (q.grad is None), name
            if p.grad is not None:
                torch.testing.assert_close(q.grad, p.grad, atol=5e-5, rtol=1e-4, msg=lambda m: f"{name}: {m}")  # noqa: B023 - called in this iteration
        for statistics, statistics_filled in zip(exact.buffers(), filled.buffers(), strict=True):
            torch.testing.assert_close(statistics_filled, statistics)

        sizes.append(batch_sizes(batch_with_filler))

    # one recording of the graph for the first five batches, and one more for the larger event
    assert all(s == sizes[0] for s in sizes[:5])
    assert sizes[5] == sizes[6]


@pytest.mark.usefixtures("compiler_settings")
@requires_cuda
def test_ddp_compiles_the_model_as_one_graph(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """By default, dynamo splits a graph at the gradient buckets of DDP. The parts of a larger model do not compile,
    because they get tensors whose length is the sum of the objects of all modalities, but not its terms."""

    def split(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("dynamo splits the graph")

    monkeypatch.setattr(DDPOptimizer, "compile_fn", split)
    torch._dynamo.reset()

    eager, compiled = (_make_class_attention_model(prepend_events=True).cuda().train() for _ in range(2))
    compiled.load_state_dict(eager.state_dict())
    compile_backbone(compiled, {"fullgraph": True, "dynamic": True}, recompile_limit=8)

    batch = _make_varlen_batch([4, 3, 5, 2], [2, 3, 1, 1], [3, 3, 3, 2], seed=0, with_events=True)
    batch = move_data_to_device(batch, "cuda")
    torch.distributed.init_process_group("gloo", init_method=f"file://{tmp_path}/init", rank=0, world_size=1)
    try:
        ddp = torch.nn.parallel.DistributedDataParallel(compiled, device_ids=[0])
        for model in (eager, ddp):
            torch.stack([value.square().sum() for value in model(batch).values()]).sum().backward()
    finally:
        torch.distributed.destroy_process_group()

    for (name, p), q in zip(eager.named_parameters(), compiled.parameters(), strict=True):
        torch.testing.assert_close(q.grad, p.grad, atol=1e-4, rtol=1e-4, msg=lambda m: f"{name}: {m}")  # noqa: B023 - called in this iteration


@pytest.mark.skipif(not torch.cuda.is_available(), reason="inductor's Triton scheduling requires CUDA")
def test_compiled_backward_with_prepended_tokens() -> None:
    """A `T + B` token stream (packed particles plus one prepended side token per event) compiles
    through dropout, layer scale and norms in the backward."""
    device = torch.device("cuda")
    norms = torch.nn.ModuleList([torch.nn.RMSNorm(32) for _ in range(2)]).to(device)
    linears = torch.nn.ModuleList([torch.nn.Linear(32, 32) for _ in range(2)]).to(device)
    scale = torch.nn.Parameter(torch.full((32,), 1e-4, device=device))

    def blocks(main: torch.Tensor, side: torch.Tensor) -> torch.Tensor:
        x = torch.cat([main, side], dim=0)
        for norm, linear in zip(norms, linears, strict=True):
            x = x + scale * torch.nn.functional.dropout(linear(norm(x)), 0.1, training=True)
        return x.square().mean()

    torch._dynamo.reset()
    compiled = torch.compile(blocks, dynamic=True, fullgraph=True)
    for t, b in ((100, 8), (90, 6)):
        main = torch.randn(t, 32, device=device, requires_grad=True)
        side = torch.randn(b, 32, device=device, requires_grad=True)
        compiled(main, side).backward()
        assert main.grad is not None and torch.isfinite(main.grad).all()
        assert side.grad is not None and torch.isfinite(side.grad).all()

    torch._dynamo.reset()


def test_varlen_backward_reaches_pairwise_embedder() -> None:
    """The gradient of the pair bias must reach the pairwise embedder through the full
    varlen model, from the triton kernel on CUDA and from the `math` one off it."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _make_model().to(device).train()
    batch = move_data_to_device(_make_varlen_batch([3, 1, 4, 2], [1, 2, 0, 1], [0, 1, 2, 2], seed=7), device)

    loss = next(iter(model(batch).values())).square().sum()
    loss.backward()

    for name, p in model.pairwise_embedder.named_parameters():
        assert p.grad is not None, f"no grad for pairwise_embedder.{name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad for pairwise_embedder.{name}"
        assert p.grad.abs().sum() > 0, f"zero grad for pairwise_embedder.{name}"

    for name, p in model.main_encoder.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad for main_encoder.{name}"


@requires_cuda
def test_varlen_per_layer_bias_compiles_and_trains_every_head() -> None:
    """With `per_layer_bias` the compiled varlen model matches eager and the head of every layer gets a gradient.

    Muons carry no pair bias here. The constant of a head then moves attention between the biased pairs
    and the muons, instead of adding the same number to a whole softmax row.
    """
    device = torch.device("cuda")
    model = _make_model(only_modalities=["jets", "electrons"], per_layer_bias=True).to(device).train()
    embedder = model.pairwise_embedder
    assert len(embedder.head_projs) == 2

    batch = move_data_to_device(_make_varlen_batch([3, 1, 4, 2], [1, 2, 0, 1], [0, 1, 2, 2], seed=7), device)

    model.zero_grad()
    logits = next(iter(model(batch).values()))
    logits.square().sum().backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

    torch._dynamo.reset()
    compiled = torch.compile(model, fullgraph=True, dynamic=True)
    model.zero_grad()
    logits_compiled = next(iter(compiled(batch).values()))
    logits_compiled.square().sum().backward()

    torch.testing.assert_close(logits_compiled, logits, atol=1e-4, rtol=1e-4)
    for name, want in grads.items():
        got = dict(model.named_parameters())[name].grad
        assert got is not None, f"no grad for {name} under torch.compile"
        torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4, msg=lambda m: f"{name}: {m}")  # noqa: B023 - called in this iteration

    for parameter in embedder.head_projs.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().min() > 0.0

    torch._dynamo.reset()
