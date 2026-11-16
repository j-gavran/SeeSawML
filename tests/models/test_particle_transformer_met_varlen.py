"""Unit test: MET pairwise channels work on the varlen path.

MET contributes static symmetric channels to the shared pairwise
embedder (declared per-modality via ``ParticleFeatureSpec.met``).
Construction with ``use_varlen=True`` and configured MET blocks must
succeed; the channel computation runs against the dense intermediate
produced by the varlen->dense conversion in
``ParticleTransformer.forward`` and is gated per-pair, per-channel by
the quantity-modality mask.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from f9columnar.utils.array_utils import torch_compute_varlen_reorder_perm
from seesawml.models.attention.config import AttentionBlockConfig, AttentionEncoderConfig
from seesawml.models.attention.particle_attention.config import (
    METConfig,
    ParticleAttentionConfig,
    ParticleFeatureSpec,
    ParticleTransformerConfig,
)
from seesawml.models.attention.particle_attention.particle_transformer import ParticleTransformer
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.config import FieldSpec
from seesawml.models.embeddings.embedders import EventEmbedder, ParticleEmbedder
from seesawml.models.tasks.classification import ClassificationTask

CAPS = {"jets": 5, "electrons": 2, "muons": 2}
FIELDS_PER_OBJ = {"jets": "jet", "electrons": "el", "muons": "mu"}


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


def _make_events_embedder(dim: int) -> EventEmbedder:
    fields = [
        FieldSpec(name="met", kind="continuous", transform="none"),
        FieldSpec(name="metphi", kind="continuous", transform="none"),
    ]
    return EventEmbedder(fields=fields, dim=dim, n_tokens=1, modality_name="events")


def _make_specs(
    *,
    with_met: bool,
    only_modalities: list[str] | None = None,
    **attention: Any,
) -> ParticleAttentionConfig:
    """Build a ParticleAttentionConfig.

    ``only_modalities``: when set, only those modality names get a
    spec - the others become non-participating. Used to exercise
    partial-participation tests.
    """
    if only_modalities is None:
        only_modalities = list(FIELDS_PER_OBJ.keys())

    met_config = (
        METConfig(
            event_modality="events",
            pt="met",
            phi="metphi",
            quantities=("cos_dphi", "sin_dphi", "ln_m_t"),
        )
        if with_met
        else None
    )

    specs = [
        ParticleFeatureSpec(
            object_name=name,
            pt=f"{short}_pt",
            eta=f"{short}_eta",
            phi=f"{short}_phi",
            energy=f"{short}_e",
            quantities=("delta_r", "kt", "z", "m2"),
            met=met_config,  # every participating modality contributes MET pairwise channels
        )
        for name, short in FIELDS_PER_OBJ.items()
        if name in only_modalities
    ]

    return ParticleAttentionConfig(specs=specs, **attention)


def _make_model(
    *,
    use_varlen: bool,
    with_met: bool,
    only_modalities: list[str] | None = None,
    dim: int = 16,
    heads: int = 2,
    dim_head: int = 8,
    **attention: Any,
) -> ParticleTransformer:
    embedders: dict[str, torch.nn.Module] = {
        name: _make_particle_embedder(short, dim) for name, short in FIELDS_PER_OBJ.items()
    }
    embedders["events"] = _make_events_embedder(dim)

    composer = Composer(
        embedders=embedders,
        dim=dim,
        expected_max_tokens=dict(CAPS),
        add_cls=True,
        n_registers=0,
        needs_kinematics=False,
    )

    particle_attention = _make_specs(with_met=with_met, only_modalities=only_modalities, **attention)
    model_config = ParticleTransformerConfig(particle_attention=particle_attention)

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
        talking_heads=False,
        sdp_backend={"enable_math": True},
    )
    attn_config = AttentionEncoderConfig(block=attn_block, depth=1)

    task = ClassificationTask(n_classes=3)

    model = ParticleTransformer(
        attn_config=attn_config,
        tasks=[task],
        model_config=model_config,
        composer=composer,
        stream_fuser=None,
        use_varlen=use_varlen,
    )
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Synthetic varlen batch
# ---------------------------------------------------------------------------


def _lengths_to_culens(lengths: list[int]) -> torch.Tensor:
    out = torch.zeros(len(lengths) + 1, dtype=torch.int32)
    out[1:] = torch.tensor(lengths, dtype=torch.int32).cumsum(0)
    return out


def _make_varlen_batch_with_met(
    jet_lens: list[int],
    el_lens: list[int],
    mu_lens: list[int],
    seed: int = 0,
) -> dict[str, dict[str, torch.Tensor]]:
    torch.manual_seed(seed)
    B = len(jet_lens)
    assert len(el_lens) == B and len(mu_lens) == B

    culens = {
        "jets": _lengths_to_culens(jet_lens),
        "electrons": _lengths_to_culens(el_lens),
        "muons": _lengths_to_culens(mu_lens),
    }
    lens = {"jets": jet_lens, "electrons": el_lens, "muons": mu_lens}

    batch: dict[str, dict[str, torch.Tensor]] = {}
    for name, short in FIELDS_PER_OBJ.items():
        T = int(culens[name][-1].item())
        pt = torch.rand(T) * 100.0 + 1.0
        eta = torch.randn(T) * 2.0
        phi = torch.rand(T) * 2.0 * math.pi - math.pi
        energy = pt * torch.cosh(eta)

        batch[name] = {
            f"{short}_pt": pt,
            f"{short}_eta": eta,
            f"{short}_phi": phi,
            f"{short}_e": energy,
            "cu_seqlens": culens[name],
            "max_seqlen": torch.tensor(max(lens[name]) if lens[name] else 0, dtype=torch.int32),
        }

    perm, combined_culens = torch_compute_varlen_reorder_perm([culens["jets"], culens["electrons"], culens["muons"]])
    combined_lens = combined_culens[1:] - combined_culens[:-1]
    combined_max_seqlen = int(combined_lens.max().item()) if combined_lens.numel() > 0 else 0
    combined_num_pairs = int((combined_lens * (combined_lens + 1) // 2).sum().item())

    # Mirror what `ak_collate_fn._apply_combine_varlen_objects` now
    # emits: per-position modality id (in combined-perm order) plus
    # the modality-name lookup for that index space.
    modality_names = ["jets", "electrons", "muons"]
    sizes_t = torch.tensor([int(culens[name][-1].item()) for name in modality_names], dtype=torch.int64)
    src_modality = torch.repeat_interleave(torch.arange(len(modality_names), dtype=torch.int32), sizes_t)
    combined_modality_ids = src_modality[perm]

    batch["metadata"] = {
        "combined_perm": perm,
        "combined_cu_seqlens": combined_culens,
        "combined_max_seqlen": torch.tensor(combined_max_seqlen, dtype=torch.int32),
        "combined_num_pairs": combined_num_pairs,  # type: ignore[dict-item]  # int, not Tensor
        "combined_modality_ids": combined_modality_ids,
        "combined_modality_names": modality_names,  # type: ignore[dict-item]  # list[str], not Tensor
    }

    # Event-level MET (one (met, metphi) per event).
    batch["events"] = {
        "met": torch.rand(B) * 100.0,
        "metphi": torch.rand(B) * 2.0 * math.pi - math.pi,
    }

    return batch


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_met_varlen_constructs_without_raising() -> None:
    """Construction with both ``use_varlen=True`` and MET blocks is allowed.

    The backbone builds the per-particle MET calculator and wires the
    static MET channels into the shared pairwise calculator regardless
    of ``use_varlen``.
    """
    model = _make_model(use_varlen=True, with_met=True)
    assert model._has_met is True
    assert hasattr(model, "met_calculator")
    assert model.pairwise_calculator.met is not None


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="the varlen forward runs the flash-bias Triton kernel, which is GPU-only.",
)
def test_met_varlen_forward_runs_and_is_finite() -> None:
    """End-to-end varlen forward with MET produces finite logits.

    Drives a 4-event batch through the full packed pipeline: composer ->
    kinematics + varlen MET injection -> flash-bias encoder -> pool -> head.
    The injection gathers each packed token's MET embedding from the
    per-batch ``max_combined``-wide local layout.
    """
    device = torch.device("cuda")
    model = _make_model(use_varlen=True, with_met=True).to(device)
    batch = _make_varlen_batch_with_met(
        jet_lens=[3, 4, 1, 5],
        el_lens=[1, 2, 0, 1],
        mu_lens=[0, 1, 2, 1],
        seed=42,
    )
    batch = _batch_to_device(batch, device)

    with torch.no_grad():
        out = model(batch)

    primary = next(iter(out))
    logits = out[primary]
    assert logits.shape == (4, 3)
    assert torch.isfinite(logits).all()


def test_met_varlen_pairwise_channels_run_and_are_finite() -> None:
    """Direct unit test for the MET pairwise channels on varlen (CPU-safe).

    Drives the methods that compute the MET contribution without going
    through the JIT-compiled varlen attention kernel:

      1. ``_extract_kinematics_varlen`` densifies packed varlen input.
      2. ``_compute_met_features`` reads `events['met']/['metphi']`
         and combines with kinematic ``(pt, phi)``.
      3. ``pairwise_calculator`` appends the static MET pair channels
         after the kinematic ones.
      4. ``_quantity_modality_gate`` flags the channels each pair's
         modalities enable, and the rest are zeroed.
    """
    model = _make_model(use_varlen=True, with_met=True)
    batch = _make_varlen_batch_with_met(
        jet_lens=[3, 4, 1, 5],
        el_lens=[1, 2, 0, 1],
        mu_lens=[0, 1, 2, 1],
        seed=42,
    )

    kin = model._extract_kinematics_varlen(batch)
    pt, eta, phi, energy, invalid, modality_ids, _flavor = kin
    B, N = pt.shape
    assert B == 4
    assert N >= 1

    pa = model.particle_attention
    assert pa is not None and pa.met_config is not None
    met_features = model._compute_met_features(batch, kin, pa.met_config, model.met_calculator)
    assert met_features.shape == (B, N, model.met_calculator.feature_dim)
    assert torch.isfinite(met_features).all()

    pair_features, pair_mask = model.pairwise_calculator(pt, eta, phi, energy, invalid, met_features=met_features)
    # 4 kinematic channels + 2 channels per MET quantity
    assert pair_features.shape == (B, N, N, 4 + 2 * model.met_calculator.feature_dim)
    assert torch.isfinite(pair_features).all()
    # masked pairs contribute zero MET channels
    assert (pair_features.masked_fill(pair_mask.unsqueeze(-1), 0.0) == pair_features).all()

    gate = model._quantity_modality_gate(modality_ids)
    assert gate.shape == pair_features.shape and gate.dtype == torch.bool
    assert torch.isfinite(pair_features * gate.to(pair_features.dtype)).all()


def test_met_unit_scales_the_met_column_into_the_momentum_unit() -> None:
    """A GeV MET with `met_unit: GeV` next to MeV momenta gives the MET features of the same MET in MeV."""
    batch = _make_varlen_batch_with_met(jet_lens=[3, 4, 1], el_lens=[1, 0, 2], mu_lens=[0, 2, 1], seed=7)
    batch_mev = {**batch, "events": {**batch["events"], "met": batch["events"]["met"] * 1.0e3}}

    in_mev = _make_model(use_varlen=True, with_met=True, momentum_unit="mev")
    in_gev = _make_model(use_varlen=True, with_met=True, momentum_unit="mev", met_unit="gev")

    features = []
    for model, model_batch in ((in_mev, batch_mev), (in_gev, batch)):
        pa = model.particle_attention
        assert pa is not None and pa.met_config is not None
        kin = model._extract_kinematics_varlen(model_batch)
        features.append(model._compute_met_features(model_batch, kin, pa.met_config, model.met_calculator))

    torch.testing.assert_close(features[1], features[0])

    # without `met_unit` the GeV column would give a smaller m_T, by sqrt(1000)
    kin = in_mev._extract_kinematics_varlen(batch)
    assert in_mev.particle_attention is not None and in_mev.particle_attention.met_config is not None
    unscaled = in_mev._compute_met_features(batch, kin, in_mev.particle_attention.met_config, in_mev.met_calculator)
    assert not torch.allclose(unscaled[..., -1], features[0][..., -1])


def test_met_calculator_takes_log_kind_and_kinematics_dtype() -> None:
    """The MET features follow `log_kind` and `kinematics_dtype` of the particle attention, and stay float32."""
    model = _make_model(use_varlen=True, with_met=True, log_kind="log", kinematics_dtype="float64")
    assert model.met_calculator.log_kind == "log"
    assert model.met_calculator.kinematics_dtype == torch.float64

    batch = _make_varlen_batch_with_met(jet_lens=[3, 4], el_lens=[1, 0], mu_lens=[0, 2], seed=3)
    kin = model._extract_kinematics_varlen(batch)
    assert model.particle_attention is not None and model.particle_attention.met_config is not None
    features = model._compute_met_features(batch, kin, model.particle_attention.met_config, model.met_calculator)
    assert features.dtype == torch.float32
    assert torch.isfinite(features).all()


def test_partial_participation_varlen_constructs() -> None:
    """``use_varlen=True`` + partial participation no longer raises.

    Previously rejected at construction time. Now supported via the
    dataloader's `combined_modality_ids` / `combined_modality_names`
    metadata - the kinematics extractor iterates *all* combined
    modalities, zero-fills non-participating positions, and marks
    them invalid so they contribute zero to the pairwise bias and
    receive no MET injection.
    """
    model = _make_model(use_varlen=True, with_met=False, only_modalities=["jets"])
    assert model._partial_participation is True
    assert [s.object_name for s in model._particle_attention_specs] == ["jets"]


def test_partial_participation_varlen_kinematics_zeroes_non_participating() -> None:
    """Non-participating modalities (no spec) get zero kinematics + invalid=True
    everywhere they appear in the dense layout. Participating modalities
    keep their real kinematics.

    This is what zeroes the pairwise bias (the calculator's `pair_mask`
    excludes invalid pairs) and the MET injection (the injector's
    `valid` mask zeros invalid positions). Self-attention QKV still
    sees their tokens via the encoder's normal valid mask, derived
    upstream from the composer - so they still participate in attention,
    just not in particle-specific bias / MET pathways.
    """
    model = _make_model(use_varlen=True, with_met=False, only_modalities=["jets"])
    batch = _make_varlen_batch_with_met(
        jet_lens=[3, 4, 1, 5],
        el_lens=[1, 2, 0, 1],
        mu_lens=[0, 1, 2, 1],
        seed=99,
    )

    pt, _eta, _phi, _energy, invalid, modality_ids, _flavor = model._extract_kinematics_varlen(batch)
    B, _N = pt.shape
    assert B == 4

    # Participating modality (jets) has index 0 in `_modality_index`;
    # non-participating modalities use a placeholder id that's irrelevant
    # because `invalid=True` zeros their downstream effect.
    jet_idx = model._modality_index["jets"]

    # Every non-invalid position must correspond to a jet - partial
    # participation should only have jet kinematics show up.
    valid_mask = ~invalid
    valid_modalities = modality_ids[valid_mask]
    assert (valid_modalities == jet_idx).all(), "non-jet positions leaked into the kinematics with valid=True"

    # And every event has at least one valid jet position (matching
    # the input jet_lens which are all >0).
    n_valid_per_event = valid_mask.sum(dim=1)
    expected_jets = torch.tensor([3, 4, 1, 5])
    assert torch.equal(n_valid_per_event, expected_jets)


def test_partial_participation_varlen_pair_bias_zero_for_non_participating() -> None:
    """The pairwise calculator returns zero bias for any pair involving a
    non-participating particle (because they're flagged ``invalid=True``).

    Drives the calculator directly with the kinematics tensor produced
    by the extractor and asserts the per-pair mask zeroes mixed and
    non-participating-only pairs.
    """
    model = _make_model(use_varlen=True, with_met=False, only_modalities=["jets"])
    batch = _make_varlen_batch_with_met(
        jet_lens=[2, 3],
        el_lens=[1, 0],
        mu_lens=[0, 2],
        seed=7,
    )
    kin = model._extract_kinematics_varlen(batch)
    pt, eta, phi, energy, invalid, _, _ = kin

    pair_features, pair_mask = model.pairwise_calculator(pt, eta, phi, energy, invalid)

    # pair_mask is True where either token in the pair is invalid -
    # those pairs must produce zero pair features.
    masked_features = pair_features.masked_fill(pair_mask.unsqueeze(-1), 0.0)
    assert torch.equal(pair_features, masked_features), (
        "pair calculator did not zero invalid pairs - partial participation gating broken"
    )

    # Sanity: at least one pair is masked (we have non-participating
    # particles in the batch); otherwise this test would be vacuous.
    assert pair_mask.any().item()


def _batch_to_device(batch: dict, device: torch.device) -> dict:
    out: dict = {}
    for k, v in batch.items():
        if isinstance(v, dict):
            out[k] = {ik: (iv.to(device) if isinstance(iv, torch.Tensor) else iv) for ik, iv in v.items()}
        elif isinstance(v, torch.Tensor):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


def test_met_varlen_matches_dense_in_construction() -> None:
    """Dense-with-MET and varlen-with-MET both construct successfully and
    register the same MET wiring (calculator + shared pairwise channels).
    """
    dense_model = _make_model(use_varlen=False, with_met=True)
    varlen_model = _make_model(use_varlen=True, with_met=True)

    for model in (dense_model, varlen_model):
        assert hasattr(model, "met_calculator")
        assert model.pairwise_calculator.met is not None

    # Static dense scatter buffer exists on the dense path; on varlen
    # the index is computed dynamically per batch and isn't registered.
    assert hasattr(dense_model, "_scatter_index")
    assert not hasattr(varlen_model, "_scatter_index") or varlen_model._scatter_index is None
