"""Unit tests for the varlen path in :class:`ParticleTransformer`.

Exercises the data flow that `use_varlen=True` uses without MET:

* `_extract_kinematics` dispatches on the presence of per-modality
  `cu_seqlens`. The varlen path densifies packed inputs into a
  `(B, max_combined)` compact layout following the dataloader's
  `combined_perm`; the dense path stacks per-modality dense tensors
  into `(B, sum_caps)`.
* `_varlen_scatter_index` returns `[n_pre, n_pre + max_combined)` so
  the pairwise bias scatters into the same positions the
  `LayoutConverter` will place the compact particle tokens at.
* `_build_pairwise_bias` scatters per-event pair features into the
  full `(B, H, N, N)` stream bias with zeros outside the scatter
  window.
* The varlen path raises a clear error when the dataloader did not
  emit the combined-reorder metadata.

A CUDA-gated end-to-end test exercises the full forward through
the varlen Triton kernel; CPU runs only the data-plane methods.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest
import torch
from f9columnar.utils.array_utils import torch_compute_varlen_reorder_perm
from seesawml.inference.onnx_export import dense_backbone
from seesawml.models.attention.config import AttentionBlockConfig, AttentionEncoderConfig
from seesawml.models.attention.particle_attention.config import (
    PairwiseEmbedderConfig,
    ParticleAttentionConfig,
    ParticleFeatureSpec,
    ParticleTransformerConfig,
)
from seesawml.models.attention.particle_attention.pairwise_features import enumerate_valid_pairs
from seesawml.models.attention.particle_attention.particle_transformer import ParticleTransformer
from seesawml.models.attention.pooling import PoolingConfig
from seesawml.models.components.stream_fuser import ClassAttentionConfig, StreamFuser
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.config import FieldSpec
from seesawml.models.embeddings.embedders import ParticleEmbedder
from seesawml.models.model_builder import compile_backbone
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
    use_varlen: bool = True,
    only_modalities: list[str] | None = None,
    dim: int = 16,
    heads: int = 2,
    dim_head: int = 8,
    n_classes: int = 3,
    kinematics_dtype: str = "float32",
) -> ParticleTransformer:
    embedders: dict[str, torch.nn.Module] = {
        name: _make_particle_embedder(short, dim) for name, short in FIELDS_PER_OBJ.items()
    }

    composer = Composer(
        embedders=embedders,
        dim=dim,
        expected_max_tokens=dict(CAPS),
        add_cls=True,
        n_registers=0,
        needs_kinematics=False,
    )

    model_config = ParticleTransformerConfig(particle_attention=_make_specs(only_modalities, kinematics_dtype))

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

    task = ClassificationTask(n_classes=n_classes)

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


def _make_varlen_batch(
    jet_lens: list[int],
    el_lens: list[int],
    mu_lens: list[int],
    seed: int = 0,
) -> dict[str, dict[str, torch.Tensor]]:
    """Build a varlen batch matching the shape the dataloader emits.

    Each modality carries 1D packed `pt / eta / phi / e`, its own
    `cu_seqlens` + `max_seqlen`. `batch['metadata']` contains the
    combined reorder info produced by `combine_varlen_objects`
    (`combined_perm`, `combined_cu_seqlens`, `combined_max_seqlen`,
    `combined_modality_ids`, `combined_modality_names`).
    """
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

    # Dataloader-side combined reorder: same routine the dataloader uses.
    perm, combined_culens = torch_compute_varlen_reorder_perm([culens["jets"], culens["electrons"], culens["muons"]])
    combined_lens = combined_culens[1:] - combined_culens[:-1]
    combined_max_seqlen = int(combined_lens.max().item()) if combined_lens.numel() > 0 else 0
    combined_num_pairs = int((combined_lens * (combined_lens + 1) // 2).sum().item())

    # Mirror what `ak_collate_fn._apply_combine_varlen_objects` emits:
    # per-position modality id (in combined-perm order) and the modality-name
    # lookup for that index space.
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
    return batch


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


def _expected_compact_kin(
    batch: dict[str, dict[str, torch.Tensor]],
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
            culens = batch[name]["cu_seqlens"]
            start = int(culens[b].item())
            n = lens_list[b]
            if n == 0:
                continue
            pt[b, pos : pos + n] = batch[name][f"{short}_pt"][start : start + n]
            eta[b, pos : pos + n] = batch[name][f"{short}_eta"][start : start + n]
            phi[b, pos : pos + n] = batch[name][f"{short}_phi"][start : start + n]
            energy[b, pos : pos + n] = batch[name][f"{short}_e"][start : start + n]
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

    model = _make_model(use_varlen=True)
    batch = _make_varlen_batch(jet_lens, el_lens, mu_lens, seed=7)

    kin = model._extract_kinematics(batch)
    pt_d, eta_d, phi_d, energy_d, invalid_d, modality_ids_d, _flavor_d = kin

    expected = _expected_compact_kin(batch, jet_lens, el_lens, mu_lens)
    B = len(jet_lens)
    N = max(jl + el + ml for jl, el, ml in zip(jet_lens, el_lens, mu_lens))

    assert pt_d.shape == (B, N)
    assert invalid_d.dtype == torch.bool
    assert modality_ids_d.shape == (B, N)
    assert modality_ids_d.dtype == torch.long

    torch.testing.assert_close(pt_d, expected["pt"])
    torch.testing.assert_close(eta_d, expected["eta"])
    torch.testing.assert_close(phi_d, expected["phi"])
    torch.testing.assert_close(energy_d, expected["energy"])
    assert torch.equal(invalid_d, expected["invalid"])


@pytest.mark.parametrize("only_modalities", [None, ["jets", "electrons"]])
def test_varlen_extract_kinematics_keeps_float64_energy(only_modalities: list[str] | None) -> None:
    """With `kinematics_dtype: float64` the compact layout keeps the energies in float64."""
    jet_lens = [3, 1, 4, 2]
    el_lens = [1, 2, 0, 1]
    mu_lens = [0, 1, 2, 2]

    model = _make_model(use_varlen=True, only_modalities=only_modalities, kinematics_dtype="float64")
    batch = _make_varlen_batch(jet_lens, el_lens, mu_lens, seed=7)

    pt_d, _eta_d, _phi_d, energy_d, invalid_d, _modality_ids_d, _flavor_d = model._extract_kinematics(batch)

    assert pt_d.dtype == torch.float32
    assert energy_d.dtype == torch.float64

    # the energies of the participating modalities are the float32 columns, exact in float64
    expected = _expected_compact_kin(batch, jet_lens, el_lens, mu_lens)
    torch.testing.assert_close(energy_d[~invalid_d], expected["energy"][~invalid_d].double())


def test_varlen_scatter_index_is_contiguous_arange_from_n_pre() -> None:
    """`_varlen_scatter_index` returns `[n_pre, n_pre + max_combined)` so the
    pairwise bias scatters into the same positions the LayoutConverter places
    compact particle tokens at after varlen->dense conversion.
    """
    model = _make_model(use_varlen=True)
    # No stream_fuser -> n_pre == 0
    assert model._n_pre == 0

    jet_lens = [2, 3]
    el_lens = [1, 0]
    mu_lens = [0, 1]
    batch = _make_varlen_batch(jet_lens, el_lens, mu_lens)
    kin = model._extract_kinematics(batch)
    idx = model._varlen_scatter_index(kin)

    n = kin[0].shape[1]
    expected = torch.arange(model._n_pre, model._n_pre + n, dtype=torch.long)
    assert torch.equal(idx, expected)
    assert idx.device == kin[0].device


def test_dense_extract_kinematics_dispatches_on_cu_seqlens() -> None:
    """A dense batch (no `cu_seqlens`) routes through the dense path and
    produces `(B, sum_caps)` kinematics matching `self._scatter_index`.
    """
    model = _make_model(use_varlen=False)
    B = 2
    caps = CAPS
    batch: dict[str, dict[str, torch.Tensor]] = {}
    for name, short in FIELDS_PER_OBJ.items():
        cap = caps[name]
        batch[name] = {
            f"{short}_pt": torch.rand(B, cap) * 100 + 1.0,
            f"{short}_eta": torch.randn(B, cap) * 2.0,
            f"{short}_phi": torch.rand(B, cap) * 2.0 * math.pi - math.pi,
            f"{short}_e": torch.rand(B, cap) * 100 + 1.0,
            "valid": torch.ones(B, cap, dtype=torch.bool),
        }

    kin = model._extract_kinematics(batch)
    sum_caps = sum(caps.values())
    pt, _eta, _phi, _energy, invalid, modality_ids, _flavor = kin
    assert pt.shape == (B, sum_caps)
    assert invalid.dtype == torch.bool
    assert modality_ids.shape == (B, sum_caps)


# ---------------------------------------------------------------------------
# Pairwise bias scatter (CPU-safe)
# ---------------------------------------------------------------------------


def test_varlen_pairwise_bias_scatter_into_stream_shape() -> None:
    """End-to-end exercise of the varlen pairwise-bias data flow without
    running the varlen encoder: extract varlen kinematics, build the
    pairwise bias, and verify it scatters onto the main-stream positions
    (`n_pre..n_pre + max_combined`) with zeros outside - matching the
    per-sample local coordinates of the packed stream.
    """
    jet_lens = [3, 1, 4, 2]
    el_lens = [1, 2, 0, 1]
    mu_lens = [0, 1, 2, 2]

    model = _make_model(use_varlen=True)
    batch = _make_varlen_batch(jet_lens, el_lens, mu_lens, seed=3)

    B = len(jet_lens)
    max_combined = max(j + e + m for j, e, m in zip(jet_lens, el_lens, mu_lens))
    n_pre = model._n_pre
    N = n_pre + max_combined
    H = model.pairwise_embedder.output_dim

    with torch.no_grad():
        kin = model._extract_kinematics(batch)
        scatter_index = model._varlen_scatter_index(kin)
        bias = model._build_pairwise_bias(kin, N, scatter_index=scatter_index)

    assert isinstance(bias, torch.Tensor)
    assert bias.shape == (B, H, N, N)

    # `n_pre` columns / rows at the front are prepended-token slots -
    # nothing should be scattered into them. Here `n_pre == 0` so this
    # is vacuous but kept for documentation.
    if n_pre > 0:
        assert torch.all(bias[:, :, :n_pre, :] == 0.0)
        assert torch.all(bias[:, :, :, :n_pre] == 0.0)

    # The scattered block should equal the un-scattered raw bias on every pair
    # of two real particles. Padded pairs are skipped by the embedder's
    # `pair_forward` and stay at zero, where the dense reference path instead
    # leaves the feed-forward stack's bias applied to zeroed features.
    pair_raw, pair_mask = model.pairwise_calculator(*kin[:5])
    gate = model._quantity_modality_gate(kin[5])
    expected_core = model.pairwise_embedder(pair_raw * gate.to(pair_raw.dtype), channel_gate=gate)

    core = bias[:, :, n_pre : n_pre + max_combined, n_pre : n_pre + max_combined]
    valid = (~pair_mask).unsqueeze(1)  # (B, 1, N, N)

    torch.testing.assert_close(core * valid, expected_core * valid)
    assert torch.all(core[valid.expand_as(core).logical_not()] == 0.0)


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


def test_varlen_extract_kinematics_rejects_missing_metadata() -> None:
    """Without `batch['metadata']`, the varlen path raises before the encoder
    runs - so the diagnostic is on CPU and doesn't need the GPU kernel.
    """
    model = _make_model(use_varlen=True)
    batch = _make_varlen_batch([2, 1], [1, 0], [0, 1])
    batch.pop("metadata")

    with pytest.raises(RuntimeError, match="metadata"):
        model._extract_kinematics(batch)


def test_varlen_extract_kinematics_rejects_missing_combined_perm() -> None:
    """When `metadata` is present but `combined_perm` / `combined_cu_seqlens`
    are missing, the varlen path raises a targeted error.
    """
    model = _make_model(use_varlen=True)
    batch = _make_varlen_batch([2, 1], [1, 0], [0, 1])
    batch["metadata"].pop("combined_perm")

    with pytest.raises(RuntimeError, match="combined_perm"):
        model._extract_kinematics(batch)


# ---------------------------------------------------------------------------
# Partial participation now supported on varlen (was previously rejected
# at __init__ - this test enshrines the new behavior).
# ---------------------------------------------------------------------------


def test_varlen_partial_participation_constructs_and_runs_extract() -> None:
    """`use_varlen=True` + partial participation no longer raises.

    Supported via the dataloader's `combined_modality_ids` /
    `combined_modality_names` metadata - the kinematics extractor
    iterates *all* combined modalities, zero-fills non-participating
    positions, and marks them invalid so they contribute zero to the
    pairwise bias.
    """
    model = _make_model(use_varlen=True, only_modalities=["jets"])
    assert model._partial_participation is True
    assert [s.object_name for s in model._particle_attention_specs] == ["jets"]

    batch = _make_varlen_batch(jet_lens=[3, 4], el_lens=[1, 0], mu_lens=[0, 2], seed=99)
    _pt, _eta, _phi, _energy, invalid, modality_ids, _flavor = model._extract_kinematics(batch)

    # Every non-invalid position must be a jet (modality_index["jets"] == 0).
    jet_idx = model._modality_index["jets"]
    valid_mask = ~invalid
    valid_modalities = modality_ids[valid_mask]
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
    model = _make_model(use_varlen=True, only_modalities=["jets"])
    assert model.particle_attention is not None
    batch = _make_varlen_batch(jet_lens=[3, 1, 4, 2], el_lens=[1, 2, 0, 1], mu_lens=[0, 1, 2, 2], seed=3)

    kin = model._extract_kinematics(batch)
    invalid = kin[4]
    real_tokens, num_pairs = model._varlen_pair_layout(batch, kin)
    batch_idx, row_idx, col_idx = enumerate_valid_pairs(real_tokens, num_pairs)

    # the fixture has to exercise the case, otherwise the assertions below are vacuous
    assert (invalid[batch_idx, row_idx] | invalid[batch_idx, col_idx]).any()

    n = kin[0].shape[1]
    with torch.no_grad():
        bias = model._build_pairwise_bias(
            kin,
            model._n_pre + n,
            scatter_index=model._varlen_scatter_index(kin),
            real_tokens=real_tokens,
            num_pairs=num_pairs,
        )

    assert isinstance(bias, torch.Tensor)
    core = bias[:, :, model._n_pre : model._n_pre + n, model._n_pre : model._n_pre + n]
    pair_invalid = (invalid.unsqueeze(2) | invalid.unsqueeze(1)).unsqueeze(1)  # (B, 1, N, N)
    assert torch.all(core.masked_select(pair_invalid.expand_as(core)) == 0.0)

    # a zeroed feature row does not come out of the stack as zero, so the zeros above
    # can only come from the mask, not from the features
    with torch.no_grad():
        embedded_zero = model.pairwise_embedder.head_projs[0](
            model.pairwise_embedder.shared_lin(torch.zeros(1, model.particle_attention.feature_dim))
        )
    assert embedded_zero.abs().max() > 0.0


# ---------------------------------------------------------------------------
# End-to-end forward (CUDA-only)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the varlen Triton kernel requires CUDA")
def test_varlen_forward_end_to_end() -> None:
    """Full forward on a varlen batch through the flash-bias varlen encoder."""
    jet_lens = [3, 1, 4, 2]
    el_lens = [1, 2, 0, 1]
    mu_lens = [0, 1, 2, 2]

    device = torch.device("cuda")
    model = _make_model(use_varlen=True, dim=32, heads=2, dim_head=16).to(device)
    batch = _make_varlen_batch(jet_lens, el_lens, mu_lens, seed=11)
    batch = _batch_to_device(batch, device)

    with torch.no_grad():
        out = model(batch)

    assert isinstance(out, dict)
    # Single ClassificationTask -> single per-task entry. n_classes=3.
    primary = next(iter(out))
    logits = out[primary]
    assert logits.shape == (len(jet_lens), 3)
    assert torch.isfinite(logits).all()


def _make_cross_pool_model(
    dim: int = 32,
    heads: int = 2,
    dim_head: int = 16,
    only_modalities: list[str] | None = None,
    per_layer_affine: bool = False,
) -> ParticleTransformer:
    """Cross-attention-pooled variant: logits read the encoder output, so
    gradient-flow tests can see the pairwise bias (the CLS variant above has
    no class-attention tail and its readout never touches main tokens)."""
    from seesawml.models.attention.pooling import PoolingConfig

    embedders: dict[str, torch.nn.Module] = {
        name: _make_particle_embedder(short, dim) for name, short in FIELDS_PER_OBJ.items()
    }
    composer = Composer(
        embedders=embedders,
        dim=dim,
        expected_max_tokens=dict(CAPS),
        add_cls=False,
        n_registers=0,
        needs_kinematics=False,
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
        talking_heads=False,
        sdp_backend={"enable_math": True},
    )
    particle_attention = _make_specs(only_modalities)
    particle_attention.pairwise_embedder = PairwiseEmbedderConfig(per_layer_affine=per_layer_affine)
    return ParticleTransformer(
        attn_config=AttentionEncoderConfig(block=attn_block, depth=2),
        tasks=ClassificationTask(n_classes=3),
        model_config=ParticleTransformerConfig(particle_attention=particle_attention),
        composer=composer,
        use_varlen=True,
        pooling_config=PoolingConfig(kind="cross"),
    )


def _make_class_attention_model(
    dim: int = 32,
    heads: int = 2,
    dim_head: int = 16,
    class_attention: ClassAttentionConfig | None = None,
) -> ParticleTransformer:
    """CLS-token variant: a class-attention tail reads the encoder output into the CLS token.

    `class_attention` replaces the default tail settings.
    """
    embedders: dict[str, torch.nn.Module] = {
        name: _make_particle_embedder(short, dim) for name, short in FIELDS_PER_OBJ.items()
    }
    composer = Composer(
        embedders=embedders,
        dim=dim,
        expected_max_tokens=dict(CAPS),
        add_cls=True,
        n_registers=0,
        needs_kinematics=False,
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
        talking_heads=False,
        sdp_backend={"enable_math": True},
    )
    if class_attention is None:
        class_attention = ClassAttentionConfig(
            heads=heads,
            dim_head=dim_head,
            attn_dropout=0.0,
            ff_dropout=0.0,
            qk_norm_type="RMSNorm",
            sdp_backend={"enable_math": True},
        )
    stream_fuser = StreamFuser(
        dim=dim,
        pre_backbone_groups=(),
        class_attn_groups=["cls"],
        class_attn_depths=2,
        class_attention=class_attention,
    )
    return ParticleTransformer(
        attn_config=AttentionEncoderConfig(block=attn_block, depth=2),
        tasks=ClassificationTask(n_classes=3),
        model_config=ParticleTransformerConfig(particle_attention=_make_specs()),
        composer=composer,
        stream_fuser=stream_fuser,
        use_varlen=True,
        pooling_config=PoolingConfig(kind="class"),
    )


def _pad_varlen_batch(batch: dict[str, dict[str, torch.Tensor]]) -> dict[str, dict[str, torch.Tensor]]:
    """The same events in the padded layout: every modality `(B, cap)` with a `valid` mask."""
    dense: dict[str, dict[str, torch.Tensor]] = {}
    for name, short in FIELDS_PER_OBJ.items():
        cu = batch[name]["cu_seqlens"]
        B = cu.shape[0] - 1

        columns: dict[str, torch.Tensor] = {}
        for column in (f"{short}_pt", f"{short}_eta", f"{short}_phi", f"{short}_e"):
            columns[column] = torch.zeros(B, CAPS[name])

        valid = torch.zeros(B, CAPS[name], dtype=torch.bool)
        for b in range(B):
            start, stop = int(cu[b]), int(cu[b + 1])
            valid[b, : stop - start] = True
            for column, values in columns.items():
                values[b, : stop - start] = batch[name][column][start:stop]

        dense[name] = {**columns, "valid": valid}
    return dense


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the varlen Triton kernel requires CUDA")
def test_varlen_class_attention_tail_matches_the_dense_rebuild() -> None:
    """The varlen model and its dense rebuild for ONNX export give the same logits on the same events."""
    device = torch.device("cuda")
    model = _make_class_attention_model().to(device).eval()
    dense_model = dense_backbone(model)

    batch = _make_varlen_batch([3, 1, 4, 0], [1, 2, 0, 1], [0, 1, 2, 2], seed=5)
    with torch.no_grad():
        varlen_logits = model(_batch_to_device(batch, device))
        dense_logits = dense_model(_batch_to_device(_pad_varlen_batch(batch), device))

    torch.testing.assert_close(varlen_logits, dense_logits, atol=1e-4, rtol=1e-4)


def test_varlen_class_attention_tail_rejects_talking_heads() -> None:
    """The pack has no talking-heads kernel, so the model fails when it is built, not at its first forward."""
    class_attention = ClassAttentionConfig(heads=2, dim_head=16, talking_heads=True)
    with pytest.raises(ValueError, match="no varlen kernel"):
        _make_class_attention_model(class_attention=class_attention)


@pytest.mark.parametrize("tail_backend, fullgraph", [("triton", True), ("math", False)])
def test_compile_checks_the_kernel_of_the_class_attention_tail(
    monkeypatch: pytest.MonkeyPatch, tail_backend: str, fullgraph: bool
) -> None:
    """Only the triton kernel holds in one graph, so a tail on another kernel turns `fullgraph` off."""
    class_attention = ClassAttentionConfig(heads=2, dim_head=16, varlen_backend=tail_backend)
    model = _make_class_attention_model(class_attention=class_attention)

    # record the kwargs instead of compiling, and restore the global compiler settings afterwards
    compile_kwargs: dict[str, Any] = {}
    monkeypatch.setattr(model, "compile", lambda **kwargs: compile_kwargs.update(kwargs))
    monkeypatch.setattr(torch._inductor.config.triton, "coalesce_tiling_analysis", True)
    monkeypatch.setattr(torch._dynamo.config, "capture_scalar_outputs", False)
    monkeypatch.setattr(torch._dynamo.config, "recompile_limit", 8)

    compile_backbone(model, {"fullgraph": True, "dynamic": True}, recompile_limit=8)
    assert compile_kwargs["fullgraph"] is fullgraph


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the varlen Triton kernel requires CUDA")
@pytest.mark.parametrize(
    "make_model",
    [_make_cross_pool_model, _make_class_attention_model],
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
        batch = _batch_to_device(_make_varlen_batch(*lens, seed=seed), device)
        batch["metadata"]["combined_max_seqlen"] = int(batch["metadata"]["combined_max_seqlen"])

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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="inductor's Triton scheduling requires CUDA")
def test_compiled_backward_with_prepended_tokens() -> None:
    """A `T + B` token stream (packed particles plus one prepended side token per event) compiles
    through dropout, layer scale and norms in the backward. Stock inductor fails with `CantSplit`."""
    from seesawml.models.model_builder import _patch_inductor_divisibility

    _patch_inductor_divisibility()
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the varlen Triton kernel requires CUDA")
def test_varlen_backward_reaches_pairwise_embedder() -> None:
    """The kernel's dbias path must deliver gradients to the pairwise
    embedder through the full varlen model."""
    device = torch.device("cuda")
    model = _make_cross_pool_model().to(device).train()
    batch = _batch_to_device(_make_varlen_batch([3, 1, 4, 2], [1, 2, 0, 1], [0, 1, 2, 2], seed=7), device)

    loss = next(iter(model(batch).values())).square().sum()
    loss.backward()

    for name, p in model.pairwise_embedder.named_parameters():
        assert p.grad is not None, f"no grad for pairwise_embedder.{name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad for pairwise_embedder.{name}"
        assert p.grad.abs().sum() > 0, f"zero grad for pairwise_embedder.{name}"

    for name, p in model.main_encoder.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad for main_encoder.{name}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the varlen Triton kernel requires CUDA")
def test_varlen_per_layer_affine_compiles_and_trains_every_scalar() -> None:
    """With `per_layer_affine` the compiled varlen model matches eager and every scale and shift gets a gradient.

    Muons carry no pair bias here. A shift then moves attention between the biased pairs
    and the muons, instead of adding the same constant to a whole softmax row.
    """
    device = torch.device("cuda")
    model = _make_cross_pool_model(only_modalities=["jets", "electrons"], per_layer_affine=True).to(device).train()
    embedder = model.pairwise_embedder
    assert len(embedder.head_projs) == 1
    assert len(embedder.layer_scales) == len(embedder.layer_shifts) == 2

    batch = _batch_to_device(_make_varlen_batch([3, 1, 4, 2], [1, 2, 0, 1], [0, 1, 2, 2], seed=7), device)
    batch["metadata"]["combined_max_seqlen"] = int(batch["metadata"]["combined_max_seqlen"])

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

    for parameter in [*embedder.layer_scales, *embedder.layer_shifts]:
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().min() > 0.0

    torch._dynamo.reset()
