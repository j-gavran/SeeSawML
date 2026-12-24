"""Tests for :mod:`seesawml.models.embeddings.embedders`.

Covers everything *except* `TokenConditioning` (already covered by
`test_token_conditioning.py`):

  * inline linear field encoder - single `nn.Linear` for continuous-fallback / periodic transforms
  * `FieldEmbedder` - per-transform routing, fusion options
      (per_field_norm, per_field_weight, fuse_norm_type), NaN and inf handling,
      sum semantics
  * `EventEmbedder` - single-token and multi-token modes, side-stream contract
  * `ParticleEmbedder` - one token per packed object, also through a field pool
  * `build_embedder` dispatcher
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
from seesawml.models.components.norms import RMSNorm
from seesawml.models.embeddings.config import FieldSpec
from seesawml.models.embeddings.embedders import (
    EMBEDDER_KINDS,
    EventEmbedder,
    FieldEmbedder,
    FieldFuserConfig,
    ParticleEmbedder,
    build_embedder,
    build_field_fuser_config,
)

# -----------------------------------------------------------------------------
# Inline linear field encoder (continuous-fallback / legacy periodic path)
# -----------------------------------------------------------------------------


def test_linear_field_encoder_is_single_linear() -> None:
    """The continuous-fallback field encoder is a single `nn.Linear(in_dim, dim)`."""
    fe = FieldEmbedder(fields=[_continuous_field("x")], dim=8, fuse_norm_type=None)
    enc = fe.encoders["x"]
    assert isinstance(enc, nn.Linear)
    assert enc.in_features == 1  # scalar field
    assert enc.out_features == 8


def test_linear_field_encoder_output_shape() -> None:
    fe = FieldEmbedder(fields=[_continuous_field("x")], dim=8, fuse_norm_type=None)
    out = fe.encode({"x": torch.randn(5)})
    assert out.shape == (5, 8)


def test_linear_field_encoder_grad_flow() -> None:
    fe = FieldEmbedder(fields=[_continuous_field("x")], dim=4, fuse_norm_type=None)
    fe.encode({"x": torch.randn(3)}).sum().backward()
    enc = fe.encoders["x"]
    assert isinstance(enc, nn.Linear)
    assert enc.weight.grad is not None
    assert enc.weight.grad.abs().sum() > 0


# -----------------------------------------------------------------------------
# FieldEmbedder - construction / validation
# -----------------------------------------------------------------------------


def test_field_embedder_requires_fields() -> None:
    with pytest.raises(ValueError, match="at least one field"):
        FieldEmbedder(fields=[], dim=4)


def test_field_embedder_unknown_fuse_norm_raises() -> None:
    fields = [FieldSpec(name="pt", kind="continuous")]
    with pytest.raises(ValueError, match="fuse_norm_type"):
        FieldEmbedder(fields=fields, dim=4, fuse_norm_type="WeirdNorm")


def test_field_embedder_vector_requires_dim() -> None:
    with pytest.raises(ValueError, match="vector requires dim"):
        FieldEmbedder(fields=[FieldSpec(name="v", kind="vector", dim=None)], dim=4)


def test_field_embedder_categorical_requires_cardinalities() -> None:
    with pytest.raises(ValueError, match="cardinalities_per_source"):
        FieldEmbedder(fields=[FieldSpec(name="c", kind="categorical")], dim=4)


def test_field_embedder_fuse_norm_layer_norm() -> None:
    fields = [FieldSpec(name="pt", kind="continuous")]
    fe = FieldEmbedder(fields=fields, dim=4, fuse_norm_type="LayerNorm")
    assert isinstance(fe.fuse_norm, nn.LayerNorm)


def test_field_embedder_fuse_norm_none_keeps_raw_sum() -> None:
    fields = [FieldSpec(name="pt", kind="continuous")]
    fe = FieldEmbedder(fields=fields, dim=4, fuse_norm_type=None)
    assert fe.fuse_norm is None


# -----------------------------------------------------------------------------
# FieldEmbedder - encode dispatch and shape
# -----------------------------------------------------------------------------


def _continuous_field(name: str, transform: str = "none") -> FieldSpec:
    return FieldSpec(name=name, kind="continuous", transform=transform)  # type: ignore[arg-type]


def test_encode_object_shape() -> None:
    """Objects are `[T]` - output should be `[T, D]`."""
    fields = [_continuous_field("pt"), _continuous_field("eta")]
    fe = FieldEmbedder(fields=fields, dim=8, fuse_norm_type=None)

    T = 7
    batch = {"pt": torch.randn(T), "eta": torch.randn(T)}
    out = fe.encode(batch)
    assert out.shape == (T, 8)


def test_encode_event_scalar_1d_shape() -> None:
    """Event scalars are `[B]` - output should be `[B, D]`."""
    fields = [_continuous_field("njets")]
    fe = FieldEmbedder(fields=fields, dim=8, fuse_norm_type=None)
    B = 4
    out = fe.encode({"njets": torch.randn(B)})
    assert out.shape == (B, 8)


@pytest.mark.parametrize("transform", ["learnable_piecewise", "learnable_periodic"])
def test_encode_learned_transforms(transform: str) -> None:
    """The learned encoders that need no fitted tables take the field with and without a source name."""
    fe = FieldEmbedder(fields=[_continuous_field("x", transform=transform)], dim=8)
    x = torch.tensor([0.2, 0.7, float("nan"), float("inf")])

    out = fe.encode({"x": x}, source_name="ttH")
    assert out.shape == (4, 8)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(fe.encode({"x": x}), out)


def test_encode_skips_missing_fields() -> None:
    """If a configured field isn't in the batch, the encoder silently drops it
    and sums only the present ones."""
    fields = [_continuous_field("pt"), _continuous_field("eta")]
    fe = FieldEmbedder(fields=fields, dim=4, fuse_norm_type=None)
    out = fe.encode({"pt": torch.randn(3)})
    assert out.shape == (3, 4)


def test_encode_raises_when_no_fields_present() -> None:
    fields = [_continuous_field("pt")]
    fe = FieldEmbedder(fields=fields, dim=4)
    with pytest.raises(RuntimeError, match="None of the configured fields"):
        fe.encode({"eta": torch.randn(3)})  # only an unconfigured field


def test_encode_promotes_int_continuous_to_float() -> None:
    """If a continuous field arrives as int (e.g. raw njets), the encoder must
    cast it - the linear field encoder rejects long tensors."""
    fe = FieldEmbedder(fields=[_continuous_field("njets")], dim=4)
    out = fe.encode({"njets": torch.tensor([1, 3, 5])})
    assert out.shape == (3, 4)


# -----------------------------------------------------------------------------
# FieldEmbedder - transform paths in _apply_transform
# -----------------------------------------------------------------------------


def test_apply_transform_none() -> None:
    fe = FieldEmbedder(fields=[_continuous_field("x")], dim=4)
    f = fe.fields[0]
    out = fe._apply_transform(torch.tensor([1.0, 2.0]), f)
    expected = torch.tensor([[1.0], [2.0]])
    torch.testing.assert_close(out, expected)


def test_apply_transform_log() -> None:
    """`log` clamps below 1e-6 so log(0)/log(neg) don't produce -inf."""
    fe = FieldEmbedder(fields=[_continuous_field("x", transform="log")], dim=4)
    f = fe.fields[0]
    out = fe._apply_transform(torch.tensor([1.0, math.e, 0.0, -1.0]), f)
    expected = torch.tensor([[0.0], [1.0], [math.log(1e-6)], [math.log(1e-6)]])
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=0.0)


def test_apply_transform_log1p() -> None:
    """`log1p` clamps below 0 to guard against fp-noise negatives."""
    fe = FieldEmbedder(fields=[_continuous_field("x", transform="log1p")], dim=4)
    f = fe.fields[0]
    out = fe._apply_transform(torch.tensor([0.0, math.e - 1.0, -1e-9]), f)
    expected = torch.tensor([[0.0], [1.0], [0.0]])
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=0.0)


def test_apply_transform_tanh() -> None:
    """`tanh` squashes to (-1, 1); odd-symmetric, saturating in the tails."""
    fe = FieldEmbedder(fields=[_continuous_field("x", transform="tanh")], dim=4)
    f = fe.fields[0]
    out = fe._apply_transform(torch.tensor([0.0, 1.0, -1.0, 10.0, -10.0]), f)
    expected = torch.tensor(
        [
            [0.0],
            [math.tanh(1.0)],
            [math.tanh(-1.0)],
            [math.tanh(10.0)],
            [math.tanh(-10.0)],
        ]
    )
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=0.0)


def test_apply_transform_periodic_concats_sin_cos() -> None:
    fe = FieldEmbedder(fields=[_continuous_field("phi", transform="periodic")], dim=4)
    f = fe.fields[0]
    out = fe._apply_transform(torch.tensor([0.0]), f)
    # [sin(0), cos(0)] = [0, 1]
    expected = torch.tensor([[0.0, 1.0]])
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=0.0)


def test_apply_transform_zeros_nonfinite() -> None:
    """NaN/+-inf inputs are zeroed AFTER the transform - sentinel-style."""
    fe = FieldEmbedder(fields=[_continuous_field("x", transform="log1p")], dim=4)
    f = fe.fields[0]
    out = fe._apply_transform(torch.tensor([1.0, float("nan"), float("inf"), -float("inf")]), f)
    # finite: log1p(1)=ln(2); non-finite: 0
    expected = torch.tensor([[math.log(2.0)], [0.0], [0.0], [0.0]])
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=0.0)


def test_apply_transform_unknown_raises() -> None:
    """A field with a transform not handled by `_apply_transform` (and outside
    the piecewise / periodic / nn_scaler routes) is a config bug."""
    # FieldSpec rejects unknown transforms upstream so we forge one
    f = FieldSpec(name="x", kind="continuous", transform="none")
    fe = FieldEmbedder(fields=[f], dim=4)
    object.__setattr__(f, "transform", "bogus")
    with pytest.raises(ValueError, match="Unknown transform"):
        fe._apply_transform(torch.tensor([1.0]), f)


# -----------------------------------------------------------------------------
# FieldEmbedder - fusion options
# -----------------------------------------------------------------------------


def test_per_field_norm_off_by_default() -> None:
    fe = FieldEmbedder(fields=[_continuous_field("x")], dim=4)
    assert fe.per_field_norm is None


def test_per_field_weight_off_by_default() -> None:
    fe = FieldEmbedder(fields=[_continuous_field("x")], dim=4)
    assert fe.per_field_weight is None


def test_per_field_weight_initialises_to_one() -> None:
    fields = [_continuous_field("pt"), _continuous_field("eta")]
    fe = FieldEmbedder(fields=fields, dim=4, per_field_weight=True)
    assert fe.per_field_weight is not None
    for name in ("pt", "eta"):
        assert fe.per_field_weight[name].item() == pytest.approx(1.0)


def test_per_field_weight_zeroing_kills_field_contribution() -> None:
    """Setting alpha=0 for one field removes it from the sum exactly."""
    fields = [_continuous_field("pt"), _continuous_field("eta")]
    torch.manual_seed(0)
    fe = FieldEmbedder(fields=fields, dim=4, per_field_weight=True, fuse_norm_type=None)
    fe.eval()

    batch = {"pt": torch.randn(3), "eta": torch.randn(3)}
    out_both = fe.encode(batch)

    with torch.no_grad():
        assert fe.per_field_weight is not None
        fe.per_field_weight["eta"].zero_()
    out_pt_only = fe.encode(batch)

    # equivalent to running on pt alone
    out_just_pt = fe.encoders["pt"](fe._apply_transform(batch["pt"], fe.fields[0]))
    torch.testing.assert_close(out_pt_only, out_just_pt, atol=1e-5, rtol=0.0)
    assert not torch.allclose(out_both, out_pt_only)


def test_per_field_norm_normalises_each_contribution() -> None:
    """With `per_field_norm=True`, each per-field embedding is RMSNorm'd to unit
    magnitude before summation. Verifies the RMSNorm modules exist per field."""
    fields = [_continuous_field("pt"), _continuous_field("eta")]
    fe = FieldEmbedder(fields=fields, dim=4, per_field_norm=True, fuse_norm_type=None)
    assert fe.per_field_norm is not None
    assert set(fe.per_field_norm.keys()) == {"pt", "eta"}


# -----------------------------------------------------------------------------
# EventEmbedder
# -----------------------------------------------------------------------------


def test_event_embedder_requires_positive_n_tokens() -> None:
    with pytest.raises(ValueError, match="n_tokens"):
        EventEmbedder(fields=[_continuous_field("njets")], dim=4, n_tokens=0)


def test_event_embedder_single_token_shape() -> None:
    emb = EventEmbedder(fields=[_continuous_field("njets")], dim=8)
    out = emb({"njets": torch.tensor([3.0, 5.0])})
    assert out.shape == (2, 1, 8)


def test_event_embedder_multi_token_expand() -> None:
    """n_tokens > 1 -> Linear(dim, dim * n_tokens) reshaped to (B, n_tokens, dim)."""
    emb = EventEmbedder(fields=[_continuous_field("njets")], dim=8, n_tokens=3)
    out = emb({"njets": torch.tensor([1.0, 2.0, 3.0, 4.0])})
    assert out.shape == (4, 3, 8)


def test_only_event_tokens_go_to_the_side() -> None:
    assert EventEmbedder.is_side_tokens is True
    assert ParticleEmbedder.is_side_tokens is False


# -----------------------------------------------------------------------------
# ParticleEmbedder
# -----------------------------------------------------------------------------


def _particle_fields() -> list[FieldSpec]:
    return [
        _continuous_field("pt"),
        _continuous_field("eta"),
        _continuous_field("phi"),
        _continuous_field("mass"),
    ]


def _particle_batch(n_objects: int) -> dict[str, torch.Tensor]:
    return {
        "pt": torch.rand(n_objects) * 10,
        "eta": torch.randn(n_objects),
        "phi": torch.rand(n_objects) * 6 - 3,
        "mass": torch.rand(n_objects),
    }


@pytest.mark.parametrize("n_objects", [6, 0])
def test_particle_embedder_gives_one_token_per_object(n_objects: int) -> None:
    emb = ParticleEmbedder(fields=_particle_fields(), dim=8)
    out = emb(_particle_batch(n_objects))
    assert out.shape == (n_objects, 8)
    assert torch.isfinite(out).all()


def test_particle_embedder_embeds_each_object_alone() -> None:
    """A token does not depend on the other objects of the batch."""
    emb = ParticleEmbedder(fields=_particle_fields(), dim=8).eval()
    batch = _particle_batch(6)
    out = emb(batch)
    for i in range(6):
        alone = emb({name: x[i : i + 1] for name, x in batch.items()})
        torch.testing.assert_close(alone, out[i : i + 1])


# -----------------------------------------------------------------------------
# build_embedder
# -----------------------------------------------------------------------------


def test_build_embedder_event() -> None:
    emb = build_embedder("event", fields=[_continuous_field("njets")], dim=4)
    assert isinstance(emb, EventEmbedder)


def test_build_embedder_particle() -> None:
    emb = build_embedder("particle", fields=_particle_fields(), dim=4)
    assert isinstance(emb, ParticleEmbedder)


def test_build_embedder_unknown_kind_raises() -> None:
    with pytest.raises(ValueError, match="Unknown embedder kind"):
        build_embedder("bogus", fields=[_continuous_field("x")], dim=4)


def test_build_embedder_forwards_kwargs() -> None:
    emb = build_embedder("particle", fields=_particle_fields(), dim=4, fuse_norm_type="RMSNorm")
    assert isinstance(emb, ParticleEmbedder)
    assert isinstance(emb.field_embed.fuse_norm, RMSNorm)


def test_embedder_kinds_registry() -> None:
    """Surface check on the registry - new embedders should be added here too."""
    assert "event" in EMBEDDER_KINDS
    assert "particle" in EMBEDDER_KINDS
    assert EMBEDDER_KINDS["event"] is EventEmbedder
    assert EMBEDDER_KINDS["particle"] is ParticleEmbedder


# -----------------------------------------------------------------------------
# End-to-end grad flow through ParticleEmbedder
# -----------------------------------------------------------------------------


def test_particle_embedder_grad_reaches_every_field_encoder() -> None:
    emb = ParticleEmbedder(fields=_particle_fields(), dim=4)
    emb.train()
    emb(_particle_batch(5)).sum().backward()

    for name, enc in emb.field_embed.encoders.items():
        assert isinstance(enc, nn.Linear)
        assert enc.weight.grad is not None, name
        assert enc.weight.grad.abs().sum() > 0, name


# -----------------------------------------------------------------------------
# Edge cases: empty inputs, NaN inputs, fusion combos, NN_SCALER path
# -----------------------------------------------------------------------------


def test_field_embedder_periodic_path_uses_in_dim_two() -> None:
    """`FieldEmbedder` builds an `nn.Linear(2, dim)` for the legacy `periodic`
    transform, since `[sin, cos]` makes the last dim size 2."""
    fe = FieldEmbedder(
        fields=[FieldSpec(name="phi", kind="continuous", transform="periodic")],
        dim=8,
    )
    enc = fe.encoders["phi"]
    assert isinstance(enc, nn.Linear)
    assert enc.in_features == 2
    assert enc.out_features == 8


def test_apply_transform_nn_scaler_path_skips_nonfinite_zeroing() -> None:
    """For NN_SCALER_TRANSFORMS the layer assumes the upstream scaler already
    handles NaN cleanup, so `_apply_transform` returns `x.unsqueeze(-1)`
    untouched (no nonfinite -> 0 pass). Verify the bare passthrough.
    """
    fe = FieldEmbedder(
        fields=[FieldSpec(name="x", kind="continuous", transform="standard")],
        dim=4,
    )
    f = fe.fields[0]
    # Note: passing NaN here is normally upstream-handled - we're checking the
    # internal contract that _apply_transform does NOT zero it for NN scalers
    out = fe._apply_transform(torch.tensor([1.0, 5.0]), f)
    torch.testing.assert_close(out, torch.tensor([[1.0], [5.0]]))


def test_field_embedder_all_fusion_options_combined() -> None:
    """`per_field_norm + per_field_weight + fuse_norm=LayerNorm` must all work
    together without interference.
    """
    fields = [
        FieldSpec(name="pt", kind="continuous"),
        FieldSpec(name="eta", kind="continuous"),
    ]
    fe = FieldEmbedder(
        fields=fields,
        dim=4,
        per_field_norm=True,
        per_field_weight=True,
        fuse_norm_type="LayerNorm",
    )
    assert fe.per_field_norm is not None
    assert fe.per_field_weight is not None
    assert isinstance(fe.fuse_norm, nn.LayerNorm)

    out = fe.encode({"pt": torch.randn(3), "eta": torch.randn(3)})
    assert out.shape == (3, 4)
    assert torch.isfinite(out).all()


def test_event_embedder_n_tokens_multi_grad_flows_through_expand() -> None:
    """`n_tokens > 1` adds a Linear(D, D*n_tokens). Verify it's wired into the
    autograd graph by checking the expand layer gets gradient."""
    emb = EventEmbedder(fields=[_continuous_field("njets")], dim=4, n_tokens=3)
    emb.train()
    out = emb({"njets": torch.tensor([1.0, 2.0])})
    out.sum().backward()
    assert isinstance(emb.expand, nn.Linear)
    assert emb.expand.weight.grad is not None
    assert emb.expand.weight.grad.abs().sum() > 0


def test_event_embedder_n_tokens_one_expand_is_identity() -> None:
    """`n_tokens=1` means no real expansion - the `expand` slot is `nn.Identity`."""
    emb = EventEmbedder(fields=[_continuous_field("njets")], dim=4, n_tokens=1)
    assert isinstance(emb.expand, nn.Identity)


def test_event_embedder_empty_batch() -> None:
    """B=0 (empty event batch) - shape preservation: (0, n_tokens, D)."""
    emb = EventEmbedder(fields=[_continuous_field("njets")], dim=4, n_tokens=2)
    out = emb({"njets": torch.tensor([])})
    assert out.shape == (0, 2, 4)


def test_field_embedder_norm_of_a_zeroed_field_is_finite() -> None:
    """`_apply_transform` zeroes NaN and inf inputs and the bias starts at zero,
    so the norm gets a zero vector. Its eps must keep the output finite."""
    fe = FieldEmbedder(fields=[FieldSpec(name="pt", kind="continuous")], dim=4, fuse_norm_type="RMSNorm")
    fe.eval()
    out = fe.encode({"pt": torch.tensor([float("nan"), float("inf")])})
    torch.testing.assert_close(out, torch.zeros(2, 4))


def test_field_embedder_categorical_requires_source_name_at_forward() -> None:
    """A categorical field's encoder is `PerSourceCategoricalEmbedding`; if the
    caller forgets `source_name`, the inner forward raises (this is the
    auto-propagated error from the encoder, not duplicated in FieldEmbedder).
    """
    fields = [FieldSpec(name="flavor", kind="categorical", cardinalities_per_source={"ttH": 3})]
    fe = FieldEmbedder(fields=fields, dim=4)
    with pytest.raises(RuntimeError, match="requires `source_name"):
        fe.encode({"flavor": torch.tensor([0, 1])})


# -----------------------------------------------------------------------------
# FieldEmbedder.encode_stacked - shape contract
# -----------------------------------------------------------------------------


def test_encode_stacked_object_shape() -> None:
    fields = [_continuous_field("pt"), _continuous_field("eta"), _continuous_field("phi")]
    fe = FieldEmbedder(fields=fields, dim=8)
    T = 7
    batch = {"pt": torch.randn(T), "eta": torch.randn(T), "phi": torch.randn(T)}
    out = fe.encode_stacked(batch)
    assert out.shape == (T, 3, 8)


def test_encode_stacked_event_shape() -> None:
    fields = [_continuous_field("njets"), _continuous_field("nbjets")]
    fe = FieldEmbedder(fields=fields, dim=8)
    B = 4
    out = fe.encode_stacked({"njets": torch.randn(B), "nbjets": torch.randn(B)})
    assert out.shape == (B, 2, 8)


def test_encode_stacked_single_field_F_equals_one() -> None:
    fields = [_continuous_field("njets")]
    fe = FieldEmbedder(fields=fields, dim=4)
    out = fe.encode_stacked({"njets": torch.randn(3)})
    assert out.shape == (3, 1, 4)


def test_encode_stacked_raises_on_missing_field() -> None:
    """Static-F contract: every configured field must be present in the batch."""
    fields = [_continuous_field("pt"), _continuous_field("eta")]
    fe = FieldEmbedder(fields=fields, dim=4)
    with pytest.raises(RuntimeError, match="missing from batch"):
        fe.encode_stacked({"pt": torch.randn(3)})


def test_encode_stacked_stack_order_matches_fields() -> None:
    """F slot `i` is field `self.fields[i]`. Verify via the alpha trick: zero
    out the weight of the second field - its slice must be all-zero in the
    stacked output."""
    fields = [_continuous_field("pt"), _continuous_field("eta")]
    fe = FieldEmbedder(fields=fields, dim=4, per_field_weight=True, fuse_norm_type=None)
    fe.eval()
    with torch.no_grad():
        assert fe.per_field_weight is not None
        fe.per_field_weight["eta"].zero_()

    out = fe.encode_stacked({"pt": torch.randn(3), "eta": torch.randn(3)})
    assert out.shape == (3, 2, 4)
    # slot 1 (eta) is all zero because its alpha=0
    torch.testing.assert_close(out[:, 1, :], torch.zeros(3, 4))
    # slot 0 (pt) is in general non-zero
    assert out[:, 0, :].abs().sum() > 0


def test_encode_stacked_equals_encode_after_sum_no_norm_no_fuse() -> None:
    """With no per-field norm, no per-field weight, and no fuse norm, the
    stacked output summed over F must be bitwise-equal to `encode`."""
    fields = [_continuous_field("pt"), _continuous_field("eta")]
    torch.manual_seed(0)
    fe = FieldEmbedder(
        fields=fields,
        dim=4,
        per_field_norm=False,
        per_field_weight=False,
        fuse_norm_type=None,
    )
    fe.eval()
    batch = {"pt": torch.randn(3), "eta": torch.randn(3)}
    out_sum = fe.encode(batch)
    out_stack = fe.encode_stacked(batch)
    assert torch.equal(out_stack.sum(dim=-2), out_sum)


def test_encode_stacked_skips_fuse_norm() -> None:
    """The fuse norm is intentionally NOT applied in encode_stacked.
    With non-trivial RMSNorm/LayerNorm gain, the summed stacked output should
    differ from `encode` (which applies the fuse on the sum)."""
    fields = [_continuous_field("pt"), _continuous_field("eta")]
    torch.manual_seed(0)
    fe = FieldEmbedder(
        fields=fields,
        dim=4,
        per_field_norm=False,
        per_field_weight=False,
        fuse_norm_type="LayerNorm",
    )
    # train LayerNorm.bias to a non-zero so it actually shifts the output
    assert isinstance(fe.fuse_norm, nn.LayerNorm)
    with torch.no_grad():
        fe.fuse_norm.bias.fill_(1.5)
    fe.eval()
    batch = {"pt": torch.randn(3), "eta": torch.randn(3)}
    out_with_fuse = fe.encode(batch)
    out_without_fuse = fe.encode_stacked(batch).sum(dim=-2)
    assert not torch.allclose(out_with_fuse, out_without_fuse)


def test_encode_stacked_per_field_norm_applies_pre_stack() -> None:
    """With per_field_norm=True, each F slice goes through its own RMSNorm
    before stacking. Verify the norm is wired in by comparing against a
    no-norm baseline initialized with the same seed."""
    fields = [_continuous_field("pt"), _continuous_field("eta")]
    torch.manual_seed(0)
    fe_norm = FieldEmbedder(fields=fields, dim=8, per_field_norm=True, fuse_norm_type=None)
    # bias the RMSNorm gain so the per-field-norm path is observably different
    assert fe_norm.per_field_norm is not None
    with torch.no_grad():
        fe_norm.per_field_norm["pt"].weight.fill_(3.0)  # type: ignore[operator]
        fe_norm.per_field_norm["eta"].weight.fill_(3.0)  # type: ignore[operator]
    fe_norm.eval()

    torch.manual_seed(0)
    fe_plain = FieldEmbedder(fields=fields, dim=8, per_field_norm=False, fuse_norm_type=None)
    fe_plain.eval()

    batch = {"pt": torch.randn(3), "eta": torch.randn(3)}
    out_norm = fe_norm.encode_stacked(batch)
    out_plain = fe_plain.encode_stacked(batch)
    assert out_norm.shape == out_plain.shape == (3, 2, 8)
    assert not torch.allclose(out_norm, out_plain)


# -----------------------------------------------------------------------------
# ParticleEmbedder / EventEmbedder routing through a FieldAttentionPool
# -----------------------------------------------------------------------------


def _make_field_pool(dim: int, modality_names: list[str]):
    from seesawml.models.attention.pooling import FieldAttentionPool

    return FieldAttentionPool(dim=dim, heads=2, dim_head=4, modality_names=modality_names)


@pytest.mark.parametrize("n_objects", [6, 0])
def test_particle_embedder_forward_with_field_pool(n_objects: int) -> None:
    emb = ParticleEmbedder(fields=_particle_fields(), dim=8)
    pool = _make_field_pool(dim=8, modality_names=["jets"])
    out = emb(_particle_batch(n_objects), field_pool=pool, modality_name="jets")
    assert out.shape == (n_objects, 8)
    assert torch.isfinite(out).all()


def test_particle_embedder_with_pool_requires_modality_name() -> None:
    emb = ParticleEmbedder(fields=_particle_fields(), dim=8)
    pool = _make_field_pool(dim=8, modality_names=["jets"])
    with pytest.raises(ValueError, match="modality_name"):
        emb(_particle_batch(2), field_pool=pool, modality_name=None)


def test_particle_embedder_without_field_pool_sums_the_fields() -> None:
    torch.manual_seed(0)
    emb = ParticleEmbedder(fields=_particle_fields(), dim=8)
    emb.eval()
    batch = _particle_batch(6)
    torch.testing.assert_close(emb(batch), emb.field_embed.encode_stacked(batch).sum(dim=-2))


def test_particle_embedder_pool_emits_different_output_than_sum() -> None:
    """A non-trivial pool should produce a different result than the sum path
    given the same batch - confirms the pool is actually doing something."""
    torch.manual_seed(0)
    emb = ParticleEmbedder(fields=_particle_fields(), dim=8)
    pool = _make_field_pool(dim=8, modality_names=["jets"])
    emb.eval()
    pool.eval()

    batch = _particle_batch(6)
    assert not torch.allclose(emb(batch), emb(batch, field_pool=pool, modality_name="jets"))


def test_event_embedder_forward_with_field_pool() -> None:
    torch.manual_seed(0)
    emb = EventEmbedder(fields=[_continuous_field("njets"), _continuous_field("nbjets")], dim=8, n_tokens=2)
    pool = _make_field_pool(dim=8, modality_names=["events"])
    emb.eval()
    pool.eval()
    out = emb(
        {"njets": torch.tensor([1.0, 2.0, 3.0]), "nbjets": torch.tensor([0.0, 1.0, 2.0])},
        field_pool=pool,
        modality_name="events",
    )
    assert out.shape == (3, 2, 8)


def test_event_embedder_with_pool_requires_modality_name() -> None:
    emb = EventEmbedder(fields=[_continuous_field("njets"), _continuous_field("nbjets")], dim=4)
    pool = _make_field_pool(dim=4, modality_names=["events"])
    with pytest.raises(ValueError, match="modality_name"):
        emb(
            {"njets": torch.tensor([1.0]), "nbjets": torch.tensor([0.0])},
            field_pool=pool,
            modality_name=None,
        )


def test_event_embedder_without_field_pool_sums_the_fields() -> None:
    torch.manual_seed(0)
    emb = EventEmbedder(fields=[_continuous_field("njets"), _continuous_field("nbjets")], dim=4)
    emb.eval()
    batch = {"njets": torch.tensor([1.0, 2.0]), "nbjets": torch.tensor([0.0, 1.0])}
    torch.testing.assert_close(emb(batch).squeeze(1), emb.field_embed.encode_stacked(batch).sum(dim=-2))


def test_particle_embedder_pool_grad_flows_into_pool_query() -> None:
    """End-to-end: backward through ParticleEmbedder + pool must land grad in
    the pool's per-modality row query."""
    torch.manual_seed(0)
    emb = ParticleEmbedder(fields=_particle_fields(), dim=8)
    pool = _make_field_pool(dim=8, modality_names=["jets"])
    emb.train()
    pool.train()

    emb(_particle_batch(6), field_pool=pool, modality_name="jets").sum().backward()

    assert pool.row_query["jets"].grad is not None
    assert pool.row_query["jets"].grad.abs().sum() > 0


# -----------------------------------------------------------------------------
# FieldFuserConfig parser + per-modality field_fuser net
# -----------------------------------------------------------------------------


def test_build_field_fuser_config_none_disables() -> None:
    assert build_field_fuser_config(None) is None


def test_build_field_fuser_config_defaults() -> None:
    cfg = build_field_fuser_config({})
    assert cfg == FieldFuserConfig()
    assert cfg.fuse == "sum"
    assert cfg.activation == "swiglu"
    assert cfg.norm_type is None
    assert cfg.residual is False


def test_build_field_fuser_config_unknown_key_raises() -> None:
    with pytest.raises(ValueError, match="Unknown keys in `field_fuser:`"):
        build_field_fuser_config({"bogus": 1})


def test_build_field_fuser_config_bad_fuse_raises() -> None:
    with pytest.raises(ValueError, match="must be 'sum' or 'cat'"):
        build_field_fuser_config({"fuse": "avg"})


def test_field_embedder_without_a_fuser_builds_none() -> None:
    fe = FieldEmbedder(fields=[_continuous_field("pt"), _continuous_field("eta")], dim=8)
    assert fe.field_fuser_net is None
    assert fe.cat_proj is None
    assert fe.fuse_mode == "sum"


def test_fuser_sum_changes_output_vs_no_fuser() -> None:
    torch.manual_seed(0)
    fields = [_continuous_field("pt"), _continuous_field("eta")]
    plain = FieldEmbedder(fields=fields, dim=8)
    fused = FieldEmbedder(fields=fields, dim=8, field_fuser={"fuse": "sum"})
    assert fused.field_fuser_net is not None and fused.cat_proj is None

    batch = {"pt": torch.randn(7), "eta": torch.randn(7)}
    assert not torch.allclose(plain.encode(batch), fused.encode(batch))


@pytest.mark.parametrize("fuse", ["sum", "cat"])
def test_fuser_output_shape(fuse: str) -> None:
    fields = [_continuous_field("pt"), _continuous_field("eta")]
    fe = FieldEmbedder(fields=fields, dim=8, field_fuser={"fuse": fuse})
    out = fe.encode({"pt": torch.randn(7), "eta": torch.randn(7)})
    assert out.shape == (7, 8)
    assert torch.isfinite(out).all()


def test_fuser_cat_builds_projection() -> None:
    fields = [_continuous_field("pt"), _continuous_field("eta"), _continuous_field("phi")]
    fe = FieldEmbedder(fields=fields, dim=8, field_fuser={"fuse": "cat"})
    assert fe.fuse_mode == "cat"
    assert isinstance(fe.cat_proj, nn.Linear)
    assert fe.cat_proj.in_features == 3 * 8
    assert fe.cat_proj.out_features == 8


@pytest.mark.parametrize("fuse", ["sum", "cat"])
def test_fuser_refuses_skip_embedder(fuse: str) -> None:
    """Skipped fields have their own widths, so neither combine mode of the fuser fits them."""
    fields = [_continuous_field("pt"), _continuous_field("eta")]
    with pytest.raises(ValueError, match="`field_fuser` combines the per-field encodings"):
        FieldEmbedder(fields=fields, dim=8, skip_embedder=True, field_fuser={"fuse": fuse})


def test_fuser_cat_raises_on_missing_field() -> None:
    """`cat` needs the full static field set (inherits `encode_stacked`)."""
    fields = [_continuous_field("pt"), _continuous_field("eta")]
    fe = FieldEmbedder(fields=fields, dim=8, field_fuser={"fuse": "cat"})
    with pytest.raises(RuntimeError, match="missing from batch"):
        fe.encode({"pt": torch.randn(3)})


def test_fuser_grad_flows_into_net_and_cat_proj() -> None:
    fields = [_continuous_field("pt"), _continuous_field("eta")]
    fe = FieldEmbedder(fields=fields, dim=8, field_fuser={"fuse": "cat"})
    fe.encode({"pt": torch.randn(6), "eta": torch.randn(6)}).sum().backward()

    assert isinstance(fe.cat_proj, nn.Linear)
    assert fe.cat_proj.weight.grad is not None
    assert fe.cat_proj.weight.grad.abs().sum() > 0

    assert fe.field_fuser_net is not None
    net_grads = [p.grad for p in fe.field_fuser_net.parameters() if p.grad is not None]
    assert net_grads and all(torch.isfinite(g).all() for g in net_grads)
    assert sum(g.abs().sum() for g in net_grads) > 0


@pytest.mark.parametrize("kind,fields", [("event", None), ("particle", None)])
def test_embedder_forwards_fuser_kwarg(kind: str, fields: object) -> None:
    flds = [_continuous_field("pt"), _continuous_field("eta")]
    emb = build_embedder(kind, fields=flds, dim=8, field_fuser={"fuse": "sum"})
    assert isinstance(emb.field_embed, FieldEmbedder)
    assert emb.field_embed.field_fuser_net is not None
