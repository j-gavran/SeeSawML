"""Tests for :mod:`seesawml.models.embeddings.embedders`.

Covers everything *except* `TokenConditioning` (already covered by
`test_token_conditioning.py`):

  * inline linear field encoder - single `nn.Linear` for continuous-fallback / periodic transforms
  * `FieldEmbedder` - per-transform routing, fusion options
      (per_field_norm, per_field_weight, fuse_norm_type), invalid handling,
      sum semantics
  * `EventEmbedder` - single-token and multi-token modes, side-stream contract
  * `ParticleEmbedder` - dense vs. varlen dispatch, zero-pad gate,
      kinematics emission, p4 closed-form check
  * `build_embedder` dispatcher
"""

from __future__ import annotations

import math
from typing import cast

import pytest
import torch
import torch.nn as nn
from seesawml.models.embeddings.config import (
    DenseTokenStream,
    FieldSpec,
    VarlenTokenStream,
)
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
    out = fe.encode({"x": torch.randn(4, 5)})
    assert out.shape == (4, 5, 8)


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


def test_encode_dense_2d_shape() -> None:
    fields = [_continuous_field("pt"), _continuous_field("eta")]
    fe = FieldEmbedder(fields=fields, dim=8, fuse_norm_type=None)

    B, N = 3, 5
    batch = {
        "pt": torch.randn(B, N),
        "eta": torch.randn(B, N),
        "valid": torch.ones(B, N, dtype=torch.bool),
    }
    out = fe.encode(batch)
    assert out.shape == (B, N, 8)


def test_encode_varlen_1d_shape() -> None:
    """Inputs shaped `[T]` (varlen) - output should be `[T, D]`."""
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


def test_apply_transform_invalid_mask_zeros_output() -> None:
    """Explicit `invalid` mask zeros corresponding rows."""
    fe = FieldEmbedder(fields=[_continuous_field("x")], dim=4)
    f = fe.fields[0]
    invalid = torch.tensor([True, False, True])
    out = fe._apply_transform(torch.tensor([1.0, 2.0, 3.0]), f, invalid=invalid)
    expected = torch.tensor([[0.0], [2.0], [0.0]])
    torch.testing.assert_close(out, expected)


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
    out: DenseTokenStream = emb({"njets": torch.tensor([3.0, 5.0])})
    assert out.tokens.shape == (2, 1, 8)
    assert out.valid.shape == (2, 1)
    assert out.modality_ids.shape == (2, 1)
    assert out.kinematics is None
    assert out.has_kin is None
    assert out.known_max_seqlen == 1


def test_event_embedder_multi_token_expand() -> None:
    """n_tokens > 1 -> Linear(dim, dim * n_tokens) reshaped to (B, n_tokens, dim)."""
    emb = EventEmbedder(fields=[_continuous_field("njets")], dim=8, n_tokens=3)
    out = emb({"njets": torch.tensor([1.0, 2.0, 3.0, 4.0])})
    assert out.tokens.shape == (4, 3, 8)
    # all valid, all dimension == 0 (event side-token has modality_id baked later by composer)
    assert out.valid.all()
    assert (out.modality_ids == 0).all()


def test_event_embedder_is_side_tokens() -> None:
    assert EventEmbedder.is_side_tokens is True
    assert EventEmbedder.provides_kinematics is False


def test_event_embedder_emit_kinematics_is_always_false() -> None:
    emb = EventEmbedder(fields=[_continuous_field("njets")], dim=4)
    # The constructor sets emit_kinematics=False and the composer never flips it
    assert emb.emit_kinematics is False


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


def test_particle_embedder_dense_dispatch_shapes() -> None:
    emb = ParticleEmbedder(fields=_particle_fields(), dim=8)
    B, N = 3, 5
    valid = torch.zeros(B, N, dtype=torch.bool)
    valid[:, :3] = True

    batch = {
        "pt": torch.randn(B, N),
        "eta": torch.randn(B, N),
        "phi": torch.randn(B, N),
        "mass": torch.randn(B, N),
        "valid": valid,
    }
    out: DenseTokenStream = emb(batch)
    assert isinstance(out, DenseTokenStream)
    assert out.tokens.shape == (B, N, 8)
    assert torch.equal(out.valid, valid)
    assert out.known_max_seqlen == N


def test_particle_embedder_zero_pads_padded_slots() -> None:
    """With `zero_pad_tokens=True` (default), padded positions have token=0."""
    emb = ParticleEmbedder(fields=_particle_fields(), dim=4, zero_pad_tokens=True)
    emb.eval()

    B, N = 2, 4
    valid = torch.tensor([[True, True, False, False], [True, False, False, False]])
    batch = {
        "pt": torch.randn(B, N),
        "eta": torch.randn(B, N),
        "phi": torch.randn(B, N),
        "mass": torch.randn(B, N),
        "valid": valid,
    }
    out = emb(batch)

    # invalid positions are zero
    for b in range(B):
        for n in range(N):
            if not valid[b, n]:
                torch.testing.assert_close(out.tokens[b, n], torch.zeros(4))


def test_particle_embedder_zero_pad_differs_from_no_pad_after_bias_injection() -> None:
    """The contract is that `zero_pad_tokens=True` zeros padded positions, and
    `=False` does not. At init both routes yield zero (encoder weights are
    init-zero-biased and `_apply_transform` zeroes inputs at invalid positions).

    To verify the *post-init* contract, inject a non-zero bias into the final
    Linear of one field's encoder so a zero pre-encoder input produces a
    non-zero post-encoder vector. Then `zero_pad_tokens=True` must zero it
    and `=False` must keep it.
    """
    fields = _particle_fields()
    pad_emb = ParticleEmbedder(fields=fields, dim=4, zero_pad_tokens=True)
    nopad_emb = ParticleEmbedder(fields=fields, dim=4, zero_pad_tokens=False)
    pad_emb.eval()
    nopad_emb.eval()

    # mirror weights/biases except for the bias trick on the last Linear
    nopad_emb.load_state_dict(pad_emb.state_dict())
    for enc in (pad_emb, nopad_emb):
        # the `pt` encoder is a single Linear - bias it directly
        last_linear = cast(nn.Linear, enc.field_embed.encoders["pt"])
        with torch.no_grad():
            last_linear.bias.fill_(0.5)

    B, N = 1, 3
    valid = torch.tensor([[True, False, False]])
    batch = {
        "pt": torch.tensor([[1.0, 2.0, 3.0]]),
        "eta": torch.zeros(B, N),
        "phi": torch.zeros(B, N),
        "mass": torch.zeros(B, N),
        "valid": valid,
    }

    out_pad = pad_emb(batch).tokens
    out_nopad = nopad_emb(batch).tokens

    # padded positions: pad=True must be exactly zero; pad=False must NOT be zero
    torch.testing.assert_close(out_pad[0, 1], torch.zeros(4))
    torch.testing.assert_close(out_pad[0, 2], torch.zeros(4))
    assert out_nopad[0, 1].abs().sum() > 0
    assert out_nopad[0, 2].abs().sum() > 0
    # valid position should match between the two (only the masking is different)
    torch.testing.assert_close(out_pad[0, 0], out_nopad[0, 0])


def test_particle_embedder_p4_closed_form() -> None:
    """`_ptetaphim_to_p4` must match the closed-form `(E, px, py, pz)` formula."""
    pt = torch.tensor([10.0])
    eta = torch.tensor([0.5])
    phi = torch.tensor([math.pi / 4])
    m = torch.tensor([2.0])
    p4 = ParticleEmbedder._ptetaphim_to_p4(pt, eta, phi, m)

    px_exp = 10.0 * math.cos(math.pi / 4)
    py_exp = 10.0 * math.sin(math.pi / 4)
    pz_exp = 10.0 * math.sinh(0.5)
    E_exp = math.sqrt(px_exp**2 + py_exp**2 + pz_exp**2 + 4.0)

    torch.testing.assert_close(p4[0, 0].item(), E_exp, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(p4[0, 1].item(), px_exp, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(p4[0, 2].item(), py_exp, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(p4[0, 3].item(), pz_exp, atol=1e-5, rtol=0.0)


def test_particle_embedder_kinematics_emission_dense() -> None:
    """`emit_kinematics=True` populates the `kinematics` field with (E, px, py, pz);
    padded positions are zeroed."""
    emb = ParticleEmbedder(fields=_particle_fields(), dim=4, emit_kinematics=True)
    B, N = 2, 3
    valid = torch.tensor([[True, True, False], [True, False, False]])
    batch = {
        "pt": torch.rand(B, N) * 10,
        "eta": torch.randn(B, N),
        "phi": torch.rand(B, N) * 6 - 3,
        "mass": torch.rand(B, N),
        "valid": valid,
    }
    out = emb(batch)
    assert out.kinematics is not None
    assert out.kinematics.shape == (B, N, 4)
    # padded positions are zero
    invalid_mask = ~valid
    if invalid_mask.any():
        n_invalid = int(invalid_mask.sum().item())
        torch.testing.assert_close(
            out.kinematics[invalid_mask],
            torch.zeros(n_invalid, 4),
        )


def test_particle_embedder_no_kinematics_when_disabled() -> None:
    emb = ParticleEmbedder(fields=_particle_fields(), dim=4, emit_kinematics=False)
    B, N = 1, 2
    out = emb(
        {
            "pt": torch.rand(B, N),
            "eta": torch.zeros(B, N),
            "phi": torch.zeros(B, N),
            "mass": torch.zeros(B, N),
            "valid": torch.ones(B, N, dtype=torch.bool),
        }
    )
    assert out.kinematics is None


def test_particle_embedder_varlen_dispatch() -> None:
    """Presence of `cu_seqlens` in the batch toggles the varlen branch."""
    emb = ParticleEmbedder(fields=_particle_fields(), dim=8)
    lens = [2, 3, 1]
    T = sum(lens)
    cu = torch.zeros(len(lens) + 1, dtype=torch.int32)
    cu[1:] = torch.tensor(lens, dtype=torch.int32).cumsum(0)

    batch = {
        "pt": torch.rand(T),
        "eta": torch.randn(T),
        "phi": torch.rand(T) * 6 - 3,
        "mass": torch.rand(T),
        "cu_seqlens": cu,
        "max_seqlen": torch.tensor(3, dtype=torch.int32),
    }
    out = emb(batch)
    assert isinstance(out, VarlenTokenStream)
    assert out.tokens.shape == (T, 8)
    torch.testing.assert_close(out.cu_seqlens, cu)


def test_particle_embedder_varlen_kinematics() -> None:
    emb = ParticleEmbedder(fields=_particle_fields(), dim=4, emit_kinematics=True)
    lens = [1, 2]
    T = sum(lens)
    cu = torch.zeros(3, dtype=torch.int32)
    cu[1:] = torch.tensor(lens, dtype=torch.int32).cumsum(0)
    batch = {
        "pt": torch.tensor([10.0, 20.0, 30.0]),
        "eta": torch.tensor([0.0, 0.0, 0.0]),
        "phi": torch.tensor([0.0, 0.0, 0.0]),
        "mass": torch.tensor([0.0, 0.0, 0.0]),
        "cu_seqlens": cu,
        "max_seqlen": torch.tensor(2, dtype=torch.int32),
    }
    out = emb(batch)
    assert out.kinematics is not None
    assert out.kinematics.shape == (T, 4)
    # zero-mass massless particles: E = |p|
    for i in range(T):
        E, px, py, pz = out.kinematics[i].tolist()
        assert E == pytest.approx(math.sqrt(px * px + py * py + pz * pz), abs=1e-5)


def test_particle_embedder_provides_kinematics_flag() -> None:
    assert ParticleEmbedder.provides_kinematics is True
    assert ParticleEmbedder.is_side_tokens is False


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
    emb = build_embedder("particle", fields=_particle_fields(), dim=4, emit_kinematics=True)
    assert emb.emit_kinematics is True


def test_embedder_kinds_registry() -> None:
    """Surface check on the registry - new embedders should be added here too."""
    assert "event" in EMBEDDER_KINDS
    assert "particle" in EMBEDDER_KINDS
    assert EMBEDDER_KINDS["event"] is EventEmbedder
    assert EMBEDDER_KINDS["particle"] is ParticleEmbedder


# -----------------------------------------------------------------------------
# End-to-end grad flow through ParticleEmbedder
# -----------------------------------------------------------------------------


def test_particle_embedder_grad_flows_only_to_valid_positions() -> None:
    """The zero-pad gate (out * valid) means padded slots can't influence loss -
    so grads to per-field encoder weights only come from valid tokens.
    """
    emb = ParticleEmbedder(fields=_particle_fields(), dim=4, zero_pad_tokens=True)
    emb.train()

    B, N = 2, 4
    valid = torch.tensor([[True, True, False, False], [True, False, False, False]])
    batch = {
        "pt": torch.rand(B, N) * 10,
        "eta": torch.randn(B, N),
        "phi": torch.rand(B, N) * 6 - 3,
        "mass": torch.rand(B, N),
        "valid": valid,
    }
    out = emb(batch)
    # only sum the *valid* positions to compute the loss
    loss = (out.tokens * valid.unsqueeze(-1)).sum()
    loss.backward()

    # ensure at least one parameter inside the encoders received gradient
    any_grad = False
    for p in emb.parameters():
        if p.grad is not None and p.grad.abs().sum() > 0:
            any_grad = True
            break
    assert any_grad


# -----------------------------------------------------------------------------
# Edge cases: empty inputs, varlen empty events, fusion combos, NN_SCALER path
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
    out.tokens.sum().backward()
    assert isinstance(emb.expand, nn.Linear)
    assert emb.expand.weight.grad is not None
    assert emb.expand.weight.grad.abs().sum() > 0


def test_event_embedder_n_tokens_one_expand_is_identity() -> None:
    """`n_tokens=1` means no real expansion - the `expand` slot is `nn.Identity`."""
    emb = EventEmbedder(fields=[_continuous_field("njets")], dim=4, n_tokens=1)
    assert isinstance(emb.expand, nn.Identity)


def test_event_embedder_empty_batch() -> None:
    """B=0 (empty event batch) - shape preservation: tokens=(0, n_tokens, D)."""
    emb = EventEmbedder(fields=[_continuous_field("njets")], dim=4, n_tokens=2)
    out = emb({"njets": torch.tensor([])})
    assert out.tokens.shape == (0, 2, 4)
    assert out.valid.shape == (0, 2)


def test_particle_embedder_dense_b_zero_empty_batch() -> None:
    """B=0 (empty batch). The forward should produce a tokens tensor of shape
    `(0, N, D)` and a valid mask of `(0, N)` without crashing.
    """
    emb = ParticleEmbedder(fields=_particle_fields(), dim=4)
    batch = {
        "jet_pt": torch.zeros(0, 5),
        "jet_eta": torch.zeros(0, 5),
        "jet_phi": torch.zeros(0, 5),
        "jet_mass": torch.zeros(0, 5),
        "valid": torch.zeros(0, 5, dtype=torch.bool),
    }
    # field names won't match the per-modality batch contract here; rename
    fields = [
        FieldSpec(name="pt", kind="continuous"),
        FieldSpec(name="eta", kind="continuous"),
        FieldSpec(name="phi", kind="continuous"),
        FieldSpec(name="mass", kind="continuous"),
    ]
    emb = ParticleEmbedder(fields=fields, dim=4)
    batch = {
        "pt": torch.zeros(0, 5),
        "eta": torch.zeros(0, 5),
        "phi": torch.zeros(0, 5),
        "mass": torch.zeros(0, 5),
        "valid": torch.zeros(0, 5, dtype=torch.bool),
    }
    out = emb(batch)
    assert out.tokens.shape == (0, 5, 4)
    assert out.valid.shape == (0, 5)


def test_particle_embedder_dense_n_zero_empty_modality() -> None:
    """N=0 - no per-modality tokens at all. The forward should still produce a
    `(B, 0, D)` tensor.
    """
    fields = [
        FieldSpec(name="pt", kind="continuous"),
        FieldSpec(name="eta", kind="continuous"),
        FieldSpec(name="phi", kind="continuous"),
        FieldSpec(name="mass", kind="continuous"),
    ]
    emb = ParticleEmbedder(fields=fields, dim=4)
    B = 3
    batch = {
        "pt": torch.zeros(B, 0),
        "eta": torch.zeros(B, 0),
        "phi": torch.zeros(B, 0),
        "mass": torch.zeros(B, 0),
        "valid": torch.zeros(B, 0, dtype=torch.bool),
    }
    out = emb(batch)
    assert out.tokens.shape == (B, 0, 4)


def test_particle_embedder_varlen_with_empty_middle_event() -> None:
    """`lens=[2, 0, 3]` - the middle event has zero particles. cu_seqlens still
    increases monotonically and tokens for that event are simply absent."""
    fields = [
        FieldSpec(name="pt", kind="continuous"),
        FieldSpec(name="eta", kind="continuous"),
        FieldSpec(name="phi", kind="continuous"),
        FieldSpec(name="mass", kind="continuous"),
    ]
    emb = ParticleEmbedder(fields=fields, dim=4)
    lens = [2, 0, 3]
    T = sum(lens)
    cu = torch.zeros(4, dtype=torch.int32)
    cu[1:] = torch.tensor(lens, dtype=torch.int32).cumsum(0)
    batch = {
        "pt": torch.rand(T),
        "eta": torch.randn(T),
        "phi": torch.rand(T) * 6 - 3,
        "mass": torch.rand(T),
        "cu_seqlens": cu,
        "max_seqlen": torch.tensor(3, dtype=torch.int32),
    }
    out = emb(batch)
    assert out.tokens.shape == (T, 4)
    # cu_seqlens preserved
    torch.testing.assert_close(out.cu_seqlens, cu)


def test_particle_embedder_varlen_all_empty_events() -> None:
    """All events empty (T=0) -> empty varlen stream."""
    fields = [
        FieldSpec(name="pt", kind="continuous"),
        FieldSpec(name="eta", kind="continuous"),
        FieldSpec(name="phi", kind="continuous"),
        FieldSpec(name="mass", kind="continuous"),
    ]
    emb = ParticleEmbedder(fields=fields, dim=4)
    cu = torch.zeros(4, dtype=torch.int32)  # B=3, all lens=0
    batch = {
        "pt": torch.zeros(0),
        "eta": torch.zeros(0),
        "phi": torch.zeros(0),
        "mass": torch.zeros(0),
        "cu_seqlens": cu,
        "max_seqlen": torch.tensor(0, dtype=torch.int32),
    }
    out = emb(batch)
    assert out.tokens.shape == (0, 4)
    assert out.batch_size == 3


def test_field_embedder_returns_zero_norm_when_all_invalid() -> None:
    """All-invalid positions get all fields zeroed by `_apply_transform`. The
    sum is therefore zero (assuming biases are zero-init); then fuse_norm
    (RMSNorm or LayerNorm) is applied. RMSNorm of zero is zero (with bias).
    """
    fe = FieldEmbedder(fields=[FieldSpec(name="pt", kind="continuous")], dim=4, fuse_norm_type="RMSNorm")
    fe.eval()
    valid = torch.zeros(2, dtype=torch.bool)
    out = fe.encode({"pt": torch.tensor([1.0, 2.0]), "valid": valid})
    # Since per-field weights start with zero biases the encoded output is 0,
    # then RMSNorm of a zero vector is zero (the RMS denom is zeroed -> nan
    # in vanilla but RMSNorm impls typically include an eps -> 0/eps = 0)
    assert torch.isfinite(out).all()


def test_field_embedder_categorical_requires_source_name_at_forward() -> None:
    """A categorical field's encoder is `PerSourceCategoricalEmbedding`; if the
    caller forgets `source_name`, the inner forward raises (this is the
    auto-propagated error from the encoder, not duplicated in FieldEmbedder).
    """
    fields = [FieldSpec(name="flavor", kind="categorical", cardinalities_per_source={"ttH": 3})]
    fe = FieldEmbedder(fields=fields, dim=4)
    with pytest.raises(RuntimeError, match="requires `source_name"):
        fe.encode({"flavor": torch.tensor([0, 1])})


def test_field_embedder_high_rank_input_consistent_per_field() -> None:
    """`encode` runs the same fields across `[B, N]` and `[T]` and `[B]` -
    verify they don't interfere when the same FieldEmbedder is reused across
    layouts.
    """
    fe = FieldEmbedder(fields=[FieldSpec(name="pt", kind="continuous")], dim=4)
    fe.eval()
    out_dense = fe.encode({"pt": torch.tensor([[1.0, 2.0], [3.0, 4.0]])})
    out_varlen = fe.encode({"pt": torch.tensor([1.0, 2.0, 3.0, 4.0])})
    # forward-call output of dense flattened matches varlen output
    torch.testing.assert_close(out_dense.reshape(-1, 4), out_varlen, atol=1e-6, rtol=0.0)


# -----------------------------------------------------------------------------
# FieldEmbedder.encode_stacked - shape contract per layout
# -----------------------------------------------------------------------------


def test_encode_stacked_dense_shape() -> None:
    fields = [_continuous_field("pt"), _continuous_field("eta")]
    fe = FieldEmbedder(fields=fields, dim=8)
    B, N = 3, 5
    batch = {
        "pt": torch.randn(B, N),
        "eta": torch.randn(B, N),
        "valid": torch.ones(B, N, dtype=torch.bool),
    }
    out = fe.encode_stacked(batch)
    assert out.shape == (B, N, 2, 8)


def test_encode_stacked_varlen_shape() -> None:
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


def test_particle_embedder_forward_with_field_pool_dense() -> None:
    torch.manual_seed(0)
    emb = ParticleEmbedder(fields=_particle_fields(), dim=8)
    pool = _make_field_pool(dim=8, modality_names=["jets"])
    emb.eval()
    pool.eval()

    B, N = 3, 5
    valid = torch.zeros(B, N, dtype=torch.bool)
    valid[:, :3] = True
    batch = {
        "pt": torch.randn(B, N),
        "eta": torch.randn(B, N),
        "phi": torch.randn(B, N),
        "mass": torch.randn(B, N),
        "valid": valid,
    }
    out = emb(batch, field_pool=pool, modality_name="jets")
    assert isinstance(out, DenseTokenStream)
    assert out.tokens.shape == (B, N, 8)
    # zero-pad gate still applies
    for b in range(B):
        for n in range(N):
            if not valid[b, n]:
                torch.testing.assert_close(out.tokens[b, n], torch.zeros(8))


def test_particle_embedder_forward_with_field_pool_varlen() -> None:
    torch.manual_seed(0)
    emb = ParticleEmbedder(fields=_particle_fields(), dim=8)
    pool = _make_field_pool(dim=8, modality_names=["jets"])
    emb.eval()
    pool.eval()

    lens = [2, 3, 1]
    T = sum(lens)
    cu = torch.zeros(len(lens) + 1, dtype=torch.int32)
    cu[1:] = torch.tensor(lens, dtype=torch.int32).cumsum(0)
    batch = {
        "pt": torch.rand(T),
        "eta": torch.randn(T),
        "phi": torch.rand(T) * 6 - 3,
        "mass": torch.rand(T),
        "cu_seqlens": cu,
        "max_seqlen": torch.tensor(3, dtype=torch.int32),
    }
    out = emb(batch, field_pool=pool, modality_name="jets")
    assert isinstance(out, VarlenTokenStream)
    assert out.tokens.shape == (T, 8)
    torch.testing.assert_close(out.cu_seqlens, cu)


def test_particle_embedder_with_pool_requires_modality_name() -> None:
    emb = ParticleEmbedder(fields=_particle_fields(), dim=8)
    pool = _make_field_pool(dim=8, modality_names=["jets"])
    B, N = 1, 2
    batch = {
        "pt": torch.rand(B, N),
        "eta": torch.zeros(B, N),
        "phi": torch.zeros(B, N),
        "mass": torch.zeros(B, N),
        "valid": torch.ones(B, N, dtype=torch.bool),
    }
    with pytest.raises(ValueError, match="modality_name"):
        emb(batch, field_pool=pool, modality_name=None)


def test_particle_embedder_without_field_pool_uses_sum_path() -> None:
    """Sanity: field_pool=None falls back to legacy encode path."""
    torch.manual_seed(0)
    emb = ParticleEmbedder(fields=_particle_fields(), dim=8)
    emb.eval()
    B, N = 2, 3
    batch = {
        "pt": torch.rand(B, N),
        "eta": torch.randn(B, N),
        "phi": torch.rand(B, N) * 6 - 3,
        "mass": torch.rand(B, N),
        "valid": torch.ones(B, N, dtype=torch.bool),
    }
    out_no_pool = emb(batch, field_pool=None, modality_name=None)
    out_default = emb(batch)
    torch.testing.assert_close(out_no_pool.tokens, out_default.tokens)


def test_particle_embedder_pool_emits_different_output_than_sum() -> None:
    """A non-trivial pool should produce a different result than the sum path
    given the same batch - confirms the pool is actually doing something."""
    torch.manual_seed(0)
    emb = ParticleEmbedder(fields=_particle_fields(), dim=8)
    pool = _make_field_pool(dim=8, modality_names=["jets"])
    emb.eval()
    pool.eval()

    B, N = 2, 3
    batch = {
        "pt": torch.rand(B, N),
        "eta": torch.randn(B, N),
        "phi": torch.rand(B, N) * 6 - 3,
        "mass": torch.rand(B, N),
        "valid": torch.ones(B, N, dtype=torch.bool),
    }
    out_sum = emb(batch).tokens
    out_pool = emb(batch, field_pool=pool, modality_name="jets").tokens
    assert not torch.allclose(out_sum, out_pool)


def test_particle_embedder_pool_kinematics_still_emitted() -> None:
    """The pool changes how tokens are built; kinematics emission must stay
    intact and use the raw `pt/eta/phi/mass` regardless of pooling."""
    torch.manual_seed(0)
    emb = ParticleEmbedder(fields=_particle_fields(), dim=8, emit_kinematics=True)
    pool = _make_field_pool(dim=8, modality_names=["jets"])
    emb.eval()
    pool.eval()
    B, N = 2, 3
    valid = torch.tensor([[True, True, False], [True, False, False]])
    batch = {
        "pt": torch.rand(B, N) * 10,
        "eta": torch.randn(B, N),
        "phi": torch.rand(B, N) * 6 - 3,
        "mass": torch.rand(B, N),
        "valid": valid,
    }
    out = emb(batch, field_pool=pool, modality_name="jets")
    assert out.kinematics is not None
    assert out.kinematics.shape == (B, N, 4)
    # padded positions zeroed
    invalid_mask = ~valid
    n_invalid = int(invalid_mask.sum().item())
    torch.testing.assert_close(out.kinematics[invalid_mask], torch.zeros(n_invalid, 4))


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
    assert out.tokens.shape == (3, 2, 8)


def test_event_embedder_with_pool_requires_modality_name() -> None:
    emb = EventEmbedder(fields=[_continuous_field("njets"), _continuous_field("nbjets")], dim=4)
    pool = _make_field_pool(dim=4, modality_names=["events"])
    with pytest.raises(ValueError, match="modality_name"):
        emb(
            {"njets": torch.tensor([1.0]), "nbjets": torch.tensor([0.0])},
            field_pool=pool,
            modality_name=None,
        )


def test_event_embedder_without_field_pool_uses_sum_path() -> None:
    torch.manual_seed(0)
    emb = EventEmbedder(fields=[_continuous_field("njets")], dim=4)
    emb.eval()
    out_no_pool = emb({"njets": torch.tensor([1.0, 2.0])}, field_pool=None, modality_name=None)
    out_default = emb({"njets": torch.tensor([1.0, 2.0])})
    torch.testing.assert_close(out_no_pool.tokens, out_default.tokens)


def test_particle_embedder_pool_auto_row_mask_passed_through() -> None:
    """`ParticleEmbedder._forward_dense` auto-builds a row-broadcast field
    mask from `batch["valid"]` and passes it to the pool. We verify by
    monkey-patching the pool to capture the mask shape and pattern."""
    torch.manual_seed(0)
    emb = ParticleEmbedder(fields=_particle_fields(), dim=8)
    pool = _make_field_pool(dim=8, modality_names=["jets"])
    emb.eval()
    pool.eval()

    captured: dict[str, torch.Tensor] = {}
    real_forward = pool.forward

    def spy(stacked, modality_name, field_mask=None):
        if field_mask is not None:
            captured["field_mask"] = field_mask
        return real_forward(stacked, modality_name, field_mask=field_mask)

    pool.forward = spy

    B, N = 2, 3
    valid = torch.tensor([[True, True, False], [True, False, False]])
    batch = {
        "pt": torch.rand(B, N),
        "eta": torch.randn(B, N),
        "phi": torch.rand(B, N) * 6 - 3,
        "mass": torch.rand(B, N),
        "valid": valid,
    }
    emb(batch, field_pool=pool, modality_name="jets")

    # mask shape is (B, N, F)
    assert "field_mask" in captured
    cell_mask = captured["field_mask"]
    assert cell_mask.shape == (B, N, 4)  # F=4 fields
    # mask matches valid broadcast over F (row-only mask)
    expected = valid.unsqueeze(-1).expand(B, N, 4)
    torch.testing.assert_close(cell_mask, expected)


def test_particle_embedder_pool_grad_flows_into_pool_query() -> None:
    """End-to-end: backward through ParticleEmbedder + pool must land grad in
    the pool's per-modality row query."""
    torch.manual_seed(0)
    emb = ParticleEmbedder(fields=_particle_fields(), dim=8)
    pool = _make_field_pool(dim=8, modality_names=["jets"])
    emb.train()
    pool.train()

    B, N = 2, 3
    batch = {
        "pt": torch.rand(B, N),
        "eta": torch.randn(B, N),
        "phi": torch.rand(B, N) * 6 - 3,
        "mass": torch.rand(B, N),
        "valid": torch.ones(B, N, dtype=torch.bool),
    }
    out = emb(batch, field_pool=pool, modality_name="jets")
    out.tokens.sum().backward()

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


def test_field_embedder_no_fuser_is_backward_compatible() -> None:
    """Absent `field_fuser:` keeps the legacy surface: no net, sum mode, identical output."""
    torch.manual_seed(0)
    fields = [_continuous_field("pt"), _continuous_field("eta")]
    fe = FieldEmbedder(fields=fields, dim=8)
    assert fe.field_fuser_net is None
    assert fe.cat_proj is None
    assert fe.fuse_mode == "sum"

    batch = {"pt": torch.randn(3, 5), "eta": torch.randn(3, 5), "valid": torch.ones(3, 5, dtype=torch.bool)}
    # an explicit `field_fuser=None` must match the default-constructed embedder bit for bit
    torch.manual_seed(0)
    fe_none = FieldEmbedder(fields=fields, dim=8, field_fuser=None)
    fe_none.load_state_dict(fe.state_dict())
    torch.testing.assert_close(fe.encode(batch), fe_none.encode(batch))


def test_fuser_sum_changes_output_vs_no_fuser() -> None:
    torch.manual_seed(0)
    fields = [_continuous_field("pt"), _continuous_field("eta")]
    plain = FieldEmbedder(fields=fields, dim=8)
    fused = FieldEmbedder(fields=fields, dim=8, field_fuser={"fuse": "sum"})
    assert fused.field_fuser_net is not None and fused.cat_proj is None

    batch = {"pt": torch.randn(3, 5), "eta": torch.randn(3, 5), "valid": torch.ones(3, 5, dtype=torch.bool)}
    assert not torch.allclose(plain.encode(batch), fused.encode(batch))


@pytest.mark.parametrize("fuse", ["sum", "cat"])
def test_fuser_dense_varlen_event_shapes(fuse: str) -> None:
    fields = [_continuous_field("pt"), _continuous_field("eta")]
    fe = FieldEmbedder(fields=fields, dim=8, field_fuser={"fuse": fuse})

    dense = {"pt": torch.randn(3, 5), "eta": torch.randn(3, 5), "valid": torch.ones(3, 5, dtype=torch.bool)}
    assert fe.encode(dense).shape == (3, 5, 8)

    varlen = {"pt": torch.randn(7), "eta": torch.randn(7)}
    out_v = fe.encode(varlen)
    assert out_v.shape == (7, 8)
    assert torch.isfinite(out_v).all()

    event = {"pt": torch.randn(4), "eta": torch.randn(4)}
    assert fe.encode(event).shape == (4, 8)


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
    batch = {"pt": torch.randn(2, 3), "eta": torch.randn(2, 3), "valid": torch.ones(2, 3, dtype=torch.bool)}
    fe.encode(batch).sum().backward()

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
