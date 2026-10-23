"""Tests for :mod:`seesawml.models.embeddings.periodic`.

The module implements Gorishniy-style periodic features
``P(x) = [sin(2pi c_i x), cos(2pi c_i x)]`` with optional learnable
frequencies, followed by an optional dense projection that also carries a
garbage bit for NaN/+-inf/invalid-flagged inputs.

These tests pin down:
  * the sin/cos arithmetic for known frequencies (closed-form)
  * frequencies init (Parameter vs buffer; sigma_init scaling)
  * shape-agnostic forward
  * the garbage encoding through the projected wrapper (NaN, +-inf, mask)
  * NaN safety on backward (no NaN gradients)
  * the factory `build_periodic_encoder`
"""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import pytest
import torch
import torch.nn as nn
from seesawml.models.embeddings.periodic import (
    LearnablePeriodicEncodingLayer,
    PeriodicEncodingLayer,
    PeriodicSpec,
    build_periodic_encoder,
)

# -----------------------------------------------------------------------------
# PeriodicSpec
# -----------------------------------------------------------------------------


def test_spec_defaults() -> None:
    spec = PeriodicSpec()
    assert spec.n_frequencies == 24
    assert spec.sigma_init == 0.1
    assert spec.learn_frequencies is True
    assert spec.act is None


def test_spec_is_frozen() -> None:
    spec = PeriodicSpec(n_frequencies=8)
    with pytest.raises(FrozenInstanceError):
        spec.n_frequencies = 16  # type: ignore[misc]


# -----------------------------------------------------------------------------
# PeriodicEncodingLayer
# -----------------------------------------------------------------------------


def test_periodic_layer_requires_positive_n_frequencies() -> None:
    with pytest.raises(ValueError, match="n_frequencies >= 1"):
        PeriodicEncodingLayer(n_frequencies=0)


def test_periodic_layer_frequencies_are_parameter_when_learning() -> None:
    layer = PeriodicEncodingLayer(n_frequencies=8, learn_frequencies=True)
    assert isinstance(layer.frequencies, nn.Parameter)


def test_periodic_layer_frequencies_are_buffer_when_frozen() -> None:
    layer = PeriodicEncodingLayer(n_frequencies=8, learn_frequencies=False)
    assert not isinstance(layer.frequencies, nn.Parameter)
    buf_names = {n for n, _ in layer.named_buffers()}
    assert "frequencies" in buf_names


def test_periodic_layer_sigma_init_scales_initialisation() -> None:
    """sigma_init controls the std of the Gaussian init - small sigma -> small frequencies."""
    torch.manual_seed(0)
    small = PeriodicEncodingLayer(n_frequencies=1000, sigma_init=0.01)
    torch.manual_seed(0)
    large = PeriodicEncodingLayer(n_frequencies=1000, sigma_init=1.0)
    # rough ratio ~ 100x (sigma scales linearly)
    s_std = small.frequencies.detach().std().item()
    l_std = large.frequencies.detach().std().item()
    assert 50.0 < l_std / s_std < 200.0


def test_periodic_layer_output_shape() -> None:
    layer = PeriodicEncodingLayer(n_frequencies=8)
    x = torch.tensor([0.0, 0.5, 1.0])
    out = layer(x)
    assert out.shape == (3, 16)  # 2 * n_frequencies


def test_periodic_layer_shape_agnostic_forward() -> None:
    layer = PeriodicEncodingLayer(n_frequencies=4)
    for shape in [(5,), (2, 3), (2, 3, 5)]:
        x = torch.rand(*shape)
        out = layer(x)
        assert out.shape == (*shape, 8)


def test_periodic_layer_sin_cos_concat_order() -> None:
    """Output is [sin(2pi c x), cos(2pi c x)] concatenated on the last dim."""
    layer = PeriodicEncodingLayer(n_frequencies=3, learn_frequencies=False)
    # pin frequencies to known values
    with torch.no_grad():
        layer.frequencies.copy_(torch.tensor([1.0, 2.0, 0.5]))

    x = torch.tensor([0.0])
    out = layer(x)
    # sin(0)=0, cos(0)=1
    expected = torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]])
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=0.0)


def test_periodic_layer_values_match_closed_form() -> None:
    """For a non-zero x and known c, the sin/cos must match the explicit formula."""
    layer = PeriodicEncodingLayer(n_frequencies=2, learn_frequencies=False)
    freqs = torch.tensor([0.25, 1.0])
    with torch.no_grad():
        layer.frequencies.copy_(freqs)

    x = torch.tensor([1.0])
    out = layer(x)
    phase = 2.0 * math.pi * x.unsqueeze(-1) * freqs  # (1, 2)
    expected = torch.cat([torch.sin(phase), torch.cos(phase)], dim=-1)
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=0.0)


def test_periodic_layer_x_zero_gives_sin0_cos1() -> None:
    """x=0 collapses phase regardless of frequency -> [0]*N then [1]*N."""
    layer = PeriodicEncodingLayer(n_frequencies=5)
    out = layer(torch.zeros(4))
    sin_part, cos_part = out.chunk(2, dim=-1)
    torch.testing.assert_close(sin_part, torch.zeros_like(sin_part), atol=1e-6, rtol=0.0)
    torch.testing.assert_close(cos_part, torch.ones_like(cos_part), atol=1e-6, rtol=0.0)


def test_periodic_layer_periodicity() -> None:
    """sin and cos are 2pi-periodic, so P(x) == P(x + 1/c_i) when c_i is the only frequency."""
    layer = PeriodicEncodingLayer(n_frequencies=1, learn_frequencies=False)
    with torch.no_grad():
        layer.frequencies.copy_(torch.tensor([2.0]))  # period 1/2

    out_a = layer(torch.tensor([0.123]))
    out_b = layer(torch.tensor([0.123 + 0.5]))  # one period later
    torch.testing.assert_close(out_a, out_b, atol=1e-5, rtol=0.0)


def test_periodic_layer_sin2_plus_cos2_equals_one() -> None:
    """For any x and any frequencies, sin^2 + cos^2 == 1 per (token, freq)."""
    torch.manual_seed(0)
    layer = PeriodicEncodingLayer(n_frequencies=8)
    x = torch.randn(5)
    out = layer(x)
    sin_part, cos_part = out.chunk(2, dim=-1)
    sum_sq = sin_part.pow(2) + cos_part.pow(2)
    torch.testing.assert_close(sum_sq, torch.ones_like(sum_sq), atol=1e-6, rtol=0.0)


def test_periodic_layer_grad_flows_to_frequencies() -> None:
    layer = PeriodicEncodingLayer(n_frequencies=4, learn_frequencies=True)
    x = torch.tensor([0.3, 0.7, 1.1])
    out = layer(x)
    out.sum().backward()
    assert layer.frequencies.grad is not None
    assert layer.frequencies.grad.abs().sum().item() > 0.0
    assert torch.isfinite(layer.frequencies.grad).all()


def test_periodic_layer_no_grad_to_frequencies_when_frozen() -> None:
    layer = PeriodicEncodingLayer(n_frequencies=4, learn_frequencies=False)
    assert not layer.frequencies.requires_grad


def test_periodic_layer_nan_input_produces_nan_output() -> None:
    """Bare PeriodicEncodingLayer has no garbage handling - NaNs leak through.

    This documents the contract: NaN safety lives in
    LearnablePeriodicEncodingLayer, not here.
    """
    layer = PeriodicEncodingLayer(n_frequencies=2)
    out = layer(torch.tensor([float("nan")]))
    assert torch.isnan(out).any()


# -----------------------------------------------------------------------------
# LearnablePeriodicEncodingLayer
# -----------------------------------------------------------------------------


def test_wrapper_output_shape() -> None:
    layer = LearnablePeriodicEncodingLayer(dim=8, n_frequencies=4)
    out = layer(torch.tensor([0.5, 1.0, 2.0]))
    assert out.shape == (3, 8)


def test_wrapper_projection_is_bias_free() -> None:
    layer = LearnablePeriodicEncodingLayer(dim=8, n_frequencies=4)
    assert isinstance(layer.projection, nn.Linear)
    # 2 * n_freq + 1 (garbage bit)
    assert layer.projection.in_features == 9
    assert layer.projection.out_features == 8
    assert layer.projection.bias is None


def test_wrapper_act_none_by_default() -> None:
    layer = LearnablePeriodicEncodingLayer(dim=4, n_frequencies=2)
    assert layer.act is None


def test_wrapper_act_applied_after_projection() -> None:
    """A ReLU activation must clip negative entries to 0."""
    layer = LearnablePeriodicEncodingLayer(dim=8, n_frequencies=4, act="ReLU")
    assert isinstance(layer.act, nn.ReLU)
    torch.manual_seed(0)
    out = layer(torch.rand(10) * 2 - 1)
    assert (out >= 0.0).all()


def test_wrapper_shape_agnostic_forward() -> None:
    layer = LearnablePeriodicEncodingLayer(dim=4, n_frequencies=2)
    for shape in [(5,), (2, 3), (2, 3, 5)]:
        x = torch.rand(*shape)
        out = layer(x)
        assert out.shape == (*shape, 4)


def test_wrapper_nan_produces_garbage_projection() -> None:
    """For a NaN input the pre-projection vector is `[0, ..., 0, 1]`, so the
    projected output equals the last column of `projection.weight`.
    """
    torch.manual_seed(0)
    layer = LearnablePeriodicEncodingLayer(dim=8, n_frequencies=4)
    out = layer(torch.tensor([float("nan")]))
    expected = layer.projection.weight[:, -1]  # column corresponding to garbage bit
    torch.testing.assert_close(out.squeeze(0), expected, atol=1e-6, rtol=0.0)


def test_wrapper_inf_produces_garbage_projection() -> None:
    torch.manual_seed(0)
    layer = LearnablePeriodicEncodingLayer(dim=8, n_frequencies=4)
    out_pinf = layer(torch.tensor([float("inf")]))
    out_ninf = layer(torch.tensor([-float("inf")]))
    expected = layer.projection.weight[:, -1]
    torch.testing.assert_close(out_pinf.squeeze(0), expected, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(out_ninf.squeeze(0), expected, atol=1e-6, rtol=0.0)


def test_wrapper_invalid_mask_produces_garbage_projection() -> None:
    torch.manual_seed(0)
    layer = LearnablePeriodicEncodingLayer(dim=8, n_frequencies=4)
    x = torch.tensor([0.5, 1.0])
    invalid = torch.tensor([True, False])
    out = layer(x, invalid=invalid)
    expected_garbage = layer.projection.weight[:, -1]
    torch.testing.assert_close(out[0], expected_garbage, atol=1e-6, rtol=0.0)
    # the valid row should differ from the garbage projection
    assert not torch.allclose(out[1], expected_garbage)


def test_wrapper_nan_and_invalid_mask_combine() -> None:
    """bad = ~isfinite(x) | invalid - either trigger is sufficient."""
    torch.manual_seed(0)
    layer = LearnablePeriodicEncodingLayer(dim=4, n_frequencies=2)
    x = torch.tensor([float("nan"), 0.5, 0.5])
    invalid = torch.tensor([False, True, False])
    out = layer(x, invalid=invalid)
    garbage = layer.projection.weight[:, -1]
    torch.testing.assert_close(out[0], garbage, atol=1e-6, rtol=0.0)  # NaN
    torch.testing.assert_close(out[1], garbage, atol=1e-6, rtol=0.0)  # mask
    assert not torch.allclose(out[2], garbage)  # valid


def test_wrapper_nan_input_does_not_leak_into_output() -> None:
    """Even before projection, NaNs are replaced with 0 via `torch.where` so
    sin/cos receive a finite input and the masked rows are then zeroed out.
    """
    torch.manual_seed(0)
    layer = LearnablePeriodicEncodingLayer(dim=8, n_frequencies=4)
    x = torch.tensor([float("nan"), 0.5, float("inf")])
    out = layer(x)
    assert torch.isfinite(out).all()


def test_wrapper_grad_does_not_nan_on_garbage_input() -> None:
    """A backward over an all-NaN batch must produce finite gradients
    (canonical bug: NaN escapes via sin'(NaN) = NaN)."""
    torch.manual_seed(0)
    layer = LearnablePeriodicEncodingLayer(dim=4, n_frequencies=4, learn_frequencies=True)
    x = torch.tensor([float("nan"), float("nan")])
    out = layer(x)
    out.sum().backward()
    assert layer.projection.weight.grad is not None
    assert layer.periodic.frequencies.grad is not None
    assert torch.isfinite(layer.projection.weight.grad).all()
    assert torch.isfinite(layer.periodic.frequencies.grad).all()
    # the periodic-frequency gradient should be exactly zero - NaN rows got
    # masked away before they ever entered the sum
    torch.testing.assert_close(
        layer.periodic.frequencies.grad,
        torch.zeros_like(layer.periodic.frequencies.grad),
        atol=1e-6,
        rtol=0.0,
    )


def test_wrapper_grad_flows_through_finite_inputs() -> None:
    """Mixed batch: finite rows must still contribute non-zero frequency gradient."""
    torch.manual_seed(0)
    layer = LearnablePeriodicEncodingLayer(dim=4, n_frequencies=4, learn_frequencies=True)
    x = torch.tensor([float("nan"), 0.5, 1.5])
    out = layer(x)
    out.sum().backward()
    assert layer.periodic.frequencies.grad is not None
    assert layer.periodic.frequencies.grad.abs().sum().item() > 0.0


def test_wrapper_all_invalid_rows_share_identical_projection() -> None:
    """All garbage-flagged rows must produce the SAME output - the garbage
    encoding ``[0, ..., 0, 1]`` is canonical, independent of the original x.
    """
    torch.manual_seed(0)
    layer = LearnablePeriodicEncodingLayer(dim=8, n_frequencies=4)
    x = torch.tensor([1.0, -7.0, 1234.5])
    invalid = torch.ones(3, dtype=torch.bool)
    out = layer(x, invalid=invalid)
    torch.testing.assert_close(out[0], out[1], atol=1e-6, rtol=0.0)
    torch.testing.assert_close(out[1], out[2], atol=1e-6, rtol=0.0)


def test_wrapper_valid_rows_independent_of_padded_garbage() -> None:
    """Changing the value at invalid positions must not affect valid rows'
    outputs (proves the masking + safe-sentinel doesn't smear across rows).
    """
    torch.manual_seed(0)
    layer = LearnablePeriodicEncodingLayer(dim=8, n_frequencies=4)

    x_a = torch.tensor([0.3, 0.7])
    x_b = torch.tensor([0.3, 99.0])  # change the second entry
    invalid = torch.tensor([False, True])

    out_a = layer(x_a, invalid=invalid)
    out_b = layer(x_b, invalid=invalid)
    torch.testing.assert_close(out_a, out_b, atol=1e-6, rtol=0.0)


# -----------------------------------------------------------------------------
# build_periodic_encoder
# -----------------------------------------------------------------------------


def test_build_learnable_periodic() -> None:
    mod = build_periodic_encoder(
        transform="learnable_periodic",
        periodic_spec=PeriodicSpec(n_frequencies=8, sigma_init=0.5, act="ReLU"),
        dim=16,
        field_name="x",
    )
    assert isinstance(mod, LearnablePeriodicEncodingLayer)
    assert mod.periodic.n_frequencies == 8
    assert mod.projection.out_features == 16
    assert mod.projection.in_features == 17  # 2*8 + 1
    assert isinstance(mod.act, nn.ReLU)


def test_build_learnable_periodic_none_spec_uses_defaults() -> None:
    mod = build_periodic_encoder(
        transform="learnable_periodic",
        periodic_spec=None,
        dim=8,
        field_name="x",
    )
    assert isinstance(mod, LearnablePeriodicEncodingLayer)
    assert mod.periodic.n_frequencies == 24  # PeriodicSpec default


def test_build_periodic_unknown_transform_raises() -> None:
    with pytest.raises(ValueError, match="unsupported periodic transform"):
        build_periodic_encoder(
            transform="bogus",
            periodic_spec=PeriodicSpec(),
            dim=8,
            field_name="x",
        )


def test_build_periodic_learn_frequencies_passed_through() -> None:
    mod = build_periodic_encoder(
        transform="learnable_periodic",
        periodic_spec=PeriodicSpec(learn_frequencies=False),
        dim=4,
        field_name="x",
    )
    assert isinstance(mod, LearnablePeriodicEncodingLayer)
    assert not isinstance(mod.periodic.frequencies, nn.Parameter)


# -----------------------------------------------------------------------------
# Determinism
# -----------------------------------------------------------------------------


def test_wrapper_idempotent_on_repeated_forward() -> None:
    """Two consecutive forward calls on the same input produce identical output
    (no internal RNG, no state mutation in eval).
    """
    torch.manual_seed(0)
    layer = LearnablePeriodicEncodingLayer(dim=8, n_frequencies=4)
    layer.eval()
    x = torch.linspace(-1.0, 1.0, 7)
    a = layer(x)
    b = layer(x)
    torch.testing.assert_close(a, b, atol=1e-6, rtol=0.0)


# -----------------------------------------------------------------------------
# Edge cases: minimums, empty input, state_dict, numerical stability
# -----------------------------------------------------------------------------


def test_periodic_layer_empty_input() -> None:
    """Zero-length x is legal (varlen empty events)."""
    layer = PeriodicEncodingLayer(n_frequencies=4)
    out = layer(torch.tensor([]))
    assert out.shape == (0, 8)


def test_wrapper_empty_input() -> None:
    """The wrapper's mask handling must also degrade gracefully on empty input."""
    layer = LearnablePeriodicEncodingLayer(dim=4, n_frequencies=2)
    out = layer(torch.tensor([]))
    assert out.shape == (0, 4)


def test_periodic_layer_n_frequencies_one_minimum() -> None:
    """`n_frequencies=1` is the minimum the constructor allows; verify the
    pipeline still produces a valid `[sin, cos]` pair.
    """
    layer = PeriodicEncodingLayer(n_frequencies=1, learn_frequencies=False)
    with torch.no_grad():
        layer.frequencies.copy_(torch.tensor([1.0]))
    out = layer(torch.tensor([0.0, 0.25]))
    # at x=0: [sin(0), cos(0)] = [0, 1]
    # at x=0.25, c=1: phase=pi/2, [sin(pi/2), cos(pi/2)] = [1, 0]
    torch.testing.assert_close(out, torch.tensor([[0.0, 1.0], [1.0, 0.0]]), atol=1e-6, rtol=0.0)


def test_wrapper_n_frequencies_one_minimum() -> None:
    layer = LearnablePeriodicEncodingLayer(dim=4, n_frequencies=1)
    assert layer.projection.in_features == 3  # 2*1 + 1
    out = layer(torch.tensor([0.5]))
    assert out.shape == (1, 4)


def test_periodic_layer_large_x_stays_finite() -> None:
    """Very large x values can be hit when raw (un-scaled) pT enters the
    periodic encoder (e.g. by mistake or for non-angular features). sin/cos
    must produce finite output regardless of phase magnitude.
    """
    layer = PeriodicEncodingLayer(n_frequencies=4, learn_frequencies=False)
    with torch.no_grad():
        layer.frequencies.copy_(torch.tensor([0.1, 0.5, 1.0, 2.0]))
    x = torch.tensor([1e3, 1e6, 1e9])
    out = layer(x)
    assert torch.isfinite(out).all()
    # the [-1, 1] bound on sin/cos still holds
    assert (out.abs() <= 1.0 + 1e-5).all()


def test_periodic_layer_sigma_init_zero_gives_all_zero_freqs() -> None:
    """`sigma_init=0` is degenerate: all frequencies are zero -> every x maps
    to [sin(0), cos(0)] = [0, 1]. Verifying this guards against accidental
    re-init that masks the issue."""
    layer = PeriodicEncodingLayer(n_frequencies=5, sigma_init=0.0)
    torch.testing.assert_close(layer.frequencies.detach(), torch.zeros(5))
    out = layer(torch.randn(3))
    # sin part all 0, cos part all 1
    sin_part, cos_part = out.chunk(2, dim=-1)
    torch.testing.assert_close(sin_part, torch.zeros_like(sin_part))
    torch.testing.assert_close(cos_part, torch.ones_like(cos_part))


def test_periodic_layer_state_dict_round_trip_trainable() -> None:
    """`learn_frequencies=True` -> frequencies live in state_dict as a Parameter.
    Checkpoint must round-trip exactly so training resumes deterministically."""
    src = PeriodicEncodingLayer(n_frequencies=8, learn_frequencies=True)
    with torch.no_grad():
        src.frequencies.copy_(torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]))

    dst = PeriodicEncodingLayer(n_frequencies=8, learn_frequencies=True)
    assert not torch.allclose(dst.frequencies, src.frequencies)
    dst.load_state_dict(src.state_dict())
    torch.testing.assert_close(dst.frequencies, src.frequencies)


def test_periodic_layer_state_dict_round_trip_frozen() -> None:
    """Frozen frequencies live in state_dict as a buffer (still persisted)."""
    src = PeriodicEncodingLayer(n_frequencies=4, learn_frequencies=False)
    with torch.no_grad():
        src.frequencies.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))

    dst = PeriodicEncodingLayer(n_frequencies=4, learn_frequencies=False)
    dst.load_state_dict(src.state_dict())
    torch.testing.assert_close(dst.frequencies, src.frequencies)


def test_wrapper_state_dict_round_trip_preserves_projection_and_frequencies() -> None:
    """End-to-end checkpoint: wrapper has frequencies + projection weight; both
    must survive load_state_dict."""
    src = LearnablePeriodicEncodingLayer(dim=8, n_frequencies=4, learn_frequencies=True)
    dst = LearnablePeriodicEncodingLayer(dim=8, n_frequencies=4, learn_frequencies=True)
    assert not torch.allclose(dst.projection.weight, src.projection.weight)
    dst.load_state_dict(src.state_dict())

    torch.testing.assert_close(dst.projection.weight, src.projection.weight)
    torch.testing.assert_close(dst.periodic.frequencies, src.periodic.frequencies)

    x = torch.linspace(-1, 1, 5)
    torch.testing.assert_close(src(x), dst(x))


def test_wrapper_train_mode_deterministic() -> None:
    """No dropout / random op in the wrapper - train mode must still be
    deterministic for the same x.
    """
    torch.manual_seed(0)
    layer = LearnablePeriodicEncodingLayer(dim=8, n_frequencies=4)
    layer.train()
    x = torch.linspace(-1.0, 1.0, 5)
    a = layer(x)
    b = layer(x)
    torch.testing.assert_close(a, b)


def test_periodic_layer_high_rank_input() -> None:
    """The unsqueeze-based phase computation must broadcast through high-rank
    inputs (e.g. (B, N) dense + frequency dim)."""
    layer = PeriodicEncodingLayer(n_frequencies=3)
    x = torch.randn(2, 4, 6)
    out = layer(x)
    assert out.shape == (2, 4, 6, 6)


def test_wrapper_changing_invalid_position_value_does_not_affect_output() -> None:
    """Invalid positions get zeroed pre-projection; changing their original x
    must not change the wrapper's output anywhere.
    """
    torch.manual_seed(0)
    layer = LearnablePeriodicEncodingLayer(dim=4, n_frequencies=4)
    layer.eval()
    invalid = torch.tensor([True, False])

    out_a = layer(torch.tensor([0.5, 1.5]), invalid=invalid)
    out_b = layer(torch.tensor([99.0, 1.5]), invalid=invalid)
    torch.testing.assert_close(out_a, out_b, atol=1e-6, rtol=0.0)
