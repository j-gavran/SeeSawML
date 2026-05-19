"""Tests for :mod:`seesawml.models.embeddings.piecewise`.

The module implements Gorishniy-style Piecewise-Linear Encodings (PLE) of
scalar continuous features. For sorted bin boundaries
``b_0 < b_1 < ... < b_n`` and ``n_ramps = n`` the output is a thermometer
encoding:

  ramp_i(x) = clamp((x - b_i) / (b_{i+1} - b_i), 0, 1)

so for x in [b_k, b_{k+1}], the ramp vector is
``[1, ..., 1, frac, 0, ..., 0]`` with ``k`` leading ones.

A final "garbage" slot (last dim) flags NaN/+-inf/manually-invalid inputs;
invalid positions are encoded unambiguously as ``[0, ..., 0, 1]``.

These tests pin down those contracts and catch regressions in:
  * the ramp arithmetic and clamping
  * the garbage-slot encoding
  * NaN / +-inf handling
  * shape-agnostic forward
  * optional projection + activation
  * per-source dispatch
  * learnable boundary sorting and gradient flow
  * factory `build_piecewise_encoder`
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn
from seesawml.models.embeddings.piecewise import (
    LearnablePiecewiseEncodingLayer,
    PerSourceQuantilePiecewiseEncodingLayer,
    PiecewiseSpec,
    QuantilePiecewiseEncodingLayer,
    _append_garbage_slot,
    _compute_bin_fractions,
    build_piecewise_encoder,
)

# ─────────────────────────────────────────────────────────────────────────────
# helper functions
# ─────────────────────────────────────────────────────────────────────────────


def test_compute_bin_fractions_at_boundaries() -> None:
    """At x = b_k, ramps 0..k-1 are 1, ramp k onward are 0 (thermometer)."""
    bins = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0])
    lower, upper = bins[:-1], bins[1:]

    # x at lowest boundary -> all ramps = 0
    z = _compute_bin_fractions(torch.tensor([0.0]), lower, upper)
    torch.testing.assert_close(z, torch.tensor([[0.0, 0.0, 0.0, 0.0]]))

    # x exactly on an interior boundary b_k -> k leading ones
    z = _compute_bin_fractions(torch.tensor([1.0]), lower, upper)
    torch.testing.assert_close(z, torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    z = _compute_bin_fractions(torch.tensor([2.0]), lower, upper)
    torch.testing.assert_close(z, torch.tensor([[1.0, 1.0, 0.0, 0.0]]))
    z = _compute_bin_fractions(torch.tensor([3.0]), lower, upper)
    torch.testing.assert_close(z, torch.tensor([[1.0, 1.0, 1.0, 0.0]]))

    # x at top boundary -> all ramps = 1
    z = _compute_bin_fractions(torch.tensor([4.0]), lower, upper)
    torch.testing.assert_close(z, torch.tensor([[1.0, 1.0, 1.0, 1.0]]))


def test_compute_bin_fractions_interior_linear() -> None:
    """In-bin x produces a single fractional value at the active ramp."""
    bins = torch.tensor([0.0, 1.0, 2.0, 3.0])
    lower, upper = bins[:-1], bins[1:]

    # x = 1.25 -> in bin k=1, frac = 0.25
    z = _compute_bin_fractions(torch.tensor([1.25]), lower, upper)
    torch.testing.assert_close(z, torch.tensor([[1.0, 0.25, 0.0]]))

    # x = 2.75 -> in bin k=2, frac = 0.75
    z = _compute_bin_fractions(torch.tensor([2.75]), lower, upper)
    torch.testing.assert_close(z, torch.tensor([[1.0, 1.0, 0.75]]))


def test_compute_bin_fractions_clamps_below_and_above() -> None:
    """Out-of-range x is clamped: below=>all 0, above=>all 1."""
    bins = torch.tensor([0.0, 1.0, 2.0])
    lower, upper = bins[:-1], bins[1:]

    z_below = _compute_bin_fractions(torch.tensor([-5.0, -1e9]), lower, upper)
    torch.testing.assert_close(z_below, torch.zeros(2, 2))

    z_above = _compute_bin_fractions(torch.tensor([5.0, 1e9]), lower, upper)
    torch.testing.assert_close(z_above, torch.ones(2, 2))


def test_compute_bin_fractions_collapsed_boundaries_no_div_by_zero() -> None:
    """Two equal boundaries: width==0 must not produce NaN/inf via the safe_widths clamp.

    The ramp at the collapsed bin is degenerate but should be finite and
    saturated (since x - lower is large compared to the floored tiny width).
    """
    bins = torch.tensor([0.0, 1.0, 1.0, 2.0])  # b_1 == b_2
    lower, upper = bins[:-1], bins[1:]

    x = torch.tensor([0.5, 1.0, 1.5])
    z = _compute_bin_fractions(x, lower, upper)
    assert torch.isfinite(z).all(), "collapsed boundaries produced NaN/inf"
    assert (z >= 0.0).all() and (z <= 1.0).all()

    # Specifically: at x=1.0 (exactly on the collapsed pair) the middle ramp
    # has lower=1.0 so (x-lower)/safe_width = 0 -> clamped to 0. The ramps
    # below saturate at 1.
    torch.testing.assert_close(z[1], torch.tensor([1.0, 0.0, 0.0]))


def test_compute_bin_fractions_leading_shapes_preserved() -> None:
    """`(...)` -> `(..., n_ramps)`."""
    bins = torch.linspace(0.0, 1.0, 5)
    lower, upper = bins[:-1], bins[1:]
    x = torch.rand(2, 3, 7)
    z = _compute_bin_fractions(x, lower, upper)
    assert z.shape == (2, 3, 7, 4)


def test_append_garbage_slot_basic() -> None:
    """`(..., n_ramps)` -> `(..., n_ramps + 1)`; last dim = invalid mask."""
    ramps = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    invalid = torch.tensor([False, True])
    z = _append_garbage_slot(ramps, invalid)

    assert z.shape == (2, 4)
    # row 0 is valid: ramps preserved, garbage slot 0
    torch.testing.assert_close(z[0], torch.tensor([0.1, 0.2, 0.3, 0.0]))
    # row 1 is invalid: ramps zeroed, garbage slot 1
    torch.testing.assert_close(z[1], torch.tensor([0.0, 0.0, 0.0, 1.0]))


def test_append_garbage_slot_higher_rank() -> None:
    """Verify the invalid mask broadcasts over higher-rank ramp tensors."""
    ramps = torch.full((2, 3, 4), 0.5)
    invalid = torch.tensor(
        [
            [False, True, False],
            [True, True, False],
        ]
    )
    z = _append_garbage_slot(ramps, invalid)
    assert z.shape == (2, 3, 5)

    # positions marked invalid have ramps zeroed + garbage=1
    assert (z[..., -1] == invalid.float()).all()
    # ramps are zero exactly where invalid
    masked = z[..., :-1]
    expected = torch.where(invalid.unsqueeze(-1), torch.zeros_like(masked), torch.full_like(masked, 0.5))
    torch.testing.assert_close(masked, expected)


# ─────────────────────────────────────────────────────────────────────────────
# QuantilePiecewiseEncodingLayer
# ─────────────────────────────────────────────────────────────────────────────


def test_quantile_layer_requires_bins() -> None:
    with pytest.raises(ValueError, match="quantile_bins"):
        QuantilePiecewiseEncodingLayer(field_name="x", quantile_bins=None)


def test_quantile_layer_requires_two_boundaries() -> None:
    with pytest.raises(ValueError, match="2 finite bin boundaries"):
        QuantilePiecewiseEncodingLayer(field_name="x", quantile_bins=[0.5])


def test_quantile_layer_shape_and_n_bins() -> None:
    bins = [0.0, 1.0, 2.0, 3.0, 4.0]
    layer = QuantilePiecewiseEncodingLayer(field_name="x", quantile_bins=bins)
    assert layer.n_ramps == 4
    assert layer.n_bins == 5  # n_ramps + garbage slot
    out = layer(torch.tensor([2.5]))
    assert out.shape == (1, 5)


def test_quantile_layer_accepts_numpy() -> None:
    """Bin edges can be a numpy array - mirrors the on-disk pickle layout."""
    bins = np.array([0.0, 1.0, 2.0, 3.0])
    layer = QuantilePiecewiseEncodingLayer(field_name="x", quantile_bins=bins)
    out = layer(torch.tensor([1.5]))
    expected = torch.tensor([[1.0, 0.5, 0.0, 0.0]])
    torch.testing.assert_close(out, expected)


def test_quantile_layer_values_match_thermometer() -> None:
    """Spot-check the full ramp+garbage output for a non-trivial input."""
    layer = QuantilePiecewiseEncodingLayer(field_name="x", quantile_bins=[0.0, 1.0, 2.0, 3.0, 4.0])
    # x=2.5 -> in bin k=2; ramps below are 1, this one is 0.5, after are 0; garbage 0
    out = layer(torch.tensor([2.5]))
    torch.testing.assert_close(out, torch.tensor([[1.0, 1.0, 0.5, 0.0, 0.0]]))


def test_quantile_layer_nan_inf_produce_garbage_encoding() -> None:
    layer = QuantilePiecewiseEncodingLayer(field_name="x", quantile_bins=[0.0, 1.0, 2.0, 3.0])
    x = torch.tensor([float("nan"), float("inf"), -float("inf"), 1.5])
    out = layer(x)

    garbage = torch.tensor([0.0, 0.0, 0.0, 1.0])
    torch.testing.assert_close(out[0], garbage)
    torch.testing.assert_close(out[1], garbage)
    torch.testing.assert_close(out[2], garbage)
    # the finite value still gets a real encoding
    torch.testing.assert_close(out[3], torch.tensor([1.0, 0.5, 0.0, 0.0]))


def test_quantile_layer_invalid_mask_produces_garbage_encoding() -> None:
    layer = QuantilePiecewiseEncodingLayer(field_name="x", quantile_bins=[0.0, 1.0, 2.0, 3.0])
    x = torch.tensor([0.5, 1.5, 2.5])
    invalid = torch.tensor([False, True, False])
    out = layer(x, invalid=invalid)

    garbage = torch.tensor([0.0, 0.0, 0.0, 1.0])
    torch.testing.assert_close(out[1], garbage)
    # untouched rows have garbage=0
    assert out[0, -1].item() == 0.0
    assert out[2, -1].item() == 0.0


def test_quantile_layer_invalid_mask_combines_with_nonfinite() -> None:
    """`bad = ~isfinite(x) | invalid` - either trigger is sufficient."""
    layer = QuantilePiecewiseEncodingLayer(field_name="x", quantile_bins=[0.0, 1.0, 2.0])
    x = torch.tensor([float("nan"), 0.5, 1.5])
    invalid = torch.tensor([False, True, False])
    out = layer(x, invalid=invalid)
    # idx 0 invalid via NaN, idx 1 invalid via mask, idx 2 valid
    assert out[0, -1] == 1.0
    assert out[1, -1] == 1.0
    assert out[2, -1] == 0.0


def test_quantile_layer_shape_agnostic_forward() -> None:
    """`(...,)` -> `(..., n_bins)`."""
    layer = QuantilePiecewiseEncodingLayer(field_name="x", quantile_bins=[0.0, 1.0, 2.0, 3.0])

    for shape in [(5,), (3, 5), (2, 3, 5)]:
        x = torch.rand(*shape) * 3.0
        out = layer(x)
        assert out.shape == shape + (4,)


def test_quantile_layer_projection_and_activation() -> None:
    """`embedding_dim` adds a bias-free Linear; `act` applies after."""
    layer = QuantilePiecewiseEncodingLayer(
        field_name="x",
        quantile_bins=[0.0, 1.0, 2.0],
        embedding_dim=8,
        act="ReLU",
    )
    assert isinstance(layer.projection, nn.Linear)
    assert layer.projection.bias is None
    assert layer.projection.in_features == 3  # type: ignore[unreachable]  # n_bins (incl. garbage)
    assert layer.projection.out_features == 8

    out = layer(torch.tensor([0.5, 1.5]))
    assert out.shape == (2, 8)
    # ReLU was applied -> no negative entries
    assert (out >= 0.0).all()


def test_quantile_layer_no_projection_keeps_raw_bins() -> None:
    layer = QuantilePiecewiseEncodingLayer(field_name="x", quantile_bins=[0.0, 1.0, 2.0])
    assert layer.projection is None
    assert layer.act is None
    out = layer(torch.tensor([0.5]))
    # raw ramp + garbage slot
    torch.testing.assert_close(out, torch.tensor([[0.5, 0.0, 0.0]]))


def test_quantile_layer_bins_buffer_not_param() -> None:
    """Bin edges are a buffer, not a trainable Parameter."""
    layer = QuantilePiecewiseEncodingLayer(field_name="x", quantile_bins=[0.0, 1.0, 2.0])
    param_names = {n for n, _ in layer.named_parameters()}
    buf_names = {n for n, _ in layer.named_buffers()}
    assert "_finite_bins" in buf_names
    assert "_finite_bins" not in param_names


def test_quantile_layer_garbage_input_does_not_explode_with_projection() -> None:
    """A NaN input through the projected layer must stay finite (no NaN leak)."""
    torch.manual_seed(0)
    layer = QuantilePiecewiseEncodingLayer(
        field_name="x",
        quantile_bins=[0.0, 1.0, 2.0, 3.0],
        embedding_dim=4,
    )
    x = torch.tensor([float("nan"), 1.5])
    out = layer(x)
    assert torch.isfinite(out).all()


# ─────────────────────────────────────────────────────────────────────────────
# PerSourceQuantilePiecewiseEncodingLayer
# ─────────────────────────────────────────────────────────────────────────────


def test_per_source_requires_bins() -> None:
    with pytest.raises(ValueError, match="bins_per_source"):
        PerSourceQuantilePiecewiseEncodingLayer(field_name="x", bins_per_source=None)
    with pytest.raises(ValueError, match="bins_per_source"):
        PerSourceQuantilePiecewiseEncodingLayer(field_name="x", bins_per_source={})


def test_per_source_inconsistent_ramp_counts_raises() -> None:
    """All sources must agree on `len(bin_edges) - 1` (the projection in-dim)."""
    with pytest.raises(ValueError, match="inconsistent ramp counts"):
        PerSourceQuantilePiecewiseEncodingLayer(
            field_name="x",
            bins_per_source={
                "ttH": [0.0, 1.0, 2.0],  # 2 ramps
                "tt": [0.0, 1.0, 2.0, 3.0],  # 3 ramps
            },
        )


def test_per_source_requires_source_name() -> None:
    layer = PerSourceQuantilePiecewiseEncodingLayer(
        field_name="x",
        bins_per_source={"ttH": [0.0, 1.0, 2.0], "tt": [0.0, 2.0, 4.0]},
    )
    with pytest.raises(RuntimeError, match="requires `source_name"):
        layer(torch.tensor([0.5]))


def test_per_source_unknown_source_raises() -> None:
    layer = PerSourceQuantilePiecewiseEncodingLayer(field_name="x", bins_per_source={"ttH": [0.0, 1.0, 2.0]})
    with pytest.raises(KeyError, match="no PLE bins for source"):
        layer(torch.tensor([0.5]), source_name="not_a_source")


def test_per_source_dispatches_to_correct_bins() -> None:
    """Identical x but different sources should produce different encodings."""
    layer = PerSourceQuantilePiecewiseEncodingLayer(
        field_name="x",
        bins_per_source={
            "ttH": [0.0, 1.0, 2.0],  # x=0.5 -> in bin 0, frac 0.5
            "tt": [0.0, 2.0, 4.0],  # x=0.5 -> in bin 0, frac 0.25
        },
    )

    x = torch.tensor([0.5])
    out_ttH = layer(x, source_name="ttH")
    out_tt = layer(x, source_name="tt")

    # without projection these are just (ramps + garbage) and per-source bins differ
    torch.testing.assert_close(out_ttH, torch.tensor([[0.5, 0.0, 0.0]]))
    torch.testing.assert_close(out_tt, torch.tensor([[0.25, 0.0, 0.0]]))


def test_per_source_shared_projection() -> None:
    """Shared projection is applied once per call - same weights across sources."""
    torch.manual_seed(0)
    layer = PerSourceQuantilePiecewiseEncodingLayer(
        field_name="x",
        bins_per_source={"ttH": [0.0, 1.0, 2.0], "tt": [0.0, 1.0, 2.0]},
        embedding_dim=4,
    )
    assert layer.projection is not None
    assert layer.projection.in_features == 3
    assert layer.projection.out_features == 4

    # Same bins, same x -> identical output (the projection is shared)
    x = torch.tensor([0.5])
    out_ttH = layer(x, source_name="ttH")
    out_tt = layer(x, source_name="tt")
    torch.testing.assert_close(out_ttH, out_tt)


def test_per_source_shape_consistent_across_sources() -> None:
    layer = PerSourceQuantilePiecewiseEncodingLayer(
        field_name="x",
        bins_per_source={
            "A": [0.0, 1.0, 2.0, 3.0],
            "B": [0.0, 5.0, 10.0, 15.0],
        },
    )
    x = torch.rand(2, 3) * 3
    out_A = layer(x, source_name="A")
    out_B = layer(x, source_name="B")
    assert out_A.shape == out_B.shape == (2, 3, 4)


def test_per_source_invalid_mask_propagated() -> None:
    layer = PerSourceQuantilePiecewiseEncodingLayer(
        field_name="x",
        bins_per_source={"A": [0.0, 1.0, 2.0]},
    )
    x = torch.tensor([0.5, 1.5])
    invalid = torch.tensor([True, False])
    out = layer(x, invalid=invalid, source_name="A")
    torch.testing.assert_close(out[0], torch.tensor([0.0, 0.0, 1.0]))
    assert out[1, -1] == 0.0


# ─────────────────────────────────────────────────────────────────────────────
# LearnablePiecewiseEncodingLayer
# ─────────────────────────────────────────────────────────────────────────────


def test_learnable_layer_requires_positive_n_bins() -> None:
    with pytest.raises(ValueError, match="n_bins >= 1"):
        LearnablePiecewiseEncodingLayer(n_bins=0)


def test_learnable_layer_bins_are_parameter_when_learning() -> None:
    layer = LearnablePiecewiseEncodingLayer(n_bins=4, learn_bins=True)
    assert isinstance(layer.bin_boundaries, nn.Parameter)
    # default init is linspace(0, 1, n_bins + 1)
    torch.testing.assert_close(layer.bin_boundaries.detach(), torch.linspace(0, 1, 5))


def test_learnable_layer_bins_are_buffer_when_frozen() -> None:
    layer = LearnablePiecewiseEncodingLayer(n_bins=4, learn_bins=False)
    assert not isinstance(layer.bin_boundaries, nn.Parameter)
    buf_names = {n for n, _ in layer.named_buffers()}
    assert "bin_boundaries" in buf_names


def test_learnable_layer_shape_and_n_bins() -> None:
    layer = LearnablePiecewiseEncodingLayer(n_bins=4, learn_bins=False)
    assert layer.n_ramps == 4
    assert layer.n_bins == 5
    out = layer(torch.tensor([0.5]))
    assert out.shape == (1, 5)


def test_learnable_layer_default_init_matches_thermometer() -> None:
    """With default linspace bins on [0,1], a fixed x has a known encoding."""
    layer = LearnablePiecewiseEncodingLayer(n_bins=4, learn_bins=False)
    out = layer(torch.tensor([0.5]))
    # bins=[0, 0.25, 0.5, 0.75, 1] -> x=0.5 is exactly on b_2
    torch.testing.assert_close(out, torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0]]))


def test_learnable_layer_nan_inf_produce_garbage_encoding() -> None:
    layer = LearnablePiecewiseEncodingLayer(n_bins=3, learn_bins=False)
    x = torch.tensor([float("nan"), float("inf"), 0.5])
    out = layer(x)
    garbage = torch.tensor([0.0, 0.0, 0.0, 1.0])
    torch.testing.assert_close(out[0], garbage)
    torch.testing.assert_close(out[1], garbage)
    assert out[2, -1] == 0.0


def test_learnable_layer_invalid_mask_produces_garbage_encoding() -> None:
    layer = LearnablePiecewiseEncodingLayer(n_bins=3, learn_bins=False)
    x = torch.tensor([0.5, 0.5])
    invalid = torch.tensor([True, False])
    out = layer(x, invalid=invalid)
    torch.testing.assert_close(out[0], torch.tensor([0.0, 0.0, 0.0, 1.0]))
    assert out[1, -1] == 0.0


def test_learnable_layer_sorts_bins_at_forward() -> None:
    """If gradients shuffle boundaries out of order, forward still produces a
    valid thermometer encoding (because it sorts internally).
    """
    layer = LearnablePiecewiseEncodingLayer(n_bins=4, learn_bins=True)
    # scramble the parameter on purpose
    with torch.no_grad():
        layer.bin_boundaries.copy_(torch.tensor([0.75, 0.0, 0.5, 1.0, 0.25]))

    out_scrambled = layer(torch.tensor([0.5]))

    # If we'd used the *sorted* boundaries [0, 0.25, 0.5, 0.75, 1.0] directly:
    layer_sorted = LearnablePiecewiseEncodingLayer(n_bins=4, learn_bins=False)
    with torch.no_grad():
        layer_sorted.bin_boundaries.copy_(torch.linspace(0, 1, 5))
    out_sorted = layer_sorted(torch.tensor([0.5]))

    torch.testing.assert_close(out_scrambled, out_sorted)


def test_learnable_layer_no_sort_when_not_learning() -> None:
    """`learn_bins=False` -> bins are treated as-is (no sorting). The user is
    responsible for monotonic boundaries; sorting is only safety net for grad
    updates pushing learnables past each other."""
    layer = LearnablePiecewiseEncodingLayer(n_bins=4, learn_bins=False)
    with torch.no_grad():
        layer.bin_boundaries.copy_(torch.tensor([0.75, 0.0, 0.5, 1.0, 0.25]))

    # this should differ from the sorted output, demonstrating the no-sort path
    layer_sorted = LearnablePiecewiseEncodingLayer(n_bins=4, learn_bins=False)
    with torch.no_grad():
        layer_sorted.bin_boundaries.copy_(torch.linspace(0, 1, 5))

    out = layer(torch.tensor([0.5]))
    out_sorted = layer_sorted(torch.tensor([0.5]))
    assert not torch.allclose(out, out_sorted), (
        "learn_bins=False should NOT sort - output should reflect raw (scrambled) bins"
    )


def test_learnable_layer_grad_flows_to_bins() -> None:
    """Boundaries receive gradients when `learn_bins=True`."""
    layer = LearnablePiecewiseEncodingLayer(n_bins=4, learn_bins=True)
    x = torch.tensor([0.3, 0.6, 0.9])
    out = layer(x)
    out.sum().backward()
    assert layer.bin_boundaries.grad is not None
    assert layer.bin_boundaries.grad.abs().sum().item() > 0.0


def test_learnable_layer_no_grad_to_bins_when_frozen() -> None:
    layer = LearnablePiecewiseEncodingLayer(n_bins=4, learn_bins=False)
    assert not layer.bin_boundaries.requires_grad


def test_learnable_layer_grad_flows_when_input_invalid() -> None:
    """All-invalid input should still produce a finite, well-defined output (the
    garbage encoding) - no NaNs in any backward path through the projection."""
    layer = LearnablePiecewiseEncodingLayer(n_bins=4, learn_bins=True, embedding_dim=4)
    x = torch.tensor([float("nan"), float("nan")])
    out = layer(x)
    assert torch.isfinite(out).all()
    out.sum().backward()
    # projection's weight got SOME gradient (from the garbage-slot contribution)
    assert layer.projection is not None
    assert layer.projection.weight.grad is not None
    assert torch.isfinite(layer.projection.weight.grad).all()


def test_learnable_layer_projection_and_activation() -> None:
    layer = LearnablePiecewiseEncodingLayer(n_bins=4, embedding_dim=6, act="ReLU", learn_bins=False)
    assert isinstance(layer.projection, nn.Linear)
    assert layer.projection.in_features == 5
    assert layer.projection.out_features == 6
    out = layer(torch.tensor([0.25, 0.5, 0.75]))
    assert out.shape == (3, 6)
    assert (out >= 0.0).all()


def test_learnable_layer_shape_agnostic_forward() -> None:
    layer = LearnablePiecewiseEncodingLayer(n_bins=3, learn_bins=False)
    for shape in [(5,), (2, 4), (2, 3, 4)]:
        x = torch.rand(*shape)
        out = layer(x)
        assert out.shape == shape + (4,)


def test_learnable_layer_out_of_range_clamps() -> None:
    """The clamp in `_compute_bin_fractions` means out-of-[0,1] inputs degrade
    gracefully: below -> all ramps 0, above -> all ramps 1, but garbage = 0
    because they're still 'finite'."""
    layer = LearnablePiecewiseEncodingLayer(n_bins=2, learn_bins=False)
    out_below = layer(torch.tensor([-1.0]))
    out_above = layer(torch.tensor([2.0]))

    torch.testing.assert_close(out_below, torch.tensor([[0.0, 0.0, 0.0]]))
    torch.testing.assert_close(out_above, torch.tensor([[1.0, 1.0, 0.0]]))


# ─────────────────────────────────────────────────────────────────────────────
# PiecewiseSpec
# ─────────────────────────────────────────────────────────────────────────────


def test_piecewise_spec_defaults() -> None:
    spec = PiecewiseSpec()
    assert spec.n_bins is None
    assert spec.learn_bins is True
    assert spec.bins_per_source is None
    assert spec.act is None


def test_piecewise_spec_is_frozen() -> None:
    spec = PiecewiseSpec(n_bins=8)
    with pytest.raises(Exception):  # dataclasses.FrozenInstanceError
        spec.n_bins = 16  # type: ignore[misc]


# ─────────────────────────────────────────────────────────────────────────────
# build_piecewise_encoder
# ─────────────────────────────────────────────────────────────────────────────


def test_build_quantile_piecewise() -> None:
    spec = PiecewiseSpec(
        bins_per_source={
            "ttH": [0.0, 1.0, 2.0, 3.0],
            "tt": [0.0, 2.0, 4.0, 6.0],
        }
    )
    mod = build_piecewise_encoder(transform="quantile_piecewise", ple_spec=spec, dim=8, field_name="x")
    assert isinstance(mod, PerSourceQuantilePiecewiseEncodingLayer)
    assert mod.projection is not None
    assert mod.projection.out_features == 8


def test_build_quantile_piecewise_requires_bins_per_source() -> None:
    """`quantile_piecewise` without bins_per_source must raise (it's the only
    way the composer can derive them from per-source quantile pickles)."""
    with pytest.raises(ValueError, match="bins_per_source"):
        build_piecewise_encoder(
            transform="quantile_piecewise",
            ple_spec=PiecewiseSpec(),
            dim=8,
            field_name="x",
        )

    with pytest.raises(ValueError, match="bins_per_source"):
        build_piecewise_encoder(transform="quantile_piecewise", ple_spec=None, dim=8, field_name="x")


def test_build_learnable_piecewise_default_n_bins() -> None:
    """If spec.n_bins is None the factory defaults to 16 bins."""
    mod = build_piecewise_encoder(
        transform="learnable_piecewise",
        ple_spec=PiecewiseSpec(),
        dim=8,
        field_name="x",
    )
    assert isinstance(mod, LearnablePiecewiseEncodingLayer)
    assert mod.n_ramps == 16
    assert mod.learn_bins is True


def test_build_learnable_piecewise_overrides() -> None:
    mod = build_piecewise_encoder(
        transform="learnable_piecewise",
        ple_spec=PiecewiseSpec(n_bins=8, learn_bins=False, act="ReLU"),
        dim=4,
        field_name="x",
    )
    assert isinstance(mod, LearnablePiecewiseEncodingLayer)
    assert mod.n_ramps == 8
    assert mod.learn_bins is False
    assert isinstance(mod.act, nn.ReLU)


def test_build_learnable_piecewise_none_spec() -> None:
    """A `None` spec is allowed for the learnable variant."""
    mod = build_piecewise_encoder(transform="learnable_piecewise", ple_spec=None, dim=4, field_name="x")
    assert isinstance(mod, LearnablePiecewiseEncodingLayer)
    assert mod.n_ramps == 16  # default


def test_build_unknown_transform_raises() -> None:
    with pytest.raises(ValueError, match="unsupported piecewise transform"):
        build_piecewise_encoder(transform="bogus", ple_spec=PiecewiseSpec(), dim=8, field_name="x")


# ─────────────────────────────────────────────────────────────────────────────
# end-to-end forward equivalence: per-source layer matches a single-source one
# ─────────────────────────────────────────────────────────────────────────────


def test_per_source_matches_single_source_layer() -> None:
    """Per-source layer with a single source + no projection should equal the
    single-source layer using the same bins."""
    bins = [0.0, 1.0, 2.0, 3.0]
    single = QuantilePiecewiseEncodingLayer(field_name="x", quantile_bins=bins)
    multi = PerSourceQuantilePiecewiseEncodingLayer(field_name="x", bins_per_source={"only": bins})

    x = torch.tensor([0.5, 1.5, 2.5, float("nan")])
    out_single = single(x)
    out_multi = multi(x, source_name="only")
    torch.testing.assert_close(out_single, out_multi)


def test_quantile_layer_idempotent_on_evaluation() -> None:
    """Repeated forward calls are deterministic (no internal state mutation)."""
    layer = QuantilePiecewiseEncodingLayer(field_name="x", quantile_bins=[0.0, 1.0, 2.0, 3.0])
    x = torch.linspace(-1.0, 4.0, 11)
    a = layer(x)
    b = layer(x)
    torch.testing.assert_close(a, b)


# ─────────────────────────────────────────────────────────────────────────────
# Round-trip with realistic on-disk quantile bins
#
# `seesawml quantiles` saves a pickle of
#   ``dict[modality][field] = np.ndarray(dtype=float32, sorted)``
# (see ``seesawml/preprocessing/quantiles.py``). The composer flips this into
# ``{source: bins}`` per field and hands it to ``PerSourceQuantilePiecewiseEncodingLayer``.
# These tests verify the layer survives that real pickled-bins path: float32,
# possibly-duplicate sorted values, and the actual pickle round-trip.
# ─────────────────────────────────────────────────────────────────────────────


def _tdigest_style_bins(samples: np.ndarray, n_bins: int) -> np.ndarray:
    """Mimic the production bin-fitting: linspace(0,1,n+1) quantiles of the data,
    cast to float32 and sorted - exactly what `seesawml quantiles` writes."""
    probs = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.quantile(samples, probs).astype(np.float32)
    return np.sort(bins)


def test_quantile_layer_accepts_float32_numpy_bins() -> None:
    """The on-disk dtype is float32 - layer must accept it without dtype mismatch."""
    rng = np.random.default_rng(0)
    bins = _tdigest_style_bins(rng.standard_normal(10_000), n_bins=32)
    assert bins.dtype == np.float32

    layer = QuantilePiecewiseEncodingLayer(field_name="x", quantile_bins=bins)
    assert layer._finite_bins.dtype == torch.float32

    x = torch.randn(64)
    out = layer(x)
    assert out.shape == (64, 33)  # n_bins (32 ramps + garbage)
    assert torch.isfinite(out).all()


def test_quantile_layer_pickle_round_trip_of_bins() -> None:
    """A pickled-then-reloaded bin array (the production storage path) feeds the
    layer unchanged. Catches regressions where the layer requires lists, not arrays.
    """
    import pickle

    rng = np.random.default_rng(1)
    field_bins_pkl: dict[str, dict[str, np.ndarray]] = {
        "jets": {
            "jet_pt": _tdigest_style_bins(rng.exponential(scale=50.0, size=20_000), n_bins=16),
            "jet_eta": _tdigest_style_bins(rng.standard_normal(20_000) * 1.5, n_bins=16),
        }
    }
    blob = pickle.dumps(field_bins_pkl)
    loaded = pickle.loads(blob)

    bins = loaded["jets"]["jet_pt"]
    layer = QuantilePiecewiseEncodingLayer(field_name="jet_pt", quantile_bins=bins, embedding_dim=8)
    x = torch.tensor([0.0, 10.0, 50.0, 200.0, float("nan")])
    out = layer(x)
    assert out.shape == (5, 8)
    assert torch.isfinite(out).all()


def test_quantile_layer_state_dict_round_trip_preserves_bins() -> None:
    """When a trained model is checkpointed, the `_finite_bins` buffer must
    round-trip exactly through `state_dict` so inference reproduces training."""
    bins = _tdigest_style_bins(np.random.default_rng(2).standard_normal(5_000), n_bins=16)
    src = QuantilePiecewiseEncodingLayer(field_name="x", quantile_bins=bins, embedding_dim=4)

    # build a fresh layer with *different* bins, then load src's state_dict into it
    other_bins = _tdigest_style_bins(np.random.default_rng(99).standard_normal(5_000), n_bins=16)
    dst = QuantilePiecewiseEncodingLayer(field_name="x", quantile_bins=other_bins, embedding_dim=4)
    dst.load_state_dict(src.state_dict())

    torch.testing.assert_close(dst._finite_bins, src._finite_bins)

    x = torch.randn(20)
    torch.testing.assert_close(src(x), dst(x))


def test_quantile_layer_handles_realistic_collapsed_bins() -> None:
    """Skewed data (e.g. many zero-jet events) produces collapsed quantile bins.
    The layer must produce finite output and the (last - first) thermometer
    structure must still hold.
    """
    # 80 % zeros, 20 % long-tail exponential - common for pt-of-Nth-jet features
    rng = np.random.default_rng(3)
    samples = np.concatenate([np.zeros(8000), rng.exponential(scale=30.0, size=2000)])
    bins = _tdigest_style_bins(samples, n_bins=16)
    # the first several boundaries are guaranteed to be 0 (collapsed)
    assert (bins[:5] == 0.0).all()

    layer = QuantilePiecewiseEncodingLayer(field_name="pt", quantile_bins=bins)
    x = torch.tensor([-1.0, 0.0, 5.0, 25.0, 1000.0, float("nan")])
    out = layer(x)
    assert torch.isfinite(out).all()

    # garbage slot off for finite inputs, on for NaN
    torch.testing.assert_close(out[:, -1], torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 1.0]))
    # below-min and above-max saturate correctly
    torch.testing.assert_close(out[0, :-1], torch.zeros(layer.n_ramps))  # x=-1 -> all zeros
    torch.testing.assert_close(out[4, :-1], torch.ones(layer.n_ramps))  # x=1000 -> all ones


def test_per_source_from_loaded_pickle_dispatches_correctly() -> None:
    """Full end-to-end on the production data shape:
    1. fit per-source quantile bins,
    2. pickle the resulting `{source: bins}` mapping,
    3. unpickle and build a `PerSourceQuantilePiecewiseEncodingLayer`,
    4. forward returns finite per-source-distinct encodings.
    """
    import pickle

    rng = np.random.default_rng(4)
    # two sources with very different pt distributions
    bins_per_source: dict[str, np.ndarray] = {
        "ttH": _tdigest_style_bins(rng.exponential(scale=30.0, size=20_000), n_bins=8),
        "ttbar": _tdigest_style_bins(rng.exponential(scale=80.0, size=20_000), n_bins=8),
    }
    # round-trip via pickle so we hit the exact bytes the composer would see
    loaded = pickle.loads(pickle.dumps(bins_per_source))

    layer = PerSourceQuantilePiecewiseEncodingLayer(
        field_name="jet_pt",
        bins_per_source=loaded,
        embedding_dim=4,
    )

    x = torch.tensor([10.0, 30.0, 100.0, float("nan")])
    out_ttH = layer(x, source_name="ttH")
    out_tt = layer(x, source_name="ttbar")
    assert out_ttH.shape == out_tt.shape == (4, 4)
    assert torch.isfinite(out_ttH).all() and torch.isfinite(out_tt).all()

    # garbage row identical across sources (both projections share weights,
    # both compress to [0, ..., 0, 1] before projection)
    torch.testing.assert_close(out_ttH[3], out_tt[3])
    # but the same finite x at sources with different bin scales must differ
    assert not torch.allclose(out_ttH[1], out_tt[1])


def test_per_source_state_dict_round_trip() -> None:
    """Same as the single-source state_dict check but for the per-source wrapper:
    each per-source sublayer's `_finite_bins` must round-trip through state_dict.
    """
    rng = np.random.default_rng(5)
    bins_per_source = {
        "A": _tdigest_style_bins(rng.standard_normal(5_000), n_bins=8),
        "B": _tdigest_style_bins(rng.standard_normal(5_000) * 5, n_bins=8),
    }
    src = PerSourceQuantilePiecewiseEncodingLayer(
        field_name="x",
        bins_per_source=bins_per_source,  # type: ignore[arg-type]
        embedding_dim=4,  # type: ignore[arg-type]
    )

    # destination has different bins; load_state_dict should overwrite them
    other = {
        "A": _tdigest_style_bins(rng.standard_normal(5_000), n_bins=8),
        "B": _tdigest_style_bins(rng.standard_normal(5_000), n_bins=8),
    }
    dst = PerSourceQuantilePiecewiseEncodingLayer(
        field_name="x",
        bins_per_source=other,  # type: ignore[arg-type]
        embedding_dim=4,  # type: ignore[arg-type]
    )
    dst.load_state_dict(src.state_dict())

    for key in src.layers:
        torch.testing.assert_close(dst.layers[key]._finite_bins, src.layers[key]._finite_bins)

    x = torch.randn(10)
    for source in ("A", "B"):
        torch.testing.assert_close(src(x, source_name=source), dst(x, source_name=source))


def test_quantile_layer_double_input_works_with_float32_bins() -> None:
    """Bins stored as float32 mustn't break when the forward receives float64
    inputs (e.g. coming from numpy without explicit casting).
    """
    bins = _tdigest_style_bins(np.random.default_rng(6).standard_normal(5_000), n_bins=8)
    assert bins.dtype == np.float32
    layer = QuantilePiecewiseEncodingLayer(field_name="x", quantile_bins=bins)

    x_f64 = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
    out = layer(x_f64)
    assert torch.isfinite(out).all()
    # Output dtype follows the broadcast / promotion rules - just assert it's finite.


# ─────────────────────────────────────────────────────────────────────────────
# Edge cases: minimums, empty input, state_dict for the LEARNABLE variant
# ─────────────────────────────────────────────────────────────────────────────


def test_compute_bin_fractions_empty_input() -> None:
    """Zero-length x is legal (e.g. empty event in varlen pack) - output is (0, n_ramps)."""
    bins = torch.tensor([0.0, 1.0, 2.0])
    lower, upper = bins[:-1], bins[1:]
    z = _compute_bin_fractions(torch.tensor([]), lower, upper)
    assert z.shape == (0, 2)


def test_quantile_layer_empty_input() -> None:
    """Empty input -> empty output preserving feature dim."""
    layer = QuantilePiecewiseEncodingLayer(field_name="x", quantile_bins=[0.0, 1.0, 2.0])
    out = layer(torch.tensor([]))
    assert out.shape == (0, 3)


def test_quantile_layer_minimum_two_bin_boundaries() -> None:
    """With exactly 2 boundaries we get n_ramps=1 — the simplest non-degenerate
    case. Thermometer encoding still applies.
    """
    layer = QuantilePiecewiseEncodingLayer(field_name="x", quantile_bins=[0.0, 1.0])
    assert layer.n_ramps == 1
    assert layer.n_bins == 2
    out = layer(torch.tensor([-1.0, 0.0, 0.5, 1.0, 2.0, float("nan")]))
    expected = torch.tensor(
        [
            [0.0, 0.0],  # below lower -> ramp 0, garbage 0
            [0.0, 0.0],  # at lower
            [0.5, 0.0],  # halfway
            [1.0, 0.0],  # at upper
            [1.0, 0.0],  # above upper
            [0.0, 1.0],  # garbage
        ]
    )
    torch.testing.assert_close(out, expected)


def test_learnable_layer_n_bins_one_minimum() -> None:
    """`n_bins=1` is the minimum that the constructor allows. Verify the whole
    pipeline (forward, gradient) still works.
    """
    layer = LearnablePiecewiseEncodingLayer(n_bins=1, learn_bins=True)
    assert layer.n_ramps == 1
    assert layer.n_bins == 2
    out = layer(torch.tensor([0.5]))
    assert out.shape == (1, 2)

    # gradient still flows through the single ramp
    out.sum().backward()
    assert layer.bin_boundaries.grad is not None
    assert layer.bin_boundaries.grad.abs().sum() > 0


def test_learnable_layer_empty_input() -> None:
    layer = LearnablePiecewiseEncodingLayer(n_bins=3, learn_bins=False)
    out = layer(torch.tensor([]))
    assert out.shape == (0, 4)


def test_learnable_layer_state_dict_round_trip_with_learnable_bins() -> None:
    """When `learn_bins=True`, `bin_boundaries` is a `Parameter`. Checkpoint
    save/load must preserve the *trained* boundary values exactly.
    """
    src = LearnablePiecewiseEncodingLayer(n_bins=4, learn_bins=True, embedding_dim=4)
    with torch.no_grad():
        src.bin_boundaries.copy_(torch.tensor([0.0, 0.1, 0.4, 0.9, 1.0]))

    dst = LearnablePiecewiseEncodingLayer(n_bins=4, learn_bins=True, embedding_dim=4)
    # confirm they start different
    assert not torch.allclose(dst.bin_boundaries, src.bin_boundaries)
    dst.load_state_dict(src.state_dict())
    torch.testing.assert_close(dst.bin_boundaries, src.bin_boundaries)

    x = torch.tensor([0.05, 0.5, 0.95])
    torch.testing.assert_close(src(x), dst(x))


def test_learnable_layer_state_dict_round_trip_with_frozen_bins() -> None:
    """When `learn_bins=False`, `bin_boundaries` is a buffer (still in state_dict)."""
    src = LearnablePiecewiseEncodingLayer(n_bins=4, learn_bins=False)
    with torch.no_grad():
        src.bin_boundaries.copy_(torch.tensor([0.0, 0.2, 0.5, 0.8, 1.0]))

    dst = LearnablePiecewiseEncodingLayer(n_bins=4, learn_bins=False)
    dst.load_state_dict(src.state_dict())
    torch.testing.assert_close(dst.bin_boundaries, src.bin_boundaries)


def test_learnable_layer_grad_flows_through_sorted_path() -> None:
    """`torch.sort` is differentiable - gradients on the sorted output must
    propagate back to the unsorted `bin_boundaries` Parameter regardless of
    sort order.
    """
    layer = LearnablePiecewiseEncodingLayer(n_bins=4, learn_bins=True)
    # set boundaries in non-monotonic order so the sort is non-trivial
    with torch.no_grad():
        layer.bin_boundaries.copy_(torch.tensor([0.75, 0.0, 0.5, 1.0, 0.25]))

    x = torch.tensor([0.1, 0.4, 0.7])
    layer(x).sum().backward()
    grad = layer.bin_boundaries.grad
    assert grad is not None
    assert torch.isfinite(grad).all()
    # at least one boundary received a non-zero gradient
    assert grad.abs().sum() > 0


def test_per_source_layer_train_mode_deterministic() -> None:
    """No dropout / random op inside the per-source layer - train mode must
    produce the same output twice."""
    layer = PerSourceQuantilePiecewiseEncodingLayer(
        field_name="x", bins_per_source={"A": [0.0, 1.0, 2.0]}, embedding_dim=4
    )
    layer.train()
    x = torch.tensor([0.5, 1.5])
    a = layer(x, source_name="A")
    b = layer(x, source_name="A")
    torch.testing.assert_close(a, b)


def test_learnable_layer_no_inplace_modification_of_bins_at_forward() -> None:
    """The forward-time sort must not modify the parameter in-place. Otherwise
    the optimizer's stored state goes out of sync with the parameter values.
    """
    layer = LearnablePiecewiseEncodingLayer(n_bins=4, learn_bins=True)
    with torch.no_grad():
        layer.bin_boundaries.copy_(torch.tensor([0.75, 0.0, 0.5, 1.0, 0.25]))
    before = layer.bin_boundaries.detach().clone()
    _ = layer(torch.tensor([0.5]))
    after = layer.bin_boundaries.detach().clone()
    torch.testing.assert_close(before, after)


def test_quantile_layer_consecutive_boundaries_with_collapsed_pair() -> None:
    """Multiple adjacent collapsed boundaries (e.g. 3 consecutive equal values
    from a strongly clustered feature) shouldn't blow up the safe_widths floor.
    """
    layer = QuantilePiecewiseEncodingLayer(field_name="x", quantile_bins=[0.0, 1.0, 1.0, 1.0, 2.0])
    out = layer(torch.tensor([0.5, 1.0, 1.5]))
    assert torch.isfinite(out).all()
    assert (out >= 0.0).all() and (out <= 1.0).all()
