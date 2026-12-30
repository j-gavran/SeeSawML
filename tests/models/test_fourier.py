"""Tests for :mod:`seesawml.models.embeddings.fourier`.

The encoders of one value (`FourierEncodingLayer`) and of one angle (`AngleEncodingLayer`): their frequencies, the
closed form, the wrap of an angle, and the vector of a missing value.
"""

import math

import pytest
import torch
from seesawml.models.embeddings.fourier import AngleEncodingLayer, FourierEncodingLayer
from torch import nn
from torch.nn import functional

_LAYERS = [FourierEncodingLayer, AngleEncodingLayer]


@pytest.mark.parametrize("layer_cls", _LAYERS)
@pytest.mark.parametrize("shape", [(5,), (2, 3), (0,)])
def test_the_output_has_one_vector_per_value(layer_cls: type[FourierEncodingLayer], shape: tuple[int, ...]) -> None:
    assert layer_cls(dim=8)(torch.zeros(shape)).shape == (*shape, 8)


@pytest.mark.parametrize("highest", [1.0, 5.0])
def test_the_frequencies_start_evenly_spaced_on_a_log_scale(highest: float) -> None:
    layer = FourierEncodingLayer(dim=8, n_frequencies=5, max_frequency=highest)
    assert isinstance(layer.frequencies, nn.Parameter)
    assert layer.frequencies[0].item() == pytest.approx(0.05)
    assert layer.frequencies[-1].item() == pytest.approx(highest)

    steps = layer.frequencies[1:] / layer.frequencies[:-1]
    torch.testing.assert_close(steps, steps[0].expand(4), rtol=1e-5, atol=0.0)


def test_fixed_frequencies_are_saved_but_not_trained() -> None:
    layer = FourierEncodingLayer(dim=8, learn_frequencies=False)
    assert [name for name, _ in layer.named_parameters()] == ["projection.weight"]
    assert "frequencies" in layer.state_dict()


def test_the_harmonics_of_an_angle_are_fixed() -> None:
    layer = AngleEncodingLayer(dim=8, n_frequencies=3)
    assert [name for name, _ in layer.named_parameters()] == ["projection.weight"]
    torch.testing.assert_close(2 * math.pi * layer.frequencies, torch.tensor([1.0, 2.0, 3.0]))


def test_the_projection_reads_sines_cosines_value_and_flag() -> None:
    layer = FourierEncodingLayer(dim=8, n_frequencies=2, act=None)
    x = torch.tensor([0.3, -1.2])

    phase = 2 * math.pi * x[:, None] * layer.frequencies
    expected = torch.cat([phase.sin(), phase.cos(), x[:, None], torch.zeros(2, 1)], dim=1)
    torch.testing.assert_close(layer(x), expected @ layer.projection.weight.T)


def test_the_two_ends_of_an_angle_have_the_same_encoding() -> None:
    layer = AngleEncodingLayer(dim=8)
    torch.testing.assert_close(layer(torch.tensor([-math.pi])), layer(torch.tensor([math.pi])))
    torch.testing.assert_close(layer(torch.tensor([0.4])), layer(torch.tensor([0.4 + 2 * math.pi])))


@pytest.mark.parametrize("layer_cls", _LAYERS)
def test_a_missing_value_has_its_own_vector(layer_cls: type[FourierEncodingLayer]) -> None:
    layer = layer_cls(dim=8)
    out = layer(torch.tensor([0.0, float("nan"), float("inf"), -float("inf")]))

    missing = functional.silu(layer.projection.weight[:, -1])
    torch.testing.assert_close(out[1:], missing.expand(3, 8))
    assert not torch.allclose(out[0], missing)
    torch.testing.assert_close(out[:1], layer(torch.tensor([0.0])))


def test_missing_values_give_the_frequencies_no_gradient() -> None:
    layer = FourierEncodingLayer(dim=8)
    layer(torch.tensor([float("nan"), float("inf")])).sum().backward()
    assert layer.frequencies.grad is not None
    assert layer.projection.weight.grad is not None
    assert not layer.frequencies.grad.any()
    assert torch.isfinite(layer.projection.weight.grad).all()

    layer(torch.tensor([float("nan"), 0.5])).sum().backward()
    assert torch.isfinite(layer.frequencies.grad).all()
    assert layer.frequencies.grad.any()


@pytest.mark.parametrize("layer_cls", _LAYERS)
def test_the_activation_can_be_left_out(layer_cls: type[FourierEncodingLayer]) -> None:
    layer, linear = layer_cls(dim=8), layer_cls(dim=8, act=None)
    linear.load_state_dict(layer.state_dict())

    x = torch.linspace(-3, 3, 20)
    torch.testing.assert_close(layer(x), functional.silu(linear(x)))


@pytest.mark.parametrize("layer_cls", _LAYERS)
def test_no_frequencies_raise(layer_cls: type[FourierEncodingLayer]) -> None:
    with pytest.raises(ValueError, match="n_frequencies >= 1, got 0"):
        layer_cls(dim=8, n_frequencies=0)
