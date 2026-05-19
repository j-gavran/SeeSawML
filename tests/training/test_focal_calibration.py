"""Tests for the analytical focal-loss posterior correction (Psi^gamma).

Covers the public API of ``seesawml.calibration.focal_calibration`` —
the pure-math reweighting that recovers true class-posterior
probabilities from focal-loss-trained network outputs.
"""

import math
import pathlib

import pytest
import torch
from seesawml.calibration.focal_calibration import (
    FocalPosteriorCorrection,
    _h_gamma,
    _phi_gamma,
    focal_posterior_correction,
)
from torch import nn

ATOL = 1e-5
RTOL = 1e-4
NUM_CLASSES = 4


class TestGammaZeroIdentity:
    def test_multiclass(self) -> None:
        probs = torch.tensor([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]])
        result = focal_posterior_correction(probs, gamma=0.0)
        torch.testing.assert_close(result, probs, atol=ATOL, rtol=RTOL)

    def test_binary(self) -> None:
        probs = torch.tensor([0.9, 0.1, 0.5, 0.7])
        result = focal_posterior_correction(probs, gamma=0.0)
        torch.testing.assert_close(result, probs, atol=ATOL, rtol=RTOL)


class TestSumToOne:
    @pytest.mark.parametrize("gamma", [0.5, 1.0, 2.0, 3.0, 5.0])
    def test_multiclass_sums(self, gamma: float) -> None:
        probs = torch.softmax(torch.randn(32, 5), dim=-1)
        result = focal_posterior_correction(probs, gamma)
        sums = result.sum(dim=-1)
        torch.testing.assert_close(sums, torch.ones(32), atol=ATOL, rtol=RTOL)

    @pytest.mark.parametrize("gamma", [0.5, 1.0, 2.0, 5.0])
    def test_binary_bounded(self, gamma: float) -> None:
        probs = torch.sigmoid(torch.randn(64))
        result = focal_posterior_correction(probs, gamma)
        assert (result >= 0.0).all()
        assert (result <= 1.0).all()


class TestArgmaxPreserved:
    @pytest.mark.parametrize("gamma", [1.0, 2.0, 5.0])
    def test_multiclass(self, gamma: float) -> None:
        probs = torch.softmax(torch.randn(100, 4), dim=-1)
        result = focal_posterior_correction(probs, gamma)
        assert (probs.argmax(dim=-1) == result.argmax(dim=-1)).all()

    @pytest.mark.parametrize("gamma", [1.0, 2.0, 5.0])
    def test_binary(self, gamma: float) -> None:
        probs = torch.sigmoid(torch.randn(100))
        result = focal_posterior_correction(probs, gamma)
        assert ((probs > 0.5) == (result > 0.5)).all()


class TestMonotonicity:
    @pytest.mark.parametrize("gamma", [0.5, 1.0, 2.0, 3.0])
    def test_h_strictly_increasing(self, gamma: float) -> None:
        v = torch.linspace(0.01, 0.99, 500)
        h = _h_gamma(v, gamma)
        diffs = h[1:] - h[:-1]
        assert (diffs > 0).all(), f"h^gamma not strictly increasing for gamma={gamma}"


class TestKnownValues:
    def test_multiclass_gamma2(self) -> None:
        v = torch.tensor([[0.6, 0.3, 0.1]])
        result = focal_posterior_correction(v, gamma=2.0)
        expected = torch.tensor([[0.7946, 0.1617, 0.0438]])
        torch.testing.assert_close(result, expected, atol=2e-3, rtol=1e-2)

        assert result[0, 0] > v[0, 0]
        assert result[0, 1] < v[0, 1]
        assert result[0, 2] < v[0, 2]

    def test_phi_gamma2_at_0p6(self) -> None:
        v = torch.tensor([0.6])
        phi = _phi_gamma(v, gamma=2.0)
        expected = 0.4**2 - 2 * 0.4 * 0.6 * math.log(0.6)
        torch.testing.assert_close(phi, torch.tensor([expected]), atol=1e-6, rtol=1e-5)


class TestUniformFixedPoint:
    @pytest.mark.parametrize("K", [2, 3, 5, 10])
    @pytest.mark.parametrize("gamma", [1.0, 2.0, 5.0])
    def test_uniform(self, K: int, gamma: float) -> None:
        probs = torch.full((4, K), 1.0 / K)
        result = focal_posterior_correction(probs, gamma)
        torch.testing.assert_close(result, probs, atol=ATOL, rtol=RTOL)


class TestBinaryCase:
    def test_shape(self) -> None:
        probs = torch.tensor([0.8, 0.3, 0.5])
        result = focal_posterior_correction(probs, gamma=2.0)
        assert result.shape == probs.shape

    def test_symmetric(self) -> None:
        p = torch.tensor([0.7])
        q = torch.tensor([0.3])
        r_p = focal_posterior_correction(p, gamma=2.0)
        r_q = focal_posterior_correction(q, gamma=2.0)
        torch.testing.assert_close(r_p + r_q, torch.tensor([1.0]), atol=ATOL, rtol=RTOL)

    def test_half_is_fixed(self) -> None:
        p = torch.tensor([0.5])
        for gamma in [1.0, 2.0, 5.0]:
            result = focal_posterior_correction(p, gamma)
            torch.testing.assert_close(result, p, atol=ATOL, rtol=RTOL)


class TestEdgeCases:
    def test_near_zero(self) -> None:
        probs = torch.tensor([[1e-6, 0.5, 1.0 - 1e-6 - 0.5]])
        result = focal_posterior_correction(probs, gamma=2.0)
        assert torch.isfinite(result).all()
        assert (result >= 0).all()
        assert result.sum(dim=-1).allclose(torch.tensor([1.0]), atol=ATOL)

    def test_near_one(self) -> None:
        probs = torch.tensor([[0.999, 0.0005, 0.0005]])
        result = focal_posterior_correction(probs, gamma=2.0)
        assert torch.isfinite(result).all()
        assert (result >= 0).all()
        assert result.sum(dim=-1).allclose(torch.tensor([1.0]), atol=ATOL)

    def test_binary_near_one(self) -> None:
        probs = torch.tensor([0.999, 0.001])
        result = focal_posterior_correction(probs, gamma=2.0)
        assert torch.isfinite(result).all()
        assert (result >= 0).all()
        assert (result <= 1).all()


class TestModuleWrapper:
    @pytest.mark.parametrize("gamma", [1.0, 2.0])
    def test_multiclass_match(self, gamma: float) -> None:
        probs = torch.softmax(torch.randn(8, 4), dim=-1)
        mod = FocalPosteriorCorrection(gamma=gamma, num_classes=4)
        mod_result = mod(probs)
        func_result = focal_posterior_correction(probs, gamma)
        torch.testing.assert_close(mod_result, func_result, atol=1e-7, rtol=1e-6)

    def test_extra_repr(self) -> None:
        mod = FocalPosteriorCorrection(gamma=2.0, num_classes=3)
        assert "gamma=2.0" in repr(mod)


class TestONNXTraceability:
    def test_multiclass_traces(self, tmp_path: pathlib.Path) -> None:
        mod = FocalPosteriorCorrection(gamma=2.0, num_classes=4)
        mod.eval()
        dummy = torch.softmax(torch.randn(2, 4), dim=-1)
        onnx_path = str(tmp_path / "focal_correction_mc.onnx")
        torch.onnx.export(
            mod,
            (dummy,),
            onnx_path,
            input_names=["probs"],
            output_names=["calibrated"],
            dynamic_axes={"probs": {0: "batch"}, "calibrated": {0: "batch"}},
            opset_version=17,
        )
        assert (tmp_path / "focal_correction_mc.onnx").exists()

    def test_binary_traces(self, tmp_path: pathlib.Path) -> None:
        class BinaryWrapper(nn.Module):
            def __init__(self, gamma: float) -> None:
                super().__init__()
                self.gamma = gamma

            def forward(self, probs: torch.Tensor) -> torch.Tensor:
                return focal_posterior_correction(probs, self.gamma)

        mod = BinaryWrapper(gamma=2.0)
        mod.eval()
        dummy = torch.sigmoid(torch.randn(4))
        onnx_path = str(tmp_path / "focal_correction_bin.onnx")
        torch.onnx.export(
            mod,
            (dummy,),
            onnx_path,
            input_names=["probs"],
            output_names=["calibrated"],
            dynamic_axes={"probs": {0: "batch"}, "calibrated": {0: "batch"}},
            opset_version=17,
        )
        assert (tmp_path / "focal_correction_bin.onnx").exists()


class TestCorrectionDirection:
    @pytest.mark.parametrize("gamma", [1.0, 2.0, 3.0])
    def test_dominant_class_boosted(self, gamma: float) -> None:
        probs = torch.tensor([[0.7, 0.2, 0.1]])
        result = focal_posterior_correction(probs, gamma)
        assert result[0, 0] > probs[0, 0]

    def test_negative_gamma_raises(self) -> None:
        probs = torch.tensor([[0.6, 0.3, 0.1]])
        with pytest.raises(ValueError, match="gamma must be >= 0"):
            focal_posterior_correction(probs, gamma=-1.0)

    @pytest.mark.parametrize("gamma", [1.0, 2.0, 3.0])
    def test_larger_gamma_stronger(self, gamma: float) -> None:
        probs = torch.tensor([[0.6, 0.3, 0.1]])
        r1 = focal_posterior_correction(probs, gamma=1.0)
        r2 = focal_posterior_correction(probs, gamma=gamma)
        if gamma > 1.0:
            assert r2[0, 0] > r1[0, 0]
