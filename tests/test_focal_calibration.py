"""Tests for focal_calibration.py and focal calibration wrappers."""

import math
import pathlib

import pytest
import torch
from torch import nn

from seesawml.models.calibration import (
    EventsFocalTemperatureWrapperModel,
    EventsFocalWrapperModel,
    FullFocalTemperatureWrapperModel,
    FullFocalWrapperModel,
    get_calibration_wrapper,
)
from seesawml.models.focal_calibration import (
    FocalPosteriorCorrection,
    _h_gamma,
    _phi_gamma,
    focal_posterior_correction,
)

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


class _DummyEventsModel(nn.Module):
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return X[:, :NUM_CLASSES]


class _DummyFullModel(nn.Module):
    def forward(self, X_events: torch.Tensor, Xs: list[torch.Tensor], **kwargs: object) -> torch.Tensor:
        assert len(Xs) == 1
        assert "type_tensors" in kwargs
        return X_events[:, :NUM_CLASSES]


class TestFocalWrapperModels:
    def test_get_calibration_wrapper_events(self) -> None:
        assert get_calibration_wrapper("focal", events_only=True) is EventsFocalWrapperModel
        assert get_calibration_wrapper("focal_temperature", events_only=True) is EventsFocalTemperatureWrapperModel

    def test_get_calibration_wrapper_full(self) -> None:
        assert get_calibration_wrapper("focal", events_only=False) is FullFocalWrapperModel
        assert get_calibration_wrapper("focal_temperature", events_only=False) is FullFocalTemperatureWrapperModel

    @pytest.mark.parametrize(
        "wrapper",
        [
            EventsFocalWrapperModel(_DummyEventsModel(), gamma=2.0),
            EventsFocalTemperatureWrapperModel(_DummyEventsModel(), temperature=torch.ones(1), gamma=2.0),
        ],
    )
    def test_events_wrappers_forward(self, wrapper: nn.Module) -> None:
        X = torch.randn(8, NUM_CLASSES + 2)
        out = wrapper(X)
        assert out.shape == (8, NUM_CLASSES)
        assert torch.isfinite(out).all()

    @pytest.mark.parametrize(
        "wrapper",
        [
            FullFocalWrapperModel(_DummyFullModel(), gamma=2.0),
            FullFocalTemperatureWrapperModel(_DummyFullModel(), temperature=torch.ones(1), gamma=2.0),
        ],
    )
    def test_full_wrappers_forward(self, wrapper: nn.Module) -> None:
        X = torch.randn(8, NUM_CLASSES + 2)
        out = wrapper(X, [torch.randn(8, 3, 2)], type_tensors=[None])
        assert out.shape == (8, NUM_CLASSES)
        assert torch.isfinite(out).all()


class TestFocalWrapperGammaPersistence:
    """Gamma must survive a state_dict round-trip so ``load_model_from_config``
    can reconstruct the calibrated wrapper from a ``_calib.ckpt``.

    Before this was fixed, ``gamma`` was a plain Python attribute and did not
    appear in ``state_dict()`` — reloading a calibrated checkpoint silently
    dropped gamma and the resulting wrapper could not be constructed.
    """

    def test_events_gamma_in_state_dict(self) -> None:
        base = nn.Linear(3, NUM_CLASSES)
        wrap = EventsFocalWrapperModel(base, gamma=2.5)
        sd = wrap.state_dict()
        assert "gamma" in sd
        assert sd["gamma"].item() == pytest.approx(2.5)

    def test_full_gamma_in_state_dict(self) -> None:
        wrap = FullFocalWrapperModel(_DummyFullModel(), gamma=1.75)
        sd = wrap.state_dict()
        assert "gamma" in sd
        assert sd["gamma"].item() == pytest.approx(1.75)

    def test_events_focal_temperature_keys(self) -> None:
        wrap = EventsFocalTemperatureWrapperModel(
            nn.Linear(3, NUM_CLASSES),
            temperature=torch.tensor(1.3),
            gamma=2.0,
        )
        sd = wrap.state_dict()
        assert "gamma" in sd
        assert "temperature" in sd

    def test_gamma_accepts_tensor_on_construction(self) -> None:
        # Mirrors how ``load_model_from_config`` forwards wrap_kwargs: the
        # gamma value arrives as a scalar tensor rather than a Python float.
        base = nn.Linear(3, NUM_CLASSES)
        gamma_tensor = torch.tensor(3.0, dtype=torch.float32)
        wrap = EventsFocalWrapperModel(base, gamma=gamma_tensor)
        assert wrap.gamma.item() == pytest.approx(3.0)

    def test_forward_matches_closed_form(self) -> None:
        torch.manual_seed(0)
        base = nn.Linear(5, NUM_CLASSES)
        wrap = EventsFocalWrapperModel(base, gamma=2.0)
        wrap.eval()
        x = torch.randn(16, 5)
        expected = focal_posterior_correction(torch.softmax(base(x), dim=-1), gamma=2.0).log()
        torch.testing.assert_close(wrap(x), expected, atol=1e-6, rtol=1e-5)

    def test_state_dict_round_trip_preserves_forward(self) -> None:
        torch.manual_seed(0)
        base = nn.Linear(5, NUM_CLASSES)
        wrap1 = EventsFocalWrapperModel(base, gamma=2.0)
        wrap1.eval()

        sd = wrap1.state_dict()
        # Reconstruct via the wrap_kwargs-style path (gamma as tensor) and then
        # load the full state_dict, which is the sequence load_model_from_config uses.
        base2 = nn.Linear(5, NUM_CLASSES)
        wrap2 = EventsFocalWrapperModel(base2, gamma=sd["gamma"])
        wrap2.load_state_dict(sd)
        wrap2.eval()

        x = torch.randn(8, 5)
        torch.testing.assert_close(wrap1(x), wrap2(x), atol=1e-7, rtol=1e-6)
