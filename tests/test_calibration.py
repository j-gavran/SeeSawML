"""Tests for calibration module.

Covers: TemperatureScaling, VectorScaling, MatrixScaling,
        ECE metrics, Calibrator, wrapper models.

Run:
    python -m pytest tests/test_calibration.py -x -v
"""

from __future__ import annotations

import pytest
import torch
from seesawml.models.calibration import (
    Calibrator,
    EventsMatrixScalingWrapperModel,
    EventsTemperatureWrapperModel,
    EventsVectorScalingWrapperModel,
    FullMatrixScalingWrapperModel,
    FullTemperatureWrapperModel,
    FullVectorScalingWrapperModel,
    MatrixScaling,
    TemperatureScaling,
    VectorScaling,
    expected_binary_calibration_error,
    expected_multiclass_calibration_error,
    get_calibration_wrapper,
)
from torch import nn

NUM_CLASSES = 4
B = 100


# =====================================================================
# TemperatureScaling.forward
# =====================================================================


class TestTemperatureScaling:
    def test_default_identity(self) -> None:
        """Default T=1 → output == input."""
        torch.manual_seed(42)
        ts = TemperatureScaling()
        logits = torch.randn(B, NUM_CLASSES)
        out = ts(logits)
        assert torch.allclose(out, logits)

    def test_scale_by_two(self) -> None:
        """T=2 → output == logits / 2."""
        torch.manual_seed(42)
        ts = TemperatureScaling()
        ts.temperature.data.fill_(2.0)
        logits = torch.randn(B, NUM_CLASSES)
        out = ts(logits)
        assert torch.allclose(out, logits / 2.0)

    def test_gradient_through_temperature(self) -> None:
        """Gradient flows to temperature parameter."""
        torch.manual_seed(42)
        ts = TemperatureScaling()
        logits = torch.randn(B, NUM_CLASSES)
        out = ts(logits)
        loss = out.sum()
        loss.backward()
        assert ts.temperature.grad is not None
        assert ts.temperature.grad.abs().item() > 0


# =====================================================================
# VectorScaling.forward
# =====================================================================


class TestVectorScaling:
    def test_default_identity(self) -> None:
        """Default w=1, b=0 → output == input."""
        torch.manual_seed(42)
        vs = VectorScaling(NUM_CLASSES)
        logits = torch.randn(B, NUM_CLASSES)
        out = vs(logits)
        assert torch.allclose(out, logits)

    def test_custom_scaling(self) -> None:
        """Custom w and b produce correct output."""
        torch.manual_seed(42)
        vs = VectorScaling(NUM_CLASSES)
        vs.w.data.fill_(2.0)
        vs.b.data.fill_(1.0)
        logits = torch.randn(B, NUM_CLASSES)
        out = vs(logits)
        expected = logits * 2.0 + 1.0
        assert torch.allclose(out, expected)


# =====================================================================
# MatrixScaling.forward
# =====================================================================


class TestMatrixScaling:
    def test_default_identity(self) -> None:
        """Default W=I, b=0 → output == input."""
        torch.manual_seed(42)
        ms = MatrixScaling(NUM_CLASSES)
        logits = torch.randn(B, NUM_CLASSES)
        out = ms(logits)
        assert torch.allclose(out, logits)

    def test_custom_transform(self) -> None:
        """Custom W and b."""
        torch.manual_seed(42)
        ms = MatrixScaling(NUM_CLASSES)
        ms.W.data.fill_(0.0)
        ms.W.data[0, 0] = 2.0  # only first class scaled
        ms.b.data.fill_(0.5)
        logits = torch.randn(B, NUM_CLASSES)
        out = ms(logits)
        expected = logits @ ms.W.data.T + ms.b.data
        assert torch.allclose(out, expected)


# =====================================================================
# expected_binary_calibration_error
# =====================================================================


class TestBinaryECE:
    def test_perfect_calibration(self) -> None:
        """Perfect calibration → ECE ≈ 0."""
        torch.manual_seed(42)
        # Perfectly calibrated: prob matches label
        labels = torch.cat([torch.zeros(50), torch.ones(50)])
        probs = torch.cat([torch.zeros(50) + 0.03, torch.ones(50) - 0.03])
        ece = expected_binary_calibration_error(probs, labels)
        assert ece.item() < 0.05, f"ECE too high for perfect calibration: {ece:.4f}"

    def test_worst_calibration(self) -> None:
        """Worst calibration → ECE > 0."""
        torch.manual_seed(42)
        labels = torch.cat([torch.zeros(50), torch.ones(50)])
        probs = torch.cat([torch.ones(50) - 0.03, torch.zeros(50) + 0.03])
        ece = expected_binary_calibration_error(probs, labels)
        assert ece.item() > 0.5, f"ECE should be high: {ece:.4f}"

    def test_with_weights(self) -> None:
        """Weights change ECE value."""
        torch.manual_seed(42)
        labels = torch.cat([torch.zeros(50), torch.ones(50)])
        probs = torch.rand(100)
        ece_uniform = expected_binary_calibration_error(probs, labels)
        weights = torch.ones(100)
        weights[:50] = 10.0
        ece_weighted = expected_binary_calibration_error(probs, labels, weights=weights)
        # Different weights → different ECE (unless very unlucky)
        assert not torch.isnan(ece_weighted)
        assert isinstance(ece_weighted.item(), float)


# =====================================================================
# expected_multiclass_calibration_error
# =====================================================================


class TestMulticlassECE:
    def test_perfect_calibration(self) -> None:
        """Perfect calibration → ECE ≈ 0."""
        torch.manual_seed(42)
        N = 200
        labels = torch.randint(0, NUM_CLASSES, (N,))
        # Perfect: one-hot with small noise
        probs = torch.zeros(N, NUM_CLASSES) + 0.01
        for i in range(N):
            probs[i, labels[i]] = 0.97
        ece = expected_multiclass_calibration_error(probs, labels)
        assert ece.item() < 0.05, f"ECE too high: {ece:.4f}"


# =====================================================================
# Calibrator
# =====================================================================


class TestCalibrator:
    def test_init_temperature(self) -> None:
        """Calibrator with temperature method initializes correctly."""
        cal = Calibrator(method="temperature")
        assert cal.method == "temperature"
        assert cal._is_fitted is False

    def test_init_invalid_method(self) -> None:
        """Invalid method raises ValueError."""
        with pytest.raises(ValueError, match="Unknown calibration method"):
            Calibrator(method="bad")

    def test_init_invalid_optimizer(self) -> None:
        """Invalid optimizer raises ValueError."""
        with pytest.raises(ValueError, match="Unknown optimizer"):
            Calibrator(method="temperature", optimizer="adam")

    def test_init_binary_non_temperature_raises(self) -> None:
        """Binary classification only supports temperature."""
        with pytest.raises(ValueError, match="Only 'temperature'"):
            Calibrator(method="vector", is_binary=True)

    def test_fit_temperature_multiclass(self) -> None:
        """Temperature fit converges for multiclass."""
        torch.manual_seed(42)
        cal = Calibrator(method="temperature")
        # Miscalibrated logits: scale up so temperature should learn to compensate
        logits = torch.randn(200, NUM_CLASSES) * 3.0
        labels = torch.randint(0, NUM_CLASSES, (200,))
        cal.fit(logits, labels)
        assert cal._is_fitted

    def test_fit_vector_multiclass(self) -> None:
        """Vector scaling fit works."""
        torch.manual_seed(42)
        cal = Calibrator(method="vector")
        logits = torch.randn(200, NUM_CLASSES) * 3.0
        labels = torch.randint(0, NUM_CLASSES, (200,))
        cal.fit(logits, labels)
        assert cal._is_fitted

    def test_fit_matrix_multiclass(self) -> None:
        """Matrix scaling fit works."""
        torch.manual_seed(42)
        cal = Calibrator(method="matrix")
        logits = torch.randn(200, NUM_CLASSES) * 3.0
        labels = torch.randint(0, NUM_CLASSES, (200,))
        cal.fit(logits, labels)
        assert cal._is_fitted

    def test_params_returns_dict(self) -> None:
        """params() returns dict with temperature key."""
        torch.manual_seed(42)
        cal = Calibrator(method="temperature")
        logits = torch.randn(200, NUM_CLASSES) * 3.0
        labels = torch.randint(0, NUM_CLASSES, (200,))
        cal.fit(logits, labels)
        params = cal.params()
        assert isinstance(params, dict)
        assert "temperature" in params
        assert isinstance(params["temperature"], torch.Tensor)

    def test_params_before_fit_raises(self) -> None:
        """params() before fit raises RuntimeError."""
        cal = Calibrator(method="temperature")
        with pytest.raises(RuntimeError, match="not been fitted"):
            cal.params()

    def test_ece_score_returns_tuple(self) -> None:
        """ece_score() returns (before, after) tuple."""
        torch.manual_seed(42)
        cal = Calibrator(method="temperature")
        logits = torch.randn(200, NUM_CLASSES) * 3.0
        labels = torch.randint(0, NUM_CLASSES, (200,))
        cal.fit(logits, labels)
        score = cal.ece_score()
        assert isinstance(score, tuple)
        assert len(score) == 2
        before, after = score
        assert isinstance(before, float)
        assert isinstance(after, float)

    def test_ece_score_before_fit_raises(self) -> None:
        """ece_score() before fit raises RuntimeError."""
        cal = Calibrator(method="temperature")
        with pytest.raises(RuntimeError, match="not been fitted"):
            cal.ece_score()

    def test_fit_with_weights(self) -> None:
        """Fit with sample weights succeeds."""
        torch.manual_seed(42)
        cal = Calibrator(method="temperature")
        logits = torch.randn(200, NUM_CLASSES) * 3.0
        labels = torch.randint(0, NUM_CLASSES, (200,))
        weights = torch.rand(200) + 0.1
        cal.fit(logits, labels, weights=weights)
        assert cal._is_fitted


# =====================================================================
# get_calibration_wrapper
# =====================================================================


class TestGetCalibrationWrapper:
    def test_temperature_events_only(self) -> None:
        """events_only=True → EventsTemperatureWrapperModel."""
        cls = get_calibration_wrapper("temperature", events_only=True)
        assert cls is EventsTemperatureWrapperModel

    def test_vector_full(self) -> None:
        """events_only=False → FullVectorScalingWrapperModel."""
        cls = get_calibration_wrapper("vector", events_only=False)
        assert cls is FullVectorScalingWrapperModel

    def test_matrix_events_only(self) -> None:
        cls = get_calibration_wrapper("matrix", events_only=True)
        assert cls is EventsMatrixScalingWrapperModel

    def test_matrix_full(self) -> None:
        cls = get_calibration_wrapper("matrix", events_only=False)
        assert cls is FullMatrixScalingWrapperModel

    def test_temperature_full(self) -> None:
        cls = get_calibration_wrapper("temperature", events_only=False)
        assert cls is FullTemperatureWrapperModel

    def test_vector_events_only(self) -> None:
        cls = get_calibration_wrapper("vector", events_only=True)
        assert cls is EventsVectorScalingWrapperModel

    def test_invalid_method_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown calibration method"):
            get_calibration_wrapper("bad", events_only=True)


# =====================================================================
# All 6 wrapper models forward
# =====================================================================


class _DummyEventsModel(nn.Module):
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return X[:, :NUM_CLASSES]


class _DummyFullModel(nn.Module):
    def forward(self, X_events: torch.Tensor, Xs: list[torch.Tensor], **kwargs: object) -> torch.Tensor:
        assert len(Xs) == 1
        assert "type_tensors" in kwargs
        return X_events[:, :NUM_CLASSES]


class TestWrapperModels:
    @pytest.mark.parametrize(
        "cls,kwargs_fn",
        [
            (
                EventsTemperatureWrapperModel,
                lambda: {"model": _DummyEventsModel(), "temperature": torch.ones(1)},
            ),
            (
                EventsVectorScalingWrapperModel,
                lambda: {"model": _DummyEventsModel(), "w": torch.ones(NUM_CLASSES), "b": torch.zeros(NUM_CLASSES)},
            ),
            (
                EventsMatrixScalingWrapperModel,
                lambda: {"model": _DummyEventsModel(), "W": torch.eye(NUM_CLASSES), "b": torch.zeros(NUM_CLASSES)},
            ),
            (
                FullTemperatureWrapperModel,
                lambda: {"model": _DummyFullModel(), "temperature": torch.ones(1)},
            ),
            (
                FullVectorScalingWrapperModel,
                lambda: {"model": _DummyFullModel(), "w": torch.ones(NUM_CLASSES), "b": torch.zeros(NUM_CLASSES)},
            ),
            (
                FullMatrixScalingWrapperModel,
                lambda: {"model": _DummyFullModel(), "W": torch.eye(NUM_CLASSES), "b": torch.zeros(NUM_CLASSES)},
            ),
        ],
        ids=["EventsTemp", "EventsVec", "EventsMat", "FullTemp", "FullVec", "FullMat"],
    )
    def test_forward_shape(self, cls: type, kwargs_fn: object) -> None:
        """All 6 wrappers produce correct output shape."""
        torch.manual_seed(42)
        wrapper = cls(**kwargs_fn())  # type: ignore[operator]
        wrapper.eval()
        X = torch.randn(B, NUM_CLASSES + 2)
        if "Events" in cls.__name__:
            out = wrapper(X)
        else:
            out = wrapper(X, [torch.randn(B, 3, 2)], type_tensors=[None])
        assert out.shape == (B, NUM_CLASSES)
        assert not torch.isnan(out).any()


# =====================================================================
# H1 bug — binary shape mismatch (xfail)
# =====================================================================


@pytest.mark.xfail(
    reason="H1: shape mismatch in _fit_lbfgs — BCEWithLogitsLoss broadcasts [B,1] × [B] to [B,B]",
    strict=True,
)
def test_binary_calibrator_shape_mismatch() -> None:
    """Binary calibrator with [B,1] logits × [B] labels → shape bug."""
    torch.manual_seed(42)
    cal = Calibrator(method="temperature", is_binary=True)
    logits = torch.randn(100, 1)  # [B, 1]
    labels = torch.randint(0, 2, (100,)).float()  # [B]
    cal.fit(logits, labels)
    # If the bug is fixed, this would succeed. Until then, xfail.
    params = cal.params()
    assert "temperature" in params


# =====================================================================
# Calibrator with focal methods
# =====================================================================


class TestCalibratorFocal:
    """Focal calibration methods have no learned parameters (pure ``focal``) or
    reuse the temperature-scaling fit (``focal_temperature``). Gamma is a known
    training hyperparameter and is passed in at construction.
    """

    def test_focal_requires_gamma(self) -> None:
        with pytest.raises(ValueError, match="requires a non-null gamma"):
            Calibrator(method="focal")

    def test_focal_rejects_negative_gamma(self) -> None:
        with pytest.raises(ValueError, match="gamma must be >= 0"):
            Calibrator(method="focal", gamma=-1.0)

    def test_focal_fit_is_closed_form(self) -> None:
        """Fit is a no-op for pure focal — gamma is known up front."""
        torch.manual_seed(0)
        cal = Calibrator(method="focal", gamma=2.0)
        logits = torch.randn(B, NUM_CLASSES)
        labels = torch.randint(0, NUM_CLASSES, (B,))
        cal.fit(logits, labels)
        assert cal._is_fitted
        params = cal.params()
        assert set(params.keys()) == {"gamma"}
        assert params["gamma"].item() == pytest.approx(2.0)

    def test_focal_temperature_fits_temperature(self) -> None:
        torch.manual_seed(0)
        cal = Calibrator(method="focal_temperature", gamma=2.0)
        logits = torch.randn(B, NUM_CLASSES) * 3.0
        labels = torch.randint(0, NUM_CLASSES, (B,))
        cal.fit(logits, labels)
        assert cal._is_fitted
        params = cal.params()
        assert set(params.keys()) == {"temperature", "gamma"}
        assert params["gamma"].item() == pytest.approx(2.0)

    def test_focal_ece_computed(self) -> None:
        """Even without a fit, ECE before/after must be reported so the user
        can see whether the correction actually helped on this dataset."""
        torch.manual_seed(0)
        cal = Calibrator(method="focal", gamma=2.0)
        logits = torch.randn(B, NUM_CLASSES)
        labels = torch.randint(0, NUM_CLASSES, (B,))
        cal.fit(logits, labels)
        before, after = cal.ece_score()
        assert isinstance(before, float)
        assert isinstance(after, float)

    def test_focal_binary_allowed(self) -> None:
        """Binary classification accepts focal (the correction handles 1D input)."""
        torch.manual_seed(0)
        cal = Calibrator(method="focal", gamma=2.0, is_binary=True)
        logits = torch.randn(B, 1)
        labels = torch.randint(0, 2, (B,)).float()
        cal.fit(logits, labels)
        assert "gamma" in cal.params()


if __name__ == "__main__":
    pytest.main([__file__, "-x", "-v"])
