"""Tests for focal-loss posterior correction at the ONNX export boundary.

Covers three layers:

1. :class:`RawFlatWrapper` / :class:`RawJaggedWrapper` — the inference-time
   wrappers that bake the Psi^gamma correction into the ONNX graph.
2. :func:`_resolve_focal_gamma_from_hparams` — the resolver that decides
   whether to apply the correction based on the checkpoint's loss config plus
   the caller's explicit override.
3. End-to-end ONNX round-trip — trace a wrapper to ONNX, execute with
   onnxruntime, and assert the output matches the closed-form correction
   applied to the uncorrected softmax.

The focal correction is a silent correctness concern: the uncorrected and
corrected outputs share the same argmax, so a missing correction looks fine
on accuracy metrics while producing biased probabilities / calibrated scores.
The ONNX-level tests here are the last line of defence.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import numpy as np
import onnxruntime as ort
import pytest
import torch
from torch import nn

from seesawml.inference.onnx.metadata import (
    FocalCalibrationInfo,
    ONNXMetadata,
)
from seesawml.inference.wrappers import RawFlatWrapper, RawJaggedWrapper
from seesawml.models.focal_calibration import focal_posterior_correction
from seesawml.signal.models.model_to_onnx import _resolve_focal_gamma_from_hparams


# ===================================================================
# RawFlatWrapper / RawJaggedWrapper — focal_gamma behaviour
# ===================================================================


class TestRawFlatWrapperFocal:
    def test_no_focal_is_plain_softmax(self) -> None:
        torch.manual_seed(0)
        base = nn.Linear(4, 3)
        w = RawFlatWrapper(base, num_classes=3)
        w.eval()
        x = torch.randn(16, 4)
        torch.testing.assert_close(w(x), torch.softmax(base(x), dim=-1))

    def test_focal_applies_psi(self) -> None:
        torch.manual_seed(0)
        base = nn.Linear(4, 3)
        w = RawFlatWrapper(base, num_classes=3, focal_gamma=2.0)
        w.eval()
        x = torch.randn(16, 4)
        expected = focal_posterior_correction(torch.softmax(base(x), dim=-1), 2.0)
        torch.testing.assert_close(w(x), expected, atol=1e-6, rtol=1e-5)

    def test_focal_preserves_argmax(self) -> None:
        """Psi^gamma is strictly increasing in each class score, so argmax
        must be invariant — this is a fundamental sanity check."""
        torch.manual_seed(0)
        base = nn.Linear(4, 5)
        plain = RawFlatWrapper(base, num_classes=5)
        corrected = RawFlatWrapper(base, num_classes=5, focal_gamma=2.0)
        plain.eval()
        corrected.eval()
        x = torch.randn(64, 4)
        assert torch.equal(plain(x).argmax(-1), corrected(x).argmax(-1))

    def test_focal_sums_to_one(self) -> None:
        torch.manual_seed(0)
        base = nn.Linear(4, 5)
        w = RawFlatWrapper(base, num_classes=5, focal_gamma=3.0)
        w.eval()
        out = w(torch.randn(32, 4))
        torch.testing.assert_close(out.sum(dim=-1), torch.ones(32), atol=1e-5, rtol=1e-5)

    def test_gamma_zero_is_identity(self) -> None:
        torch.manual_seed(0)
        base = nn.Linear(4, 3)
        w_zero = RawFlatWrapper(base, num_classes=3, focal_gamma=0.0)
        w_plain = RawFlatWrapper(base, num_classes=3)
        w_zero.eval()
        w_plain.eval()
        x = torch.randn(8, 4)
        torch.testing.assert_close(w_zero(x), w_plain(x))

    def test_focal_gamma_with_logits_output_raises(self) -> None:
        base = nn.Linear(4, 3)
        with pytest.raises(ValueError, match="focal_gamma requires num_classes"):
            RawFlatWrapper(base, num_classes=None, focal_gamma=2.0)

    def test_binary_sigmoid_path(self) -> None:
        """Binary (num_classes=2) — wrapper outputs sigmoid, focal correction
        applies via the 1D code path in ``focal_posterior_correction``."""
        torch.manual_seed(0)
        base = nn.Linear(4, 1)
        w = RawFlatWrapper(base, num_classes=2, focal_gamma=2.0)
        w.eval()
        x = torch.randn(16, 4)
        logits = base(x)
        expected = focal_posterior_correction(torch.sigmoid(logits).squeeze(-1), 2.0)
        torch.testing.assert_close(w(x), expected, atol=1e-6, rtol=1e-5)


class TestRawJaggedWrapperFocal:
    class _MET2DOutBase(nn.Module):
        """Minimal jagged base: concat X_events and pooled X[0] → linear to num_classes."""

        def __init__(self, num_classes: int) -> None:
            super().__init__()
            self.num_classes = num_classes
            # X_events has 2 features (met, metphi); pooled jet features have 3.
            self.fc = nn.Linear(2 + 3, num_classes)

        def forward(
            self,
            X_events: torch.Tensor | None,
            Xs: list[torch.Tensor],
            **kwargs: Any,
        ) -> torch.Tensor:
            assert X_events is not None
            pooled = Xs[0].mean(dim=1)
            return self.fc(torch.cat([X_events, pooled], dim=-1))

    def test_focal_applies_in_jagged(self) -> None:
        torch.manual_seed(0)
        base = self._MET2DOutBase(num_classes=3)
        w = RawJaggedWrapper(
            base,
            collection_names=["jets"],
            has_events_input=True,
            num_classes=3,
            focal_gamma=2.0,
        )
        w.eval()
        X_events = torch.randn(4, 2)
        # Jagged input: (B, N, F+1) — last column is type field, dropped by wrapper.
        X_jets = torch.randn(4, 3, 3 + 1)
        out = w(X_events, X_jets)
        torch.testing.assert_close(out.sum(-1), torch.ones(4), atol=1e-5, rtol=1e-5)

        # Compare against the manual closed form: strip type, call base, softmax, correct.
        manual = focal_posterior_correction(torch.softmax(base(X_events, [X_jets[..., :-1]]), dim=-1), 2.0)
        torch.testing.assert_close(out, manual, atol=1e-6, rtol=1e-5)

    def test_focal_gamma_with_logits_output_raises(self) -> None:
        base = self._MET2DOutBase(num_classes=3)
        with pytest.raises(ValueError, match="focal_gamma requires num_classes"):
            RawJaggedWrapper(
                base,
                collection_names=["jets"],
                has_events_input=True,
                num_classes=None,
                focal_gamma=2.0,
            )


# ===================================================================
# _resolve_focal_gamma_from_hparams — the auto/force/off resolver
# ===================================================================


def _hp(
    *,
    loss_name: str = "multiclass_focal",
    flag: bool = True,
    gamma: float | None = None,
    as_string_loss: bool = False,
) -> dict[str, Any]:
    """Build a minimal hyperparameters dict shaped like Lightning's save_hyperparameters output."""
    if as_string_loss:
        loss_cfg: Any = loss_name
    else:
        loss_cfg = {"loss_name": loss_name, "focal_calibration": flag}
        if gamma is not None:
            loss_cfg["loss_params"] = {"gamma": gamma}
    return {"model_conf": {"training_config": {"loss": loss_cfg}}}


class TestResolveFocalGamma:
    def test_auto_flag_true_returns_gamma(self) -> None:
        assert _resolve_focal_gamma_from_hparams(_hp(gamma=1.5), True, None) == 1.5

    def test_auto_flag_true_uses_default_gamma(self) -> None:
        # No loss_params → default 2.0 (matches MulticlassFocalLoss default).
        assert _resolve_focal_gamma_from_hparams(_hp(), True, None) == 2.0

    def test_auto_flag_false_returns_none(self) -> None:
        assert _resolve_focal_gamma_from_hparams(_hp(flag=False, gamma=2.0), True, None) is None

    def test_force_off_overrides_flag(self) -> None:
        # Flag says yes, caller overrides with False.
        assert _resolve_focal_gamma_from_hparams(_hp(gamma=2.0), True, False) is None

    def test_force_on_bypasses_flag(self) -> None:
        # Flag says no, caller forces True.
        assert _resolve_focal_gamma_from_hparams(_hp(flag=False, gamma=1.0), True, True) == 1.0

    def test_force_on_rejects_non_focal_loss(self) -> None:
        with pytest.raises(ValueError, match="not a focal loss"):
            _resolve_focal_gamma_from_hparams(_hp(loss_name="ce"), True, True)

    def test_auto_with_non_focal_loss_returns_none(self) -> None:
        # Auto mode just silently skips when the loss is not focal.
        assert _resolve_focal_gamma_from_hparams(_hp(loss_name="ce"), True, None) is None

    def test_output_probabilities_false_rejected(self) -> None:
        with pytest.raises(ValueError, match="output_probabilities=True"):
            _resolve_focal_gamma_from_hparams(_hp(gamma=2.0), False, None)

    def test_force_off_with_logits_output_ok(self) -> None:
        """Explicit off + logits output is fine — no correction requested."""
        assert _resolve_focal_gamma_from_hparams(_hp(gamma=2.0), False, False) is None

    def test_missing_loss_block_auto(self) -> None:
        hp: dict[str, object] = {"model_conf": {"training_config": {}}}
        assert _resolve_focal_gamma_from_hparams(hp, True, None) is None

    def test_missing_loss_block_force_on_raises(self) -> None:
        hp: dict[str, object] = {"model_conf": {"training_config": {}}}
        with pytest.raises(ValueError, match="no training_config.loss"):
            _resolve_focal_gamma_from_hparams(hp, True, True)

    def test_string_loss_shorthand(self) -> None:
        """Legacy configs use ``loss: ce`` as a plain string — should be handled."""
        assert _resolve_focal_gamma_from_hparams(_hp(as_string_loss=True, loss_name="ce"), True, None) is None

    def test_binary_focal_name(self) -> None:
        assert _resolve_focal_gamma_from_hparams(_hp(loss_name="sigmoid_focal", gamma=2.0), True, None) == 2.0


# ===================================================================
# Metadata — FocalCalibrationInfo block
# ===================================================================


class TestFocalMetadataBlock:
    def test_focal_block_included(self) -> None:
        md = ONNXMetadata(
            model_type="flat",
            output="probabilities",
            inputs=["X"],
            focal_calibration=FocalCalibrationInfo(gamma=2.0),
        )
        d = md.to_dict()
        assert "focal_calibration" in d
        assert d["focal_calibration"]["gamma"] == pytest.approx(2.0)
        assert d["focal_calibration"]["applied"] is True
        assert "arXiv:2011.09172" in d["focal_calibration"]["reference"]

    def test_focal_block_absent_by_default(self) -> None:
        md = ONNXMetadata(model_type="flat", output="probabilities", inputs=["X"])
        assert "focal_calibration" not in md.to_dict()


# ===================================================================
# End-to-end ONNX round-trip
# ===================================================================


class _TinyFlatCheckpointModel(nn.Module):
    """A 1:1 stand-in for the flat classifier base produced by NNDatasetScaler +
    SigBkgEventsNNClassifier: raw features in, logits out. Deterministic, small."""

    def __init__(self, num_features: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(num_features, 16), nn.GELU(), nn.Linear(16, num_classes))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.net(X)


class TestONNXRoundTrip:
    """Export a tiny model with focal_gamma and verify onnxruntime outputs
    match the closed-form correction of the PyTorch softmax."""

    @pytest.mark.parametrize("gamma", [1.0, 2.0, 3.0])
    def test_flat_multiclass_matches_closed_form(self, gamma: float, tmp_path: pathlib.Path) -> None:
        torch.manual_seed(0)
        num_features, num_classes = 6, 4
        base = _TinyFlatCheckpointModel(num_features, num_classes)
        base.eval()

        wrapper = RawFlatWrapper(base, num_classes=num_classes, focal_gamma=gamma)
        wrapper.eval()

        onnx_path = tmp_path / "flat_focal.onnx"
        example = torch.randn(1, num_features)
        torch.onnx.export(
            wrapper,
            (example,),
            str(onnx_path),
            input_names=["X"],
            output_names=["probabilities"],
            dynamic_axes={"X": {0: "batch"}, "probabilities": {0: "batch"}},
            opset_version=17,
        )

        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        X = torch.randn(32, num_features)
        (onnx_out,) = session.run(None, {"X": X.numpy()})

        with torch.no_grad():
            expected = focal_posterior_correction(torch.softmax(base(X), dim=-1), gamma).numpy()

        np.testing.assert_allclose(onnx_out, expected, atol=1e-5, rtol=1e-4)
        # Argmax preservation is checked implicitly — if the output differed
        # from expected it would likely fail above — but test explicitly:
        np.testing.assert_array_equal(onnx_out.argmax(-1), torch.softmax(base(X), dim=-1).argmax(-1).numpy())

        # Verify the focal path is actually active (vs. the gamma=0 identity).
        with torch.no_grad():
            plain_softmax = torch.softmax(base(X), dim=-1).numpy()
        assert not np.allclose(onnx_out, plain_softmax, atol=1e-4)

    def test_gamma_zero_onnx_matches_plain_softmax(self, tmp_path: pathlib.Path) -> None:
        torch.manual_seed(0)
        base = _TinyFlatCheckpointModel(4, 3)
        base.eval()
        wrapper = RawFlatWrapper(base, num_classes=3, focal_gamma=0.0)
        wrapper.eval()

        onnx_path = tmp_path / "flat_gamma0.onnx"
        example = torch.randn(1, 4)
        torch.onnx.export(
            wrapper,
            (example,),
            str(onnx_path),
            input_names=["X"],
            output_names=["probabilities"],
            dynamic_axes={"X": {0: "batch"}, "probabilities": {0: "batch"}},
            opset_version=17,
        )

        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        X = torch.randn(16, 4)
        (onnx_out,) = session.run(None, {"X": X.numpy()})
        with torch.no_grad():
            expected = torch.softmax(base(X), dim=-1).numpy()
        np.testing.assert_allclose(onnx_out, expected, atol=1e-6, rtol=1e-5)


# ===================================================================
# Metadata JSON — end-to-end via build_metadata requires a real checkpoint,
# so exercise the dataclass path directly and the to_dict rendering.
# ===================================================================


class TestSavedMetadataJSON:
    def test_to_dict_json_roundtrip_with_focal(self) -> None:
        md = ONNXMetadata(
            model_type="flat",
            output="probabilities",
            inputs=["X"],
            class_labels={"sig": 0, "bkg": 1},
            focal_calibration=FocalCalibrationInfo(gamma=2.0),
        )
        d = md.to_dict()
        # Round-trip through JSON to ensure the block is JSON-serialisable.
        s = json.dumps(d)
        restored = json.loads(s)
        assert restored["focal_calibration"]["gamma"] == 2.0
        assert restored["focal_calibration"]["applied"] is True


if __name__ == "__main__":
    pytest.main([__file__, "-x", "-v"])
