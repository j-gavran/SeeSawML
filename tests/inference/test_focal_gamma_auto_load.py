"""Tests for `resolve_focal_gamma_from_blob` — the helper that lets ONNX
export auto-detect the analytical focal correction `gamma` from a saved
checkpoint without the user having to restate it.
"""

from __future__ import annotations

import torch
from seesawml.calibration.gamma import (
    DEFAULT_FOCAL_GAMMA,
    resolve_focal_gamma,
    resolve_focal_gamma_from_blob,
)

# ---------------------------------------------------------------------------
# Priority ordering
# ---------------------------------------------------------------------------


def test_explicit_override_wins_over_everything() -> None:
    blob = {
        "calibration": {"gamma": 1.5},
        "hyper_parameters": {"training": {"loss": {"focal_calibration": True, "loss_params": {"gamma": 3.0}}}},
    }
    assert resolve_focal_gamma_from_blob(blob, override=2.5) == 2.5


def test_calibration_block_used_when_present() -> None:
    """Calibrated checkpoint → use the gamma the calibrator was fit with."""
    blob = {
        "calibration": {"method": "focal", "gamma": 1.25, "task": "cls"},
        "hyper_parameters": {
            "model_conf": {"training": {"loss": {"focal_calibration": True, "loss_params": {"gamma": 3.0}}}},
        },
    }
    assert resolve_focal_gamma_from_blob(blob) == 1.25


def test_calibration_block_overrides_training_even_without_flag() -> None:
    """A calibration payload signals explicit opt-in: it wins regardless of `focal_calibration`."""
    blob = {
        "calibration": {"gamma": 1.25},
        "hyper_parameters": {"model_conf": {"training": {"loss": {"loss_params": {"gamma": 3.0}}}}},
    }
    assert resolve_focal_gamma_from_blob(blob) == 1.25


def test_training_gamma_used_when_flag_set_and_no_calibration_block() -> None:
    """Uncalibrated ckpt + `training.loss.focal_calibration: true` → training gamma.

    Reads from `hyper_parameters.model_conf.training` — where Lightning's
    `save_hyperparameters` stores the merged unified config.
    """
    blob = {
        "hyper_parameters": {
            "model_conf": {"training": {"loss": {"focal_calibration": True, "loss_params": {"gamma": 2.0}}}},
        },
    }
    assert resolve_focal_gamma_from_blob(blob) == 2.0


def test_training_gamma_legacy_top_level_training_key() -> None:
    """Backward-compat: legacy checkpoints with top-level `training` still resolve."""
    blob = {
        "hyper_parameters": {"training": {"loss": {"focal_calibration": True, "loss_params": {"gamma": 2.0}}}},
    }
    assert resolve_focal_gamma_from_blob(blob) == 2.0


def test_training_gamma_not_used_when_flag_absent() -> None:
    """Without `focal_calibration: true`, training gamma is never auto-applied.

    Every focal-loss-trained model has a `loss_params.gamma`; applying the
    correction unconditionally would silently change inference semantics on
    models the user didn't intend to calibrate.
    """
    blob = {
        "hyper_parameters": {"model_conf": {"training": {"loss": {"loss_params": {"gamma": 2.0}}}}},
    }
    assert resolve_focal_gamma_from_blob(blob) is None


def test_training_gamma_not_used_when_flag_false() -> None:
    blob = {
        "hyper_parameters": {
            "model_conf": {"training": {"loss": {"focal_calibration": False, "loss_params": {"gamma": 2.0}}}},
        },
    }
    assert resolve_focal_gamma_from_blob(blob) is None


def test_empty_blob_returns_none() -> None:
    assert resolve_focal_gamma_from_blob({}) is None
    assert resolve_focal_gamma_from_blob({"state_dict": {}}) is None


def test_calibration_without_gamma_suppresses_fallback() -> None:
    """Calibration block exists but no gamma key (e.g. method='temperature') → return None.

    A user who calibrated with temperature scaling has explicitly chosen a
    non-focal method; falling back to the training `loss_params.gamma` would
    silently apply focal correction on top of their temperature calibration.
    """
    blob = {
        "calibration": {"method": "temperature", "temperature": torch.tensor(1.2)},
        "hyper_parameters": {
            "model_conf": {"training": {"loss": {"focal_calibration": True, "loss_params": {"gamma": 2.0}}}},
        },
    }
    assert resolve_focal_gamma_from_blob(blob) is None


def test_calibration_block_with_tensor_gamma() -> None:
    """`gamma` may have been stored as a tensor by the wrapper-save path."""
    blob = {"calibration": {"gamma": torch.tensor(1.75)}}
    out = resolve_focal_gamma_from_blob(blob)
    # `_safe_get` returns the tensor; `float()` of a 0-dim tensor is OK.
    assert out is not None
    assert abs(float(out) - 1.75) < 1e-6


# ---------------------------------------------------------------------------
# Round-trip with calibrate.py's save format
# ---------------------------------------------------------------------------


def test_round_trip_with_calibrate_save_format() -> None:
    """Mirror the exact dict shape `calibrate.calibrate_model` writes."""
    blob = {
        "state_dict": {"foo": torch.zeros(3)},
        "hyper_parameters": {"model_conf": {"training": {"loss": {"loss_name": "multiclass_focal"}}}},
        "composer_aux": None,
        "calibration": {
            "method": "focal",
            "task": "cls",
            "gamma": 2.0,
        },
    }
    assert resolve_focal_gamma_from_blob(blob) == 2.0


def test_resolve_focal_gamma_from_training_config_only() -> None:
    """The training-only helper still works for callers that don't have a full blob."""
    tc = {"loss": {"loss_params": {"gamma": 1.5}}}
    assert resolve_focal_gamma(training_config=tc) == 1.5


def test_default_constant_matches_legacy() -> None:
    assert DEFAULT_FOCAL_GAMMA == 2.0
