"""Tests for `seesawml.calibration.calibrate` — the focal-only calibration CLI.

The CLI is intentionally tiny: load the source checkpoint, resolve the
focal `gamma`, write a `*_calib.ckpt` that copies the original blob and
adds a `"calibration"` top-level field.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from omegaconf import DictConfig, OmegaConf
from seesawml.calibration import calibrate as calibrate_mod
from seesawml.calibration.calibrate import calibrate_model

# ---------------------------------------------------------------------------
# Helpers: build a minimal source blob + Hydra-style DictConfig
# ---------------------------------------------------------------------------


def _write_source_ckpt(tmp_path: Path, *, gamma: float = 2.0, focal_calibration: bool = True) -> Path:
    """Drop a placeholder checkpoint blob the CLI re-reads to pass through state_dict / hparams."""
    src_ckpt = tmp_path / "src.ckpt"
    torch.save(
        {
            "state_dict": {"dummy": torch.zeros(3)},
            "hyper_parameters": {
                "model_conf": {
                    "training": {
                        "loss": {
                            "loss_name": "multiclass_focal",
                            "focal_calibration": focal_calibration,
                            "loss_params": {"gamma": gamma},
                        },
                    },
                    "tasks": [{"name": "cls"}],
                },
            },
            "composer_aux": None,
        },
        src_ckpt,
    )
    return src_ckpt


def _make_config(
    src_ckpt: Path,
    *,
    method: str = "focal",
    gamma_override: float | None = None,
    task: str | None = None,
) -> DictConfig:
    """Minimal Hydra-style DictConfig accepted by `Configuration.from_omegaconf` + `calibrate_model`."""
    calib_block: dict[str, Any] = {"method": method}
    if gamma_override is not None:
        calib_block["gamma"] = gamma_override
    if task is not None:
        calib_block["task"] = task

    return OmegaConf.create(
        {
            "experiment_config": {
                "experiment_name": "test",
                "accelerator": "cpu",
                "seed": 0,
                "run_name": "test_run",
                "save_dir": str(src_ckpt.parent / "logs"),
                "tracker_path": str(src_ckpt.parent / "metrics"),
            },
            "dataset_config": {"sources": [], "classes": ["a", "b", "c"]},
            "backbone_config": {
                "backbone": {"model": "ParticleTransformer"},
                "checkpoint": {
                    "load": str(src_ckpt),
                    "save_path": str(src_ckpt.parent),
                    "continue_training": False,
                },
            },
            "features_config": {"composer": {}, "embedders": {}},
            "tasks_config": {"tasks": []},
            "trackers_config": {},
            "training_config": {"training": {"loss": {"loss_name": "multiclass_focal"}}},
            "calibration_config": calib_block,
            "min_logging_level": "warning",
        },
    )


@pytest.fixture(autouse=True)
def _skip_setup_dirs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip `Configuration.setup_dirs` — it walks env vars / source paths the test fixture doesn't have."""
    monkeypatch.setattr("seesawml.configuration.Configuration.setup_dirs", lambda self, **kw: None)


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_calibrate_model_writes_calibration_block(tmp_path: Path) -> None:
    """Default path: gamma is read from `training.loss.loss_params.gamma` when `focal_calibration: true`."""
    src_ckpt = _write_source_ckpt(tmp_path, gamma=2.0)
    config = _make_config(src_ckpt, method="focal")
    calibrate_model(config)

    out_path = src_ckpt.parent / "src_calib.ckpt"
    assert out_path.exists()
    blob = torch.load(out_path, map_location="cpu", weights_only=False)
    assert "state_dict" in blob
    assert "hyper_parameters" in blob

    calib = blob["calibration"]
    assert calib["method"] == "focal"
    assert calib["gamma"] == 2.0
    assert calib["task"] == "cls"


def test_calibrate_model_explicit_gamma_wins(tmp_path: Path) -> None:
    """`calibration_config.gamma` overrides any value pulled from the training config."""
    src_ckpt = _write_source_ckpt(tmp_path, gamma=2.0)
    config = _make_config(src_ckpt, method="focal", gamma_override=1.5)
    calibrate_model(config)

    blob = torch.load(src_ckpt.parent / "src_calib.ckpt", map_location="cpu", weights_only=False)
    assert blob["calibration"]["gamma"] == 1.5


def test_calibrate_model_explicit_task_wins(tmp_path: Path) -> None:
    src_ckpt = _write_source_ckpt(tmp_path, gamma=2.0)
    config = _make_config(src_ckpt, method="focal", task="aux_task")
    calibrate_model(config)
    blob = torch.load(src_ckpt.parent / "src_calib.ckpt", map_location="cpu", weights_only=False)
    assert blob["calibration"]["task"] == "aux_task"


def test_calibrate_model_falls_back_to_default_gamma_when_no_source(tmp_path: Path) -> None:
    """No `focal_calibration` flag, no override, no calibration block → DEFAULT_FOCAL_GAMMA."""
    src_ckpt = _write_source_ckpt(tmp_path, gamma=2.0, focal_calibration=False)
    config = _make_config(src_ckpt, method="focal")
    calibrate_model(config)
    blob = torch.load(src_ckpt.parent / "src_calib.ckpt", map_location="cpu", weights_only=False)
    # `resolve_focal_gamma_from_blob` returns None when the opt-in flag is off; CLI falls back to default 2.0.
    from seesawml.calibration.gamma import DEFAULT_FOCAL_GAMMA

    assert blob["calibration"]["gamma"] == DEFAULT_FOCAL_GAMMA


def test_calibrate_model_preserves_state_dict_and_hparams(tmp_path: Path) -> None:
    """`*_calib.ckpt` should be loadable like the original — preserve `state_dict`, `hyper_parameters`, `composer_aux`."""
    src_ckpt = _write_source_ckpt(tmp_path, gamma=2.0)
    config = _make_config(src_ckpt, method="focal")
    calibrate_model(config)

    src_blob = torch.load(src_ckpt, map_location="cpu", weights_only=False)
    calib_blob = torch.load(src_ckpt.parent / "src_calib.ckpt", map_location="cpu", weights_only=False)

    assert calib_blob["state_dict"].keys() == src_blob["state_dict"].keys()
    for k in calib_blob["state_dict"]:
        assert torch.equal(calib_blob["state_dict"][k], src_blob["state_dict"][k])
    assert calib_blob["hyper_parameters"] == src_blob["hyper_parameters"]
    assert calib_blob["composer_aux"] == src_blob["composer_aux"]


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def test_calibrate_model_rejects_non_focal_methods(tmp_path: Path) -> None:
    """Temperature / vector / matrix / focal_temperature methods are not implemented in the focal-only CLI."""
    src_ckpt = _write_source_ckpt(tmp_path)
    for method in ("temperature", "vector", "matrix", "focal_temperature"):
        config = _make_config(src_ckpt, method=method)
        with pytest.raises(NotImplementedError, match="focal"):
            calibrate_model(config)


def test_calibrate_model_rejects_already_calibrated_checkpoint(tmp_path: Path) -> None:
    calib_ckpt = tmp_path / "src_calib.ckpt"
    torch.save({"state_dict": {}, "hyper_parameters": {}}, calib_ckpt)
    config = _make_config(calib_ckpt, method="focal")
    with pytest.raises(ValueError, match="already a calibrated"):
        calibrate_model(config)


def test_calibrate_model_rejects_missing_checkpoint(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.ckpt"
    config = _make_config(missing, method="focal")
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        calibrate_model(config)


def test_calibrate_model_rejects_non_ckpt_path(tmp_path: Path) -> None:
    bad = tmp_path / "model.pt"
    torch.save({}, bad)
    config = _make_config(bad, method="focal")
    with pytest.raises(ValueError, match=r"\.ckpt"):
        calibrate_model(config)


def test_calibrate_model_requires_calibration_config(tmp_path: Path) -> None:
    """`calibration_config` block is mandatory — top-level or under `backbone_config.calibration`."""
    src_ckpt = _write_source_ckpt(tmp_path)
    config = _make_config(src_ckpt, method="focal")
    del config.calibration_config  # type: ignore[union-attr]
    with pytest.raises(ValueError, match="calibration_config"):
        calibrate_model(config)


def test_calibrate_model_requires_task_when_inference_impossible(tmp_path: Path) -> None:
    """If the hparams have no `tasks` list, the CLI insists on an explicit `task`."""
    src_ckpt = tmp_path / "no_tasks.ckpt"
    torch.save(
        {
            "state_dict": {"dummy": torch.zeros(1)},
            "hyper_parameters": {"model_conf": {"training": {"loss": {"loss_params": {"gamma": 2.0}}}}},
        },
        src_ckpt,
    )
    config = _make_config(src_ckpt, method="focal")
    with pytest.raises(RuntimeError, match="task"):
        calibrate_model(config)


def test_module_exports_command_and_calibrate_model() -> None:
    """Public CLI surface: `calibrate_model` (programmatic) and `calibrate` (`Command` for the seesawml CLI)."""
    from seesawml.commands import Command

    assert hasattr(calibrate_mod, "calibrate_model")
    assert isinstance(calibrate_mod.calibrate, Command)
    assert calibrate_mod.calibrate.name == "calibrate"
