"""Focal-only calibration CLI.

Records the analytical focal-loss posterior correction `gamma` into a
`*_calib.ckpt` next to the source checkpoint. Downstream consumers
(`InferenceWrapper`, ONNX export) read the resulting `"calibration"`
field and bake the Psi^gamma map into their forward / exported graph.

The CLI is intentionally tiny:

  * `method: focal` is the only supported method. Temperature, vector,
    matrix, and `focal_temperature` were all dropped — they need a
    held-out calibration set to fit on, which is operational overhead
    that's not worth it for the analytical correction we actually want.
  * No held-out calibration data is needed: the Psi^gamma map is
    closed-form in `gamma`, which is either pinned in the calibration
    block or resolved from the trained model's
    `training.loss.loss_params.gamma` (via
    [`seesawml.calibration.gamma.resolve_focal_gamma`][]).

What ends up in `*_calib.ckpt` is exactly the source checkpoint with
an extra top-level `"calibration"` field carrying
`{"method": "focal", "task": <name>, "gamma": <float>}`. Lightning's
`load_checkpoint` ignores unknown top-level keys, so
[`seesawml.training.train.load_checkpoint`][] round-trips a
`*_calib.ckpt` exactly like the original `.ckpt`.

"""

import argparse
import logging
import os
import re
from typing import Any

import torch
from omegaconf import DictConfig

from seesawml.calibration.gamma import DEFAULT_FOCAL_GAMMA, resolve_focal_gamma_from_blob
from seesawml.commands import Command
from seesawml.configuration import Configuration


def _resolve_checkpoint_path(cfg: Configuration, override: str | None) -> str:
    """Find the checkpoint to calibrate. Priority: explicit override → `backbone_config.checkpoint.load`."""
    ckpt_block = cfg.backbone_config.get("checkpoint", None)
    load_ckpt = override or (ckpt_block.get("load", None) if ckpt_block is not None else None)
    if not load_ckpt:
        raise ValueError(
            "Set `backbone_config.checkpoint.load` (or pass `+load_checkpoint=...` to this CLI) "
            "to the `.ckpt` path to calibrate.",
        )
    if not str(load_ckpt).endswith(".ckpt"):
        raise ValueError(f"Checkpoint path must end with .ckpt: {load_ckpt}")
    if "_calib.ckpt" in str(load_ckpt):
        raise ValueError("Loaded checkpoint is already a calibrated model!")

    path = str(load_ckpt)
    if not os.path.isabs(path):
        save_path = ckpt_block.get("save_path", None) if ckpt_block is not None else None
        if save_path:
            path = os.path.join(save_path, path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path


def _resolve_calibration_block(config: DictConfig, cfg: Configuration) -> DictConfig:
    """Find the `calibration_config` block. Top-level wins; `backbone_config.calibration` is the fallback."""
    calib = config.get("calibration_config", None)
    if calib is None:
        calib = cfg.backbone_config.get("calibration", None)
    if calib is None:
        raise ValueError(
            "Provide a `calibration_config` block at the top level of the Hydra config "
            "(or `backbone_config.calibration`).",
        )
    return calib


def _resolve_task_name(blob: dict[str, Any], calib_config: DictConfig) -> str:
    """Pick the task to record. Explicit `calibration_config.task` wins; default is the first head."""
    task = calib_config.get("task", None)
    if task is not None:
        return str(task)

    hparams = blob.get("hyper_parameters", {}) or {}
    model_conf = hparams.get("model_conf") if hasattr(hparams, "get") else None
    tasks_block = model_conf.get("tasks") if model_conf is not None and hasattr(model_conf, "get") else None
    if isinstance(tasks_block, list) and tasks_block:
        first = tasks_block[0]
        if isinstance(first, dict) and "name" in first:
            return str(first["name"])

    raise RuntimeError(
        "Could not infer a task name from the checkpoint's hparams; set `calibration_config.task` explicitly.",
    )


def calibrate_model(config: DictConfig) -> None:
    """Record focal `gamma` into a `*_calib.ckpt` next to the source ckpt."""
    cfg = Configuration.from_omegaconf(config)
    cfg.setup_dirs(verbose=True)

    calib_config = _resolve_calibration_block(config, cfg)
    method: str = calib_config.method
    if method != "focal":
        raise NotImplementedError(
            f"calibrate_model only supports `method: focal` (analytical Psi^gamma correction); got {method!r}. "
            "Temperature / vector / matrix / focal_temperature fitters were intentionally dropped — "
            "set `method: focal` and provide gamma via the training config (or override here).",
        )

    ckpt_path = _resolve_checkpoint_path(cfg, override=config.get("load_checkpoint", None))
    logging.info(f"Calibrating {ckpt_path} with method=focal.")

    # Skip the manual base-name capture if the user passed a filename that doesn't
    # match the `<run>_(epoch|last)…` pattern; the run name only feeds logging.
    match = re.match(r"^(.*?)_(epoch|last)", os.path.basename(ckpt_path))
    if match is not None:
        logging.info(f"Detected run name: {match.group(1)}")

    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    if "ensemble" in blob:
        raise ValueError(
            f"{ckpt_path} is a `topk-model-average --ensemble` checkpoint, which cannot be calibrated. "
            "Calibrate the averaged checkpoint or the individual members instead."
        )

    override = calib_config.get("gamma", None)
    gamma = resolve_focal_gamma_from_blob(blob, override=float(override) if override is not None else None)
    if gamma is None:
        gamma = DEFAULT_FOCAL_GAMMA
        logging.info(
            f"No `gamma` in checkpoint or override; falling back to DEFAULT_FOCAL_GAMMA={gamma}. "
            "Pin `calibration_config.gamma` or train with `loss.loss_params.gamma` to make this explicit.",
        )

    task_name = _resolve_task_name(blob, calib_config)

    calibration_payload: dict[str, Any] = {
        "method": "focal",
        "task": task_name,
        "gamma": float(gamma),
    }
    logging.info(f"Recording calibration: {calibration_payload}")

    out_blob: dict[str, Any] = dict(blob)
    out_blob["calibration"] = calibration_payload

    out_path = ckpt_path.replace(".ckpt", "_calib.ckpt")
    logging.info(f"Saving calibrated checkpoint to {out_path}")
    torch.save(out_blob, out_path)


def _calibrate_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    del args  # no per-command flags; everything comes from the Hydra config
    calibrate_model(cfg)


calibrate = Command(
    name="calibrate",
    help=(
        "Record the analytical focal-loss posterior correction `gamma` into a "
        "`*_calib.ckpt` next to the source checkpoint.\n"
        "\n"
        "Only `method: focal` is supported. `gamma` resolution priority:\n"
        "  1. `calibration_config.gamma` (explicit override)\n"
        "  2. `blob['calibration']['gamma']` (already-calibrated ckpt)\n"
        "  3. `training.loss.loss_params.gamma` (gated by `focal_calibration: true`)\n"
        "  4. DEFAULT_FOCAL_GAMMA"
    ),
    run=_calibrate_run,
)
