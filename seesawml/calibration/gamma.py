"""Resolve the focal-loss `gamma` parameter from a trained model's config.

Used by ONNX export and the calibration CLI so users don't have to
hand-specify gamma at every export - the value used during training
(or recorded by `seesawml.calibration.calibrate`) is the
authoritative source.
"""

from typing import Any

DEFAULT_FOCAL_GAMMA: float = 2.0


def resolve_focal_gamma(
    *,
    override: float | None = None,
    training_config: Any = None,
) -> float | None:
    """Resolve the analytical focal correction `gamma` from a training config.

    Priority:

      1. `override` - explicit user value (e.g. from the export YAML).
      2. `training_config.loss.loss_params.gamma` - value the model
         was trained with. Reads via attribute / mapping access so it
         works for plain dicts, OmegaConf `DictConfig`, and Lightning
         hparams namespaces alike.
      3. `None` - no gamma found; caller decides whether to skip the
         correction or fall back to :data:`DEFAULT_FOCAL_GAMMA`.
    """
    if override is not None:
        return float(override)

    if training_config is None:
        return None

    loss_cfg = _safe_get(training_config, "loss")
    if loss_cfg is None or isinstance(loss_cfg, str):
        return None

    loss_params = _safe_get(loss_cfg, "loss_params") or {}
    gamma = _safe_get(loss_params, "gamma")
    if gamma is None:
        return None

    return float(gamma)


def resolve_focal_gamma_from_blob(
    blob: Any,
    override: float | None = None,
) -> float | None:
    """Resolve `gamma` from a Lightning-checkpoint blob.

    Priority:

      1. `override` - explicit user value (e.g. from the export YAML).
      2. `blob["calibration"]["gamma"]` - the calibration payload
         written by `seesawml.calibration.calibrate`. Present whenever
         the user has run the calibration CLI; signals "apply the
         correction" unconditionally (the user opted in by calibrating).
      3. If a `calibration` block exists but contains no `gamma`
         (e.g. the user calibrated with `method="temperature"`),
         return `None` - do NOT fall through to the training-config
         opt-in path. Stale `loss_params.gamma` should not silently
         apply focal correction over a non-focal calibration choice.
      4. Otherwise, `blob["hyper_parameters"]["model_conf"]["training"]
         ["loss"]["loss_params"]["gamma"]` (Lightning's
         `save_hyperparameters` stores the merged unified config under
         `model_conf`, not at the top level), BUT ONLY IF
         `training.loss.focal_calibration` is truthy. This is the
         opt-in flag the user sets in the training YAML to signal that
         inference-time analytical correction should be applied without
         a separate calibration step. Falls back to the top-level
         `training` key for legacy checkpoints.
      5. `None` - no auto-detection.

    The opt-in flag is required because every focal-loss-trained model
    has a `loss_params.gamma` value; applying the correction
    unconditionally would silently change inference semantics on models
    the user didn't intend to calibrate.
    """
    if override is not None:
        return float(override)

    calib = _safe_get(blob, "calibration")
    if calib is not None:
        gamma_calib = _safe_get(calib, "gamma")
        if gamma_calib is not None:
            # `gamma` is saved either as a Python float (`calibrate.py`) or a
            # 0-dim tensor (legacy wrapper-save path); float() handles both.
            return float(gamma_calib)
        # Calibration block present but no gamma - user explicitly chose a
        # non-focal calibration method. Suppress the training-config fallback
        # to avoid silently re-applying focal correction on top.
        return None

    hparams = _safe_get(blob, "hyper_parameters")
    if hparams is None:
        return None

    # Lightning's `save_hyperparameters` (called in `UnifiedLightningModule.__init__`)
    # stores constructor kwargs as top-level keys; the unified training config is
    # under `model_conf`. Walk that path first, then fall back to a top-level
    # `training` key for legacy/manual checkpoint formats.
    model_conf = _safe_get(hparams, "model_conf")
    training = _safe_get(model_conf, "training") if model_conf is not None else None
    if training is None:
        training = _safe_get(hparams, "training")
    if training is None:
        return None

    loss_cfg = _safe_get(training, "loss")
    if loss_cfg is None or isinstance(loss_cfg, str):
        return None

    if not _safe_get(loss_cfg, "focal_calibration"):
        return None

    return resolve_focal_gamma(training_config=training)


def _safe_get(obj: Any, key: str) -> Any:
    """Attribute-or-mapping access that doesn't raise on missing keys."""
    if obj is None:
        return None
    if hasattr(obj, "get"):
        try:
            return obj.get(key, None)
        except TypeError:
            pass
    return getattr(obj, key, None)
