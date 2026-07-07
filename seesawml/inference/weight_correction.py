"""Apply the factorized MC-weight posterior correction on the closure scoring path.

Resolves the `inference_config.weight_correction` block into a validated plan and wraps a
multi-task backbone in a `FactorizedPosteriorWrapper`. See `docs/evaluation/weight_correction.md`.
"""

import logging
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from seesawml.calibration.weight_composition import (
    MODE_CONST_Z,
    MODE_FULL,
    FactorizedPosteriorWrapper,
    WeightCorrectionConfig,
    detect_weighted_classifier,
    resolve_z_per_class_from_blob,
)
from seesawml.inference.wrapper import InferenceConfig, MultiTaskInferenceWrapper

# Absolute / relative thresholds for the "Z_k near zero" warning.
_Z_NEAR_ZERO_ABS = 1e-8
_Z_NEAR_ZERO_REL = 1e-6


@dataclass
class WeightCorrectionPlan:
    """Resolved, validated closure weight-correction config (plain values; testable without a backbone)."""

    mode: str
    classifier_task: str
    weight_task: str
    eps: float
    standardize_by_z: bool
    z_per_class: list[float]


def resolve_weight_correction(
    weight_correction_block: dict[str, Any] | None,
    blob: dict[str, Any] | None,
    inference_cfg: InferenceConfig,
    focal_gamma: float | None,
    source_name: str | None = None,
) -> WeightCorrectionPlan | None:
    """Validate the `weight_correction` block and resolve `z_per_class` into a plan (`None` if absent).

    Forces `num_classes`/`focal_gamma` to `None` on `inference_cfg` (the composition needs raw
    logits), rejects a simultaneous focal correction, warns if the classifier looks weighted or a
    `Z_k` is near zero, and recovers `z_per_class` from the config or the checkpoint blob.
    """
    if weight_correction_block is None:
        return None
    if not isinstance(weight_correction_block, dict):
        raise RuntimeError("weight_correction must be a mapping.")

    # Mutually exclusive with the focal correction (both rewrite the posterior); focal_gamma > 0
    # means focal is active.
    if focal_gamma is not None and focal_gamma > 0.0:
        raise RuntimeError(
            f"weight_correction and focal_gamma={focal_gamma} are mutually exclusive (both rewrite the "
            "posterior); set focal_gamma: 0 or remove the weight_correction block."
        )

    mode = str(weight_correction_block.get("mode", MODE_FULL))
    if mode not in (MODE_FULL, MODE_CONST_Z):
        raise RuntimeError(f"weight_correction.mode must be {MODE_FULL!r} or {MODE_CONST_Z!r}, got {mode!r}.")

    classifier_task = weight_correction_block.get("classifier_task")
    if classifier_task is None:
        raise RuntimeError("weight_correction.classifier_task is required (the q(k|x) head).")
    classifier_task = str(classifier_task)

    weight_task = weight_correction_block.get("weight_task")
    if weight_task is None:
        raise RuntimeError(
            "weight_correction.weight_task is required (even for const_z, to recover the baked z_per_class)."
        )
    weight_task = str(weight_task)

    eps = float(weight_correction_block.get("eps", 1e-4))
    if eps <= 0.0:
        raise RuntimeError(f"weight_correction.eps must be > 0, got {eps}.")

    standardize_by_z = bool(weight_correction_block.get("standardize_by_z", True))

    # z_per_class: explicit config wins, else recover the value baked onto the weight task at train
    # time. Missing Z is fatal for both modes (full floors at eps*Z_k; const_z IS softmax(z+log Z)).
    z_cfg = weight_correction_block.get("z_per_class")
    if z_cfg is not None:
        try:
            z_per_class = [float(v) for v in z_cfg]
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"weight_correction.z_per_class must be a list of floats, got {z_cfg!r}.") from exc
        z_source = "inference_config.weight_correction.z_per_class"
    else:
        active_source_name = source_name or inference_cfg.source_name
        z_resolved = resolve_z_per_class_from_blob(blob, weight_task, source_name=active_source_name)
        if z_resolved is None:
            raise RuntimeError(
                f"weight_correction needs z_per_class: none given and none baked onto task {weight_task!r} in "
                "the checkpoint. Set it explicitly, or re-train so the add_z_per_class pre-pass bakes it."
            )
        z_per_class = z_resolved
        z_source = f"checkpoint task {weight_task!r}, source {active_source_name!r}"

    # Warn on a near-zero Z_k: the eps*Z_k floor and W/Z_k standardization become unstable.
    if z_per_class:
        max_abs_z = max(abs(z) for z in z_per_class)
        for k, z in enumerate(z_per_class):
            near_abs = abs(z) < _Z_NEAR_ZERO_ABS
            near_rel = max_abs_z > 0.0 and abs(z) < _Z_NEAR_ZERO_REL * max_abs_z
            if near_abs or near_rel:
                logging.warning(
                    f"weight_correction: class {k} Z_k={z:.3e} is near zero (source={z_source}); the eps*Z_k "
                    "floor and W/Z_k standardization are unstable. Consider standardize_by_z=false for it."
                )

    # Unweighted-classifier check (loud warning per reason; never suppresses the correction).
    weighted_reasons = detect_weighted_classifier(blob, classifier_task)
    if weighted_reasons:
        logging.warning(
            f"weight_correction: classifier {classifier_task!r} looks trained WEIGHTED, which double-counts the "
            "MC weight (the composition needs the unweighted q(k|x)); re-train it with plain CE. Reasons:"
        )
        for reason in weighted_reasons:
            logging.warning(f"  - {reason}")

    # Force RAW per-task logits out: FactorizedPosteriorWrapper emits log pi and the downstream
    # MLScoreProcessor softmax is then the exact simplex identity (a wrapper-side softmax would double).
    if inference_cfg.num_classes is not None:
        logging.warning(
            f"weight_correction: forcing inference num_classes {inference_cfg.num_classes} -> null (raw logits needed)."
        )
        inference_cfg.num_classes = None
    if inference_cfg.focal_gamma is not None:
        inference_cfg.focal_gamma = None

    logging.info(
        f"weight_correction: mode={mode!r}, classifier={classifier_task!r}, weight={weight_task!r}, eps={eps}, "
        f"standardize_by_z={standardize_by_z}, K={len(z_per_class)}, z_source={z_source}."
    )
    return WeightCorrectionPlan(
        mode=mode,
        classifier_task=classifier_task,
        weight_task=weight_task,
        eps=eps,
        standardize_by_z=standardize_by_z,
        z_per_class=z_per_class,
    )


def build_weight_correction_inner(backbone: torch.nn.Module, inference_cfg: InferenceConfig) -> torch.nn.Module:
    """Build the multi-task inference wrapper that emits a raw `dict[task -> logits]`.

    The import is lazy so unit tests can exercise the resolver/apply helpers with a fake inner.
    """
    from seesawml.inference.wrapper import MultiTaskInferenceWrapper  # noqa: PLC0415  (lazy by design)

    return MultiTaskInferenceWrapper(backbone=backbone, cfg=inference_cfg)


def apply_weight_correction(inner: torch.nn.Module, plan: WeightCorrectionPlan) -> FactorizedPosteriorWrapper:
    """Wrap a dict-emitting `inner` in `FactorizedPosteriorWrapper` (output_log=True) for the closure path."""
    return FactorizedPosteriorWrapper(
        inner=inner,
        classifier_task=plan.classifier_task,
        weight_task=plan.weight_task,
        z_per_class=plan.z_per_class,
        eps=plan.eps,
        standardize_by_z=plan.standardize_by_z,
        mode=plan.mode,
        output_log=True,
    )


# --------------------------------------------------------------------------------------
# ONNX deploy / export helpers (probability-space, `output_log=False`).
# --------------------------------------------------------------------------------------


def build_factorized_wrapper(
    inner: MultiTaskInferenceWrapper,
    wc: WeightCorrectionConfig,
    z_per_class: list[float],
) -> FactorizedPosteriorWrapper:
    """Wrap a `MultiTaskInferenceWrapper` in a `FactorizedPosteriorWrapper` for the deploy graph.

    Probability-space (`output_log=False`): the C++ consumer wants a probability vector. For
    `const_z` the weight head is never read, but a non-empty `weight_task` string is still
    required -- fall back to `classifier_task` (a valid key that is simply never selected).
    """
    weight_task = wc.weight_task if wc.weight_task else wc.classifier_task
    return FactorizedPosteriorWrapper(
        inner=inner,
        classifier_task=str(wc.classifier_task),
        weight_task=str(weight_task),
        z_per_class=z_per_class,
        eps=wc.eps,
        standardize_by_z=wc.standardize_by_z,
        mode=wc.mode,
        output_log=False,
    )


class DeployPhysicalPosterior(nn.Module):
    """Features-only deploy module emitting the composed physical posterior pi(k|x), shape (B, K).

    Wraps a `MultiTaskInferenceWrapper` in a `FactorizedPosteriorWrapper`. The MC weight is never
    an input: the weight head is computed inside the graph from the features (or the correction
    reduces to softmax(z + log Z) from the classifier alone in `const_z`).
    """

    def __init__(
        self,
        inner: MultiTaskInferenceWrapper,
        wc: WeightCorrectionConfig,
        z_per_class: list[float],
    ) -> None:
        super().__init__()
        self.composer = build_factorized_wrapper(inner, wc, z_per_class)

    def forward(self, *tensors: torch.Tensor) -> torch.Tensor:
        return self.composer(*tensors)


class DeploySignalScore(nn.Module):
    """Features-only deploy module emitting a 1-D signal score = sum of pi over the signal classes.

    Same composition as `DeployPhysicalPosterior`, then reduces the (B, K) posterior to (B, 1) by a
    masked sum over the columns flagged by a length-K boolean `signal_mask`.
    """

    signal_mask_buf: torch.Tensor

    def __init__(
        self,
        inner: MultiTaskInferenceWrapper,
        wc: WeightCorrectionConfig,
        z_per_class: list[float],
        signal_mask: list[bool] | list[int],
    ) -> None:
        super().__init__()
        self.composer = build_factorized_wrapper(inner, wc, z_per_class)

        k = len(z_per_class)
        if len(signal_mask) != k:
            raise ValueError(
                f"DeploySignalScore: signal_mask length {len(signal_mask)} != K={k}; need a per-class bool of length K."
            )
        mask = torch.tensor([1.0 if bool(v) else 0.0 for v in signal_mask], dtype=torch.float32)
        if float(mask.sum()) == 0.0:
            raise ValueError("DeploySignalScore: signal_mask selects no classes (all False); the score is zero.")
        self.register_buffer("signal_mask_buf", mask)

    def forward(self, *tensors: torch.Tensor) -> torch.Tensor:
        pi = self.composer(*tensors)  # (B, K)
        mask = self.signal_mask_buf.to(dtype=pi.dtype, device=pi.device)
        return (pi * mask).sum(dim=-1, keepdim=True)  # (B, 1)


def weight_correction_metadata(wc: WeightCorrectionConfig, z_per_class: list[float]) -> dict[str, Any]:
    """Provenance block for the ONNX metadata sidecar of a composed export."""
    return {
        "method": "factorized_mc_weight",
        "mode": str(wc.mode),
        "classifier_task": str(wc.classifier_task),
        # weight_task is meaningful only for the feature-dependent `full` mode
        "weight_task": (str(wc.weight_task) if wc.weight_task else None) if wc.mode == MODE_FULL else None,
        "eps": float(wc.eps),
        "standardize_by_z": bool(wc.standardize_by_z),
        "z_per_class": [float(z) for z in z_per_class],
    }


def resolve_export_weight_correction(inference_cfg: InferenceConfig, ckpt_blob: Any) -> None:
    """Resolve `z_per_class` from the checkpoint (when omitted) and warn on misconfig; mutates in place.

    An explicit `z_per_class` always wins; otherwise it is recovered from the weight task baked into
    the checkpoint. Warns on a non-positive/near-zero Z_k and on a weighted classifier (never decides
    whether to apply the correction).
    """
    wc = inference_cfg.weight_correction
    if wc is None:
        return

    if wc.z_per_class is None:
        if not wc.weight_task:
            raise RuntimeError(
                "ONNX export: weight_correction needs z_per_class, but it is omitted and no weight_task is set "
                "to recover it from the checkpoint (for const_z, set z_per_class explicitly)."
            )
        resolved_z = resolve_z_per_class_from_blob(ckpt_blob, wc.weight_task, source_name=inference_cfg.source_name)
        if resolved_z is None:
            raise RuntimeError(
                f"ONNX export: could not resolve `z_per_class` for weight task {wc.weight_task!r} from the "
                "checkpoint (pre-pass did not bake it, or wrong task name). Set it explicitly to override."
            )
        wc.z_per_class = resolved_z
        logging.info(
            f"ONNX export: resolved weight_correction.z_per_class={resolved_z} (weight task {wc.weight_task!r})."
        )

    # Z_k > 0 is required (the eps*Z_k floor and W/Z_k standardization are ill-defined otherwise).
    z = wc.z_per_class
    if any(zk <= 0.0 for zk in z):
        logging.warning(
            f"ONNX export: z_per_class {z} has a non-positive entry; the composition needs Z_k > 0 and will "
            "fail. Regress W directly (standardize_by_z=false)."
        )
    elif any(abs(zk) < 1e-6 for zk in z):
        logging.warning(
            f"ONNX export: z_per_class {z} has a near-zero entry; the eps*Z_k floor collapses and that "
            "class posterior is numerically fragile."
        )

    reasons = detect_weighted_classifier(ckpt_blob, str(wc.classifier_task))
    if reasons:
        logging.warning(
            "ONNX export: classifier task %r looks trained WEIGHTED (%s); the correction needs an unweighted "
            "q(k|x). Verify it was trained with plain CE.",
            str(wc.classifier_task),
            "; ".join(reasons),
        )
