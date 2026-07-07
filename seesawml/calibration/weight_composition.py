"""Factorized MC-weight posterior composition.

Composes an unweighted classifier ``q(k|x)`` with a class-conditional signed-weight
regression ``g_k(x) ~ E[W|x, K=k]`` into the physical posterior

    pi(k|x) = q(k|x) * bar_w_k(x) / sum_j q(j|x) * bar_w_j(x).

The signed MC weight is only ever a regression *target*, never a loss multiplier,
which keeps every objective well-posed even with negative NLO weights. See the
guide ``docs/evaluation/weight_correction.md`` for the motivation and math.

Two modes: ``full`` uses the feature-dependent weight head; ``const_z`` is the
``softmax(z + log Z)`` label-shift limit (weight head unused). The probability-space
primitives run in the input dtype (ONNX-safe); the log-space variants run in float64
and emit ``log pi`` so a downstream softmax is the identity.
"""

from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import nn

# Correction modes.
MODE_FULL = "full"
MODE_CONST_Z = "const_z"
_ALLOWED_MODES = frozenset({MODE_FULL, MODE_CONST_Z})


@dataclass
class WeightCorrectionConfig:
    """Factorized MC-weight correction config, parsed from `inference.weight_correction`.

    The block's *presence* enables the correction -- there is no on/off flag; omit the block
    to disable. `mode="full"` composes `q(k|x) * bar_w_k(x)`; `mode="const_z"` is the
    `softmax(z + log Z)` label-shift limit (weight head unused).

    Parameters
    ----------
    mode : str
        `"full"` (both heads) or `"const_z"` (classifier + Z only). Default `"full"`.
    classifier_task : str | None
        Dict key of the unweighted K-way classifier logits. Required.
    weight_task : str | None
        Dict key of the conditional-mean weight head; required for `mode="full"`.
    eps : float
        Inference floor in units of `Z_k` (`> 0`). Default `1e-4`.
    standardize_by_z : bool
        Whether the weight head learned `W / Z_k`. Must match training. Default `True`.
    z_per_class : list[float] | None
        Per-class means `Z_k` (length K). `None` -> recovered from the checkpoint blob.
    """

    mode: str = MODE_FULL
    classifier_task: str | None = None
    weight_task: str | None = None
    eps: float = 1e-4
    standardize_by_z: bool = True
    z_per_class: list[float] | None = None

    def __post_init__(self) -> None:
        if self.mode not in _ALLOWED_MODES:
            raise ValueError(f"weight_correction.mode must be one of {sorted(_ALLOWED_MODES)}, got {self.mode!r}.")
        if self.eps <= 0.0:
            raise ValueError(f"weight_correction.eps must be > 0 (the inference floor), got {self.eps}.")
        if not self.classifier_task:
            raise ValueError("weight_correction.classifier_task is required (the head that is read).")
        if self.mode == MODE_FULL and not self.weight_task:
            raise ValueError("weight_correction.weight_task is required for mode='full' (the conditional-mean head).")
        if self.z_per_class is not None and len(self.z_per_class) < 2:
            raise ValueError(f"weight_correction.z_per_class needs K >= 2 entries, got {self.z_per_class!r}.")

    @classmethod
    def from_raw(cls, raw: Mapping[str, Any] | None) -> "WeightCorrectionConfig | None":
        """Parse a `weight_correction` mapping; absent (`None`) -> `None` (disabled). Presence enables it."""
        if raw is None:
            return None
        if not hasattr(raw, "get"):
            raise ValueError(f"inference.weight_correction must be a mapping, got {type(raw).__name__}.")
        z_raw = raw.get("z_per_class")
        classifier_task = raw.get("classifier_task")
        weight_task = raw.get("weight_task")
        eps_raw = raw.get("eps")
        return cls(
            mode=str(raw.get("mode", MODE_FULL)),
            classifier_task=str(classifier_task) if classifier_task is not None else None,
            weight_task=str(weight_task) if weight_task is not None else None,
            eps=float(eps_raw) if eps_raw is not None else 1e-4,
            standardize_by_z=bool(raw.get("standardize_by_z", True)),
            z_per_class=[float(v) for v in z_raw] if z_raw is not None else None,
        )


def _validate_z(Z: torch.Tensor) -> None:
    """Raise if the per-class normalization vector is not strictly positive and 1-D."""
    if Z.dim() != 1:
        raise ValueError(f"z_per_class must be 1-D `(K,)`, got shape {tuple(Z.shape)}.")
    if Z.numel() < 2:
        raise ValueError(f"z_per_class must have K >= 2 entries (K-way softmax), got K={Z.numel()}.")
    if not bool(torch.isfinite(Z).all()):
        raise ValueError(f"z_per_class must be finite, got {Z.tolist()}.")
    if bool((Z <= 0.0).any()):
        raise ValueError(
            f"z_per_class must be strictly positive (Z_k = E[W|K=k] > 0 by physicality); got {Z.tolist()}. "
            "A non-positive class mean means the `W / Z_k` standardization and the `eps * Z_k` floor are "
            "ill-defined -- regress W directly (standardize_by_z=false) and handle that process separately."
        )


def compose_physical_posterior(
    q: torch.Tensor,
    g: torch.Tensor,
    Z: torch.Tensor,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Compose the physical posterior ``pi(k|x)`` from ``q`` and ``bar_w``.

    Probability-space and ONNX-traceable; runs in the input dtype.

    Parameters
    ----------
    q : torch.Tensor
        Unweighted classifier posterior ``(B, K)``, rows summing to 1.
    g : torch.Tensor
        De-standardized conditional-mean weight ``bar_w_k(x)`` ``(B, K)``. If the head
        learned ``W / Z_k`` (``standardize_by_z=True``), pass ``head_output * Z`` here.
    Z : torch.Tensor
        Per-class signed-weight means ``Z_k`` ``(K,)``, strictly positive.
    eps : float
        Inference floor in units of ``Z_k`` (``> 0``); ``bar_w`` is floored at ``eps * Z_k``
        so the numerator stays strictly positive.

    Returns
    -------
    torch.Tensor
        Posterior probabilities ``(B, K)``, rows summing to 1, dtype/device of ``q``.
    """
    if eps <= 0.0:
        raise ValueError(f"eps must be > 0 (the inference floor keeps the numerator positive); got {eps}.")
    # Skip the shape guard under tracing: shapes are static at export time (and validated at
    # the wrapper level), and comparing traced symbolic ints emits a spurious TracerWarning.
    if not torch.jit.is_tracing() and (q.shape[-1] != g.shape[-1] or q.shape[-1] != Z.shape[-1]):
        raise ValueError(
            f"class dimension mismatch: q {tuple(q.shape)}, g {tuple(g.shape)}, Z {tuple(Z.shape)} "
            "must share the trailing K."
        )

    Z = Z.to(dtype=q.dtype, device=q.device)
    g = g.to(dtype=q.dtype, device=q.device)

    g_floored = torch.maximum(g, eps * Z)  # (B, K), strictly positive
    numerator = q * g_floored  # (B, K), >= 0
    denom = numerator.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(numerator.dtype).tiny)
    return numerator / denom


def compose_log_physical_posterior(
    q: torch.Tensor,
    g: torch.Tensor,
    Z: torch.Tensor,
    eps: float = 1e-4,
) -> torch.Tensor:
    """``log`` of :func:`compose_physical_posterior`, computed in float64.

    Used by the closure path, where the downstream ``MLScoreProcessor`` applies its own
    softmax: emitting ``log pi`` makes ``softmax(log pi) = pi`` exact. float64 keeps the
    log-space tails accurate for prior-corrected log-ratio discriminants. Returns ``(B, K)``
    float64; the caller casts back.
    """
    pi = compose_physical_posterior(q.double(), g.double(), Z.double(), eps=eps)
    return torch.log(pi.clamp_min(torch.finfo(torch.float64).tiny))


def constant_z_posterior(classifier_logits: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
    """Label-shift posterior ``softmax(z + log Z)`` -- the ``const_z`` limit (weight head unused)."""
    Z = Z.to(dtype=classifier_logits.dtype, device=classifier_logits.device)
    return torch.softmax(classifier_logits + torch.log(Z), dim=-1)  # Z > 0 enforced upstream


def constant_z_log_posterior(classifier_logits: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
    """``log`` of :func:`constant_z_posterior`, computed in float64 (closure path)."""
    return torch.log_softmax(classifier_logits.double() + torch.log(Z.double()), dim=-1)


def weight_head_mean(g: torch.Tensor, n_classes: int) -> torch.Tensor:
    """Return the conditional-mean block of a weight-head output.

    A plain head emits ``K`` columns (returned unchanged); an ``nll`` head emits ``2K`` =
    ``[means, log_variances]``, of which only the first ``K`` (the means) enter the
    composition. The variance block is a training-time signal and never affects ``pi``.
    """
    d = g.shape[-1]
    if d == n_classes:
        return g
    if d == 2 * n_classes:
        return g[..., :n_classes]
    raise ValueError(
        f"weight head output has a trailing shape of {d} for K={n_classes} classes; expected K "
        f"(plain MSE head) or 2K={2 * n_classes} (nll head: means + log-variances)."
    )


class FactorizedPosteriorWrapper(nn.Module):
    """Wrap a dict-emitting model so its output is the composed physical posterior.

    ``inner(*tensors)`` returns ``dict[task -> raw output]`` (no activation); this wrapper
    reads the classifier and weight heads from it and composes them.

    Parameters
    ----------
    inner : nn.Module
        Returns ``dict[str, Tensor]``; must contain ``classifier_task`` (and ``weight_task``
        for ``mode="full"``).
    classifier_task : str
        Dict key of the classifier logits ``(B, K)``, ``K >= 2``.
    weight_task : str
        Dict key of the weight head output ``(B, K)`` (or ``(B, 2K)`` for an ``nll`` head).
    z_per_class : list[float] | torch.Tensor
        Per-class means ``Z_k``, length ``K``, strictly positive.
    eps : float
        Inference floor in units of ``Z_k`` (``> 0``). Default ``1e-4``.
    standardize_by_z : bool
        Whether the head learned ``W / Z_k`` (so ``bar_w_k = g_k Z_k``). Must match training.
        Default ``True``.
    mode : str
        ``"full"`` (feature-dependent) or ``"const_z"`` (label-shift baseline). Default ``"full"``.
    output_log : bool
        ``True`` -> emit ``log pi`` (float64-then-cast, closure path); ``False`` -> emit ``pi``
        in the input dtype (ONNX deploy). Default ``False``.
    """

    Z: torch.Tensor

    def __init__(
        self,
        inner: nn.Module,
        classifier_task: str,
        weight_task: str,
        z_per_class: list[float] | torch.Tensor,
        eps: float = 1e-4,
        standardize_by_z: bool = True,
        mode: str = MODE_FULL,
        output_log: bool = False,
    ) -> None:
        super().__init__()
        if mode not in _ALLOWED_MODES:
            raise ValueError(f"mode must be one of {sorted(_ALLOWED_MODES)}, got {mode!r}.")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}.")

        Z_t = (
            z_per_class.detach().clone().float()
            if isinstance(z_per_class, torch.Tensor)
            else torch.tensor([float(z) for z in z_per_class], dtype=torch.float32)
        )
        _validate_z(Z_t)

        self.inner = inner
        self.classifier_task = str(classifier_task)
        self.weight_task = str(weight_task)
        self.eps = float(eps)
        self.standardize_by_z = bool(standardize_by_z)
        self.mode = str(mode)
        self.output_log = bool(output_log)
        self.register_buffer("Z", Z_t)

    def _select(self, out: Any, key: str) -> torch.Tensor:
        if not isinstance(out, dict):
            raise TypeError(
                f"FactorizedPosteriorWrapper: inner must return dict[task_name, Tensor], got {type(out).__name__}."
            )
        if key not in out:
            raise KeyError(f"FactorizedPosteriorWrapper: task {key!r} not in inner output (available: {sorted(out)}).")
        return out[key]

    def forward(self, *tensors: torch.Tensor) -> torch.Tensor:
        out = self.inner(*tensors)
        classifier_logits = self._select(out, self.classifier_task)

        if classifier_logits.dim() < 2 or classifier_logits.shape[-1] < 2:
            raise ValueError(
                "FactorizedPosteriorWrapper expects K-way classifier logits with a trailing class "
                f"dimension >= 2, got shape {tuple(classifier_logits.shape)}. A single-logit binary head "
                "is not supported (configure a 2-class softmax)."
            )
        if classifier_logits.shape[-1] != self.Z.numel():
            raise ValueError(
                f"classifier logits have K={classifier_logits.shape[-1]} classes but z_per_class has "
                f"K={self.Z.numel()}; they must match."
            )

        if self.mode == MODE_CONST_Z:
            if self.output_log:
                return constant_z_log_posterior(classifier_logits, self.Z).to(classifier_logits.dtype)
            return constant_z_posterior(classifier_logits, self.Z)

        # full feature-dependent correction; take the mean block (first K) for an nll (2K) head
        g_raw = weight_head_mean(self._select(out, self.weight_task), self.Z.numel())
        if g_raw.shape[-1] != self.Z.numel():
            raise ValueError(
                f"weight head output has K={g_raw.shape[-1]} classes but z_per_class has K={self.Z.numel()}; "
                "the classifier and weight heads must share the class layout."
            )

        # de-standardize: head learned W / Z_k -> bar_w_k = head * Z_k
        g = g_raw * self.Z.to(dtype=g_raw.dtype, device=g_raw.device) if self.standardize_by_z else g_raw

        if self.output_log:
            q = torch.softmax(classifier_logits.double(), dim=-1)
            return compose_log_physical_posterior(q, g, self.Z, eps=self.eps).to(classifier_logits.dtype)

        q = torch.softmax(classifier_logits, dim=-1)
        return compose_physical_posterior(q, g, self.Z, eps=self.eps)

    def extra_repr(self) -> str:
        return (
            f"classifier_task={self.classifier_task!r}, weight_task={self.weight_task!r}, "
            f"mode={self.mode!r}, eps={self.eps}, standardize_by_z={self.standardize_by_z}, "
            f"output_log={self.output_log}, K={self.Z.numel()}"
        )


def _safe_get(obj: Any, key: str) -> Any:
    """Attribute-or-mapping access that returns None on a missing key."""
    if obj is None:
        return None
    if hasattr(obj, "get"):
        try:
            return obj.get(key, None)
        except TypeError:
            pass
    return getattr(obj, key, None)


def _find_task_cfg(blob: Any, task: str) -> Any:
    """Return the ``hyper_parameters.model_conf.tasks`` entry whose ``name``/``task_name`` is ``task``."""
    hparams = _safe_get(blob, "hyper_parameters")
    model_conf = _safe_get(hparams, "model_conf")
    tasks = _safe_get(model_conf, "tasks")
    if tasks is None:
        single = _safe_get(model_conf, "task")
        tasks = [single] if single is not None else None
    if tasks is None:
        return None
    try:
        entries = list(tasks)
    except TypeError:
        return None
    for entry in entries:
        name = _safe_get(entry, "task_name") or _safe_get(entry, "name") or _safe_get(entry, "kind")
        if str(name) == task:
            return entry
    return None


def _global_training_loss(blob: Any) -> Any:
    """The global ``training.loss`` block a task inherits when it declares no ``loss`` of its own."""
    hparams = _safe_get(blob, "hyper_parameters")
    model_conf = _safe_get(hparams, "model_conf")
    training = _safe_get(model_conf, "training")
    if training is None:
        training = _safe_get(hparams, "training")
    return _safe_get(training, "loss") if training is not None else None


def resolve_z_per_class_from_blob(
    blob: Any,
    weight_task: str,
    source_name: str | None = None,
) -> list[float] | None:
    """Recover the per-class ``z_per_class`` baked onto the weight task at train time.

    The training pre-pass (``seesawml.training.z_per_class.add_z_per_class``) writes the
    resolved per-class means onto the task config, which Lightning persists under
    ``hyper_parameters.model_conf.tasks[...]``. Returns ``None`` when absent.
    """
    task_cfg = _find_task_cfg(blob, weight_task)
    if task_cfg is None:
        return None

    z_by_source = _safe_get(task_cfg, "z_per_source_class")
    if z_by_source is not None:
        source_names = _safe_get(task_cfg, "z_source_names")
        valid_by_source = _safe_get(task_cfg, "z_per_source_class_valid")
        try:
            rows = list(z_by_source)
            names = [str(v) for v in source_names]
        except TypeError:
            return None
        if source_name is None:
            if len(rows) != 1:
                raise ValueError(
                    "Checkpoint contains per-source Z rows; source_name is required to select one "
                    f"(known sources: {names})."
                )
            row_idx = 0
        else:
            if source_name not in names:
                raise KeyError(f"source_name={source_name!r} has no per-source Z row (known sources: {names}).")
            row_idx = names.index(source_name)

        try:
            row = [float(v) for v in rows[row_idx]]
        except TypeError, ValueError, IndexError:
            return None

        if valid_by_source is not None:
            try:
                valid_row = [bool(v) for v in list(valid_by_source)[row_idx]]
            except TypeError, IndexError:
                return None
            if len(valid_row) != len(row):
                return None
            missing = [k for k, is_valid in enumerate(valid_row) if not is_valid]
            if missing:
                selected = source_name if source_name is not None else names[row_idx]
                raise ValueError(
                    f"source {selected!r} has no Z_s,k for class indices {missing}; its K-way physical "
                    "posterior is undefined. Use this incomplete source for training diagnostics only, or "
                    "provide nominal fallback samples for the missing classes."
                )
        return row

    z = _safe_get(task_cfg, "z_per_class")
    if z is None:
        return None
    try:
        return [float(v) for v in z]
    except TypeError:
        return None


def detect_weighted_classifier(blob: Any, classifier_task: str) -> list[str]:
    """Return reasons the classifier looks like it was trained *weighted*.

    The composition needs the classifier to learn the raw sampling posterior ``q(k|x)``
    (plain unweighted CE). Class/MC weights or a focal/smoothed loss folded into the
    classifier double-count the MC weight; callers log these reasons as a warning.
    """
    task_cfg = _find_task_cfg(blob, classifier_task)
    if task_cfg is None:
        return []

    reasons: list[str] = []
    if bool(_safe_get(task_cfg, "use_mc_weights")):
        reasons.append("use_mc_weights=true")

    cw = _safe_get(task_cfg, "class_weights")
    # The pre-pass rewrites `class_weights` to the sentinel "resolved"; either the raw
    # request or the sentinel means class weighting was applied.
    if cw is not None and str(cw).lower() not in {"none", "false"}:
        reasons.append(f"class_weights={cw!r}")
    if _safe_get(task_cfg, "per_source_class_weight") is not None:
        reasons.append("per_source_class_weight is set")

    # Fall back to the inherited global `training.loss` when the task declares none.
    loss_cfg = _safe_get(task_cfg, "loss")
    if loss_cfg is None:
        loss_cfg = _global_training_loss(blob)

    if isinstance(loss_cfg, str):
        if "focal" in loss_cfg.lower():
            reasons.append(f"loss_name={loss_cfg!r} (not strictly proper; composition needs q(k|x))")
    elif loss_cfg is not None:
        loss_params = _safe_get(loss_cfg, "loss_params") or {}
        if _safe_get(loss_params, "weight") is not None:
            reasons.append("loss.loss_params.weight is set")
        smoothing = _safe_get(loss_params, "smoothing")
        if smoothing is None:
            smoothing = _safe_get(loss_params, "label_smoothing")
        if smoothing is not None:
            try:
                if float(smoothing) > 0.0:
                    reasons.append(
                        f"label smoothing={smoothing!r} (distorts q(k|x); recovers the smoothed, not raw, posterior)"
                    )
            except TypeError, ValueError:
                pass
        loss_name = _safe_get(loss_cfg, "loss_name")
        if loss_name is not None and "focal" in str(loss_name).lower():
            reasons.append(f"loss_name={loss_name!r} (not strictly proper; composition needs q(k|x))")

    return reasons
