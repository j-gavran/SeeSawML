"""Class-conditional signed-weight regression head for the factorized MC-weight correction.

Learns ``g_k(x) ~ E[W | x, K=k]`` -- the class-conditional mean of the signed MC weight --
by plain MSE, with the signed weight ``W`` (or standardized ``W / Z_k``) as the target,
never a loss multiplier. At inference ``seesawml.calibration.weight_composition`` combines
it with an unweighted K-way classifier into the physical posterior. An optional ``nll`` mode
emits a per-class log-variance and trains with beta-NLL (the composition still uses only the
means). See ``docs/evaluation/weight_correction.md`` for the motivation and math.
"""

from typing import Any, Mapping

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import nn

from seesawml.models.tasks.base import HeadConfig, Task, build_head_config, make_head
from seesawml.registry import register_task


@register_task
class MeanWeightRegressionTask(Task):
    """Regress the class-conditional mean of the signed MC weight by plain MSE.

    The head emits ``K`` raw outputs (conditional means, which can be negative -- no output
    activation); the loss touches only the realized-class column ``g[i, y_i]``. With
    ``standardize_by_z`` the target is ``W / Z_k`` (the head learns ~1 and the composition
    de-standardizes downstream); otherwise it is the raw signed ``W``. ``Z_k = E[W | K=k]`` is a
    per-class constant from the pre-pass ``add_z_per_class`` (exact arithmetic), stored as a
    non-persistent ``(K,)`` buffer.

    Parameters
    ----------
    n_classes : int
        Number of classes ``K`` (``>= 2``); must match the composition classifier.
    standardize_by_z : bool, optional
        If ``True`` (default) the target is ``W / Z_k`` (requires ``z_per_class``); else raw ``W``.
    z_per_class : list[float] | torch.Tensor | None, optional
        Per-class signed-weight means ``Z_k``, length ``K``, strictly positive. Written by the
        pre-pass; required when ``standardize_by_z=True``.
    loss_lambda : float, optional
        Per-task loss weight applied by the trainer (default 1.0).
    head_config : HeadConfig | None, optional
        Head architecture; defaults are used when None.
    learnable_weight : bool, optional
        Must be ``False`` -- uncertainty weighting is unsupported; passing ``True`` raises.
    task_name : str | None, optional
        Registry/key name override (e.g. ``"wreg"``).
    nll : bool, optional
        If ``True`` the head emits ``2K`` = ``[means, log-variances]`` and trains with beta-NLL;
        the composition still uses only the means. Default ``False`` (plain MSE).
    beta : float, optional
        Beta-NLL exponent in ``[0, 1]`` (default ``0.5``); used only when ``nll=True``.
    """

    # Non-persistent buffer: the per-class normalization Z_k. Declared for typing.
    z_per_class: torch.Tensor | None

    name = "mean_weight_regression"

    def __init__(
        self,
        n_classes: int,
        standardize_by_z: bool = True,
        z_per_class: list[float] | torch.Tensor | None = None,
        z_per_source_class: list[list[float]] | torch.Tensor | None = None,
        z_per_source_class_valid: list[list[bool]] | torch.Tensor | None = None,
        z_source_names: list[str] | tuple[str, ...] | None = None,
        loss_lambda: float = 1.0,
        head_config: HeadConfig | None = None,
        learnable_weight: bool = False,
        task_name: str | None = None,
        nll: bool = False,
        beta: float = 0.5,
    ) -> None:
        if learnable_weight:
            raise ValueError("MeanWeightRegressionTask: `learnable_weight=True` is not supported.")

        super().__init__(
            loss_lambda=loss_lambda,
            head_config=head_config,
            learnable_weight=False,
            task_name=task_name,
        )

        if n_classes < 2:
            # The composition needs a K-way softmax classifier with the same K;
            # a single-column weight head cannot pair with one (cf. weight_composition).
            raise ValueError(
                f"MeanWeightRegressionTask requires n_classes >= 2 (K-way softmax composition), got {n_classes}."
            )

        self.n_classes = int(n_classes)
        self.standardize_by_z = bool(standardize_by_z)
        # nll mode: head emits 2K = [means, log-variances] and trains with beta-NLL;
        # only the means enter the composition (the variances are a training-time signal).
        self.nll = bool(nll)
        self.beta = float(beta)
        if self.nll and not 0.0 <= self.beta <= 1.0:
            raise ValueError(f"MeanWeightRegressionTask: beta must be in [0, 1], got {self.beta}.")

        # Resolve z_per_class -> a (K,) float32 tensor (or None).
        z_tensor: torch.Tensor | None
        if z_per_class is None:
            z_tensor = None
        elif isinstance(z_per_class, torch.Tensor):
            z_tensor = z_per_class.detach().clone().to(dtype=torch.float32).reshape(-1)
        else:
            z_tensor = torch.tensor([float(z) for z in z_per_class], dtype=torch.float32)

        if z_tensor is not None:
            if z_tensor.numel() != self.n_classes:
                raise ValueError(f"z_per_class must have length n_classes={self.n_classes}, got {z_tensor.numel()}.")
            # Validate strict positivity only when it is actually used to form the
            # target. Z_k = E[W|K=k] > 0 is the physicality requirement; a plain
            # divide by Z_k in `loss` is safe precisely because of this guard.
            if self.standardize_by_z:
                if not bool(torch.isfinite(z_tensor).all()):
                    raise ValueError(f"z_per_class must be finite, got {z_tensor.tolist()}.")
                if bool((z_tensor <= 0.0).any()):
                    raise ValueError(
                        "z_per_class must be strictly positive (Z_k = E[W|K=k] > 0 by physicality) when "
                        f"standardize_by_z=True; got {z_tensor.tolist()}. A non-positive class mean makes the "
                        "`W / Z_k` target ill-defined -- regress W directly (standardize_by_z=false) and handle "
                        "that process separately."
                    )
        # Optional source-name-indexed normalization matrix.  The pre-pass writes
        # rows in the same yaml source order used to construct
        # `view.source_name_indices`.
        z_source_tensor: torch.Tensor | None
        if z_per_source_class is None:
            z_source_tensor = None
        elif isinstance(z_per_source_class, torch.Tensor):
            z_source_tensor = z_per_source_class.detach().clone().to(dtype=torch.float32)
        else:
            z_source_tensor = torch.tensor(z_per_source_class, dtype=torch.float32)

        valid_source_tensor: torch.Tensor | None
        if z_per_source_class_valid is None:
            valid_source_tensor = None
        elif isinstance(z_per_source_class_valid, torch.Tensor):
            valid_source_tensor = z_per_source_class_valid.detach().clone().to(dtype=torch.bool)
        else:
            valid_source_tensor = torch.tensor(z_per_source_class_valid, dtype=torch.bool)

        if z_source_tensor is not None:
            if z_source_tensor.dim() != 2 or z_source_tensor.shape[1] != self.n_classes:
                raise ValueError(
                    "z_per_source_class must have shape [n_source_names, "
                    f"n_classes={self.n_classes}], got {tuple(z_source_tensor.shape)}."
                )
            if valid_source_tensor is None:
                valid_source_tensor = torch.ones_like(z_source_tensor, dtype=torch.bool)
            if valid_source_tensor.shape != z_source_tensor.shape:
                raise ValueError(
                    "z_per_source_class_valid must match z_per_source_class shape, got "
                    f"{tuple(valid_source_tensor.shape)} vs {tuple(z_source_tensor.shape)}."
                )
            if z_source_names is not None and len(z_source_names) != z_source_tensor.shape[0]:
                raise ValueError(
                    f"z_source_names has {len(z_source_names)} entries but z_per_source_class has "
                    f"{z_source_tensor.shape[0]} rows."
                )
            observed_z = z_source_tensor[valid_source_tensor]
            if self.standardize_by_z and (
                not bool(torch.isfinite(observed_z).all()) or bool((observed_z <= 0.0).any())
            ):
                raise ValueError("Every observed z_per_source_class cell must be finite and strictly positive.")

        elif self.standardize_by_z and z_tensor is None:
            # standardize_by_z=True but no Z available: the target W/Z_k cannot be formed.
            raise ValueError(
                "MeanWeightRegressionTask: standardize_by_z=True requires `z_per_class` (per-class signed-weight "
                "means Z_k) for the target W/Z_k. Run the add_z_per_class pre-pass, or set standardize_by_z: false."
            )

        # Non-persistent: Z_k is re-derivable by exact arithmetic and is carried in
        # the config blob (read back by resolve_z_per_class_from_blob), not the
        # state_dict -- mirrors ResonanceRegressionTask._signal_idx.
        self.register_buffer("z_per_class", z_tensor, persistent=False)
        self.register_buffer("z_per_source_class", z_source_tensor, persistent=False)
        self.register_buffer("z_per_source_class_valid", valid_source_tensor, persistent=False)
        self.z_source_names = tuple(str(v) for v in (z_source_names or ()))

    @property
    def output_dim(self) -> int:
        # K means, or 2K = [means, log-variances] in nll mode.
        return 2 * self.n_classes if self.nll else self.n_classes

    def build_head(self, embedding_dim: int, head_config: HeadConfig | None = None) -> nn.Module:
        # Raw real outputs (conditional means can be negative) -> act_out=None.
        # We do NOT override act_out here: HeadConfig defaults to act_out=None, and
        # a non-None act_out would be a user error for a conditional-mean head.
        return make_head(embedding_dim, self.output_dim, self._resolve_head_config(head_config))

    def _gather_realized(self, logits: torch.Tensor, view: Any) -> torch.Tensor:
        """Select the realized-class column ``g[i, y_i]``; shape ``(B,)``.

        Only the realized class is observed per event, so the conditional mean
        :math:`\\mathbb E[W\\mid x, K{=}k]` is fit on the ``y``-th column alone.
        """
        y = view.y.long().view(-1, 1)
        return logits.gather(1, y).squeeze(1)

    def _target(self, view: Any, dtype: torch.dtype) -> torch.Tensor:
        """Regression target on the realized-class column; shape ``(B,)``.

        ``standardize_by_z=False`` -> the raw signed weight ``W``.
        ``standardize_by_z=True``  -> ``W / Z_k`` for the realized class ``k=y``.

        The per-class divisor ``Z_k`` is strictly positive (enforced at
        construction), so the plain divide cannot produce inf/NaN. **No clamping,
        no sign/log transform, no truncation** -- any of those would change the
        estimand away from the conditional mean.
        """
        w = view.w.to(dtype)
        if not self.standardize_by_z:
            return w

        z_event = self._z_event(view, dtype=dtype, device=w.device)
        return w / z_event

    def _z_event(self, view: Any, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        """Return the realized ``Z_{source,class}`` for every event in ``view``."""
        y = view.y.long().view(-1).to(device)
        if self.z_per_source_class is not None:
            source_name_indices = getattr(view, "source_name_indices", None)
            if source_name_indices is None:
                raise ValueError("Per-source Z requires view.source_name_indices.")
            s = source_name_indices.long().view(-1).to(device)
            z = self.z_per_source_class.to(dtype=dtype, device=device)
            valid = self.z_per_source_class_valid.to(device=device)  # type: ignore[union-attr]
            if bool((s < 0).any()) or bool((s >= z.shape[0]).any()):
                raise ValueError(f"source_name_indices outside per-source Z rows [0,{z.shape[0]}).")
            selected_valid = valid[s, y]
            if not bool(selected_valid.all()):
                bad = torch.nonzero(~selected_valid, as_tuple=False).reshape(-1).tolist()
                raise ValueError(
                    "A training batch selected an undefined Z_{source,class} cell at event indices "
                    f"{bad[:10]}; regenerate the MC-weight cache or fix the source partition mapping."
                )
            return z[s, y]

        z = self.z_per_class.to(dtype=dtype, device=device)  # type: ignore[union-attr]
        return z[y]

    def loss(self, logits: torch.Tensor, view: Any, stage: str | None = None) -> torch.Tensor:
        """Plain MSE on the realized-class column between the prediction and the (signed) target.

        The signed weight ``view.w`` is the regression *target*, never a loss multiplier, so the
        objective is bounded below even for negative ``W`` and its minimizer is the conditional
        mean ``E[W | x, K=k]``. No robust surrogate, transform, or target clamping (any of those
        would move the estimand off the mean); tail control is global gradient clipping. The
        optional ``nll`` mode adds a per-event beta-NLL term (means unchanged).
        """
        # Compute in float32 (not logits.dtype): under bf16 autocast the squared heavy-tailed
        # targets/residuals lose the small learnable signal sitting on the large Var(W|x,k) floor.
        pred = self._gather_realized(logits, view)  # mu_y (a col in [0,K) hits the mean block)
        target = self._target(view, torch.float32)
        with torch.autocast(device_type=pred.device.type, enabled=False):
            pred = pred.float()
            target = target.float()
            if not self.nll:
                return F.mse_loss(pred, target)
            # beta-NLL (Seitzer 2022): predict a per-event log-variance s_y and weight each event's
            # NLL by a stop-grad (sigma^2)^beta. The mean minimizer stays E[W|x,k] (the variance
            # weights the gradient, not the location). beta in [0,1] (0.5 default); the s clamp
            # guards exp overflow.
            y = view.y.long().view(-1, 1)
            s = logits.gather(1, y + self.n_classes).squeeze(1).float().clamp(-15.0, 15.0)  # log sigma^2_y
            inv_var = torch.exp(-s)
            nll = 0.5 * ((target - pred) ** 2 * inv_var + s)
            beta_w = torch.exp(self.beta * s).detach()  # (sigma^2)^beta, stop-grad
            return (beta_w * nll).mean()

    def metrics(self, logits: torch.Tensor, view: Any) -> dict[str, torch.Tensor]:
        """Scalar diagnostics on the realized-class column.

        ``mae``; de-standardized ``pred_mean`` / ``target_mean`` (should agree in expectation,
        a persistent gap flags a biased fit); and ``r2``.

        Note: ``r2 ~ 0`` is the **expected** signature, not a failure -- the residual is the
        irreducible conditional weight variance ``Var(W | x, k)``. The real closure check is the
        binned ``<g_k>`` vs ``<W>`` tracker, not ``r2``.
        """
        # float32 (not logits.dtype): bf16 r2/means are noisy and batch-size dependent.
        dtype = torch.float32
        pred = self._gather_realized(logits, view)  # (B,), in target units
        target = self._target(view, dtype)  # (B,), same units as pred

        # De-standardize prediction & target back to physical W units for the
        # pred/target mean comparison (only meaningful when both are in W units).
        if self.standardize_by_z:
            z_event = self._z_event(view, dtype=dtype, device=pred.device)
            pred_phys = pred * z_event
        else:
            pred_phys = pred
        target_phys = view.w.to(dtype)  # raw signed W regardless of standardization

        mae = (pred - target).abs().mean()

        # R^2 = 1 - SS_res / SS_tot, with SS_tot the variance of the target about
        # its own mean. Guarded against a degenerate (zero-variance) target batch.
        resid = target - pred
        ss_res = resid.pow(2).sum()
        target_centered = target - target.mean()
        ss_tot = target_centered.pow(2).sum()
        tiny = torch.finfo(dtype).tiny
        r2 = 1.0 - ss_res / ss_tot.clamp_min(tiny)

        return {
            "mae": mae,
            "pred_mean": pred_phys.mean(),
            "target_mean": target_phys.mean(),
            "r2": r2,
        }

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], **shared: Any) -> "MeanWeightRegressionTask":
        """Parse a ``tasks: [...]`` YAML entry into a ``MeanWeightRegressionTask``.

        Recognized keys (all optional except the class count):

        ``classes``         ordered class-name list -> sets ``n_classes`` (must
                            match the composition classifier's ``K``). Falls back
                            to the shared ``classes`` list.
        ``n_classes``       alternative when class names aren't needed.
        ``standardize_by_z``  target = ``W / Z_k`` when True (default); else ``W``.
        ``z_per_class``     ``list[float]`` of per-class signed-weight means,
                            length ``K`` -- written by the pre-pass ``add_z_per_class``.
        ``lambda``          per-task loss weight (default 1.0).
        ``head``            ``HeadConfig`` block.
        ``task_name``       key/name override.
        """
        cfg = dict(cfg)
        cfg.pop("kind", None)
        cfg.pop("name", None)

        # Resolve the class count: explicit `classes` / `n_classes`, else shared.
        fallback_classes = shared.get("classes")
        classes = list(cfg.pop("classes", []) or []) or (list(fallback_classes) if fallback_classes else None)
        if classes:
            n_classes = len(classes)
        elif "n_classes" in cfg:
            n_classes = int(cfg.pop("n_classes"))
        else:
            raise ValueError("MeanWeightRegressionTask config must specify `classes` or `n_classes`.")

        loss_lambda = float(cfg.pop("lambda", 1.0))
        learnable_weight = bool(cfg.pop("learnable_weight", False))
        raw_task_name = cfg.pop("task_name", None)
        task_name = str(raw_task_name) if raw_task_name is not None else None

        standardize_by_z = bool(cfg.pop("standardize_by_z", True))

        # optional beta-NLL head: `nll: true` or `loss: nll`.
        loss_name = cfg.pop("loss", None)
        nll = bool(cfg.pop("nll", False)) or (isinstance(loss_name, str) and loss_name.lower() in {"nll", "beta_nll"})
        beta = float(cfg.pop("beta", 0.5))

        raw_z = cfg.pop("z_per_class", None)
        z_per_class: list[float] | None
        if raw_z is None:
            z_per_class = None
        else:
            if OmegaConf.is_config(raw_z):
                raw_z = OmegaConf.to_container(raw_z, resolve=True)
            z_per_class = [float(v) for v in raw_z]
            # Fail loudly on a K mismatch (the pre-pass writes length-K lists).
            if len(z_per_class) != n_classes:
                raise ValueError(
                    f"MeanWeightRegressionTask: z_per_class has length {len(z_per_class)} but n_classes={n_classes}; "
                    "they must match (the pre-pass writes one Z_k per class)."
                )

        raw_z_source = cfg.pop("z_per_source_class", None)
        raw_z_source_valid = cfg.pop("z_per_source_class_valid", None)
        raw_z_source_names = cfg.pop("z_source_names", None)
        if OmegaConf.is_config(raw_z_source):
            raw_z_source = OmegaConf.to_container(raw_z_source, resolve=True)
        if OmegaConf.is_config(raw_z_source_valid):
            raw_z_source_valid = OmegaConf.to_container(raw_z_source_valid, resolve=True)
        if OmegaConf.is_config(raw_z_source_names):
            raw_z_source_names = OmegaConf.to_container(raw_z_source_names, resolve=True)

        raw_head = cfg.pop("head", None)
        head_config = build_head_config(raw_head) if raw_head is not None else None

        return cls(
            n_classes=n_classes,
            standardize_by_z=standardize_by_z,
            z_per_class=z_per_class,
            z_per_source_class=raw_z_source,
            z_per_source_class_valid=raw_z_source_valid,
            z_source_names=raw_z_source_names,
            loss_lambda=loss_lambda,
            head_config=head_config,
            learnable_weight=learnable_weight,
            task_name=task_name,
            nll=nll,
            beta=beta,
        )
