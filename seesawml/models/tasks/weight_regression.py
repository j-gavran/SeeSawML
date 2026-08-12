"""Class-conditional signed-weight regression head for the factorized MC-weight correction.

Learns `g_k(x) ~ E[W | x, K=k]` -- the class-conditional mean of the signed MC weight --
by plain MSE, with the signed weight `W` (or standardized `W / Z_k`) as the target,
never a loss multiplier. At inference `seesawml.inference.wrapper.InferenceWrapper`
combines it with an unweighted K-way classifier into the physical posterior. An optional
`nll` mode emits a per-class log-variance and trains with beta-NLL (the composition still
uses only the means). See `docs/config/inference.md` for the composition and
`docs/config/tasks.md` for the head config.
"""

from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import nn

from seesawml.models.tasks.base import HeadConfig, Task, build_head_config, make_head
from seesawml.models.tasks.weight_head import (
    pop_shared_task_config,
    resolve_z_payload,
    select_source_rows,
    unwrap_omegaconf,
)
from seesawml.registry import register_task

# MDN-only keys. When they show up here, the config almost certainly means
# `kind: mdn_weight_regression`, so the unknown-key error points there.
_MDN_ONLY_KEYS = (
    "n_components",
    "sigma_eps",
    "sigma_max",
    "entropy_floor",
    "lambda_from_weights",
    "lambda_per_source_class",
    "head_mu_init",
)


@register_task
class MeanWeightRegressionTask(Task):
    """Regress the class-conditional mean of the signed MC weight by plain MSE.

    The head emits `K` raw outputs (conditional means, which can be negative -- no output
    activation), or, with `exp_mean`, their logarithms, which pins the mean positive at the
    price of not being able to represent a negative one. The loss touches only the
    realized-class column `g[i, y_i]`. With
    `standardize_by_z` the target is `W / Z_k` (the head learns ~1 and the composition
    de-standardizes downstream); otherwise it is the raw signed `W`. `Z_k = E[W | K=k]` is a
    per-class constant from the pre-pass `add_z_per_class` (exact arithmetic), stored as a
    non-persistent `(K,)` buffer.

    Parameters
    ----------
    n_classes : int
        Number of classes `K` (`>= 2`); must match the composition classifier.
    standardize_by_z : bool, optional
        If `True` (default) the target is `W / Z_k` (requires `z_per_class`); else raw `W`.
    z_per_class : list[float] | torch.Tensor | None, optional
        Per-class signed-weight means `Z_k`, length `K`, strictly positive. Written by the
        pre-pass; required when `standardize_by_z=True`.
    loss_lambda : float, optional
        Per-task loss weight applied by the trainer (default 1.0).
    head_config : HeadConfig | None, optional
        Head architecture; defaults are used when None.
    learnable_weight : bool, optional
        Must be `False` -- uncertainty weighting is unsupported; passing `True` raises.
    task_name : str | None, optional
        Registry/key name override (e.g. `"wreg"`).
    nll : bool, optional
        If `True` the head emits `2K` = `[means, log-variances]` and trains with beta-NLL;
        the composition still uses only the means. Default `False` (plain MSE).
    beta : float, optional
        Beta-NLL exponent in `[0, 1]` (default `0.5`); used only when `nll=True`.
    exp_mean : bool, optional
        If `True` the head output is `log` of the mean and every readout exponentiates it, so
        the predicted mean is strictly positive. Default `False` (the output *is* the mean).
    """

    # Non-persistent buffer: the per-class normalization Z_k. Declared for typing.
    z_per_class: torch.Tensor | None
    z_per_source_class: torch.Tensor | None
    z_per_source_class_valid: torch.Tensor | None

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
        exp_mean: bool = False,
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
            # a single-column weight head cannot pair with one (cf. InferenceWrapper).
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

        # exp_mean reparameterizes the mean function as `exp(head output)`. The target is
        # untouched, so MSE still elicits E[W | x, k] -- wherever that mean is positive.
        self.exp_mean = bool(exp_mean)

        # Resolve/validate the shared Z payload. Strict positivity is enforced only
        # when Z actually forms the target: a plain divide by Z_k in `loss` is safe
        # precisely because of this guard.
        z_tensor, z_source_tensor, valid_source_tensor, source_names = resolve_z_payload(
            z_per_class,
            z_per_source_class,
            z_per_source_class_valid,
            z_source_names,
            n_classes=self.n_classes,
            require_positive=self.standardize_by_z,
            positivity_hint=(
                " A non-positive class mean makes the `W / Z_k` target ill-defined -- regress W "
                "directly (standardize_by_z=false) and handle that process separately."
            ),
        )
        if self.standardize_by_z and z_tensor is None and z_source_tensor is None:
            # standardize_by_z=True but no Z available: the target W/Z_k cannot be formed.
            raise ValueError(
                "MeanWeightRegressionTask: standardize_by_z=True requires `z_per_class` (per-class signed-weight "
                "means Z_k) for the target W/Z_k. Run the add_z_per_class pre-pass, or set standardize_by_z: false."
            )

        # Non-persistent: Z_k is re-derivable by exact arithmetic and is carried in
        # the config blob (re-parsed by `from_config` on rebuild), not the
        # state_dict -- mirrors ResonanceRegressionTask._signal_idx.
        self.register_buffer("z_per_class", z_tensor, persistent=False)
        self.register_buffer("z_per_source_class", z_source_tensor, persistent=False)
        self.register_buffer("z_per_source_class_valid", valid_source_tensor, persistent=False)
        self.z_source_names = source_names

    @property
    def output_dim(self) -> int:
        # K means, or 2K = [means, log-variances] in nll mode.
        return 2 * self.n_classes if self.nll else self.n_classes

    def build_head(self, embedding_dim: int, head_config: HeadConfig | None = None) -> nn.Module:
        # Raw real outputs (conditional means can be negative) -> act_out=None.
        cfg = self._resolve_head_config(head_config)
        if cfg is not None and cfg.act_out is not None:
            raise ValueError("MeanWeightRegressionTask: head act_out must be None.")

        head = make_head(embedding_dim, self.output_dim, cfg)
        return self._wrap_head(head, embedding_dim, cfg)

    def _validate_logits(self, logits: torch.Tensor) -> None:
        """Reject a head output whose rank or K/2K layout disagrees with this task."""
        if logits.ndim != 2 or logits.shape[1] != self.output_dim:
            layout = "2K = [means, log-variances]" if self.nll else "K = [means]"
            raise ValueError(
                "MeanWeightRegressionTask expected logits with shape "
                f"(B, {self.output_dim}) ({layout}), got {tuple(logits.shape)}."
            )

    def _mean_block(self, logits: torch.Tensor) -> torch.Tensor:
        """The `(B, K)` conditional means in target units, float32, exponentiated when `exp_mean`.

        Every consumer (loss, metrics, both `predicted_weight*`) reads the means through here,
        so the parameterization cannot drift between training and the composed posterior.
        """
        means = logits[:, : self.n_classes].float()
        if self.exp_mean:
            return means.exp()

        return means

    def _gather_realized(self, logits: torch.Tensor, view: Any) -> torch.Tensor:
        """Select the realized-class column `g[i, y_i]`; shape `(B,)`.

        Only the realized class is observed per event, so the conditional mean
        :math:`\\mathbb E[W\\mid x, K{=}k]` is fit on the `y`-th column alone.
        """
        self._validate_logits(logits)
        y = view.y.long().view(-1, 1)
        # Gather on the mean block, not on the 2K-wide nll layout: `y == K` must raise
        # instead of silently reading the first log-variance column.
        return self._mean_block(logits).gather(1, y).squeeze(1)

    def predicted_weight_all(self, logits: torch.Tensor, source_name_indices: torch.Tensor | int) -> torch.Tensor:
        r"""`WeightHead` protocol: `(B, K)` conditional means in physical units.

        The head regresses :math:`W` directly (`standardize_by_z=False`) or
        :math:`W/Z_k` (`standardize_by_z=True`); in the latter case the stored
        :math:`Z` is multiplied back so the return is always physical. In `nll` mode
        only the mean block (the first `K` columns) is read -- the log-variance block
        must never leak into the composition. With `exp_mean` the mean block is
        exponentiated, so the return is strictly positive.
        """
        self._validate_logits(logits)
        means = self._mean_block(logits)
        if not self.standardize_by_z:
            return means

        return means * self._z_rows_for(source_name_indices, means)

    def predicted_weight_variance_all(
        self,
        logits: torch.Tensor,
        source_name_indices: torch.Tensor | int,
    ) -> torch.Tensor | None:
        r"""`WeightHead` protocol: modeled :math:`\operatorname{Var}[W\mid x,k]`, `(B, K)`.

        Plain MSE is a point estimate and therefore returns `None`. In beta-NLL mode
        the second `K` logits are `log Var[W/Z | x,k]`; exponentiating and multiplying
        by `Z_{sk}^2` returns physical weight-squared units. The same `[-15, 15]`
        log-variance guard as the loss keeps the readout finite.
        """
        self._validate_logits(logits)
        if not self.nll:
            return None

        variance = torch.exp(logits[:, self.n_classes : 2 * self.n_classes].float().clamp(-15.0, 15.0))
        if not self.standardize_by_z:
            return variance

        return variance * self._z_rows_for(source_name_indices, variance).square()

    def _z_rows_for(self, source_name_indices: torch.Tensor | int, like: torch.Tensor) -> torch.Tensor:
        """Select `(B or 1, K)` Z rows for de-standardization, raising without a resolved Z."""
        rows = self.floor_scale_rows()
        if rows is None:
            raise ValueError("MeanWeightRegressionTask: standardize_by_z=True but no Z is resolved.")

        rows = rows.to(device=like.device, dtype=like.dtype)
        valid_rows = self.floor_scale_valid_rows()
        if valid_rows is not None:
            valid_rows = valid_rows.to(like.device)
        return select_source_rows(
            rows,
            source_name_indices,
            quantity="MeanWeightRegressionTask Z",
            valid_rows=valid_rows,
            batch_size=like.shape[0] if not isinstance(source_name_indices, int) else None,
        )

    def predicted_weight(self, logits: torch.Tensor, view: Any) -> torch.Tensor:
        """Realized-class conditional mean, `(B,)`, in physical units.

        This path validates only the realized `(source, class)` cells, so a training
        source may legitimately omit other classes. All-class inference goes through
        `predicted_weight_all` and rejects any such incomplete row.
        """
        pred = self._gather_realized(logits, view)
        if self.standardize_by_z:
            pred = pred * self._z_event(view, dtype=pred.dtype, device=pred.device)
        return pred

    def floor_scale_rows(self) -> torch.Tensor | None:
        r"""`WeightHead` protocol: the `(S, K)` scales `Z_{sk} = E[W | s, k]`.

        Per-source rows when resolved, otherwise the pooled `Z_k` broadcast to one
        row. `None` when no `Z` is resolved at all, which is the `standardize_by_z:
        false` case -- the composed posterior then has no floor scale and consumers
        must raise.
        """
        if self.z_per_source_class is not None:
            return self.z_per_source_class

        if self.z_per_class is not None:
            return self.z_per_class.view(1, -1)

        return None

    def floor_scale_valid_rows(self) -> torch.Tensor | None:
        """Validity mask for source-aware Z rows; pooled Z is valid for every class."""
        return self.z_per_source_class_valid if self.z_per_source_class is not None else None

    def label_shift_rows(self) -> torch.Tensor | None:
        r"""`WeightHead` protocol: `Z_k = E[W | s, k]`.

        For this head the floor scale *is* `Z`, so the two coincide.
        """
        return self.floor_scale_rows()

    def label_shift_valid_rows(self) -> torch.Tensor | None:
        """Validity mask for the label-shift rows (identical to the direct-head floor)."""
        return self.floor_scale_valid_rows()

    def _target(self, view: Any, dtype: torch.dtype) -> torch.Tensor:
        """Regression target on the realized-class column; shape `(B,)`.

        `standardize_by_z=False` -> the raw signed weight `W`.
        `standardize_by_z=True`  -> `W / Z_k` for the realized class `k=y`.

        The per-class divisor `Z_k` is strictly positive (enforced at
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
        """Return the realized `Z_{source,class}` for every event in `view`."""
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

        The signed weight `view.w` is the regression *target*, never a loss multiplier, so the
        objective is bounded below even for negative `W` and its minimizer is the conditional
        mean `E[W | x, K=k]`. No robust surrogate, transform, or target clamping (any of those
        would move the estimand off the mean); tail control is global gradient clipping. The
        optional `nll` mode replaces MSE with a per-event beta-NLL objective. `exp_mean` only
        reparameterizes the prediction, so the minimizer is still that conditional mean.
        """
        # Compute in float32 (not logits.dtype): under bf16 autocast the squared heavy-tailed
        # targets/residuals lose the small learnable signal sitting on the large Var(W|x,k) floor.
        pred = self._gather_realized(logits, view)  # mu_y, already exponentiated when exp_mean
        target = self._target(view, torch.float32)
        with torch.autocast(device_type=pred.device.type, enabled=False):
            pred = pred.float()
            target = target.float()
            if not self.nll:
                return F.mse_loss(pred, target)
            # beta-NLL (Seitzer 2022): predict a per-event log-variance s_y and weight each event's
            # NLL by a stop-grad (sigma^2)^beta. The variance therefore reweights the
            # mean gradient. A fully expressive pointwise optimum is still the
            # conditional mean, but exact finite-sample/per-class bias-stationarity
            # closure is guaranteed only at beta=1 (where that gradient weight is
            # constant). beta is in [0,1] (0.5 legacy default); the s clamp guards
            # exp overflow.
            y = view.y.long().view(-1, 1)
            s = logits.gather(1, y + self.n_classes).squeeze(1).float().clamp(-15.0, 15.0)  # log sigma^2_y
            inv_var = torch.exp(-s)
            nll = 0.5 * ((target - pred) ** 2 * inv_var + s)
            beta_w = torch.exp(self.beta * s).detach()  # (sigma^2)^beta, stop-grad
            return (beta_w * nll).mean()

    def metrics(self, logits: torch.Tensor, view: Any) -> dict[str, torch.Tensor]:
        """Scalar diagnostics on the realized-class column.

        `mae`; de-standardized `pred_mean` / `target_mean` (should agree in expectation,
        a persistent gap flags a biased fit); and `r2`.

        Note: `r2 ~ 0` is the **expected** signature, not a failure -- the residual is the
        irreducible conditional weight variance `Var(W | x, k)`. The real closure check is the
        binned `<g_k>` vs `<W>` tracker, not `r2`.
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
        """Parse a `tasks: [...]` YAML entry into a `MeanWeightRegressionTask`.

        Recognized keys (all optional except the class count):

        `classes`         ordered class-name list -> sets `n_classes` (must
                            match the composition classifier's `K`). Falls back
                            to the shared `classes` list.
        `n_classes`       alternative when class names aren't needed.
        `standardize_by_z`  target = `W / Z_k` when True (default); else `W`.
        `z_per_class`     `list[float]` of per-class signed-weight means,
                            length `K` -- written by the pre-pass `add_z_per_class`.
        `exp_mean`        head output is `log` of the mean (default False).
        `lambda`          per-task loss weight (default 1.0).
        `head`            `HeadConfig` block.
        `task_name`       key/name override.
        """
        cfg, n_classes, loss_lambda, learnable_weight, task_name = pop_shared_task_config(
            cfg, shared, owner="MeanWeightRegressionTask"
        )

        standardize_by_z = bool(cfg.pop("standardize_by_z", True))
        exp_mean = bool(cfg.pop("exp_mean", False))

        # Optional beta-NLL head, selected by any of `nll: true`, `loss: nll|beta_nll`,
        # or the legacy `heteroscedastic: true`. The legacy spelling is load-bearing:
        # checkpoints and configs in production use it, and on a tree that only reads
        # `nll` it is silently dropped -- building a K-wide head against a stored 2K one,
        # which surfaces only as a state_dict shape mismatch. Pop all three regardless
        # of which fired, so the strict unknown-key check below does not trip on the
        # spellings that lost the `or`. The `loss` VALUE is validated: an unknown
        # string (or a dict-style loss block) must not silently select plain MSE.
        loss_name = cfg.pop("loss", None)
        normalized_loss: str | None = None
        if isinstance(loss_name, str):
            normalized_loss = loss_name.strip().lower()
            if normalized_loss not in {"mse", "nll", "beta_nll"}:
                raise ValueError(
                    "MeanWeightRegressionTask: unknown `loss` value "
                    f"{loss_name!r}; `loss` must be one of {{'mse', 'nll', 'beta_nll'}}."
                )
        elif loss_name is not None:
            raise ValueError(
                "MeanWeightRegressionTask: unknown `loss` value "
                f"{loss_name!r}; `loss` must be a string naming one of "
                "{'mse', 'nll', 'beta_nll'}."
            )
        explicit_nll = bool(cfg.pop("nll", False))
        legacy_hetero = bool(cfg.pop("heteroscedastic", False))
        if normalized_loss == "mse" and (explicit_nll or legacy_hetero):
            raise ValueError("MeanWeightRegressionTask: `loss: mse` contradicts `nll: true` / `heteroscedastic: true`.")
        nll = explicit_nll or legacy_hetero or normalized_loss in {"nll", "beta_nll"}
        beta = float(cfg.pop("beta", 0.5))

        # Shape/positivity validation happens once, in the constructor's
        # `resolve_z_payload` (identical error substrings).
        raw_z = unwrap_omegaconf(cfg.pop("z_per_class", None))
        raw_z_source = unwrap_omegaconf(cfg.pop("z_per_source_class", None))
        raw_z_source_valid = unwrap_omegaconf(cfg.pop("z_per_source_class_valid", None))
        raw_z_source_names = unwrap_omegaconf(cfg.pop("z_source_names", None))

        raw_head = cfg.pop("head", None)
        head_config = build_head_config(raw_head) if raw_head is not None else None

        # Strict, as on the MDN head: a silently-ignored key here changes the head
        # architecture or the estimand, and that failure surfaces far downstream.
        if cfg:
            mdn_only = sorted(k for k in cfg if k in _MDN_ONLY_KEYS)
            hint = (
                f" Keys {mdn_only} belong to `kind: mdn_weight_regression` -- this task entry likely "
                "predates the weight-head split; set `kind: mdn_weight_regression` to rebuild the MDN head."
                if mdn_only
                else ""
            )
            raise ValueError(f"MeanWeightRegressionTask: unknown config keys {sorted(cfg)}.{hint}")

        return cls(
            n_classes=n_classes,
            standardize_by_z=standardize_by_z,
            z_per_class=raw_z,
            z_per_source_class=raw_z_source,
            z_per_source_class_valid=raw_z_source_valid,
            z_source_names=raw_z_source_names,
            loss_lambda=loss_lambda,
            head_config=head_config,
            learnable_weight=learnable_weight,
            task_name=task_name,
            nll=nll,
            beta=beta,
            exp_mean=exp_mean,
        )
