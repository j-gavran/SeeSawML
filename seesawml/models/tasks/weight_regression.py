from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from seesawml.models.tasks.base import HeadConfig, build_head_config, make_head
from seesawml.models.tasks.weight_head import WeightHead
from seesawml.registry import register_task
from seesawml.training.losses import TwohotLoss
from seesawml.utils.logging import logger


@register_task
class MeanWeightRegressionTask(WeightHead):
    """Regress the class-conditional mean of the signed MC weight by plain MSE or by a two-hot cross-entropy over bins.

    Parameters
    ----------
    n_classes : int
        Number of classes `K` (`>= 2`), must match the composition classifier.
    standardize_by_z : bool, optional
        If `True` (default) the target is `W / Z_k` (requires `z_per_class`), else raw `W`.
    z_per_class : list[float] | torch.Tensor | None, optional
        Per-class signed-weight means `Z_k`, length `K`, strictly positive. Written by the
        pre-pass, required when `standardize_by_z=True`.
    loss_lambda : float, optional
        Per-task loss weight applied by the trainer (default 1.0).
    head_config : HeadConfig | None, optional
        Head architecture; defaults are used when None.
    learnable_weight : bool, optional
        Must be `False`. Uncertainty weighting is unsupported; passing `True` raises.
    task_name : str | None, optional
        Registry/key name override (e.g. `"wreg"`).
    nll : bool, optional
        If `True` the head returns `2K` = `[means, log-variances]` and trains with beta-NLL.
        The composition still uses only the means. Default `False` (plain MSE).
    beta : float, optional
        Beta-NLL exponent in `[0, 1]` (default `0.5`). Used only when `nll=True`.
    binned_mean : bool, optional
        If `True`, the head gives logits over the `w_bins` of each class and trains with the `TwohotLoss`.
        The mean is the expectation over the bins. Turns off `max_weight_ratio`.
    w_bin_spacing : str, optional
        The bins of each class in binned_mean mode: `quantile` (default) at the quantiles of its target, `equidistant`
        evenly spaced from its smallest to its largest target. Read by the pre-pass `add_weight_bins`.
    w_bins : list[list[float]] | None, optional
        The bins of each class, `(K, n_bins)`, in the units of the target, `W / Z_sk` with `standardize_by_z`.
        Written by the pre-pass `add_weight_bins`.
    exp_mean : bool, optional
        If `True` the head output is `log` of the mean and every readout exponentiates it, so
        the predicted mean is strictly positive. Default `False` (the output is the mean).
    max_weight_ratio : float | None, optional
        Cap `|W|` in the target at this many times `Z_{sk}`, so a few very heavy events do not
        decide the mean. The mean is then too low only where those events are. Needs
        `standardize_by_z=True`. `None` (default) keeps every weight.
    """

    z_per_class: torch.Tensor | None
    z_per_source_class: torch.Tensor | None
    z_per_source_class_valid: torch.Tensor | None
    z_source_names: tuple[str, ...]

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
        binned_mean: bool = False,
        w_bin_spacing: str = "quantile",
        w_bins: list[list[float]] | None = None,
        exp_mean: bool = False,
        max_weight_ratio: float | None = None,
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
            raise ValueError(f"MeanWeightRegressionTask requires n_classes >= 2, got {n_classes}.")

        self.n_classes = int(n_classes)
        self.standardize_by_z = bool(standardize_by_z)

        self.nll = bool(nll)
        self.beta = float(beta)
        if self.nll and not 0.0 <= self.beta <= 1.0:
            raise ValueError(f"MeanWeightRegressionTask: beta must be in [0, 1], got {self.beta}.")

        self.exp_mean = bool(exp_mean)

        self.max_weight_ratio = None if max_weight_ratio is None else float(max_weight_ratio)
        if self.max_weight_ratio is not None:
            if self.max_weight_ratio < 1.0:
                raise ValueError(f"max_weight_ratio is {self.max_weight_ratio}, it must be at least 1.")

            if not self.standardize_by_z:
                raise ValueError("max_weight_ratio caps W / Z, set standardize_by_z: true.")

        self.binned_mean = bool(binned_mean)

        self.w_bin_spacing = str(w_bin_spacing)
        if self.w_bin_spacing not in ("quantile", "equidistant"):
            raise ValueError(f"w_bin_spacing is {self.w_bin_spacing!r}, it must be quantile or equidistant.")

        if self.w_bin_spacing == "equidistant" and not self.binned_mean:
            raise ValueError("w_bin_spacing: equidistant needs binned_mean.")

        self.twohot_loss: TwohotLoss | None = None

        if self.binned_mean:
            if self.nll:
                raise ValueError("binned_mean is incompatible with nll.")

            if self.exp_mean:
                raise ValueError("binned_mean is incompatible with exp_mean.")

            if w_bins is None:
                raise ValueError("binned_mean requires w_bins.")

            bins = torch.tensor(w_bins, dtype=torch.float32)  # (K, n_bins)
            if bins.shape[0] != self.n_classes:
                raise ValueError(f"w_bins needs the bins of each of the {self.n_classes} classes, got {bins.shape[0]}.")

            if self.max_weight_ratio is not None:
                logger.warning("Ignoring max_weight_ratio when using binned_mean.")
                self.max_weight_ratio = None

            self.twohot_loss = TwohotLoss(bins)

        # Z is also the floor scale of the composition
        self._register_z_norm(
            z_per_class,
            z_per_source_class,
            z_per_source_class_valid,
            z_source_names,
            require_positive=self.standardize_by_z,
        )

        if self.standardize_by_z and self.z_per_class is None and self.z_per_source_class is None:
            raise ValueError("MeanWeightRegressionTask: standardize_by_z requires `z_per_class`.")

    def _register_z_norm(
        self,
        z_per_class: list[float] | torch.Tensor | None,
        z_per_source_class: list[list[float]] | torch.Tensor | None,
        z_per_source_class_valid: list[list[bool]] | torch.Tensor | None,
        z_source_names: list[str] | tuple[str, ...] | None,
        require_positive: bool = True,
    ) -> None:
        """Validate the `Z` payload written by the pre-pass and register it on the head.

        Sets the pooled `z_per_class` `(K,)`, the per-source `z_per_source_class` `(S, K)`,
        its validity mask, and `z_source_names`. The tables become float32 non-persistent
        buffers, and the mask becomes a bool buffer.

        Parameters
        ----------
        z_per_class : list[float] or torch.Tensor or None
            Pooled `Z_k = E[W|k]`, one value per class.
        z_per_source_class : list[list[float]] or torch.Tensor or None
            Per-source `Z_sk = E[W|s,k]`, shape `(S, K)`.
        z_per_source_class_valid : list[list[bool]] or torch.Tensor or None
            `True` for the elements of `z_per_source_class` that have events, shape `(S, K)`.
            `None` with a table gives an all-`True` mask. A mask without a table raises.
        z_source_names : list[str] or tuple[str, ...] or None
            Source name of each row of `z_per_source_class`, length `S`.
        require_positive : bool, optional
            Require finite `Z > 0` in `z_per_class` and in the valid elements of
            `z_per_source_class`. Default `True`.
        """
        z_t: torch.Tensor | None
        if z_per_class is None:
            z_t = None
        elif isinstance(z_per_class, torch.Tensor):
            z_t = z_per_class.detach().clone().to(dtype=torch.float32).reshape(-1)
        else:
            z_t = torch.tensor([float(value) for value in z_per_class], dtype=torch.float32)

        if z_t is not None:
            if z_t.numel() != self.n_classes:
                raise ValueError(f"z_per_class must have length n_classes={self.n_classes}, got {z_t.numel()}.")

            if require_positive:
                if not bool(torch.isfinite(z_t).all()):
                    raise ValueError(f"z_per_class must be finite, got {z_t.tolist()}.")

                if bool((z_t <= 0.0).any()):
                    raise ValueError(f"z_per_class must be strictly positive, got {z_t.tolist()}.")

        z_source_t: torch.Tensor | None
        if z_per_source_class is None:
            z_source_t = None
        elif isinstance(z_per_source_class, torch.Tensor):
            z_source_t = z_per_source_class.detach().clone().to(dtype=torch.float32)
        else:
            z_source_t = torch.tensor(z_per_source_class, dtype=torch.float32)

        z_valid_t: torch.Tensor | None
        if z_per_source_class_valid is None:
            z_valid_t = None
        elif isinstance(z_per_source_class_valid, torch.Tensor):
            z_valid_t = z_per_source_class_valid.detach().clone().to(dtype=torch.bool)
        else:
            z_valid_t = torch.tensor(z_per_source_class_valid, dtype=torch.bool)

        if z_source_t is not None:
            if z_source_t.dim() != 2 or z_source_t.shape[1] != self.n_classes:
                raise ValueError(
                    f"z_per_source_class must have shape [n_source_names, n_classes={self.n_classes}], "
                    f"got {tuple(z_source_t.shape)}."
                )

            if z_valid_t is None:
                z_valid_t = torch.ones_like(z_source_t, dtype=torch.bool)

            if z_valid_t.shape != z_source_t.shape:
                raise ValueError(
                    "z_per_source_class_valid must match z_per_source_class shape, got "
                    f"{tuple(z_valid_t.shape)} vs {tuple(z_source_t.shape)}."
                )

            if z_source_names is not None and len(z_source_names) != z_source_t.shape[0]:
                raise ValueError(
                    f"z_source_names has {len(z_source_names)} entries but z_per_source_class "
                    f"has {z_source_t.shape[0]} rows."
                )

            observed = z_source_t[z_valid_t]
            if require_positive and (not bool(torch.isfinite(observed).all()) or bool((observed <= 0.0).any())):
                raise ValueError("Every observed z_per_source_class element must be finite and strictly positive.")

        elif z_valid_t is not None:
            raise ValueError("z_per_source_class_valid requires z_per_source_class.")

        self.register_buffer("z_per_class", z_t, persistent=False)
        self.register_buffer("z_per_source_class", z_source_t, persistent=False)
        self.register_buffer("z_per_source_class_valid", z_valid_t, persistent=False)

        self.z_source_names = tuple(str(value) for value in (z_source_names or ()))

    @property
    def output_dim(self) -> int:
        # K means, 2K = [means, log-variances] in nll mode, or K * n_bins bin logits in binned_mean mode
        if self.twohot_loss is not None:
            return self.n_classes * self.twohot_loss.n_bins

        return 2 * self.n_classes if self.nll else self.n_classes

    def build_head(self, embedding_dim: int, head_config: HeadConfig | None = None) -> nn.Module:
        cfg = self._resolve_head_config(head_config)
        if cfg is not None and cfg.act_out is not None:
            raise ValueError("MeanWeightRegressionTask: head act_out must be None.")

        head = make_head(embedding_dim, self.output_dim, cfg)
        return self._wrap_head(head, embedding_dim, cfg)

    def _validate_logits(self, logits: torch.Tensor) -> None:
        if logits.ndim != 2 or logits.shape[1] != self.output_dim:
            raise ValueError(f"expected logits with shape (B, {self.output_dim}), got {tuple(logits.shape)}.")

    def _mean_block(self, logits: torch.Tensor) -> torch.Tensor:
        """The `(B, K)` conditional means in target units, float32, exponentiated when `exp_mean`.

        In binned_mean mode, the mean of each class is the expectation over its bins.
        """
        if self.twohot_loss is not None:
            bin_logits = logits.float().reshape(-1, self.n_classes, self.twohot_loss.n_bins)  # (B, K, n_bins)
            return self.twohot_loss.inverse(bin_logits)

        means = logits[:, : self.n_classes].float()
        if self.exp_mean:
            return means.exp()

        return means

    def _true_class_mean(self, logits: torch.Tensor, view: Any) -> torch.Tensor:
        """Return the predicted mean of each event's true class `y`, `(B,)`, in the units of `_target`.

        An event has one class and one weight, so only the mean of its true class can be
        compared with its weight.
        """
        self._validate_logits(logits)
        y = view.y.long().view(-1, 1)
        # gather from the K means only, so a label y >= K raises instead of reading a log-variance
        return self._mean_block(logits).gather(1, y).squeeze(1)

    def floor_scale_rows(self) -> torch.Tensor | None:
        """`WeightHead`: the `(S, K)` scales `Z_{sk} = E[W | s, k]`."""
        if self.z_per_source_class is not None:
            return self.z_per_source_class

        if self.z_per_class is not None:
            return self.z_per_class.view(1, -1)

        return None

    def floor_scale_valid_rows(self) -> torch.Tensor | None:
        """Validity mask for source-aware Z rows; pooled Z is valid for every class."""
        return self.z_per_source_class_valid if self.z_per_source_class is not None else None

    def _z_event(self, view: Any, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        """Return `Z_{source,class}` of each event's source and true class."""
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
                raise ValueError("A training batch selected an undefined Z_{source,class} element.")

            return z[s, y]

        z = self.z_per_class.to(dtype=dtype, device=device)  # type: ignore[union-attr]
        return z[y]

    def _z_rows_for(self, source_name_indices: torch.Tensor | int, like: torch.Tensor) -> torch.Tensor:
        """Select `(B or 1, K)` Z rows for de-standardization, raising without a resolved Z."""
        rows = self.floor_scale_rows()
        if rows is None:
            raise ValueError("MeanWeightRegressionTask: standardize_by_z=True but no Z is resolved.")

        rows = rows.to(device=like.device, dtype=like.dtype)
        valid_rows = self.floor_scale_valid_rows()
        if valid_rows is not None:
            valid_rows = valid_rows.to(like.device)

        return self.lookup_by_source(
            rows,
            source_name_indices,
            valid_rows=valid_rows,
            batch_size=like.shape[0] if not isinstance(source_name_indices, int) else None,
        )

    def target_weight(self, view: Any) -> torch.Tensor:
        w = view.w
        if self.max_weight_ratio is None:
            return w

        # |W| <= max_weight_ratio * Z
        cap = self.max_weight_ratio * self._z_event(view, dtype=w.dtype, device=w.device)
        return w.clamp(-cap, cap)

    def _target(self, view: Any, dtype: torch.dtype) -> torch.Tensor:
        """Regression target on the true-class column, shape `(B,)`."""
        w = self.target_weight(view).to(dtype)
        if not self.standardize_by_z:
            return w

        return w / self._z_event(view, dtype=dtype, device=w.device)

    def loss(self, logits: torch.Tensor, view: Any, stage: str | None = None) -> torch.Tensor:
        """Plain MSE on the true-class column between the prediction and the (signed) target.

        In binned_mean mode, the two-hot cross-entropy on the bins of the true class.
        """
        if self.twohot_loss is not None:
            self._validate_logits(logits)
            n_bins = self.twohot_loss.n_bins
            y = view.y.long().view(-1, 1, 1).expand(-1, 1, n_bins)

            with torch.autocast(device_type=logits.device.type, enabled=False):
                bin_logits = logits.float().reshape(-1, self.n_classes, n_bins)  # (B, K, n_bins)
                true_bin_logits = bin_logits.gather(1, y).squeeze(1)  # (B, n_bins)
                target = self._target(view, torch.float32)
                true_class = view.y.long().view(-1)
                loss = self.twohot_loss(true_bin_logits, target, true_class)

                return loss.mean()

        pred = self._true_class_mean(logits, view)  # mu_y, already exponentiated when exp_mean
        target = self._target(view, torch.float32)

        with torch.autocast(device_type=pred.device.type, enabled=False):
            pred = pred.float()
            target = target.float()

            if not self.nll:
                return F.mse_loss(pred, target)

            y = view.y.long().view(-1, 1)
            s = logits.gather(1, y + self.n_classes).squeeze(1).float().clamp(-15.0, 15.0)  # log sigma^2_y
            inv_var = torch.exp(-s)
            nll = 0.5 * ((target - pred) ** 2 * inv_var + s)
            beta_w = torch.exp(self.beta * s).detach()  # (sigma^2)^beta, stop-grad

            return (beta_w * nll).mean()

    def predicted_weight_all(self, logits: torch.Tensor, source_name_indices: torch.Tensor | int) -> torch.Tensor:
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
        self._validate_logits(logits)
        if not self.nll:
            return None

        variance = torch.exp(logits[:, self.n_classes : 2 * self.n_classes].float().clamp(-15.0, 15.0))
        if not self.standardize_by_z:
            return variance

        return variance * self._z_rows_for(source_name_indices, variance).square()

    def predicted_weight(self, logits: torch.Tensor, view: Any) -> torch.Tensor:
        """Conditional mean, `(B,)`, in physical units."""
        pred = self._true_class_mean(logits, view)
        if self.standardize_by_z:
            pred = pred * self._z_event(view, dtype=pred.dtype, device=pred.device)
        return pred

    def metrics(self, logits: torch.Tensor, view: Any) -> dict[str, torch.Tensor]:
        """Scalar diagnostics on the true-class column.

        `mae`, and the de-standardized `pred_mean` / `target_mean`, which should agree in
        expectation. A persistent gap flags a biased fit.
        """
        # float32 (not logits.dtype): bf16 means are noisy and batch-size dependent
        dtype = torch.float32
        pred = self._true_class_mean(logits, view)  # (B,), in target units
        target = self._target(view, dtype)  # (B,), same units as pred

        # de-standardize prediction & target back to physical W units
        if self.standardize_by_z:
            z_event = self._z_event(view, dtype=dtype, device=pred.device)
            pred_phys = pred * z_event
        else:
            pred_phys = pred

        target_phys = view.w.to(dtype)  # raw signed W regardless of standardization

        mae = (pred - target).abs().mean()

        return {
            "mae": mae,
            "pred_mean": pred_phys.mean(),
            "target_mean": target_phys.mean(),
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
                            length `K` - written by the pre-pass `add_z_per_class`.
        `binned_mean`     use the `TwohotLoss` (default False).
        `w_bin_spacing`   `quantile` (default) or `equidistant` bins for binned_mean.
        `w_bins`          bins of each class for binned_mean - written by the pre-pass `add_weight_bins`.
        `exp_mean`        head output is `log` of the mean (default False).
        `max_weight_ratio`  cap `|W|` in the target at this many times `Z` (default None).
        `lambda`          per-task loss weight (default 1.0).
        `head`            `HeadConfig` block.
        `task_name`       key/name override.
        """
        cfg, n_classes, loss_lambda, learnable_weight, task_name = cls._pop_shared_task_config(cfg, shared)

        standardize_by_z = bool(cfg.pop("standardize_by_z", True))
        binned_mean = bool(cfg.pop("binned_mean", False))
        w_bin_spacing = str(cfg.pop("w_bin_spacing", "quantile"))
        w_bins = cls._resolve_config(cfg.pop("w_bins", None))
        exp_mean = bool(cfg.pop("exp_mean", False))
        max_weight_ratio = cfg.pop("max_weight_ratio", None)

        loss_name = cfg.pop("loss", None)
        normalized_loss = loss_name
        if isinstance(loss_name, str):
            normalized_loss = loss_name.strip().lower()

        if normalized_loss not in (None, "mse", "nll", "beta_nll"):
            raise ValueError(f"Got unknown `loss` value {loss_name!r}, `loss` must be one of mse, nll, beta_nll.")

        explicit_nll = bool(cfg.pop("nll", False))
        if normalized_loss == "mse" and explicit_nll:
            raise ValueError("`loss: mse` contradicts `nll: true`.")

        nll = explicit_nll or normalized_loss in {"nll", "beta_nll"}
        beta = float(cfg.pop("beta", 0.5))

        raw_z = cls._resolve_config(cfg.pop("z_per_class", None))
        raw_z_source = cls._resolve_config(cfg.pop("z_per_source_class", None))
        raw_z_source_valid = cls._resolve_config(cfg.pop("z_per_source_class_valid", None))
        raw_z_source_names = cls._resolve_config(cfg.pop("z_source_names", None))

        raw_head = cfg.pop("head", None)
        head_config = build_head_config(raw_head) if raw_head is not None else None

        if cfg:
            raise ValueError(f"Unknown config keys {sorted(cfg)}.")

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
            binned_mean=binned_mean,
            w_bin_spacing=w_bin_spacing,
            w_bins=w_bins,
            exp_mean=exp_mean,
            max_weight_ratio=max_weight_ratio,
        )
