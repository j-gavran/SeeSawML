import math
from typing import Any, Mapping

import numpy as np
import torch

from seesawml.monitoring.tracker_tasks import (
    PerSourceSignificanceTrackerTask,
    SignificanceTrackerTask,
    _resolve_classes,
)
from seesawml.models.tasks.weight_head import (
    UndefinedSourceRowError,
    compose_posterior_logits,
    detect_weighted_classifier,
    resolve_floor_for,
    resolve_weight_head,
    select_source_rows,
)
from seesawml.monitoring.trackers import TrackerTask
from seesawml.monitoring.weight_regression_plotting import (
    plot_binned_predicted_weight,
    plot_mdn_binned_diagnostics,
    plot_weight_head_closure_summary_stats,
)
from seesawml.registry import register_tracker
from seesawml.utils.logging import logger


class _SanitizedRowView:
    """Shallow view proxy neutralizing to-be-masked rows for the head readouts.

    The tracker masks invalid rows only AFTER a full-batch readout, so the readout
    itself must not crash on those rows first -- neither on a label outside
    `[0, K)` (gathers) nor on that row's source index (per-source lambda/Z table
    lookups). Every other attribute (`w`, ...) delegates to the original view.
    """

    def __init__(self, view: Any, y: torch.Tensor, source_name_indices: torch.Tensor) -> None:
        self._view = view
        self.y = y
        self.source_name_indices = source_name_indices

    def __getattr__(self, name: str) -> Any:
        return getattr(self._view, name)


@register_tracker
class PredictedWeightTrackerTask(TrackerTask):
    r"""Fixed-memory diagnostics for a conditional-mean MC-weight head.

    Every scalar is computed from DDP-summed, fixed-shape ``float64`` sufficient
    statistics.  In particular, ``r2_*`` is an epoch-level R² -- never an average
    of unstable per-batch values -- and the closure pull uses the paired residual
    ``bar_w - w``.  No event-sized tensor is retained, even when plotting is on.

    Per source this reports:

    * ``pred_spread_<class>`` and ``r2_<class>`` plus ``r2_global``;
    * ``closure_<class>``, ``closure_pull_<class>``, and physical closure gaps;
    * ``modeled_variance_<class>`` (also ``sigma2_<class>`` for compatibility)
      through :meth:`WeightHead.predicted_weight_variance_all`;
    * worst-class ``max_*`` aggregates, including
      ``max_abs_closure_pull``.

    Spread and global R² use the label-shift scale ``Z_{s,k}`` when the bound
    head exposes it.  Per-class R² is invariant to that constant rescaling.
    The plot pages use fixed standardized bins and the MDN PIT/density pages use
    fixed histograms/grids.

    YAML
    ----
    ```yaml
    trackers:
      predicted_weight:
        kind: predicted_weight
        task: weight_reg
        classes: *classes
        n_bins: 60
        bin_range: [0.0, 2.0]
        plot: true
    ```
    """

    kind = "predicted_weight"

    _count: torch.Tensor
    _sum_pred: torch.Tensor
    _sum_pred2: torch.Tensor
    _sum_target: torch.Tensor
    _sum_diff: torch.Tensor
    _sum_diff2: torch.Tensor
    _sum_pred_std: torch.Tensor
    _sum_pred_std2: torch.Tensor
    _sum_target_std: torch.Tensor
    _sum_target_std2: torch.Tensor
    _sum_res_std2: torch.Tensor
    _sum_modeled_variance: torch.Tensor
    _modeled_variance_count: torch.Tensor
    _bin_count: torch.Tensor
    _bin_sum_pred_std: torch.Tensor
    _bin_sum_target_std: torch.Tensor
    _bin_sum_target_std2: torch.Tensor
    _pit_hist: torch.Tensor
    _mdn_count: torch.Tensor
    _mdn_target_t_hist: torch.Tensor
    _mdn_predicted_density: torch.Tensor

    _SOURCE_STATE_NAMES = (
        "_count",
        "_sum_pred",
        "_sum_pred2",
        "_sum_target",
        "_sum_diff",
        "_sum_diff2",
        "_sum_pred_std",
        "_sum_pred_std2",
        "_sum_target_std",
        "_sum_target_std2",
        "_sum_res_std2",
        "_sum_modeled_variance",
        "_modeled_variance_count",
        "_bin_count",
        "_bin_sum_pred_std",
        "_bin_sum_target_std",
        "_bin_sum_target_std2",
        "_pit_hist",
        "_mdn_count",
        "_mdn_target_t_hist",
        "_mdn_predicted_density",
    )

    def __init__(
        self,
        classes: Mapping[str, int] | list[str] | None = None,
        n_classes: int | None = None,
        name: str = "predicted_weight",
        plot: bool = False,
        n_bins: int = 60,
        bin_range: tuple[float, float] = (0.0, 2.0),
        n_sources: int = 1,
        n_pit_bins: int = 25,
        n_density_bins: int = 80,
        density_range: tuple[float, float] = (-8.0, 8.0),
    ) -> None:
        super().__init__(name=name, plot=plot)

        resolved_n, class_labels = _resolve_classes(classes, n_classes, minimum=1, owner=type(self).__name__)
        if n_bins < 1:
            raise ValueError(f"{type(self).__name__}: n_bins must be >= 1, got {n_bins}.")
        if n_pit_bins < 2:
            raise ValueError(f"{type(self).__name__}: n_pit_bins must be >= 2, got {n_pit_bins}.")
        if n_density_bins < 2:
            raise ValueError(f"{type(self).__name__}: n_density_bins must be >= 2, got {n_density_bins}.")

        lo, hi = float(bin_range[0]), float(bin_range[1])
        if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
            raise ValueError(f"{type(self).__name__}: bin_range must be finite and increasing, got {bin_range}.")
        t_lo, t_hi = float(density_range[0]), float(density_range[1])
        if not np.isfinite(t_lo) or not np.isfinite(t_hi) or t_lo >= t_hi:
            raise ValueError(
                f"{type(self).__name__}: density_range must be finite and increasing, got {density_range}."
            )

        self.n_classes = resolved_n
        self.class_labels = class_labels
        self.n_bins = int(n_bins)
        self.bin_range = (lo, hi)
        self.n_sources = max(1, int(n_sources))
        self.n_pit_bins = int(n_pit_bins)
        self.n_density_bins = int(n_density_bins)
        self.density_range = (t_lo, t_hi)

        scalar_shape = (self.n_sources, self.n_classes)
        bin_shape = (*scalar_shape, self.n_bins)
        pit_shape = (*scalar_shape, self.n_pit_bins)
        density_shape = (*scalar_shape, self.n_density_bins)
        for state_name in self._SOURCE_STATE_NAMES:
            shape: tuple[int, ...]
            if state_name in {
                "_bin_count",
                "_bin_sum_pred_std",
                "_bin_sum_target_std",
                "_bin_sum_target_std2",
            }:
                shape = bin_shape
            elif state_name == "_pit_hist":
                shape = pit_shape
            elif state_name in {"_mdn_target_t_hist", "_mdn_predicted_density"}:
                shape = density_shape
            else:
                shape = scalar_shape
            self.add_state(state_name, default=torch.zeros(shape, dtype=torch.float64), dist_reduce_fx="sum")

        # Bound WeightHead methods.  The all-class readouts keep head-layout facts
        # (MSE, beta-NLL, or MDN) out of monitoring.
        self._weight_head: Any = None
        self._weight_task_name = ""
        self._predict_fn: Any = None
        self._predict_all_fn: Any = None
        self._variance_all_fn: Any = None
        self._mdn_params_fn: Any = None
        self._lambda_fn: Any = None
        self._variance_validity_warned = False

        # source label -> fixed-size numpy payload for that source's pages
        self._plot_cache: dict[str, dict[str, Any]] = {}

    def _resize_sources(self, n_sources: int) -> None:
        """Resize the leading source axis before the first update.

        ``UnifiedLightningModule`` binds the model and the global source-name map
        before any validation batch, so every DDP rank gets the same shape.
        """
        n_sources = max(1, int(n_sources))
        if n_sources <= self.n_sources:
            return None
        if float(self._count.sum().item()) != 0.0:
            raise RuntimeError(
                f"{type(self).__name__}: cannot grow source state after update; bind all source names first."
            )

        for state_name in self._SOURCE_STATE_NAMES:
            current = getattr(self, state_name)
            shape = (n_sources, *current.shape[1:])
            default = torch.zeros(shape, dtype=current.dtype)
            grown = default.to(device=current.device)
            grown[: self.n_sources].copy_(current)
            setattr(self, state_name, grown)
            self._defaults[state_name] = default
        self.n_sources = n_sources

    def bind_source_names(self, mapping: dict[int, str | list[str]]) -> None:
        super().bind_source_names(mapping)
        if mapping:
            self._resize_sources(max(int(i) for i in mapping) + 1)

    def bind_model(self, model: Any) -> None:
        """Resolve the bound task once and cache its head-agnostic readouts."""
        tasks = list(getattr(model, "tasks", None) or [])
        bound = self.bound_task if self.bound_task is not None else getattr(tasks[0], "name", None) if tasks else None
        for task in tasks:
            if getattr(task, "name", None) != bound:
                continue
            head = resolve_weight_head(task, str(bound), [str(getattr(t, "name", "")) for t in tasks])
            task_n_classes = getattr(task, "n_classes", self.n_classes)
            if int(task_n_classes) != self.n_classes:
                raise ValueError(
                    f"{type(self).__name__}: tracker n_classes={self.n_classes} but task {bound!r} has "
                    f"n_classes={task_n_classes}."
                )
            self._weight_head = head
            self._weight_task_name = str(bound)
            predict = getattr(task, "predicted_weight", None)
            if callable(predict):
                self._predict_fn = predict
            self._predict_all_fn = head.predicted_weight_all
            self._variance_all_fn = head.predicted_weight_variance_all
            label_rows = head.label_shift_rows()
            if label_rows is not None:
                if label_rows.dim() != 2 or label_rows.shape[1] != self.n_classes:
                    raise ValueError(
                        f"{type(self).__name__}: label_shift_rows must be (S,{self.n_classes}), "
                        f"got {tuple(label_rows.shape)}."
                    )
                self._resize_sources(label_rows.shape[0])
            mdn_params = getattr(task, "mdn_realized_params", None)
            if callable(mdn_params):
                self._mdn_params_fn = mdn_params
            lambda_event = getattr(task, "lambda_event", None)
            if callable(lambda_event):
                self._lambda_fn = lambda_event
            return None

        raise ValueError(
            f"{type(self).__name__}: bound task {bound!r} is not on this model "
            f"(tasks: {sorted(str(getattr(t, 'name', '')) for t in tasks)}). A silently unbound tracker "
            "would have no weight-head readout to monitor."
        )

    def _source_class_scale(self, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Per-event ``Z_{s,y}``, or one when the head has no label-shift scale."""
        if self._weight_head is None:
            return torch.ones_like(target, dtype=torch.float64)

        label_rows = self._weight_head.label_shift_rows()
        if label_rows is None:
            return torch.ones_like(target, dtype=torch.float64)
        rows = select_source_rows(
            label_rows.to(device=target.device, dtype=torch.float64),
            source,
            quantity=f"weight_task={self._weight_task_name!r} label-shift scale",
            batch_size=target.numel(),
        )
        scale = rows.gather(1, target.view(-1, 1)).squeeze(1)
        valid_rows = self._weight_head.label_shift_valid_rows()
        if valid_rows is not None:
            selected_valid = select_source_rows(
                valid_rows.to(device=target.device),
                source,
                quantity=f"weight_task={self._weight_task_name!r} label-shift validity",
                batch_size=target.numel(),
            )
            realized_valid = selected_valid.gather(1, target.view(-1, 1)).squeeze(1)
            if not bool(realized_valid.all()):
                bad = torch.nonzero(~realized_valid, as_tuple=False).reshape(-1).tolist()
                raise ValueError(
                    f"weight_task={self._weight_task_name!r} label-shift scale is undefined for "
                    f"realized event indices {bad[:10]}."
                )
        if not bool(torch.isfinite(scale).all()) or bool((scale <= 0.0).any()):
            raise ValueError("PredictedWeightTrackerTask: selected label-shift scales must be finite and positive.")
        return scale

    @staticmethod
    def _index_add(state: torch.Tensor, index: torch.Tensor, value: torch.Tensor) -> None:
        state.view(-1).index_add_(0, index, value)

    def update(self, logits: torch.Tensor, view: Any) -> None:
        raw = logits.detach()
        y_full = view.y.detach().long().view(-1)
        target_full = view.w.detach().to(torch.float64).view(-1)
        source_raw = getattr(view, "source_name_indices", None)
        source_full = (
            torch.zeros_like(y_full)
            if source_raw is None
            else source_raw.detach().long().view(-1).to(device=y_full.device)
        )
        if not (raw.shape[0] == y_full.numel() == target_full.numel() == source_full.numel()):
            raise ValueError(f"{type(self).__name__}: logits, y, w, and source indices must share batch size.")

        valid = (y_full >= 0) & (y_full < self.n_classes) & torch.isfinite(target_full)
        if not bool(valid.any()):
            return None

        max_source = int(source_full[valid].max().item())
        min_source = int(source_full[valid].min().item())
        if min_source < 0:
            raise ValueError(f"{type(self).__name__}: source_name_indices must be non-negative.")
        if max_source >= self.n_sources:
            # Growing here would desynchronize the fixed-shape DDP states across ranks
            # (only the rank that saw the index would resize before the all-reduce).
            raise ValueError(
                f"{type(self).__name__}: source index {max_source} outside the bound source axis "
                f"[0, {self.n_sources}); every source name must be registered via bind_source_names "
                "before the first update."
            )

        # Head readouts gather by label and index per-source tables; the rows the
        # neutralization touches are exactly the ones the `valid` mask drops below.
        # Anchor to a VALID row's (source, class) pair -- a fixed (0, 0) could hit a
        # masked-invalid Z cell and crash the readout on rows we are about to drop.
        anchor = int(valid.nonzero(as_tuple=False)[0].item())
        proxy_view = _SanitizedRowView(
            view,
            y=torch.where(valid, y_full, y_full[anchor]),
            source_name_indices=torch.where(valid, source_full, source_full[anchor]),
        )

        if self._predict_fn is not None:
            pred_full = self._predict_fn(raw, proxy_view)
            if pred_full.dim() != 1 or pred_full.shape[0] != raw.shape[0]:
                raise ValueError(
                    f"{type(self).__name__}: predicted_weight must return {(raw.shape[0],)}, "
                    f"got {tuple(pred_full.shape)}."
                )
            pred_all = None
        elif self._predict_all_fn is not None:
            pred_all = self._predict_all_fn(raw, proxy_view.source_name_indices)
            pred_full = None
        else:
            # bind_model resolves both readouts or raises; slicing raw head logits
            # as if they were per-class means would be silently wrong for the MDN.
            raise RuntimeError(f"{type(self).__name__}: update() called before bind_model resolved a weight head.")
        if pred_all is not None and (pred_all.dim() != 2 or pred_all.shape != (raw.shape[0], self.n_classes)):
            raise ValueError(
                f"{type(self).__name__}: predicted_weight_all must return {(raw.shape[0], self.n_classes)}, "
                f"got {tuple(pred_all.shape)}."
            )

        device = self._count.device
        y = y_full[valid].to(device)
        source = source_full[valid].to(device)
        target = target_full[valid].to(device)
        if pred_full is not None:
            pred = pred_full[valid].to(device=device, dtype=torch.float64)
        else:
            if pred_all is None:  # pragma: no cover - the branches above set one readout
                raise RuntimeError(f"{type(self).__name__}: no prediction readout was selected.")
            pred = (
                pred_all.gather(1, y_full.clamp(0, self.n_classes - 1).view(-1, 1))
                .squeeze(1)[valid]
                .to(device=device, dtype=torch.float64)
            )
        finite = torch.isfinite(pred)
        if not bool(finite.all()):
            y, source, target, pred = y[finite], source[finite], target[finite], pred[finite]
            if y.numel() == 0:
                return None

        scale = self._source_class_scale(source, y)
        pred_std = pred / scale
        target_std = target / scale
        diff = pred - target
        res_std = pred_std - target_std
        cell = source * self.n_classes + y
        ones = torch.ones_like(pred)

        for state, value in (
            (self._count, ones),
            (self._sum_pred, pred),
            (self._sum_pred2, pred.square()),
            (self._sum_target, target),
            (self._sum_diff, diff),
            (self._sum_diff2, diff.square()),
            (self._sum_pred_std, pred_std),
            (self._sum_pred_std2, pred_std.square()),
            (self._sum_target_std, target_std),
            (self._sum_target_std2, target_std.square()),
            (self._sum_res_std2, res_std.square()),
        ):
            self._index_add(state, cell, value)

        lo, hi = self.bin_range
        width = (hi - lo) / self.n_bins
        pred_bin = torch.floor((pred_std - lo) / width).long().clamp_(0, self.n_bins - 1)
        pred_bin_cell = cell * self.n_bins + pred_bin
        for state, value in (
            (self._bin_count, ones),
            (self._bin_sum_pred_std, pred_std),
            (self._bin_sum_target_std, target_std),
            (self._bin_sum_target_std2, target_std.square()),
        ):
            self._index_add(state, pred_bin_cell, value)

        if self._variance_all_fn is not None:
            try:
                variance_all = self._variance_all_fn(raw, proxy_view.source_name_indices)
            except UndefinedSourceRowError as error:
                # all-class readouts reject an incomplete source row, but head-only
                # monitoring stays valid for realized cells, so omit just this aggregate
                variance_all = None
                if not self._variance_validity_warned:
                    logger.warning(
                        f"{type(self).__name__}: modeled variance omitted for an incomplete source row ({error})."
                    )
                    self._variance_validity_warned = True
            if variance_all is not None:
                if variance_all.shape != (raw.shape[0], self.n_classes):
                    raise ValueError(
                        f"{type(self).__name__}: predicted_weight_variance_all must return "
                        f"{(raw.shape[0], self.n_classes)}, got {tuple(variance_all.shape)}."
                    )
                modeled = (
                    variance_all.gather(1, y_full.clamp(0, self.n_classes - 1).view(-1, 1))
                    .squeeze(1)[valid]
                    .to(device=device, dtype=torch.float64)
                )
                modeled = modeled[finite]
                modeled_valid = torch.isfinite(modeled) & (modeled >= 0.0)
                if bool(modeled_valid.any()):
                    self._index_add(self._sum_modeled_variance, cell[modeled_valid], modeled[modeled_valid])
                    self._index_add(
                        self._modeled_variance_count,
                        cell[modeled_valid],
                        torch.ones_like(modeled[modeled_valid]),
                    )

        # MDN-only diagnostics remain fixed-memory: PIT histograms, a true-t
        # histogram, and the sum of predictive densities on a fixed grid. They use
        # the same per-event [valid][finite] selection as the mean/closure sums --
        # dropping a whole batch for one bad event would bias PIT toward clean
        # batches and can silently empty the diagnostics entirely.
        if self._mdn_params_fn is not None:
            params = self._mdn_params_fn(raw, proxy_view)
            if params is not None:
                a, mu, sigma = (p.to(device=device, dtype=torch.float64)[valid][finite] for p in params)
                pi = torch.softmax(a, dim=-1)
                lam = (
                    self._lambda_fn(proxy_view).detach().to(device=device, dtype=torch.float64)[valid][finite]
                    if self._lambda_fn is not None
                    else torch.ones_like(target)
                )
                t = torch.asinh(target / lam)
                pit = (
                    (pi * 0.5 * (1.0 + torch.erf((t.unsqueeze(-1) - mu) / (sigma * np.sqrt(2.0)))))
                    .sum(-1)
                    .clamp_(0.0, 1.0)
                )
                pit_bin = torch.floor(pit * self.n_pit_bins).long().clamp_(0, self.n_pit_bins - 1)
                self._index_add(self._pit_hist, cell * self.n_pit_bins + pit_bin, ones)
                self._index_add(self._mdn_count, cell, ones)

                t_lo, t_hi = self.density_range
                t_width = (t_hi - t_lo) / self.n_density_bins
                t_bin = torch.floor((t - t_lo) / t_width).long().clamp_(0, self.n_density_bins - 1)
                self._index_add(self._mdn_target_t_hist, cell * self.n_density_bins + t_bin, ones)

                grid = torch.linspace(
                    t_lo + 0.5 * t_width,
                    t_hi - 0.5 * t_width,
                    self.n_density_bins,
                    dtype=torch.float64,
                    device=device,
                )
                z = (grid.view(1, 1, -1) - mu.unsqueeze(-1)) / sigma.unsqueeze(-1)
                density = (
                    pi.unsqueeze(-1) * torch.exp(-0.5 * z.square()) / (sigma.unsqueeze(-1) * np.sqrt(2.0 * np.pi))
                ).sum(1)
                density_cell = cell.unsqueeze(-1) * self.n_density_bins + torch.arange(
                    self.n_density_bins, device=device
                )
                self._index_add(self._mdn_predicted_density, density_cell.reshape(-1), density.reshape(-1))

    def compute(self) -> dict[str, torch.Tensor]:
        if float(self._count.sum().item()) == 0.0:
            return {}

        out: dict[str, torch.Tensor] = {}
        self._plot_cache = {}
        eps = 1.0e-18
        index_to_name = {index: name for name, index in self.class_labels.items()}
        bin_edges = np.linspace(self.bin_range[0], self.bin_range[1], self.n_bins + 1)
        pit_edges = np.linspace(0.0, 1.0, self.n_pit_bins + 1)
        density_edges = np.linspace(self.density_range[0], self.density_range[1], self.n_density_bins + 1)

        for source_index in range(self.n_sources):
            source_count = self._count[source_index]
            n_source = source_count.sum()
            if float(n_source.item()) <= 0.0:
                continue
            label = self._key_for(source_index)
            prefix = f"{label}_"

            sum_pred = self._sum_pred[source_index].sum()
            sum_pred2 = self._sum_pred2[source_index].sum()
            sum_target = self._sum_target[source_index].sum()
            out[f"{prefix}pred_mean"] = (sum_pred / n_source).to(torch.float32)
            source_pred_var = ((sum_pred2 - sum_pred.square() / n_source) / (n_source - 1.0).clamp_min(1.0)).clamp_min(
                0.0
            )
            out[f"{prefix}pred_std"] = source_pred_var.sqrt().to(torch.float32)
            out[f"{prefix}target_mean"] = (sum_target / n_source).to(torch.float32)

            max_gap: list[torch.Tensor] = []
            max_std_gap: list[torch.Tensor] = []
            max_relative_gap: list[torch.Tensor] = []
            max_abs_pull: list[torch.Tensor] = []
            max_modeled_variance: list[torch.Tensor] = []
            plot_classes: dict[str, dict[str, Any]] = {}
            mdn_classes: dict[str, dict[str, Any]] = {}

            for class_index in range(self.n_classes):
                n = source_count[class_index]
                if float(n.item()) <= 0.0:
                    continue
                name = index_to_name.get(class_index, f"class_{class_index}")
                pred_mean = self._sum_pred[source_index, class_index] / n
                target_mean = self._sum_target[source_index, class_index] / n
                gap = (pred_mean - target_mean).abs()
                max_gap.append(gap)
                out[f"{prefix}mean_pred_{name}"] = pred_mean.to(torch.float32)
                out[f"{prefix}mean_target_{name}"] = target_mean.to(torch.float32)
                out[f"{prefix}closure_gap_{name}"] = gap.to(torch.float32)

                pred_std_mean = self._sum_pred_std[source_index, class_index] / n
                target_std_mean = self._sum_target_std[source_index, class_index] / n
                std_gap = (pred_std_mean - target_std_mean).abs()
                max_std_gap.append(std_gap)

                spread = (
                    (self._sum_pred_std2[source_index, class_index] / n - pred_std_mean.square()).clamp_min(0.0).sqrt()
                )
                ss_tot = (
                    self._sum_target_std2[source_index, class_index]
                    - self._sum_target_std[source_index, class_index].square() / n
                ).clamp_min(0.0)
                r2 = (1.0 - self._sum_res_std2[source_index, class_index] / ss_tot.clamp_min(eps)).clamp(
                    min=-1.0e6, max=1.0
                )
                out[f"{prefix}pred_spread_{name}"] = spread.to(torch.float32)
                out[f"{prefix}r2_{name}"] = r2.to(torch.float32)

                diff_mean = self._sum_diff[source_index, class_index] / n
                diff_ss = (
                    self._sum_diff2[source_index, class_index] - self._sum_diff[source_index, class_index].square() / n
                ).clamp_min(0.0)
                diff_variance = diff_ss / (n - 1.0).clamp_min(1.0)
                paired_se = (diff_variance / n).clamp_min(0.0).sqrt()
                if float(paired_se.item()) > 0.0:
                    pull = (diff_mean / paired_se).clamp(min=-1.0e6, max=1.0e6)
                elif float(diff_mean.item()) == 0.0:
                    pull = torch.zeros_like(diff_mean)
                else:
                    pull = torch.sign(diff_mean) * 1.0e6
                out[f"{prefix}closure_pull_{name}"] = pull.to(torch.float32)
                max_abs_pull.append(pull.abs())

                ratio: torch.Tensor | None = None
                rel_se: torch.Tensor | None = None
                unreliable = True
                if float(target_mean.abs().item()) > torch.finfo(torch.float64).eps:
                    ratio = pred_mean / target_mean
                    rel_se = paired_se / target_mean.abs()
                    relative_gap = (ratio - 1.0).abs()
                    out[f"{prefix}closure_{name}"] = ratio.to(torch.float32)
                    out[f"{prefix}relative_closure_gap_{name}"] = relative_gap.to(torch.float32)
                    max_relative_gap.append(relative_gap)
                    unreliable = bool(target_mean.abs() < 2.0 * paired_se)

                variance_count = self._modeled_variance_count[source_index, class_index]
                modeled_variance: torch.Tensor | None = None
                if float(variance_count.item()) > 0.0:
                    modeled_variance = self._sum_modeled_variance[source_index, class_index] / variance_count
                    out[f"{prefix}modeled_variance_{name}"] = modeled_variance.to(torch.float32)
                    # Compatibility with the deleted beta-NLL tracker's public key.
                    out[f"{prefix}sigma2_{name}"] = modeled_variance.to(torch.float32)
                    max_modeled_variance.append(modeled_variance)

                bin_count = self._bin_count[source_index, class_index]
                safe_bin_count = bin_count.clamp_min(1.0)
                mean_pred_bin = self._bin_sum_pred_std[source_index, class_index] / safe_bin_count
                mean_target_bin = self._bin_sum_target_std[source_index, class_index] / safe_bin_count
                target_bin_ss = (
                    self._bin_sum_target_std2[source_index, class_index]
                    - self._bin_sum_target_std[source_index, class_index].square() / safe_bin_count
                ).clamp_min(0.0)
                target_se_bin = (target_bin_ss / (bin_count - 1.0).clamp_min(1.0) / safe_bin_count).sqrt()

                if self.plot_enabled:
                    plot_classes[name] = {
                        "pred_hist": bin_count.detach().cpu().numpy(),
                        "mean_pred_bin": mean_pred_bin.detach().cpu().numpy(),
                        "mean_target_bin": mean_target_bin.detach().cpu().numpy(),
                        "target_se_bin": target_se_bin.detach().cpu().numpy(),
                        "ratio": None if ratio is None else float(ratio.item()),
                        "rel_se": None if rel_se is None else float(rel_se.item()),
                        "pull": float(pull.item()),
                        "unreliable": unreliable,
                        "pred_spread": float(spread.item()),
                        "r2": float(r2.item()),
                        "modeled_variance": (None if modeled_variance is None else float(modeled_variance.item())),
                    }

                mdn_count = self._mdn_count[source_index, class_index]
                if float(mdn_count.item()) > 0.0:
                    pit_hist = self._pit_hist[source_index, class_index]
                    expected = mdn_count / self.n_pit_bins
                    pit_chi2 = (((pit_hist - expected).square() / expected.clamp_min(eps)).sum()) / max(
                        1, self.n_pit_bins - 1
                    )
                    out[f"{prefix}pit_chi2_{name}"] = pit_chi2.to(torch.float32)
                    mdn_classes[name] = {
                        "count": float(mdn_count.item()),
                        "pit_hist": pit_hist.detach().cpu().numpy(),
                        "pit_chi2": float(pit_chi2.item()),
                        "target_t_hist": self._mdn_target_t_hist[source_index, class_index].detach().cpu().numpy(),
                        "predicted_density": self._mdn_predicted_density[source_index, class_index]
                        .detach()
                        .cpu()
                        .numpy(),
                    }

            if max_gap:
                out[f"{prefix}max_closure_gap"] = torch.stack(max_gap).max().to(torch.float32)
            if max_std_gap:
                out[f"{prefix}max_std_closure_gap"] = torch.stack(max_std_gap).max().to(torch.float32)
            if max_relative_gap:
                out[f"{prefix}max_relative_closure_gap"] = torch.stack(max_relative_gap).max().to(torch.float32)
            if max_abs_pull:
                worst_pull = torch.stack(max_abs_pull).max().to(torch.float32)
                out[f"{prefix}max_abs_closure_pull"] = worst_pull
                out[f"{prefix}max_abs_pull"] = worst_pull
            if max_modeled_variance:
                out[f"{prefix}max_modeled_variance"] = torch.stack(max_modeled_variance).max().to(torch.float32)

            ss_res_global = self._sum_res_std2[source_index].sum()
            sum_target_std = self._sum_target_std[source_index].sum()
            ss_tot_global = (self._sum_target_std2[source_index].sum() - sum_target_std.square() / n_source).clamp_min(
                0.0
            )
            out[f"{prefix}r2_global"] = (
                (1.0 - ss_res_global / ss_tot_global.clamp_min(eps)).clamp(min=-1.0e6, max=1.0).to(torch.float32)
            )

            if mdn_classes:
                pit_values = [out[f"{prefix}pit_chi2_{name}"] for name in mdn_classes]
                out[f"{prefix}max_pit_chi2"] = torch.stack(pit_values).max()
            if self.plot_enabled and plot_classes:
                self._plot_cache[label] = {
                    "classes": plot_classes,
                    "bin_edges": bin_edges,
                    "mdn_classes": mdn_classes,
                    "pit_edges": pit_edges,
                    "density_edges": density_edges,
                }

        return out

    def reset(self) -> None:
        super().reset()
        self._plot_cache = {}

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled or not self._plot_cache:
            return None

        for label, cache in self._plot_cache.items():
            source_postfix = f"{label}_{postfix}" if postfix else label

            plot_binned_predicted_weight(
                cache["classes"],
                cache["bin_edges"],
                save_dir,
                source_postfix,
            )

            plot_weight_head_closure_summary_stats(
                cache["classes"],
                save_dir,
                source_postfix,
            )

            if cache["mdn_classes"]:
                plot_mdn_binned_diagnostics(
                    cache["mdn_classes"],
                    cache["pit_edges"],
                    cache["density_edges"],
                    save_dir,
                    source_postfix,
                )


class _ComposedPosteriorMixin(TrackerTask):
    """The `InferenceWrapper` composition, shared by the two composed trackers.

    Per batch: strip the classifier's per-(source, class) class-weight bias (`- log c_ks`),
    multiply in the weight head's conditional means (floored at `composition_eps * f_sk`,
    the head's own floor scale) and softmax. The result is the physical posterior `pi(k|x) ~ E[w|x,k] q(k|x)` - the
    same arithmetic the exported graph runs.
    """

    def _setup_composition(self, weight_task: str, composition_eps: float) -> None:
        self.weight_task_name = str(weight_task)
        self.composition_eps = float(composition_eps)
        # finite AND positive: `nan <= 0.0` is False, so a plain sign check
        # would accept nan/inf and produce NaN posteriors downstream
        if not math.isfinite(self.composition_eps) or self.composition_eps <= 0.0:
            raise ValueError(f"{type(self).__name__}: composition_eps must be finite and > 0, got {composition_eps}.")

        # composition-floor engagement counters (gathered across ranks)
        self._floored: torch.Tensor
        self._floored_total: torch.Tensor
        self.add_state("_floored", default=torch.zeros(()), dist_reduce_fx="sum")
        self.add_state("_floored_total", default=torch.zeros(()), dist_reduce_fx="sum")

        # set by bind_model
        self._log_c: torch.Tensor | None = None
        self._weight_mean_fn: Any = None
        self._weight_head: Any = None

    def bind_model(self, model: Any) -> None:
        """Cache the classifier's per-source class weights and the weight task's readouts."""
        tasks = {getattr(t, "name", None): t for t in getattr(model, "tasks", None) or []}

        cls_name = self.bound_task if self.bound_task is not None else "classification"
        cls_task = tasks.get(cls_name)
        if cls_task is None:
            # Deferring this to the first batch would surface as a bare KeyError in
            # `_composed_probs`; `needs_all_logits` trackers bypass the trainer's
            # bound-task validation, so the binding is the only checkpoint.
            raise ValueError(
                f"{type(self).__name__}: classifier task {cls_name!r} is not on this model "
                f"(tasks: {sorted(k for k in tasks if k)})."
            )

        weight_task = resolve_weight_head(
            tasks.get(self.weight_task_name), self.weight_task_name, [k for k in tasks if k]
        )

        # Mirror the InferenceWrapper's layout guard: a binary ClassificationTask
        # emits ONE logit, which would broadcast across the K weight means and
        # cancel in the softmax -- a silently weight-only "composed" posterior.
        weight_n = getattr(weight_task, "n_classes", None)
        cls_n = getattr(cls_task, "n_classes", None)
        if weight_n is not None and cls_n is not None and int(cls_n) != int(weight_n):
            raise ValueError(
                f"{type(self).__name__}: classifier task {cls_name!r} declares n_classes={cls_n}, "
                f"but weight_task={self.weight_task_name!r} has K={weight_n}."
            )
        cls_output_dim = getattr(cls_task, "output_dim", None)
        if weight_n is not None and cls_output_dim is not None and int(cls_output_dim) != int(weight_n):
            raise ValueError(
                f"{type(self).__name__}: composed posterior requires K={weight_n} classifier logits, but "
                f"task {cls_name!r} emits {cls_output_dim}. A binary ClassificationTask emits one logit and "
                "cannot be combined elementwise with a two-class weight head."
            )

        self._log_c = None
        pscw = getattr(cls_task, "per_source_class_weight", None)
        if pscw is not None:
            # Mirror the wrapper: log() of a zero/negative/non-finite class weight
            # would silently poison every composed posterior with -inf/NaN.
            if pscw.ndim != 2 or (weight_n is not None and pscw.shape[1] != int(weight_n)):
                expected = "K" if weight_n is None else str(int(weight_n))
                raise ValueError(
                    f"{type(self).__name__}: classifier per_source_class_weight must have shape "
                    f"(S, {expected}), got {tuple(pscw.shape)}."
                )
            if not bool(torch.isfinite(pscw).all()) or not bool((pscw > 0.0).all()):
                raise ValueError(
                    f"{type(self).__name__}: classifier per_source_class_weight values used by "
                    "composition must be finite and > 0."
                )
            self._log_c = torch.log(pscw.detach().clone().to(torch.float32))

        reasons = detect_weighted_classifier(cls_task)
        if reasons:
            logger.warning(
                f"{type(self).__name__}: classifier task {cls_name!r} is incompatible with the "
                f"composed-posterior estimand ({', '.join(reasons)})."
            )

        self._weight_head = weight_task
        self._weight_mean_fn = weight_task.predicted_weight_all

        return None

    def _composed_probs(self, per_task_logits: dict[str, torch.Tensor], view: Any) -> torch.Tensor:
        """The composed physical posterior for one batch, updating the floor counters."""
        if self._weight_mean_fn is None:
            raise RuntimeError(f"{type(self).__name__}: bind_model was never called.")

        cls_name = self.bound_task if self.bound_task is not None else "classification"
        z = per_task_logits[cls_name].detach().float()
        w_logits = per_task_logits[self.weight_task_name].detach()

        src = view.source_name_indices.detach().long().view(-1).to(z.device)
        if src.numel() != z.shape[0]:
            raise ValueError(
                f"{type(self).__name__}: source indices must have batch size {z.shape[0]}, got {src.numel()}."
            )
        w_bar = self._weight_mean_fn(w_logits, src)  # (B, K) physical means
        if z.shape != w_bar.shape:
            # backstop for duck-typed tasks the bind-time output_dim guard can't see;
            # a (B, 1) z would broadcast across the K means and cancel in the softmax
            raise ValueError(
                f"{type(self).__name__}: classifier logits {tuple(z.shape)} and predicted means "
                f"{tuple(w_bar.shape)} must agree elementwise for the composition."
            )
        if self._log_c is None:
            log_c = torch.zeros_like(z)
        else:
            if src.numel() and (int(src.min().item()) < 0 or int(src.max().item()) >= self._log_c.shape[0]):
                raise ValueError(
                    f"{type(self).__name__}: source_name_indices outside classifier class-weight rows "
                    f"[0, {self._log_c.shape[0]})."
                )
            log_c = self._log_c.to(device=z.device, dtype=z.dtype)[src]
            if log_c.shape != z.shape:
                raise ValueError(
                    f"{type(self).__name__}: classifier class-weight rows {tuple(log_c.shape)} and logits "
                    f"{tuple(z.shape)} must agree elementwise for the composition."
                )
        if self._weight_head is None:  # pragma: no cover - bind_model sets both together
            raise RuntimeError(f"{type(self).__name__}: weight head was not bound.")
        floor = self.composition_eps * resolve_floor_for(
            self._weight_head,
            self.weight_task_name,
            src,
            batch_size=z.shape[0],
        ).to(device=z.device, dtype=w_bar.dtype)

        self._floored = self._floored + (w_bar < floor).sum().float().to(self._floored.device)
        self._floored_total = self._floored_total + float(w_bar.numel())

        return torch.softmax(compose_posterior_logits(z, log_c, w_bar, floor), dim=-1)

    def _floored_fraction(self) -> torch.Tensor:
        return (self._floored / self._floored_total.clamp_min(1.0)).detach().cpu()

    def _batch_probs(self, logits: torch.Tensor | dict[str, torch.Tensor], view: Any) -> torch.Tensor:
        """The significance parents' probability hook, overridden to compose.

        The parents type this as a tensor, but the trainer hands `needs_all_logits`
        trackers the whole per-task mapping, which is what the composition needs.
        """
        if not isinstance(logits, dict):
            raise TypeError(
                f"{type(self).__name__}: the composed posterior needs every task's logits, got "
                f"{type(logits).__name__}. Set `needs_all_logits = True` on this tracker."
            )
        return self._composed_probs(logits, view)

    def _with_floored_fraction(self, out: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if out:
            out["floored_fraction"] = self._floored_fraction()
        return out


@register_tracker
class ComposedSignificanceTrackerTask(_ComposedPosteriorMixin, SignificanceTrackerTask):
    """Binned Asimov `Z` of the composed posterior.

    Plots per-bin `Z` across the discriminant plus the integrated total, per signal group.
    Because the score is the composed posterior rather than the raw classifier output, this
    ranks checkpoints by what actually deploys.

    Memory note: like its plain parent, this tracker retains per-event `(B, K)`
    probability chunks until compute (quantile binning needs the full score sample),
    so it is O(N*K) -- unlike the fixed-shape weight-head/PIT trackers.

    Also logs `floored_fraction`, the share of (event, class) cells whose predicted mean
    hit the floor. Rising means the mixture predicts negative or tiny means where it
    should not.

    YAML
    ----
    ```yaml
    trackers:
      significance:
        kind: composed_significance
        task: classification          # the q(k|x) head
        weight_task: weight_reg       # the MDN head
        composition_eps: 1.0e-4
        classes: *classes
        signal_groups: {...}          # as for `Significance`
        n_bins: 50
        plot: true
    ```
    """

    kind = "composed_significance"
    needs_all_logits = True

    def __init__(
        self,
        signal_groups: Mapping[str, Mapping[str, list[str]]],
        weight_task: str = "weight_reg",
        composition_eps: float = 1.0e-4,
        classes: Mapping[str, int] | list[str] | None = None,
        n_classes: int | None = None,
        name: str = "composed_significance",
        plot: bool = False,
        n_bins: int = 50,
        weight_scale: float = 1.0,
        neff_threshold: float | None = None,
        sb_threshold: float | None = None,
    ) -> None:
        super().__init__(
            signal_groups=signal_groups,
            classes=classes,
            n_classes=n_classes,
            name=name,
            plot=plot,
            n_bins=n_bins,
            weight_scale=weight_scale,
            neff_threshold=neff_threshold,
            sb_threshold=sb_threshold,
        )
        self._setup_composition(weight_task, composition_eps)

        # with one signal group the headline Z keeps the bare monitorable key
        # (`val_metrics/<name>`) even though `floored_fraction` is logged alongside
        if len(self.signal_groups) == 1:
            self.primary_metric = f"integrated_{next(iter(self.signal_groups))}"

    def compute(self) -> dict[str, torch.Tensor]:
        return self._with_floored_fraction(SignificanceTrackerTask.compute(self))


@register_tracker
class PerSourceComposedSignificanceTrackerTask(_ComposedPosteriorMixin, PerSourceSignificanceTrackerTask):
    """Composed Asimov `Z`, one number and one plot per source name.

    YAML
    ----
    ```yaml
    trackers:
      per_source_significance:
        kind: per_source_composed_significance
        task: classification
        weight_task: weight_reg
        classes: *classes
        signal_groups: {...}
        plot: true
    ```
    """

    kind = "per_source_composed_significance"
    needs_all_logits = True

    def __init__(
        self,
        signal_groups: Mapping[str, Mapping[str, list[str]]],
        weight_task: str = "weight_reg",
        composition_eps: float = 1.0e-4,
        classes: Mapping[str, int] | list[str] | None = None,
        n_classes: int | None = None,
        name: str = "per_source_composed_significance",
        plot: bool = False,
        n_bins: int = 50,
        weight_scale: float = 1.0,
        neff_threshold: float | None = None,
        sb_threshold: float | None = None,
    ) -> None:
        super().__init__(
            signal_groups=signal_groups,
            classes=classes,
            n_classes=n_classes,
            name=name,
            plot=plot,
            n_bins=n_bins,
            weight_scale=weight_scale,
            neff_threshold=neff_threshold,
            sb_threshold=sb_threshold,
        )
        self._setup_composition(weight_task, composition_eps)

    def compute(self) -> dict[str, torch.Tensor]:
        return self._with_floored_fraction(PerSourceSignificanceTrackerTask.compute(self))
