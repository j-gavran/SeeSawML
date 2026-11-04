import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from seesawml.models.tasks.weight_head import WeightHead, WeightRegressionManager
from seesawml.monitoring.tracker_tasks import _batch_weights, _parse_signal_groups, _resolve_optional_class_labels
from seesawml.monitoring.trackers import TrackerTask
from seesawml.monitoring.weight_regression_plotting import (
    plot_log_ratio_linearity,
    plot_log_ratio_residuals,
    plot_log_ratio_reweighting,
    plot_weight_pull,
    plot_weight_yield,
)
from seesawml.registry import register_tracker
from seesawml.utils.constants import LAYOUT_KEYS, METADATA_MODALITY


class _LogRatioTracker(TrackerTask):
    """Shared setup of the two tests of the log-ratio score `D = log p_S(x) / p_B(x)`.

    Per signal group the score is the log-odds `L = log sum_S pi_k - log sum_B pi_k` of the posterior. The
    classifier corrected by the weight head (`remove_priors`) holds the class yields, so `L = D + c` with
    `c = log Y_S / Y_B`. The histograms are filled on the device, per source, with an underflow and an
    overflow bin, so no event is kept.
    """

    supports_remove_priors = True

    # the kinds that read only the classifier corrected by the weight head
    requires_remove_priors = True

    def __init__(
        self,
        signal_groups: Mapping[str, Mapping[str, list[str]]],
        name: str,
        classes: Mapping[str, int] | list[str] | None = None,
        n_classes: int | None = None,
        plot: bool = False,
        log_odds_bins: int = 80,
        log_odds_range: Sequence[float] = (-30.0, 10.0),
    ) -> None:
        super().__init__(name=name, plot=plot)

        self.class_labels = _resolve_optional_class_labels(classes, n_classes)
        self.signal_groups = _parse_signal_groups(type(self).__name__, signal_groups, self.class_labels)
        self.group_names = list(self.signal_groups)

        self.log_odds_bins = int(log_odds_bins)
        self.log_odds_low = float(log_odds_range[0])
        self.log_odds_high = float(log_odds_range[1])
        if self.log_odds_bins < 1 or not self.log_odds_low < self.log_odds_high:
            raise ValueError(
                f"{type(self).__name__}: log_odds_bins is {self.log_odds_bins} and log_odds_range is "
                f"{list(log_odds_range)}, give at least one bin and a range with low < high."
            )

        self.n_sources = 0

    def bind_source_names(self, mapping: dict[int, str | list[str]]) -> None:
        """Map the source indices to names and size the histograms for every source."""
        super().bind_source_names(mapping)

        if self.requires_remove_priors and not self.remove_priors:
            raise ValueError(
                f"{self.task_name}: {type(self).__name__} tests the classifier corrected by the weight head, "
                "set `remove_priors: true` on it."
            )

        self.n_sources = max(mapping) + 1 if mapping else 1
        self._add_histograms()

    def _add_histograms(self) -> None:
        """Register the histogram states, sized by `self.n_sources`."""
        raise NotImplementedError

    def _check_bound(self) -> None:
        if self.n_sources == 0:
            raise RuntimeError(f"{self.task_name}: bind_source_names was never called, the histograms have no size.")

    def _group_log_odds(self, logits: torch.Tensor, group: str) -> torch.Tensor:
        """The log-odds `L` of the group per event, `(B,)` float64."""
        log_probs = torch.log_softmax(logits.detach().double(), dim=-1)
        signal = self.signal_groups[group]["signal"]
        background = self.signal_groups[group]["background"]

        return torch.logsumexp(log_probs[:, signal], dim=-1) - torch.logsumexp(log_probs[:, background], dim=-1)

    def _group_sides(self, target: torch.Tensor, group: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Whether each event is on the signal side, and whether it is in the group at all."""
        signal = torch.tensor(self.signal_groups[group]["signal"], device=target.device)
        background = torch.tensor(self.signal_groups[group]["background"], device=target.device)

        is_signal = torch.isin(target, signal)
        return is_signal, is_signal | torch.isin(target, background)

    def _log_odds_bin(self, log_odds: torch.Tensor) -> torch.Tensor:
        """The bin of each `L`: 0 is the underflow, `log_odds_bins + 1` the overflow."""
        return _bin_index(log_odds, self.log_odds_low, self.log_odds_high, self.log_odds_bins)

    def _log_odds_centres(self) -> np.ndarray:
        width = (self.log_odds_high - self.log_odds_low) / self.log_odds_bins
        return self.log_odds_low + width * (np.arange(self.log_odds_bins) + 0.5)


def _bin_index(values: torch.Tensor, low: float, high: float, bins: int) -> torch.Tensor:
    """Equal-width bin of each value, 0 is the underflow and `bins + 1` the overflow, `(N,)` long."""
    index = torch.floor((values - low) / (high - low) * bins).long() + 1
    return index.clamp(0, bins + 1)


def _signal_over_background_totals(totals: np.ndarray) -> float | None:
    """`log(Y_S / Y_B)` from the summed weights of the two sides, `None` when a side is not positive."""
    if totals[0] <= 0.0 or totals[1] <= 0.0:
        return None

    return math.log(totals[0] / totals[1])


@register_tracker
class LogRatioLinearityTrackerTask(_LogRatioTracker):
    """Has the classifier learned the physical likelihood ratio?

    If `D = log p_S / p_B` is right, `log(S_b / B_b)` of the physical MC weights in bins of `D` is the
    straight line `D_b + c` with slope one, and the residuals to it show no trend. The tracker logs
    `linearity_chi2ndf_<group>_<source>`, the chi2 per bin of the residuals to that line, and plots the
    line and the residuals.

    `D_b` is `log` of the background-weighted mean of `e^D` in the bin, which is where a right `D` puts
    `log(S_b / B_b) - c` for a bin of any width. For a narrow bin it is the bin centre. So neighbouring
    bins can add up where the classes hardly overlap, until both sides have `neff_threshold` effective
    events.

    Without `remove_priors` the tracker reads the classifier alone and fits the shift its class priors add
    to `L`. It is a line with slope one only for a classifier that learned `D` up to that shift. An
    unweighted classifier learns the ratio of the event counts instead.

    `weighted: false` tests an unweighted classifier on what it learned: every event counts once, and the
    trainer removes the class weights of its loss from `L`. Then `c = log N_S / N_B`, nothing is fitted,
    and the metrics end in `_counts`.

    YAML
    ----
    ```yaml
    linearity_corrected:
      kind: LogRatioLinearity
      task: classification
      remove_priors: true
      classes: *classes
      signal_groups: *signal_groups
      log_odds_bins: 80
      log_odds_range: [-30.0, 10.0]
      neff_threshold: 10.0
      plot: true
    ```
    """

    kind = "LogRatioLinearity"
    requires_remove_priors = False

    _histogram: torch.Tensor
    _background_exp: torch.Tensor

    def __init__(
        self,
        signal_groups: Mapping[str, Mapping[str, list[str]]],
        classes: Mapping[str, int] | list[str] | None = None,
        n_classes: int | None = None,
        name: str = "log_ratio_linearity",
        plot: bool = False,
        log_odds_bins: int = 80,
        log_odds_range: Sequence[float] = (-30.0, 10.0),
        neff_threshold: float = 10.0,
        weighted: bool = True,
    ) -> None:
        super().__init__(
            signal_groups,
            name=name,
            classes=classes,
            n_classes=n_classes,
            plot=plot,
            log_odds_bins=log_odds_bins,
            log_odds_range=log_odds_range,
        )
        self.neff_threshold = float(neff_threshold)

        # the event counts test the classifier without the class weights of its loss
        self.weighted = bool(weighted)
        self.remove_class_weights = not self.weighted
        self.counts_suffix = "" if self.weighted else "_counts"

        # (source label, group) -> results, cached for plotting
        self._cached: dict[tuple[str, str], dict[str, Any]] = {}

    def bind_source_names(self, mapping: dict[int, str | list[str]]) -> None:
        # the builder sets `remove_priors` after `__init__`
        if self.remove_priors and not self.weighted:
            raise ValueError(
                f"{self.task_name}: `weighted: false` counts the events, which tests the classifier alone, but the "
                "corrected classifier holds the MC-weighted yields. Drop `remove_priors` or set `weighted: true`."
            )

        super().bind_source_names(mapping)

    def _add_histograms(self) -> None:
        # [source, group, side (signal, background), sum (w, w^2), L bin]
        shape = (self.n_sources, len(self.group_names), 2, 2, self.log_odds_bins + 2)
        self.add_state("_histogram", default=torch.zeros(shape, dtype=torch.float64), dist_reduce_fx="sum")

        # [source, group, L bin]: the background summed with w e^L, the signal a right L predicts there
        exp_shape = (self.n_sources, len(self.group_names), self.log_odds_bins + 2)
        self.add_state("_background_exp", default=torch.zeros(exp_shape, dtype=torch.float64), dist_reduce_fx="sum")

    def update(self, logits: torch.Tensor, view: Any) -> None:
        self._check_bound()

        target = view.y.detach().long()
        weights = _batch_weights(view, target, self.weighted)
        source = view.source_name_indices.detach().long()
        histogram = self._histogram.view(-1)
        n_bins = self.log_odds_bins + 2

        for g, group in enumerate(self.group_names):
            log_odds = self._group_log_odds(logits, group)
            is_signal, in_group = self._group_sides(target, group)

            group_weights = torch.where(in_group, weights, torch.zeros_like(weights))
            side = torch.where(is_signal, 0, 1)

            # flat index into [source, group, side, sum, L bin], the sum axis is added below
            row = ((source * len(self.group_names) + g) * 2 + side) * 2
            l_bin = self._log_odds_bin(log_odds)

            histogram.index_add_(0, row * n_bins + l_bin, group_weights)
            histogram.index_add_(0, (row + 1) * n_bins + l_bin, group_weights.square())

            background_exp = torch.where(
                is_signal, torch.zeros_like(group_weights), group_weights * torch.exp(log_odds)
            )
            exp_index = (source * len(self.group_names) + g) * n_bins + l_bin
            self._background_exp.view(-1).index_add_(0, exp_index, background_exp)

    def compute(self) -> dict[str, torch.Tensor]:
        if self.n_sources == 0:
            return {}

        histogram = self._histogram.detach().cpu().numpy()
        background_exp = self._background_exp.detach().cpu().numpy()

        out: dict[str, torch.Tensor] = {}
        self._cached.clear()

        for s in range(self.n_sources):
            label = self._key_for(s)
            for g, group in enumerate(self.group_names):
                sums = histogram[s, g, :, 0, :]  # (side, L bin)
                squares = histogram[s, g, :, 1, :]

                c = _signal_over_background_totals(sums.sum(axis=1))
                if c is None:
                    continue

                result = self._linearity(sums[:, 1:-1], squares[:, 1:-1], background_exp[s, g, 1:-1], c)
                if result is None:
                    continue

                out[f"linearity_chi2ndf_{group}_{label}{self.counts_suffix}"] = torch.tensor(result["chi2ndf"])
                self._cached[(label, group)] = result

        return out

    def _linearity(
        self, sums: np.ndarray, squares: np.ndarray, background_exp: np.ndarray, c: float
    ) -> dict[str, Any] | None:
        """`log(S_b / B_b)` against `D_b`, the residuals to `D_b + c` and their chi2 per bin.

        Neighbouring bins of `L` add up until both sides have `neff_threshold` effective events. The
        bins at the end that never reach it are dropped.
        """
        merged: list[list[float]] = []
        signal_sum = signal_squares = background_sum = background_squares = exp_sum = 0.0
        for b in range(sums.shape[1]):
            signal_sum += sums[0, b]
            signal_squares += squares[0, b]
            background_sum += sums[1, b]
            background_squares += squares[1, b]
            exp_sum += background_exp[b]

            # the effective events (sum w)^2 / sum w^2 of each side
            enough_signal = signal_sum > 0.0 and signal_sum**2 >= self.neff_threshold * signal_squares
            enough_background = background_sum > 0.0 and background_sum**2 >= self.neff_threshold * background_squares
            if enough_signal and enough_background and exp_sum > 0.0:
                merged.append([signal_sum, signal_squares, background_sum, background_squares, exp_sum])
                signal_sum = signal_squares = background_sum = background_squares = exp_sum = 0.0

        if not merged:
            return None

        signal, signal_w2, background, background_w2, background_exp_sum = np.array(merged).T
        log_ratio = np.log(signal / background)
        sigma = np.sqrt(signal_w2 / signal**2 + background_w2 / background**2)
        d = np.log(background_exp_sum / background) - c
        ndf = len(merged)

        # the classifier alone holds its own class priors, `L = D + c + shift`: fit the shift to the points.
        # Without its class weights, on the event counts, it holds `c = log N_S / N_B` itself
        shift: float | None = None
        if self.weighted and not self.remove_priors:
            shift = float(np.sum((d + c - log_ratio) / sigma**2) / np.sum(1.0 / sigma**2))
            d = d - shift
            ndf -= 1

        if ndf < 1:
            return None

        residual = log_ratio - (d + c)
        chi2ndf = float(np.sum((residual / sigma) ** 2) / ndf)

        # the fitted line only labels the plot, the chi2 is to the line with slope one
        slope: float | None = None
        slope_error: float | None = None
        intercept: float | None = None
        # (slope, intercept) covariance, for the error band of the line
        fit_covariance: np.ndarray | None = None
        if len(merged) > 3:
            coefficients, covariance = np.polyfit(d, log_ratio, 1, w=1.0 / sigma, cov="unscaled")
            slope = float(coefficients[0])
            slope_error = float(np.sqrt(covariance[0, 0]))
            intercept = float(coefficients[1])
            fit_covariance = covariance

        return {
            "d": d,
            "log_ratio": log_ratio,
            "sigma": sigma,
            "residual": residual,
            "c": c,
            "shift": shift,
            "chi2ndf": chi2ndf,
            "slope": slope,
            "slope_error": slope_error,
            "intercept": intercept,
            "fit_covariance": fit_covariance,
        }

    def reset(self) -> None:
        super().reset()
        self._cached.clear()

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled:
            return None

        for (label, group), result in self._cached.items():
            name = f"{group}_{label}{self.counts_suffix}"
            plot_log_ratio_linearity(result, name, save_dir, postfix)
            plot_log_ratio_residuals(result, name, save_dir, postfix)


@register_tracker
class LogRatioReweightingTrackerTask(_LogRatioTracker):
    """Does the signal reweighted by `e^-D` reproduce the background?

    If `D = log p_S / p_B` is right, every observable of the signal events weighted by `w e^-L` (`L = D + c`
    holds the class yields) has the distribution of the background events weighted by `w`, bin by bin. The
    tracker fills the histograms of the listed fields per source and group, and plots both with their ratio.

    Only the events with `D` in `d_range` count, on both sides, and only the bins of `L` whose reweighted
    signal has at least `neff_threshold` effective events: far into the background the signal MC has too
    few events to stand in for it. `D` is a function of the event, so the test holds inside any window.

    A field is looked up in the event metadata (for example a flat field added to
    `collate.modalities_metadata.events`), then in the model inputs. An object field fills once per object.

    YAML
    ----
    ```yaml
    reweighting_corrected:
      kind: LogRatioReweighting
      task: classification
      remove_priors: true
      classes: *classes
      signal_groups: *signal_groups
      d_range: [-10.0, null]
      neff_threshold: 10.0
      histograms:
        el_pt: {bins: 40, range: [0.0, 1000.0], unit_factor: 1.0e-3, xlabel: "Electron $p_T$ [GeV]"}
        njets: {bins: 10, range: [-0.5, 9.5], xlabel: "Number of jets"}
      plot: true
    ```
    """

    kind = "LogRatioReweighting"

    _totals: torch.Tensor
    _signal_log_odds: torch.Tensor

    def __init__(
        self,
        signal_groups: Mapping[str, Mapping[str, list[str]]],
        histograms: Mapping[str, Mapping[str, Any]],
        classes: Mapping[str, int] | list[str] | None = None,
        n_classes: int | None = None,
        name: str = "log_ratio_reweighting",
        plot: bool = False,
        d_range: Sequence[float | None] = (-10.0, None),
        neff_threshold: float = 10.0,
        log_odds_bins: int = 80,
        log_odds_range: Sequence[float] = (-30.0, 10.0),
    ) -> None:
        super().__init__(
            signal_groups,
            name=name,
            classes=classes,
            n_classes=n_classes,
            plot=plot,
            log_odds_bins=log_odds_bins,
            log_odds_range=log_odds_range,
        )
        # 0 keeps every bin of `L`
        self.neff_threshold = float(neff_threshold)

        if not histograms:
            raise ValueError(f"{type(self).__name__}: `histograms` is empty, list at least one field to plot.")

        self.histograms: dict[str, dict[str, Any]] = {}
        for field, spec in histograms.items():
            low, high = float(spec["range"][0]), float(spec["range"][1])
            bins = int(spec["bins"])
            if bins < 1 or not low < high:
                raise ValueError(f"{type(self).__name__}: histogram {field!r} needs bins >= 1 and range low < high.")

            self.histograms[str(field)] = {
                "bins": bins,
                "low": low,
                "high": high,
                "unit_factor": float(spec.get("unit_factor", 1.0)),
                "xlabel": str(spec.get("xlabel", field)),
            }

        self.d_low = None if d_range[0] is None else float(d_range[0])
        self.d_high = None if d_range[1] is None else float(d_range[1])

        # field -> state name, and the modality each field was found in (`None` for the event metadata)
        self._state_names: dict[str, str] = {}
        self._field_modality: dict[str, str | None] = {}

        # (source, group label) -> plot pages
        self._cached: dict[tuple[str, str], list[dict[str, Any]]] = {}

    def _add_histograms(self) -> None:
        # [source, group, side]: the summed weight w of each side, which gives c = log(Y_S / Y_B)
        totals_shape = (self.n_sources, len(self.group_names), 2)
        self.add_state("_totals", default=torch.zeros(totals_shape, dtype=torch.float64), dist_reduce_fx="sum")

        # [source, group, sum (w e^-L, its square), L bin]: the reweighted signal events, for `neff_threshold`
        signal_shape = (self.n_sources, len(self.group_names), 2, self.log_odds_bins + 2)
        self.add_state("_signal_log_odds", default=torch.zeros(signal_shape, dtype=torch.float64), dist_reduce_fx="sum")

        for i, (field, spec) in enumerate(self.histograms.items()):
            # [source, group, side (signal reweighted, background), sum (w, w^2), field bin, L bin]
            shape = (self.n_sources, len(self.group_names), 2, 2, spec["bins"] + 2, self.log_odds_bins + 2)
            state = f"_histogram_{i}"
            self.add_state(state, default=torch.zeros(shape, dtype=torch.float64), dist_reduce_fx="sum")
            self._state_names[field] = state

    def _find_field(self, field: str, view: Any) -> str | None:
        """The modality that holds `field`, `None` for the event metadata."""
        if field in view.metadata:
            return None

        available = sorted(view.metadata)
        for modality, columns in view.inputs.items():
            if modality == METADATA_MODALITY:
                continue

            if field in columns and field not in LAYOUT_KEYS:
                return modality

            for column in columns:
                if column not in LAYOUT_KEYS:
                    available.append(column)

        raise KeyError(f"{self.task_name}: histogram field {field!r} is not in the batch, the fields are {available}.")

    def _field_values(self, field: str, view: Any, n_events: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The values of `field` and the event each value belongs to, `(N,)` each."""
        if field not in self._field_modality:
            self._field_modality[field] = self._find_field(field, view)

        modality = self._field_modality[field]
        if modality is None:
            values = view.metadata[field].detach().view(-1)
            return values, torch.arange(n_events, device=values.device)

        columns = view.inputs[modality]
        values = columns[field].detach()

        # an object field of the padded layout, `[B, N]`: the valid objects, the event of each from its row
        if "valid" in columns:
            valid = columns["valid"].bool()
            events = torch.arange(n_events, device=values.device).unsqueeze(1).expand_as(valid)
            return values[valid], events[valid]

        values = values.view(-1)
        if "cu_seqlens" not in columns:
            return values, torch.arange(n_events, device=values.device)

        # an object field: one value per object, the event of each object from the packed offsets
        counts = columns["cu_seqlens"].diff().long()
        events = torch.repeat_interleave(
            torch.arange(n_events, device=values.device), counts, output_size=values.shape[0]
        )
        return values, events

    def update(self, logits: torch.Tensor, view: Any) -> None:
        self._check_bound()

        target = view.y.detach().long()
        weights = view.w.detach().to(torch.float64)
        source = view.source_name_indices.detach().long()
        n_events = target.shape[0]
        n_l_bins = self.log_odds_bins + 2

        for g, group in enumerate(self.group_names):
            log_odds = self._group_log_odds(logits, group)
            is_signal, in_group = self._group_sides(target, group)

            side = torch.where(is_signal, 0, 1)
            group_weights = torch.where(in_group, weights, torch.zeros_like(weights))
            self._totals.view(-1).index_add_(0, (source * len(self.group_names) + g) * 2 + side, group_weights)

            # the signal stands in for the background with the weight w e^-L, the background keeps w
            event_weights = torch.where(is_signal, group_weights * torch.exp(-log_odds), group_weights)
            row = ((source * len(self.group_names) + g) * 2 + side) * 2
            l_bin = self._log_odds_bin(log_odds)

            # flat index into [source, group, sum, L bin], once per event
            signal_weights = torch.where(is_signal, event_weights, torch.zeros_like(event_weights))
            signal_index = (source * len(self.group_names) + g) * 2 * n_l_bins + l_bin
            signal_log_odds = self._signal_log_odds.view(-1)
            signal_log_odds.index_add_(0, signal_index, signal_weights)
            signal_log_odds.index_add_(0, signal_index + n_l_bins, signal_weights.square())

            for field, spec in self.histograms.items():
                values, events = self._field_values(field, view, n_events)
                values = values.to(torch.float64) * spec["unit_factor"]

                # an undefined value (for example -inf in the ntuples) fills nothing
                object_weights = torch.where(torch.isfinite(values), event_weights[events], torch.zeros_like(values))
                field_bin = _bin_index(torch.nan_to_num(values), spec["low"], spec["high"], spec["bins"])

                n_field_bins = spec["bins"] + 2
                cell = field_bin * n_l_bins + l_bin[events]
                index = row[events] * n_field_bins * n_l_bins + cell

                histogram = getattr(self, self._state_names[field]).view(-1)
                histogram.index_add_(0, index, object_weights)
                histogram.index_add_(0, index + n_field_bins * n_l_bins, object_weights.square())

    def _log_odds_window(self, c: float) -> np.ndarray:
        """Which L bins, underflow and overflow included, have their `D = L - c` inside `d_range`."""
        centres = self._log_odds_centres() - c
        inner = np.ones(self.log_odds_bins, dtype=bool)
        if self.d_low is not None:
            inner &= centres >= self.d_low

        if self.d_high is not None:
            inner &= centres < self.d_high

        return np.concatenate([[self.d_low is None], inner, [self.d_high is None]])

    def compute(self) -> dict[str, torch.Tensor]:
        if self.n_sources == 0:
            return {}

        self._cached.clear()
        if not self.plot_enabled:
            return {}

        totals = self._totals.detach().cpu().numpy()
        signal_log_odds = self._signal_log_odds.detach().cpu().numpy()
        histograms: dict[str, np.ndarray] = {}
        for field in self.histograms:
            histograms[field] = getattr(self, self._state_names[field]).detach().cpu().numpy()

        for s in range(self.n_sources):
            label = self._key_for(s)
            for g, group in enumerate(self.group_names):
                c = _signal_over_background_totals(totals[s, g])
                if c is None:
                    continue

                window = self._log_odds_window(c)
                if self.neff_threshold > 0.0:
                    # the signal must have enough events in a bin of L to stand in for the background there
                    signal_sum, signal_squares = signal_log_odds[s, g]
                    window &= (signal_sum > 0.0) & (signal_sum**2 >= self.neff_threshold * signal_squares)

                pages: list[dict[str, Any]] = []
                for field, spec in self.histograms.items():
                    # [side, sum, field bin, L bin] -> (side, sum, field bin) inside the D window
                    in_window = histograms[field][s, g][:, :, 1:-1, window].sum(axis=-1)
                    pages.append(
                        {
                            "xlabel": spec["xlabel"],
                            "edges": np.linspace(spec["low"], spec["high"], spec["bins"] + 1),
                            "reweighted": in_window[0, 0],
                            "reweighted_error": np.sqrt(in_window[0, 1]),
                            "background": in_window[1, 0],
                            "background_error": np.sqrt(in_window[1, 1]),
                        }
                    )

                if pages:
                    self._cached[(label, group)] = pages

        return {}

    def reset(self) -> None:
        super().reset()
        self._cached.clear()

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled:
            return None

        for (label, group), pages in self._cached.items():
            plot_log_ratio_reweighting(pages, f"{group}_{label}", save_dir, postfix)


@register_tracker
class WeightPullTrackerTask(TrackerTask):
    """Compare the learned mean weight `<w_bar_k(x)>` of the weight head with the MC mean `<w>`, per class and
    source.

    Offset: `<w_bar> / <w> - 1`. Pull: `<w_bar> - <w>` over the error of the mean residual. Yield share:
    `sum(w_bar) - sum(w)` over the MC yield of the source. `w` is the raw MC weight, without the
    `max_weight_ratio` cap.

    Logs `weight_yield_error_<source>`, the sum of the absolute yield shares, and plots
    `weight_offset_<source>_<postfix>.pdf`, `weight_pull_<source>_<postfix>.pdf` and
    `weight_yield_<source>_<postfix>.pdf`.

    YAML
    ----
    ```yaml
    weight_pull:
      kind: WeightPull
      task: weight_reg
      classes: *classes
      plot: true
    ```
    """

    kind = "WeightPull"

    _sums: torch.Tensor

    def __init__(
        self,
        classes: Mapping[str, int] | list[str] | None = None,
        n_classes: int | None = None,
        name: str = "weight_pull",
        plot: bool = False,
    ) -> None:
        super().__init__(name=name, plot=plot)

        class_labels = _resolve_optional_class_labels(classes, n_classes)
        self.n_classes = len(class_labels)
        self.class_names = [""] * self.n_classes
        for label, index in class_labels.items():
            self.class_names[index] = label

        self.n_sources = 0
        self._head: WeightHead | None = None

        # source label -> one row per class, cached for plotting
        self._cached: dict[str, list[dict[str, Any]]] = {}

    def bind_tasks(self, tasks: list[Any]) -> None:
        """Find the weight head that `task` names."""
        if self.bound_task is None:
            raise ValueError(f"{self.task_name}: set `task` to the weight head.")

        head = WeightRegressionManager.find_head(tasks, self.bound_task)
        if head.n_classes != self.n_classes:
            raise ValueError(
                f"{self.task_name}: the weight head has {head.n_classes} classes, `classes` has {self.n_classes}."
            )

        # a plain attribute, so the head is not a submodule of the tracker and not in its state_dict
        object.__setattr__(self, "_head", head)

    def bind_source_names(self, mapping: dict[int, str | list[str]]) -> None:
        """Map the source indices to names and size the sums for every source."""
        super().bind_source_names(mapping)

        self.n_sources = max(mapping) + 1 if mapping else 1
        # [source, class, sum (1, w, w_bar, (w_bar - w)^2, w^2)]
        shape = (self.n_sources, self.n_classes, 5)
        self.add_state("_sums", default=torch.zeros(shape, dtype=torch.float64), dist_reduce_fx="sum")

    def update(self, logits: torch.Tensor, view: Any) -> None:
        """`logits` are the outputs of the weight head."""
        if self._head is None or self.n_sources == 0:
            raise RuntimeError(f"{self.task_name}: bind_tasks and bind_source_names must run before update.")

        target = view.y.detach().long().view(-1)
        source = view.source_name_indices.detach().long().view(-1)

        w_bar_all = self._head.predicted_weight_all(logits.detach(), source)  # (B, K)
        w_bar = w_bar_all.gather(1, target.unsqueeze(1)).squeeze(1).double()
        w = view.w.detach().double().view(-1)

        # flat index into [source, class, sum]
        index = (source * self.n_classes + target) * 5
        sums = self._sums.view(-1)
        sums.index_add_(0, index, torch.ones_like(w))
        sums.index_add_(0, index + 1, w)
        sums.index_add_(0, index + 2, w_bar)
        sums.index_add_(0, index + 3, (w_bar - w).square())
        sums.index_add_(0, index + 4, w.square())

    def compute(self) -> dict[str, torch.Tensor]:
        if self.n_sources == 0:
            return {}

        sums = self._sums.detach().cpu().numpy()

        out: dict[str, torch.Tensor] = {}
        self._cached.clear()

        for s in range(self.n_sources):
            # the MC yield of all classes of the source, the scale of the yield shares
            total_yield = float(sums[s, :, 1].sum())

            rows: list[dict[str, Any]] = []
            for k in range(self.n_classes):
                n, sum_w, sum_w_bar, sum_residual_squares, sum_w_squares = sums[s, k]
                if n < 2.0 or sum_w == 0.0:
                    continue

                actual = sum_w / n
                learned = sum_w_bar / n
                bias = learned - actual

                # the sample variance of the residuals w_bar - w, the mean residual is the bias
                variance = (sum_residual_squares / n - bias**2) * n / (n - 1.0)
                if variance <= 0.0:
                    continue

                # the statistical error of the MC mean
                actual_error = math.sqrt(max(sum_w_squares / n - actual**2, 0.0) / (n - 1.0))

                rows.append(
                    {
                        "label": self.class_names[k],
                        "pull": bias / math.sqrt(variance / n),
                        "learned": learned,
                        "actual": actual,
                        "offset": bias / actual,
                        "offset_error": actual_error / abs(actual),
                        "yield_share": (sum_w_bar - sum_w) / total_yield,
                    }
                )

            if not rows:
                continue

            label = self._key_for(s)
            yield_error = 0.0
            for row in rows:
                yield_error += abs(row["yield_share"])

            out[f"weight_yield_error_{label}"] = torch.tensor(yield_error)
            self._cached[label] = rows

        return out

    def reset(self) -> None:
        super().reset()
        self._cached.clear()

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled:
            return None

        for label, rows in self._cached.items():
            plot_weight_pull(rows, label, save_dir, postfix, x="offset")
            plot_weight_pull(rows, label, save_dir, postfix, x="pull")
            plot_weight_yield(rows, label, save_dir, postfix)
