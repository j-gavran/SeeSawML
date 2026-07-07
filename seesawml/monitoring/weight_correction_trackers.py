"""Validation trackers for the factorized MC-weight correction.

The pass/fail diagnostic is the binned closure of the conditional-mean weight head
(`<bar_w_k>` vs `<W>` per class), plus the floored-fraction map and the composed-posterior
reliability. All weighted sums run in float64 (signed NLO weights cancel) and keep the sign of
`w`. See `docs/evaluation/weight_correction.md`.
"""

from typing import Any, Mapping

import numpy as np
import torch
from torchmetrics.utilities import dim_zero_cat

from seesawml.calibration.weight_composition import compose_physical_posterior, weight_head_mean
from seesawml.monitoring.tracker_tasks import _resolve_class_labels, _state_is_empty
from seesawml.monitoring.trackers import TrackerTask
from seesawml.monitoring.weight_correction_plots import (
    plot_composed_posterior_reliability,
    plot_floored_fraction,
    plot_weight_head_closure,
    plot_weight_head_closure_summary,
    plot_weight_shape_closure,
    plot_weight_shape_closure_era,
)
from seesawml.registry import register_tracker


def _resolve_z_tensor(z_per_class: Any, n_classes: int) -> torch.Tensor | None:
    """Coerce a YAML/`list`/tensor `z_per_class` into a 1-D float64 tensor, or None.

    Validation of strict positivity is deferred to the consumer: the closure and
    floored-fraction trackers only *need* `Z_k > 0` when `standardize_by_z` is true
    (where `bar_w_k = g_k * Z_k` and the floor is `eps * Z_k`). Returning None means
    "resolve later from the bound weight-regression task's buffer".
    """
    if z_per_class is None:
        return None
    if isinstance(z_per_class, torch.Tensor):
        z = z_per_class.detach().clone().to(dtype=torch.float64).reshape(-1)
    else:
        z = torch.tensor([float(v) for v in z_per_class], dtype=torch.float64)
    if z.numel() != n_classes:
        raise ValueError(f"z_per_class must have length n_classes={n_classes}, got {z.numel()} (one Z_k per class).")
    return z


@register_tracker
class WeightHeadClosureTrackerTask(TrackerTask):
    r"""Binned closure of the conditional-mean weight head: ``<bar_w_k>`` vs ``<W>`` per class.

    **This is THE pass/fail diagnostic** for the weight head (derivation §9.1). Bound
    to the ``mean_weight_regression`` task, so ``update`` receives that head's raw
    per-class output ``g`` of shape ``(B, K)``. For each event the *realized-class*
    column is selected and de-standardized to the physical conditional mean

    .. math:: \bar w_{y}(x) = g_{y}(x)\,Z_{y}\ \ (\text{standardize\_by\_z=True}),
              \qquad \bar w_{y}(x) = g_{y}(x)\ \ (\text{otherwise}),

    then averaged against the observed signed weight ``W`` in bins of the predicted
    value (a self-consistent discriminant), per class. With an unbiased head
    ``<bar_w_k>`` tracks ``<W>`` along the ``y = x`` line in every bin and class; a
    persistent vertical gap is a biased fit.

    .. warning::
       R^2 / per-event sign accuracy are intentionally **not** used as pass/fail here.
       With a perfect head the residual ``W - bar_w_k`` is the irreducible conditional
       noise ``v = Var(W|x,k)``; ``R^2 = 1 - E[(W-g)^2]/Var(W) ~ 0`` is the *expected*
       success signature (derivation Lemma 2(iii)), so it cannot certify correctness.
       Only the aggregate (binned) conditional means can, because averaging integrates
       out ``v``.

    DDP-safe via fixed-shape ``(K, n_bins + 1)`` float64 sum-buffers reduced with
    ``dist_reduce_fx="sum"``; the trailing column is the per-class inclusive (all-bins)
    aggregate. All weighted sums are float64 and ``<W> = sum(w) / count`` keeps the sign
    of ``w`` (counts are unweighted event counts).

    YAML
    ----
    ```yaml
    trackers:
      weight_head_closure:
        kind: weight_head_closure
        task: wreg                     # bind to the mean_weight_regression task
        n_classes: 3
        classes: *classes              # optional name -> idx (or ordered list)
        standardize_by_z: true         # must match the weight task's training config
        z_per_class: [...]             # optional; else read off the bound task buffer
        n_bins: 20
        plot: true
    ```
    """

    kind = "weight_head_closure"

    def __init__(
        self,
        n_classes: int,
        name: str = "weight_head_closure",
        plot: bool = False,
        classes: Mapping[str, int] | list[str] | None = None,
        standardize_by_z: bool = True,
        z_per_class: Any = None,
        n_bins: int = 20,
        bin_range: tuple[float, float] | None = None,
        n_sources: int = 1,
    ) -> None:
        super().__init__(name=name, plot=plot)
        if n_classes < 2:
            raise ValueError(f"{type(self).__name__}: n_classes must be >= 2 (K-way composition), got {n_classes}.")
        if n_bins < 1:
            raise ValueError(f"{type(self).__name__}: n_bins must be >= 1, got {n_bins}.")

        self.n_classes = int(n_classes)
        self.class_labels = _resolve_class_labels(classes, self.n_classes)
        self.standardize_by_z = bool(standardize_by_z)
        self.n_bins = int(n_bins)
        # Default binning spans bar_w ~ 1 (the standardized near-unit regime). Made
        # configurable for the standardize_by_z=False / wide-Z case.
        self.bin_range = (0.0, 2.0) if bin_range is None else (float(bin_range[0]), float(bin_range[1]))

        z = _resolve_z_tensor(z_per_class, self.n_classes)
        # Buffer (not add_state): Z_k is a constant, not an accumulator. Persist so it
        # survives reset(); resolved lazily from the bound task if not given.
        self.register_buffer("_z_per_class", z if z is not None else torch.empty(0, dtype=torch.float64))
        self._z_resolved: bool = z is not None
        self._model_ref: Any = None
        self._bound_task_name: str | None = None

        # (K, n_bins + 1) float64 sufficient statistics; last column = inclusive.
        shape = (self.n_classes, self.n_bins + 1)
        self.add_state("_sum_g", default=torch.zeros(shape, dtype=torch.float64), dist_reduce_fx="sum")
        self.add_state("_sum_w", default=torch.zeros(shape, dtype=torch.float64), dist_reduce_fx="sum")
        self.add_state("_count", default=torch.zeros(shape, dtype=torch.float64), dist_reduce_fx="sum")
        # Per-bin standardized values must be accumulated directly. With source-specific
        # Z_s,k, dividing a pooled physical mean by one pooled Z_k is not equivalent.
        self.add_state("_sum_gstd_bin", default=torch.zeros(shape, dtype=torch.float64), dist_reduce_fx="sum")
        self.add_state("_sum_tstd_bin", default=torch.zeros(shape, dtype=torch.float64), dist_reduce_fx="sum")

        # (K,) inclusive sufficient stats on the STANDARDIZED scale g_std = bar_w/Z_k ~ 1+delta_k
        # and t_std = W/Z_k, plus sum(w^2), for the well-conditioned convergence scalars
        # (std closure gap, pred-spread, proper R^2) and the statistical pull. DDP-safe sums.
        # _sum_sigma2 accumulates the realized-class learned variance exp(s_y) (nll head only).
        for _s in ("_sum_gstd", "_sum_gstd2", "_sum_tstd", "_sum_tstd2", "_sum_res2", "_sum_sigma2"):
            self.add_state(_s, default=torch.zeros(self.n_classes, dtype=torch.float64), dist_reduce_fx="sum")

        # Optional per-era (source_id) split. The pooled buffers above are left UNTOUCHED
        # (pooled == sum over eras), so every existing scalar/plot is byte-identical when
        # n_sources == 1; these additive era buffers feed only the per-era scalars and the
        # era-overlaid weight-shape plot. n_sources must equal max(source_id) + 1.
        self.n_sources = max(1, int(n_sources))
        if self.n_sources > 1:
            eshape = (self.n_sources, self.n_classes, self.n_bins + 1)
            self.add_state("_e_sum_g", default=torch.zeros(eshape, dtype=torch.float64), dist_reduce_fx="sum")
            self.add_state("_e_sum_w", default=torch.zeros(eshape, dtype=torch.float64), dist_reduce_fx="sum")
            self.add_state("_e_count", default=torch.zeros(eshape, dtype=torch.float64), dist_reduce_fx="sum")
            for _s in ("_e_gstd", "_e_gstd2", "_e_tstd", "_e_tstd2", "_e_res2", "_e_sigma2"):
                self.add_state(
                    _s, default=torch.zeros((self.n_sources, self.n_classes), dtype=torch.float64), dist_reduce_fx="sum"
                )

        self._plot_cache: dict[str, Any] | None = None

    def bind_model(self, model: Any) -> None:
        """Trainer hook: stash the backbone so we can read the weight task's Z buffer."""
        # store as a plain attribute (not a registered submodule) so it never enters state_dict
        object.__setattr__(self, "_model_ref", model)

    def _resolve_z(self, device: torch.device, view: Any | None = None) -> torch.Tensor:
        """Return the ``(K,)`` float64 Z vector, resolving from the bound task if needed."""
        if self._z_resolved and self._z_per_class.numel() == self.n_classes:
            return self._z_per_class.to(device=device)
        # Resolve from the bound mean_weight_regression task's non-persistent buffer.
        z = _read_weight_task_z(
            self._model_ref,
            self.bound_task,
            self.n_classes,
            source_name_index=_source_name_index(view),
        )
        if z is None:
            if self.standardize_by_z:
                raise ValueError(
                    f"{type(self).__name__}: standardize_by_z=True but z_per_class was neither configured nor "
                    "found on the bound weight-regression task. Provide `z_per_class` in the tracker config or "
                    "ensure the task carries its `z_per_class` buffer."
                )
            # standardize_by_z=False: Z is only needed as a 1.0 placeholder (no scaling).
            z = torch.ones(self.n_classes, dtype=torch.float64)
        return z.to(dtype=torch.float64, device=device)

    def update(self, logits: torch.Tensor, view: Any) -> None:
        raw = logits.detach()
        g = weight_head_mean(raw, self.n_classes)  # mean block if nll (2K) head
        if g.dim() != 2 or g.shape[-1] != self.n_classes:
            raise ValueError(
                f"{type(self).__name__}: expected weight-head output of shape (B, {self.n_classes}), "
                f"got {tuple(g.shape)}."
            )
        y_full = view.y.detach().to(torch.long).view(-1)
        w_full = view.w.detach().to(torch.float64).view(-1)
        device = self._sum_g.device

        valid = (y_full >= 0) & (y_full < self.n_classes)
        if not bool(valid.any()):
            return None

        # gather the realized-class column with a clamped index (out-of-range rows,
        # e.g. an ignore label, are dropped by `valid` right after, so their gathered
        # value is never used); clamping just keeps `gather` from raising.
        g_realized = g.gather(1, y_full.clamp(0, self.n_classes - 1).view(-1, 1)).squeeze(1)

        y = y_full[valid].to(device)
        w = w_full[valid].to(device)
        g_realized = g_realized[valid].to(dtype=torch.float64, device=device)
        z = self._resolve_z(device, view)
        zy = z[y]  # (n_valid,) realized-class Z_k (1.0 placeholder when not standardizing)
        bar_w = g_realized * zy if self.standardize_by_z else g_realized  # de-standardized, float64
        # standardized scale (near-unit): pred_std = bar_w / Z_k, target_std = W / Z_k.
        pred_std = bar_w / zy
        target_std = w / zy

        # bin by the STANDARDIZED prediction (~1, fits the default (0,2)). Binning the
        # de-standardized bar_w (physical; |Z_k| spans ~4 orders of magnitude and can be
        # negative) collapsed nearly all events into ~2 bins and made the per-bin scatter
        # uninformative regardless of fit quality.
        lo, hi = self.bin_range
        width = (hi - lo) / self.n_bins
        if width <= 0.0:
            raise ValueError(f"{type(self).__name__}: degenerate bin_range {self.bin_range}.")
        bin_idx = torch.floor((pred_std - lo) / width).to(torch.long).clamp_(0, self.n_bins - 1)

        flat = y * (self.n_bins + 1) + bin_idx  # per-class binned cells
        incl = y * (self.n_bins + 1) + self.n_bins  # inclusive column
        ones = torch.ones_like(w)

        self._sum_g.view(-1).index_add_(0, flat, bar_w)
        self._sum_w.view(-1).index_add_(0, flat, w)
        self._count.view(-1).index_add_(0, flat, ones)
        self._sum_gstd_bin.view(-1).index_add_(0, flat, pred_std)
        self._sum_tstd_bin.view(-1).index_add_(0, flat, target_std)
        # inclusive (all-bins) per-class aggregate
        self._sum_g.view(-1).index_add_(0, incl, bar_w)
        self._sum_w.view(-1).index_add_(0, incl, w)
        self._count.view(-1).index_add_(0, incl, ones)
        # standardized-scale inclusive sufficient stats (well-conditioned scalars + proper R^2)
        self._sum_gstd.index_add_(0, y, pred_std)
        self._sum_gstd2.index_add_(0, y, pred_std * pred_std)
        self._sum_tstd.index_add_(0, y, target_std)
        self._sum_tstd2.index_add_(0, y, target_std * target_std)
        self._sum_res2.index_add_(0, y, (target_std - pred_std) ** 2)
        # nll head: accumulate the realized-class learned variance sigma^2_y = exp(s_y)
        if raw.shape[-1] == 2 * self.n_classes:
            s_full = raw[:, self.n_classes :].gather(1, y_full.clamp(0, self.n_classes - 1).view(-1, 1)).squeeze(1)
            sig2 = torch.exp(s_full[valid].to(torch.float64).clamp(-15.0, 15.0)).to(device)
            self._sum_sigma2.index_add_(0, y, sig2)

        # --- optional per-era (source_id) accumulation (additive; pooled buffers above untouched) ---
        if self.n_sources > 1:
            e_full = getattr(view, "source_ids", None)
            if e_full is None:
                e = torch.zeros_like(y)
            else:
                e = e_full.detach().to(torch.long).view(-1)[valid].to(device).clamp_(0, self.n_sources - 1)
            kb = self.n_classes * (self.n_bins + 1)
            base = e * kb + y * (self.n_bins + 1)  # (n_valid,) flat (era, class) offset into (E,K,n_bins+1)
            self._e_sum_g.view(-1).index_add_(0, base + bin_idx, bar_w)
            self._e_sum_w.view(-1).index_add_(0, base + bin_idx, w)
            self._e_count.view(-1).index_add_(0, base + bin_idx, ones)
            self._e_sum_g.view(-1).index_add_(0, base + self.n_bins, bar_w)
            self._e_sum_w.view(-1).index_add_(0, base + self.n_bins, w)
            self._e_count.view(-1).index_add_(0, base + self.n_bins, ones)
            ek = e * self.n_classes + y  # flat (era, class) offset into (E,K)
            self._e_gstd.view(-1).index_add_(0, ek, pred_std)
            self._e_gstd2.view(-1).index_add_(0, ek, pred_std * pred_std)
            self._e_tstd.view(-1).index_add_(0, ek, target_std)
            self._e_tstd2.view(-1).index_add_(0, ek, target_std * target_std)
            self._e_res2.view(-1).index_add_(0, ek, (target_std - pred_std) ** 2)
            if raw.shape[-1] == 2 * self.n_classes:
                self._e_sigma2.view(-1).index_add_(0, ek, sig2)

    def compute(self) -> dict[str, torch.Tensor]:
        count = self._count
        if float(count.sum().item()) == 0.0:
            return {}

        tiny = torch.finfo(torch.float64).tiny
        _EPS = 1.0e-18  # variance floor >> finfo.tiny (whose sqrt ~1e-154 would overflow float32 via 1/se)
        het_sigma = float(self._sum_sigma2.sum().item()) > 0.0  # nll head present -> report sigma^2
        safe = count.clamp_min(tiny)
        mean_g = self._sum_g / safe  # (K, n_bins + 1)
        mean_w = self._sum_w / safe

        out: dict[str, torch.Tensor] = {}
        per_class_gap: list[torch.Tensor] = []
        per_class_std_gap: list[torch.Tensor] = []
        per_class_abs_pull: list[torch.Tensor] = []
        plot_classes: dict[str, dict[str, np.ndarray]] = {}
        inv_labels = {v: k for k, v in self.class_labels.items()}

        for k in range(self.n_classes):
            incl_count = count[k, self.n_bins]
            if float(incl_count.item()) <= 0.0:
                continue
            cname = inv_labels.get(k, f"class_{k}")
            g_incl = mean_g[k, self.n_bins]
            w_incl = mean_w[k, self.n_bins]
            gap = (g_incl - w_incl).abs()
            out[f"mean_g_{cname}"] = g_incl.to(torch.float32)
            out[f"mean_w_{cname}"] = w_incl.to(torch.float32)
            out[f"closure_gap_{cname}"] = gap.to(torch.float32)
            per_class_gap.append(gap)

            # --- well-conditioned convergence scalars on the standardized (near-unit) scale ---
            # All on g_std = bar_w/Z_k ~ 1+delta_k. _EPS floors variances and the final clamps keep
            # degenerate (n<2 / zero-variance) classes finite instead of overflowing float32 to inf.
            n = incl_count
            mg_std = self._sum_gstd[k] / n
            mt_std = self._sum_tstd[k] / n
            std_gap = (mg_std - mt_std).abs()  # |<g_std> - <W/Z>|, scale-free (= |<bar_w>-<W>|/Z_k), -> 0
            spread = (self._sum_gstd2[k] / n - mg_std * mg_std).clamp_min(0.0).sqrt()  # std_x(g_std): learned x-dep
            ss_tot = (self._sum_tstd2[k] - self._sum_tstd[k] ** 2 / n).clamp_min(0.0)  # = n * Var(W/Z|k)
            r2k = (1.0 - self._sum_res2[k] / ss_tot.clamp_min(_EPS)).clamp(min=-1.0e6, max=1.0)  # proper float64 R^2
            se = (ss_tot / (n * n)).clamp_min(_EPS).sqrt()  # SE of <W/Z> (standardized; Z cancels)
            pull = ((mg_std - mt_std) / se).clamp(min=-1.0e6, max=1.0e6)  # statistical significance of the gap
            out[f"std_closure_gap_{cname}"] = std_gap.to(torch.float32)
            out[f"closure_pull_{cname}"] = pull.to(torch.float32)
            out[f"pred_spread_{cname}"] = spread.to(torch.float32)
            out[f"r2_{cname}"] = r2k.to(torch.float32)
            if het_sigma:  # nll head: mean learned variance E[sigma^2_k] (uncertainty/confidence)
                out[f"sigma2_{cname}"] = (self._sum_sigma2[k] / n).to(torch.float32)
            per_class_std_gap.append(std_gap)
            per_class_abs_pull.append(pull.abs())

            if self.plot_enabled:
                occ = count[k, : self.n_bins] > 0
                plot_classes[cname] = {
                    # Already standardized event-by-event with the active Z_s,k.
                    "mean_g": (self._sum_gstd_bin[k, : self.n_bins] / safe[k, : self.n_bins])[occ]
                    .detach()
                    .cpu()
                    .numpy(),
                    "mean_w": (self._sum_tstd_bin[k, : self.n_bins] / safe[k, : self.n_bins])[occ]
                    .detach()
                    .cpu()
                    .numpy(),
                    "count": count[k, : self.n_bins][occ].detach().cpu().numpy(),
                    "mean_g_inclusive": float(g_incl.item()),
                    "mean_w_inclusive": float(w_incl.item()),
                    # standardized (~1) inclusive means + scale-free scalars for the plot
                    "z": 1.0,
                    "g_std_inclusive": float(mg_std.item()),
                    "w_std_inclusive": float(mt_std.item()),
                    "se_std": float(se.item()),
                    "std_gap": float(std_gap.item()),
                    "pull": float(pull.item()),
                    "spread": float(spread.item()),
                    "r2": float(r2k.item()),
                    "sigma2": (float((self._sum_sigma2[k] / n).item()) if het_sigma else None),
                    # full per-bin sums for the 3-distribution overlay (unweighted counts /
                    # true-weighted sum W / model-approx sum bar_w), over the standardized-g bins
                    "bin_edges": np.linspace(self.bin_range[0], self.bin_range[1], self.n_bins + 1),
                    "hist_count": count[k, : self.n_bins].detach().cpu().numpy(),
                    "hist_sumw": self._sum_w[k, : self.n_bins].detach().cpu().numpy(),
                    "hist_sumg": self._sum_g[k, : self.n_bins].detach().cpu().numpy(),
                }

        if per_class_gap:
            # The headline scalar: worst-class inclusive closure gap |<bar_w_k> - <W>|.
            out["max_closure_gap"] = torch.stack(per_class_gap).max().to(torch.float32)
        if per_class_std_gap:
            # Scale-free headline convergence scalars (preferred over the |Z|-dominated abs gap;
            # std_closure_gap = |<bar_w>-<W>|/Z_k on the near-unit scale).
            out["max_std_closure_gap"] = torch.stack(per_class_std_gap).max().to(torch.float32)
            out["max_abs_pull"] = torch.stack(per_class_abs_pull).max().to(torch.float32)
        # Epoch-accumulated GLOBAL float64 R^2 (proper; replaces the PL per-batch-averaged
        # task r2 that read huge-negative under bf16). ~0 is the designed success signature.
        n_all = count[:, self.n_bins].sum()
        if float(n_all.item()) > 0.0:
            ss_res_g = self._sum_res2.sum()
            ss_tot_g = (self._sum_tstd2.sum() - self._sum_tstd.sum() ** 2 / n_all).clamp_min(0.0)
            out["r2_global"] = (1.0 - ss_res_g / ss_tot_g.clamp_min(_EPS)).clamp(min=-1.0e6, max=1.0).to(torch.float32)

        # --- per-era (source_id) scalars + era-overlaid weight-shape cache (additive) ---
        era_classes: dict[str, dict[str, Any]] = {}
        if self.n_sources > 1 and float(self._e_count.sum().item()) > 0.0:
            edges = np.linspace(self.bin_range[0], self.bin_range[1], self.n_bins + 1)
            # _model_ref is the backbone, which carries source_name_to_source_id (name->id);
            # invert it to id->name (LightningModule's source_id_to_names is NOT reachable here).
            name_to_sid = getattr(self._model_ref, "source_name_to_source_id", None) or {}
            sid_to_name: dict[int, str] = {}
            for _nm, _sid in name_to_sid.items():
                sid_to_name.setdefault(int(_sid), str(_nm))

            def _ename(e: int) -> str:
                s = sid_to_name.get(e)
                if s:
                    # Drop only the channel prefix; retain era + variation so
                    # Run2_Nominal and Run3_Nominal cannot overwrite each other.
                    return s.split("_", 1)[1] if "_" in s else s
                return f"src{e}"

            ec = self._e_count
            for k in range(self.n_classes):
                cname = inv_labels.get(k, f"class_{k}")
                payload: list[dict[str, Any]] = []
                for e in range(self.n_sources):
                    n_e = ec[e, k, self.n_bins]
                    if float(n_e.item()) <= 0.0:
                        continue
                    ename = _ename(e)
                    mg_e = self._e_gstd[e, k] / n_e
                    mt_e = self._e_tstd[e, k] / n_e
                    ss_tot_e = (self._e_tstd2[e, k] - self._e_tstd[e, k] ** 2 / n_e).clamp_min(0.0)
                    se_e = (ss_tot_e / (n_e * n_e)).clamp_min(_EPS).sqrt()
                    out[f"std_closure_gap_{cname}_{ename}"] = (mg_e - mt_e).abs().to(torch.float32)
                    out[f"closure_pull_{cname}_{ename}"] = (
                        ((mg_e - mt_e) / se_e).clamp(min=-1.0e6, max=1.0e6).to(torch.float32)
                    )
                    out[f"pred_spread_{cname}_{ename}"] = (
                        (self._e_gstd2[e, k] / n_e - mg_e * mg_e).clamp_min(0.0).sqrt().to(torch.float32)
                    )
                    out[f"r2_{cname}_{ename}"] = (
                        (1.0 - self._e_res2[e, k] / ss_tot_e.clamp_min(_EPS))
                        .clamp(min=-1.0e6, max=1.0)
                        .to(torch.float32)
                    )
                    if het_sigma:
                        out[f"sigma2_{cname}_{ename}"] = (self._e_sigma2[e, k] / n_e).to(torch.float32)
                    if self.plot_enabled:
                        payload.append(
                            {
                                "name": ename,
                                "e": e,
                                "hist_count": ec[e, k, : self.n_bins].detach().cpu().numpy(),
                                "hist_sumw": self._e_sum_w[e, k, : self.n_bins].detach().cpu().numpy(),
                                "hist_sumg": self._e_sum_g[e, k, : self.n_bins].detach().cpu().numpy(),
                            }
                        )
                if self.plot_enabled and payload:
                    era_classes[cname] = {"bin_edges": edges, "eras": payload}

        if self.plot_enabled and plot_classes:
            self._plot_cache = {"classes": plot_classes, "era_classes": era_classes}

        return out

    def reset(self) -> None:
        super().reset()
        self._plot_cache = None

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled or not self._plot_cache:
            return None
        plot_weight_head_closure(self._plot_cache["classes"], save_dir, postfix)
        plot_weight_head_closure_summary(self._plot_cache["classes"], save_dir, postfix)
        plot_weight_shape_closure(self._plot_cache["classes"], save_dir, postfix)
        era_classes = self._plot_cache.get("era_classes")
        if era_classes:
            plot_weight_shape_closure_era(era_classes, save_dir, postfix)


@register_tracker
class FlooredFractionTrackerTask(TrackerTask):
    r"""Per-class fraction of events whose conditional-mean estimate hits the floor.

    Derivation L4 / §9.5. The composition floors ``bar_w_k <- max(bar_w_k, eps*Z_k)``
    at inference; floor-induced bias is confined to the cancellation region where the
    *true* ``bar_w_k < eps*Z_k``. This tracker reports, per class ``k``, the fraction
    of realized-class-``k`` events whose de-standardized realized-class prediction
    ``bar_w_k`` falls below ``eps * Z_k`` -- a large fraction flags a class where the
    floor is doing real work (and the ``full`` correction is degenerating toward the
    ``const_z`` limit there).

    Bound to the ``mean_weight_regression`` task (``update`` receives its ``(B, K)``
    output). DDP-safe via two ``(K,)`` float64 sum-buffers (``dist_reduce_fx="sum"``).
    ``eps`` and ``Z`` come from config (``Z`` else the bound task's buffer); ``eps>0``
    and (when ``standardize_by_z``) ``Z_k>0`` are required so the floor is well-defined.

    YAML
    ----
    ```yaml
    trackers:
      floored_fraction:
        kind: floored_fraction
        task: wreg
        n_classes: 3
        classes: *classes
        standardize_by_z: true
        z_per_class: [...]             # optional; else read off the bound task buffer
        eps: 1.0e-4
        plot: true
    ```
    """

    kind = "floored_fraction"

    def __init__(
        self,
        n_classes: int,
        name: str = "floored_fraction",
        plot: bool = False,
        classes: Mapping[str, int] | list[str] | None = None,
        standardize_by_z: bool = True,
        z_per_class: Any = None,
        eps: float = 1e-4,
    ) -> None:
        super().__init__(name=name, plot=plot)
        if n_classes < 2:
            raise ValueError(f"{type(self).__name__}: n_classes must be >= 2 (K-way composition), got {n_classes}.")
        if eps <= 0.0:
            raise ValueError(f"{type(self).__name__}: eps must be > 0 (the inference floor is eps*Z_k); got {eps}.")

        self.n_classes = int(n_classes)
        self.class_labels = _resolve_class_labels(classes, self.n_classes)
        self.standardize_by_z = bool(standardize_by_z)
        self.eps = float(eps)

        z = _resolve_z_tensor(z_per_class, self.n_classes)
        self.register_buffer("_z_per_class", z if z is not None else torch.empty(0, dtype=torch.float64))
        self._z_resolved: bool = z is not None
        self._model_ref: Any = None

        self.add_state("_n_floored", default=torch.zeros(self.n_classes, dtype=torch.float64), dist_reduce_fx="sum")
        self.add_state("_n_total", default=torch.zeros(self.n_classes, dtype=torch.float64), dist_reduce_fx="sum")

        self._plot_cache: dict[str, Any] | None = None

    def bind_model(self, model: Any) -> None:
        # store as a plain attribute (not a registered submodule) so it never enters state_dict
        object.__setattr__(self, "_model_ref", model)

    def _resolve_z(self, device: torch.device, view: Any | None = None) -> torch.Tensor:
        if self._z_resolved and self._z_per_class.numel() == self.n_classes:
            return self._z_per_class.to(device=device)
        z = _read_weight_task_z(
            self._model_ref,
            self.bound_task,
            self.n_classes,
            source_name_index=_source_name_index(view),
        )
        if z is None:
            raise ValueError(
                f"{type(self).__name__}: z_per_class was neither configured nor found on the bound "
                "weight-regression task; it is required to form the floor eps*Z_k. Provide `z_per_class` "
                "in the tracker config."
            )
        return z.to(dtype=torch.float64, device=device)

    def update(self, logits: torch.Tensor, view: Any) -> None:
        g = weight_head_mean(logits.detach(), self.n_classes)  # mean block if nll (2K) head
        if g.dim() != 2 or g.shape[-1] != self.n_classes:
            raise ValueError(
                f"{type(self).__name__}: expected weight-head output of shape (B, {self.n_classes}), "
                f"got {tuple(g.shape)}."
            )
        y_full = view.y.detach().to(torch.long).view(-1)
        device = self._n_total.device

        valid = (y_full >= 0) & (y_full < self.n_classes)
        if not bool(valid.any()):
            return None

        # clamp the gather index into range (out-of-range rows are dropped by `valid`).
        g_realized = (
            g.gather(1, y_full.clamp(0, self.n_classes - 1).view(-1, 1))
            .squeeze(1)
            .to(dtype=torch.float64, device=device)
        )
        y = y_full[valid].to(device)
        g_realized = g_realized[valid]
        z = self._resolve_z(device, view)
        bar_w = g_realized * z[y] if self.standardize_by_z else g_realized
        floor = self.eps * z[y]  # (n_valid,)

        floored = (bar_w < floor).to(torch.float64)
        ones = torch.ones_like(floored)
        self._n_floored.index_add_(0, y, floored)
        self._n_total.index_add_(0, y, ones)

    def compute(self) -> dict[str, torch.Tensor]:
        if float(self._n_total.sum().item()) == 0.0:
            return {}

        tiny = torch.finfo(torch.float64).tiny
        frac = self._n_floored / self._n_total.clamp_min(tiny)

        out: dict[str, torch.Tensor] = {}
        inv_labels = {v: k for k, v in self.class_labels.items()}
        plot_fracs: dict[str, float] = {}
        for k in range(self.n_classes):
            if float(self._n_total[k].item()) <= 0.0:
                continue
            cname = inv_labels.get(k, f"class_{k}")
            out[f"floored_fraction_{cname}"] = frac[k].to(torch.float32)
            plot_fracs[cname] = float(frac[k].item())

        if plot_fracs:
            out["max_floored_fraction"] = torch.tensor(max(plot_fracs.values()), dtype=torch.float32)
        if self.plot_enabled and plot_fracs:
            self._plot_cache = {"fractions": plot_fracs, "eps": self.eps}

        return out

    def reset(self) -> None:
        super().reset()
        self._plot_cache = None

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled or not self._plot_cache:
            return None
        plot_floored_fraction(self._plot_cache["fractions"], self._plot_cache["eps"], save_dir, postfix)


@register_tracker
class ComposedPosteriorReliabilityTrackerTask(TrackerTask):
    r"""End-to-end weighted reliability of the composed physical posterior (derivation L1).

    Tests the *composed* posterior
    ``pi(k|x) = q(k|x) * bar_w_k(x) / sum_j q(j|x) * bar_w_j(x)`` end-to-end: in bins of
    the deployed signal score ``s(x) = sum_{k in signal} pi(k|x)`` it compares the
    **weighted empirical signal fraction** ``sum_{i: signal} w_i / sum_i w_i`` (reality,
    the physical yield fraction with signed weights) against the **weighted-mean
    predicted score** ``sum_i w_i s_i / sum_i w_i`` (the model's claim). If
    ``pi = pi_phys`` these agree along ``y = x`` (derivation L1: the composed posterior
    equals the physical class probability, so the weighted class fraction in a bin
    equals the predicted probability mass).

    Needs **both** heads. Since the trainer hands a tracker only one bound task's
    logits (`unified.py::_update_trackers`), this tracker binds to the **classifier**
    task (so `update` receives classifier logits `q`-side) and obtains the **weight
    head** by re-running the backbone on `view.inputs` via the `bind_model` backref --
    the exact pattern `MoEExpertTokenFractionHistogramTrackerTask` uses. The model is in
    eval mode during validation/test, so the re-run reproduces the trainer's logits
    deterministically. `pi` is composed with the orchestrator-owned
    :func:`~seesawml.calibration.weight_composition.compose_physical_posterior` (single
    source of truth for Eq. (star)). If the model backref or weight head is unavailable
    the tracker degrades to a no-op (logs nothing) rather than crashing training.

    Signed weights: the per-bin denominator ``sum_i w_i`` is the physical yield and can
    be small/negative in pathological bins; such bins are dropped (guarded). All sums
    are float64.

    YAML
    ----
    ```yaml
    trackers:
      composed_posterior_reliability:
        kind: composed_posterior_reliability
        task: cls                      # bind to the classifier (q) task
        n_classes: 3
        classes: *classes
        weight_task: wreg              # the mean_weight_regression task to re-read
        signal_classes: [ttH_cc, ttH_bb]   # names (or indices) that define the score
        standardize_by_z: true
        z_per_class: [...]             # optional; else read off the weight task buffer
        eps: 1.0e-4
        n_bins: 10
        plot: true
    ```
    """

    kind = "composed_posterior_reliability"

    def __init__(
        self,
        n_classes: int,
        signal_classes: list[str] | list[int],
        weight_task: str,
        name: str = "composed_posterior_reliability",
        plot: bool = False,
        classes: Mapping[str, int] | list[str] | None = None,
        standardize_by_z: bool = True,
        z_per_class: Any = None,
        eps: float = 1e-4,
        n_bins: int = 10,
    ) -> None:
        super().__init__(name=name, plot=plot)
        if n_classes < 2:
            raise ValueError(f"{type(self).__name__}: n_classes must be >= 2 (K-way composition), got {n_classes}.")
        if eps <= 0.0:
            raise ValueError(f"{type(self).__name__}: eps must be > 0; got {eps}.")
        if n_bins < 1:
            raise ValueError(f"{type(self).__name__}: n_bins must be >= 1, got {n_bins}.")
        if not signal_classes:
            raise ValueError(f"{type(self).__name__}: `signal_classes` is required and non-empty.")

        self.n_classes = int(n_classes)
        self.class_labels = _resolve_class_labels(classes, self.n_classes)
        self.weight_task = str(weight_task)
        self.standardize_by_z = bool(standardize_by_z)
        self.eps = float(eps)
        self.n_bins = int(n_bins)

        # resolve signal class names/indices into a 0/1 mask over K
        sig_idx = self._resolve_signal_indices(signal_classes)
        mask = torch.zeros(self.n_classes, dtype=torch.bool)
        mask[sig_idx] = True
        self.register_buffer("_signal_mask", mask)

        z = _resolve_z_tensor(z_per_class, self.n_classes)
        self.register_buffer("_z_per_class", z if z is not None else torch.empty(0, dtype=torch.float64))
        self._z_resolved: bool = z is not None
        self._model_ref: Any = None

        # per-event gathered state (small): signal score, is_signal flag, signed weight
        self.add_state("_score_chunks", default=[], dist_reduce_fx="cat")
        self.add_state("_is_signal_chunks", default=[], dist_reduce_fx="cat")
        self.add_state("_weight_chunks", default=[], dist_reduce_fx="cat")

        self._plot_cache: dict[str, Any] | None = None

    def _resolve_signal_indices(self, signal_classes: list[str] | list[int]) -> list[int]:
        idx: list[int] = []
        for c in signal_classes:
            if isinstance(c, int) or (isinstance(c, str) and c.lstrip("-").isdigit()):
                ci = int(c)
                if not 0 <= ci < self.n_classes:
                    raise ValueError(
                        f"{type(self).__name__}: signal class index {ci} out of range [0,{self.n_classes})."
                    )
                idx.append(ci)
            else:
                if c not in self.class_labels:
                    raise ValueError(
                        f"{type(self).__name__}: signal class {c!r} not in classes {sorted(self.class_labels)}."
                    )
                idx.append(self.class_labels[c])
        return sorted(set(idx))

    def bind_model(self, model: Any) -> None:
        """Trainer hook: stash the backbone (used to re-run for the weight head + Z)."""
        # store as a plain attribute (not a registered submodule) so it never enters state_dict
        object.__setattr__(self, "_model_ref", model)

    def _resolve_z(self, device: torch.device, view: Any | None = None) -> torch.Tensor | None:
        if self._z_resolved and self._z_per_class.numel() == self.n_classes:
            return self._z_per_class.to(device=device)
        z = _read_weight_task_z(
            self._model_ref,
            self.weight_task,
            self.n_classes,
            source_name_index=_source_name_index(view),
            require_complete=True,
        )
        if z is None:
            return None
        return z.to(dtype=torch.float64, device=device)

    def _weight_head_output(self, view: Any) -> torch.Tensor | None:
        """Re-run the backbone on `view.inputs` and return the weight head's `(B, K)` raw output."""
        if self._model_ref is None:
            return None
        try:
            out = self._model_ref(
                view.inputs,
                source_ids=getattr(view, "source_ids", None),
                source_name=getattr(view, "source_name", None),
            )
        except Exception:
            return None
        if not isinstance(out, dict) or self.weight_task not in out:
            return None
        return weight_head_mean(out[self.weight_task].detach(), self.n_classes)  # mean block if 2K head

    def update(self, logits: torch.Tensor, view: Any) -> None:
        classifier_logits = logits.detach()
        if classifier_logits.dim() != 2 or classifier_logits.shape[-1] != self.n_classes:
            # bound to the wrong task / single-logit head: silently skip (no-op).
            return None

        g_raw = self._weight_head_output(view)
        if g_raw is None or g_raw.dim() != 2 or g_raw.shape[-1] != self.n_classes:
            return None

        device = classifier_logits.device
        z = self._resolve_z(device, view)
        if z is None:
            return None  # cannot compose without Z; degrade to no-op

        # de-standardize the full (B, K) weight head: bar_w = g * Z  (standardize_by_z)
        g64 = g_raw.to(dtype=torch.float64, device=device)
        z_row = z.to(device).view(1, -1)
        bar_w = g64 * z_row if self.standardize_by_z else g64

        q = torch.softmax(classifier_logits.to(torch.float64), dim=-1)
        pi = compose_physical_posterior(q, bar_w, z.to(device), eps=self.eps)  # (B, K) float64 simplex

        signal_mask = self._signal_mask.to(device)
        score = pi[:, signal_mask].sum(dim=-1)  # (B,) in [0,1]

        y = view.y.detach().to(torch.long).view(-1).to(device)
        # clamp the lookup index into range (out-of-range rows dropped by `valid` below).
        is_signal = signal_mask[y.clamp(0, self.n_classes - 1)].to(torch.float64)
        w = view.w.detach().to(torch.float64).view(-1).to(device)

        valid = (y >= 0) & (y < self.n_classes)
        self._score_chunks.append(score[valid])
        self._is_signal_chunks.append(is_signal[valid])
        self._weight_chunks.append(w[valid])

    def compute(self) -> dict[str, torch.Tensor]:
        if _state_is_empty(self._score_chunks):
            return {}

        score = dim_zero_cat(self._score_chunks)
        is_signal = dim_zero_cat(self._is_signal_chunks)
        w = dim_zero_cat(self._weight_chunks)

        edges = torch.linspace(0.0, 1.0, self.n_bins + 1, dtype=torch.float64, device=score.device)
        # right-closed-ish: clamp the top edge into the last bin
        bin_idx = torch.bucketize(score, edges[1:-1].contiguous(), right=False).clamp_(0, self.n_bins - 1)

        sum_w = torch.zeros(self.n_bins, dtype=torch.float64, device=score.device)
        sum_w_sig = torch.zeros_like(sum_w)
        sum_w_score = torch.zeros_like(sum_w)
        sum_w.index_add_(0, bin_idx, w)
        sum_w_sig.index_add_(0, bin_idx, w * is_signal)
        sum_w_score.index_add_(0, bin_idx, w * score)

        # signed-weight denominator can be tiny/non-positive in pathological bins -> drop.
        good = sum_w.abs() > torch.finfo(torch.float64).eps
        empirical = torch.full_like(sum_w, float("nan"))
        predicted = torch.full_like(sum_w, float("nan"))
        empirical[good] = sum_w_sig[good] / sum_w[good]
        predicted[good] = sum_w_score[good] / sum_w[good]

        out: dict[str, torch.Tensor] = {}
        if bool(good.any()):
            # mean absolute reliability gap over populated bins (the headline scalar).
            gap = (empirical[good] - predicted[good]).abs().mean()
            out["reliability_mae"] = gap.to(torch.float32)

        if self.plot_enabled:
            centers = 0.5 * (edges[:-1] + edges[1:])
            self._plot_cache = {
                "bin_centers": centers.detach().cpu().numpy(),
                "predicted": predicted.detach().cpu().numpy(),
                "empirical": empirical.detach().cpu().numpy(),
                "sum_w": sum_w.detach().cpu().numpy(),
            }

        return out

    def reset(self) -> None:
        super().reset()
        self._plot_cache = None

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled or not self._plot_cache:
            return None
        plot_composed_posterior_reliability(
            self._plot_cache["bin_centers"],
            self._plot_cache["predicted"],
            self._plot_cache["empirical"],
            self._plot_cache["sum_w"],
            save_dir,
            postfix,
        )


def _source_name_index(view: Any | None) -> int | None:
    if view is None:
        return None
    raw = getattr(view, "source_name_indices", None)
    if raw is None:
        return None
    values = raw.detach().to(torch.long).reshape(-1)
    if values.numel() == 0 or not bool((values == values[0]).all()):
        return None
    return int(values[0].item())


def _read_weight_task_z(
    model: Any,
    task_name: str | None,
    n_classes: int,
    source_name_index: int | None = None,
    require_complete: bool = False,
) -> torch.Tensor | None:
    """Read the ``z_per_class`` buffer off a bound ``mean_weight_regression`` task.

    The task registers ``z_per_class`` as a non-persistent ``(K,)`` buffer
    (`seesawml.models.tasks.weight_regression.MeanWeightRegressionTask`). The backbone
    hosts tasks in `self.tasks` (a list) and/or their heads under `self.heads`. Returns
    a float64 ``(K,)`` tensor or None when not resolvable.
    """
    if model is None or task_name is None:
        return None
    tasks = getattr(model, "tasks", None)
    if tasks is None:
        return None
    try:
        task_iter = list(tasks)
    except TypeError:
        return None
    for task in task_iter:
        if getattr(task, "name", None) == task_name or getattr(task, "task_name", None) == task_name:
            z_by_source = getattr(task, "z_per_source_class", None)
            if z_by_source is not None and source_name_index is not None:
                if z_by_source.dim() != 2 or not 0 <= source_name_index < z_by_source.shape[0]:
                    return None
                if z_by_source.shape[1] != n_classes:
                    return None
                valid = getattr(task, "z_per_source_class_valid", None)
                if valid is not None and require_complete and not bool(valid[source_name_index].all()):
                    return None
                return z_by_source[source_name_index].detach().to(torch.float64)
            z = getattr(task, "z_per_class", None)
            if z is None:
                return None
            z = z.detach().to(torch.float64).reshape(-1)
            if z.numel() != n_classes:
                return None
            return z
    return None
