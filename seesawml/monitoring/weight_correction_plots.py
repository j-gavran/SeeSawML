"""Plots for the factorized MC-weight correction trackers.

See `seesawml/monitoring/weight_correction_trackers.py` and `docs/evaluation/weight_correction.md`.
"""

from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from f9columnar.utils.helpers import handle_plot_exception

from seesawml.monitoring.tracker_plotting import atlas_label, save_plot


@handle_plot_exception
def plot_weight_head_closure(
    classes: dict[str, dict[str, Any]],
    save_path: str,
    save_postfix: str,
) -> None:
    r"""Per-class binned closure on the STANDARDIZED scale: ``<bar_w_k>/Z_k`` vs ``<W>/Z_k``.

    Both axes are divided by the per-class ``Z_k`` so every class sits near 1 on a single
    comparable axis -- the physical ``bar_w`` spans orders of magnitude in ``Z_k`` across
    classes and otherwise crushes the small-``Z`` classes onto the origin (the symptom this
    fixes). One marker per occupied predicted-value bin (coloured by occupancy), the
    ``y = x`` reference, dotted unit guides, and the inclusive (all-bins) star. The panel
    title carries the scale-free convergence scalars (``gap``, ``pull``, ``sprd``, ``R2``,
    and ``s2`` for a heteroscedastic head). Closure = markers on the diagonal; this is the
    pass/fail diagnostic (derivation §9.1) -- NOT R^2 (which is ~0 by design;
    see the tracker docstring).

    `classes` maps a class name to
    ``{"mean_g": (n,), "mean_w": (n,), "count": (n,), "mean_g_inclusive": float,
    "mean_w_inclusive": float}`` (numpy arrays over occupied bins).
    """
    if not classes:
        return None

    n = len(classes)
    ncols = min(n, 3)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.8 * nrows), squeeze=False)

    # standardized values (~1) across all classes -> a single comparable axis.
    all_vals = []
    for d in classes.values():
        z = float(d.get("z", 1.0)) or 1.0
        for key in ("mean_g", "mean_w"):
            arr = np.asarray(d[key], dtype=float)
            if arr.size:
                all_vals.append(arr / z)
        all_vals.append(np.array([d["g_std_inclusive"], d["w_std_inclusive"]], dtype=float))
    if all_vals:
        cat = np.concatenate(all_vals)
        lo, hi = float(np.min(cat)), float(np.max(cat))
        if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
            lo, hi = lo - 1.0, hi + 1.0
        pad = 0.05 * (hi - lo)
        lo, hi = lo - pad, hi + pad
    else:
        lo, hi = 0.0, 2.0

    for ax_i, (cname, d) in enumerate(classes.items()):
        ax = axes[ax_i // ncols][ax_i % ncols]
        z = float(d.get("z", 1.0)) or 1.0
        mean_g = np.asarray(d["mean_g"], dtype=float) / z
        mean_w = np.asarray(d["mean_w"], dtype=float) / z
        count = np.asarray(d["count"], dtype=float)

        ax.plot([lo, hi], [lo, hi], color="grey", ls="--", lw=1.5, zorder=1, label="closure ($y=x$)")
        ax.axhline(1.0, color="0.85", ls=":", lw=1.0, zorder=0)
        ax.axvline(1.0, color="0.85", ls=":", lw=1.0, zorder=0)
        if mean_w.size:
            sc = ax.scatter(
                mean_w,
                mean_g,
                c=count,
                cmap="viridis",
                s=40,
                zorder=3,
                edgecolor="black",
                linewidth=0.4,
                label="per-bin",
            )
            cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label("events / bin", fontsize=10)
        ax.scatter(
            [d["w_std_inclusive"]],
            [d["g_std_inclusive"]],
            marker="*",
            s=220,
            color="crimson",
            zorder=4,
            edgecolor="black",
            linewidth=0.5,
            label="inclusive",
        )

        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(r"$\langle W \rangle / Z_k$ (observed)", fontsize=12)
        ax.set_ylabel(r"$\langle \bar w_k \rangle / Z_k$ (predicted)", fontsize=12)
        scal = (
            f"gap={d.get('std_gap', float('nan')):.2g}  pull={d.get('pull', float('nan')):.3g}  "
            f"sprd={d.get('spread', float('nan')):.2g}  R2={d.get('r2', float('nan')):.2f}"
        )
        if d.get("sigma2") is not None:
            scal += f"  s2={d['sigma2']:.2g}"
        if float(d.get("spread", 1.0)) < 1.0e-3:
            scal += "  (x-flat)"
        ax.set_title(f"{cname}\n{scal}", fontsize=9)
        if ax_i == 0:
            ax.legend(loc="lower right", fontsize=8)

    # blank any unused panels
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    save_plot(fig, f"{save_path}/weight_head_closure_{save_postfix}.pdf", use_format="pdf")


@handle_plot_exception
def plot_weight_head_closure_summary(
    classes: dict[str, dict[str, Any]],
    save_path: str,
    save_postfix: str,
) -> None:
    r"""One-panel, all-class closure summary on the standardized scale.

    Per class: observed ``<W>/Z_k`` (black, ``±`` statistical SE) and predicted
    ``<bar_w_k>/Z_k`` (square, coloured by the closure pull ``(pred-obs)/SE``). Both target
    ``1`` (dashed line); a class closes when its predicted marker sits within the observed
    error bar. ``x``-flat heads (no learned ``x``-dependence) are ringed -- there the closure
    is just this inclusive point. The at-a-glance pass/fail across every class.
    """
    if not classes:
        return None

    names = list(classes.keys())
    x = np.arange(len(names))
    obs = np.array([float(classes[c].get("w_std_inclusive", np.nan)) for c in names])
    pred = np.array([float(classes[c].get("g_std_inclusive", np.nan)) for c in names])
    se = np.array([float(classes[c].get("se_std", 0.0)) for c in names])
    pull = np.array([float(classes[c].get("pull", np.nan)) for c in names])
    spread = np.array([float(classes[c].get("spread", 1.0)) for c in names])

    fig, ax = plt.subplots(figsize=(max(8.0, 0.7 * len(names) + 3.0), 5.5))
    ax.axhline(1.0, color="grey", ls="--", lw=1.2, zorder=1, label=r"closure ($\langle\cdot\rangle/Z_k=1$)")
    ax.errorbar(
        x,
        obs,
        yerr=se,
        fmt="o",
        color="black",
        ms=6,
        capsize=3,
        zorder=3,
        label=r"observed $\langle W\rangle/Z_k\ \pm$ SE",
    )
    sc = ax.scatter(
        x,
        pred,
        c=pull,
        cmap="coolwarm",
        vmin=-5.0,
        vmax=5.0,
        s=90,
        marker="s",
        edgecolor="black",
        linewidth=0.5,
        zorder=4,
        label=r"predicted $\langle\bar w_k\rangle/Z_k$",
    )
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label(r"closure pull $(\langle\bar w\rangle-\langle W\rangle)/\mathrm{SE}$", fontsize=11)
    flat = spread < 1.0e-3
    if bool(flat.any()):
        ax.scatter(
            x[flat],
            pred[flat],
            s=210,
            facecolors="none",
            edgecolors="0.4",
            linewidth=1.3,
            zorder=2,
            label=r"$x$-flat head",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel(r"standardized weight  $\langle\cdot\rangle / Z_k$", fontsize=13)
    ax.set_title("weight-head closure summary", fontsize=12, loc="right")
    ax.legend(loc="best", fontsize=9)
    ax.grid(axis="y", ls=":", alpha=0.4)
    atlas_label(ax, loc=0, fontsize=12)

    save_plot(fig, f"{save_path}/weight_head_closure_summary_{save_postfix}.pdf", use_format="pdf")


@handle_plot_exception
def plot_weight_shape_closure(
    classes: dict[str, dict[str, Any]],
    save_path: str,
    save_postfix: str,
) -> None:
    r"""Per-class 3-way distribution over the standardized predicted weight $g=\bar w_k/Z_k$:

      * unweighted (event counts $\sum 1$)        -- what the plain-CE classifier $q$ sees,
      * true-weighted ($\sum W$, signed MC weight) -- the physical target distribution,
      * model approximation ($\sum \bar w_k$, the de-standardised weight-head output).

    Each histogram is normalised to unit sum (shape comparison). Weight-head closure means the
    model curve (red, dashed) overlays the true-weighted curve (black); both differ from the
    unweighted curve (grey), which is the size of the physical reweighting the head must learn.
    Watched across epochs, the red curve converging onto the black one IS the weight head
    learning the per-class weighting. The panel title reports the integral closure
    $\sum\bar w/\sum W$ (-> 1) and the event count. (All three sums are the same per-(class,bin)
    accumulators the binned closure scatter uses, here shown as distributions rather than means.)
    """
    if not classes:
        return None
    items = [
        (c, d)
        for c, d in classes.items()
        if "hist_sumw" in d and "bin_edges" in d and float(np.asarray(d["hist_count"]).sum()) > 0.0
    ]
    if not items:
        return None

    n = len(items)
    ncols = min(n, 3)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.2 * nrows), squeeze=False)

    def _norm(a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=float)
        s = a.sum()
        return a / s if abs(s) > 0.0 else a

    for ax_i, (cname, d) in enumerate(items):
        ax = axes[ax_i // ncols][ax_i % ncols]
        edges = np.asarray(d["bin_edges"], dtype=float)
        centers = 0.5 * (edges[:-1] + edges[1:])
        cnt = np.asarray(d["hist_count"], dtype=float)
        sw = np.asarray(d["hist_sumw"], dtype=float)
        sg = np.asarray(d["hist_sumg"], dtype=float)

        ax.axhline(0.0, color="0.85", lw=0.8, zorder=0)
        ax.step(centers, _norm(cnt), where="mid", color="0.55", lw=1.8, label="unweighted (counts)")
        ax.step(centers, _norm(sw), where="mid", color="black", lw=2.0, label=r"true-weighted $\sum W$")
        ax.step(centers, _norm(sg), where="mid", color="crimson", lw=1.6, ls="--", label=r"model $\sum \bar w_k$")

        tot_w, tot_g = float(sw.sum()), float(sg.sum())
        ratio = tot_g / tot_w if abs(tot_w) > 0.0 else float("nan")
        ax.set_xlabel(r"predicted standardized weight $g=\bar w_k/Z_k$", fontsize=11)
        ax.set_ylabel("normalised fraction / bin", fontsize=11)
        ax.set_title(f"{cname}\n" + rf"$\sum\bar w/\sum W = {ratio:.3f}$  ($N={int(cnt.sum())}$)", fontsize=9)
        if ax_i == 0:
            ax.legend(loc="upper right", fontsize=8)

    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    save_plot(fig, f"{save_path}/weight_shape_closure_{save_postfix}.pdf", use_format="pdf")


@handle_plot_exception
def plot_weight_shape_closure_era(
    era_classes: dict[str, dict[str, Any]],
    save_path: str,
    save_postfix: str,
) -> None:
    r"""Per-class 3-distribution overlay SPLIT BY ERA (source id), over $g=\bar w_k/Z_k$.

    For each class panel and each era $e$: unweighted (counts, dotted), true-weighted
    ($\sum W$, solid) and the model approximation ($\sum\bar w_k$, dashed), each normalised to
    unit sum. Era is encoded by COLOUR and the three distribution types by LINESTYLE.
    Per-era closure $\Leftrightarrow$ the dashed (model) curve overlays the solid (true) curve
    of the SAME colour; a colour whose dashed/solid pair diverges (or whose solid sits apart
    from the other era's) flags a per-era weight bias --- the readout the era-conditioned
    ``source_id`` split is built to expose. Titles list the per-era integral closure
    $\sum\bar w/\sum W$.

    `era_classes` maps a class name to ``{"bin_edges": (n+1,), "eras": [ {"name", "hist_count",
    "hist_sumw", "hist_sumg"}, ... ]}``.
    """
    from matplotlib.lines import Line2D

    if not era_classes:
        return None
    items = list(era_classes.items())
    n = len(items)
    ncols = min(n, 3)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 4.2 * nrows), squeeze=False)
    era_colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    def _norm(a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=float)
        s = a.sum()
        return a / s if abs(s) > 0.0 else a

    era_seen: dict[int, str] = {}  # stable era id -> name, accumulated across all panels
    for ax_i, (cname, d) in enumerate(items):
        ax = axes[ax_i // ncols][ax_i % ncols]
        edges = np.asarray(d["bin_edges"], dtype=float)
        centers = 0.5 * (edges[:-1] + edges[1:])
        ax.axhline(0.0, color="0.85", lw=0.8, zorder=0)
        ratios: list[str] = []
        for era in d["eras"]:
            ei = int(era["e"])  # colour by the STABLE era id, not the per-panel loop position
            col = era_colors[ei % len(era_colors)]
            era_seen.setdefault(ei, str(era["name"]))
            cnt = np.asarray(era["hist_count"], dtype=float)
            sw = np.asarray(era["hist_sumw"], dtype=float)
            sg = np.asarray(era["hist_sumg"], dtype=float)
            ax.step(centers, _norm(cnt), where="mid", color=col, ls=":", lw=1.2, alpha=0.8)
            ax.step(centers, _norm(sw), where="mid", color=col, ls="-", lw=2.0)
            ax.step(centers, _norm(sg), where="mid", color=col, ls="--", lw=1.6)
            tw, tg = float(sw.sum()), float(sg.sum())
            ratios.append(f"{era['name']} {tg / tw:.2f}" if abs(tw) > 0.0 else f"{era['name']} n/a")
        ax.set_xlabel(r"predicted standardized weight $g=\bar w_k/Z_k$", fontsize=10)
        ax.set_ylabel("normalised fraction / bin", fontsize=10)
        ax.set_title(f"{cname}\n" + r"$\sum\bar w/\sum W$: " + ", ".join(ratios), fontsize=8.5)

    # legend (era -> colour, distribution-type -> linestyle) on the first panel, from ALL eras seen
    era_h = [
        Line2D([], [], color=era_colors[ei % len(era_colors)], lw=2.2, label=nm) for ei, nm in sorted(era_seen.items())
    ]
    type_h = [
        Line2D([], [], color="0.3", ls=":", lw=1.2, label="unweighted"),
        Line2D([], [], color="0.3", ls="-", lw=2.0, label=r"true $\sum W$"),
        Line2D([], [], color="0.3", ls="--", lw=1.6, label=r"model $\sum\bar w$"),
    ]
    axes[0][0].legend(handles=era_h + type_h, loc="upper right", fontsize=7)

    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    save_plot(fig, f"{save_path}/weight_shape_closure_by_era_{save_postfix}.pdf", use_format="pdf")


@handle_plot_exception
def plot_floored_fraction(
    fractions: dict[str, float],
    eps: float,
    save_path: str,
    save_postfix: str,
) -> None:
    r"""Per-class bar chart of the floored fraction ``P(bar_w_k < eps*Z_k)`` (derivation L4).

    A tall bar marks a class where the inference floor is doing real work (the ``full``
    correction is degenerating toward ``const_z`` there).
    """
    if not fractions:
        return None

    names = list(fractions.keys())
    vals = [float(fractions[k]) for k in names]
    x = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(max(6.0, 1.0 * len(names) + 2.0), 5.0))
    ax.bar(x, vals, color="C0", edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=11)
    ax.set_ylabel(r"floored fraction  $P(\bar w_k < \varepsilon Z_k)$", fontsize=13)
    ax.set_ylim(0.0, max(1.0, float(np.max(vals)) * 1.1) if vals else 1.0)
    ax.set_title(rf"$\varepsilon = {eps:.1e}$", fontsize=13, loc="right")

    for xi, v in zip(x, vals):
        ax.text(xi, v, f"{v:.2%}", ha="center", va="bottom", fontsize=10)

    atlas_label(ax, loc=0, fontsize=13)
    save_plot(fig, f"{save_path}/floored_fraction_{save_postfix}.pdf", use_format="pdf")


@handle_plot_exception
def plot_composed_posterior_reliability(
    bin_centers: np.ndarray,
    predicted: np.ndarray,
    empirical: np.ndarray,
    sum_w: np.ndarray,
    save_path: str,
    save_postfix: str,
) -> None:
    r"""Weighted reliability curve of the composed posterior (derivation L1).

    Predicted weighted-mean signal score vs weighted empirical signal fraction in score
    bins, with the ``y = x`` diagonal. Only populated bins (finite values) are drawn;
    a lower panel shows the (signed) summed weight per bin. Calibration of the *composed*
    posterior means the points lie on the diagonal.
    """
    bin_centers = np.asarray(bin_centers, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    empirical = np.asarray(empirical, dtype=float)
    sum_w = np.asarray(sum_w, dtype=float)

    finite = np.isfinite(predicted) & np.isfinite(empirical)

    fig, (ax, axw) = plt.subplots(2, 1, figsize=(7.0, 7.5), gridspec_kw={"height_ratios": [3, 1], "hspace": 0.3})

    ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=1.5, label="calibrated ($y=x$)")
    if finite.any():
        ax.plot(predicted[finite], empirical[finite], "o-", color="C0", lw=2.0, ms=6, label="composed $\\pi$")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel(r"predicted $\langle s \rangle_w$ (weighted mean composed signal score)", fontsize=12)
    ax.set_ylabel(r"weighted empirical signal fraction", fontsize=12)
    ax.legend(loc="upper left", fontsize=11)
    atlas_label(ax, loc=0, fontsize=13)

    width = (bin_centers[1] - bin_centers[0]) if bin_centers.size > 1 else 0.1
    axw.bar(bin_centers, sum_w, width=width * 0.85, color="C1", alpha=0.7)
    axw.axhline(0.0, color="black", lw=0.8)
    axw.set_xlim(0.0, 1.0)
    axw.set_xlabel("composed signal score bin", fontsize=12)
    axw.set_ylabel(r"$\sum w$", fontsize=12)

    save_plot(fig, f"{save_path}/composed_posterior_reliability_{save_postfix}.pdf", use_format="pdf")
