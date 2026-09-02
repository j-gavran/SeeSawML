import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from seesawml.analysis.significance import binned_significance, compute_signal_score, significance
from seesawml.monitoring.tracker_tasks import (
    BackgroundRejectionTrackerTask,
    BinaryConfusionMatrixTrackerTask,
    BinaryROCTrackerTask,
    MulticlassAccuracyTrackerTask,
    MulticlassAUROCTrackerTask,
    MulticlassConfusionMatrixTrackerTask,
    PerSourceBackgroundRejectionTrackerTask,
    PerSourceMulticlassAUROCTrackerTask,
    PerSourceSignificanceTrackerTask,
    SignificanceTrackerTask,
)
from seesawml.monitoring.tracker_plotting import plot_binary_bkg_rej_vs_sig_eff, rejection_at_efficiency
from seesawml.monitoring.trackers import TrackerBuilder, TrackerTask, build_trackers
from seesawml.registry import TRACKER_REGISTRY, register_tracker


class _View:
    def __init__(self, y: torch.Tensor, source_id: int = 0, w: torch.Tensor | None = None):
        self.y = y
        self.w = torch.ones_like(y, dtype=torch.float32) if w is None else w.to(torch.float32)
        self.source_ids = torch.full_like(y, source_id, dtype=torch.long)
        # per-source trackers slice on source_name_indices, not source_ids
        self.source_name_indices = torch.full_like(y, source_id, dtype=torch.long)


# shared signal-group config for the significance / rejection tracker tests
_SIG_CLASSES = ["sig", "bkg0", "bkg1"]
_SIG_GROUPS = {"grp": {"signal": ["sig"], "background": ["bkg0", "bkg1"]}}


def _toy_sb(n: int = 1000, seed: int = 0):
    """Signal scores skewed toward 1, background toward 0, unit weights."""
    rng = np.random.default_rng(seed)
    scores = np.concatenate([rng.beta(5.0, 2.0, size=n), rng.beta(2.0, 5.0, size=n)])
    is_signal = np.concatenate([np.ones(n, dtype=bool), np.zeros(n, dtype=bool)])
    weights = np.ones(2 * n, dtype=float)
    return scores, weights, is_signal


def test_registry_has_known_kinds() -> None:
    assert "BinaryROC" in TRACKER_REGISTRY
    assert "MulticlassConfusionMatrix" in TRACKER_REGISTRY
    assert TRACKER_REGISTRY["BinaryROC"] is BinaryROCTrackerTask


def test_builder_resolves_kind_to_class() -> None:
    builder = TrackerBuilder(
        {
            "val_roc": {"kind": "BinaryROC", "plot": False},
            "val_confmat": {"kind": "MulticlassConfusionMatrix", "n_classes": 4},
        }
    )
    trackers = builder.build()
    assert len(trackers) == 2
    assert isinstance(trackers[0], BinaryROCTrackerTask)
    assert isinstance(trackers[1], MulticlassConfusionMatrixTrackerTask)
    assert trackers[1].n_classes == 4
    assert trackers[1].task_name == "val_confmat"


def test_builder_unknown_kind_raises() -> None:
    builder = TrackerBuilder({"x": {"kind": "DoesNotExist"}})
    with pytest.raises(ValueError, match="unknown kind"):
        builder.build()


def test_builder_missing_kind_raises() -> None:
    builder = TrackerBuilder({"x": {"plot": True}})
    with pytest.raises(ValueError, match="missing `kind`"):
        builder.build()


def test_build_trackers_helper_accepts_extras() -> None:
    @register_tracker
    class _DummyTracker(TrackerTask):
        kind = "_DummyForBuilderTest"

        def __init__(self, name: str = "dummy", plot: bool = False):
            super().__init__(name=name, plot=plot)
            self._n = 0

        def update(self, logits, view):
            self._n += 1

        def compute(self):
            return {"count": torch.tensor(float(self._n))}

        def reset(self):
            self._n = 0

    try:
        trackers = build_trackers({"d": {"kind": "_DummyForBuilderTest"}})
        assert len(trackers) == 1
    finally:
        del TRACKER_REGISTRY["_DummyForBuilderTest"]


def test_binary_roc_lifecycle() -> None:
    torch.manual_seed(0)
    tracker = BinaryROCTrackerTask(name="t", plot=False)
    tracker.reset()

    for _ in range(3):
        logits = torch.randn(16, 1)
        view = _View(y=torch.randint(0, 2, (16,), dtype=torch.long))
        tracker.update(logits, view)

    metrics = tracker.compute()
    assert "auroc" in metrics
    assert torch.isfinite(metrics["auroc"])

    tracker.reset()


def test_binary_confusion_matrix_accuracy() -> None:
    tracker = BinaryConfusionMatrixTrackerTask(name="t", plot=False)
    tracker.reset()

    # Always predict positive ⇒ accuracy = pos_rate
    logits = torch.full((10, 1), 5.0)  # sigmoid → ~1
    view = _View(y=torch.tensor([1] * 7 + [0] * 3))
    tracker.update(logits, view)

    acc = float(tracker.compute()["accuracy"])
    assert abs(acc - 0.7) < 1e-3


def test_multiclass_trackers_accept_logits() -> None:
    torch.manual_seed(0)
    n = 5
    acc_t = MulticlassAccuracyTrackerTask(n_classes=n)
    auroc_t = MulticlassAUROCTrackerTask(n_classes=n)
    cm_t = MulticlassConfusionMatrixTrackerTask(n_classes=n)

    logits = torch.randn(20, n)
    view = _View(y=torch.randint(0, n, (20,), dtype=torch.long))

    for tracker in (acc_t, auroc_t, cm_t):
        tracker.reset()
        tracker.update(logits, view)
        metrics = tracker.compute()
        assert all(torch.isfinite(v) for v in metrics.values())


def test_plot_writes_file_when_enabled(tmp_path) -> None:
    pytest.importorskip("matplotlib")

    tracker = BinaryROCTrackerTask(name="t", plot=True)
    logits = torch.randn(64, 1)
    view = _View(y=torch.randint(0, 2, (64,), dtype=torch.long))

    tracker.reset()
    tracker.update(logits, view)
    tracker.compute()  # populates the synced plot cache
    tracker.plot(str(tmp_path), postfix="test")

    assert any(p.name.startswith("roc_") for p in tmp_path.iterdir())


def test_plot_disabled_writes_nothing(tmp_path) -> None:
    tracker = BinaryROCTrackerTask(name="t", plot=False)
    logits = torch.randn(8, 1)
    view = _View(y=torch.randint(0, 2, (8,), dtype=torch.long))

    tracker.reset()
    tracker.update(logits, view)
    tracker.compute()
    tracker.plot(str(tmp_path), postfix="test")

    assert not list(tmp_path.iterdir()), "plot=False must not write any files"


def test_register_tracker_rejects_duplicate() -> None:
    with pytest.raises(ValueError, match="already registered"):

        @register_tracker
        class _Dup(BinaryROCTrackerTask):  # type: ignore[misc]
            kind = "BinaryROC"


def test_register_tracker_requires_kind() -> None:
    with pytest.raises(ValueError, match="must set `kind`"):

        @register_tracker
        class _NoKind(TrackerTask):
            def update(self, logits, view): ...
            def compute(self):
                return {}

            def reset(self): ...


# --- binned_significance ---------------------------------------------------


def test_binned_significance_fixed_range() -> None:
    scores, w, sig = _toy_sb()
    r = binned_significance(scores, w, sig, n_bins=20)  # thresholds None
    assert r.bin_edges[0] == 0.0
    assert r.bin_edges[-1] == 1.0
    assert len(r.bin_edges) == 21
    assert np.isfinite(r.integrated_significance)


def test_binned_significance_rebin_satisfies_floors() -> None:
    scores, w, sig = _toy_sb(n=400, seed=4)
    neff_thr, sb_thr = 10.0, 2.0
    r = binned_significance(scores, w, sig, n_bins=50, neff_threshold=neff_thr, sb_threshold=sb_thr)

    edges = r.bin_edges
    # merging can only coarsen, and with limited stats it must coarsen
    assert len(edges) - 1 <= 50
    assert len(edges) - 1 < 50

    bkg_scores, bkg_w = scores[~sig], w[~sig]
    b, _ = np.histogram(bkg_scores, bins=edges, weights=bkg_w)
    b2, _ = np.histogram(bkg_scores, bins=edges, weights=bkg_w**2)
    s, _ = np.histogram(scores[sig], bins=edges, weights=w[sig])
    sb = s + b

    # every populated output bin satisfies both floors (unit weights -> N_eff = count)
    populated = b2 > 0
    neff = np.where(populated, b * b / np.where(populated, b2, 1.0), 0.0)
    assert np.all(neff[populated] >= neff_thr - 1e-9)
    assert np.all(sb[populated] >= sb_thr - 1e-9)


def test_binned_significance_negative_weights() -> None:
    rng = np.random.default_rng(1)
    n = 1000
    scores = np.concatenate([rng.beta(5.0, 2.0, n), rng.beta(2.0, 5.0, n)])
    is_signal = np.concatenate([np.ones(n, bool), np.zeros(n, bool)])
    w = np.ones(2 * n)
    bkg_idx = np.flatnonzero(~is_signal)
    neg = rng.choice(bkg_idx, size=len(bkg_idx) // 10, replace=False)
    w[neg] = -1.0

    r = binned_significance(scores, w, is_signal, n_bins=50, neff_threshold=10.0, sb_threshold=2.0, weight_scale=10.0)
    assert np.all(r.bin_significances >= 0.0)
    assert np.all(np.isfinite(r.bin_significances))
    assert np.isfinite(r.integrated_significance)


def test_binned_significance_matches_manual_histogram() -> None:
    scores, w, sig = _toy_sb(n=300, seed=2)
    n_bins, ws = 16, 4.0
    r = binned_significance(scores, w, sig, n_bins=n_bins, weight_scale=ws)  # no rebinning

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    s, _ = np.histogram(scores[sig], bins=edges, weights=w[sig])
    b, _ = np.histogram(scores[~sig], bins=edges, weights=w[~sig])
    expect = significance(s * ws, b * ws)

    assert np.allclose(r.bin_significances, expect)
    assert np.isclose(r.integrated_significance, float(np.sqrt(np.sum(expect**2))))


def test_binned_significance_weight_scale_equiv() -> None:
    # weight_scale param must match pre-scaling the weights (no rebinning path)
    scores, w, sig = _toy_sb(n=400, seed=3)
    r_param = binned_significance(scores, w, sig, n_bins=20, weight_scale=7.0)
    r_pre = binned_significance(scores, w * 7.0, sig, n_bins=20, weight_scale=1.0)
    assert np.allclose(r_param.bin_significances, r_pre.bin_significances)
    assert np.isclose(r_param.integrated_significance, r_pre.integrated_significance)


# --- significance / rejection tracker lifecycle ----------------------------


def test_registry_has_significance_and_rejection_kinds() -> None:
    for kind in ("Significance", "PerSourceSignificance", "BackgroundRejection", "PerSourceBackgroundRejection"):
        assert kind in TRACKER_REGISTRY


def test_significance_tracker_emits_only_integrated() -> None:
    torch.manual_seed(0)
    t = SignificanceTrackerTask(
        signal_groups=_SIG_GROUPS, classes=_SIG_CLASSES, n_bins=20, neff_threshold=5.0, sb_threshold=1.0, plot=False
    )
    t.reset()
    for _ in range(3):
        t.update(torch.randn(64, 3), _View(y=torch.randint(0, 3, (64,), dtype=torch.long)))

    metrics = t.compute()
    assert set(metrics) == {"integrated_grp"}
    assert torch.isfinite(metrics["integrated_grp"])
    assert not any(k.startswith("max_") for k in metrics)
    assert not any("rej_eff" in k for k in metrics)


@pytest.mark.parametrize("tracker_cls", [SignificanceTrackerTask, PerSourceSignificanceTrackerTask])
def test_significance_excludes_classes_outside_configured_group(tracker_cls) -> None:
    """An undeclared class affects neither the quantile grid nor background yields."""
    classes = ["sig", "bkg", "other"]
    groups = {"grp": {"signal": ["sig"], "background": ["bkg"]}}
    logits = torch.tensor(
        [
            [4.0, 0.0, -8.0],
            [2.0, 0.0, -8.0],
            [1.0, 0.0, -8.0],
            [0.0, 4.0, -8.0],
            [0.0, 2.0, -8.0],
            [0.0, 1.0, -8.0],
        ]
    )
    labels = torch.tensor([0, 0, 0, 1, 1, 1])
    weights = torch.ones(6)

    baseline = tracker_cls(signal_groups=groups, classes=classes, n_bins=4)
    baseline.update(logits, _View(y=labels, w=weights))
    baseline_metrics = baseline.compute()

    with_other = tracker_cls(signal_groups=groups, classes=classes, n_bins=4)
    with_other.update(
        torch.cat([logits, torch.tensor([[10.0, 0.0, -8.0]])]),
        _View(y=torch.cat([labels, torch.tensor([2])]), w=torch.cat([weights, torch.tensor([1.0e30])])),
    )
    with_other_metrics = with_other.compute()

    assert with_other_metrics.keys() == baseline_metrics.keys()
    for key, value in baseline_metrics.items():
        assert with_other_metrics[key] == pytest.approx(float(value))

    if tracker_cls is SignificanceTrackerTask:
        baseline_binned = baseline._cached["grp"]
        with_other_binned = with_other._cached["grp"]
    else:
        baseline_binned = baseline._cached["source_0"]["grp"]
        with_other_binned = with_other._cached["source_0"]["grp"]

    assert np.array_equal(with_other_binned.bin_edges, baseline_binned.bin_edges)
    assert np.array_equal(with_other_binned.signal_yields, baseline_binned.signal_yields)
    assert np.array_equal(with_other_binned.background_yields, baseline_binned.background_yields)


def test_background_rejection_tracker_emits_rej_only() -> None:
    torch.manual_seed(0)
    t = BackgroundRejectionTrackerTask(signal_groups=_SIG_GROUPS, classes=_SIG_CLASSES, plot=False)
    t.reset()
    for _ in range(3):
        t.update(torch.randn(64, 3), _View(y=torch.randint(0, 3, (64,), dtype=torch.long)))

    metrics = t.compute()
    assert metrics
    assert all(k.startswith("rej_eff") and k.endswith("_grp") for k in metrics)
    assert all(torch.isfinite(v) for v in metrics.values())
    assert not any(k.startswith("integrated_") for k in metrics)


def test_background_rejection_fractional_working_point_label() -> None:
    """`0.995` labels its metric `rej_eff99p5` and no longer collides with `0.99`."""
    torch.manual_seed(0)
    t = BackgroundRejectionTrackerTask(
        signal_groups=_SIG_GROUPS, classes=_SIG_CLASSES, plot=False, working_points=[0.99, 0.995]
    )
    t.reset()
    t.update(torch.randn(256, 3), _View(y=torch.randint(0, 3, (256,), dtype=torch.long)))

    assert set(t.compute()) == {"rej_eff99_grp", "rej_eff99p5_grp"}


def test_multiclass_auroc_ovo_matches_sklearn() -> None:
    """`multi_class: ovo` reproduces the JetClass papers' sklearn definition."""
    torch.manual_seed(0)
    n, k = 2000, 4
    y = torch.randint(0, k, (n,), dtype=torch.long)
    logits = torch.randn(n, k)
    logits[torch.arange(n), y] += 1.0

    t = MulticlassAUROCTrackerTask(n_classes=k, multi_class="ovo")
    t.reset()
    t.update(logits, _View(y=y))
    value = t.compute()["auroc"]

    probs = torch.softmax(logits, dim=-1).numpy()
    expected = roc_auc_score(y.numpy(), probs, average="macro", multi_class="ovo")
    assert value.item() == pytest.approx(expected)

    with pytest.raises(ValueError, match="ovr.*ovo|ovo.*ovr"):
        MulticlassAUROCTrackerTask(n_classes=k, multi_class="macro")


def test_multiclass_auroc_ovo_skips_when_classes_missing() -> None:
    """A short eval that misses a class skips the OvO AUC instead of stopping the run."""
    torch.manual_seed(0)
    t = MulticlassAUROCTrackerTask(n_classes=4, multi_class="ovo")
    t.reset()
    t.update(torch.randn(64, 4), _View(y=torch.randint(0, 3, (64,), dtype=torch.long)))  # class 3 absent

    assert t.compute() == {}


def test_multiclass_accuracy_micro_is_plain_top1() -> None:
    """`average: micro` equals the plain top-1 accuracy on imbalanced classes, macro does not."""
    torch.manual_seed(0)
    y = torch.cat([torch.zeros(900, dtype=torch.long), torch.ones(100, dtype=torch.long)])
    logits = torch.randn(1000, 3)
    logits[torch.arange(1000), y] += 1.0

    micro = MulticlassAccuracyTrackerTask(n_classes=3, average="micro")
    macro = MulticlassAccuracyTrackerTask(n_classes=3)
    for t in (micro, macro):
        t.reset()
        t.update(logits, _View(y=y))

    top1 = (logits.argmax(dim=-1) == y).float().mean().item()
    assert micro.compute()["accuracy"].item() == pytest.approx(top1)
    assert macro.compute()["accuracy"].item() != pytest.approx(top1)

    with pytest.raises(ValueError, match="micro.*macro|macro.*micro"):
        MulticlassAccuracyTrackerTask(n_classes=3, average="weighted")


def test_background_rejection_default_working_points() -> None:
    """Omitting `working_points` keeps the 30/50/70/85 defaults."""
    torch.manual_seed(0)
    t = BackgroundRejectionTrackerTask(signal_groups=_SIG_GROUPS, classes=_SIG_CLASSES, plot=False)
    t.reset()
    t.update(torch.randn(256, 3), _View(y=torch.randint(0, 3, (256,), dtype=torch.long)))

    assert set(t.compute()) == {"rej_eff30_grp", "rej_eff50_grp", "rej_eff70_grp", "rej_eff85_grp"}


@pytest.mark.parametrize(
    "tracker_cls, suffix",
    [(BackgroundRejectionTrackerTask, "grp"), (PerSourceBackgroundRejectionTrackerTask, "grp_source_0")],
)
def test_background_rejection_custom_working_points(
    tracker_cls: type[BackgroundRejectionTrackerTask] | type[PerSourceBackgroundRejectionTrackerTask],
    suffix: str,
) -> None:
    """A configured working point reaches the metric key as its percent label."""
    torch.manual_seed(0)
    t = tracker_cls(
        signal_groups=_SIG_GROUPS,
        classes=_SIG_CLASSES,
        plot=False,
        working_points=[0.5, 0.77, 0.99],
    )
    t.reset()
    t.update(torch.randn(256, 3), _View(y=torch.randint(0, 3, (256,), dtype=torch.long)))

    metrics = t.compute()
    assert set(metrics) == {f"rej_eff50_{suffix}", f"rej_eff77_{suffix}", f"rej_eff99_{suffix}"}
    assert all(torch.isfinite(v) for v in metrics.values())


def test_background_rejection_working_point_matches_manual_rejection() -> None:
    """The reported value equals `rejection_at_efficiency` on the ParT two-class score.

    The score is `p_S / (p_S + p_B)` from arXiv:2202.03772, not the plain summed
    signal probability. The two coincide only when signal plus background cover
    every class - JetClass groups are one signal class against QCD with eight
    classes outside the group, so the group here leaves a class out as well.
    """
    torch.manual_seed(0)
    groups = {"grp": {"signal": ["sig"], "background": ["bkg0"]}}  # bkg1 stays outside, like JetClass
    t = BackgroundRejectionTrackerTask(signal_groups=groups, classes=_SIG_CLASSES, plot=False, working_points=[0.77])
    t.reset()
    logits = torch.randn(4000, 3)
    y = torch.randint(0, 3, (4000,), dtype=torch.long)
    logits[torch.arange(4000), y] += 1.5  # make the classes separable, so rejection is finite
    t.update(logits, _View(y=y))

    value = t.compute()["rej_eff77_grp"]

    probs = torch.softmax(logits, dim=-1).numpy()
    in_play = (y.numpy() == 0) | (y.numpy() == 1)
    is_signal = (y.numpy() == 0)[in_play]
    p_sig = probs[in_play, 0]
    p_bkg = probs[in_play, 1]

    fpr, tpr, _ = roc_curve(is_signal.astype(int), p_sig / (p_sig + p_bkg))
    assert value.item() == pytest.approx(rejection_at_efficiency(fpr, tpr, 0.77))

    # the plain summed signal probability orders events differently, so it must not agree
    fpr_raw, tpr_raw, _ = roc_curve(is_signal.astype(int), compute_signal_score(probs, [0], [1])[in_play])
    assert value.item() != pytest.approx(rejection_at_efficiency(fpr_raw, tpr_raw, 0.77))


@pytest.mark.parametrize(
    "working_points, message",
    [
        ([], "non-empty"),
        ([0.5, 1.0], "outside"),
        ([77.0], "outside"),
        ([0.0], "outside"),
        ([0.77, 0.7701], "0.1 percent apart"),
    ],
)
def test_background_rejection_rejects_bad_working_points(working_points: list[float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        BackgroundRejectionTrackerTask(signal_groups=_SIG_GROUPS, classes=_SIG_CLASSES, working_points=working_points)


def test_per_source_background_rejection_per_source_keys() -> None:
    torch.manual_seed(0)
    t = PerSourceBackgroundRejectionTrackerTask(signal_groups=_SIG_GROUPS, classes=_SIG_CLASSES, plot=False)
    t.reset()
    for sid in (0, 1):
        t.update(torch.randn(80, 3), _View(y=torch.randint(0, 3, (80,), dtype=torch.long), source_id=sid))

    metrics = t.compute()
    assert any(k.endswith("_source_0") for k in metrics)
    assert any(k.endswith("_source_1") for k in metrics)


def test_rejection_single_class_source_emits_nothing(tmp_path) -> None:
    t = PerSourceBackgroundRejectionTrackerTask(signal_groups=_SIG_GROUPS, classes=_SIG_CLASSES, plot=True)
    t.reset()
    # source 0 has only background classes -> in_play is single-class, no ROC
    t.update(torch.randn(64, 3), _View(y=torch.randint(1, 3, (64,), dtype=torch.long), source_id=0))

    assert t.compute() == {}
    t.plot(str(tmp_path), postfix="x")
    assert not list(tmp_path.iterdir())


def test_significance_summary_plot_variable_width(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    from seesawml.monitoring.tracker_plotting import plot_significance_summary

    # deliberately unequal bin widths: a working plot must not assume uniform
    edges = np.array([0.0, 0.2, 0.5, 0.9, 1.0])
    zvals = np.array([0.1, 0.5, 2.0, 1.0])
    plot_significance_summary(2.3, edges, zvals, "grp", str(tmp_path), "test")

    pdfs = [p for p in tmp_path.iterdir() if p.name.startswith("significance_summary_")]
    assert len(pdfs) == 1

    # two pages: linear y and log y (counted without a PDF dependency)
    data = pdfs[0].read_bytes()
    n_pages = data.count(b"/Type /Page") - data.count(b"/Type /Pages")
    assert n_pages == 2


def test_significance_summary_plot_all_zero_does_not_crash(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    from seesawml.monitoring.tracker_plotting import plot_significance_summary

    # all-zero Z (e.g. an empty source) must still produce a valid two-page PDF
    plot_significance_summary(0.0, np.array([0.0, 0.5, 1.0]), np.array([0.0, 0.0]), "empty", str(tmp_path), "x")
    pdfs = [p for p in tmp_path.iterdir() if p.name.startswith("significance_summary_")]
    assert len(pdfs) == 1
    data = pdfs[0].read_bytes()
    assert data.count(b"/Type /Page") - data.count(b"/Type /Pages") == 2


# --- quantile bin edges -----------------------------------------------------


def test_quantile_bin_edges_scale_invariant_significance() -> None:
    """Z with quantile edges is invariant when the score is squeezed into a sliver of (0, 1).

    This is the physical-posterior case: a well-separating score living entirely below
    0.05 loses all shape on a uniform (0, 1) grid (one populated bin -> counting Z), but
    quantile edges keep the full binned Z.
    """
    from seesawml.analysis.significance import quantile_bin_edges

    rng = np.random.default_rng(7)
    n = 20000
    sig = np.zeros(n, dtype=bool)
    sig[: n // 4] = True
    scores = np.where(sig, rng.beta(5, 2, n), rng.beta(2, 5, n))
    w = np.ones(n)

    z_wide = binned_significance(scores, w, sig, bin_edges=quantile_bin_edges(scores, 50)).integrated_significance

    squeezed = scores * 0.005  # entire distribution inside ONE uniform 50-bin cell
    z_squeezed = binned_significance(
        squeezed, w, sig, bin_edges=quantile_bin_edges(squeezed, 50)
    ).integrated_significance

    assert z_squeezed == pytest.approx(z_wide, rel=1e-6)

    # the uniform grid collapses to ~counting significance on the squeezed score
    z_uniform = binned_significance(squeezed, w, sig, n_bins=50).integrated_significance
    assert z_uniform < 0.5 * z_wide


def test_quantile_bin_edges_shape_and_degenerate() -> None:
    from seesawml.analysis.significance import quantile_bin_edges

    rng = np.random.default_rng(0)
    edges = quantile_bin_edges(rng.uniform(0.2, 0.4, 1000), 10)
    assert edges[0] == 0.0 and edges[-1] == 1.0
    assert np.all(np.diff(edges) > 0)

    # constant scores collapse to the clip range, never fewer than 2 edges
    edges_const = quantile_bin_edges(np.full(100, 0.5), 10)
    assert edges_const.size >= 2
    # empty input falls back to the uniform grid
    edges_empty = quantile_bin_edges(np.array([]), 10)
    assert edges_empty.size == 11


@pytest.mark.parametrize("n_bins", [0, -1, True, 1.5])
def test_quantile_bin_edges_rejects_invalid_n_bins(n_bins) -> None:
    from seesawml.analysis.significance import quantile_bin_edges

    with pytest.raises(ValueError, match="n_bins"):
        quantile_bin_edges(np.array([0.2, 0.8]), n_bins)


@pytest.mark.parametrize(
    "clip_range",
    [
        (0.0, 0.0),
        (1.0, 0.0),
        (0.0, np.inf),
        (np.nan, 1.0),
    ],
)
def test_quantile_bin_edges_rejects_invalid_clip_range(clip_range) -> None:
    from seesawml.analysis.significance import quantile_bin_edges

    with pytest.raises(ValueError, match="clip_range"):
        quantile_bin_edges(np.array([0.2, 0.8]), 2, clip_range=clip_range)


@pytest.mark.parametrize(
    "edges",
    [
        np.array([0.0, np.nan, 1.0]),
        np.array([0.0, np.inf]),
        np.array([0.0, 0.5, 0.5, 1.0]),
        np.array([0.0, 1.0, 0.5]),
    ],
)
def test_binned_significance_rejects_invalid_explicit_edges(edges) -> None:
    with pytest.raises(ValueError, match="bin_edges"):
        binned_significance(
            np.array([0.2, 0.8]),
            np.ones(2),
            np.array([True, False]),
            bin_edges=edges,
        )


def _run_auroc_plot(tracker: TrackerTask, n_classes: int, save_dir) -> None:
    """Update, compute and plot one epoch of random logits into `save_dir`."""
    torch.manual_seed(0)
    logits = torch.randn(64, n_classes)
    view = _View(y=torch.randint(0, n_classes, (64,), dtype=torch.long))

    tracker.reset()
    tracker.update(logits, view)
    tracker.compute()  # populates the synced plot cache
    save_dir.mkdir(parents=True, exist_ok=True)
    tracker.plot(str(save_dir), postfix="test")


@pytest.mark.parametrize(
    ("tracker_cls", "score_dir_name", "ovr_dir_name"),
    [
        (MulticlassAUROCTrackerTask, "multiclass_score", "one_vs_rest"),
        (PerSourceMulticlassAUROCTrackerTask, "per_source_multiclass_score", "per_source_one_vs_rest"),
    ],
)
def test_auroc_plot_skips_model_score_for_two_classes(tracker_cls, score_dir_name, ovr_dir_name, tmp_path) -> None:
    pytest.importorskip("matplotlib")

    tracker = tracker_cls(n_classes=2, plot=True)
    save_dir = tmp_path / "auroc"
    _run_auroc_plot(tracker, 2, save_dir)

    # with two classes the model score plot repeats the one-vs-rest plot
    assert not (tmp_path / score_dir_name).exists()
    assert any((tmp_path / ovr_dir_name).iterdir())
    assert str(tmp_path / score_dir_name) not in tracker.extra_save_dirs(str(save_dir))


@pytest.mark.parametrize(
    ("tracker_cls", "score_dir_name"),
    [
        (MulticlassAUROCTrackerTask, "multiclass_score"),
        (PerSourceMulticlassAUROCTrackerTask, "per_source_multiclass_score"),
    ],
)
def test_auroc_plot_keeps_model_score_for_more_classes(tracker_cls, score_dir_name, tmp_path) -> None:
    pytest.importorskip("matplotlib")

    tracker = tracker_cls(n_classes=3, plot=True)
    save_dir = tmp_path / "auroc"
    _run_auroc_plot(tracker, 3, save_dir)

    assert any((tmp_path / score_dir_name).iterdir())
    assert str(tmp_path / score_dir_name) in tracker.extra_save_dirs(str(save_dir))


# --- rejection plot legend formatting --------------------------------------


def test_bkg_rej_plot_written_for_fractional_working_points(tmp_path) -> None:
    """The plot survives 0.995, whose legend label must not truncate to 0.99.

    `handle_plot_exception` swallows plot errors, so a broken legend format
    string would show up only as a silently missing file - assert the file.
    """
    tpr = np.linspace(0.0, 1.0, 200)
    fpr = np.clip(tpr**4, 1e-6, 1.0)
    plot_binary_bkg_rej_vs_sig_eff(fpr, tpr, str(tmp_path), "wp", working_points=(0.99, 0.995))

    assert (tmp_path / "bkg_rej_vs_sig_eff_curve_wp.pdf").exists()
