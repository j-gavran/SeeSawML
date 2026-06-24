import numpy as np
import pytest
import torch
from seesawml.analysis.significance import binned_significance, significance
from seesawml.monitoring.tracker_tasks import (
    BackgroundRejectionTrackerTask,
    BinaryConfusionMatrixTrackerTask,
    BinaryROCTrackerTask,
    MulticlassAccuracyTrackerTask,
    MulticlassAUROCTrackerTask,
    MulticlassConfusionMatrixTrackerTask,
    PerSourceBackgroundRejectionTrackerTask,
    SignificanceTrackerTask,
)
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
