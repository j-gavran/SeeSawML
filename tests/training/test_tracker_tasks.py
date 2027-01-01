from typing import Any

import numpy as np
import pytest
import torch
from seesawml.analysis.significance import binned_significance, compute_signal_score, significance
from seesawml.monitoring.tracker_plotting import (
    plot_binary_bkg_rej_vs_sig_eff,
    rejection_at_efficiency,
    weighted_roc_curve,
)
from seesawml.monitoring.tracker_tasks import (
    BackgroundRejectionTrackerTask,
    BinaryConfusionMatrixTrackerTask,
    BinaryROCTrackerTask,
    MulticlassAccuracyTrackerTask,
    MulticlassAUROCTrackerTask,
    MulticlassConfusionMatrixTrackerTask,
    PerSourceBackgroundRejectionTrackerTask,
    PerSourceMulticlassAUROCTrackerTask,
    PerSourceMulticlassConfusionMatrixTrackerTask,
    PerSourceSignificanceTrackerTask,
    SignificanceTrackerTask,
)
from seesawml.monitoring.trackers import TrackerBuilder, TrackerTask
from seesawml.registry import TRACKER_REGISTRY, register_tracker
from seesawml.training.batch import SourceBatchView
from sklearn.metrics import roc_auc_score, roc_curve

from tests.views import make_view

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


def test_builder_builds_a_tracker_registered_later() -> None:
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
        trackers = TrackerBuilder({"d": {"kind": "_DummyForBuilderTest"}}).build()
        assert len(trackers) == 1
    finally:
        del TRACKER_REGISTRY["_DummyForBuilderTest"]


def test_binary_roc_lifecycle() -> None:
    torch.manual_seed(0)
    tracker = BinaryROCTrackerTask(name="t", plot=False)
    tracker.reset()

    for _ in range(3):
        logits = torch.randn(16, 1)
        view = make_view(y=torch.randint(0, 2, (16,), dtype=torch.long))
        tracker.update(logits, view)

    metrics = tracker.compute()
    assert "auroc" in metrics
    assert torch.isfinite(metrics["auroc"])

    tracker.reset()


def test_binary_roc_takes_bf16_logits() -> None:
    # the logits of a bf16-mixed training, numpy has no bfloat16
    torch.manual_seed(0)
    tracker = BinaryROCTrackerTask(name="t", plot=False)
    tracker.reset()

    logits = torch.randn(32, 1).to(torch.bfloat16)
    view = make_view(y=torch.randint(0, 2, (32,), dtype=torch.long))
    tracker.update(logits, view)

    metrics = tracker.compute()
    assert torch.isfinite(metrics["auroc"])


def test_binary_confusion_matrix_accuracy() -> None:
    tracker = BinaryConfusionMatrixTrackerTask(name="t", plot=False)
    tracker.reset()

    # Always predict positive => accuracy = pos_rate
    logits = torch.full((10, 1), 5.0)  # sigmoid -> ~1
    view = make_view(y=torch.tensor([1] * 7 + [0] * 3))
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
    view = make_view(y=torch.randint(0, n, (20,), dtype=torch.long))

    for tracker in (acc_t, auroc_t, cm_t):
        tracker.reset()
        tracker.update(logits, view)
        metrics = tracker.compute()
        assert all(torch.isfinite(v) for v in metrics.values())


def test_plot_writes_file_when_enabled(tmp_path) -> None:
    pytest.importorskip("matplotlib")

    tracker = BinaryROCTrackerTask(name="t", plot=True)
    logits = torch.randn(64, 1)
    view = make_view(y=torch.randint(0, 2, (64,), dtype=torch.long))

    tracker.reset()
    tracker.update(logits, view)
    tracker.compute()  # populates the synced plot cache
    tracker.plot(str(tmp_path), postfix="test")

    assert any(p.name.startswith("roc_") for p in tmp_path.iterdir())


def test_plot_disabled_writes_nothing(tmp_path) -> None:
    tracker = BinaryROCTrackerTask(name="t", plot=False)
    logits = torch.randn(8, 1)
    view = make_view(y=torch.randint(0, 2, (8,), dtype=torch.long))

    tracker.reset()
    tracker.update(logits, view)
    tracker.compute()
    tracker.plot(str(tmp_path), postfix="test")

    assert not list(tmp_path.iterdir()), "plot=False must not write any files"


def test_register_tracker_rejects_duplicate() -> None:
    with pytest.raises(ValueError, match="already registered"):

        @register_tracker
        class _Dup(BinaryROCTrackerTask):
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
        t.update(torch.randn(64, 3), make_view(y=torch.randint(0, 3, (64,), dtype=torch.long)))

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
    baseline.update(logits, make_view(y=labels, w=weights))
    baseline_metrics = baseline.compute()

    with_other = tracker_cls(signal_groups=groups, classes=classes, n_bins=4)
    with_other.update(
        torch.cat([logits, torch.tensor([[10.0, 0.0, -8.0]])]),
        make_view(y=torch.cat([labels, torch.tensor([2])]), w=torch.cat([weights, torch.tensor([1.0e30])])),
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


def test_background_rejection_tracker_emits_rej_and_auc_only() -> None:
    torch.manual_seed(0)
    t = BackgroundRejectionTrackerTask(signal_groups=_SIG_GROUPS, classes=_SIG_CLASSES, plot=False)
    t.reset()
    for _ in range(3):
        t.update(torch.randn(64, 3), make_view(y=torch.randint(0, 3, (64,), dtype=torch.long)))

    metrics = t.compute()
    assert metrics
    assert all(k.startswith(("rej_eff", "auc_")) and k.endswith("_grp") for k in metrics)
    assert all(torch.isfinite(v) for v in metrics.values())
    assert not any(k.startswith("integrated_") for k in metrics)


@pytest.mark.parametrize(
    "tracker_cls, key",
    [(BackgroundRejectionTrackerTask, "auc_grp"), (PerSourceBackgroundRejectionTrackerTask, "auc_grp_source_0")],
)
def test_background_rejection_auc_matches_sklearn(
    tracker_cls: type[BackgroundRejectionTrackerTask] | type[PerSourceBackgroundRejectionTrackerTask], key: str
) -> None:
    """The area under the rejection ROC is the AUC of `p_S / (p_S + p_B)`, ties included."""
    torch.manual_seed(0)
    n = 2000
    y = torch.randint(0, 3, (n,), dtype=torch.long)
    logits = torch.randn(n, 3)
    logits[y == 0, 0] += 1.0
    logits[:100] = logits[:1]  # a run of equal scores
    t = tracker_cls(signal_groups=_SIG_GROUPS, classes=_SIG_CLASSES, plot=False)
    t.reset()
    t.update(logits, make_view(y=y))

    probs = torch.softmax(logits, dim=-1).numpy()
    score = probs[:, 0] / (probs[:, 0] + probs[:, 1] + probs[:, 2])
    expected = roc_auc_score((y == 0).numpy(), score)
    assert float(t.compute()[key]) == pytest.approx(expected, abs=1e-6)


def test_background_rejection_fractional_working_point_label() -> None:
    """`0.995` labels its metric `rej_eff99p5` and no longer collides with `0.99`."""
    torch.manual_seed(0)
    t = BackgroundRejectionTrackerTask(
        signal_groups=_SIG_GROUPS, classes=_SIG_CLASSES, plot=False, working_points=[0.99, 0.995]
    )
    t.reset()
    t.update(torch.randn(256, 3), make_view(y=torch.randint(0, 3, (256,), dtype=torch.long)))

    assert set(t.compute()) == {"rej_eff99_grp", "rej_eff99p5_grp", "auc_grp"}


def test_multiclass_auroc_ovo_matches_sklearn() -> None:
    """`multi_class: ovo` reproduces the JetClass papers' sklearn definition."""
    torch.manual_seed(0)
    n, k = 2000, 4
    y = torch.randint(0, k, (n,), dtype=torch.long)
    logits = torch.randn(n, k)
    logits[torch.arange(n), y] += 1.0

    t = MulticlassAUROCTrackerTask(n_classes=k, multi_class="ovo")
    t.reset()
    t.update(logits, make_view(y=y))
    value = t.compute()["auroc"]

    probs = torch.softmax(logits, dim=-1).numpy()
    expected = roc_auc_score(y.numpy(), probs, average="macro", multi_class="ovo")
    assert value.item() == pytest.approx(expected)

    with pytest.raises(ValueError, match=r"ovr.*ovo|ovo.*ovr"):
        MulticlassAUROCTrackerTask(n_classes=k, multi_class="macro")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU for the chunks to leave")
def test_list_states_keep_their_chunks_on_the_cpu() -> None:
    """A validation epoch must not fill the GPU: every appended chunk moves to the CPU, the result is unchanged."""
    torch.manual_seed(0)
    n, k = 500, 3
    y = torch.randint(0, k, (n,), dtype=torch.long)
    logits = torch.randn(n, k)
    logits[torch.arange(n), y] += 1.0

    reference = MulticlassAUROCTrackerTask(n_classes=k)
    reference.update(logits, make_view(y=y))

    tracker = MulticlassAUROCTrackerTask(n_classes=k).cuda()
    for start in range(0, n, 100):
        rows = slice(start, start + 100)
        tracker.update(logits[rows].cuda(), make_view(y=y[rows].cuda()))

    for state in ("_probs_chunks", "_target_chunks", "_weight_chunks"):
        chunks = getattr(tracker, state)
        assert len(chunks) == 5
        for chunk in chunks:
            assert chunk.device.type == "cpu"

    assert tracker.compute()["auroc"].item() == pytest.approx(reference.compute()["auroc"].item())


def test_multiclass_auroc_ovo_skips_when_classes_missing() -> None:
    """A short eval that misses a class skips the OvO AUC instead of stopping the run."""
    torch.manual_seed(0)
    t = MulticlassAUROCTrackerTask(n_classes=4, multi_class="ovo")
    t.reset()
    t.update(torch.randn(64, 4), make_view(y=torch.randint(0, 3, (64,), dtype=torch.long)))  # class 3 absent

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
        t.update(logits, make_view(y=y))

    top1 = (logits.argmax(dim=-1) == y).float().mean().item()
    assert micro.compute()["accuracy"].item() == pytest.approx(top1)
    assert macro.compute()["accuracy"].item() != pytest.approx(top1)

    with pytest.raises(ValueError, match=r"micro.*macro|macro.*micro"):
        MulticlassAccuracyTrackerTask(n_classes=3, average="weighted")


def test_background_rejection_default_working_points() -> None:
    """Omitting `working_points` keeps the 30/50/70/85 defaults."""
    torch.manual_seed(0)
    t = BackgroundRejectionTrackerTask(signal_groups=_SIG_GROUPS, classes=_SIG_CLASSES, plot=False)
    t.reset()
    t.update(torch.randn(256, 3), make_view(y=torch.randint(0, 3, (256,), dtype=torch.long)))

    assert set(t.compute()) == {"rej_eff30_grp", "rej_eff50_grp", "rej_eff70_grp", "rej_eff85_grp", "auc_grp"}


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
    t.update(torch.randn(256, 3), make_view(y=torch.randint(0, 3, (256,), dtype=torch.long)))

    metrics = t.compute()
    expected = {f"rej_eff50_{suffix}", f"rej_eff77_{suffix}", f"rej_eff99_{suffix}", f"auc_{suffix}"}
    assert set(metrics) == expected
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
    t.update(logits, make_view(y=y))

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
        t.update(torch.randn(80, 3), make_view(y=torch.randint(0, 3, (80,), dtype=torch.long), source_index=sid))

    metrics = t.compute()
    assert any(k.endswith("_source_0") for k in metrics)
    assert any(k.endswith("_source_1") for k in metrics)


def test_rejection_single_class_source_emits_nothing(tmp_path) -> None:
    t = PerSourceBackgroundRejectionTrackerTask(signal_groups=_SIG_GROUPS, classes=_SIG_CLASSES, plot=True)
    t.reset()
    # source 0 has only background classes -> in_play is single-class, no ROC
    t.update(torch.randn(64, 3), make_view(y=torch.randint(1, 3, (64,), dtype=torch.long), source_index=0))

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
    view = make_view(y=torch.randint(0, n_classes, (64,), dtype=torch.long))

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


def _prior_dominated_batch() -> tuple[torch.Tensor, SourceBatchView]:
    """Composed logits `log(Y_k p(x|k))` with class totals `Y = [2, 198]`.

    Each event has `p(x|true class) = 0.9`. The plain argmax picks class 1 everywhere, the prior-free
    argmax picks the true class.
    """
    totals = torch.tensor([2.0, 198.0])
    likelihood = torch.tensor([[0.9, 0.1], [0.9, 0.1], [0.1, 0.9], [0.1, 0.9]])
    logits = torch.log(totals * likelihood)
    view = make_view(y=torch.tensor([0, 0, 1, 1]), w=torch.tensor([1.0, 1.0, 99.0, 99.0]))
    return logits, view


def test_confusion_matrix_remove_priors_decides_on_the_likelihood() -> None:
    logits, view = _prior_dominated_batch()

    plain = MulticlassConfusionMatrixTrackerTask(n_classes=2, plot=True)
    plain.update(logits, view)
    assert float(plain.compute()["accuracy"]) == pytest.approx(0.5)

    tracker = MulticlassConfusionMatrixTrackerTask(n_classes=2, plot=True)
    tracker.remove_priors = True
    tracker.update(logits[:2], make_view(y=view.y[:2], w=view.w[:2]))
    tracker.update(logits[2:], make_view(y=view.y[2:], w=view.w[2:]))
    assert float(tracker.compute()["accuracy"]) == pytest.approx(1.0)

    assert tracker._plot_cache is not None
    counts, weighted = tracker._plot_cache
    assert weighted is not None
    np.testing.assert_array_equal(counts, [[2, 0], [0, 2]])
    np.testing.assert_allclose(weighted, [[2.0, 0.0], [0.0, 198.0]])


def test_confusion_matrix_remove_priors_needs_a_positive_class_total() -> None:
    tracker = MulticlassConfusionMatrixTrackerTask(n_classes=2)
    tracker.remove_priors = True
    tracker.update(torch.zeros(2, 2), make_view(y=torch.tensor([0, 1]), w=torch.tensor([1.0, -1.0])))

    with pytest.raises(ValueError, match="positive summed weight"):
        tracker.compute()


def test_auroc_remove_priors_plots_the_prior_free_scores() -> None:
    logits, view = _prior_dominated_batch()
    tracker = MulticlassAUROCTrackerTask(n_classes=2, plot=True)
    tracker.remove_priors = True
    tracker.update(logits, view)
    tracker.compute()

    assert tracker._plot_cache is not None
    y_pred, _, _ = tracker._plot_cache
    np.testing.assert_allclose(y_pred, [[0.9, 0.1], [0.9, 0.1], [0.1, 0.9], [0.1, 0.9]], rtol=1e-6)


def _mirrored_sources() -> list[tuple[torch.Tensor, SourceBatchView]]:
    """Composed logits of two sources with mirrored class totals, `Y = [2, 198]` and `Y = [198, 2]`.

    Each event has `p(x|true class) = 0.9`. With the totals of its own source removed every event is
    classified right. The totals of both sources together are `[200, 200]`, removing them leaves the
    decision to the totals, which picks the wrong class for half of the events.
    """
    likelihood = torch.tensor([[0.9, 0.1], [0.9, 0.1], [0.1, 0.9], [0.1, 0.9]])
    y = torch.tensor([0, 0, 1, 1])

    batches: list[tuple[torch.Tensor, SourceBatchView]] = []
    for source_id, totals in enumerate((torch.tensor([2.0, 198.0]), torch.tensor([198.0, 2.0]))):
        # two events per class, each with half of its class total
        batches.append((torch.log(totals * likelihood), make_view(y=y, source_index=source_id, w=totals[y] / 2.0)))

    return batches


def test_per_source_confusion_matrix_removes_the_priors_of_each_source() -> None:
    pooled = MulticlassConfusionMatrixTrackerTask(n_classes=2)
    pooled.remove_priors = True
    tracker = PerSourceMulticlassConfusionMatrixTrackerTask(n_classes=2, plot=True)
    tracker.remove_priors = True
    for logits, view in _mirrored_sources():
        pooled.update(logits, view)
        tracker.update(logits, view)

    assert float(pooled.compute()["accuracy"]) == pytest.approx(0.5)

    metrics = tracker.compute()
    assert {key: float(value) for key, value in metrics.items()} == {"accuracy_source_0": 1.0, "accuracy_source_1": 1.0}

    assert tracker._plot_cache is not None
    counts, weighted = tracker._plot_cache["source_0"]
    np.testing.assert_array_equal(counts, [[2, 0], [0, 2]])
    assert weighted is not None
    np.testing.assert_allclose(weighted, [[2.0, 0.0], [0.0, 198.0]])


def test_per_source_auroc_plots_the_prior_free_scores_of_each_source() -> None:
    tracker = PerSourceMulticlassAUROCTrackerTask(n_classes=2, plot=True, weighted=True)
    tracker.remove_priors = True
    for logits, view in _mirrored_sources():
        tracker.update(logits, view)

    assert set(tracker.compute()) == {"source_0", "source_1"}
    assert tracker._plot_cache is not None
    for key in ("source_0", "source_1"):
        y_pred, _, _ = tracker._plot_cache[key]
        np.testing.assert_allclose(y_pred, [[0.9, 0.1], [0.9, 0.1], [0.1, 0.9], [0.1, 0.9]], rtol=1e-6)


_PER_SOURCE_TRACKERS = {
    "auroc": lambda: PerSourceMulticlassAUROCTrackerTask(n_classes=2, plot=True),
    "confmat": lambda: PerSourceMulticlassConfusionMatrixTrackerTask(n_classes=2, plot=True),
    "rejection": lambda: PerSourceBackgroundRejectionTrackerTask(
        signal_groups={"grp": {"signal": ["sig"], "background": ["bkg"]}}, classes=["sig", "bkg"]
    ),
}


@pytest.mark.parametrize("name", list(_PER_SOURCE_TRACKERS))
def test_per_source_remove_priors_skips_a_source_without_a_class(name: str) -> None:
    tracker = _PER_SOURCE_TRACKERS[name]()
    tracker.remove_priors = True
    (logits, view), _ = _mirrored_sources()
    tracker.update(logits, view)
    # the second source holds class 0 only, it has no total to remove for class 1
    tracker.update(logits[:2], make_view(y=view.y[:2], source_index=1, w=view.w[:2]))

    keys = set(tracker.compute())
    assert keys
    assert not any(key.endswith("source_1") for key in keys)


@pytest.mark.parametrize(
    ("make_tracker", "metric"),
    [
        (lambda n, c, g: MulticlassAUROCTrackerTask(n_classes=n, classes=c), "auroc"),
        (lambda n, c, g: MulticlassAUROCTrackerTask(n_classes=n, classes=c, multi_class="ovo"), "auroc"),
        (lambda n, c, g: PerSourceMulticlassAUROCTrackerTask(n_classes=n, classes=c), "source_0"),
        (lambda n, c, g: PerSourceMulticlassConfusionMatrixTrackerTask(n_classes=n, classes=c), "accuracy_source_0"),
        (
            lambda n, c, g: PerSourceBackgroundRejectionTrackerTask(signal_groups=g, classes=c),
            "rej_eff50_grp_source_0",
        ),
    ],
    ids=["auroc", "auroc ovo", "auroc per source", "confmat per source", "rejection per source"],
)
def test_remove_priors_leaves_out_a_class_that_the_source_does_not_have(make_tracker: Any, metric: str) -> None:
    """The composition gives the class `-inf` there, the metric is the one of a model without this class."""
    generator = torch.Generator().manual_seed(1)
    y = torch.randint(0, 3, (600,), generator=generator)
    logits = torch.randn(600, 3, generator=generator) + 1.5 * torch.nn.functional.one_hot(y, 3)
    w = torch.rand(600, generator=generator)

    values = {}
    for n_classes, classes in ((3, ["sig", "bkg1", "bkg2"]), (4, ["sig", "bkg1", "bkg2", "missing"])):
        tracker = make_tracker(n_classes, classes, {"grp": {"signal": ["sig"], "background": classes[1:]}})
        tracker.remove_priors = True
        shown = torch.cat([logits, torch.full((600, n_classes - 3), float("-inf"))], dim=1)
        tracker.update(shown, make_view(y=y, w=w))
        values[n_classes] = float(tracker.compute()[metric])

    assert values[4] == pytest.approx(values[3])


def test_per_source_auroc_is_the_mean_over_the_classes_with_events() -> None:
    """Without `remove_priors`, a class that the source does not have only drops out of the mean."""
    generator = torch.Generator().manual_seed(1)
    y = torch.randint(0, 3, (600,), generator=generator)
    logits = torch.randn(600, 4, generator=generator) + 1.5 * torch.nn.functional.one_hot(y, 4)
    tracker = PerSourceMulticlassAUROCTrackerTask(n_classes=4, classes=["sig", "bkg1", "bkg2", "missing"])
    tracker.update(logits, make_view(y=y, w=torch.ones(600)))

    probs = torch.softmax(logits, dim=-1)
    aurocs = [roc_auc_score(y == k, probs[:, k]) for k in range(3)]
    assert float(tracker.compute()["source_0"]) == pytest.approx(sum(aurocs) / 3)


@pytest.mark.parametrize("remove_priors", [False, True])
@pytest.mark.parametrize("tracker_cls", [MulticlassAUROCTrackerTask, PerSourceMulticlassAUROCTrackerTask])
def test_no_auroc_for_events_of_a_single_class(tracker_cls: Any, remove_priors: bool) -> None:
    """The composition removes the classes that a source does not have, here all but one."""
    tracker = tracker_cls(n_classes=3)
    tracker.remove_priors = remove_priors
    logits = torch.tensor([[1.0, -torch.inf, -torch.inf]]).repeat(20, 1)
    tracker.update(logits, make_view(y=torch.zeros(20, dtype=torch.long), w=torch.ones(20)))

    assert tracker.compute() == {}


@pytest.mark.parametrize(
    ("name", "extra_dir"),
    [("auroc", "per_source_one_vs_rest_corrected"), ("confmat", "per_source_multiclass_confmat_weighted_corrected")],
)
def test_per_source_corrected_plots_go_to_their_own_folders(name: str, extra_dir: str, tmp_path) -> None:
    pytest.importorskip("matplotlib")

    tracker = _PER_SOURCE_TRACKERS[name]()
    tracker.remove_priors = True
    for logits, view in _mirrored_sources():
        tracker.update(logits, view)
    tracker.compute()

    save_dir = tmp_path / "tracker"
    save_dir.mkdir()
    tracker.plot(str(save_dir), postfix="test")

    assert tracker.extra_save_dirs(str(save_dir)) == [str(tmp_path / extra_dir)]
    assert any((tmp_path / extra_dir).iterdir())


# --------------------------------------------------------------------------------------
# weighted ROC, AUROC and background rejection, signed weights included
# --------------------------------------------------------------------------------------


def _weighted_toy(n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Signal scores above the background ones on average, with ties and positive weights."""
    rng = np.random.default_rng(seed)
    scores = np.round(np.concatenate([rng.normal(1.0, 1.0, n), rng.normal(0.0, 1.0, n)]), 1)
    is_signal = np.concatenate([np.ones(n, dtype=bool), np.zeros(n, dtype=bool)])
    weights = rng.uniform(0.1, 3.0, 2 * n)
    return scores, is_signal, weights


def test_weighted_roc_curve_matches_sklearn_for_positive_weights() -> None:
    scores, is_signal, weights = _weighted_toy()
    fpr, tpr = weighted_roc_curve(scores, is_signal, weights)
    fpr_ref, tpr_ref, _ = roc_curve(is_signal, scores, sample_weight=weights, drop_intermediate=False)

    np.testing.assert_allclose(fpr, fpr_ref)
    np.testing.assert_allclose(tpr, tpr_ref)
    assert float(np.trapezoid(tpr, fpr)) == pytest.approx(roc_auc_score(is_signal, scores, sample_weight=weights))


def test_weighted_auc_with_signed_weights_is_the_pair_sum() -> None:
    """With signed weights the AUC is the weighted share of (signal, background) pairs in the right order."""
    scores = np.array([0.9, 0.7, 0.7, 0.4, 0.8, 0.7, 0.3, 0.1])
    is_signal = np.array([True, True, True, True, False, False, False, False])
    weights = np.array([1.0, -0.5, 2.0, 1.0, 0.5, 1.5, -0.3, 1.0])

    fpr, tpr = weighted_roc_curve(scores, is_signal, weights)

    pair_sum = 0.0
    for s, ws in zip(scores[is_signal], weights[is_signal]):
        for b, wb in zip(scores[~is_signal], weights[~is_signal]):
            pair_sum += ws * wb * (1.0 if s > b else 0.5 if s == b else 0.0)
    expected = pair_sum / (weights[is_signal].sum() * weights[~is_signal].sum())

    assert float(np.trapezoid(tpr, fpr)) == pytest.approx(expected)


def test_rejection_at_efficiency_takes_the_first_crossing() -> None:
    """A curve that steps back reaches the efficiency first between the second and the third point."""
    fpr = np.array([0.0, 0.1, 0.3, 0.2, 1.0])
    tpr = np.array([0.0, 0.4, 0.8, 0.6, 1.0])

    # eps_bkg = 0.1 + (0.5 - 0.4) / (0.8 - 0.4) * (0.3 - 0.1) = 0.15
    assert rejection_at_efficiency(fpr, tpr, 0.5) == pytest.approx(1.0 / 0.15)


def test_binary_roc_weighted_auroc_matches_sklearn() -> None:
    scores, is_signal, weights = _weighted_toy()
    logits = torch.logit(torch.tensor(1.0 / (1.0 + np.exp(-scores)), dtype=torch.float64)).float().unsqueeze(-1)
    view = make_view(y=torch.tensor(is_signal.astype(np.int64)), w=torch.tensor(weights))

    weighted = BinaryROCTrackerTask(weighted=True)
    weighted.update(logits, view)
    counted = BinaryROCTrackerTask()
    counted.update(logits, view)

    assert float(weighted.compute()["auroc"]) == pytest.approx(
        roc_auc_score(is_signal, scores, sample_weight=weights), rel=1e-5
    )
    assert float(counted.compute()["auroc"]) == pytest.approx(roc_auc_score(is_signal, scores), rel=1e-5)


def test_multiclass_auroc_weighted_ovr_matches_sklearn() -> None:
    rng = np.random.default_rng(1)
    n = 300
    y = torch.tensor(rng.integers(0, 3, n))
    logits = torch.randn(n, 3) + 1.5 * torch.nn.functional.one_hot(y, 3)
    weights = torch.tensor(rng.uniform(0.1, 3.0, n))

    tracker = MulticlassAUROCTrackerTask(n_classes=3, weighted=True)
    tracker.update(logits, make_view(y=y, w=weights))
    probs = torch.softmax(logits, dim=-1).numpy()

    expected = roc_auc_score(y.numpy(), probs, multi_class="ovr", average="macro", sample_weight=weights.numpy())
    assert float(tracker.compute()["auroc"]) == pytest.approx(expected, rel=1e-5)


def test_background_rejection_uses_the_weights() -> None:
    rng = np.random.default_rng(2)
    n = 400
    y = torch.tensor(np.concatenate([np.zeros(n), np.ones(n), 2 * np.ones(n)]).astype(np.int64))
    logits = torch.randn(3 * n, 3) + 1.5 * torch.nn.functional.one_hot(y, 3)
    weights = torch.tensor(rng.uniform(0.1, 5.0, 3 * n))
    view = make_view(y=y, w=weights)

    weighted = BackgroundRejectionTrackerTask(signal_groups=_SIG_GROUPS, classes=_SIG_CLASSES, weighted=True)
    weighted.update(logits, view)
    counted = BackgroundRejectionTrackerTask(signal_groups=_SIG_GROUPS, classes=_SIG_CLASSES)
    counted.update(logits, view)

    probs = torch.softmax(logits, dim=-1).numpy()
    scores = compute_signal_score(probs, [0], [1, 2])
    fpr, tpr = weighted_roc_curve(scores, y.numpy() == 0, weights.numpy())

    value = weighted.compute()["rej_eff50_grp"]
    assert float(value) == pytest.approx(rejection_at_efficiency(fpr, tpr, 0.5))
    assert float(value) != pytest.approx(float(counted.compute()["rej_eff50_grp"]))


def test_builder_sets_remove_priors_on_the_kinds_that_have_it() -> None:
    config = {
        "auroc": {"kind": "MulticlassAUROC", "n_classes": 2},
        "auroc_corrected": {"kind": "MulticlassAUROC", "n_classes": 2, "remove_priors": True},
    }
    plain, corrected = TrackerBuilder(config).build()

    assert plain.remove_priors is False and plain.corrected_suffix == ""
    assert corrected.remove_priors is True and corrected.corrected_suffix == "_corrected"


@pytest.mark.parametrize(
    "tracker_config",
    [
        {"kind": "PerSourceMulticlassAUROC", "n_classes": 2},
        {"kind": "PerSourceMulticlassConfusionMatrix", "n_classes": 2},
        {"kind": "PerSourceBackgroundRejection", "signal_groups": _SIG_GROUPS, "classes": _SIG_CLASSES},
    ],
)
def test_builder_sets_remove_priors_on_the_per_source_kinds(tracker_config: dict) -> None:
    (tracker,) = TrackerBuilder({"corrected": {**tracker_config, "remove_priors": True}}).build()

    assert tracker.remove_priors is True and tracker.corrected_suffix == "_corrected"


def test_builder_rejects_remove_priors_on_other_kinds() -> None:
    config = {"acc": {"kind": "MulticlassAccuracy", "n_classes": 2, "remove_priors": True}}

    with pytest.raises(ValueError, match="has no `remove_priors`"):
        TrackerBuilder(config).build()
