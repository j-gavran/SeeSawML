r"""The classifier corrected by the weight head.

`WeightRegressionManager` composes the physical posterior, the trainer hands it to the trackers with
`remove_priors`, and the significance and the two log-ratio tests read it.
"""

import math
from typing import Any

import numpy as np
import pytest
import torch
from seesawml.models.tasks.classification import ClassificationTask
from seesawml.models.tasks.weight_head import WeightRegressionManager
from seesawml.models.tasks.weight_regression import MeanWeightRegressionTask
from seesawml.monitoring.tracker_runner import TrackerRunner
from seesawml.monitoring.tracker_tasks import PerSourceSignificanceTrackerTask, SignificanceTrackerTask
from seesawml.monitoring.trackers import TrackerBuilder
from seesawml.monitoring.weight_regression_trackers import (
    LogRatioLinearityTrackerTask,
    LogRatioReweightingTrackerTask,
)
from seesawml.training.batch import ModalityInputs, ModelInputs, SourceBatchView

from tests.views import make_view

_K = 3
_PSCW = [[2.0, 0.5, 1.0], [4.0, 0.25, 1.0]]
_Z = [[0.5, 1.0, 2.0], [0.6, 1.2, 2.4]]
_CLASSES = {"sig": 0, "bkg1": 1, "bkg2": 2}
_GROUPS = {"grp": {"signal": ["sig"], "background": ["bkg1", "bkg2"]}}


def _tasks() -> list[Any]:
    return [
        ClassificationTask(n_classes=_K, per_source_class_weight=_PSCW),
        MeanWeightRegressionTask(n_classes=_K, task_name="weight_reg", z_per_source_class=_Z),
    ]


def _manager() -> WeightRegressionManager:
    return WeightRegressionManager(_tasks(), "classification", "weight_reg", 1.0e-4)


class _Module:
    """What the tracker runner reads of the Lightning module in `flush`."""

    current_epoch = 0
    global_step = 0

    class trainer:
        is_global_zero = True

    def __init__(self) -> None:
        self.logged: dict[str, object] = {}

    def log(self, key: str, value: object, **kwargs: Any) -> None:
        self.logged[key] = value


# --------------------------------------------------------------------------------------
# the composition
# --------------------------------------------------------------------------------------


def test_manager_composes_the_physical_posterior() -> None:
    torch.manual_seed(0)
    manager = _manager()

    n = 32
    cls_logits = torch.randn(n, _K)
    w_logits = torch.randn(n, _K)
    view = make_view(y=torch.randint(0, _K, (n,)), w=torch.rand(n), source_index=1)

    composed = manager({"classification": cls_logits, "weight_reg": w_logits}, view.source_index)

    # manual composition with source row 1
    q_logits = cls_logits - torch.log(torch.tensor(_PSCW[1]))
    w_bar = manager.head.predicted_weight_all(w_logits, view.source_index)
    floor = 1.0e-4 * torch.tensor(_Z)[view.source_index]
    expected = torch.softmax(q_logits + torch.log(torch.clamp(w_bar, min=floor)), dim=-1)

    assert torch.allclose(torch.softmax(composed, dim=-1), expected, atol=1e-6)


def test_manager_missing_weight_task_raises() -> None:
    with pytest.raises(ValueError, match="'weight_reg' is not on this model"):
        WeightRegressionManager(
            [ClassificationTask(n_classes=_K, per_source_class_weight=_PSCW)], "classification", "weight_reg", 1.0e-4
        )


def test_manager_missing_classifier_task_raises() -> None:
    weight_head = MeanWeightRegressionTask(n_classes=_K, task_name="weight_reg", z_per_class=_Z[0])
    with pytest.raises(ValueError, match="Task 'classification' is not on this model"):
        WeightRegressionManager([weight_head], "classification", "weight_reg", 1.0e-4)


def test_manager_composes_a_single_logit_binary_classifier() -> None:
    """A binary ClassificationTask emits ONE logit, the manager reads it as `[0, z]`, so it does not cancel."""
    tasks = [
        ClassificationTask(n_classes=2),  # output_dim == 1
        MeanWeightRegressionTask(n_classes=2, task_name="weight_reg", z_per_class=[0.5, 1.0]),
    ]
    manager = WeightRegressionManager(tasks, "classification", "weight_reg", 1.0e-4)

    weight_logits = torch.zeros(2, 2)
    low = torch.softmax(manager({"classification": torch.full((2, 1), -3.0), "weight_reg": weight_logits}, 0), -1)
    high = torch.softmax(manager({"classification": torch.full((2, 1), 3.0), "weight_reg": weight_logits}, 0), -1)

    assert bool((high[:, 1] > low[:, 1]).all())


_NO_BKG1 = [[True, True, True], [True, False, True]]
_Z_NAN = [_Z[0], [0.6, float("nan"), 2.4]]  # the mean weight of a missing class can be anything


@pytest.mark.parametrize(
    ("class_weights", "z"),
    [
        ([_PSCW[0], [1.0, 0.0, 2.0]], {"z_per_class": _Z[0]}),
        (None, {"z_per_source_class": _Z_NAN, "z_per_source_class_valid": _NO_BKG1}),
        (None, {"standardize_by_z": False, "z_per_source_class": _Z, "z_per_source_class_valid": _NO_BKG1}),
        ([_PSCW[0], [1.0, 0.0, 2.0]], {"z_per_source_class": _Z, "z_per_source_class_valid": _NO_BKG1}),
    ],
    ids=["class weight", "mean weight", "mean weight without standardize_by_z", "both"],
)
def test_a_class_without_events_in_a_source_has_the_posterior_zero(class_weights: Any, z: dict[str, Any]) -> None:
    """The other classes keep the posterior they have without this class, and the other sources keep it."""
    tasks = [
        ClassificationTask(n_classes=_K, per_source_class_weight=class_weights),
        MeanWeightRegressionTask(n_classes=_K, task_name="weight_reg", **z),
    ]
    manager = WeightRegressionManager(tasks, "classification", "weight_reg", 1.0e-4)
    logits = {"classification": torch.randn(5, _K), "weight_reg": torch.randn(5, _K)}

    assert bool(torch.isfinite(manager(logits, 0)).all())

    composed = manager(logits, 1)
    assert bool(torch.isneginf(composed[:, 1]).all())
    assert bool(torch.isfinite(composed[:, [0, 2]]).all())

    posterior = torch.softmax(composed, dim=-1)
    assert torch.equal(posterior[:, 1], torch.zeros(5))
    assert torch.allclose(posterior[:, [0, 2]], torch.softmax(composed[:, [0, 2]], dim=-1))


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_composition_eps_must_be_finite(bad: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        WeightRegressionManager(_tasks(), "classification", "weight_reg", bad)


# --------------------------------------------------------------------------------------
# the trainer hands the composed logits to the trackers with `remove_priors`
# --------------------------------------------------------------------------------------


def test_trainer_dispatch_composes_for_classifier_trackers() -> None:
    """Only the trackers with `remove_priors` read the composed logits, the others the classifier logits."""
    manager = _manager()
    seen: dict[str, torch.Tensor] = {}

    class _Recorder:
        def __init__(self, kind: str, name: str, remove_priors: bool) -> None:
            self.kind = kind
            self.task_name = name
            self.remove_priors = remove_priors
            self.bound_task = "classification"

        def update(self, logits: torch.Tensor, view: SourceBatchView) -> None:
            seen[self.task_name] = logits

    trackers: list[Any] = [
        _Recorder("MulticlassConfusionMatrix", "plain", False),
        _Recorder("MulticlassConfusionMatrix", "corrected", True),
        _Recorder("BinaryROC", "binary", True),
    ]
    runner = TrackerRunner(trackers, _tasks(), composition={"classification": manager})

    view = make_view(y=torch.randint(0, _K, (4,)), w=torch.rand(4))
    logits = {"classification": torch.randn(4, _K), "weight_reg": torch.randn(4, _K)}
    runner.update(logits, view)

    composed = manager(logits, view.source_index)
    assert torch.equal(seen["plain"], logits["classification"])
    assert torch.allclose(seen["corrected"], composed)
    # a `Binary*` tracker reads one logit, the log-odds of class 1 against class 0
    assert torch.allclose(seen["binary"], composed[:, 1:] - composed[:, :1])


def test_flush_gives_corrected_metrics_their_own_keys() -> None:
    """Two copies of a tracker, one with `remove_priors`, log under different keys."""
    from seesawml.monitoring.tracker_tasks import BackgroundRejectionTrackerTask

    plain = BackgroundRejectionTrackerTask(signal_groups=_GROUPS, classes=_CLASSES, name="rej")
    corrected = BackgroundRejectionTrackerTask(signal_groups=_GROUPS, classes=_CLASSES, name="rej_corrected")
    corrected.remove_priors = True

    runner = TrackerRunner([plain, corrected], _tasks(), composition={"classification": _manager()})
    module = _Module()

    view = make_view(y=torch.tensor([0, 0, 1, 1, 2, 2]), w=torch.ones(6))
    for tracker in (plain, corrected):
        tracker.update(torch.randn(6, _K), view)

    runner.flush(module, "val")  # type: ignore[arg-type]

    assert "val_metrics/rej_eff50_grp" in module.logged
    assert "val_metrics/rej_eff50_grp_corrected" in module.logged


def test_validation_within_an_epoch_runs_only_the_trackers_without_on_epoch_end() -> None:
    """Within an epoch only the trackers with `on_epoch_end: false` update and flush, at its end all of them."""
    tracker_conf = {"kind": "BackgroundRejection", "signal_groups": _GROUPS, "classes": _CLASSES}
    every, end = TrackerBuilder({"every": tracker_conf | {"on_epoch_end": False}, "end": tracker_conf}).build()
    assert not every.on_epoch_end
    assert end.on_epoch_end

    def _no_compute() -> dict[str, torch.Tensor]:
        raise AssertionError("a tracker that saw no batch must not be computed")

    runner = TrackerRunner([every, end], _tasks())
    module = _Module()
    view = make_view(y=torch.tensor([0, 0, 1, 1, 2, 2]), w=torch.ones(6))
    logits = {"classification": torch.randn(6, _K)}

    runner.start(epoch_end=False)
    runner.update(logits, view)
    assert every.update_count == 1
    assert end.update_count == 0

    end.compute = _no_compute  # type: ignore[method-assign]
    runner.flush(module, "val")  # type: ignore[arg-type]
    assert "val_metrics/rej_eff50_grp" in module.logged
    del end.compute

    # at the end of an epoch every tracker runs
    runner.start(epoch_end=True)
    runner.update(logits, view)
    assert every.update_count == 1
    assert end.update_count == 1


# --------------------------------------------------------------------------------------
# the significance on the corrected classifier
# --------------------------------------------------------------------------------------


def _two_source_toy() -> list[tuple[torch.Tensor, SourceBatchView]]:
    """The composed logits and the view of two sources of 512 random events each."""
    manager = _manager()
    torch.manual_seed(0)

    batches: list[tuple[torch.Tensor, SourceBatchView]] = []
    for source in (0, 1):
        view = make_view(y=torch.randint(0, _K, (512,)), w=torch.rand(512) + 0.5, source_index=source)
        logits = {"classification": torch.randn(512, _K), "weight_reg": torch.randn(512, _K)}
        batches.append((manager(logits, view.source_index), view))

    return batches


def test_corrected_significance_of_the_composed_toy() -> None:
    """Pin the pooled and per-source significance of the composed posterior on this toy."""
    pooled = SignificanceTrackerTask(signal_groups=_GROUPS, classes=_CLASSES, n_bins=10)
    pooled.remove_priors = True
    per_source = PerSourceSignificanceTrackerTask(signal_groups=_GROUPS, classes=_CLASSES, n_bins=10)
    per_source.remove_priors = True
    per_source.bind_source_names({0: "Run2", 1: "Run3"})

    for composed, view in _two_source_toy():
        pooled.update(composed, view)
        per_source.update(composed, view)

    assert float(pooled.compute()["integrated_grp"]) == pytest.approx(11.8696870803833, rel=1e-6)
    per_source_out = per_source.compute()
    assert float(per_source_out["integrated_grp_Run2"]) == pytest.approx(7.704087734222412, rel=1e-6)
    assert float(per_source_out["integrated_grp_Run3"]) == pytest.approx(9.300278663635254, rel=1e-6)


@pytest.mark.parametrize("kind", ["Significance", "PerSourceSignificance"])
def test_builder_sets_remove_priors_on_the_significance(kind: str) -> None:
    config = {"z": {"kind": kind, "signal_groups": _GROUPS, "classes": _CLASSES, "remove_priors": True}}
    (tracker,) = TrackerBuilder(config).build()

    assert tracker.remove_priors is True and tracker.corrected_suffix == "_corrected"


@pytest.mark.parametrize("kind", ["predicted_weight", "composed_significance", "per_source_composed_significance"])
def test_removed_weight_head_trackers_are_unknown(kind: str) -> None:
    with pytest.raises(ValueError, match="unknown kind"):
        TrackerBuilder({"old": {"kind": kind}}).build()


# --------------------------------------------------------------------------------------
# the two log-ratio tests
# --------------------------------------------------------------------------------------

_BINARY = {"sig": 0, "bkg": 1}
_BINARY_GROUPS = {"sig_vs_bkg": {"signal": ["sig"], "background": ["bkg"]}}


def _binary_toy(
    n: int, seed: int, log_odds_scale: float = 1.0, signal_weight_scale: float = 1.0
) -> tuple[torch.Tensor, SourceBatchView]:
    """Signal `x ~ N(1, 1)` against background `x ~ N(-1, 1)`, so `D = log p_S / p_B = 2x`.

    The composed logits `[L, 0]` hold the right `L = D + c` with `c = log Y_S / Y_B`, unless `log_odds_scale`
    stretches `D` or `signal_weight_scale` changes the signal weights the posterior does not know about.
    """
    generator = torch.Generator().manual_seed(seed)
    x = torch.cat([torch.randn(n, generator=generator) + 1.0, torch.randn(n, generator=generator) - 1.0])
    y = torch.cat([torch.zeros(n), torch.ones(n)])

    signal_weight, background_weight = 1.0e-3, 2.0
    c = math.log(signal_weight / background_weight)
    w = torch.cat([torch.full((n,), signal_weight * signal_weight_scale), torch.full((n,), background_weight)])

    log_odds = log_odds_scale * 2.0 * x.double() + c
    logits = torch.stack([log_odds, torch.zeros_like(log_odds)], dim=1)
    return logits, make_view(y=y, w=w, metadata={"x": x})


def _linearity(**kwargs: Any) -> LogRatioLinearityTrackerTask:
    tracker = LogRatioLinearityTrackerTask(signal_groups=_BINARY_GROUPS, classes=_BINARY, **kwargs)
    tracker.remove_priors = True
    tracker.bind_source_names({0: "Run2"})
    return tracker


def _reweighting(**kwargs: Any) -> LogRatioReweightingTrackerTask:
    histograms = {"x": {"bins": 20, "range": [-3.0, 5.0]}}
    tracker = LogRatioReweightingTrackerTask(
        signal_groups=_BINARY_GROUPS, classes=_BINARY, histograms=histograms, plot=True, **kwargs
    )
    tracker.remove_priors = True
    tracker.bind_source_names({0: "Run2"})
    return tracker


def test_linearity_of_a_right_log_ratio() -> None:
    tracker = _linearity()
    logits, view = _binary_toy(200_000, seed=0)
    tracker.update(logits, view)

    chi2ndf = float(tracker.compute()["linearity_chi2ndf_sig_vs_bkg_Run2"])
    result = tracker._cached[("Run2", "sig_vs_bkg")]

    assert 0.3 < chi2ndf < 2.5
    assert result["slope"] == pytest.approx(1.0, abs=0.03)


def test_linearity_merges_bins_until_both_sides_have_enough_events() -> None:
    """With 100 events per class no single bin of `L` holds 10 events of both sides, so neighbouring
    bins add up, and every merged bin reaches the threshold on both sides."""
    tracker = _linearity()
    logits, view = _binary_toy(100, seed=11)
    tracker.update(logits, view)
    tracker.compute()

    result = tracker._cached[("Run2", "sig_vs_bkg")]
    assert len(result["d"]) >= 2
    assert np.all(np.diff(result["d"]) > 0.0)
    # equal weights per class: sigma^2 = 1 / n_S + 1 / n_B, at most 2 / 10 with both sides at the threshold
    assert np.all(result["sigma"] <= math.sqrt(2.0 / tracker.neff_threshold) + 1e-9)


@pytest.mark.parametrize(("log_odds_scale", "signal_weight_scale"), [(0.5, 1.0), (1.0, 1.2)])
def test_linearity_finds_a_wrong_log_ratio(log_odds_scale: float, signal_weight_scale: float) -> None:
    """A stretched `D`, or signal weights the posterior does not know about (a wrong `c`)."""
    tracker = _linearity()
    logits, view = _binary_toy(200_000, seed=0, log_odds_scale=log_odds_scale, signal_weight_scale=signal_weight_scale)
    tracker.update(logits, view)

    assert float(tracker.compute()["linearity_chi2ndf_sig_vs_bkg_Run2"]) > 10.0


def test_linearity_per_source_and_per_group() -> None:
    """Three classes, one group per background class against the signal, two sources."""
    groups = {
        "sig_vs_bkg1": {"signal": ["sig"], "background": ["bkg1"]},
        "sig_vs_bkg2": {"signal": ["sig"], "background": ["bkg2"]},
    }
    tracker = LogRatioLinearityTrackerTask(signal_groups=groups, classes=_CLASSES)
    tracker.remove_priors = True
    tracker.bind_source_names({0: "Run2", 1: "Run3"})

    generator = torch.Generator().manual_seed(1)
    means = torch.tensor([1.0, -1.0, -3.0])
    for source in (0, 1):
        y = torch.arange(_K).repeat_interleave(50_000)
        x = torch.randn(y.shape[0], generator=generator) + means[y]
        # composed logits log(Y_k p_k(x)) with unit weights: the Gaussian log densities
        logits = -0.5 * (x.view(-1, 1) - means.view(1, -1)) ** 2
        tracker.update(logits, make_view(y=y, w=torch.ones(y.shape[0]), source_index=source))

    out = tracker.compute()
    assert set(out) == {
        "linearity_chi2ndf_sig_vs_bkg1_Run2",
        "linearity_chi2ndf_sig_vs_bkg2_Run2",
        "linearity_chi2ndf_sig_vs_bkg1_Run3",
        "linearity_chi2ndf_sig_vs_bkg2_Run3",
    }
    for value in out.values():
        assert 0.3 < float(value) < 2.5


def test_linearity_state_does_not_grow_and_two_batches_fill_as_one() -> None:
    logits, view = _binary_toy(20_000, seed=2)

    one = _linearity()
    one.update(logits, view)

    two = _linearity()
    half = 20_000
    for part in (slice(0, half), slice(half, 2 * half)):
        part_view = make_view(y=view.y[part], w=view.w[part])
        two.update(logits[part], part_view)

    assert one._histogram.shape == (1, 1, 2, 2, one.log_odds_bins + 2)
    assert torch.allclose(one._histogram, two._histogram)
    assert torch.allclose(one._background_exp, two._background_exp)


def test_reweighting_needs_remove_priors() -> None:
    histograms = {"x": {"bins": 20, "range": [-3.0, 5.0]}}
    tracker = LogRatioReweightingTrackerTask(signal_groups=_BINARY_GROUPS, classes=_BINARY, histograms=histograms)
    with pytest.raises(ValueError, match="remove_priors"):
        tracker.bind_source_names({0: "Run2"})


def _uncorrected_linearity(**kwargs: Any) -> LogRatioLinearityTrackerTask:
    tracker = LogRatioLinearityTrackerTask(signal_groups=_BINARY_GROUPS, classes=_BINARY, **kwargs)
    tracker.bind_source_names({0: "Run2"})
    return tracker


def test_linearity_fits_the_shift_of_the_classifier_alone() -> None:
    """The classifier alone holds its own class priors: a right `D` shifted by a constant passes,
    and the fitted shift is that constant."""
    tracker = _uncorrected_linearity()
    logits, view = _binary_toy(200_000, seed=0)
    logits[:, 0] += 3.0
    tracker.update(logits, view)

    chi2ndf = float(tracker.compute()["linearity_chi2ndf_sig_vs_bkg_Run2"])
    result = tracker._cached[("Run2", "sig_vs_bkg")]

    assert 0.3 < chi2ndf < 2.5
    assert result["shift"] == pytest.approx(3.0, abs=0.02)
    assert result["slope"] == pytest.approx(1.0, abs=0.03)


def test_linearity_of_the_classifier_alone_finds_a_stretched_log_ratio() -> None:
    tracker = _uncorrected_linearity()
    logits, view = _binary_toy(200_000, seed=0, log_odds_scale=0.5)
    tracker.update(logits, view)

    assert float(tracker.compute()["linearity_chi2ndf_sig_vs_bkg_Run2"]) > 10.0


def test_corrected_linearity_keeps_the_shift_fixed() -> None:
    tracker = _linearity()
    logits, view = _binary_toy(200_000, seed=0)
    logits[:, 0] += 3.0
    tracker.update(logits, view)

    assert float(tracker.compute()["linearity_chi2ndf_sig_vs_bkg_Run2"]) > 10.0
    assert tracker._cached[("Run2", "sig_vs_bkg")]["shift"] is None


def test_linearity_on_event_counts_ignores_the_weights() -> None:
    """The logits `[2x, 0]` hold the log-ratio of the event counts. The signal weights `e^(x/2)` move the
    MC-weighted signal to `N(1.5, 1)`, so the counts give the line and the weights do not."""
    generator = torch.Generator().manual_seed(5)
    n = 200_000
    x = torch.cat([torch.randn(n, generator=generator) + 1.0, torch.randn(n, generator=generator) - 1.0])
    y = torch.cat([torch.zeros(n), torch.ones(n)])
    w = torch.cat([torch.exp(0.5 * x[:n]), torch.ones(n)])
    logits = torch.stack([2.0 * x.double(), torch.zeros(2 * n, dtype=torch.float64)], dim=1)

    counts = _uncorrected_linearity(weighted=False)
    weighted = _uncorrected_linearity()
    for tracker in (counts, weighted):
        tracker.update(logits, make_view(y=y, w=w))

    chi2ndf = float(counts.compute()["linearity_chi2ndf_sig_vs_bkg_Run2_counts"])
    assert 0.3 < chi2ndf < 2.5
    assert counts._cached[("Run2", "sig_vs_bkg")]["shift"] is None
    assert float(weighted.compute()["linearity_chi2ndf_sig_vs_bkg_Run2"]) > 10.0


def test_linearity_on_event_counts_needs_the_classifier_alone() -> None:
    tracker = LogRatioLinearityTrackerTask(signal_groups=_BINARY_GROUPS, classes=_BINARY, weighted=False)
    tracker.remove_priors = True
    with pytest.raises(ValueError, match="weighted: false"):
        tracker.bind_source_names({0: "Run2"})


class _CountRecorder:
    def __init__(self, name: str, remove_class_weights: bool, seen: dict[str, torch.Tensor]) -> None:
        self.kind = "LogRatioLinearity"
        self.name = name
        self.remove_class_weights = remove_class_weights
        self.seen = seen

    def update(self, logits: torch.Tensor, view: SourceBatchView) -> None:
        self.seen[self.name] = logits


def test_trainer_removes_the_auto_class_weights_for_the_count_trackers() -> None:
    """The count tracker reads `z - log a_sk` of its source, `-inf` for a class without events in the source."""
    seen: dict[str, torch.Tensor] = {}
    trackers = [_CountRecorder("plain", False, seen), _CountRecorder("counts", True, seen)]
    classifier = ClassificationTask(n_classes=_K, per_source_class_weight=[[2.0, 0.5, 1.0], [4.0, 0.0, 1.0]])
    runner = TrackerRunner(trackers, [classifier])  # type: ignore[arg-type]

    logits = {"classification": torch.randn(2, _K)}
    for source_index, class_weight in enumerate(([2.0, 0.5, 1.0], [4.0, 1.0, 1.0])):
        runner.update(logits, make_view(y=torch.tensor([0, 2]), w=torch.ones(2), source_index=source_index))

        expected = logits["classification"] - torch.log(torch.tensor(class_weight))
        if source_index == 1:
            expected[:, 1] = float("-inf")
        assert torch.equal(seen["plain"], logits["classification"])
        assert torch.equal(seen["counts"], expected)


def test_trainer_removes_the_manual_class_weights_for_the_count_trackers() -> None:
    seen: dict[str, torch.Tensor] = {}
    weight = torch.tensor([2.0, 0.5, 1.0])
    classifier = ClassificationTask(n_classes=_K, loss_params={"weight": weight})

    view = make_view(y=torch.tensor([0, 2]), w=torch.ones(2))
    logits = {"classification": torch.randn(2, _K)}
    TrackerRunner([_CountRecorder("counts", True, seen)], [classifier]).update(logits, view)  # type: ignore[list-item]

    assert torch.equal(seen["counts"], logits["classification"] - torch.log(weight))


def test_counts_linearity_of_a_class_weighted_classifier() -> None:
    """The background holds two classes in a 5:1 mix. `class_weights: auto` gives them to the classifier 1:1,
    so its log-odds miss the counts until the trainer removes the class weights."""
    counts = (20_000, 100_000, 20_000)
    means = torch.tensor([1.0, -1.0, -3.0])
    generator = torch.Generator().manual_seed(6)
    y = torch.cat([torch.full((n,), k) for k, n in enumerate(counts)])
    x = torch.randn(y.shape[0], generator=generator) + means[y]
    view = make_view(y=y, w=torch.ones(y.shape[0]))

    # the class-balanced posterior: the Gaussian log densities, every class with the same share
    logits = -0.5 * (x.view(-1, 1) - means.view(1, -1)) ** 2
    classifier = ClassificationTask(n_classes=_K, per_source_class_weight=[[1.0 / n for n in counts]])

    corrected = LogRatioLinearityTrackerTask(signal_groups=_GROUPS, classes=_CLASSES, weighted=False)
    raw = LogRatioLinearityTrackerTask(signal_groups=_GROUPS, classes=_CLASSES, weighted=False)
    for tracker in (corrected, raw):
        tracker.bind_source_names({0: "Run2"})

    TrackerRunner([corrected], [classifier]).update({"classification": logits}, view)
    raw.update(logits, view)

    assert 0.3 < float(corrected.compute()["linearity_chi2ndf_grp_Run2_counts"]) < 2.5
    assert float(raw.compute()["linearity_chi2ndf_grp_Run2_counts"]) > 10.0


def test_linearity_plots(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    tracker = _linearity(plot=True)
    logits, view = _binary_toy(20_000, seed=3)
    tracker.update(logits, view)
    tracker.compute()
    tracker.plot(str(tmp_path), postfix="val")

    written = {path.name for path in tmp_path.glob("*.pdf")}
    assert written == {"linearity_sig_vs_bkg_Run2_val.pdf", "linearity_residual_sig_vs_bkg_Run2_val.pdf"}


def test_reweighted_signal_reproduces_the_background() -> None:
    tracker = _reweighting()
    logits, view = _binary_toy(200_000, seed=4)
    tracker.update(logits, view)
    tracker.compute()

    (page,) = tracker._cached[("Run2", "sig_vs_bkg")]
    filled = page["background"] > 0.0
    ratio = page["reweighted"][filled] / page["background"][filled]
    error = ratio * np.sqrt(
        (page["reweighted_error"][filled] / page["reweighted"][filled]) ** 2
        + (page["background_error"][filled] / page["background"][filled]) ** 2
    )

    assert np.all(np.abs(ratio - 1.0) < 5.0 * error)


def test_reweighting_respects_the_d_window() -> None:
    """With the window above every event nothing fills, with the window open the background is complete."""
    logits, view = _binary_toy(10_000, seed=5)

    closed = _reweighting(d_range=[100.0, None])
    closed.update(logits, view)
    closed.compute()
    (page,) = closed._cached[("Run2", "sig_vs_bkg")]
    assert page["background"].sum() == 0.0 and page["reweighted"].sum() == 0.0

    opened = _reweighting(d_range=[None, None], neff_threshold=0.0)
    opened.update(logits, view)
    opened.compute()
    (page,) = opened._cached[("Run2", "sig_vs_bkg")]
    inside = (view.metadata["x"] >= -3.0) & (view.metadata["x"] < 5.0) & (view.y == 1)
    assert page["background"].sum() == pytest.approx(float(view.w[inside].double().sum()))


def test_reweighting_drops_the_bins_where_the_signal_is_too_thin() -> None:
    """Far into the background a few signal events cannot stand in for it, so those bins of `L` are dropped
    on both sides, and what is left closes."""
    logits, view = _binary_toy(2000, seed=12)
    pages = {}
    for threshold in (0.0, 10.0):
        tracker = _reweighting(d_range=[None, None], neff_threshold=threshold)
        tracker.update(logits, view)
        tracker.compute()
        (pages[threshold],) = tracker._cached[("Run2", "sig_vs_bkg")]

    kept = pages[10.0]
    assert kept["background"].sum() < 0.8 * pages[0.0]["background"].sum()
    assert kept["reweighted"].sum() == pytest.approx(kept["background"].sum(), rel=0.05)


def test_reweighting_object_field_fills_once_per_object() -> None:
    histograms = {"el_pt": {"bins": 4, "range": [0.0, 4.0]}}
    tracker = LogRatioReweightingTrackerTask(
        signal_groups=_BINARY_GROUPS,
        classes=_BINARY,
        histograms=histograms,
        plot=True,
        d_range=[None, None],
        neff_threshold=0.0,
    )
    tracker.remove_priors = True
    tracker.bind_source_names({0: "Run2"})

    # background events with 2, 0, 1, 1 and 1 electrons, two of them with a negative and a zero weight, and a signal
    # event without electrons, which sets c, then two filler rows
    el_pt = torch.tensor([0.5, 1.5, 2.5, 0.5, 3.5, 3.5, 3.5])
    inputs = ModelInputs({"el": ModalityInputs({"el_pt": el_pt}, cu_seqlens=torch.tensor([0, 2, 2, 3, 4, 5, 5]))})
    weights = torch.tensor([1.0, 2.0, 4.0, -0.5, 0.0, 1.0])
    view = make_view(y=torch.tensor([1, 1, 1, 1, 1, 0]), w=weights, inputs=inputs)
    tracker.update(torch.zeros(6, 2), view)
    tracker.compute()

    (page,) = tracker._cached[("Run2", "sig_vs_bkg")]
    assert page["background"].tolist() == [0.5, 1.0, 4.0, 0.0]


def test_reweighting_missing_field_lists_the_fields() -> None:
    tracker = _reweighting()
    view = make_view(y=torch.zeros(2), w=torch.ones(2), metadata={"mll": torch.ones(2)})

    with pytest.raises(KeyError, match=r"no source has the histogram field 'x'.*mll"):
        tracker.update(torch.zeros(2, 2), view)


def test_reweighting_leaves_out_a_field_that_a_source_lacks() -> None:
    tracker = LogRatioReweightingTrackerTask(
        signal_groups=_BINARY_GROUPS,
        classes=_BINARY,
        histograms={field: {"bins": 20, "range": [-3.0, 5.0]} for field in ("x", "z")},
        plot=True,
    )
    tracker.remove_priors = True
    tracker.bind_source_names({0: "Run2", 1: "Run3"})

    # only Run3 has `z`
    logits, run2 = _binary_toy(1000, seed=7)
    run3 = make_view(y=run2.y, w=run2.w, source_index=1, metadata={"x": run2.metadata["x"], "z": run2.metadata["x"]})
    for view in (run2, run3):
        tracker.update(logits, view)

    tracker.compute()

    fields = {source: [page["xlabel"] for page in pages] for (source, _), pages in tracker._cached.items()}
    assert fields == {"Run2": ["x"], "Run3": ["x", "z"]}


def test_reweighting_plots(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    tracker = _reweighting()
    logits, view = _binary_toy(20_000, seed=6)
    tracker.update(logits, view)
    tracker.compute()
    tracker.plot(str(tmp_path), postfix="val")

    assert {path.name for path in tmp_path.glob("*.pdf")} == {"reweighting_sig_vs_bkg_Run2_val.pdf"}


# --------------------------------------------------------------------------------------
# the weight pull
# --------------------------------------------------------------------------------------

_MEANS = [2.0, 1.0, 0.5]


def _weight_pull(plot: bool = False) -> Any:
    config = {"weight_pull": {"kind": "WeightPull", "task": "weight_reg", "classes": list(_CLASSES), "plot": plot}}
    (tracker,) = TrackerBuilder(config).build()
    tracker.bind_tasks(
        [
            ClassificationTask(n_classes=_K, per_source_class_weight=_PSCW),
            MeanWeightRegressionTask(n_classes=_K, standardize_by_z=False, task_name="weight_reg"),
        ]
    )
    tracker.bind_source_names({0: "Run2", 1: "Run3"})
    return tracker


def _weight_toy(n: int, seed: int, source_index: int = 0, scale: float = 1.0) -> tuple[torch.Tensor, SourceBatchView]:
    """`n` events per class with `w ~ N(mean_k, 1)`, so a part of them is negative, and a head that learned
    `scale * mean_k`."""
    generator = torch.Generator().manual_seed(seed)
    y = torch.arange(_K).repeat_interleave(n)
    means = torch.tensor(_MEANS)
    w = means[y] + torch.randn(_K * n, generator=generator)
    logits = (scale * means).expand(_K * n, _K)
    return logits, make_view(y=y, w=w, source_index=source_index)


def test_weight_pull_of_a_right_head() -> None:
    tracker = _weight_pull()
    logits, view = _weight_toy(50_000, seed=0)
    tracker.update(logits, view)
    out = tracker.compute()

    assert set(out) == {"weight_yield_error_Run2"}
    for row in tracker._cached["Run2"]:
        assert abs(row["pull"]) < 4.0
        assert row["learned"] == pytest.approx(row["actual"], abs=0.02)
        # the offset is within about 4 statistical errors of the MC mean
        assert abs(row["offset"]) < 4.0 * row["offset_error"]


def test_weight_pull_finds_a_biased_head() -> None:
    """A head 5% too high: offsets of +0.05, and the yield shares are the excess over the yield of all classes."""
    tracker = _weight_pull()
    logits, view = _weight_toy(50_000, seed=1, scale=1.05)
    tracker.update(logits, view)
    out = tracker.compute()

    total = view.w.double().sum().item()
    excess = []
    for k, row in enumerate(tracker._cached["Run2"]):
        assert row["pull"] > 4.0
        # the learned mean is the float32 head output, 1.05 * mean_k
        learned = logits[0, k].double().item()
        sum_w = view.w.double()[view.y == k].sum().item()
        assert row["offset"] == pytest.approx(learned * 50_000 / sum_w - 1.0, rel=1e-6)
        excess.append(learned * 50_000 - sum_w)
        assert row["yield_share"] == pytest.approx(excess[-1] / total, rel=1e-6)

    assert out["weight_yield_error_Run2"].item() == pytest.approx(sum(abs(e) for e in excess) / total, rel=1e-6)


def test_weight_pull_of_a_source_without_a_class() -> None:
    config = {"weight_pull": {"kind": "WeightPull", "task": "weight_reg", "classes": list(_CLASSES)}}
    tracker: Any = TrackerBuilder(config).build()[0]
    valid = [[True, False, True]]
    tracker.bind_tasks(
        [
            MeanWeightRegressionTask(
                n_classes=_K, z_per_source_class=_Z[:1], z_per_source_class_valid=valid, task_name="weight_reg"
            )
        ]
    )
    tracker.bind_source_names({0: "Run2"})

    _, view = _weight_toy(100, seed=3)
    keep = view.y != 1
    tracker.update(torch.ones(200, _K), make_view(y=view.y[keep], w=view.w[keep]))
    tracker.compute()

    assert [(row["label"], round(row["learned"], 6)) for row in tracker._cached["Run2"]] == [
        ("sig", 0.5),
        ("bkg2", 2.0),
    ]


def test_weight_pull_per_source_and_plots(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    tracker = _weight_pull(plot=True)
    for source_index in (0, 1):
        logits, view = _weight_toy(1_000, seed=2 + source_index, source_index=source_index)
        tracker.update(logits, view)

    assert set(tracker.compute()) == {"weight_yield_error_Run2", "weight_yield_error_Run3"}

    tracker.plot(str(tmp_path), postfix="val")
    assert {path.name for path in tmp_path.glob("*.pdf")} == {
        "weight_offset_Run2_val.pdf",
        "weight_offset_Run3_val.pdf",
        "weight_pull_Run2_val.pdf",
        "weight_pull_Run3_val.pdf",
        "weight_yield_Run2_val.pdf",
        "weight_yield_Run3_val.pdf",
    }


def test_weight_pull_needs_the_weight_head() -> None:
    (tracker,) = TrackerBuilder({"weight_pull": {"kind": "WeightPull", "classes": list(_CLASSES)}}).build()
    with pytest.raises(ValueError, match="set `task`"):
        tracker.bind_tasks(_tasks())

    (tracker,) = TrackerBuilder(
        {"weight_pull": {"kind": "WeightPull", "task": "classification", "n_classes": _K}}
    ).build()
    with pytest.raises(ValueError, match="not a WeightHead"):
        tracker.bind_tasks(_tasks())
