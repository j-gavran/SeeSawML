r"""ComposedSignificanceTrackerTask: the checkpoint monitor scores what deploys.

The tracker mirrors the InferenceWrapper composition per batch -- per-(source, class)
class-weight tilt removed, MDN conditional means multiplied in, floored -- and feeds the
quantile-binned Asimov machinery. It consumes the FULL per-task logits dict
(`needs_all_logits`), dispatched by `UnifiedLightningModule._update_trackers`.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from seesawml.models.tasks.classification import ClassificationTask
from seesawml.models.tasks.weight_regression_mdn import MDNWeightRegressionTask
from seesawml.monitoring.weight_regression_trackers import (
    ComposedSignificanceTrackerTask,
    PerSourceComposedSignificanceTrackerTask,
)

_K = 3
_PSCW = [[2.0, 0.5, 1.0], [4.0, 0.25, 1.0]]
_LAMBDA = [[0.5, 1.0, 2.0], [0.6, 1.2, 2.4]]
_CLASSES = {"sig": 0, "bkg1": 1, "bkg2": 2}
_GROUPS = {"grp": {"signal": ["sig"], "background": ["bkg1", "bkg2"]}}


class _View:
    def __init__(self, y: torch.Tensor, w: torch.Tensor, source_name_index: int = 0) -> None:
        self.y = y.long()
        self.w = w.float()
        self.inputs: dict = {}
        self.source_name_indices = torch.full_like(self.y, source_name_index, dtype=torch.long)


class _Model:
    def __init__(self) -> None:
        self.tasks = [
            ClassificationTask(n_classes=_K, per_source_class_weight=_PSCW),
            MDNWeightRegressionTask(
                n_classes=_K,
                n_components=2,
                sigma_eps=1e-6,
                task_name="weight_reg",
                lambda_per_source_class=_LAMBDA,
            ),
        ]


def _tracker(**overrides) -> ComposedSignificanceTrackerTask:
    kwargs: dict[str, Any] = dict(signal_groups=_GROUPS, classes=_CLASSES, weight_task="weight_reg", n_bins=10)
    kwargs.update(overrides)
    tracker = ComposedSignificanceTrackerTask(**kwargs)
    tracker.bound_task = "classification"
    tracker.bind_model(_Model())
    return tracker


def test_needs_all_logits_flag() -> None:
    assert ComposedSignificanceTrackerTask.needs_all_logits is True


def test_update_composes_physical_posterior() -> None:
    torch.manual_seed(0)
    tracker = _tracker()
    model = _Model()
    weight_task = model.tasks[1]

    B = 32
    cls_logits = torch.randn(B, _K)
    w_logits = torch.randn(B, _K * 2 * 3) * 0.3
    view = _View(y=torch.randint(0, _K, (B,)), w=torch.rand(B), source_name_index=1)

    tracker.update({"classification": cls_logits, "weight_reg": w_logits}, view)

    # manual composition with source row 1
    q_logits = cls_logits - torch.log(torch.tensor(_PSCW[1]))
    w_bar = weight_task.predicted_weight_all(w_logits, view.source_name_indices)
    floor = 1.0e-4 * torch.tensor(_LAMBDA)[view.source_name_indices]
    expected = torch.softmax(q_logits + torch.log(torch.clamp(w_bar, min=floor)), dim=-1)

    assert torch.allclose(tracker._probs_chunks[0], expected, atol=1e-6)


def test_compute_emits_significance_and_floored_fraction() -> None:
    torch.manual_seed(1)
    tracker = _tracker()

    B = 256
    cls_logits = torch.randn(B, _K)
    # separate signal a bit so Z is nonzero
    y = torch.randint(0, _K, (B,))
    cls_logits[y == 0, 0] += 2.0
    w_logits = torch.randn(B, _K * 2 * 3) * 0.3
    view = _View(y=y, w=torch.rand(B) + 0.1)

    tracker.update({"classification": cls_logits, "weight_reg": w_logits}, view)
    out = tracker.compute()

    assert "integrated_grp" in out
    assert torch.isfinite(out["integrated_grp"])
    assert out["integrated_grp"] > 0
    assert "floored_fraction" in out
    assert 0.0 <= out["floored_fraction"].item() <= 1.0


def test_unbound_model_raises_on_update() -> None:
    tracker = ComposedSignificanceTrackerTask(signal_groups=_GROUPS, classes=_CLASSES)
    view = _View(y=torch.zeros(1), w=torch.ones(1))
    with pytest.raises(RuntimeError, match="bind_model"):
        tracker.update({"classification": torch.zeros(1, _K)}, view)


def test_bind_model_missing_weight_task_raises() -> None:
    class _NoWeight:
        tasks = [ClassificationTask(n_classes=_K, per_source_class_weight=_PSCW)]

    tracker = ComposedSignificanceTrackerTask(signal_groups=_GROUPS, classes=_CLASSES, weight_task="weight_reg")
    with pytest.raises(ValueError, match="'weight_reg' is not on this model"):
        tracker.bind_model(_NoWeight())


def test_bind_model_missing_classifier_task_raises() -> None:
    class _NoClassifier:
        tasks = [
            MDNWeightRegressionTask(
                n_classes=_K,
                n_components=2,
                task_name="weight_reg",
                lambda_per_source_class=[_LAMBDA[0]],
            )
        ]

    tracker = ComposedSignificanceTrackerTask(signal_groups=_GROUPS, classes=_CLASSES, weight_task="weight_reg")
    tracker.bound_task = "classification"
    with pytest.raises(ValueError, match="Task 'classification' is not on this model"):
        tracker.bind_model(_NoClassifier())


def test_trainer_dispatch_passes_full_dict() -> None:
    """`_update_trackers` hands needs_all_logits trackers the whole per-task dict."""
    from seesawml.training.unified import UnifiedLightningModule

    tracker = _tracker()
    seen: list = []
    original = tracker.update

    def _spy(logits: Any, view: Any) -> Any:
        seen.append(type(logits))
        return original(logits, view)

    tracker.update = _spy  # type: ignore[method-assign, assignment]

    class _Shim:
        trackers = [tracker]
        _tracker_composition: dict = {}

        def _resolve_tracker_task_name(self, t):
            raise AssertionError("must not resolve a single task for needs_all_logits trackers")

    view = _View(y=torch.randint(0, _K, (4,)), w=torch.rand(4))
    logits = {"classification": torch.randn(4, _K), "weight_reg": torch.randn(4, _K * 2 * 3)}
    UnifiedLightningModule._update_trackers(_Shim(), logits, view)  # type: ignore[arg-type]

    assert seen == [dict]


def test_trainer_dispatch_composes_for_classifier_trackers() -> None:
    """Only the trackers with `remove_priors` read the composed logits, the others the classifier logits."""
    from seesawml.models.tasks.weight_head import WeightRegressionManager
    from seesawml.training.unified import UnifiedLightningModule

    manager = WeightRegressionManager(_Model().tasks, "classification", "weight_reg", 1.0e-4)
    seen: dict[str, torch.Tensor] = {}

    class _Recorder:
        def __init__(self, kind: str, name: str, remove_priors: bool) -> None:
            self.kind = kind
            self.name = name
            self.remove_priors = remove_priors
            self.bound_task = "classification"

        def update(self, logits: torch.Tensor, view: Any) -> None:
            seen[self.name] = logits

    class _Shim:
        trackers = [
            _Recorder("MulticlassConfusionMatrix", "plain", False),
            _Recorder("MulticlassConfusionMatrix", "corrected", True),
            _Recorder("BinaryROC", "binary", True),
        ]
        _tracker_composition = {"classification": manager}
        _convert_binary_logits = UnifiedLightningModule._convert_binary_logits

        def _resolve_tracker_task_name(self, tracker: Any) -> str:
            return tracker.bound_task

    view = _View(y=torch.randint(0, _K, (4,)), w=torch.rand(4))
    logits = {"classification": torch.randn(4, _K), "weight_reg": torch.randn(4, _K * 2 * 3)}
    UnifiedLightningModule._update_trackers(_Shim(), logits, view)  # type: ignore[arg-type]

    composed = manager(logits, view.source_name_indices)
    assert torch.equal(seen["plain"], logits["classification"])
    assert torch.allclose(seen["corrected"], composed)
    # a `Binary*` tracker reads one logit, the log-odds of class 1 against class 0
    assert torch.allclose(seen["binary"], composed[:, 1:] - composed[:, :1])


def test_flush_gives_corrected_metrics_their_own_keys() -> None:
    """Two copies of a tracker, one with `remove_priors`, log under different keys."""
    from seesawml.monitoring.tracker_tasks import BackgroundRejectionTrackerTask
    from seesawml.training.unified import UnifiedLightningModule

    groups = {"grp": {"signal": ["sig"], "background": ["bkg1", "bkg2"]}}
    plain = BackgroundRejectionTrackerTask(signal_groups=groups, classes=_CLASSES, name="rej")
    corrected = BackgroundRejectionTrackerTask(signal_groups=groups, classes=_CLASSES, name="rej_corrected")
    corrected.remove_priors = True

    logged: dict[str, object] = {}

    class _Shim:
        trackers = [plain, corrected]
        plot_dir = None
        current_epoch = 0
        global_step = 0

        class trainer:
            is_global_zero = True

        def log(self, key, value, **kwargs):
            logged[key] = value

    y = torch.tensor([0, 0, 1, 1, 2, 2])
    view = _View(y=y, w=torch.ones(6))
    for tracker in (plain, corrected):
        tracker.update(torch.randn(6, _K), view)

    UnifiedLightningModule._flush_trackers(_Shim(), "val")  # type: ignore[arg-type]

    assert "val_metrics/rej_eff50_grp" in logged
    assert "val_metrics/rej_eff50_grp_corrected" in logged


def test_primary_metric_keeps_monitorable_key() -> None:
    """Single signal group: the headline Z collapses to `val_metrics/<name>` even though
    `floored_fraction` is logged alongside (the checkpoint monitor depends on this)."""
    tracker = _tracker()
    assert tracker.primary_metric == "integrated_grp"

    logged: dict[str, object] = {}

    class _Shim:
        trackers = [tracker]
        plot_dir = None
        current_epoch = 0
        global_step = 0

        class trainer:
            is_global_zero = True

        def log(self, key, value, **kwargs):
            logged[key] = value

    B = 64
    y = torch.randint(0, _K, (B,))
    cls_logits = torch.randn(B, _K)
    cls_logits[y == 0, 0] += 2.0
    view = _View(y=y, w=torch.rand(B) + 0.1)
    tracker.update({"classification": cls_logits, "weight_reg": torch.randn(B, _K * 2 * 3) * 0.3}, view)

    from seesawml.training.unified import UnifiedLightningModule

    UnifiedLightningModule._flush_trackers(_Shim(), "val")  # type: ignore[arg-type]

    assert f"val_metrics/{tracker.task_name}" in logged
    assert "val_metrics/floored_fraction" in logged


# --------------------------------------------------------------------------------------
# per-source variant
# --------------------------------------------------------------------------------------


def _per_source_tracker(**overrides) -> PerSourceComposedSignificanceTrackerTask:
    kwargs: dict[str, Any] = dict(signal_groups=_GROUPS, classes=_CLASSES, weight_task="weight_reg", n_bins=10)
    kwargs.update(overrides)
    tracker = PerSourceComposedSignificanceTrackerTask(**kwargs)
    tracker.bound_task = "classification"
    tracker.bind_model(_Model())
    tracker.bind_source_names({0: "Run2", 1: "Run3"})
    return tracker


def test_per_source_composed_emits_one_key_per_source() -> None:
    """Each era gets its own integrated Z, plus the shared floor diagnostic."""
    tracker = _per_source_tracker()

    torch.manual_seed(0)
    for sid in (0, 1):
        n = 256
        view = _View(y=torch.randint(0, _K, (n,)), w=torch.rand(n) + 0.5, source_name_index=sid)
        tracker.update(
            {"classification": torch.randn(n, _K), "weight_reg": torch.randn(n, _K * 2 * 3)},
            view,
        )

    out = tracker.compute()
    assert {"integrated_grp_Run2", "integrated_grp_Run3", "floored_fraction"} <= set(out)
    for key in ("integrated_grp_Run2", "integrated_grp_Run3"):
        assert torch.isfinite(out[key])


def test_per_source_composed_matches_the_pooled_composition() -> None:
    """Both trackers compose identically -- one source in, the numbers agree."""
    torch.manual_seed(0)
    n = 512
    view = _View(y=torch.randint(0, _K, (n,)), w=torch.rand(n) + 0.5, source_name_index=1)
    logits = {"classification": torch.randn(n, _K), "weight_reg": torch.randn(n, _K * 2 * 3)}

    pooled = _tracker()
    pooled.update(logits, view)
    pooled_out = pooled.compute()

    per_source = _per_source_tracker()
    per_source.update(logits, view)
    per_source_out = per_source.compute()

    assert per_source_out["integrated_grp_Run3"] == pytest.approx(float(pooled_out["integrated_grp"]), rel=1e-6)
    assert per_source_out["floored_fraction"] == pytest.approx(float(pooled_out["floored_fraction"]), rel=1e-9)


def test_per_source_composed_needs_all_logits() -> None:
    assert PerSourceComposedSignificanceTrackerTask.needs_all_logits is True


def test_per_source_composed_plots_per_source(tmp_path) -> None:
    tracker = _per_source_tracker(plot=True)

    torch.manual_seed(0)
    for sid in (0, 1):
        n = 256
        view = _View(y=torch.randint(0, _K, (n,)), w=torch.rand(n) + 0.5, source_name_index=sid)
        tracker.update(
            {"classification": torch.randn(n, _K), "weight_reg": torch.randn(n, _K * 2 * 3)},
            view,
        )

    tracker.compute()
    tracker.plot(str(tmp_path), postfix="val")
    written = {p.name for p in tmp_path.glob("*.pdf")}
    assert any("Run2" in name for name in written)
    assert any("Run3" in name for name in written)


def test_bind_model_composes_a_single_logit_binary_classifier() -> None:
    """A binary ClassificationTask emits ONE logit. Broadcasting it across the two weight
    means would cancel in the softmax, so the manager reads it as `[0, z]` instead."""

    class _Binary:
        tasks = [
            ClassificationTask(n_classes=2),  # output_dim == 1
            MDNWeightRegressionTask(
                n_classes=2, n_components=2, task_name="weight_reg", lambda_per_source_class=[[0.5, 1.0]]
            ),
        ]

    tracker = ComposedSignificanceTrackerTask(
        signal_groups={"grp": {"signal": ["sig"], "background": ["bkg"]}},
        classes={"sig": 0, "bkg": 1},
        weight_task="weight_reg",
    )
    tracker.bound_task = "classification"
    tracker.bind_model(_Binary())

    view = _View(y=torch.tensor([0, 1]), w=torch.ones(2))
    weight_logits = torch.zeros(2, 2 * 2 * 3)
    low = tracker._composed_probs({"classification": torch.full((2, 1), -3.0), "weight_reg": weight_logits}, view)
    high = tracker._composed_probs({"classification": torch.full((2, 1), 3.0), "weight_reg": weight_logits}, view)

    # the classifier logit moves the posterior of class 1, it does not cancel
    assert bool((high[:, 1] > low[:, 1]).all())


def test_update_rejects_a_zero_class_weight() -> None:
    """log() of a zero class weight would poison the composed posterior with -inf."""

    class _BadWeights:
        tasks = [
            ClassificationTask(n_classes=_K, per_source_class_weight=[[1.0, 0.0, 2.0]]),
            MDNWeightRegressionTask(
                n_classes=_K, n_components=2, task_name="weight_reg", lambda_per_source_class=[_LAMBDA[0]]
            ),
        ]

    tracker = ComposedSignificanceTrackerTask(signal_groups=_GROUPS, classes=_CLASSES, weight_task="weight_reg")
    tracker.bound_task = "classification"
    tracker.bind_model(_BadWeights())
    view = _View(y=torch.zeros(2), w=torch.ones(2))
    logits = {"classification": torch.zeros(2, _K), "weight_reg": torch.zeros(2, _K * 2 * 3)}
    with pytest.raises(ValueError, match="undefined"):
        tracker.update(logits, view)


def test_composition_eps_must_be_finite() -> None:
    """`nan <= 0` is False -- a sign-only guard accepted nan/inf composition_eps."""
    for bad in (float("nan"), float("inf")):
        tracker = ComposedSignificanceTrackerTask(
            signal_groups=_GROUPS, classes=_CLASSES, weight_task="weight_reg", composition_eps=bad
        )
        tracker.bound_task = "classification"
        with pytest.raises(ValueError, match="finite"):
            tracker.bind_model(_Model())
