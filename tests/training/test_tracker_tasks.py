import pytest
import torch
from seesawml.monitoring.tracker_tasks import (
    BinaryConfusionMatrixTrackerTask,
    BinaryROCTrackerTask,
    MulticlassAccuracyTrackerTask,
    MulticlassAUROCTrackerTask,
    MulticlassConfusionMatrixTrackerTask,
)
from seesawml.monitoring.trackers import TrackerBuilder, TrackerTask, build_trackers
from seesawml.registry import TRACKER_REGISTRY, register_tracker


class _View:
    def __init__(self, y: torch.Tensor, source_id: int = 0):
        self.y = y
        self.w = torch.ones_like(y, dtype=torch.float32)
        self.source_ids = torch.full_like(y, source_id, dtype=torch.long)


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
