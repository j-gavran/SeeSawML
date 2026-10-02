from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
from seesawml.models.tasks.classification import ClassificationTask
from seesawml.models.tasks.weight_regression import MeanWeightRegressionTask
from seesawml.models.tasks.weight_regression_mdn import MDNWeightRegressionTask
from seesawml.monitoring.weight_regression_trackers import PredictedWeightTrackerTask


class _View:
    def __init__(self, y: torch.Tensor, w: torch.Tensor, source: torch.Tensor | int = 0) -> None:
        self.y = y.long()
        self.w = w
        self.inputs: dict[str, torch.Tensor] = {}
        self.source_name_indices = torch.full_like(self.y, int(source)) if isinstance(source, int) else source.long()


class _Model:
    def __init__(self, *tasks: Any) -> None:
        self.tasks = list(tasks)


def _mean_tracker(
    *,
    nll: bool = True,
    plot: bool = False,
) -> tuple[PredictedWeightTrackerTask, MeanWeightRegressionTask]:
    z = [[2.0, 5.0], [3.0, 7.0]]
    task = MeanWeightRegressionTask(
        n_classes=2,
        task_name="weight_reg",
        nll=nll,
        z_per_class=z[0],
        z_per_source_class=z,
    )
    tracker = PredictedWeightTrackerTask(
        classes=["a", "b"],
        n_sources=2,
        n_bins=8,
        plot=plot,
    )
    tracker.bound_task = "weight_reg"
    tracker.bind_model(_Model(task))
    tracker.bind_source_names({0: "Run2", 1: "Run3"})
    return tracker, task


def _mean_batch() -> tuple[torch.Tensor, _View, np.ndarray, np.ndarray]:
    y = torch.tensor([0, 0, 0, 1, 1, 1])
    source = torch.zeros_like(y)
    target_std = np.array([0.5, 1.0, 1.5, 0.8, 1.0, 1.2])
    pred_std = np.array([0.6, 0.9, 1.4, 0.75, 1.05, 1.15])
    z_event = np.where(y.numpy() == 0, 2.0, 5.0)
    weight = torch.tensor(target_std * z_event, dtype=torch.float64)

    means = torch.zeros(6, 2)
    means[torch.arange(6), y] = torch.tensor(pred_std, dtype=torch.float32)
    # Var[W/Z|x,k] = 0.25, so physical modeled variance is 1 for a and 6.25 for b.
    logits = torch.cat([means, torch.full((6, 2), np.log(0.25), dtype=torch.float32)], dim=1)
    return logits, _View(y, weight, source), target_std, pred_std


def test_predicted_weight_uses_only_fixed_float64_sum_states() -> None:
    tracker, _ = _mean_tracker()

    assert tracker._count.shape == (2, 2)
    assert tracker._bin_count.shape == (2, 2, 8)
    assert tracker._pit_hist.shape == (2, 2, 25)
    assert tracker._mdn_predicted_density.shape == (2, 2, 80)
    for state_name in tracker._SOURCE_STATE_NAMES:
        state = getattr(tracker, state_name)
        assert isinstance(state, torch.Tensor)
        assert state.dtype == torch.float64
        assert tracker._reductions[state_name] is not None

    # The deleted implementation retained O(N) cat states. None survive.
    assert not any(isinstance(default, list) for default in tracker._defaults.values())


def test_predicted_weight_epoch_statistics_and_modeled_variance() -> None:
    tracker, _ = _mean_tracker()
    logits, view, target_std, pred_std = _mean_batch()

    # Split the epoch across updates: the statistics must be formed from epoch sums, not averaged batches.
    first = slice(0, 2)
    second = slice(2, None)
    for part in (first, second):
        tracker.update(
            logits[part],
            _View(view.y[part], view.w[part], view.source_name_indices[part]),
        )
    out = tracker.compute()

    for class_index, name in enumerate(("a", "b")):
        mask = view.y.numpy() == class_index
        expected_spread = np.std(pred_std[mask], ddof=0)
        physical_diff = (pred_std[mask] - target_std[mask]) * (2.0 if class_index == 0 else 5.0)
        expected_pull = physical_diff.mean() / (physical_diff.std(ddof=1) / np.sqrt(mask.sum()))

        assert out[f"Run2_pred_spread_{name}"] == pytest.approx(expected_spread)
        assert out[f"Run2_closure_pull_{name}"] == pytest.approx(expected_pull)

    assert out["Run2_modeled_variance_a"] == pytest.approx(1.0)
    assert out["Run2_modeled_variance_b"] == pytest.approx(6.25)
    assert out["Run2_sigma2_b"] == out["Run2_modeled_variance_b"]
    assert out["Run2_max_modeled_variance"] == pytest.approx(6.25)
    assert out["Run2_max_abs_closure_pull"] == pytest.approx(
        max(abs(float(out["Run2_closure_pull_a"])), abs(float(out["Run2_closure_pull_b"])))
    )
    assert torch.isfinite(out["Run2_max_closure_gap"])
    assert "pred_mean" not in out  # the existing tracker deliberately remains per source


def test_predicted_weight_capped_reference_and_target_closure() -> None:
    task = MeanWeightRegressionTask(n_classes=2, task_name="weight_reg", z_per_class=[2.0, 5.0], max_weight_ratio=1.2)
    tracker = PredictedWeightTrackerTask(classes=["a", "b"], n_sources=1, n_bins=8)
    tracker.bound_task = "weight_reg"
    tracker.bind_model(_Model(task))
    tracker.bind_source_names({0: "Run2"})
    logits, view, _, _ = _mean_batch()
    tracker.update(logits[:, :2], view)
    out = tracker.compute()

    # W / Z of class a is [0.5, 1.0, 1.5], the cap at 1.2 makes it [0.5, 1.0, 1.2], class b is not capped
    assert out["Run2_capped_reference_a"] == pytest.approx(2.7 / 3.0)
    assert out["Run2_target_closure_a"] == pytest.approx((0.6 + 0.9 + 1.4) / 2.7)
    assert out["Run2_capped_reference_b"] == pytest.approx(1.0)
    assert out["Run2_target_closure_b"] == pytest.approx((0.75 + 1.05 + 1.15) / 3.0)


def test_predicted_weight_capped_reference_needs_a_cap() -> None:
    tracker, _ = _mean_tracker(nll=False)
    logits, view, _, _ = _mean_batch()
    tracker.update(logits[:, :2], view)

    assert not any("capped_reference" in key or "target_closure" in key for key in tracker.compute())


def test_incomplete_source_row_keeps_true_class_metrics_and_omits_variance() -> None:
    task = MeanWeightRegressionTask(
        n_classes=2,
        task_name="weight_reg",
        nll=True,
        z_per_class=[2.0, 5.0],
        z_per_source_class=[[2.0, 0.0]],
        z_per_source_class_valid=[[True, False]],
    )
    tracker = PredictedWeightTrackerTask(classes=["a", "b"])
    tracker.bound_task = "weight_reg"
    tracker.bind_model(_Model(task))
    tracker.bind_source_names({0: "partial"})

    # Only the valid class occurs as a true class. The head-only closure remains defined,
    # while variance_all correctly rejects the incomplete all-class row.
    y = torch.zeros(3, dtype=torch.long)
    logits = torch.tensor(
        [
            [0.8, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.2, 0.0, 0.0, 0.0],
        ]
    )
    tracker.update(logits, _View(y, torch.tensor([1.5, 2.0, 2.5])))
    out = tracker.compute()

    assert out["partial_closure_a"] == pytest.approx(1.0)
    assert "partial_pred_spread_a" in out
    assert "partial_modeled_variance_a" not in out


def test_predicted_weight_sufficient_statistics_are_additive() -> None:
    logits, view, _, _ = _mean_batch()
    full, _ = _mean_tracker()
    full.update(logits, view)

    left, _ = _mean_tracker()
    right, _ = _mean_tracker()
    left.update(logits[:3], _View(view.y[:3], view.w[:3], view.source_name_indices[:3]))
    right.update(logits[3:], _View(view.y[3:], view.w[3:], view.source_name_indices[3:]))

    # This is the operation DDP's dist_reduce_fx="sum" performs.
    for state_name in left._SOURCE_STATE_NAMES:
        getattr(left, state_name).add_(getattr(right, state_name))

    full_out = full.compute()
    reduced_out = left.compute()
    assert reduced_out.keys() == full_out.keys()
    for key in full_out:
        assert reduced_out[key] == pytest.approx(float(full_out[key]), rel=1.0e-7, abs=1.0e-7)


def test_mdn_tracker_uses_protocol_variance_and_bounded_pit(tmp_path: Any) -> None:
    torch.manual_seed(4)
    task = MDNWeightRegressionTask(
        n_classes=2,
        n_components=2,
        sigma_eps=1.0e-3,
        task_name="weight_reg",
        lambda_per_source_class=[[0.5, 2.0]],
    )
    tracker = PredictedWeightTrackerTask(classes=["a", "b"], n_bins=6, plot=True)
    tracker.bound_task = "weight_reg"
    tracker.bind_model(_Model(task))
    tracker.bind_source_names({0: "nominal"})

    n = 32
    y = torch.arange(n) % 2
    view = _View(y, torch.linspace(0.2, 2.0, n))
    logits = torch.randn(n, task.output_dim) * 0.2
    expected_variance = task.predicted_weight_variance_all(logits, view.source_name_indices)
    expected_true_class = expected_variance.gather(1, y.view(-1, 1)).squeeze(1)

    tracker.update(logits, view)
    out = tracker.compute()

    for class_index, name in enumerate(("a", "b")):
        expected = expected_true_class[y == class_index].double().mean()
        assert out[f"nominal_modeled_variance_{name}"] == pytest.approx(float(expected), rel=1.0e-5)
        assert f"nominal_pit_chi2_{name}" in out
    assert tracker._pit_hist.sum() == n
    assert tracker._mdn_count.sum() == n
    assert tracker._pit_hist.numel() == 2 * tracker.n_pit_bins
    tracker.plot(str(tmp_path), postfix="val")
    assert (tmp_path / "mdn_mixture_nominal_val.pdf").is_file()


def test_predicted_weight_fixed_histogram_plots_are_per_source(tmp_path: Any) -> None:
    pytest.importorskip("matplotlib")
    tracker, _ = _mean_tracker(plot=True)
    logits, view, _, _ = _mean_batch()
    tracker.update(logits, view)
    # Add one Run3 batch so both source pages are exercised.
    run3_view = _View(view.y, view.w * 1.5, torch.ones_like(view.y))
    tracker.update(logits, run3_view)
    out = tracker.compute()
    tracker.plot(str(tmp_path), postfix="val")

    assert set(tracker._plot_cache) == {"Run2", "Run3"}
    for source in ("Run2", "Run3"):
        assert (tmp_path / f"predicted_weight_{source}_val.pdf").is_file()
        assert (tmp_path / f"weight_head_closure_summary_{source}_val.pdf").is_file()
    # never a pooled page or pooled scalar alongside the per-source ones
    assert not (tmp_path / "predicted_weight_val.pdf").is_file()
    assert not (tmp_path / "weight_head_closure_summary_val.pdf").is_file()
    expected_scalars = {f"{source}_closure_{name}" for source in ("Run2", "Run3") for name in ("a", "b")}
    assert expected_scalars <= set(out)
    assert not {"pred_mean", "target_mean", "closure_a"} & set(out)


def test_update_masks_invalid_labels_and_nonfinite_targets_per_event() -> None:
    """The tolerance mask must actually be reachable: readouts see clamped labels,
    masked rows are dropped, and only the valid events accumulate."""
    tracker, _ = _mean_tracker()
    logits, view, _, _ = _mean_batch()
    y = view.y.clone()
    w = view.w.clone()
    y[0] = -1
    y[1] = 2  # == n_classes, out of range
    w[2] = float("inf")
    tracker.update(logits, _View(y, w))

    assert int(tracker._count.sum().item()) == y.numel() - 3


def test_mdn_pit_masks_per_event_instead_of_dropping_the_batch() -> None:
    """One bad event must remove one event from the PIT/density accumulators --
    not the whole batch (which biased PIT toward clean batches and could empty
    the MDN diagnostics entirely)."""
    task = MDNWeightRegressionTask(
        n_classes=2,
        n_components=2,
        task_name="weight_reg",
        lambda_per_source_class=[[0.5, 2.0]],
    )
    tracker = PredictedWeightTrackerTask(classes=["a", "b"], n_bins=6)
    tracker.bound_task = "weight_reg"
    tracker.bind_model(_Model(task))
    tracker.bind_source_names({0: "nominal"})

    n = 32
    y = torch.arange(n) % 2
    w = torch.linspace(0.2, 2.0, n)
    w[0] = float("inf")
    tracker.update(torch.randn(n, task.output_dim) * 0.2, _View(y, w))
    out = tracker.compute()

    assert int(tracker._count.sum().item()) == n - 1
    assert int(tracker._mdn_count.sum().item()) == n - 1
    assert any(key.endswith("pit_chi2_a") for key in out)


def test_update_rejects_source_indices_outside_the_bound_axis() -> None:
    """Growing the source axis at update time would desynchronize DDP state shapes;
    an unmapped source index must fail loudly instead."""
    tracker, _ = _mean_tracker()
    logits, view, _, _ = _mean_batch()
    with pytest.raises(ValueError, match="bind_source_names"):
        tracker.update(logits, _View(view.y, view.w, torch.full_like(view.y, 5)))


def test_bind_model_rejects_a_missing_bound_task() -> None:
    """A tracker whose bound task is absent must fail at bind time, not run unbound."""
    tracker = PredictedWeightTrackerTask(classes=["a", "b"])
    tracker.bound_task = "weight_reg"
    with pytest.raises(ValueError, match="weight_reg"):
        tracker.bind_model(_Model(ClassificationTask(n_classes=2)))


def test_update_neutralizes_source_indices_of_masked_rows() -> None:
    """An invalid row must not crash the per-source table lookup before masking:
    y=[-1, 0] with source=[99, 0] records exactly the one valid event."""
    tracker, _ = _mean_tracker()
    _, view, _, _ = _mean_batch()
    y = torch.tensor([-1, 0])
    w = torch.tensor([1.0, 1.0])
    source = torch.tensor([99, 0])
    logits = torch.randn(2, 4) * 0.2
    tracker.update(logits, _View(y, w, source))

    assert int(tracker._count.sum().item()) == 1


def test_closure_flag_tests_the_mean_weight_against_its_own_error() -> None:
    """`unreliable` marks a class whose mean weight lies within two of its own standard errors of zero.

    The predictions equal the weights, so the error of the difference is zero and cannot be the test.
    """
    tracker, _ = _mean_tracker(nll=False, plot=True)
    y = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    target_std = np.array([5.0, -5.0, 5.0, -4.9, 1.0, 1.2, 0.8, 1.0])
    z_event = np.where(y.numpy() == 0, 2.0, 5.0)
    weight = torch.tensor(target_std * z_event, dtype=torch.float64)

    means = torch.zeros(8, 2)
    means[torch.arange(8), y] = torch.tensor(target_std, dtype=torch.float32)
    tracker.update(means, _View(y, weight, torch.zeros_like(y)))
    tracker.compute()

    classes = tracker._plot_cache["Run2"]["classes"]
    assert classes["a"]["unreliable"] is True
    assert classes["b"]["unreliable"] is False
