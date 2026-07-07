r"""Tests for the factorized MC-weight-correction validation trackers.

These cover the three trackers in ``seesawml.monitoring.tracker_tasks``:

* ``WeightHeadClosureTrackerTask``   -- binned ``<bar_w_k>`` vs ``<W>`` closure (THE
  pass/fail diagnostic; derivation §9.1). We verify it recovers ``<W>`` per class to
  tight tolerance when the head IS the true conditional mean, and that it surfaces a
  gap when the head is biased -- and that it keeps the SIGN of negative MC weights.
* ``FlooredFractionTrackerTask``     -- counts events with ``bar_w_k < eps*Z_k``
  exactly (derivation L4).
* ``ComposedPosteriorReliabilityTrackerTask`` -- weighted empirical class fraction vs
  predicted ``pi`` in score bins (derivation L1); its ``pi`` is exactly
  ``compose_physical_posterior`` and binning is exercised on a controlled batch. The
  second head is obtained via the ``bind_model`` backref re-running a fake backbone.

The ``rewrite`` branch's ``seesawml`` import chain pulls in the backbone, which needs
``f9columnar.ml.sources`` -- a dependency the pinned f9columnar rev does not ship
(documented gap). To keep this test runnable now (and a no-op once the dep lands) we
install a minimal stub of that module *only when the real one is absent*, before
importing ``seesawml``.
"""

import sys
import types

import numpy as np
import pytest
import torch

# ---------------------------------------------------------------------------
# Minimal stub for the missing `f9columnar.ml.sources` (only if absent).
# ---------------------------------------------------------------------------
try:  # pragma: no cover - exercised by environment, not by assertions
    import f9columnar.ml.sources  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import f9columnar.ml as _f9ml

    _stub = types.ModuleType("f9columnar.ml.sources")

    class SourcesConfig:  # minimal placeholder used only for isinstance/type hints
        sources: list = []

    class SourceConfig:
        pass

    class StaticCombinedSourcesBuilder:
        pass

    class CombinedSourcesBuilder:
        pass

    def parse_sources_config(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        return SourcesConfig()

    _stub.SourcesConfig = SourcesConfig  # type: ignore[attr-defined]
    _stub.SourceConfig = SourceConfig  # type: ignore[attr-defined]
    _stub.StaticCombinedSourcesBuilder = StaticCombinedSourcesBuilder  # type: ignore[attr-defined]
    _stub.CombinedSourcesBuilder = CombinedSourcesBuilder  # type: ignore[attr-defined]
    _stub.parse_sources_config = parse_sources_config  # type: ignore[attr-defined]
    sys.modules["f9columnar.ml.sources"] = _stub
    _f9ml.sources = _stub  # type: ignore[attr-defined]

from seesawml.calibration.weight_composition import compose_physical_posterior  # noqa: E402
from seesawml.monitoring.weight_correction_trackers import (  # noqa: E402
    ComposedPosteriorReliabilityTrackerTask,
    FlooredFractionTrackerTask,
    WeightHeadClosureTrackerTask,
)
from seesawml.monitoring.weight_correction_plots import (  # noqa: E402
    plot_composed_posterior_reliability,
    plot_floored_fraction,
    plot_weight_head_closure,
)
from seesawml.monitoring.trackers import TRACKER_REGISTRY  # noqa: E402


# ---------------------------------------------------------------------------
# Test doubles.
# ---------------------------------------------------------------------------
class _View:
    """Minimal SourceBatchView stand-in: only the attributes the trackers read."""

    def __init__(
        self,
        y: torch.Tensor,
        w: torch.Tensor,
        inputs: dict | None = None,
        source_name: str = "src",
        source_id: int = 0,
        source_name_index: int = 0,
    ) -> None:
        self.y = y.to(torch.long)
        self.w = w.to(torch.float32)
        self.inputs = inputs if inputs is not None else {}
        self.source_ids = torch.full_like(self.y, source_id)
        self.source_name = source_name
        self.source_name_indices = torch.full_like(self.y, source_name_index)


class _FakeWeightTask(torch.nn.Module):
    """Mimics MeanWeightRegressionTask's z_per_class buffer + name for the backref read."""

    def __init__(self, name: str, z: torch.Tensor) -> None:
        super().__init__()
        self.name = name
        self.task_name = name
        self.register_buffer("z_per_class", z.to(torch.float32), persistent=False)


class _FakeSourceWeightTask(_FakeWeightTask):
    """Weight task with source-specific Z rows and their validity mask."""

    def __init__(self, name: str, z: torch.Tensor, z_by_source: torch.Tensor, valid: torch.Tensor) -> None:
        super().__init__(name, z)
        self.register_buffer("z_per_source_class", z_by_source.to(torch.float32), persistent=False)
        self.register_buffer("z_per_source_class_valid", valid.to(torch.bool), persistent=False)


class _FakeBackbone(torch.nn.Module):
    """Returns a fixed per-task dict and hosts a fake weight task (for Z resolution)."""

    def __init__(self, outputs: dict[str, torch.Tensor], tasks: list) -> None:
        super().__init__()
        self._outputs = outputs
        self.tasks = tasks

    def forward(self, batch, source_ids=None, source_name=None):  # type: ignore[no-untyped-def]
        return self._outputs


# ===========================================================================
# Registry
# ===========================================================================
def test_trackers_registered() -> None:
    assert TRACKER_REGISTRY["weight_head_closure"] is WeightHeadClosureTrackerTask
    assert TRACKER_REGISTRY["floored_fraction"] is FlooredFractionTrackerTask
    assert TRACKER_REGISTRY["composed_posterior_reliability"] is ComposedPosteriorReliabilityTrackerTask


# ===========================================================================
# WeightHeadClosure
# ===========================================================================
def test_closure_recovers_conditional_mean_perfect_head() -> None:
    r"""When g_k*Z_k == W exactly, the inclusive <bar_w_k> equals <W> and the gap ~ 0."""
    torch.manual_seed(0)
    K = 3
    Z = torch.tensor([2.0, 0.5, 4.0], dtype=torch.float64)
    # one distinct (signed) weight per class so <W>_k is exactly that value
    w_by_class = torch.tensor([1.3, -0.7, 2.5], dtype=torch.float64)

    ys, ws, gs = [], [], []
    n_per = 50
    for k in range(K):
        y = torch.full((n_per,), k, dtype=torch.long)
        w = torch.full((n_per,), float(w_by_class[k]), dtype=torch.float64)
        # standardize_by_z: head learns W/Z_k, so set every column to W/Z_k for class k.
        g = torch.full((n_per, K), float(w_by_class[k] / Z[k]), dtype=torch.float32)
        ys.append(y)
        ws.append(w)
        gs.append(g)
    y = torch.cat(ys)
    w = torch.cat(ws)
    g = torch.cat(gs)

    tr = WeightHeadClosureTrackerTask(
        n_classes=K, standardize_by_z=True, z_per_class=Z.tolist(), n_bins=10, bin_range=(-2.0, 4.0)
    )
    tr.reset()
    tr.update(g, _View(y=y, w=w))
    out = tr.compute()

    inv = {0: "class_0", 1: "class_1", 2: "class_2"}
    for k in range(K):
        cname = inv[k]
        assert float(out[f"mean_w_{cname}"]) == pytest.approx(float(w_by_class[k]), abs=1e-5)
        assert float(out[f"mean_g_{cname}"]) == pytest.approx(float(w_by_class[k]), abs=1e-5)
        assert float(out[f"closure_gap_{cname}"]) == pytest.approx(0.0, abs=1e-5)
    assert float(out["max_closure_gap"]) == pytest.approx(0.0, abs=1e-5)


def test_closure_keeps_negative_weight_sign() -> None:
    r"""<W> must be the SIGNED mean (the whole point), not abs; a perfect head matches it."""
    K = 2
    Z = torch.tensor([1.0, 1.0], dtype=torch.float64)  # standardize=False, Z=placeholder
    # class 0: weights {+2, -2} -> <W>=0 ; class 1: weights {+3, +1} -> <W>=2
    y = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    w = torch.tensor([2.0, -2.0, 3.0, 1.0], dtype=torch.float64)
    # standardize_by_z=False: head learns bar_w directly -> set realized col = W_i.
    g = torch.zeros(4, K, dtype=torch.float32)
    g[torch.arange(4), y] = w.to(torch.float32)

    tr = WeightHeadClosureTrackerTask(
        n_classes=K, standardize_by_z=False, z_per_class=Z.tolist(), n_bins=8, bin_range=(-3.0, 3.0)
    )
    tr.reset()
    tr.update(g, _View(y=y, w=w))
    out = tr.compute()

    assert float(out["mean_w_class_0"]) == pytest.approx(0.0, abs=1e-6)  # signed cancellation
    assert float(out["mean_w_class_1"]) == pytest.approx(2.0, abs=1e-6)
    assert float(out["mean_g_class_0"]) == pytest.approx(0.0, abs=1e-6)
    assert float(out["mean_g_class_1"]) == pytest.approx(2.0, abs=1e-6)
    assert float(out["max_closure_gap"]) == pytest.approx(0.0, abs=1e-6)


def test_closure_surfaces_biased_head() -> None:
    """A head offset from the true conditional mean produces a non-zero closure gap."""
    K = 2
    Z = torch.tensor([1.0, 1.0], dtype=torch.float64)
    y = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    w = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float64)  # <W>_k = 1
    # head predicts bar_w = 1.5 for the realized class (biased by +0.5)
    g = torch.full((4, K), 1.5, dtype=torch.float32)

    tr = WeightHeadClosureTrackerTask(
        n_classes=K, standardize_by_z=False, z_per_class=Z.tolist(), n_bins=8, bin_range=(0.0, 3.0)
    )
    tr.reset()
    tr.update(g, _View(y=y, w=w))
    out = tr.compute()

    assert float(out["closure_gap_class_0"]) == pytest.approx(0.5, abs=1e-6)
    assert float(out["closure_gap_class_1"]) == pytest.approx(0.5, abs=1e-6)
    assert float(out["max_closure_gap"]) == pytest.approx(0.5, abs=1e-6)


def test_closure_ddp_buffer_shapes() -> None:
    """The DDP sum-buffers are fixed-shape (K, n_bins+1) -- safe to reduce with 'sum'."""
    K, n_bins = 4, 7
    tr = WeightHeadClosureTrackerTask(n_classes=K, standardize_by_z=False, z_per_class=[1.0] * K, n_bins=n_bins)
    assert tuple(tr._sum_g.shape) == (K, n_bins + 1)
    assert tuple(tr._sum_w.shape) == (K, n_bins + 1)
    assert tuple(tr._count.shape) == (K, n_bins + 1)
    assert tr._sum_g.dtype == torch.float64


def test_closure_resolves_z_from_bound_task() -> None:
    """If z_per_class is omitted, it is read off the bound weight task's buffer."""
    K = 2
    Z = torch.tensor([2.0, 3.0], dtype=torch.float64)
    y = torch.tensor([0, 1], dtype=torch.long)
    w = torch.tensor([2.0, 3.0], dtype=torch.float64)  # <W>_k = Z_k
    g = torch.ones(2, K, dtype=torch.float32)  # g*Z = Z = <W>

    tr = WeightHeadClosureTrackerTask(n_classes=K, standardize_by_z=True, z_per_class=None, n_bins=6, bin_range=(0, 5))
    tr.bound_task = "wreg"
    tr.bind_model(_FakeBackbone(outputs={}, tasks=[_FakeWeightTask("wreg", Z)]))
    tr.reset()
    tr.update(g, _View(y=y, w=w))
    out = tr.compute()
    assert float(out["mean_g_class_0"]) == pytest.approx(2.0, abs=1e-6)
    assert float(out["mean_g_class_1"]) == pytest.approx(3.0, abs=1e-6)


def test_closure_uses_source_z_and_pools_standardized_bins_correctly() -> None:
    """Each source uses its own Z row; pooled plot bins average W/Z event-by-event."""
    K = 2
    z_by_source = torch.tensor([[2.0, 3.0], [4.0, 5.0]])
    task = _FakeSourceWeightTask(
        "wreg",
        torch.tensor([99.0, 99.0]),
        z_by_source,
        torch.ones_like(z_by_source, dtype=torch.bool),
    )
    tr = WeightHeadClosureTrackerTask(
        n_classes=K,
        standardize_by_z=True,
        z_per_class=None,
        n_bins=4,
        bin_range=(0.0, 2.0),
        plot=True,
    )
    tr.bound_task = "wreg"
    tr.bind_model(_FakeBackbone(outputs={}, tasks=[task]))
    tr.reset()

    # Both source batches have standardized prediction and target equal to one,
    # despite physical means 2 and 4 for class 0.
    logits = torch.ones(1, K)
    tr.update(logits, _View(y=torch.tensor([0]), w=torch.tensor([2.0]), source_name_index=0))
    tr.update(logits, _View(y=torch.tensor([0]), w=torch.tensor([4.0]), source_name_index=1))
    out = tr.compute()

    assert float(out["mean_g_class_0"]) == pytest.approx(3.0)
    assert float(out["mean_w_class_0"]) == pytest.approx(3.0)
    assert tr._plot_cache is not None
    payload = tr._plot_cache["classes"]["class_0"]
    assert payload["mean_g"] == pytest.approx([1.0])
    assert payload["mean_w"] == pytest.approx([1.0])


def test_closure_per_source_metric_names_keep_era() -> None:
    """Run2/Run3 variants must not overwrite each other in the metric dictionary."""
    tr = WeightHeadClosureTrackerTask(
        n_classes=2,
        standardize_by_z=False,
        z_per_class=[1.0, 1.0],
        n_bins=4,
        n_sources=2,
    )
    model = _FakeBackbone(outputs={}, tasks=[])
    model.source_name_to_source_id = {"1L_Run2_Nominal": 0, "1L_Run3_Nominal": 1}
    tr.bind_model(model)
    tr.reset()
    logits = torch.ones(1, 2)
    tr.update(logits, _View(y=torch.tensor([0]), w=torch.tensor([1.0]), source_id=0))
    tr.update(logits, _View(y=torch.tensor([0]), w=torch.tensor([1.0]), source_id=1))
    out = tr.compute()

    assert "std_closure_gap_class_0_Run2_Nominal" in out
    assert "std_closure_gap_class_0_Run3_Nominal" in out


def test_closure_missing_z_raises_when_standardized() -> None:
    K = 2
    tr = WeightHeadClosureTrackerTask(n_classes=K, standardize_by_z=True, z_per_class=None, n_bins=4)
    tr.reset()
    with pytest.raises(ValueError, match="z_per_class"):
        tr.update(torch.ones(2, K), _View(y=torch.tensor([0, 1]), w=torch.ones(2)))


def test_closure_empty_compute_returns_empty() -> None:
    tr = WeightHeadClosureTrackerTask(n_classes=3, standardize_by_z=False, z_per_class=[1.0, 1.0, 1.0])
    tr.reset()
    assert tr.compute() == {}


def test_closure_rejects_bad_config() -> None:
    with pytest.raises(ValueError, match="n_classes"):
        WeightHeadClosureTrackerTask(n_classes=1, standardize_by_z=False, z_per_class=[1.0])
    with pytest.raises(ValueError, match="n_bins"):
        WeightHeadClosureTrackerTask(n_classes=2, standardize_by_z=False, z_per_class=[1.0, 1.0], n_bins=0)
    with pytest.raises(ValueError, match="length n_classes"):
        WeightHeadClosureTrackerTask(n_classes=2, standardize_by_z=False, z_per_class=[1.0, 1.0, 1.0])


def test_closure_bad_logits_shape_raises() -> None:
    tr = WeightHeadClosureTrackerTask(n_classes=3, standardize_by_z=False, z_per_class=[1.0, 1.0, 1.0])
    tr.reset()
    with pytest.raises(ValueError, match="shape"):
        tr.update(torch.ones(4, 2), _View(y=torch.zeros(4, dtype=torch.long), w=torch.ones(4)))


def test_closure_ignores_out_of_range_labels() -> None:
    r"""Out-of-range labels (ignore index / >=K) are dropped without raising in gather."""
    K = 2
    # labels: -1 (ignore), 0, 1, 5 (out of range). Only the two valid rows count.
    y = torch.tensor([-1, 0, 1, 5], dtype=torch.long)
    w = torch.tensor([99.0, 1.0, 2.0, 99.0], dtype=torch.float64)  # invalid rows have junk W
    g = torch.zeros(4, K, dtype=torch.float32)
    g[1, 0] = 1.0  # class 0 realized -> bar_w = 1.0 = W
    g[2, 1] = 2.0  # class 1 realized -> bar_w = 2.0 = W
    tr = WeightHeadClosureTrackerTask(
        n_classes=K, standardize_by_z=False, z_per_class=[1.0, 1.0], n_bins=4, bin_range=(0, 3)
    )
    tr.reset()
    tr.update(g, _View(y=y, w=w))
    out = tr.compute()
    assert float(out["mean_w_class_0"]) == pytest.approx(1.0, abs=1e-6)
    assert float(out["mean_w_class_1"]) == pytest.approx(2.0, abs=1e-6)
    assert float(out["max_closure_gap"]) == pytest.approx(0.0, abs=1e-6)


def test_closure_z_survives_reset_and_resolves_once() -> None:
    """The resolved Z is stable across reset() (it is a constant, not accumulator state)."""
    K = 2
    Z = torch.tensor([2.0, 3.0], dtype=torch.float64)
    tr = WeightHeadClosureTrackerTask(n_classes=K, standardize_by_z=True, z_per_class=Z.tolist(), n_bins=4)
    tr.reset()
    tr.update(torch.ones(2, K), _View(y=torch.tensor([0, 1]), w=torch.ones(2)))
    tr.reset()  # clears accumulators
    # Z must still be intact after reset
    assert torch.allclose(tr._z_per_class, Z)
    # and the buffers are back to zero
    assert float(tr._count.sum()) == 0.0


# ===========================================================================
# FlooredFraction
# ===========================================================================
def test_floored_fraction_counts_exactly() -> None:
    r"""Exactly the events with bar_w_k < eps*Z_k are counted, per class."""
    K = 2
    Z = torch.tensor([10.0, 4.0], dtype=torch.float64)
    eps = 0.1  # floor_k = eps*Z_k = [1.0, 0.4]
    # standardize_by_z=False: realized col = bar_w directly.
    # class 0 (floor 1.0): bar_w in {0.5, 0.9, 2.0, 3.0} -> 2 below floor of 4 -> 0.5
    # class 1 (floor 0.4): bar_w in {0.1, 5.0, 5.0}      -> 1 below floor of 3 -> 1/3
    y = torch.tensor([0, 0, 0, 0, 1, 1, 1], dtype=torch.long)
    barw = torch.tensor([0.5, 0.9, 2.0, 3.0, 0.1, 5.0, 5.0], dtype=torch.float32)
    g = torch.zeros(7, K, dtype=torch.float32)
    g[torch.arange(7), y] = barw
    w = torch.ones(7, dtype=torch.float32)

    tr = FlooredFractionTrackerTask(n_classes=K, standardize_by_z=False, z_per_class=Z.tolist(), eps=eps)
    tr.reset()
    tr.update(g, _View(y=y, w=w))
    out = tr.compute()

    # outputs are float32 scalars (Lightning-logged); 1/3 is exact only to float32.
    assert float(out["floored_fraction_class_0"]) == pytest.approx(0.5, abs=1e-6)
    assert float(out["floored_fraction_class_1"]) == pytest.approx(1.0 / 3.0, abs=1e-6)
    assert float(out["max_floored_fraction"]) == pytest.approx(0.5, abs=1e-6)


def test_floored_fraction_standardized_boundary_is_strict() -> None:
    r"""The condition is strict (<), so bar_w exactly at the floor is NOT counted."""
    K = 2
    Z = torch.tensor([1.0, 1.0], dtype=torch.float64)
    eps = 0.25  # floor = 0.25 for both
    # standardize_by_z=True: bar_w = g*Z = g. Put one event exactly at the floor.
    y = torch.tensor([0, 0, 1], dtype=torch.long)
    g = torch.zeros(3, K, dtype=torch.float32)
    g[0, 0] = 0.25  # exactly at floor -> not counted
    g[1, 0] = 0.10  # below -> counted
    g[2, 1] = 1.00  # above
    w = torch.ones(3, dtype=torch.float32)

    tr = FlooredFractionTrackerTask(n_classes=K, standardize_by_z=True, z_per_class=Z.tolist(), eps=eps)
    tr.reset()
    tr.update(g, _View(y=y, w=w))
    out = tr.compute()
    assert float(out["floored_fraction_class_0"]) == pytest.approx(0.5, abs=1e-9)  # 1 of 2
    assert float(out["floored_fraction_class_1"]) == pytest.approx(0.0, abs=1e-9)


def test_floored_fraction_ddp_shapes_and_eps_guard() -> None:
    K = 3
    tr = FlooredFractionTrackerTask(n_classes=K, standardize_by_z=False, z_per_class=[1.0] * K, eps=1e-4)
    assert tuple(tr._n_floored.shape) == (K,)
    assert tuple(tr._n_total.shape) == (K,)
    with pytest.raises(ValueError, match="eps"):
        FlooredFractionTrackerTask(n_classes=K, standardize_by_z=False, z_per_class=[1.0] * K, eps=0.0)


def test_floored_fraction_empty_compute() -> None:
    tr = FlooredFractionTrackerTask(n_classes=2, standardize_by_z=False, z_per_class=[1.0, 1.0])
    tr.reset()
    assert tr.compute() == {}


# ===========================================================================
# ComposedPosteriorReliability
# ===========================================================================
def _make_reliability_tracker(K, Z, signal, n_bins=5, standardize_by_z=True, eps=1e-4):  # type: ignore[no-untyped-def]
    return ComposedPosteriorReliabilityTrackerTask(
        n_classes=K,
        signal_classes=signal,
        weight_task="wreg",
        standardize_by_z=standardize_by_z,
        z_per_class=Z.tolist(),
        eps=eps,
        n_bins=n_bins,
    )


def test_reliability_pi_matches_compose_and_binning() -> None:
    r"""The tracker's pi is exactly compose_physical_posterior, and binning is correct."""
    torch.manual_seed(1)
    K = 3
    Z = torch.tensor([1.5, 2.0, 0.5], dtype=torch.float64)
    eps = 1e-4
    signal = [0, 2]
    n = 40

    classifier_logits = torch.randn(n, K)
    g_raw = torch.rand(n, K) + 0.5  # positive-ish weight head outputs
    y = torch.randint(0, K, (n,), dtype=torch.long)
    w = torch.ones(n, dtype=torch.float32)

    tr = _make_reliability_tracker(K, Z, signal, n_bins=5, eps=eps)
    tr.plot_enabled = True  # populate _plot_cache so we can hand-check per-bin values
    fake_weight_task = _FakeWeightTask("wreg", Z)
    fake_model = _FakeBackbone(outputs={"wreg": g_raw}, tasks=[fake_weight_task])
    tr.bind_model(fake_model)
    tr.reset()
    tr.update(classifier_logits, _View(y=y, w=w))

    # independently recompute pi via the orchestrator primitive
    q = torch.softmax(classifier_logits.to(torch.float64), dim=-1)
    bar_w = g_raw.to(torch.float64) * Z.view(1, -1)
    pi_ref = compose_physical_posterior(q, bar_w, Z, eps=eps)
    score_ref = pi_ref[:, signal].sum(dim=-1)

    cat_score = torch.cat([c for c in tr._score_chunks])
    assert torch.allclose(cat_score, score_ref, atol=1e-10)

    # binning sanity: with all w=1, weighted empirical fraction == unweighted signal
    # fraction; predicted == mean score. Recompute per-bin by hand.
    out = tr.compute()
    assert "reliability_mae" in out
    assert torch.isfinite(out["reliability_mae"])

    edges = torch.linspace(0.0, 1.0, 6, dtype=torch.float64)
    bin_idx = torch.bucketize(score_ref, edges[1:-1].contiguous(), right=False).clamp_(0, 4)
    is_sig = torch.zeros(n, dtype=torch.float64)
    is_sig[np.isin(y.numpy(), signal)] = 1.0
    # compare the tracker's cached predicted/empirical to a hand computation
    pred_cache = tr._plot_cache["predicted"]
    emp_cache = tr._plot_cache["empirical"]
    for b in range(5):
        m = bin_idx == b
        if not bool(m.any()):
            continue
        exp_pred = float(score_ref[m].mean())
        exp_emp = float(is_sig[m].mean())
        assert pred_cache[b] == pytest.approx(exp_pred, abs=1e-9)
        assert emp_cache[b] == pytest.approx(exp_emp, abs=1e-9)


def test_reliability_calibrated_when_q_equals_pi() -> None:
    r"""If the weight head is uniform (bar_w_k = Z_k), pi == q and reliability is exact.

    With bar_w_k proportional to Z_k the const_z limit holds: compose gives
    pi_k ∝ q_k * Z_k. We instead make the *empirical* labels follow pi by construction
    so empirical == predicted per bin -> reliability_mae ~ 0. Concretely: sample the
    realized class from pi and weight uniformly; in expectation the weighted signal
    fraction equals the predicted score. We check the per-bin identity on a large,
    seed-fixed batch with a loose tolerance.
    """
    torch.manual_seed(7)
    K = 3
    Z = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64)  # const_z trivial: pi == q
    signal = [0]
    n = 20000

    classifier_logits = torch.randn(n, K)
    g_raw = torch.ones(n, K)  # bar_w = Z = 1 -> pi == q
    q = torch.softmax(classifier_logits.to(torch.float64), dim=-1)
    # draw realized class from q so the weighted empirical class fraction tracks q
    y = torch.multinomial(q, num_samples=1).squeeze(1).to(torch.long)
    w = torch.ones(n, dtype=torch.float32)

    tr = _make_reliability_tracker(K, Z, signal, n_bins=10, eps=1e-6)
    tr.bind_model(_FakeBackbone(outputs={"wreg": g_raw}, tasks=[_FakeWeightTask("wreg", Z)]))
    tr.reset()
    tr.update(classifier_logits, _View(y=y, w=w))
    out = tr.compute()
    # calibrated model: empirical ≈ predicted across populated bins
    assert float(out["reliability_mae"]) < 0.03


def test_reliability_negative_weights_drop_bad_bins() -> None:
    r"""Bins whose summed signed weight ~ 0 are dropped (NaN), not divided by ~0."""
    K = 2
    Z = torch.tensor([1.0, 1.0], dtype=torch.float64)
    signal = [0]
    # craft two events landing in the same score bin with weights +1 and -1 -> sum_w=0
    classifier_logits = torch.tensor([[5.0, 0.0], [5.0, 0.0]])  # both high signal score
    g_raw = torch.ones(2, K)
    y = torch.tensor([0, 1], dtype=torch.long)
    w = torch.tensor([1.0, -1.0], dtype=torch.float32)

    tr = _make_reliability_tracker(K, Z, signal, n_bins=4, eps=1e-6)
    tr.plot_enabled = True
    tr.bind_model(_FakeBackbone(outputs={"wreg": g_raw}, tasks=[_FakeWeightTask("wreg", Z)]))
    tr.reset()
    tr.update(classifier_logits, _View(y=y, w=w))
    out = tr.compute()
    # the only populated bin has sum_w == 0 -> dropped -> no finite gap reported
    assert "reliability_mae" not in out
    # the zero-sum_w bin must NOT yield a finite empirical/predicted value
    bad = tr._plot_cache["sum_w"] == 0.0
    assert np.all(~np.isfinite(tr._plot_cache["empirical"][bad]))


def test_reliability_noop_without_model_or_weight_head() -> None:
    """Degrades to a no-op (no state, empty compute) when the backref is missing."""
    K = 3
    Z = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64)
    tr = _make_reliability_tracker(K, Z, [0], n_bins=4)
    tr.reset()
    # no bind_model -> _weight_head_output returns None -> nothing accumulated
    tr.update(torch.randn(5, K), _View(y=torch.randint(0, K, (5,)), w=torch.ones(5)))
    assert tr.compute() == {}

    # model present but weight task absent from its output -> also no-op
    tr.bind_model(_FakeBackbone(outputs={"other": torch.randn(5, K)}, tasks=[_FakeWeightTask("wreg", Z)]))
    tr.update(torch.randn(5, K), _View(y=torch.randint(0, K, (5,)), w=torch.ones(5)))
    assert tr.compute() == {}


def test_reliability_signal_class_names_and_validation() -> None:
    K = 3
    Z = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64)
    tr = ComposedPosteriorReliabilityTrackerTask(
        n_classes=K,
        signal_classes=["sig_a"],
        weight_task="wreg",
        classes=["sig_a", "bkg_b", "bkg_c"],
        z_per_class=Z.tolist(),
    )
    assert bool(tr._signal_mask[0]) and not bool(tr._signal_mask[1])

    with pytest.raises(ValueError, match="signal_classes"):
        ComposedPosteriorReliabilityTrackerTask(n_classes=K, signal_classes=[], weight_task="wreg")
    with pytest.raises(ValueError, match="out of range"):
        ComposedPosteriorReliabilityTrackerTask(n_classes=K, signal_classes=[9], weight_task="wreg")
    with pytest.raises(ValueError, match="not in classes"):
        ComposedPosteriorReliabilityTrackerTask(
            n_classes=K, signal_classes=["nope"], weight_task="wreg", classes=["a", "b", "c"]
        )


def test_reliability_ddp_cat_state_shapes() -> None:
    """cat-states accumulate 1-D per-event chunks that gather cleanly under DDP."""
    K = 2
    Z = torch.tensor([1.0, 1.0], dtype=torch.float64)
    tr = _make_reliability_tracker(K, Z, [0], n_bins=4)
    tr.bind_model(_FakeBackbone(outputs={"wreg": torch.ones(6, K)}, tasks=[_FakeWeightTask("wreg", Z)]))
    tr.reset()
    tr.update(torch.randn(6, K), _View(y=torch.randint(0, K, (6,)), w=torch.ones(6)))
    assert tr._score_chunks[0].dim() == 1
    assert tr._is_signal_chunks[0].dim() == 1
    assert tr._weight_chunks[0].dim() == 1
    assert tr._score_chunks[0].numel() == 6


# ===========================================================================
# Plots (headless Agg; @handle_plot_exception -> assert a file is written).
# ===========================================================================
def test_plot_weight_head_closure_writes(tmp_path) -> None:  # type: ignore[no-untyped-def]
    classes = {
        "class_0": {
            "mean_g": np.array([0.9, 1.1]),
            "mean_w": np.array([1.0, 1.0]),
            "count": np.array([10.0, 20.0]),
            "mean_g_inclusive": 1.0,
            "mean_w_inclusive": 1.0,
            "g_std_inclusive": 1.0,
            "w_std_inclusive": 1.0,
        },
        "class_1": {
            "mean_g": np.array([-0.5]),
            "mean_w": np.array([-0.4]),
            "count": np.array([5.0]),
            "mean_g_inclusive": -0.45,
            "mean_w_inclusive": -0.4,
            "g_std_inclusive": -0.45,
            "w_std_inclusive": -0.4,
        },
    }
    plot_weight_head_closure(classes, str(tmp_path), "test")
    assert any(p.name.startswith("weight_head_closure_") for p in tmp_path.iterdir())


def test_plot_floored_fraction_writes(tmp_path) -> None:  # type: ignore[no-untyped-def]
    plot_floored_fraction({"class_0": 0.5, "class_1": 0.0}, 1e-4, str(tmp_path), "test")
    assert any(p.name.startswith("floored_fraction_") for p in tmp_path.iterdir())


def test_plot_reliability_writes(tmp_path) -> None:  # type: ignore[no-untyped-def]
    centers = np.linspace(0.05, 0.95, 10)
    predicted = np.linspace(0.05, 0.95, 10)
    empirical = predicted + 0.02
    empirical[3] = np.nan  # an empty bin
    sum_w = np.ones(10)
    sum_w[3] = 0.0
    plot_composed_posterior_reliability(centers, predicted, empirical, sum_w, str(tmp_path), "test")
    assert any(p.name.startswith("composed_posterior_reliability_") for p in tmp_path.iterdir())


def test_plot_functions_no_raise_on_empty(tmp_path) -> None:  # type: ignore[no-untyped-def]
    # @handle_plot_exception swallows; empty inputs must not write but must not raise.
    plot_weight_head_closure({}, str(tmp_path), "empty")
    plot_floored_fraction({}, 1e-4, str(tmp_path), "empty")
    plot_composed_posterior_reliability(
        np.array([0.5]), np.array([np.nan]), np.array([np.nan]), np.array([0.0]), str(tmp_path), "empty"
    )
