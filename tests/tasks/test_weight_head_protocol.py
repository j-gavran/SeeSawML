r"""The `WeightHead` contract and the estimator guarantees.

Two things are pinned here that nothing else pins:

1. **The mean head subclasses `WeightHead`** and returns physical units, so `InferenceWrapper`,
   the exporter and the composed trackers stay head-agnostic.
2. **The estimand.** `test_mse_minimizer_is_conditional_mean` and
   `test_mse_head_closes_exactly_by_bias_stationarity` fit real heads on skewed signed
   data and assert the recovered quantity is the conditional MEAN (not the median), and
   that per-class closure is exact. Without these the factorized posterior
   rests on an unverified claim.
"""

import pytest
import torch
from seesawml.models.tasks.classification import ClassificationTask
from seesawml.models.tasks.weight_head import WeightHead, WeightRegressionManager
from seesawml.models.tasks.weight_regression import MeanWeightRegressionTask

_K = 3
_Z = [0.4, 1.0, 2.5]


def _manager(head) -> WeightRegressionManager:
    """Pair `head` with a plain `K`-class classifier."""
    return WeightRegressionManager([ClassificationTask(n_classes=_K), head], "classification", head.name, 1.0e-4)


class _View:
    """Minimal batch view: true class, signed weight, per-name source index."""

    def __init__(self, y: torch.Tensor, w: torch.Tensor, src: torch.Tensor | None = None) -> None:
        self.y = y
        self.w = w
        if src is not None:
            self.source_name_indices = src


# --------------------------------------------------------------------------------------
# 1. protocol conformance
# --------------------------------------------------------------------------------------


def _mean_head(**kw) -> MeanWeightRegressionTask:
    return MeanWeightRegressionTask(n_classes=_K, z_per_class=_Z, **kw)


def test_head_satisfies_weight_head_protocol() -> None:
    head = _mean_head()
    assert isinstance(head, WeightHead)
    assert WeightRegressionManager.find_head([head], head.name) is head


def test_predicted_weight_all_shape_and_true_class_agreement() -> None:
    head = _mean_head()
    torch.manual_seed(0)
    logits = torch.randn(7, head.output_dim)
    y = torch.randint(0, _K, (7,))

    allk = head.predicted_weight_all(logits, 0)
    assert allk.shape == (7, _K)

    true_class = head.predicted_weight(logits, _View(y, torch.zeros(7)))
    assert torch.allclose(true_class, allk.gather(1, y.view(-1, 1)).squeeze(1), atol=1e-6)


def test_mean_head_predicted_weight_is_physical_not_standardized() -> None:
    """`standardize_by_z` regresses `W/Z_k`; the protocol must return `W`."""
    head = _mean_head(standardize_by_z=True)
    logits = torch.ones(1, head.output_dim)  # every class predicts 1.0 in standardized units
    got = head.predicted_weight_all(logits, 0)
    assert torch.allclose(got, torch.tensor([_Z]), atol=1e-6)


def test_mean_head_nll_mode_ignores_log_variance_block() -> None:
    """The 2K head's log-variance block must never leak into the composition."""
    head = _mean_head(nll=True)
    assert head.output_dim == 2 * _K
    logits = torch.zeros(1, 2 * _K)
    logits[0, _K:] = 50.0  # absurd log-variances
    got = head.predicted_weight_all(logits, 0)
    assert torch.allclose(got, torch.zeros(1, _K), atol=1e-6)


def test_optional_variance_readout_is_in_physical_units() -> None:
    """Plain MSE has no modeled variance; beta-NLL de-standardizes by `Z^2`."""
    mse = _mean_head(nll=False)
    assert mse.predicted_weight_variance_all(torch.zeros(1, _K), 0) is None

    nll = _mean_head(nll=True)
    standardized_variance = torch.tensor([[2.0, 3.0, 4.0]])
    logits = torch.cat([torch.zeros_like(standardized_variance), standardized_variance.log()], dim=1)
    got = nll.predicted_weight_variance_all(logits, 0)
    assert got is not None
    assert torch.allclose(got, standardized_variance * torch.tensor(_Z).square(), atol=1e-6)


def test_manager_rejects_a_non_head() -> None:
    classifier = ClassificationTask(n_classes=_K, task_name="weight_reg")
    with pytest.raises(ValueError, match="is a ClassificationTask, not a WeightHead"):
        WeightRegressionManager.find_head([classifier], "weight_reg")


def test_manager_reports_missing_task() -> None:
    with pytest.raises(ValueError, match="'weight_reg' is not on this model"):
        WeightRegressionManager.find_head([ClassificationTask(n_classes=_K)], "weight_reg")


def test_manager_raises_without_a_floor_scale() -> None:
    head = MeanWeightRegressionTask(n_classes=_K, standardize_by_z=False)
    assert head.floor_scale_rows() is None
    with pytest.raises(ValueError, match="carries no resolved floor scale"):
        _manager(head)


@pytest.mark.parametrize("bad_z", [[-1.0, 2.0, 3.0], [0.0, 2.0, 3.0], [float("inf"), 2.0, 3.0]])
def test_manager_rejects_a_nonpositive_floor(bad_z: list[float]) -> None:
    """A floor <= 0 clamps nothing under `log`, so it must not reach the composition.

    `standardize_by_z: false` skips the positivity check on `z_per_class`, and
    `floor_scale_rows` returns it anyway. Composing then took `log` of a negative
    predicted mean and produced an all-NaN posterior with no error.
    """
    head = MeanWeightRegressionTask(n_classes=_K, standardize_by_z=False, z_per_class=bad_z)
    with pytest.raises(ValueError, match="needs finite floor scales > 0"):
        _manager(head)


def test_composed_posterior_is_finite_for_a_negative_predicted_mean() -> None:
    """With a valid positive floor, a negative mean clamps instead of going NaN."""
    head = MeanWeightRegressionTask(n_classes=_K, standardize_by_z=False, z_per_class=[1.0, 2.0, 3.0])
    per_task_logits = {"classification": torch.zeros(1, _K), head.name: torch.tensor([[-0.5, 1.0, 1.0]])}
    posterior = torch.softmax(_manager(head)(per_task_logits, 0), dim=-1)
    assert bool(torch.isfinite(posterior).all())


def test_pooled_source_row_broadcasts_for_any_nonnegative_source() -> None:
    """A `(1,K)` table means pooled statistics, not "source zero only"."""
    rows = torch.tensor([[0.5, 1.0, 2.0]])
    indices = torch.tensor([7, 0, 42])
    got = WeightHead.lookup_by_source(rows, indices, batch_size=3)
    assert torch.equal(got, rows.expand(3, -1))
    assert torch.equal(WeightHead.lookup_by_source(rows, 99), rows)


def test_source_row_selection_rejects_bad_batch_length_and_bounds() -> None:
    rows = torch.ones(2, _K)
    with pytest.raises(ValueError, match="expected batch size 3"):
        WeightHead.lookup_by_source(rows, torch.tensor([0, 1]), batch_size=3)
    with pytest.raises(ValueError, match="outside rows"):
        WeightHead.lookup_by_source(rows, torch.tensor([0, 2]), batch_size=2)
    with pytest.raises(ValueError, match="non-negative"):
        WeightHead.lookup_by_source(rows, -1)


def test_source_row_selection_rejects_an_incomplete_all_class_row() -> None:
    rows = torch.ones(2, _K)
    valid = torch.tensor([[True, True, True], [True, False, True]])
    with pytest.raises(ValueError, match=r"undefined.*event, class.*\(0, 1\)"):
        WeightHead.lookup_by_source(rows, 1, valid_rows=valid)


# --------------------------------------------------------------------------------------
# 2. the estimand
# --------------------------------------------------------------------------------------


def _fit(head, y, w, steps=1500, lr=0.05):
    """Fit a bias-only head, so the optimum is analytic and convergence is fast."""
    torch.manual_seed(0)
    params = torch.zeros(1, head.output_dim, requires_grad=True)
    opt = torch.optim.Adam([params], lr=lr)
    view = _View(y, w, torch.zeros_like(y))
    for _ in range(steps):
        opt.zero_grad()
        head.loss(params.expand(y.numel(), -1), view).backward()
        opt.step()
    return params.detach()


@pytest.mark.parametrize("nll,beta", [(False, 0.5), (True, 1.0)], ids=["mse", "beta_nll_1.0"])
def test_mse_minimizer_is_conditional_mean(nll, beta) -> None:
    r"""The minimiser is `E[W|k]`, NOT the median -- the property the composition consumes.

    Skewed lognormal magnitudes with a negative-weight admixture, so mean and median are
    far apart. Asserts the fit lands on the mean. `beta=1.0` is included because the
    beta-NLL stationary condition reduces to plain mean-matching only at beta=1.
    """
    torch.manual_seed(0)
    n = 40000
    y = torch.zeros(n, dtype=torch.long)
    mag = torch.distributions.LogNormal(0.0, 1.1).sample((n,))
    sign = torch.where(torch.rand(n) < 0.08, -1.0, 1.0)
    w = mag * sign

    head = MeanWeightRegressionTask(n_classes=_K, standardize_by_z=False, nll=nll, beta=beta)
    got = _fit(head, y, w)[0, 0].item()

    true_mean = w.mean().item()
    true_median = w.median().item()
    assert abs(got - true_mean) < 0.02 * abs(true_mean)
    assert abs(got - true_mean) < abs(got - true_median)


def test_mse_head_closes_exactly_by_bias_stationarity() -> None:
    r"""Per-class closure `<w_bar>_k / <W>_k = 1` is a first-order condition for MSE.

    The head carries one output bias per class, so at any stationary point
    `dL/db_k = (2/B) sum_{i: y_i=k} (pred_i - target_i) = 0`, i.e. the predicted class
    mean equals the empirical one identically -- not approximately, and with no
    distributional assumption. This is the guarantee a density-then-invert estimator
    cannot offer, and the reason MSE stays the baseline.
    """
    torch.manual_seed(0)
    n = 30000
    y = torch.randint(0, _K, (n,))
    scale = torch.tensor([0.3, 1.0, 3.0])[y]
    w = torch.distributions.LogNormal(0.0, 1.0).sample((n,)) * scale
    w = w * torch.where(torch.rand(n) < 0.05, -1.0, 1.0)

    head = MeanWeightRegressionTask(n_classes=_K, standardize_by_z=False)
    params = _fit(head, y, w, steps=4000, lr=0.05)
    pred = head.predicted_weight_all(params.expand(n, -1), 0)

    for k in range(_K):
        m = y == k
        closure = pred[m, k].mean().item() / w[m].mean().item()
        assert abs(closure - 1.0) < 5e-3, f"class {k}: closure {closure:.5f}"


def test_manager_composes_a_binary_classifier_as_two_logits() -> None:
    """One BCE logit `z` is the two-class form `[0, z]`, `sigmoid(z) = p(class 1)`."""
    head = MeanWeightRegressionTask(n_classes=2, standardize_by_z=False, z_per_class=[1.0, 2.0])
    binary = WeightRegressionManager([ClassificationTask(n_classes=2), head], "classification", head.name, 1.0e-4)
    two_logit = WeightRegressionManager(
        [ClassificationTask(n_classes=2, loss_name="ce"), head], "classification", head.name, 1.0e-4
    )
    z = torch.tensor([[0.3], [-1.2]])
    means = torch.tensor([[0.5, 2.0], [1.5, 0.7]])

    composed = binary({"classification": z, head.name: means}, 0)
    expected = two_logit({"classification": torch.cat([torch.zeros_like(z), z], dim=-1), head.name: means}, 0)

    assert torch.allclose(composed, expected)
