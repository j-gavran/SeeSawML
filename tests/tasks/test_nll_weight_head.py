r"""Regression tests for the opt-in beta-NLL direct weight head.

This restores the still-valid coverage from the deleted legacy test on the current
`WeightHead` API. Composition parity and tracker integration now live in
`tests/inference/test_composed_wrapper.py` and `tests/training/test_composed_tracker.py`;
this file pins the task-local K/2K layout, config aliases, beta-NLL gradients, and
physical variance readout.

The NLL head emits `2K = [mu_0, ..., mu_(K-1), log_var_0, ..., log_var_(K-1)]`.
Only beta=1 gives exact finite-sample aggregate mean closure when the predicted
variance varies from event to event. Beta 0 and 0.5 still target the conditional mean
pointwise, but their aggregate bias gradient is variance-weighted.
"""

import math

import pytest
import torch

from seesawml.models.tasks.weight_regression import MeanWeightRegressionTask


class _View:
    def __init__(self, y: torch.Tensor, w: torch.Tensor) -> None:
        self.y = y.long()
        self.w = w.float()
        self.inputs: dict = {}


@pytest.mark.parametrize(
    "selector",
    [
        pytest.param({"nll": True}, id="nll-flag"),
        pytest.param({"loss": "nll"}, id="loss-nll"),
        pytest.param({"loss": "beta_nll"}, id="loss-beta-nll"),
        pytest.param({"loss": "NLL"}, id="loss-case-insensitive"),
        pytest.param({"loss": "  beta_NLL  "}, id="loss-whitespace"),
        pytest.param({"heteroscedastic": True}, id="legacy-heteroscedastic"),
    ],
)
def test_from_config_nll_selectors_build_a_2k_head(selector: dict[str, object]) -> None:
    base = {"classes": ["a", "b", "c"], "z_per_class": [0.1, 0.2, 0.3]}
    task = MeanWeightRegressionTask.from_config({**base, **selector})

    assert task.nll
    assert task.output_dim == 6
    assert task.build_head(embedding_dim=5)(torch.randn(4, 5)).shape == (4, 6)


def test_plain_default_stays_k_wide_and_unrelated_loss_raises() -> None:
    base = {"classes": ["a", "b", "c"], "z_per_class": [0.1, 0.2, 0.3]}

    default = MeanWeightRegressionTask.from_config(base)
    assert not default.nll and default.beta == 0.5 and default.output_dim == 3

    # An unrecognized `loss:` must raise -- silently building the plain K-wide
    # head would change the estimand with the failure surfacing far downstream.
    with pytest.raises(ValueError, match="`loss` must be"):
        MeanWeightRegressionTask.from_config({**base, "loss": "focal"})

    with pytest.raises(ValueError, match=r"beta must be in \[0, 1\]"):
        MeanWeightRegressionTask(n_classes=3, z_per_class=base["z_per_class"], nll=True, beta=1.5)

    # `beta` has no effect on the plain-MSE path.
    MeanWeightRegressionTask(n_classes=3, z_per_class=base["z_per_class"], nll=False, beta=9.0)


@pytest.mark.parametrize("bad_loss", ["focal", "", {"loss_name": "mse"}, 7])
def test_unknown_or_non_string_loss_is_rejected(bad_loss: object) -> None:
    with pytest.raises(ValueError, match="`loss` must be"):
        MeanWeightRegressionTask.from_config(
            {
                "classes": ["a", "b"],
                "z_per_class": [0.1, 0.2],
                "loss": bad_loss,
            }
        )


def test_beta_nll_loss_and_both_output_blocks_have_finite_gradients() -> None:
    torch.manual_seed(3)
    k = 3
    batch_size = 48
    task = MeanWeightRegressionTask(n_classes=k, standardize_by_z=False, nll=True, beta=0.5)
    view = _View(torch.arange(batch_size) % k, torch.randn(batch_size) * 2.0 - 0.4)
    logits = torch.randn(batch_size, 2 * k, requires_grad=True)

    loss = task.loss(logits, view)
    assert torch.isfinite(loss)
    loss.backward()

    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[:, :k].abs().sum() > 0
    assert logits.grad[:, k:].abs().sum() > 0


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_beta_nll_matches_the_stop_gradient_weighted_objective(beta: float) -> None:
    task = MeanWeightRegressionTask(n_classes=2, standardize_by_z=False, nll=True, beta=beta)
    view = _View(torch.tensor([0, 1, 0]), torch.tensor([0.0, -1.0, 3.0]))
    logits = torch.tensor(
        [
            [1.0, 8.0, math.log(2.0), -4.0],
            [7.0, -2.0, 3.0, math.log(0.5)],
            [2.0, 6.0, math.log(4.0), -5.0],
        ]
    )

    realized_mean = torch.tensor([1.0, -2.0, 2.0])
    realized_log_variance = torch.tensor([math.log(2.0), math.log(0.5), math.log(4.0)])
    nll = 0.5 * ((view.w - realized_mean).square() * torch.exp(-realized_log_variance) + realized_log_variance)
    expected = (torch.exp(beta * realized_log_variance) * nll).mean()

    assert task.loss(logits, view) == pytest.approx(expected.item(), rel=1e-6)


@pytest.mark.parametrize(
    ("beta", "expected_gradient"),
    [
        pytest.param(0.0, 0.375, id="beta-0-is-variance-weighted"),
        pytest.param(0.5, 0.25, id="beta-half-is-variance-weighted"),
        pytest.param(1.0, 0.0, id="beta-1-closes"),
    ],
)
def test_only_beta_one_has_exact_aggregate_mean_stationarity(beta: float, expected_gradient: float) -> None:
    """At the empirical mean, varying variances cancel the bias gradient only for beta=1."""
    task = MeanWeightRegressionTask(n_classes=2, standardize_by_z=False, nll=True, beta=beta)
    view = _View(torch.zeros(2, dtype=torch.long), torch.tensor([0.0, 2.0]))
    shared_mean = torch.tensor(1.0, requires_grad=True)  # exactly mean(view.w)
    mean_block = torch.stack((shared_mean.expand(2), torch.zeros(2)), dim=1)
    log_variance_block = torch.tensor([[0.0, 0.0], [math.log(4.0), 0.0]])
    logits = torch.cat((mean_block, log_variance_block), dim=1)

    task.loss(logits, view).backward()

    assert shared_mean.grad is not None
    assert shared_mean.grad.item() == pytest.approx(expected_gradient, abs=1e-7)


def test_variance_readout_is_in_physical_weight_squared_units() -> None:
    task = MeanWeightRegressionTask(
        n_classes=2,
        standardize_by_z=True,
        z_per_class=[2.0, 3.0],
        z_per_source_class=[[2.0, 3.0], [4.0, 5.0]],
        z_per_source_class_valid=[[True, True], [True, True]],
        z_source_names=["source-a", "source-b"],
        nll=True,
    )
    standardized_variance = torch.tensor([[1.5, 2.0], [3.0, 4.0]])
    logits = torch.cat((torch.randn(2, 2), standardized_variance.log()), dim=1)

    got = task.predicted_weight_variance_all(logits, torch.tensor([0, 1]))
    physical_scales = torch.tensor([[2.0, 3.0], [4.0, 5.0]])

    assert got is not None
    assert torch.allclose(got, standardized_variance * physical_scales.square(), atol=1e-6)

    plain = MeanWeightRegressionTask(n_classes=2, standardize_by_z=False)
    assert plain.predicted_weight_variance_all(torch.zeros(2, 2), 0) is None


@pytest.mark.parametrize(
    "bad_logits",
    [
        pytest.param(torch.zeros(3, 3), id="k-wide-nll-output"),
        pytest.param(torch.zeros(3, 9), id="three-k-wide-output"),
        pytest.param(torch.zeros(6), id="rank-one-output"),
    ],
)
def test_nll_readouts_and_loss_reject_malformed_layouts(bad_logits: torch.Tensor) -> None:
    task = MeanWeightRegressionTask(n_classes=3, standardize_by_z=False, nll=True)
    view = _View(torch.tensor([0, 1, 2]), torch.ones(3))

    with pytest.raises(ValueError, match="expected logits with shape"):
        task.predicted_weight_all(bad_logits, 0)
    with pytest.raises(ValueError, match="expected logits with shape"):
        task.predicted_weight_variance_all(bad_logits, 0)
    with pytest.raises(ValueError, match="expected logits with shape"):
        task.predicted_weight(bad_logits, view)
    with pytest.raises(ValueError, match="expected logits with shape"):
        task.loss(bad_logits, view)


def test_plain_head_rejects_a_2k_layout() -> None:
    task = MeanWeightRegressionTask(n_classes=3, standardize_by_z=False)
    with pytest.raises(ValueError, match=r"shape \(B, 3\)"):
        task.predicted_weight_all(torch.zeros(2, 6), 0)
