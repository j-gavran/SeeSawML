"""Unit tests for :class:`seesawml.models.tasks.auxiliary.WeightPredictionTask`.

Three-headed (output_dim = 3):

* scalar 0 -> ``mu`` for ``log_b(|w| + eps)`` (Gaussian NLL).
* scalar 1 -> ``rho``, mapped to ``sigma = softplus(rho) + sigma_min``.
* scalar 2 -> sign logit, BCE-trained against ``target = (w >= 0)``.

Combined loss: ``mag_weight * gaussian_nll + sign_weight * bce_sign``.
"""

from __future__ import annotations

import math

import pytest
import torch
from seesawml.models.tasks.auxiliary import WeightPredictionTask
from seesawml.models.tasks.base import build_task
from seesawml.registry import TASK_REGISTRY


class _View:
    def __init__(self, w):
        self.w = w
        self.y = torch.zeros(w.shape[0], dtype=torch.long)
        self.source_ids = torch.zeros_like(self.y)
        self.inputs = {}


def _perfect_logits(task: WeightPredictionTask, w: torch.Tensor) -> torch.Tensor:
    """Build (B, 3) logits that satisfy all three heads.

    - mu = log_b(|w| + eps)         (matches log target -> z = 0)
    - rho such that sigma = 1       (so log(sigma) = 0 in NLL)
    - sign_logit = +/- big          (BCE -> ~0 within tolerance)
    """
    log_mag = task._log_target(w)
    sign_target = task._sign_target(w)
    big = torch.full_like(log_mag, 30.0)
    sign_logit = torch.where(sign_target > 0.5, big, -big)

    # softplus(rho) + sigma_min ≈ 1.0  =>  rho ≈ log(exp(1 - sigma_min) - 1)
    sigma_min = task.sigma_min
    target_softplus = max(1.0 - sigma_min, 1.0e-6)
    rho_value = math.log(math.expm1(target_softplus))
    rho = torch.full_like(log_mag, rho_value)

    return torch.stack([log_mag, rho, sign_logit], dim=-1)


def test_weight_prediction_registered() -> None:
    assert "weight_prediction" in TASK_REGISTRY
    assert TASK_REGISTRY["weight_prediction"] is WeightPredictionTask


def test_output_dim_is_three() -> None:
    """Three heads: mu, rho (Gaussian NLL on |w|) + sign logit."""
    task = WeightPredictionTask()
    assert task.output_dim == 3


def test_log_target_uses_log10_by_default() -> None:
    task = WeightPredictionTask(log_base=10.0)
    w = torch.tensor([1.0, 10.0, 100.0])
    target = task._log_target(w)
    assert torch.allclose(target, torch.tensor([0.0, 1.0, 2.0]), atol=1e-4)


def test_log_target_handles_negative_weights() -> None:
    """Magnitude head ignores sign; only |w| matters."""
    task = WeightPredictionTask(log_base=10.0)
    w = torch.tensor([-10.0, 10.0])
    target = task._log_target(w)
    assert torch.allclose(target, torch.tensor([1.0, 1.0]), atol=1e-4)


def test_log_target_handles_zero_weights_without_inf() -> None:
    task = WeightPredictionTask(log_base=10.0)
    w = torch.tensor([0.0])
    target = task._log_target(w)
    assert torch.isfinite(target).all()


def test_sign_target_is_binary() -> None:
    """Sign target is 1 for w >= 0, 0 for NLO negative weights."""
    task = WeightPredictionTask()
    w = torch.tensor([-2.0, -0.1, 0.0, 0.1, 5.0])
    target = task._sign_target(w)
    assert target.tolist() == [0.0, 0.0, 1.0, 1.0, 1.0]


def test_loss_is_near_zero_when_all_heads_perfect() -> None:
    """mu = log target, sigma = 1 (so log(sigma) = 0), sign logit ~ +/- inf -> loss ~ 0."""
    task = WeightPredictionTask()
    w = torch.tensor([1.0, 10.0, -100.0, -0.5])
    view = _View(w)
    logits = _perfect_logits(task, w)
    loss = task.loss(logits, view)
    assert loss.item() < 1e-3


def test_loss_is_positive_when_pred_far_off() -> None:
    task = WeightPredictionTask()
    w = torch.tensor([1.0, 10.0, 100.0])
    view = _View(w)
    pred = torch.zeros(3, 3)
    loss = task.loss(pred, view)
    assert loss.item() > 0.0


def test_loss_responds_to_sign_errors() -> None:
    """Wrong sign predictions make the loss strictly larger."""
    task = WeightPredictionTask(sign_weight=1.0)
    w = torch.tensor([1.0, -1.0])
    view = _View(w)

    correct = _perfect_logits(task, w)
    flipped = correct.clone()
    flipped[:, 2] *= -1.0  # flip the sign logit

    assert task.loss(flipped, view).item() > task.loss(correct, view).item() + 1e-3


def test_sign_weight_zero_disables_sign_head_in_loss() -> None:
    """With sign_weight=0 the sign branch contributes nothing."""
    task = WeightPredictionTask(sign_weight=0.0)
    w = torch.tensor([1.0, -10.0])
    view = _View(w)

    log_mag = task._log_target(w)
    sigma_min = task.sigma_min
    rho_value = math.log(math.expm1(max(1.0 - sigma_min, 1.0e-6)))
    rho = torch.full_like(log_mag, rho_value)
    logits = torch.stack([log_mag, rho, torch.zeros(2)], dim=-1)

    loss = task.loss(logits, view)
    assert loss.item() < 1e-3


def test_mag_weight_zero_disables_magnitude_head_in_loss() -> None:
    """With mag_weight=0 only the sign branch contributes."""
    task = WeightPredictionTask(mag_weight=0.0)
    w = torch.tensor([1.0, -1.0])
    view = _View(w)

    sign_target = task._sign_target(w)
    big = torch.full_like(sign_target, 30.0)
    sign_logit = torch.where(sign_target > 0.5, big, -big)
    logits = torch.stack([torch.zeros(2), torch.zeros(2), sign_logit], dim=-1)

    loss = task.loss(logits, view)
    assert loss.item() < 1e-10


def test_gradient_flows_through_all_heads() -> None:
    task = WeightPredictionTask()
    head = task.build_head(embedding_dim=8)
    repr_ = torch.randn(4, 8, requires_grad=True)
    pred = head(repr_)
    view = _View(torch.tensor([1.0, 10.0, -100.0, 1000.0]))
    loss = task.loss(pred, view)
    loss.backward()
    assert repr_.grad is not None
    assert repr_.grad.abs().sum().item() > 0.0


def test_metrics_report_log_mae_and_sign_auc() -> None:
    task = WeightPredictionTask()
    w = torch.tensor([1.0, -10.0])
    view = _View(w)
    logits = _perfect_logits(task, w)
    metrics = task.metrics(logits, view)
    assert "mae_log_w" in metrics
    assert "sigma_log_w_mean" in metrics
    assert "sign_auc" in metrics
    assert metrics["mae_log_w"].item() == pytest.approx(0.0, abs=1e-6)
    # perfect sign ranking (positives above negatives) -> AUC = 1.0
    assert metrics["sign_auc"].item() == pytest.approx(1.0, abs=1e-6)


def test_metrics_sign_auc_drops_when_sign_wrong() -> None:
    task = WeightPredictionTask()
    w = torch.tensor([1.0, -1.0, 1.0, -1.0])
    view = _View(w)
    logits = _perfect_logits(task, w)
    logits[:, 2] = -logits[:, 2]
    metrics = task.metrics(logits, view)
    # fully anti-ranked (negatives above positives) -> AUC = 0.0
    assert metrics["sign_auc"].item() == pytest.approx(0.0, abs=1e-6)


def test_metrics_sign_auc_chance_on_single_class_batch() -> None:
    # AUC is undefined when only one sign is present; the metric returns
    # 0.5 (chance) rather than corrupting the epoch average with a NaN/0.
    task = WeightPredictionTask()
    w = torch.tensor([1.0, 10.0, 100.0])  # all positive
    view = _View(w)
    logits = _perfect_logits(task, w)
    metrics = task.metrics(logits, view)
    assert metrics["sign_auc"].item() == pytest.approx(0.5, abs=1e-6)


def test_invalid_log_base_raises() -> None:
    with pytest.raises(ValueError, match="log_base"):
        WeightPredictionTask(log_base=1.0)


def test_from_config_parses_log_base_lambda_and_branch_weights() -> None:
    cfg = {
        "kind": "weight_prediction",
        "log_base": 2.0,
        "lambda": 0.1,
        "mag_weight": 0.75,
        "sign_weight": 0.25,
    }
    task = WeightPredictionTask.from_config(cfg)
    assert task.log_base == 2.0
    assert task.loss_lambda == 0.1
    assert task.mag_weight == 0.75
    assert task.sign_weight == 0.25


def test_from_config_via_registry() -> None:
    task = build_task({"name": "weight_prediction"})
    assert isinstance(task, WeightPredictionTask)


def test_natural_log_base() -> None:
    task = WeightPredictionTask(log_base=math.e)
    w = torch.tensor([1.0, math.e])
    target = task._log_target(w)
    assert torch.allclose(target, torch.tensor([0.0, 1.0]), atol=1e-4)
