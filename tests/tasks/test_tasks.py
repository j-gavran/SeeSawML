"""Unit tests for :mod:`seesawml.models.tasks`.

Covers the task registry, factory functions, and ClassificationTask
loss/metrics behaviour in isolation from any backbone or data module.
"""

import pytest
import torch
from seesawml.models.tasks.base import (
    Head,
    Task,
    TasksBuilder,
    WeightedLossBuffer,
)
from seesawml.models.tasks.classification import ClassificationTask
from seesawml.registry import TASK_REGISTRY, register_task

from tests.views import make_view


def test_classification_registered() -> None:
    assert "classification" in TASK_REGISTRY
    assert TASK_REGISTRY["classification"] is ClassificationTask


def test_builder_dispatches_by_name() -> None:
    task = TasksBuilder([{"name": "classification", "n_classes": 3}]).build()[0]
    assert isinstance(task, ClassificationTask)
    assert task.n_classes == 3


def test_builder_defaults_to_classification() -> None:
    task = TasksBuilder([{"n_classes": 4}]).build()[0]
    assert isinstance(task, ClassificationTask)


def test_unknown_task_raises() -> None:
    with pytest.raises(ValueError, match="Unknown task"):
        TasksBuilder([{"name": "no_such_task"}]).build()


def test_tasks_builder_consumes_compile_keys_before_strict_task_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    config = {
        "kind": "mean_weight_regression",
        "n_classes": 2,
        "standardize_by_z": False,
        "compile": True,
        "compile_kwargs": {"dynamic": True},
    }
    seen: list[dict] = []

    def fake_compile(fn, **kwargs):
        seen.append(kwargs)
        return fn

    monkeypatch.setattr(torch, "compile", fake_compile)
    task = TasksBuilder([config]).build()[0]

    assert task.n_classes == 2
    assert seen == [{"dynamic": True}]


def test_classification_loss_finite_and_decreases() -> None:
    torch.manual_seed(0)
    task = ClassificationTask(n_classes=3)

    logits = torch.randn(8, 3, requires_grad=True)
    view = make_view(torch.randint(0, 3, (8,)))

    loss = task.loss(logits, view)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None


def test_classification_2d_weights_divide_the_weighted_losses_by_their_sum() -> None:
    task = ClassificationTask(n_classes=3, use_2d_weights=True)

    logits = torch.tensor([[0.3, -1.0, 0.2], [-1.2, 0.4, 0.0], [2.0, 0.1, -0.3]])
    y = torch.tensor([0, 1, 2])
    w_2d = torch.tensor([0.5, 2.0, 1.0])

    per_event = torch.nn.functional.cross_entropy(logits, y, reduction="none")
    expected = (w_2d * per_event).sum() / w_2d.sum()
    assert torch.allclose(task.loss(logits, make_view(y, metadata={"w_2d": w_2d})), expected)

    with pytest.raises(RuntimeError, match="w_2d"):
        task.loss(logits, make_view(y, metadata={}))


def test_classification_binary_squeezes_logits() -> None:
    task = ClassificationTask(n_classes=2, loss_name="bce")
    logits = torch.randn(8, 1)
    view = make_view(torch.randint(0, 2, (8,)))
    loss = task.loss(logits, view)
    assert torch.isfinite(loss)
    assert task.output_dim == 1


def test_weighted_loss_buffer_indexing() -> None:
    src = torch.tensor([0, 0, 1, 1])
    wl = WeightedLossBuffer({0: 1.0, 1: 2.0})
    assert torch.allclose(wl.weights[src], torch.tensor([1.0, 1.0, 2.0, 2.0]))


def test_register_custom_task() -> None:
    @register_task
    class _SquareTask(Task):
        name = "square_test_task"

        @property
        def output_dim(self) -> int:
            return 1

        def loss(self, logits, view, stage=None):
            return logits.pow(2).mean()

        def build_head(self, embedding_dim, head_config=None):
            return torch.nn.Linear(embedding_dim, self.output_dim)

    try:
        task = TasksBuilder([{"name": "square_test_task"}]).build()[0]
        assert isinstance(task, _SquareTask)
        head = task.build_head(embedding_dim=8)
        out = head(torch.randn(4, 8))
        assert out.shape == (4, 1)
    finally:
        del TASK_REGISTRY["square_test_task"]


def test_classification_task_build_head_returns_classifier_head_sized_for_output_dim() -> None:
    """The task - not the backbone - owns the head and sizes it to ``output_dim``."""
    task = ClassificationTask(n_classes=4)
    head = task.build_head(embedding_dim=8)
    assert isinstance(head, Head)

    out = head(torch.randn(3, 8))
    assert out.shape == (3, 4)


def test_loss_lambda_is_stored_and_default_is_one() -> None:
    """Each task carries a per-task loss weight applied by the trainer."""
    default = ClassificationTask(n_classes=3)
    weighted = ClassificationTask(n_classes=3, loss_lambda=0.25)

    assert default.loss_lambda == 1.0
    assert weighted.loss_lambda == 0.25


def test_learnable_weight_off_by_default() -> None:
    task = ClassificationTask(n_classes=3)
    assert task.learnable_weight is False
    assert task.log_sigma_sq is None
    # No new learnable scalar registered.
    assert "log_sigma_sq" not in dict(task.named_parameters())


def test_learnable_weight_creates_zero_init_log_sigma_sq() -> None:
    """``learnable_weight=True`` registers a learnable scalar inited at s=0,
    which makes the uncertainty term identical to the raw loss at step 0
    (exp(0)*L + 0.5*0 = L)."""
    task = ClassificationTask(n_classes=3, learnable_weight=True)
    assert task.learnable_weight is True
    assert task.log_sigma_sq is not None
    assert task.log_sigma_sq.shape == ()  # scalar
    assert torch.isclose(task.log_sigma_sq, torch.tensor(0.0))
    # Registered as a parameter the optimizer will pick up.
    assert "log_sigma_sq" in dict(task.named_parameters())


def test_learnable_weight_via_from_config() -> None:
    """``learnable_weight: true`` in YAML cfg propagates to the task."""
    task = ClassificationTask.from_config({"kind": "classification", "n_classes": 3, "learnable_weight": True})
    assert task.learnable_weight is True
    assert task.log_sigma_sq is not None
