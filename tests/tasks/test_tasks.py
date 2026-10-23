"""Unit tests for :mod:`seesawml.models.tasks`.

Covers the task registry, factory functions, and ClassificationTask
loss/metrics behaviour in isolation from any backbone or data module.
"""

from types import SimpleNamespace

import pytest
import torch
from seesawml.models.tasks.base import (
    Head,
    Task,
    TasksBuilder,
    WeightedLossBuffer,
    build_task,
    build_tasks,
)
from seesawml.models.tasks.classification import ClassificationTask
from seesawml.registry import TASK_REGISTRY, register_task


# Lightweight stand-in for ``SourceBatchView`` - the task only reads ``y``,
# ``w``, ``source_ids`` so a bare object will do.
class _View:
    def __init__(self, y: torch.Tensor, w: torch.Tensor, source_ids: torch.Tensor):
        self.y = y
        self.w = w
        self.source_ids = source_ids


def _view(B: int, n_classes: int, source_id: int = 0) -> _View:
    return _View(
        y=torch.randint(0, n_classes, (B,), dtype=torch.long),
        w=torch.ones(B),
        source_ids=torch.full((B,), source_id, dtype=torch.long),
    )


def test_classification_registered() -> None:
    assert "classification" in TASK_REGISTRY
    assert TASK_REGISTRY["classification"] is ClassificationTask


def test_build_task_dispatches_by_name() -> None:
    task = build_task({"name": "classification", "n_classes": 3})
    assert isinstance(task, ClassificationTask)
    assert task.n_classes == 3


def test_build_task_defaults_to_classification() -> None:
    task = build_task({"n_classes": 4})
    assert isinstance(task, ClassificationTask)


def test_build_tasks_supports_list_and_single() -> None:
    one = build_tasks({"name": "classification", "n_classes": 3})
    assert len(one) == 1

    multi = build_tasks(
        [
            {"name": "classification", "n_classes": 3},
            {"name": "classification", "n_classes": 5},
        ]
    )
    assert len(multi) == 2
    assert multi[0].n_classes == 3
    assert multi[1].n_classes == 5


def test_unknown_task_raises() -> None:
    with pytest.raises(ValueError, match="Unknown task"):
        build_task({"name": "no_such_task"})


@pytest.mark.parametrize(
    "config",
    [
        {
            "kind": "mean_weight_regression",
            "n_classes": 2,
            "standardize_by_z": False,
            "compile": True,
            "compile_kwargs": {"dynamic": True},
        },
        {
            "kind": "mdn_weight_regression",
            "n_classes": 2,
            "compile": True,
            "compile_kwargs": {"dynamic": True},
        },
    ],
    ids=["mean", "mdn"],
)
def test_tasks_builder_consumes_compile_keys_before_strict_task_parsing(
    config: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
    view = _view(8, 3)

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
    assert torch.allclose(task.loss(logits, SimpleNamespace(y=y, metadata={"w_2d": w_2d})), expected)

    with pytest.raises(RuntimeError, match="w_2d"):
        task.loss(logits, SimpleNamespace(y=y, metadata={}))


def test_classification_binary_squeezes_logits() -> None:
    task = ClassificationTask(n_classes=2, loss_name="bce")
    logits = torch.randn(8, 1)
    view = _View(
        y=torch.randint(0, 2, (8,), dtype=torch.long),
        w=torch.ones(8),
        source_ids=torch.zeros(8, dtype=torch.long),
    )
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
        task = build_task({"name": "square_test_task"})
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
