from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock

import lightning as L
import pytest
import torch
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.loops.training_epoch_loop import _TrainingEpochLoop
from omegaconf import DictConfig, OmegaConf
from seesawml.training import trainer_utils
from seesawml.training.trainer_utils import get_callbacks, get_trainer
from torch.utils.data import DataLoader, IterableDataset


@pytest.fixture(autouse=True)
def _run_in_tmp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # the default checkpoint callback of Lightning writes into the working directory
    monkeypatch.chdir(tmp_path)


class _Batches(IterableDataset):
    """A dataset without a length, like the pile loaders of a training."""

    def __init__(self, n_batches: int) -> None:
        self.n_batches = n_batches

    def __iter__(self) -> Iterator[torch.Tensor]:
        for _ in range(self.n_batches):
            yield torch.ones(2)


class _Module(L.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))
        # for every validation: the epoch, the training batches done in it, and whether the epoch loop is at its end
        self.validations: list[tuple[int, int, bool]] = []

    def on_train_batch_start(self, batch: torch.Tensor, batch_idx: int) -> None:
        # with several ranks, Lightning itself calls this before every batch
        self.trainer.fit_loop.epoch_loop._broadcast_sigterm_tensor()

    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        return (self.weight * batch).sum()

    def validation_step(self, batch: torch.Tensor, batch_idx: int) -> None:
        return None

    def on_validation_start(self) -> None:
        epoch_loop = self.trainer.fit_loop.epoch_loop
        self.validations.append(
            (self.current_epoch, epoch_loop.batch_progress.current.ready, epoch_loop._num_ready_batches_reached())
        )

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.1)


def _experiment(val_check_interval: int | None, precision: str = "32-true", log_every_n_steps: int = 1) -> DictConfig:
    return OmegaConf.create(
        {
            "accelerator": "cpu",
            "devices": 1,
            "precision": precision,
            "log_every_n_steps": log_every_n_steps,
            "num_sanity_val_steps": 0,
            "check_eval_n_epoch": 1,
            "val_check_interval": val_check_interval,
            "async_checkpointing": False,
        }
    )


def _fit(val_check_interval: int | None, log_every_n_steps: int = 1) -> list[tuple[int, int, bool]]:
    """Fit two epochs of 7 batches with the trainer of `get_trainer` and return its validations."""
    training_conf = OmegaConf.create({"max_epochs": 2})
    experiment_conf = _experiment(val_check_interval, log_every_n_steps=log_every_n_steps)
    trainer = get_trainer(experiment_conf, training_conf, experiment_logger=False, callbacks=[])  # type: ignore[arg-type]

    module = _Module()
    trainer.fit(module, DataLoader(_Batches(7), batch_size=None), DataLoader(_Batches(2), batch_size=None))

    return module.validations


@pytest.mark.parametrize(
    ("precision", "has_bf16", "expected"),
    [("bf16-mixed", True, "bf16-mixed"), ("bf16-mixed", False, "16-mixed"), ("32-true", False, "32-true")],
)
def test_a_gpu_without_bf16_trains_with_16_mixed(
    monkeypatch: pytest.MonkeyPatch, precision: str, has_bf16: bool, expected: str
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation: has_bf16)
    monkeypatch.setattr(trainer_utils, "log_device_info", lambda: None)
    trainer = MagicMock()
    monkeypatch.setattr(L, "Trainer", trainer)

    get_trainer(_experiment(None, precision), OmegaConf.create({}), False, [])  # type: ignore[arg-type]
    assert trainer.call_args.kwargs["precision"] == expected


def test_without_an_interval_every_epoch_validates_at_its_end() -> None:
    assert _fit(val_check_interval=None) == [(0, 7, True), (1, 7, True)]


def test_the_interval_counts_within_each_epoch_and_the_epoch_end_validates() -> None:
    # every 3 batches of each epoch, and after its last batch
    assert _fit(val_check_interval=3) == [
        (0, 3, False),
        (0, 6, False),
        (0, 7, True),
        (1, 3, False),
        (1, 6, False),
        (1, 7, True),
    ]


def test_an_interval_on_the_last_batch_validates_once() -> None:
    assert _fit(val_check_interval=7) == [(0, 7, True), (1, 7, True)]


def test_an_interval_longer_than_the_epoch_validates_at_its_end() -> None:
    assert _fit(val_check_interval=10) == [(0, 7, True), (1, 7, True)]


def test_the_ranks_ask_for_a_sigterm_only_at_logged_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[int] = []
    monkeypatch.setattr(
        _TrainingEpochLoop, "_broadcast_sigterm_tensor", lambda loop: asked.append(loop.trainer.global_step)
    )
    _fit(val_check_interval=None, log_every_n_steps=5)

    assert asked == [0, 5, 10]


class _StallingLoss(_Module):
    """Log a validation loss that falls by 1e-3 in each of the first 3 validations, then by 1e-5 in each."""

    def validation_step(self, batch: torch.Tensor, batch_idx: int) -> None:
        n = len(self.validations)  # `on_validation_start` already counted this validation
        self.log("val_metrics/loss", 1.0 - 1e-3 * min(n, 3) - 1e-5 * max(n - 3, 0))


def test_early_stopping_ends_an_unbounded_run_after_patience_stalls() -> None:
    """A fall smaller than `early_stop_min_delta` is a stall, `early_stop_patience` of them in a row end the run."""
    training_conf = OmegaConf.create({"early_stop_patience": 2, "early_stop_min_delta": 1e-4})
    callbacks = get_callbacks(training_conf, "checkpoints", "run")
    stopping = [callback for callback in callbacks if isinstance(callback, EarlyStopping)]

    # `max_steps` only keeps a broken stop from running forever
    unbounded = OmegaConf.create({"max_epochs": None, "max_steps": 50})
    trainer = get_trainer(_experiment(3), unbounded, experiment_logger=False, callbacks=stopping)  # type: ignore[arg-type]
    module = _StallingLoss()
    trainer.fit(module, DataLoader(_Batches(7), batch_size=None), DataLoader(_Batches(2), batch_size=None))

    # three improvements, then two stalls
    assert len(module.validations) == 5


def test_early_stop_min_delta_must_not_be_negative() -> None:
    training_conf = OmegaConf.create({"early_stop_patience": 2, "early_stop_min_delta": -1e-4})
    with pytest.raises(ValueError, match="early_stop_min_delta"):
        get_callbacks(training_conf, "checkpoints", "run")
