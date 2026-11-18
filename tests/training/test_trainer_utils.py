from collections.abc import Iterator
from pathlib import Path

import lightning as L
import pytest
import torch
from omegaconf import OmegaConf
from seesawml.training.trainer_utils import get_trainer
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


def _fit(val_check_interval: int | None) -> list[tuple[int, int, bool]]:
    """Fit two epochs of 7 batches with the trainer of `get_trainer` and return its validations."""
    experiment_conf = OmegaConf.create(
        {
            "accelerator": "cpu",
            "devices": 1,
            "precision": "32-true",
            "log_every_n_steps": 1,
            "num_sanity_val_steps": 0,
            "check_eval_n_epoch": 1,
            "val_check_interval": val_check_interval,
            "async_checkpointing": False,
        }
    )
    training_conf = OmegaConf.create({"max_epochs": 2})
    trainer = get_trainer(experiment_conf, training_conf, experiment_logger=False, callbacks=[])  # type: ignore[arg-type]

    module = _Module()
    trainer.fit(module, DataLoader(_Batches(7), batch_size=None), DataLoader(_Batches(2), batch_size=None))

    return module.validations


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
