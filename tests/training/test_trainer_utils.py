from collections.abc import Iterator

import lightning as L
import torch
from seesawml.training.trainer_utils import validate_at_epoch_end
from torch.utils.data import DataLoader, IterableDataset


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


def _fit(val_check_interval: int, at_epoch_end: bool) -> list[tuple[int, int, bool]]:
    """Fit two epochs of 7 batches, validating every `val_check_interval` batches as `get_trainer` sets it up."""
    module = _Module()
    trainer = L.Trainer(
        max_epochs=2,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        val_check_interval=val_check_interval,
        check_val_every_n_epoch=None,
    )
    if at_epoch_end:
        validate_at_epoch_end(trainer)

    trainer.fit(module, DataLoader(_Batches(7), batch_size=None), DataLoader(_Batches(2), batch_size=None))

    return module.validations


def test_lightning_alone_does_not_validate_at_the_end_of_an_epoch() -> None:
    # every 3 batches of the whole run: batches 3 and 6 of the first epoch, 2 and 5 of the second
    assert _fit(val_check_interval=3, at_epoch_end=False) == [
        (0, 3, False),
        (0, 6, False),
        (1, 2, False),
        (1, 5, False),
    ]


def test_validate_at_epoch_end_adds_one_validation_after_the_last_batch() -> None:
    assert _fit(val_check_interval=3, at_epoch_end=True) == [
        (0, 3, False),
        (0, 6, False),
        (0, 7, True),
        (1, 2, False),
        (1, 5, False),
        (1, 7, True),
    ]


def test_validate_at_epoch_end_does_not_validate_twice() -> None:
    # the validation of the interval falls on the last batch of the epoch
    assert _fit(val_check_interval=7, at_epoch_end=True) == [(0, 7, True), (1, 7, True)]
