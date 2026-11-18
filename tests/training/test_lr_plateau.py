"""Tests for the plateau-driven LR triggers used by unbounded (WSD) runs."""

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import lightning as L
import pytest
import torch
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from omegaconf import OmegaConf
from seesawml.training.lr_plateau import LRPlateauTrigger
from seesawml.training.lr_schedulers import WSDScheduler
from seesawml.training.trainer_utils import get_trainer
from torch.utils.data import DataLoader, IterableDataset


def _wsd_scheduler() -> WSDScheduler:
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    return WSDScheduler(optimizer, warmup_steps=10, max_lr=1e-3, decay_steps=100, final_lr=1e-5)


def _decay_start(scheduler: WSDScheduler) -> int | None:
    # read through a call so mypy does not narrow the attribute across the asserts
    return scheduler.decay_start_step


def _trainer(scheduler: object, global_step: int = 0) -> MagicMock:
    trainer = MagicMock()
    trainer.lr_scheduler_configs = [SimpleNamespace(scheduler=scheduler)]
    trainer.callback_metrics = {}
    trainer.sanity_checking = False
    trainer.global_step = global_step
    return trainer


def _validate(trigger: LRPlateauTrigger, trainer: MagicMock, value: float) -> None:
    """Run the hooks of one validation, in the order Lightning calls them."""
    trigger.on_validation_start(trainer, MagicMock())
    trainer.callback_metrics["val_metrics/loss"] = torch.tensor(value)
    trigger.on_validation_end(trainer, MagicMock())


class TestValidation:
    def test_unknown_mode_raises(self) -> None:
        with pytest.raises(ValueError, match="mode"):
            LRPlateauTrigger(mode="anneal")

    def test_unknown_monitor_mode_raises(self) -> None:
        with pytest.raises(ValueError, match="monitor_mode"):
            LRPlateauTrigger(monitor_mode="lower")

    def test_zero_patience_raises(self) -> None:
        with pytest.raises(ValueError, match="patience"):
            LRPlateauTrigger(patience=0)

    def test_factor_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="factor"):
            LRPlateauTrigger(factor=1.5)


class TestSchedulerBinding:
    def test_no_scheduler_raises(self) -> None:
        trainer = MagicMock()
        trainer.lr_scheduler_configs = []
        with pytest.raises(ValueError, match="no LR scheduler"):
            LRPlateauTrigger().on_train_start(trainer, MagicMock())

    def test_wrong_scheduler_raises(self) -> None:
        model = torch.nn.Linear(4, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        other = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
        with pytest.raises(ValueError, match="WSD"):
            LRPlateauTrigger().on_train_start(_trainer(other), MagicMock())


class TestCooldownMode:
    def test_fires_after_patience_and_disarms(self) -> None:
        scheduler = _wsd_scheduler()
        trigger = LRPlateauTrigger(mode="cooldown", patience=2)
        trainer = _trainer(scheduler, global_step=5000)
        trigger.on_train_start(trainer, MagicMock())

        _validate(trigger, trainer, 1.0)
        _validate(trigger, trainer, 1.1)
        assert _decay_start(scheduler) is None

        _validate(trigger, trainer, 1.2)
        assert _decay_start(scheduler) == 5000

        # One-shot: a later stall must not move the decay start.
        trainer.global_step = 9000
        _validate(trigger, trainer, 1.3)
        _validate(trigger, trainer, 1.4)
        _validate(trigger, trainer, 1.5)
        assert _decay_start(scheduler) == 5000

    def test_the_run_stops_at_the_first_validation_after_the_decay(self) -> None:
        scheduler = _wsd_scheduler()
        trigger = LRPlateauTrigger(mode="cooldown", patience=1)
        trainer = _trainer(scheduler, global_step=500)
        trainer.should_stop = False
        trigger.on_train_start(trainer, MagicMock())

        _validate(trigger, trainer, 1.0)
        _validate(trigger, trainer, 1.1)
        assert _decay_start(scheduler) == 500

        # the decay phase takes 100 steps, and the run goes on inside it
        trainer.global_step = 550
        _validate(trigger, trainer, 0.9)
        assert trainer.should_stop is False

        trainer.global_step = 600
        _validate(trigger, trainer, 0.9)
        assert trainer.should_stop is True

    def test_the_stop_is_set_before_the_module_starts_the_last_validation(self) -> None:
        # the module reads `should_stop` in its own `on_validation_start`, which Lightning calls after this one
        scheduler = _wsd_scheduler()
        trigger = LRPlateauTrigger(mode="cooldown", patience=1)
        trainer = _trainer(scheduler, global_step=500)
        trainer.should_stop = False
        trigger.on_train_start(trainer, MagicMock())
        _validate(trigger, trainer, 1.0)
        _validate(trigger, trainer, 1.1)

        trainer.global_step = 600
        trigger.on_validation_start(trainer, MagicMock())
        assert trainer.should_stop is True

    def test_improvement_resets_the_counter(self) -> None:
        scheduler = _wsd_scheduler()
        trigger = LRPlateauTrigger(mode="cooldown", patience=2)
        trainer = _trainer(scheduler)
        trigger.on_train_start(trainer, MagicMock())

        _validate(trigger, trainer, 1.0)
        _validate(trigger, trainer, 1.1)
        _validate(trigger, trainer, 0.9)
        _validate(trigger, trainer, 1.0)
        assert _decay_start(scheduler) is None

    def test_min_delta_makes_small_gains_count_as_a_stall(self) -> None:
        scheduler = _wsd_scheduler()
        trigger = LRPlateauTrigger(mode="cooldown", patience=1, min_delta=0.1)
        trainer = _trainer(scheduler)
        trigger.on_train_start(trainer, MagicMock())

        _validate(trigger, trainer, 1.0)
        _validate(trigger, trainer, 0.95)
        assert _decay_start(scheduler) is not None

    def test_max_mode_watches_for_a_falling_metric(self) -> None:
        scheduler = _wsd_scheduler()
        trigger = LRPlateauTrigger(mode="cooldown", monitor_mode="max", patience=1)
        trainer = _trainer(scheduler)
        trigger.on_train_start(trainer, MagicMock())

        _validate(trigger, trainer, 0.8)
        _validate(trigger, trainer, 0.9)
        assert _decay_start(scheduler) is None

        _validate(trigger, trainer, 0.85)
        assert _decay_start(scheduler) is not None

    def test_missing_monitor_is_skipped(self) -> None:
        scheduler = _wsd_scheduler()
        trigger = LRPlateauTrigger(mode="cooldown", patience=1)
        trainer = _trainer(scheduler)
        trigger.on_train_start(trainer, MagicMock())

        trigger.on_validation_end(trainer, MagicMock())
        trigger.on_validation_end(trainer, MagicMock())
        assert _decay_start(scheduler) is None

    def test_sanity_check_is_ignored(self) -> None:
        scheduler = _wsd_scheduler()
        trigger = LRPlateauTrigger(mode="cooldown", patience=1)
        trainer = _trainer(scheduler)
        trigger.on_train_start(trainer, MagicMock())
        trainer.sanity_checking = True

        _validate(trigger, trainer, 1.0)
        _validate(trigger, trainer, 2.0)
        assert _decay_start(scheduler) is None


class TestDropMode:
    def test_drops_on_every_stall(self) -> None:
        scheduler = _wsd_scheduler()
        trigger = LRPlateauTrigger(mode="drop", patience=1, factor=0.5, min_lr=1e-8)
        trainer = _trainer(scheduler)
        trigger.on_train_start(trainer, MagicMock())

        _validate(trigger, trainer, 1.0)
        _validate(trigger, trainer, 1.1)
        assert scheduler.max_lr == pytest.approx(5e-4)

        _validate(trigger, trainer, 1.2)
        assert scheduler.max_lr == pytest.approx(2.5e-4)

    def test_never_enters_the_decay_phase(self) -> None:
        scheduler = _wsd_scheduler()
        trigger = LRPlateauTrigger(mode="drop", patience=1)
        trainer = _trainer(scheduler)
        trigger.on_train_start(trainer, MagicMock())

        _validate(trigger, trainer, 1.0)
        _validate(trigger, trainer, 1.1)
        assert _decay_start(scheduler) is None


class TestResume:
    def test_counters_survive_a_state_dict_roundtrip(self) -> None:
        scheduler = _wsd_scheduler()
        trigger = LRPlateauTrigger(mode="cooldown", patience=3)
        trainer = _trainer(scheduler)
        trigger.on_train_start(trainer, MagicMock())

        _validate(trigger, trainer, 1.0)
        _validate(trigger, trainer, 1.1)

        resumed = LRPlateauTrigger(mode="cooldown", patience=3)
        resumed.load_state_dict(trigger.state_dict())
        resumed.on_train_start(_trainer(_wsd_scheduler()), MagicMock())

        assert resumed._best == pytest.approx(1.0)
        assert resumed._wait_count == 1

    def test_drops_are_replayed_on_resume(self) -> None:
        # WSDScheduler.load_state_dict takes max_lr from the config, so the trigger has
        # to re-apply the drops or the lr silently jumps back up after a resubmit.
        trigger = LRPlateauTrigger(mode="drop", patience=1, factor=0.5, min_lr=1e-8)
        trainer = _trainer(_wsd_scheduler())
        trigger.on_train_start(trainer, MagicMock())
        _validate(trigger, trainer, 1.0)
        _validate(trigger, trainer, 1.1)
        _validate(trigger, trainer, 1.2)

        resumed_scheduler = _wsd_scheduler()
        resumed = LRPlateauTrigger(mode="drop", patience=1, factor=0.5, min_lr=1e-8)
        resumed.load_state_dict(trigger.state_dict())
        resumed.on_train_start(_trainer(resumed_scheduler), MagicMock())

        assert resumed_scheduler.max_lr == pytest.approx(2.5e-4)

    def test_a_fired_cooldown_stays_disarmed(self) -> None:
        trigger = LRPlateauTrigger(mode="cooldown", patience=1)
        trainer = _trainer(_wsd_scheduler(), global_step=100)
        trigger.on_train_start(trainer, MagicMock())
        _validate(trigger, trainer, 1.0)
        _validate(trigger, trainer, 1.1)

        resumed_scheduler = _wsd_scheduler()
        resumed = LRPlateauTrigger(mode="cooldown", patience=1)
        resumed.load_state_dict(trigger.state_dict())
        resumed.on_train_start(_trainer(resumed_scheduler, global_step=200), MagicMock())

        _validate(resumed, _trainer(resumed_scheduler, global_step=200), 5.0)
        assert _decay_start(resumed_scheduler) is None


class _Batches(IterableDataset):
    """A dataset without a length, like the pile loaders of a training."""

    def __init__(self, n_batches: int) -> None:
        self.n_batches = n_batches

    def __iter__(self) -> Iterator[torch.Tensor]:
        for _ in range(self.n_batches):
            yield torch.ones(2)


class _StallingModule(L.LightningModule):
    """A module whose validation loss never improves, so the cooldown fires at the second validation."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))
        # for every validation: the epoch, the training batches done in it, and `should_stop` at its start
        self.validations: list[tuple[int, int, bool]] = []

    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        return (self.weight * batch).sum()

    def validation_step(self, batch: torch.Tensor, batch_idx: int) -> None:
        self.log("val_metrics/loss", torch.tensor(1.0))

    def on_validation_start(self) -> None:
        ready = self.trainer.fit_loop.epoch_loop.batch_progress.current.ready
        self.validations.append((self.current_epoch, ready, bool(self.trainer.should_stop)))

    def configure_optimizers(self) -> OptimizerLRScheduler:
        optimizer = torch.optim.SGD(self.parameters(), lr=0.1)
        scheduler = WSDScheduler(optimizer, warmup_steps=1, max_lr=0.1, decay_steps=4, final_lr=1e-3)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


def test_a_cooldown_ending_within_an_epoch_stops_at_a_validation_that_starts_with_should_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The last validation of the run starts with `should_stop` set, so the module runs every tracker in it."""
    # the default checkpoint callback of Lightning writes into the working directory
    monkeypatch.chdir(tmp_path)
    experiment_conf = OmegaConf.create(
        {
            "accelerator": "cpu",
            "devices": 1,
            "precision": "32-true",
            "log_every_n_steps": 1,
            "num_sanity_val_steps": 0,
            "check_eval_n_epoch": 1,
            "val_check_interval": 2,
            "async_checkpointing": False,
        }
    )
    trigger = LRPlateauTrigger(mode="cooldown", patience=1)
    trainer = get_trainer(experiment_conf, OmegaConf.create({"max_epochs": 5}), False, [trigger])  # type: ignore[arg-type]

    module = _StallingModule()
    trainer.fit(module, DataLoader(_Batches(7), batch_size=None), DataLoader(_Batches(1), batch_size=None))

    # 7 batches per epoch, validations every 2 batches and at the end. The cooldown fires at step 4 and decays
    # until step 8, so the epoch end at 7 is still inside it, and the run stops at batch 2 of the second epoch.
    assert module.validations == [
        (0, 2, False),
        (0, 4, False),
        (0, 6, False),
        (0, 7, False),
        (1, 2, True),
    ]
    assert trainer.global_step == 9
