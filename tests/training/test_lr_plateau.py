"""Tests for the plateau-driven LR triggers used by unbounded (WSD) runs."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from seesawml.training.lr_plateau import LRPlateauTrigger
from seesawml.training.lr_schedulers import WSDScheduler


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
