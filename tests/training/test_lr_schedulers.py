import math

import pytest
import torch

from seesawml.training.lr_schedulers import (
    CosineSWALRScheduler,
    WSDScheduler,
    get_lr_scheduler,
    select_nn_lr_scheduler,
)
from torch.optim.lr_scheduler import LRScheduler
from torch.optim.swa_utils import SWALR


def _scheduler(**kwargs: object) -> WSDScheduler:
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    params: dict = {
        "warmup_steps": 100,
        "max_lr": 1e-3,
        "decay_steps": 1000,
        "min_lr": 1e-5,
        "final_lr": 1e-5,
    }
    params.update(kwargs)
    return WSDScheduler(optimizer, **params)  # type: ignore[arg-type]


def _lr(scheduler: LRScheduler) -> float:
    return float(scheduler.optimizer.param_groups[0]["lr"])


def _run_to(scheduler: LRScheduler, step: int) -> float:
    while scheduler.last_epoch < step:
        scheduler.step()
    return _lr(scheduler)


class TestWSDValidation:
    def test_negative_warmup_raises(self) -> None:
        with pytest.raises(ValueError, match="warmup_steps"):
            _scheduler(warmup_steps=-1)

    def test_zero_decay_steps_raises(self) -> None:
        with pytest.raises(ValueError, match="decay_steps"):
            _scheduler(decay_steps=0)

    def test_unknown_anneal_strategy_raises(self) -> None:
        with pytest.raises(ValueError, match="anneal_strategy"):
            _scheduler(anneal_strategy="quadratic")

    def test_negative_decay_start_raises(self) -> None:
        with pytest.raises(ValueError, match="decay_start_step"):
            _scheduler(decay_start_step=-5)


class TestWSDWarmupAndStable:
    def test_starts_at_min_lr(self) -> None:
        assert _lr(_scheduler()) == pytest.approx(1e-5)

    def test_reaches_max_lr_at_warmup_steps(self) -> None:
        assert _run_to(_scheduler(), 100) == pytest.approx(1e-3)

    def test_half_way_through_warmup(self) -> None:
        assert _run_to(_scheduler(), 50) == pytest.approx(1e-5 + 0.5 * (1e-3 - 1e-5))

    def test_zero_warmup_starts_at_max_lr(self) -> None:
        assert _lr(_scheduler(warmup_steps=0)) == pytest.approx(1e-3)

    def test_stable_phase_never_ends(self) -> None:
        # The whole point: no total_steps, so it holds at max_lr for as long as it runs.
        scheduler = _scheduler()
        assert _run_to(scheduler, 10_000) == pytest.approx(1e-3)


class TestWSDDecay:
    @pytest.mark.parametrize("strategy", ["linear", "inv_sqrt", "cos"])
    def test_decays_from_max_to_final(self, strategy: str) -> None:
        scheduler = _scheduler(anneal_strategy=strategy, decay_start_step=500)
        assert _run_to(scheduler, 500) == pytest.approx(1e-3)
        assert _run_to(scheduler, 1500) == pytest.approx(1e-5)

    @pytest.mark.parametrize("strategy", ["linear", "inv_sqrt", "cos"])
    def test_holds_at_final_lr_past_decay_steps(self, strategy: str) -> None:
        scheduler = _scheduler(anneal_strategy=strategy, decay_start_step=500)
        assert _run_to(scheduler, 5000) == pytest.approx(1e-5)

    def test_linear_midpoint(self) -> None:
        scheduler = _scheduler(anneal_strategy="linear", decay_start_step=500)
        assert _run_to(scheduler, 1000) == pytest.approx(1e-5 + 0.5 * (1e-3 - 1e-5))

    def test_inv_sqrt_is_more_aggressive_than_linear(self) -> None:
        linear = _run_to(_scheduler(anneal_strategy="linear", decay_start_step=0), 500)
        inv_sqrt = _run_to(_scheduler(anneal_strategy="inv_sqrt", decay_start_step=0), 500)
        assert inv_sqrt < linear

    def test_cos_midpoint(self) -> None:
        scheduler = _scheduler(anneal_strategy="cos", decay_start_step=500)
        expected = 1e-5 + (1e-3 - 1e-5) * 0.5 * (1 + math.cos(math.pi * 0.5))
        assert _run_to(scheduler, 1000) == pytest.approx(expected)


class TestWSDWithoutDecaySteps:
    """`lr_plateau: drop` never decays, so the config carries no `decay_steps`."""

    def test_stays_stable_forever(self) -> None:
        scheduler = _scheduler(decay_steps=None)
        assert _run_to(scheduler, 100) == pytest.approx(1e-3)
        assert _run_to(scheduler, 100_000) == pytest.approx(1e-3)

    def test_drop_lr_still_works(self) -> None:
        scheduler = _scheduler(decay_steps=None)
        _run_to(scheduler, 200)
        scheduler.drop_lr(0.5, min_lr=1e-8)
        assert _run_to(scheduler, 300) == pytest.approx(5e-4)

    def test_all_three_decay_settings_may_be_null(self) -> None:
        scheduler = _scheduler(decay_steps=None, final_lr=None, anneal_strategy=None)
        assert _run_to(scheduler, 100_000) == pytest.approx(1e-3)
        assert scheduler.final_lr == pytest.approx(1e-6)
        assert scheduler.anneal_strategy == "linear"

    def test_decay_start_step_in_the_config_raises(self) -> None:
        with pytest.raises(ValueError, match="decay_steps"):
            _scheduler(decay_steps=None, decay_start_step=100)

    def test_start_decay_raises(self) -> None:
        scheduler = _scheduler(decay_steps=None)
        with pytest.raises(ValueError, match="decay_steps"):
            scheduler.start_decay(100)

    def test_decay_start_step_from_the_checkpoint_raises(self) -> None:
        fired = _scheduler()
        _run_to(fired, 500)
        fired.start_decay(500)

        with pytest.raises(ValueError, match="decay_steps"):
            _scheduler(decay_steps=None).load_state_dict(fired.state_dict())


class TestWSDStartDecay:
    def test_start_decay_sets_the_step(self) -> None:
        scheduler = _scheduler()
        _run_to(scheduler, 500)
        scheduler.start_decay(500)
        assert _run_to(scheduler, 1500) == pytest.approx(1e-5)

    def test_start_decay_is_idempotent(self) -> None:
        scheduler = _scheduler()
        scheduler.start_decay(500)
        scheduler.start_decay(900)
        assert scheduler.decay_start_step == 500


class TestWSDDropLr:
    def test_drop_lowers_the_stable_lr(self) -> None:
        scheduler = _scheduler()
        _run_to(scheduler, 200)
        scheduler.drop_lr(0.5, min_lr=1e-6)
        assert _run_to(scheduler, 300) == pytest.approx(5e-4)

    def test_drop_floors_at_min_lr(self) -> None:
        scheduler = _scheduler()
        for _ in range(20):
            scheduler.drop_lr(0.1, min_lr=1e-6)
        assert scheduler.max_lr == pytest.approx(1e-6)

    def test_drop_keeps_final_lr_below_max_lr(self) -> None:
        # Otherwise a later decay phase would ramp the lr up instead of down.
        scheduler = _scheduler(final_lr=1e-4)
        scheduler.drop_lr(0.01, min_lr=1e-8)
        assert scheduler.final_lr <= scheduler.max_lr


class TestWSDResume:
    def test_config_decay_start_beats_stable_checkpoint(self) -> None:
        # The manual two-run cooldown: the stable run never decayed, so its state has
        # `decay_start_step: None`. Restoring that would silently skip the cooldown.
        stable = _scheduler()
        state = _run_and_state(stable, 300_000)

        cooldown = _scheduler(decay_start_step=300_000)
        cooldown.load_state_dict(state)

        assert cooldown.decay_start_step == 300_000
        assert _lr(_run_step(cooldown)) == pytest.approx(1e-3, rel=1e-3)
        assert _run_to(cooldown, 301_000) == pytest.approx(1e-5)

    def test_checkpoint_decay_start_used_when_config_is_null(self) -> None:
        # A plateau-triggered cooldown has to survive a SLURM resubmit.
        fired = _scheduler()
        _run_to(fired, 250_000)
        fired.start_decay(250_000)
        state = fired.state_dict()

        resumed = _scheduler()
        resumed.load_state_dict(state)

        assert resumed.decay_start_step == 250_000

    def test_schedule_shape_always_comes_from_the_config(self) -> None:
        old = _scheduler(decay_steps=1000, max_lr=1e-3)
        state = _run_and_state(old, 500)

        new = _scheduler(decay_steps=250, max_lr=5e-4)
        new.load_state_dict(state)

        assert new.decay_steps == 250
        assert new.max_lr == pytest.approx(5e-4)
        assert new.last_epoch == 500

    def test_foreign_state_without_decay_start_step(self) -> None:
        # A checkpoint written by a different scheduler class has no such key.
        scheduler = _scheduler()
        scheduler.load_state_dict({"last_epoch": 42})
        assert scheduler.last_epoch == 42
        assert scheduler.decay_start_step is None


class TestWSDDecayStepsPerc:
    """`decay_steps_perc` sets the decay length from the stable-phase steps."""

    def test_both_set_raises(self) -> None:
        with pytest.raises(ValueError, match="not both"):
            _scheduler(decay_steps_perc=0.1)

    def test_non_positive_raises(self) -> None:
        with pytest.raises(ValueError, match="decay_steps_perc"):
            _scheduler(decay_steps=None, decay_steps_perc=0.0)

    def test_no_decay_steps_before_the_decay_starts(self) -> None:
        scheduler = _scheduler(decay_steps=None, decay_steps_perc=0.1)
        assert _run_to(scheduler, 5000) == pytest.approx(1e-3)
        assert scheduler.decay_steps is None
        assert scheduler.stable_steps is None

    def test_start_decay_counts_the_stable_steps(self) -> None:
        # warmup ends at step 100, so 4900 stable steps and a decay of 490
        scheduler = _scheduler(decay_steps=None, decay_steps_perc=0.1)
        _run_to(scheduler, 5000)
        scheduler.start_decay(5000)

        assert scheduler.stable_steps == 4900
        assert scheduler.decay_steps == 490
        assert _run_to(scheduler, 5245) == pytest.approx(1e-5 + 0.5 * (1e-3 - 1e-5))
        assert _run_to(scheduler, 5490) == pytest.approx(1e-5)

    def test_decay_start_step_in_the_config(self) -> None:
        scheduler = _scheduler(decay_steps=None, decay_steps_perc=0.25, decay_start_step=500)
        assert scheduler.stable_steps == 400
        assert scheduler.decay_steps == 100

    def test_decay_during_warmup_is_one_step(self) -> None:
        scheduler = _scheduler(decay_steps=None, decay_steps_perc=0.1, decay_start_step=50)
        assert scheduler.stable_steps == 0
        assert scheduler.decay_steps == 1

    def test_stable_steps_are_in_the_state(self) -> None:
        fired = _scheduler(decay_steps=None, decay_steps_perc=0.1)
        _run_to(fired, 5000)
        fired.start_decay(5000)
        state = fired.state_dict()

        assert state["stable_steps"] == 4900
        assert state["decay_steps"] == 490

    def test_resume_sets_decay_steps_from_the_checkpoint_start(self) -> None:
        fired = _scheduler(decay_steps=None, decay_steps_perc=0.1)
        _run_to(fired, 5000)
        fired.start_decay(5000)
        state = _run_and_state(fired, 5100)

        resumed = _scheduler(decay_steps=None, decay_steps_perc=0.1)
        resumed.load_state_dict(state)

        assert resumed.decay_start_step == 5000
        assert resumed.stable_steps == 4900
        assert resumed.decay_steps == 490


def _run_step(scheduler: WSDScheduler) -> WSDScheduler:
    scheduler.step()
    return scheduler


def _run_and_state(scheduler: WSDScheduler, step: int) -> dict:
    _run_to(scheduler, step)
    return scheduler.state_dict()


class TestSWALR:
    def test_resolves_to_the_torch_scheduler(self) -> None:
        assert get_lr_scheduler("SWALR") is SWALR

    def test_anneals_to_swa_lr_then_holds(self) -> None:
        model = torch.nn.Linear(4, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        scheduler = select_nn_lr_scheduler(
            "SWALR", optimizer, {"swa_lr": 1e-4, "anneal_epochs": 10, "anneal_strategy": "linear"}
        )

        for _ in range(10):
            scheduler.step()
        assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-4)

        for _ in range(100):
            scheduler.step()
        assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-4)


def _cosine_swalr(**kwargs: object) -> CosineSWALRScheduler:
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    params: dict = {"T_max": 300, "swa_start": 160, "swa_lr": 5e-4, "anneal_steps": 10, "anneal_strategy": "linear"}
    params.update(kwargs)
    return CosineSWALRScheduler(optimizer, **params)  # type: ignore[arg-type]


def _cosine(base_lr: float, step: int, t_max: int, min_lr: float = 0.0) -> float:
    return min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * step / t_max))


class TestCosineSWALR:
    def test_resolves_by_name(self) -> None:
        assert get_lr_scheduler("CosineSWALR") is CosineSWALRScheduler

    def test_starts_at_the_optimizer_lr(self) -> None:
        assert _lr(_cosine_swalr()) == pytest.approx(1e-3)

    def test_follows_the_cosine_before_the_switch(self) -> None:
        assert _run_to(_cosine_swalr(), 150) == pytest.approx(_cosine(1e-3, 150, 300))

    def test_anneal_starts_from_the_rate_the_cosine_left(self) -> None:
        scheduler = _cosine_swalr()
        at_switch = _cosine(1e-3, 160, 300)
        assert _run_to(scheduler, 160) == pytest.approx(at_switch)
        # linear anneal, half way through: midpoint between the cosine's rate and swa_lr
        assert _run_to(scheduler, 165) == pytest.approx(0.5 * (at_switch + 5e-4))

    @pytest.mark.parametrize("strategy", ["linear", "cos"])
    def test_reaches_swa_lr_then_holds(self, strategy: str) -> None:
        scheduler = _cosine_swalr(anneal_strategy=strategy)
        assert _run_to(scheduler, 170) == pytest.approx(5e-4)
        assert _run_to(scheduler, 5000) == pytest.approx(5e-4)

    def test_cosine_finishes_first_when_t_max_equals_swa_start(self) -> None:
        scheduler = _cosine_swalr(T_max=160, min_lr=1e-6)
        assert _run_to(scheduler, 160) == pytest.approx(1e-6)
        assert _run_to(scheduler, 170) == pytest.approx(5e-4)

    def test_holds_at_min_lr_when_swa_start_is_past_t_max(self) -> None:
        scheduler = _cosine_swalr(T_max=100, min_lr=1e-6)
        assert _run_to(scheduler, 130) == pytest.approx(1e-6)

    def test_zero_anneal_steps_switches_at_once(self) -> None:
        assert _run_to(_cosine_swalr(anneal_steps=0), 160) == pytest.approx(5e-4)

    def test_invalid_args_raise(self) -> None:
        with pytest.raises(ValueError, match="T_max"):
            _cosine_swalr(T_max=0)
        with pytest.raises(ValueError, match="swa_start"):
            _cosine_swalr(swa_start=0)
        with pytest.raises(ValueError, match="swa_lr"):
            _cosine_swalr(swa_lr=0.0)
        with pytest.raises(ValueError, match="anneal_steps"):
            _cosine_swalr(anneal_steps=-1)
        with pytest.raises(ValueError, match="anneal_strategy"):
            _cosine_swalr(anneal_strategy="exp")
