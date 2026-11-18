import math
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_optimizer import get_supported_lr_schedulers, load_lr_scheduler
from torch.optim.lr_scheduler import LRScheduler
from torch.optim.swa_utils import SWALR

from seesawml.utils.logging import logger


class AttentionWarmupScheduler(LRScheduler):
    STEP_UNIT = "step"

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        d_model: float,
        n_warmup_steps: int,
        lr_mul: float = 1.0,
        min_lr: float = 1e-6,
        freeze_step: int | None = None,
        last_epoch: int = -1,
    ) -> None:
        """Implementation of Eq. 3 from https://arxiv.org/abs/1706.03762.

        Parameters
        ----------
        optimizer : torch.optim.Optimizer
            The optimizer to apply the scheduler to.
        d_model : float
            The model dimension.
        n_warmup_steps : int
            The number of warmup steps.
        lr_mul : float, optional
            A multiplier for the learning rate, by default 1.0.
        min_lr : float, optional
            The minimum learning rate, by default 1e-6.
        freeze_step : int | None, optional
            The step at which to freeze the learning rate, by default None.
        last_epoch : int, optional
            The index of the last epoch, by default -1.
        """
        self.lr_mul = lr_mul
        self.d_model = d_model
        self.n_warmup_steps = n_warmup_steps
        self.min_lr = min_lr
        self.freeze_step = freeze_step

        self.n_steps = 0

        super().__init__(optimizer, last_epoch)
        self.init_lr()

    def init_lr(self) -> None:
        self.base_lrs = []
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.min_lr
            self.base_lrs.append(self.min_lr)

    def get_lr(self) -> list[float]:  # type: ignore[override]
        lr = (
            self.lr_mul
            * (self.d_model**-0.5)
            * min(self.n_steps ** (-0.5), self.n_steps * self.n_warmup_steps ** (-1.5))
        )

        return [lr for _ in self.base_lrs]

    def step(self, epoch: int | None = None) -> None:
        self.n_steps += 1
        lrs = self.get_lr()

        if self.freeze_step is not None and self.n_steps >= self.freeze_step:
            return None

        for param_group, lr in zip(self.optimizer.param_groups, lrs):
            param_group["lr"] = lr


class SqrtExpWarmupScheduler(LRScheduler):
    STEP_UNIT = "step"

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        a: float,
        c: float,
        lr_mul: float = 1.0,
        min_lr: float = 1e-6,
        freeze_step: int | None = None,
        last_epoch: int = -1,
    ) -> None:
        """Simple sqrt(x)exp(-x) scheduler.

        Parameters
        ----------
        optimizer : torch.optim.Optimizer
            The optimizer to apply the scheduler to.
        a : float
            The scaling factor for the learning rate.
        c : float
            The decay factor for the learning rate.
        lr_mul : float, optional
            A multiplier for the learning rate, by default 1.0.
        min_lr : float, optional
            The minimum learning rate, by default 1e-6.
        freeze_step : int | None, optional
            The step at which to freeze the learning rate, by default None.
        last_epoch : int, optional
            The index of the last epoch, by default -1.
        """
        self.lr_mul = lr_mul
        self.a = a
        self.c = c
        self.min_lr = min_lr
        self.freeze_step = freeze_step

        self.n_steps = 0

        super().__init__(optimizer, last_epoch)
        self.init_lr()

    def init_lr(self) -> None:
        self.base_lrs = []
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.min_lr
            self.base_lrs.append(self.min_lr)

    def get_lr(self) -> list[float]:  # type: ignore[override]
        lr = self.a * math.sqrt(self.n_steps * self.c) * math.exp(-self.n_steps * self.c)
        return [lr for _ in self.base_lrs]

    def step(self, epoch: int | None = None) -> None:
        self.n_steps += 1
        lrs = self.get_lr()

        if self.freeze_step is not None and self.n_steps >= self.freeze_step:
            return None

        for param_group, lr in zip(self.optimizer.param_groups, lrs):
            param_group["lr"] = lr


class CosineWarmupScheduler(LRScheduler):
    STEP_UNIT = "step"

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        n_warmup_steps: int,
        T_max: int,
        max_lr: float = 1e-3,
        min_lr: float = 1e-6,
        freeze_step: int | None = None,
        last_epoch: int = -1,
    ) -> None:
        """Cosine scheduler with linear warmup.

        Parameters
        ----------
        optimizer : torch.optim.Optimizer
            The optimizer to apply the scheduler to.
        n_warmup_steps : int
            The number of warmup steps.
        T_max : int
            The maximum number of iterations.
        max_lr : float, optional
            The maximum learning rate, by default 1e-3.
        min_lr : float, optional
            The minimum learning rate, by default 1e-6.
        freeze_step : int | None, optional
            The step at which to freeze the learning rate, by default None.
        last_epoch : int, optional
            The index of the last epoch, by default -1.
        """
        self.n_warmup_steps = n_warmup_steps
        self.T_max = T_max
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.freeze_step = freeze_step
        self.n_steps = 0

        super().__init__(optimizer, last_epoch)
        self._init_base_lrs()

    def _init_base_lrs(self) -> None:
        self.base_lrs = []
        for param_group in self.optimizer.param_groups:
            self.base_lrs.append(param_group.get("lr", 1e-3))
            param_group["lr"] = self.min_lr

    def get_lr(self) -> list[float]:  # type: ignore[override]
        lrs = []
        for _ in self.base_lrs:
            if self.n_steps < self.n_warmup_steps:
                lr = self.min_lr + (self.max_lr - self.min_lr) * (self.n_steps / self.n_warmup_steps)
            else:
                t = self.n_steps - self.n_warmup_steps
                # Clamp to T_max to avoid oscillation - single decay to min_lr
                t = min(t, self.T_max)
                cosine_decay = 0.5 * (1 + math.cos(math.pi * t / self.T_max))
                lr = self.min_lr + (self.max_lr - self.min_lr) * cosine_decay
            lrs.append(lr)

        return lrs

    def step(self, epoch: int | None = None) -> None:
        if self.freeze_step is not None and self.n_steps >= self.freeze_step:
            return

        self.n_steps += 1
        lrs = self.get_lr()
        for param_group, lr in zip(self.optimizer.param_groups, lrs):
            param_group["lr"] = lr


class LinearWarmupScheduler(LRScheduler):
    STEP_UNIT = "step"

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        n_warmup_steps: int,
        min_lr: float = 1e-6,
        max_lr: float = 1e-3,
        last_epoch: int = -1,
    ) -> None:
        """Linear warmup scheduler from min_lr to max_lr and then constant max_lr.

        Parameters
        ----------
        optimizer : torch.optim.Optimizer
            The optimizer to apply the scheduler to.
        n_warmup_steps : int
            The number of warmup steps.
        min_lr : float, optional
            The minimum learning rate, by default 1e-6.
        max_lr : float, optional
            The maximum learning rate, by default 1e-3.
        last_epoch : int, optional
            The index of the last epoch, by default -1.
        """
        self.n_warmup_steps = n_warmup_steps
        self.min_lr = min_lr
        self.max_lr = max_lr

        self.n_steps = 0

        super().__init__(optimizer, last_epoch)
        self.init_lr()

    def init_lr(self) -> None:
        self.base_lrs = []
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.min_lr
            self.base_lrs.append(self.min_lr)

    def get_lr(self) -> list[float]:  # type: ignore[override]
        if self.n_steps < self.n_warmup_steps:
            lr = self.min_lr + (self.max_lr - self.min_lr) * (self.n_steps / self.n_warmup_steps)
        else:
            lr = self.max_lr

        return [lr for _ in self.base_lrs]

    def step(self, epoch: int | None = None) -> None:
        self.n_steps += 1
        lrs = self.get_lr()

        for param_group, lr in zip(self.optimizer.param_groups, lrs):
            param_group["lr"] = lr


class FlatDecayScheduler(LRScheduler):
    """Flat LR for first (1-decay_fraction) of epochs, then exponential decay.

    This is the default scheduler in the weaver framework used by the ParT paper:
    flat for 70% of training, then decay by `total_decay` over the remaining 30%
    via per-epoch multiplicative gamma.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
    num_epochs : int
        Total number of training epochs.
    decay_fraction : float
        Fraction of epochs spent decaying (default 0.3 = last 30%).
    total_decay : float
        Total multiplicative decay factor over the decay phase (default 0.01).
    """

    STEP_UNIT = "epoch"

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        num_epochs: int,
        decay_fraction: float = 0.3,
        total_decay: float = 0.01,
        last_epoch: int = -1,
    ) -> None:
        self.num_epochs = num_epochs
        num_decay_epochs = max(1, int(num_epochs * decay_fraction))
        self.decay_start = num_epochs - num_decay_epochs
        self.gamma = total_decay ** (1.0 / num_decay_epochs)
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:  # type: ignore[override]
        if self.last_epoch < self.decay_start:
            return list(self.base_lrs)  # type: ignore[arg-type]
        steps_in_decay = self.last_epoch - self.decay_start
        factor = self.gamma**steps_in_decay
        return [lr * factor for lr in self.base_lrs]


class WarmupFlatLinearDecayScheduler(LRScheduler):
    """Three-phase LR: linear warmup -> flat -> linear decay.

    Phase 1 (warmup):  0 -> base_lr over `warmup_epochs` epochs.
    Phase 2 (flat):    base_lr until `(1 - decay_fraction) * num_epochs`.
    Phase 3 (decay):   base_lr -> `total_decay * base_lr` linearly.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
    num_epochs : int
        Total number of training epochs.
    warmup_epochs : int
        Number of epochs for the linear warmup phase (default 3).
    decay_fraction : float
        Fraction of total epochs spent in the decay phase (default 0.3).
    total_decay : float
        Final LR as a fraction of base LR (default 0.01).
    """

    STEP_UNIT = "epoch"

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        num_epochs: int,
        warmup_epochs: int = 3,
        decay_fraction: float = 0.3,
        total_decay: float = 0.01,
        last_epoch: int = -1,
    ) -> None:
        self.num_epochs = num_epochs
        self.warmup_epochs = warmup_epochs
        num_decay_epochs = max(1, int(num_epochs * decay_fraction))
        self.decay_start = num_epochs - num_decay_epochs
        self.num_decay_epochs = num_decay_epochs
        self.total_decay = total_decay
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:  # type: ignore[override]
        epoch = self.last_epoch
        if epoch < self.warmup_epochs:
            # Linear warmup: base_lr/W at epoch 0 -> base_lr at epoch W-1
            factor = (epoch + 1) / self.warmup_epochs
        elif epoch < self.decay_start:
            # Flat
            factor = 1.0
        else:
            # Linear decay: base_lr -> total_decay * base_lr
            # Use (num_decay_epochs - 1) so the last *training* epoch
            # (last_epoch = num_epochs - 1) reaches exactly total_decay.
            progress = (epoch - self.decay_start) / max(1, self.num_decay_epochs - 1)
            factor = 1.0 - (1.0 - self.total_decay) * min(progress, 1.0)
        return [lr * factor for lr in self.base_lrs]  # type: ignore[misc]


class WarmupFlatCosineDecayScheduler(LRScheduler):
    """Three-phase LR: linear warmup -> flat -> cosine decay.

    Phase 1 (warmup):  0 -> base_lr over `warmup_epochs` epochs.
    Phase 2 (flat):    base_lr for `flat_epochs` epochs.
    Phase 3 (cosine):  base_lr -> `min_lr` via half-cosine over remaining epochs.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
    num_epochs : int
        Total number of training epochs.
    warmup_epochs : int
        Number of epochs for the linear warmup phase (default 3).
    flat_epochs : int
        Number of epochs at peak lr after warmup (default 10).
    min_lr : float
        Floor learning rate at the end of cosine decay (default 1e-6).
    """

    STEP_UNIT = "epoch"

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        num_epochs: int,
        warmup_epochs: int = 3,
        flat_epochs: int = 10,
        min_lr: float = 1e-6,
        last_epoch: int = -1,
    ) -> None:
        self.num_epochs = num_epochs
        self.warmup_epochs = warmup_epochs
        self.flat_epochs = flat_epochs
        self.cosine_start = warmup_epochs + flat_epochs
        self.cosine_epochs = max(1, num_epochs - self.cosine_start)
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:  # type: ignore[override]
        epoch = self.last_epoch
        if epoch < self.warmup_epochs:
            factor = (epoch + 1) / self.warmup_epochs
            return [lr * factor for lr in self.base_lrs]  # type: ignore[misc]
        elif epoch < self.cosine_start:
            return list(self.base_lrs)  # type: ignore[arg-type]
        else:
            t = epoch - self.cosine_start
            # Clamp so the last training epoch (num_epochs - 1) reaches min_lr
            progress = min(t / max(1, self.cosine_epochs - 1), 1.0)
            cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            return [self.min_lr + (lr - self.min_lr) * cosine_factor for lr in self.base_lrs]  # type: ignore[misc]


class WSDScheduler(LRScheduler):
    """Warmup, stable, decay (WSD) with the decay start left open.

    Phase 1 (warmup): `min_lr` to `max_lr` linearly over `warmup_steps`.
    Phase 2 (stable): `max_lr` for as long as the run lasts.
    Phase 3 (decay):  `max_lr` to `final_lr` over `decay_steps`, then held.

    The decay only starts once `decay_start_step` is known, either from the config
    (a cooldown run resuming a stable-phase checkpoint) or from `start_decay` (the
    `LRPlateauTrigger` callback). Until then phase 2 runs forever.

    Parameters
    ----------
    warmup_steps : int
        Linear warmup length in optimizer steps. 0 starts straight at `max_lr`.
    max_lr : float
        Stable-phase learning rate. `drop_lr` lowers it in place.
    decay_steps : int | None
        Length of the decay phase in optimizer steps. `None` for a run that never decays
        (`lr_plateau` in `drop` mode), which turns any request for a decay into an error.
    decay_steps_perc : float | None
        Length of the decay phase as a fraction of the stable-phase steps, `0.1` is 10%.
        Set this or `decay_steps`, not both.
    min_lr : float
        Learning rate at step 0.
    final_lr : float | None
        Learning rate at the end of the decay phase, held from then on. `None` is `1e-6`.
    anneal_strategy : str | None
        `linear`, `inv_sqrt` (1 - sqrt, MiniCPM style) or `cos`. `None` is `linear`.
    decay_start_step : int | None
        Global step at which the decay begins. `None` stays in the stable phase.
    """

    STEP_UNIT = "step"

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        max_lr: float,
        decay_steps: int | None = None,
        decay_steps_perc: float | None = None,
        min_lr: float = 1e-6,
        final_lr: float | None = None,
        anneal_strategy: str | None = None,
        decay_start_step: int | None = None,
        last_epoch: int = -1,
    ) -> None:
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}.")

        if decay_steps is not None and decay_steps < 1:
            raise ValueError(f"decay_steps must be >= 1 or None, got {decay_steps}.")

        if decay_steps_perc is not None and decay_steps_perc <= 0.0:
            raise ValueError(f"decay_steps_perc must be > 0 or None, got {decay_steps_perc}.")

        if decay_steps is not None and decay_steps_perc is not None:
            raise ValueError("Set decay_steps or decay_steps_perc, not both.")

        if anneal_strategy is not None and anneal_strategy not in ("linear", "inv_sqrt", "cos"):
            raise ValueError(f"anneal_strategy must be linear, inv_sqrt or cos, got {anneal_strategy!r}.")

        if decay_start_step is not None and decay_start_step < 0:
            raise ValueError(f"decay_start_step must be >= 0 or None, got {decay_start_step}.")

        self.warmup_steps = int(warmup_steps)
        self.max_lr = float(max_lr)
        self.decay_steps = None if decay_steps is None else int(decay_steps)
        self.decay_steps_perc = None if decay_steps_perc is None else float(decay_steps_perc)
        self.min_lr = float(min_lr)

        # the three decay settings may all be null when the run never decays
        self.final_lr = 1e-6 if final_lr is None else float(final_lr)
        self.anneal_strategy = "linear" if anneal_strategy is None else str(anneal_strategy)
        self.decay_start_step: int | None = None
        self.stable_steps: int | None = None

        # a config that names the step wins over the checkpoint's, see `load_state_dict`
        self.decay_start_from_config = decay_start_step is not None

        if decay_start_step is not None:
            self._set_decay_start(decay_start_step)

        super().__init__(optimizer, last_epoch)

    def _require_decay_steps(self) -> None:
        if self.decay_steps is None and self.decay_steps_perc is None:
            raise ValueError("Set decay_steps or decay_steps_perc to run the decay phase.")

    def _set_decay_start(self, step: int) -> None:
        """Set the decay start, count the stable-phase steps and set `decay_steps` from `decay_steps_perc`."""
        self._require_decay_steps()
        self.decay_start_step = int(step)
        self.stable_steps = max(self.decay_start_step - self.warmup_steps, 0)

        if self.decay_steps_perc is not None:
            self.decay_steps = max(round(self.decay_steps_perc * self.stable_steps), 1)

    def _lr_at(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.min_lr + (self.max_lr - self.min_lr) * (step / self.warmup_steps)

        # `decay_steps` is set whenever `decay_start_step` is, the two are guarded together
        if self.decay_steps is None or self.decay_start_step is None or step < self.decay_start_step:
            return self.max_lr

        progress = min((step - self.decay_start_step) / self.decay_steps, 1.0)
        if self.anneal_strategy == "linear":
            factor = 1.0 - progress
        elif self.anneal_strategy == "inv_sqrt":
            factor = 1.0 - math.sqrt(progress)
        else:
            factor = 0.5 * (1.0 + math.cos(math.pi * progress))

        return self.final_lr + (self.max_lr - self.final_lr) * factor

    def get_lr(self) -> list[float]:  # type: ignore[override]
        lr = self._lr_at(self.last_epoch)
        return [lr for _ in self.optimizer.param_groups]

    def start_decay(self, step: int) -> None:
        """Begin the decay phase at `step`. A second call is ignored."""
        if self.decay_start_step is not None:
            logger.info(f"WSD decay already set to start at step {self.decay_start_step}, ignoring start_decay.")
            return None

        self._set_decay_start(step)
        logger.info(
            f"WSD decay starts at step {self.decay_start_step} after {self.stable_steps} stable steps: "
            f"{self.max_lr:.3e} -> {self.final_lr:.3e} over {self.decay_steps} steps ({self.anneal_strategy})."
        )

    def drop_lr(self, factor: float, min_lr: float) -> float:
        """Multiply the stable learning rate by `factor`, floored at `min_lr`. Returns the new value."""
        new_lr = max(self.max_lr * factor, min_lr)
        logger.info(f"WSD stable lr dropped: {self.max_lr:.3e} -> {new_lr:.3e} (factor={factor}).")
        self.max_lr = new_lr

        # a drop can push max_lr below final_lr, which would make the decay phase ramp up
        self.final_lr = min(self.final_lr, new_lr)
        return new_lr

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore the position in the schedule, not the schedule itself."""
        self.last_epoch = int(state_dict["last_epoch"])
        self._step_count = int(state_dict.get("_step_count", self.last_epoch + 1))

        if not self.decay_start_from_config:
            checkpoint_start = state_dict.get("decay_start_step", None)
            if checkpoint_start is not None:
                self._set_decay_start(checkpoint_start)
                logger.info(f"WSD decay start restored from checkpoint: step {self.decay_start_step}.")


class CosineSWALRScheduler(LRScheduler):
    """Cosine annealing, then the SWA constant learning rate: the recipe of `torch.optim.swa_utils`.

    Phase 1 (cosine): the optimizer's learning rate to `min_lr` along a cosine of length `T_max`,
    until `swa_start`.
    Phase 2 (SWA): from the rate the cosine left, anneal to `swa_lr` over `anneal_steps` and
    hold there, which is what `SWALR` does after the switch in the torch example.

    Parameters
    ----------
    T_max : int
        Length of the cosine in optimizer steps. Larger than `swa_start` cuts the cosine off at
        the switch, as in the torch example. Equal to it lets the cosine reach `min_lr` first.
    swa_start : int
        Global step of the switch to the SWA phase.
    swa_lr : float
        Constant learning rate of the SWA phase.
    min_lr : float
        Floor of the cosine.
    anneal_steps : int
        Length of the anneal from the cosine's last rate to `swa_lr`. 0 switches at once.
    anneal_strategy : str
        Shape of that anneal, `cos` or `linear`.
    """

    STEP_UNIT = "step"

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        T_max: int,
        swa_start: int,
        swa_lr: float,
        min_lr: float = 0.0,
        anneal_steps: int = 10,
        anneal_strategy: str = "cos",
        last_epoch: int = -1,
    ) -> None:
        if T_max < 1:
            raise ValueError(f"T_max must be >= 1, got {T_max}.")
        if swa_start < 1:
            raise ValueError(f"swa_start must be >= 1, got {swa_start}.")
        if swa_lr <= 0.0:
            raise ValueError(f"swa_lr must be > 0, got {swa_lr}.")
        if min_lr < 0.0:
            raise ValueError(f"min_lr must be >= 0, got {min_lr}.")
        if anneal_steps < 0:
            raise ValueError(f"anneal_steps must be >= 0, got {anneal_steps}.")
        if anneal_strategy not in ("cos", "linear"):
            raise ValueError(f"anneal_strategy must be cos or linear, got {anneal_strategy!r}.")

        self.T_max = int(T_max)
        self.swa_start = int(swa_start)
        self.swa_lr = float(swa_lr)
        self.min_lr = float(min_lr)
        self.anneal_steps = int(anneal_steps)
        self.anneal_strategy = str(anneal_strategy)

        super().__init__(optimizer, last_epoch)

    def _cosine(self, base_lr: float, step: int) -> float:
        # clamped, so a `swa_start` past `T_max` holds at `min_lr` instead of climbing back up
        progress = min(step, self.T_max) / self.T_max
        return self.min_lr + (base_lr - self.min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))

    def _lr_at(self, base_lr: float, step: int) -> float:
        if step < self.swa_start:
            return self._cosine(base_lr, step)

        if self.anneal_steps == 0:
            return self.swa_lr

        progress = min((step - self.swa_start) / self.anneal_steps, 1.0)
        if self.anneal_strategy == "linear":
            alpha = progress
        else:
            alpha = 0.5 * (1.0 - math.cos(math.pi * progress))

        return self.swa_lr * alpha + self._cosine(base_lr, self.swa_start) * (1.0 - alpha)

    def get_lr(self) -> list[float]:  # type: ignore[override]
        lrs = []
        for base_lr in self.base_lrs:
            lrs.append(self._lr_at(float(base_lr), self.last_epoch))
        return lrs


class OneCycleLRWithTail(torch.optim.lr_scheduler.OneCycleLR):
    """OneCycleLR that holds at final_lr after total_steps instead of raising."""

    STEP_UNIT = "step"
    last_epoch: int

    def get_lr(self) -> list[float]:  # type: ignore[override]
        if self.last_epoch >= self.total_steps:
            saved = self.last_epoch
            self.last_epoch = self.total_steps - 1
            try:
                return super().get_lr()  # type: ignore[return-value]
            finally:
                self.last_epoch = saved

        return super().get_lr()  # type: ignore[return-value]


def get_lr_scheduler(scheduler_name: str, prefer_torch: bool = True) -> type[LRScheduler]:
    """Resolve a scheduler name to a scheduler class."""
    if scheduler_name == "AttentionWarmup":
        return AttentionWarmupScheduler

    if scheduler_name == "SqrtExpWarmup":
        return SqrtExpWarmupScheduler

    if scheduler_name == "CosineWarmup":
        return CosineWarmupScheduler

    if scheduler_name == "LinearWarmup":
        return LinearWarmupScheduler

    if scheduler_name == "FlatDecay":
        return FlatDecayScheduler

    if scheduler_name == "WarmupFlatLinearDecay":
        return WarmupFlatLinearDecayScheduler

    if scheduler_name == "WarmupFlatCosineDecay":
        return WarmupFlatCosineDecayScheduler

    if scheduler_name == "OneCycleLRWithTail":
        return OneCycleLRWithTail

    if scheduler_name == "WSD":
        return WSDScheduler

    if scheduler_name == "SWALR":
        return SWALR

    if scheduler_name == "CosineSWALR":
        return CosineSWALRScheduler

    try:
        torch_scheduler = getattr(torch.optim.lr_scheduler, scheduler_name)
    except AttributeError:
        torch_scheduler = None

    # see: https://github.com/kozistr/pytorch_optimizer
    if scheduler_name.lower() in get_supported_lr_schedulers():
        lib_scheduler = load_lr_scheduler(scheduler_name)
    else:
        lib_scheduler = None

    if prefer_torch and torch_scheduler is not None:
        return torch_scheduler
    elif lib_scheduler is not None:
        return lib_scheduler
    else:
        logger.info(f"Supported pytorch-optimizer lr_schedulers: {get_supported_lr_schedulers()}")
        raise ValueError(f"Scheduler {scheduler_name} not found in either PyTorch or pytorch_optimizer!")


def select_nn_lr_scheduler(
    scheduler_name: str, optimizer: torch.optim.Optimizer, scheduler_params: dict[str, Any] | None = None
) -> LRScheduler:
    if scheduler_params is None:
        scheduler_params = {}

    scheduler = get_lr_scheduler(scheduler_name)

    return scheduler(optimizer, **scheduler_params)


def build_lr_scheduler(optimizer: torch.optim.Optimizer, scheduler_cfg: DictConfig) -> tuple[LRScheduler, str]:
    """Build the learning-rate scheduler of the `training.scheduler` block.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
        The optimizer whose learning rates the scheduler sets.
    scheduler_cfg : DictConfig
        The `training.scheduler` block: `scheduler_name`, `scheduler_params` and `interval`.

    Returns
    -------
    tuple[LRScheduler, str]
        The scheduler and its `interval`, `step` or `epoch`.

    Raises
    ------
    ValueError
        If the scheduler declares a `STEP_UNIT` that is not the `interval`.
    """
    scheduler_params_src = scheduler_cfg.get("scheduler_params", None)
    scheduler_params: dict[str, Any] | None = None
    if scheduler_params_src is not None:
        scheduler_params = OmegaConf.to_container(  # type: ignore[assignment]
            scheduler_params_src, resolve=True, throw_on_missing=True
        )

    scheduler = select_nn_lr_scheduler(scheduler_cfg.scheduler_name, optimizer, scheduler_params)

    interval = scheduler_cfg.get("interval", "step")

    required_unit = getattr(scheduler, "STEP_UNIT", None)
    if required_unit is not None and interval != required_unit:
        raise ValueError(
            f"Scheduler {type(scheduler).__name__} declares STEP_UNIT={required_unit!r} "
            f"but Lightning lr_scheduler config has interval={interval!r}. Set "
            f"`scheduler.interval: {required_unit}` in the training YAML."
        )

    return scheduler, interval
