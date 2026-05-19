import logging
import math
from typing import Any, Type

import torch
from pytorch_optimizer import get_supported_lr_schedulers, get_wsd_schedule, load_lr_scheduler
from torch.optim.lr_scheduler import LRScheduler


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
    """Three-phase LR: linear warmup → flat → linear decay.

    Phase 1 (warmup):  0 → base_lr over ``warmup_epochs`` epochs.
    Phase 2 (flat):    base_lr until ``(1 - decay_fraction) * num_epochs``.
    Phase 3 (decay):   base_lr → ``total_decay * base_lr`` linearly.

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
            # Linear warmup: base_lr/W at epoch 0 → base_lr at epoch W-1
            factor = (epoch + 1) / self.warmup_epochs
        elif epoch < self.decay_start:
            # Flat
            factor = 1.0
        else:
            # Linear decay: base_lr → total_decay * base_lr
            # Use (num_decay_epochs - 1) so the last *training* epoch
            # (last_epoch = num_epochs - 1) reaches exactly total_decay.
            progress = (epoch - self.decay_start) / max(1, self.num_decay_epochs - 1)
            factor = 1.0 - (1.0 - self.total_decay) * min(progress, 1.0)
        return [lr * factor for lr in self.base_lrs]  # type: ignore[misc]


class WarmupFlatCosineDecayScheduler(LRScheduler):
    """Three-phase LR: linear warmup → flat → cosine decay.

    Phase 1 (warmup):  0 → base_lr over ``warmup_epochs`` epochs.
    Phase 2 (flat):    base_lr for ``flat_epochs`` epochs.
    Phase 3 (cosine):  base_lr → ``min_lr`` via half-cosine over remaining epochs.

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


def get_lr_scheduler(scheduler_name: str, prefer_torch: bool = True) -> Type[LRScheduler]:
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
        return get_wsd_schedule  # type: ignore[return-value]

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
        logging.info(f"Supported pytorch-optimizer lr_schedulers: {get_supported_lr_schedulers()}")
        raise ValueError(f"Scheduler {scheduler_name} not found in either PyTorch or pytorch_optimizer!")


def select_nn_lr_scheduler(
    scheduler_name: str, optimizer: torch.optim.Optimizer, scheduler_params: dict[str, Any] | None = None
) -> LRScheduler:
    if scheduler_params is None:
        scheduler_params = {}

    scheduler = get_lr_scheduler(scheduler_name)

    return scheduler(optimizer, **scheduler_params)
