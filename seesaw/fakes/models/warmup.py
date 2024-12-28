from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from torch.optim import Optimizer


class WarmupScheduler(ABC):
    def __init__(self, optimizer: Optimizer, lr_mul: float, freeze_step: int | None = None) -> None:
        """Base class for learning rate schedulers that implement warmup.

        Parameters
        ----------
        optimizer : torch.optim.Optimizer
            Optimizer instance to be used.
        lr_mul : float
            Multiplicative factor for the learning rate.
        freeze_step : int | None, optional
            Number of steps to freeze the learning rate at. If None, the learning rate is not frozen and will continue
            to be updated. Default is None.
        """
        self.optimizer = optimizer
        self.lr_mul = lr_mul
        self.freeze_step = freeze_step

        self.n_steps = 0

    def state_dict(self) -> dict:
        return {key: value for key, value in self.__dict__.items() if key != "optimizer"}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.__dict__.update(state_dict)

    @abstractmethod
    def _get_lr_scale(self) -> float:
        pass

    def step(self) -> None:
        self.n_steps += 1
        lr = self.lr_mul * self._get_lr_scale()

        if self.freeze_step is not None and self.n_steps >= self.freeze_step:
            return None

        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr


class AttentionWarmupScheduler(WarmupScheduler):
    def __init__(
        self,
        optimizer: Optimizer,
        lr_mul: float,
        d_model: float,
        n_warmup_steps: int,
        freeze_step: int | None = None,
    ) -> None:
        """Implementation of Eq. 3 from https://arxiv.org/abs/1706.03762. This corresponds to increasing the learning
        rate linearly for the first warmup_steps training steps, and decreasing it thereafter proportionally to the
        inverse square root of the step number.

        Parameters
        ----------
        d_model : float
            Model related parameter.
        n_warmup_steps : int
            Number of warmup steps.
        """
        super().__init__(optimizer, lr_mul, freeze_step)
        self.d_model = d_model
        self.n_warmup_steps = n_warmup_steps

        self.n_steps = 0

    def _get_lr_scale(self) -> float:
        return (self.d_model**-0.5) * min(self.n_steps ** (-0.5), self.n_steps * self.n_warmup_steps ** (-1.5))


class SqrtExpScheduler(WarmupScheduler):
    def __init__(
        self,
        optimizer: Optimizer,
        lr_mul: float,
        a: float,
        c: float,
        freeze_step: int | None = None,
    ) -> None:
        """Simple sqrt(x)exp(-x) scheduler.

        Parameters
        ----------
        a : float
            Amplitude of the function.
        c : float
            Decay of the function.
        """
        super().__init__(optimizer, lr_mul, freeze_step)
        self.optimizer = optimizer
        self.lr_mul = lr_mul
        self.a, self.c = a, c

    def _get_lr_scale(self) -> float:
        return self.a * np.sqrt(self.n_steps * self.c) * np.exp(-self.n_steps * self.c)


WarmupSchedulerType = AttentionWarmupScheduler | SqrtExpScheduler
