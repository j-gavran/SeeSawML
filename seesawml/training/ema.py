from __future__ import annotations

from typing import Any

import lightning as L
import torch
from lightning.pytorch.callbacks import WeightAveraging
from torch import nn
from torch.optim.swa_utils import AveragedModel

from seesawml.training.lr_schedulers import WSDScheduler
from seesawml.utils.logging import logger


class EMACallback(WeightAveraging):
    """Exponential moving average, or uniform SWA average, of the model weights.

    Lightning's `WeightAveraging` owns the averaged copy (`torch.optim.swa_utils.AveragedModel`),
    swaps it into the model for validation, and writes it into the checkpoint's `state_dict` (the
    training weights go to `current_model_state`), so inference loads the average and a resume
    continues from the training weights.

    The update after every optimizer step is our own. The one of `AveragedModel` waits for the GPU
    and copies every buffer, which takes several milliseconds.

    Until the first update the copy still holds the weights it was created with, so before
    `start_at_step` validation, checkpoints and the end of training all use the live weights.

    Parameters
    ----------
    average : str
        `ema` for the exponential average, `swa` for the uniform average of every update
        (`AveragedModel` with no averaging function), which needs `start_at_step`.
    decay : float | None
        `ema` only. Constant decay in (0, 1). The average forgets anything older than a few
        windows of `1 / (1 - decay)` steps. Set exactly one of `decay` or `window_steps`.
    window_steps : float | None
        `ema` only. Averaging window in optimizer steps, sets `decay = 1 - 1 / window_steps`.
    start_at_step : int | None
        Global step of the first update. `None` averages from the first step.
    tasks : list[str] | None
        Average only the heads of these tasks, `model.heads[task]`. `None` averages the whole model.
    until_decay : bool
        Average in the stable phase of the WSD schedule only. The decay phase then starts from the
        averaged weights, and from there on the live weights are used everywhere.
    """

    def __init__(
        self,
        average: str = "ema",
        decay: float | None = None,
        window_steps: float | None = None,
        start_at_step: int | None = None,
        tasks: list[str] | None = None,
        until_decay: bool = False,
    ) -> None:
        if average not in ("ema", "swa"):
            raise ValueError(f"average must be ema or swa, got {average!r}.")

        if start_at_step is not None and start_at_step < 1:
            raise ValueError(f"start_at_step must be >= 1 or None, got {start_at_step}.")

        if average == "swa":
            if decay is not None or window_steps is not None:
                raise ValueError("swa averages every update equally, drop decay and window_steps.")

            logger.info(f"SWA: uniform average from step {start_at_step or 1}.")
        else:
            if window_steps is not None:
                if decay is not None:
                    raise ValueError("Set exactly one of decay or window_steps, got both.")

                if window_steps <= 1.0:
                    raise ValueError(f"window_steps must be > 1, got {window_steps}.")

                decay = 1.0 - 1.0 / float(window_steps)

            if decay is None:
                raise ValueError("Set exactly one of decay or window_steps, got neither.")

            if not 0.0 < decay < 1.0:
                raise ValueError(f"EMA decay must be in (0, 1), got {decay}")

            logger.info(f"EMA: decay={decay:.6f} (window ~{1.0 / (1.0 - decay):.0f} steps).")

        super().__init__(use_buffers=False)

        self.average = str(average)
        self.decay = None if decay is None else float(decay)
        self.start_at_step = None if start_at_step is None else int(start_at_step)

        self.tasks = None if tasks is None else [str(task) for task in tasks]
        if self.tasks is not None and not self.tasks:
            raise ValueError("tasks is empty, name at least one task head or set null to average the whole model.")

        self.until_decay = bool(until_decay)
        self._scheduler: WSDScheduler | None = None
        self._ended = False

        # the parameters that take the average: their names, their averaged copies and the live ones, see `setup`
        self._names: list[str] = []
        self._copies: list[torch.Tensor] = []
        self._live: list[torch.Tensor] = []

    @property
    def _averaged(self) -> AveragedModel:
        if self._average_model is None:
            raise RuntimeError("The averaged copy exists only inside `fit`.")
        return self._average_model

    def _started(self) -> bool:
        """Whether the copy holds an average yet, rather than the weights it was created with."""
        return self._average_model is not None and int(self._average_model.n_averaged) > 0

    def setup(self, trainer: L.Trainer, pl_module: L.LightningModule, stage: str) -> None:
        super().setup(trainer, pl_module, stage)
        if stage != "fit":
            return None

        averaged_ids = {id(parameter) for parameter in self._parameters_to_average(pl_module)}

        self._names, self._copies, self._live = [], [], []
        named = zip(self._averaged.module.named_parameters(), pl_module.parameters(), strict=True)
        for (name, copy), live in named:
            if id(live) in averaged_ids:
                self._names.append(name)
                self._copies.append(copy)
                self._live.append(live)

    def _parameters_to_average(self, pl_module: L.LightningModule) -> list[nn.Parameter]:
        """The parameters of the heads of `tasks`, or of the whole model."""
        if self.tasks is None:
            return list(pl_module.parameters())

        model = getattr(pl_module, "model", None)
        heads = getattr(model, "heads", None)
        if heads is None:
            raise ValueError("EMA tasks need a model with task heads, `model.heads`.")

        parameters: list[nn.Parameter] = []
        for task in self.tasks:
            if task not in heads:
                raise ValueError(f"EMA tasks name {task!r}, the model has heads {sorted(heads)}.")

            parameters.extend(heads[task].parameters())

        logger.info(f"EMA averages only the heads of {self.tasks}, the rest of the model stays live.")
        return parameters

    def should_update(self, step_idx: int | None = None, epoch_idx: int | None = None) -> bool:
        # `step_idx` is zero-based, `start_at_step` is the global step (one-based)
        if step_idx is None or self._ended:
            return False

        return self.start_at_step is None or step_idx + 1 >= self.start_at_step

    def on_fit_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        # `setup` runs before the model moves to the accelerator, so the copy starts on the CPU
        self._averaged.to(pl_module.device)
        # the counter stays on the CPU, so reading it does not wait for the GPU
        self._averaged.n_averaged = self._averaged.n_averaged.cpu()

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if not self.until_decay:
            return None

        configs = trainer.lr_scheduler_configs
        scheduler = configs[0].scheduler if configs else None
        if not isinstance(scheduler, WSDScheduler):
            raise ValueError("`training.ema.until_decay` needs the WSD scheduler.")

        self._scheduler = scheduler

    def on_train_batch_start(
        self, trainer: L.Trainer, pl_module: L.LightningModule, batch: Any, batch_idx: int
    ) -> None:
        """With `until_decay`, start the decay phase from the average and stop averaging."""
        if self._scheduler is None or self._ended:
            return None

        decay_start_step = self._scheduler.decay_start_step
        if decay_start_step is None or trainer.global_step < decay_start_step:
            return None

        # a run that resumes inside the decay phase has no average anymore
        if self._started():
            self._copy_average_to_current(pl_module)
            logger.info(f"EMA: the decay phase starts from the averaged weights at step {trainer.global_step}.")

        self._averaged.n_averaged.zero_()  # nothing averaged: validation and checkpoints use the live weights
        self._ended = True

    @torch.no_grad()
    def on_train_batch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        """Add the weights to the average, once per optimizer step."""
        step = trainer.global_step
        if step <= self._latest_update_step or not self.should_update(step_idx=step - 1):
            return None

        n_averaged = int(self._averaged.n_averaged)
        if n_averaged == 0:
            torch._foreach_copy_(self._copies, self._live)
        else:
            weight = 1.0 / (n_averaged + 1) if self.decay is None else 1.0 - self.decay
            torch._foreach_lerp_(self._copies, self._live, weight)

        self._averaged.n_averaged += 1
        self._latest_update_step = step

    def _swap_models(self, pl_module: nn.Module) -> None:
        """Swap the averaged parameters with the live ones. The buffers stay, the model writes to them in validation."""
        if not self._started():
            return None

        for copy, live in zip(self._copies, self._live):
            tmp = copy.data.clone()
            copy.data.copy_(live.data)
            live.data.copy_(tmp)

    def _copy_average_to_current(self, pl_module: L.LightningModule) -> None:
        """Copy the average into the model at the end of training."""
        for copy, live in zip(self._copies, self._live):
            live.data.copy_(copy.data)

    def on_train_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if self._started():
            super().on_train_end(trainer, pl_module)

    def on_save_checkpoint(self, trainer: L.Trainer, pl_module: L.LightningModule, checkpoint: dict[str, Any]) -> None:
        # before the first update the checkpoint keeps the live weights and needs nothing else
        if not self._started():
            return None

        super().on_save_checkpoint(trainer, pl_module, checkpoint)

        # inference loads `state_dict`: the average, and the live value of everything that has none
        state = dict(checkpoint["current_model_state"])
        for name in self._names:
            state[name] = checkpoint["state_dict"][name]

        checkpoint["state_dict"] = state

    def on_load_checkpoint(self, trainer: L.Trainer, pl_module: L.LightningModule, checkpoint: dict[str, Any]) -> None:
        # a checkpoint written before the first update carries no average to restore
        if "averaging_state" in checkpoint:
            super().on_load_checkpoint(trainer, pl_module, checkpoint)
