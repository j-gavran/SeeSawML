from __future__ import annotations

from typing import Any

import lightning as L
from lightning.pytorch.callbacks import WeightAveraging
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from seesawml.utils.logging import logger


class EMACallback(WeightAveraging):
    """Exponential moving average, or uniform SWA average, of the model weights.

    Lightning's `WeightAveraging` owns the averaged copy (`torch.optim.swa_utils.AveragedModel`),
    updates it once per optimizer step, swaps it into the model for validation, and writes it
    into the checkpoint's `state_dict` (the training weights go to `current_model_state`), so
    inference loads the average and a resume continues from the training weights.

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
    """

    def __init__(
        self,
        average: str = "ema",
        decay: float | None = None,
        window_steps: float | None = None,
        start_at_step: int | None = None,
    ) -> None:
        if average not in ("ema", "swa"):
            raise ValueError(f"average must be ema or swa, got {average!r}.")

        if start_at_step is not None and start_at_step < 1:
            raise ValueError(f"start_at_step must be >= 1 or None, got {start_at_step}.")

        if average == "swa":
            if decay is not None or window_steps is not None:
                raise ValueError("swa averages every update equally, drop decay and window_steps.")

            super().__init__(use_buffers=False)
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

            super().__init__(use_buffers=False, multi_avg_fn=get_ema_multi_avg_fn(decay))
            logger.info(f"EMA: decay={decay:.6f} (window ~{1.0 / (1.0 - decay):.0f} steps).")

        self.average = str(average)
        self.decay = None if decay is None else float(decay)
        self.start_at_step = None if start_at_step is None else int(start_at_step)

    @property
    def _averaged(self) -> AveragedModel:
        if self._average_model is None:
            raise RuntimeError("The averaged copy exists only inside `fit`.")
        return self._average_model

    def _started(self) -> bool:
        """Whether the copy holds an average yet, rather than the weights it was created with."""
        return self._average_model is not None and int(self._average_model.n_averaged) > 0

    def should_update(self, step_idx: int | None = None, epoch_idx: int | None = None) -> bool:
        # `step_idx` is zero-based, `start_at_step` is the global step (one-based)
        if step_idx is None:
            return False

        return self.start_at_step is None or step_idx + 1 >= self.start_at_step

    def on_fit_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        # `setup` runs before the model moves to the accelerator, so the copy starts on the CPU
        self._averaged.to(pl_module.device)

    def _swap_models(self, pl_module: L.LightningModule) -> None:
        """Swap the parameters only, the buffers stay with the live model."""
        if not self._started():
            return None

        # the copy's buffers are copies of the live ones anyway, and the diagnostic buffers
        # the module zeroes before validation must not come back
        for averaged, current in zip(self._averaged.module.parameters(), pl_module.parameters(), strict=True):
            tmp = averaged.data.clone()
            averaged.data.copy_(current.data)
            current.data.copy_(tmp)

    def on_train_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if self._started():
            super().on_train_end(trainer, pl_module)

    def on_save_checkpoint(self, trainer: L.Trainer, pl_module: L.LightningModule, checkpoint: dict[str, Any]) -> None:
        # before the first update the checkpoint keeps the live weights and needs nothing else
        if self._started():
            super().on_save_checkpoint(trainer, pl_module, checkpoint)

    def on_load_checkpoint(self, trainer: L.Trainer, pl_module: L.LightningModule, checkpoint: dict[str, Any]) -> None:
        # a checkpoint written before the first update carries no average to restore
        if "averaging_state" in checkpoint:
            super().on_load_checkpoint(trainer, pl_module, checkpoint)
