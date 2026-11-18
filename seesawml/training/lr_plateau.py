from typing import Any

import lightning as L

from seesawml.training.lr_schedulers import WSDScheduler
from seesawml.utils.logging import logger


class LRPlateauTrigger(L.Callback):
    """Start the WSD cooldown, or drop the learning rate, when the monitor stalls.

    Parameters
    ----------
    mode : str
        `cooldown` fires once and hands the rest of the run to the scheduler's decay
        phase. The run stops at the first validation after the decay phase, which is
        then the last validation of the run and runs every tracker. `drop`
        stays armed and multiplies the stable learning rate by `factor` on every stall
        (ReduceLROnPlateau style, but keeping the warmup phase).
    monitor : str
        Metric key in `trainer.callback_metrics`. A rising validation loss is the
        signal WSD cares about, and it moves before accuracy does.
    patience : int
        Validations without improvement before firing.
    min_delta : float
        How much the metric has to move to count as an improvement.
    factor : float
        `drop` mode only: the multiplier to apply to the learning rate on every stall.
    min_lr : float
        `drop` mode only: the lowest learning rate allowed.

    YAML
    ----
    Goes under `training` in the `training_config` group:

    ```yaml
    lr_plateau:
      mode: cooldown            # cooldown | drop
      monitor: val_metrics/loss
      monitor_mode: min
      patience: 3               # validations, so patience x steps_per_epoch steps
      min_delta: 0.001          # a smaller gain counts as a stall
      factor: 0.3               # `drop` only, the multiplier per stall
      min_lr: 1.0e-6            # `drop` only, the floor
    ```
    """

    def __init__(
        self,
        mode: str = "cooldown",
        monitor: str = "val_metrics/loss",
        monitor_mode: str = "min",
        patience: int = 3,
        min_delta: float = 0.0,
        factor: float = 0.3,
        min_lr: float = 1e-6,
    ) -> None:
        super().__init__()
        if mode not in ("cooldown", "drop"):
            raise ValueError(f"lr_plateau mode must be cooldown or drop, got {mode!r}.")

        if monitor_mode not in ("min", "max"):
            raise ValueError(f"lr_plateau monitor_mode must be min or max, got {monitor_mode!r}.")

        if patience < 1:
            raise ValueError(f"lr_plateau patience must be >= 1, got {patience}.")

        if min_delta < 0.0:
            raise ValueError(f"lr_plateau min_delta must be >= 0, got {min_delta}.")

        if not 0.0 < factor < 1.0:
            raise ValueError(f"lr_plateau factor must be in (0, 1), got {factor}.")

        self.mode = mode
        self.monitor = monitor
        self.monitor_mode = monitor_mode
        self.patience = patience
        self.min_delta = min_delta
        self.factor = factor
        self.min_lr = min_lr

        self._scheduler: WSDScheduler | None = None
        self._wait_count = 0
        self._best: float | None = None
        self._n_drops = 0
        self._armed = True

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        configs = trainer.lr_scheduler_configs
        if not configs:
            raise ValueError("`training.lr_plateau` is set but the trainer has no LR scheduler.")

        scheduler = configs[0].scheduler
        if not isinstance(scheduler, WSDScheduler):
            raise ValueError("`training.lr_plateau` needs the WSD scheduler.")

        self._scheduler = scheduler
        self._replay_drops()

    def _replay_drops(self) -> None:
        """Re-apply the drops from before a resubmit.

        `WSDScheduler.load_state_dict` deliberately takes the schedule from the config,
        so the lowered `max_lr` does not come back on its own.
        """
        if self._n_drops == 0 or self._scheduler is None:
            return None

        logger.info(f"lr_plateau: replaying {self._n_drops} learning-rate drop(s) from the checkpoint.")
        for _ in range(self._n_drops):
            self._scheduler.drop_lr(self.factor, self.min_lr)

    def _is_improvement(self, value: float) -> bool:
        if self._best is None:
            return True

        if self.monitor_mode == "min":
            return value < self._best - self.min_delta

        return value > self._best + self.min_delta

    def on_validation_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """End the run with this validation if a fired cooldown has finished its decay phase.

        It stops here and not at the end of the validation: Lightning calls this before the module's own
        `on_validation_start`, which then sees `should_stop` and runs every tracker in the last validation.
        """
        if trainer.sanity_checking or self._armed:
            return None

        scheduler = self._scheduler
        if scheduler is None or scheduler.decay_start_step is None or scheduler.decay_steps is None:
            return None

        decay_end = scheduler.decay_start_step + scheduler.decay_steps
        if trainer.global_step >= decay_end:
            logger.info(f"lr_plateau: the WSD cooldown ended at step {decay_end}, stopping the run.")
            trainer.should_stop = True

    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        # a fired cooldown no longer watches the monitor, `on_validation_start` ends the run
        if trainer.sanity_checking or not self._armed:
            return None

        # under DDP every rank runs this
        current = trainer.callback_metrics.get(self.monitor, None)
        if current is None:
            logger.warning(f"lr_plateau: {self.monitor!r} is not in callback_metrics, skipping this validation.")
            return None

        value = float(current)
        if self._is_improvement(value):
            self._best = value
            self._wait_count = 0
            return None

        self._wait_count += 1
        if self._wait_count < self.patience:
            return None

        self._fire(trainer, value)
        self._wait_count = 0

    def _fire(self, trainer: L.Trainer, value: float) -> None:
        if self._scheduler is None:
            raise RuntimeError("lr_plateau fired before on_train_start resolved the scheduler.")

        if self.mode == "drop":
            self._scheduler.drop_lr(self.factor, self.min_lr)
            self._n_drops += 1
            return None

        self._scheduler.start_decay(trainer.global_step)
        self._armed = False

    def state_dict(self) -> dict[str, Any]:
        return {
            "wait_count": self._wait_count,
            "best": self._best,
            "n_drops": self._n_drops,
            "armed": self._armed,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._wait_count = int(state_dict.get("wait_count", 0))
        self._best = state_dict.get("best", None)
        self._n_drops = int(state_dict.get("n_drops", 0))
        self._armed = bool(state_dict.get("armed", True))
