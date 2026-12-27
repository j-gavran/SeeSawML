import os
import time
from pathlib import Path
from typing import Any, ClassVar, Self

import lightning as L
from lightning.pytorch.callbacks import Checkpoint, ModelCheckpoint

from seesawml.utils.submit.progress import PROGRESS_FILE_VARIABLE, STOP_TIME_VARIABLE, read_progress, update_progress


class WalltimeCheckpoint(Checkpoint):
    """Save `last.ckpt` and end the training before the job it runs in ends.

    Parameters
    ----------
    stop_time : float
        When to stop, in seconds since the epoch. A validation that would end later is not started.
    progress_file : Path
        Where rank zero writes how far the training is.
    """

    _WRITE_EVERY_SECONDS: ClassVar[float] = 60.0

    def __init__(self, stop_time: float, progress_file: Path) -> None:
        self.stop_time = float(stop_time)
        self.progress_file = Path(progress_file)

        self.stopped = False
        self._stopping = False
        self._step = 0
        self._saved_step = 0
        self._loss: float | None = None

        # the longest validation so far, also of the jobs before, which has to fit in before the stop
        self._validation_seconds = float(read_progress(self.progress_file).get("validation_seconds", 0.0))
        self._validation_start = 0.0

        # `None` for a training without a fixed length
        self._steps: int | None = None
        self._written = 0.0

        # the clock starts after the first validation, until then the model compiles and the steps are slow
        self._first_step: int | None = None
        self._start = 0.0

    @classmethod
    def from_environment(cls) -> Self | None:
        """The callback for the job this process runs in, `None` outside of a job."""
        stop_time = os.environ.get(STOP_TIME_VARIABLE)
        if stop_time is None:
            return None

        return cls(float(stop_time), Path(os.environ[PROGRESS_FILE_VARIABLE]))

    def write_progress(self, trainer: L.Trainer, state: str) -> None:
        """Write the state, step, loss and the seconds left of this training."""
        self._written = time.monotonic()
        if not trainer.is_global_zero:
            return None

        step = trainer.global_step
        values: dict[str, Any] = {"state": state, "step": step, "saved": self._saved_step}
        values["validation_seconds"] = round(self._validation_seconds, 1)

        if self._steps is not None:
            values["steps"] = self._steps

            if self._first_step is not None and step > self._first_step:
                seconds_per_step = (time.monotonic() - self._start) / (step - self._first_step)
                values["seconds_left"] = round((self._steps - step) * seconds_per_step)

        # until the first validation, the loss and the seconds left are those of the job before
        if self._loss is not None:
            values["loss"] = self._loss

        update_progress(self.progress_file, **values)

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._step = self._saved_step = trainer.global_step

        steps = trainer.estimated_stepping_batches
        if 0 < steps < float("inf"):
            self._steps = int(steps)

        self.write_progress(trainer, "running")

    def on_validation_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._validation_start = time.monotonic()

    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if trainer.sanity_checking:
            return None

        self._validation_seconds = max(self._validation_seconds, time.monotonic() - self._validation_start)

        checkpoint = trainer.checkpoint_callback
        if isinstance(checkpoint, ModelCheckpoint) and checkpoint.monitor in trainer.callback_metrics:
            self._loss = float(trainer.callback_metrics[checkpoint.monitor])

        if self._first_step is None:
            self._first_step = trainer.global_step
            self._start = time.monotonic()

    def on_save_checkpoint(self, trainer: L.Trainer, pl_module: L.LightningModule, checkpoint: dict[str, Any]) -> None:
        self._saved_step = trainer.global_step

    def on_train_batch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        step = trainer.global_step
        if step == self._step:
            # between accumulated batches, a checkpoint does not hold their gradients
            return None

        self._step = step

        if step % trainer.log_every_n_steps == 0 and not self._stopping:  # type: ignore[attr-defined]
            out_of_time = time.time() + self._validation_seconds >= self.stop_time
            # the clocks of the ranks differ, but all of them have to stop at the same step
            self._stopping = trainer.strategy.broadcast(out_of_time)

            if time.monotonic() - self._written >= self._WRITE_EVERY_SECONDS:
                self.write_progress(trainer, "running")

        if self._stopping and not self._validation_is_next(trainer):
            self._save(trainer)
            self.write_progress(trainer, "stopped")
            self.stopped = True
            raise RuntimeError(f"The job is about to end, saved the training at step {step}.")

    @staticmethod
    def _validation_is_next(trainer: L.Trainer) -> bool:
        """Whether a validation or the end of the epoch follows this batch. A resumed training would skip it."""
        fit_loop = trainer.fit_loop
        if fit_loop._data_fetcher is None:
            raise RuntimeError("The training has no data fetcher.")

        epoch_loop = fit_loop.epoch_loop
        return epoch_loop._num_ready_batches_reached() or epoch_loop._should_check_val_fx(fit_loop._data_fetcher)

    @staticmethod
    def _save(trainer: L.Trainer) -> None:
        checkpoint = trainer.checkpoint_callback
        if not isinstance(checkpoint, ModelCheckpoint) or checkpoint.dirpath is None:
            raise RuntimeError("The training has no checkpoint directory.")

        path = os.path.join(checkpoint.dirpath, "last.ckpt")

        for callback in trainer.checkpoint_callbacks:
            # it takes a `last.ckpt` it does not know for the one of another run, and writes `last-v1.ckpt`
            if isinstance(callback, ModelCheckpoint) and callback.save_last:
                callback.last_model_path = path

        trainer.save_checkpoint(path, weights_only=False)

        # with `async_checkpointing` this waits for the file, and raises when it could not be written
        trainer.strategy.checkpoint_io.teardown()
