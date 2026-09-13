import math
import time
from collections import deque
from typing import Any, Deque, Literal

import torch
from lightning.pytorch.callbacks import RichProgressBar
from lightning.pytorch.callbacks.progress.rich_progress import RichProgressBarTheme
from lightning.pytorch.trainer import Trainer
from rich.console import RenderableType
from rich.progress import TaskID

from seesawml.training.unified import iter_combined_batch
from seesawml.utils.constants import METADATA_MODALITY
from seesawml.utils.logging.columns import ThroughputColumn
from seesawml.utils.logging import logger
from seesawml.utils.logging.progress_panel import ProgressPanel


class CustomRichProgressBar(RichProgressBar):
    def __init__(
        self, *args: Any, tokens_sample_every: int = 16, epoch_progress_bar: bool = False, **kwargs: Any
    ) -> None:
        theme = RichProgressBarTheme(
            description="bold white",
            progress_bar="grey30",
            progress_bar_finished="green",
            progress_bar_pulse="yellow",
            batch_progress="bold white",
            time="grey70",
            processing_speed="yellow",
            metrics="bold white",
            metrics_format=".4g",
        )
        super().__init__(*args, theme=theme, **kwargs)  # type: ignore[misc, arg-type]

        self.current_epoch = 0
        self.max_epochs = 0
        self.epoch_durations: Deque[float] = deque(maxlen=10)
        self.epoch_start_time = 0.0
        self.last_refresh = 0.0

        self.tokens_column = ThroughputColumn("Tokens/s", style=self.theme.processing_speed)
        self.objects_column = ThroughputColumn("Objects/s", style=self.theme.processing_speed)

        self.panel = ProgressPanel(self.theme, self.tokens_column, self.objects_column)

        self.metrics: dict[str, Any] = {}
        self.tokens_sample_every = max(int(tokens_sample_every), 1)
        self.epoch_progress_bar = bool(epoch_progress_bar)

        self._epoch_length_warned: set[str] = set()
        self._pending_tokens: list[torch.Tensor] = []
        self._pending_objects = 0

    def on_train_epoch_start(self, *args: Any, **kwargs: Any) -> None:
        super().on_train_epoch_start(*args, **kwargs)
        self.epoch_start_time = time.time()

    @staticmethod
    def count_real_tokens(batch: Any) -> torch.Tensor:
        """Return the number of real object tokens in one batch, never counting padding."""
        counts: list[torch.Tensor] = []
        for _, source_batch in iter_combined_batch(batch):
            modalities, _ = source_batch
            for name, item in modalities.items():
                if name == METADATA_MODALITY:
                    continue

                layout = item[1]
                if not layout:
                    continue

                if "cu_seqlens" in layout:
                    counts.append(layout["cu_seqlens"][-1])
                elif "valid" in layout:
                    counts.append(layout["valid"].sum())

        if not counts:
            return torch.zeros((), dtype=torch.long)

        return torch.stack([count.reshape(()).to(torch.long) for count in counts]).sum()

    @staticmethod
    def count_objects(batch: Any) -> int:
        """Return the number of objects in one batch: one per sample of a main modality."""
        total = 0
        for _, source_batch in iter_combined_batch(batch):
            modalities, _ = source_batch
            for name, item in modalities.items():
                if name == METADATA_MODALITY:
                    continue

                layout = item[1]
                if not layout:
                    continue

                if "cu_seqlens" in layout:
                    total += layout["cu_seqlens"].shape[0] - 1
                    break

                if "valid" in layout:
                    total += layout["valid"].shape[0]
                    break

        return total

    def _record_batch(self, batch: Any) -> None:
        """Add one batch to the two rate windows, reading the counts once every sample interval."""
        self._pending_tokens.append(self.count_real_tokens(batch))
        self._pending_objects += self.count_objects(batch)

        if len(self._pending_tokens) < self.tokens_sample_every:
            return None

        self.tokens_column.add(int(torch.stack(self._pending_tokens).sum()))
        self.objects_column.add(self._pending_objects)
        self._pending_tokens.clear()
        self._pending_objects = 0

    def on_train_batch_end(self, trainer: Trainer, pl_module: Any, outputs: Any, batch: Any, *args: Any) -> None:
        super().on_train_batch_end(trainer, pl_module, outputs, batch, *args)
        self._record_batch(batch)

    def on_validation_batch_end(self, trainer: Trainer, pl_module: Any, outputs: Any, batch: Any, *args: Any) -> None:
        """Count the validation batches too, so both rate columns keep reporting through the loop."""
        super().on_validation_batch_end(trainer, pl_module, outputs, batch, *args)
        self._record_batch(batch)

    def on_validation_start(self, trainer: Trainer, pl_module: Any) -> None:
        super().on_validation_start(trainer, pl_module)
        self._reset_throughput()

    def on_validation_end(self, trainer: Trainer, pl_module: Any) -> None:
        super().on_validation_end(trainer, pl_module)
        self._reset_throughput()

    def _reset_throughput(self) -> None:
        """Drop both windows at a stage boundary, so a stage reports its own rate, not the last one's."""
        self._pending_tokens.clear()
        self._pending_objects = 0
        self.tokens_column.reset()
        self.objects_column.reset()

    def _get_train_description(self, current_epoch: int) -> str:
        description = f"Epoch {current_epoch}"
        if self.trainer.max_epochs is not None and self.trainer.max_epochs >= 0:
            description += f"/{self.trainer.max_epochs - 1}"

        return description

    def on_train_epoch_end(self, *args: Any, **kwargs: Any) -> None:
        super().on_train_epoch_end(*args, **kwargs)
        duration = time.time() - self.epoch_start_time
        self.epoch_durations.append(duration)

    def estimate_remaining_time(self, current_epoch: int) -> float | None:
        # `max_epochs = -1` is an unbounded run, which has no ETA to show
        if self.max_epochs is None or self.max_epochs < 0:
            return None

        if current_epoch < 0 or not self.epoch_durations:
            return 0.0

        avg_time = sum(self.epoch_durations) / len(self.epoch_durations)
        remaining_epochs = self.max_epochs - (current_epoch + 1)
        return max(0.0, remaining_epochs * avg_time)

    def configure_columns(self, trainer: Trainer) -> list:  # type: ignore[override]
        """None: `render_panel` draws the display, so Lightning's one-line task table never renders."""
        return []

    def _init_progress(self, trainer: Trainer) -> None:
        self.max_epochs = trainer.max_epochs  # type: ignore[assignment]
        super()._init_progress(trainer)

        if self.progress is not None:
            self.progress.live._get_renderable = self.render_panel

    def refresh(self, hard: bool = False) -> None:
        """Redraw at most `refresh_rate` times a second, however fast the batches arrive."""
        now = time.monotonic()
        if not hard and self.refresh_rate > 0 and now - self.last_refresh < 1.0 / self.refresh_rate:
            return None

        self.last_refresh = now
        super().refresh(hard)

    def _update(self, progress_bar_id: TaskID | None, current: int, visible: bool = True, hard: bool = False) -> None:
        """Draw the batch that finishes a loop, whatever the pace would have said about it."""
        if progress_bar_id is not None and self.progress is not None:
            total = self.progress.tasks[progress_bar_id].total
            hard = hard or (total is not None and math.isfinite(total) and current >= total)

        super()._update(progress_bar_id, current, visible=visible, hard=hard)

    def render_panel(self) -> RenderableType:
        """The panel Rich redraws in place, on every refresh of the display."""
        tasks = [task for task in self.progress.tasks if task.visible] if self.progress is not None else []

        return self.panel.render(tasks, self.metrics, self.panel_title, self.bounded_run)

    @property
    def panel_title(self) -> str:
        name = getattr(getattr(self.trainer, "datamodule", None), "dl_name", None)

        return f"SeeSawML - {name}" if name else "SeeSawML"

    @property
    def total_train_batches(self) -> float:
        """The epoch length Lightning knows, or the one the sources can be asked for."""
        known = super().total_train_batches
        if not self.epoch_progress_bar or math.isfinite(known):
            return known

        estimated = self._epoch_batches("train")
        if estimated is None:
            self._warn_open_ended("train")
            return known

        return float(estimated)

    @property
    def total_val_batches_current_dataloader(self) -> float:
        """The same for the validation loop, which Lightning otherwise leaves without a total."""
        known = super().total_val_batches_current_dataloader
        if not self.epoch_progress_bar or self.trainer.sanity_checking or math.isfinite(known):
            return known

        estimated = self._epoch_batches("val")
        if estimated is None:
            self._warn_open_ended("val")
            return known

        return float(estimated)

    def _warn_open_ended(self, stage: Literal["train", "val"]) -> None:
        """Say once per stage why its bar has no total, since the knob asked for one."""
        if stage in self._epoch_length_warned:
            return None

        self._epoch_length_warned.add(stage)
        logger.info(f"epoch_progress_bar is on but the length of the {stage} loop could not be read.")

    def _epoch_batches(self, stage: Literal["train", "val"]) -> int | None:
        """Batches in one epoch of `stage`, or `None` when the loader cannot say."""
        get_builder = getattr(getattr(self.trainer, "datamodule", None), "builder", None)
        if get_builder is None:
            return None

        try:
            builder = get_builder(stage)
        except RuntimeError:
            # the loader of this stage has not been built yet, so there is no plan to read
            return None

        loaders = builder.dataloaders
        if len(loaders) != 1:
            # with several sources the epoch ends on the combine mode rather than on a plain sum
            return None

        name, loader = next(iter(loaders.items()))
        source = next((candidate for candidate in builder.sources if candidate.name == name), None)
        if source is None:
            return None

        batch_size = source.sampling.batch_size or builder.config.mixing.total_batch_size
        worker_events = self._worker_events(loader)
        if not batch_size or not worker_events:
            return None

        batches = 0
        for events in worker_events:
            per_worker = events / int(batch_size)
            batches += int(per_worker) if source.data.drop_last else math.ceil(per_worker)

        return batches

    @staticmethod
    def _worker_events(loader: Any) -> list[int]:
        """Events each dataloader worker reads, from the chunk plan the loader was built on.

        The plan is cut to this rank before the loader is built, so there is no world size left to
        divide by here.
        """
        plan = getattr(getattr(loader, "dataset", None), "worker_iterators_df", None)
        if plan is None or len(plan) == 0:
            return []

        events: list[int] = []
        for _, chunks in plan.groupby("worker_id"):
            events.append(int((chunks["stop"] - chunks["start"]).sum()))

        return events

    @property
    def bounded_run(self) -> bool:
        """Whether the run has a last epoch. `max_epochs = -1` means "until something else stops it"."""
        return self.max_epochs is not None and self.max_epochs >= 0

    def get_metrics(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        current_epoch = self.trainer.current_epoch

        if self.current_epoch != current_epoch:
            self.current_epoch = current_epoch
            self.panel.run_remaining.set_remaining_time(self.estimate_remaining_time(current_epoch), current_epoch)

        metrics = super().get_metrics(*args, **kwargs)
        metrics.pop("v_num", None)
        # Lightning renders these in a column of its own, which the panel does not lay out
        self.metrics = metrics

        return metrics
