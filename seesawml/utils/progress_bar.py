import time
from collections import deque
from typing import Any, Deque

from lightning.pytorch.callbacks import RichProgressBar
from lightning.pytorch.callbacks.progress.rich_progress import ProcessingSpeedColumn, RichProgressBarTheme
from lightning.pytorch.trainer import Trainer
from rich.progress import SpinnerColumn, TextColumn

from seesawml.utils.loggers import (
    BatchesProcessedColumn,
    CustomTimeColumn,
    RemainingTimeColumn,
    TotalTimeColumn,
)


class CustomRichProgressBar(RichProgressBar):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        theme = RichProgressBarTheme(
            description="white",
            progress_bar="white",
            progress_bar_finished="white",
            progress_bar_pulse="white",
            batch_progress="white",
            time="white",
            processing_speed="underline",
            metrics="white",
        )
        super().__init__(*args, theme=theme, **kwargs)  # type: ignore[misc, arg-type]
        self.current_epoch = 0
        self.max_epochs = 0
        self.epoch_durations: Deque[float] = deque(maxlen=10)
        self.epoch_start_time = 0.0

    def on_train_epoch_start(self, *args: Any, **kwargs: Any) -> None:
        super().on_train_epoch_start(*args, **kwargs)
        self.epoch_start_time = time.time()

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
        self.max_epochs = trainer.max_epochs  # type: ignore[assignment]
        return [
            TextColumn("[progress.description]{task.description}"),
            SpinnerColumn(style="green", spinner_name="aesthetic"),
            BatchesProcessedColumn(style=self.theme.batch_progress),
            TextColumn("|"),
            TextColumn("Batch elapsed:"),
            CustomTimeColumn(style=self.theme.time),
            TextColumn("|"),
            TotalTimeColumn(style=self.theme.time),
            TextColumn("|"),
            RemainingTimeColumn(style=self.theme.time),
            TextColumn("|"),
            TextColumn("Speed:"),
            ProcessingSpeedColumn(style=self.theme.processing_speed),
            TextColumn("|"),
        ]

    def get_metrics(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        current_epoch = self.trainer.current_epoch

        if self.current_epoch != current_epoch:
            self.current_epoch = current_epoch
            remaining_delta = self.estimate_remaining_time(self.current_epoch)

            time_column = self.progress.columns[9]  # type: ignore[union-attr]
            time_column.set_remaining_time(remaining_delta, self.current_epoch)  # type: ignore[union-attr]

        metrics = super().get_metrics(*args, **kwargs)
        metrics.pop("v_num", None)

        return metrics
