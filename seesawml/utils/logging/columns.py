import datetime
import math
import time
from collections import deque
from datetime import timedelta
from typing import Any, Deque

from rich.console import RenderableType
from rich.progress import (
    Progress,
    ProgressColumn,
    SpinnerColumn,
    Task,
    TextColumn,
    TimeElapsedColumn,
)
from rich.style import Style
from rich.text import Text


def get_batch_progress() -> Progress:
    """Build a Rich `Progress` bar showing spinner, description, batch count, and elapsed time.

    Returns
    -------
    Progress
        A configured `rich.progress.Progress` instance. Call
        `progress.start()` / `progress.stop()` or use it as a context
        manager.
    """
    progress_columns = (
        SpinnerColumn(spinner_name="aesthetic", speed=1.0, style="bold green"),
        TextColumn("[progress.description]{task.description} |"),
        BatchesProcessedColumn(style="white"),
        TextColumn("|"),
        TextColumn("Elapsed:"),
        TimeElapsedColumn(),
    )
    return Progress(*progress_columns, auto_refresh=True, transient=True)


class BatchesProcessedColumn(ProgressColumn):
    def __init__(self, style: str | Style) -> None:
        self.style = style
        super().__init__()

    def render(self, task: Any) -> RenderableType:
        # the total is only known when the epoch length is, which is opt-in: see `epoch_progress_bar`
        if task.total is None or not math.isfinite(task.total):
            return Text(f"{int(task.completed)}", style=self.style)

        return Text(f"{int(task.completed)}/{int(task.total)}", style=self.style)


class CustomTimeColumn(ProgressColumn):
    max_refresh = 0.5

    def __init__(self, style: str | Style) -> None:
        self.style = style
        super().__init__()
        self.current_epoch, self.max_epochs = 0, 0

    def render(self, task: Task) -> Text:
        elapsed = task.finished_time if task.finished else task.elapsed
        elapsed_delta = "-:--:--" if elapsed is None else str(timedelta(seconds=int(elapsed)))

        return Text(f"{elapsed_delta}", style=self.style)


class RemainingTimeColumn(ProgressColumn):
    max_refresh = 0.5

    def __init__(self, style: str | Style) -> None:
        self.style = style
        super().__init__()
        self.remaining_delta: float | None = 0.0
        self.current_epoch = 0

    def set_remaining_time(self, remaining_time: float | None, current_epoch: int) -> None:
        self.remaining_delta = remaining_time
        self.current_epoch = current_epoch

    def render(self, task: Task | None) -> Text:
        # `None` is an unbounded run, so there is nothing to count down to
        if self.current_epoch == 0 or self.remaining_delta is None:
            return Text("?", style=self.style)

        return Text(f"{datetime.timedelta(seconds=int(self.remaining_delta))}", style=self.style)


class TotalTimeColumn(ProgressColumn):
    def __init__(self, style: str | Style) -> None:
        self.style = style
        super().__init__()
        self.start_time = time.time()

    def render(self, task: Task | None) -> Text:
        total_delta = time.time() - self.start_time

        return Text(f"{datetime.timedelta(seconds=int(total_delta))}", style=self.style)


class ThroughputColumn(ProgressColumn):
    """Training throughput in `label` per second, over a trailing window."""

    max_refresh = 0.5

    def __init__(self, label: str, style: str | Style, window_seconds: float = 10.0) -> None:
        self.label = str(label)
        self.style = style
        super().__init__()
        self.window_seconds = float(window_seconds)
        self._samples: Deque[tuple[float, int]] = deque()

    def add(self, count: int) -> None:
        """Record `count` units of work done, now."""
        now = time.monotonic()
        self._samples.append((now, int(count)))
        self._drop_stale(now)

    def reset(self) -> None:
        self._samples.clear()

    @staticmethod
    def _si(value: float) -> str:
        """Format a rate with an SI suffix: `1.23M`, `812k`, `512`."""
        for suffix, scale in (("G", 1e9), ("M", 1e6), ("k", 1e3)):
            if value >= scale:
                return f"{value / scale:.2f}{suffix}"

        return f"{value:.0f}"

    def _drop_stale(self, now: float) -> None:
        while self._samples and now - self._samples[0][0] > self.window_seconds:
            self._samples.popleft()

    def render(self, task: Task | None) -> Text:
        self._drop_stale(time.monotonic())

        # the oldest sample only marks where the window starts, so its own count falls outside it
        if len(self._samples) < 2:
            return Text("-", style=self.style)

        span = self._samples[-1][0] - self._samples[0][0]
        if span <= 0.0:
            return Text("-", style=self.style)

        counted = sum(count for _, count in self._samples)
        counted -= self._samples[0][1]

        return Text(self._si(counted / span), style=self.style)


class RemainingEpochColumn(ProgressColumn):
    """Time until the loop of this task finishes, from the rate its bar has been filling at."""

    max_refresh = 0.5

    def __init__(self, style: str | Style) -> None:
        self.style = style
        super().__init__()

    def render(self, task: Task) -> Text:
        if task.finished:
            return Text("Done", style=self.style)

        remaining = task.time_remaining
        if remaining is None:
            return Text("?", style=self.style)

        return Text(f"{timedelta(seconds=int(remaining))}", style=self.style)
