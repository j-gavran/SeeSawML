import math
from typing import Any

from lightning.pytorch.callbacks.progress.rich_progress import (
    CustomBarColumn,
    ProcessingSpeedColumn,
    RichProgressBarTheme,
)
from rich import box
from rich.console import Group, RenderableType
from rich.constrain import Constrain
from rich.panel import Panel
from rich.progress import Task
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from seesawml.utils.logging.columns import (
    BatchesProcessedColumn,
    CustomTimeColumn,
    RemainingEpochColumn,
    RemainingTimeColumn,
    ThroughputColumn,
    TotalTimeColumn,
)


class ProgressPanel:
    """The training display as one panel redrawn in place."""

    BORDER_STYLE = "grey50"
    HEADER_STYLE = "bold white"
    LABEL_STYLE = "dim"

    MAX_WIDTH = 110
    METRICS_PER_ROW = 3

    def __init__(
        self, theme: RichProgressBarTheme, tokens_column: ThroughputColumn, objects_column: ThroughputColumn
    ) -> None:
        self.theme = theme
        self.tokens = tokens_column
        self.objects = objects_column

        self.bar = CustomBarColumn(
            bar_width=None,
            style=theme.progress_bar,
            complete_style=theme.progress_bar_finished,
            finished_style=theme.progress_bar_finished,
            pulse_style=theme.progress_bar_pulse,
        )

        self.batches = BatchesProcessedColumn(style=theme.batch_progress)
        self.speed = ProcessingSpeedColumn(style=theme.processing_speed)
        self.elapsed = CustomTimeColumn(style=theme.time)
        self.stage_remaining = RemainingEpochColumn(style=theme.time)
        self.run_elapsed = TotalTimeColumn(style=theme.time)
        self.run_remaining = RemainingTimeColumn(style=theme.time)

    def render(self, tasks: list[Task], metrics: dict[str, Any], title: str, bounded_run: bool) -> RenderableType:
        """The whole display: the loops that are running, the run's own numbers, then the metrics."""
        bands: list[RenderableType] = [
            self._stages(tasks),
            Rule(style=self.BORDER_STYLE),
            self._run(tasks[-1] if tasks else None, bounded_run),
        ]

        if metrics:
            bands += [Rule(style=self.BORDER_STYLE), self._fields(self._metric_fields(metrics), self.METRICS_PER_ROW)]

        panel = Panel(
            Group(*bands),
            title=Text(title, style=self.HEADER_STYLE),
            title_align="left",
            border_style=self.BORDER_STYLE,
            box=box.ROUNDED,
            padding=(0, 1),
        )

        return Constrain(panel, self.MAX_WIDTH)

    def _stages(self, tasks: list[Task]) -> Table:
        """A row per loop, so a validation pass shows under the epoch it interrupts rather than over it."""
        table = Table(box=None, expand=True, pad_edge=False, header_style=self.HEADER_STYLE)
        table.add_column("Stage", no_wrap=True)

        table.add_column("Progress", ratio=1)
        table.add_column("", justify="right", no_wrap=True)
        table.add_column("Batch", justify="right", no_wrap=True)
        table.add_column("Speed", justify="right", no_wrap=True)
        table.add_column("Elapsed", justify="right", no_wrap=True)
        table.add_column("Left", justify="right", no_wrap=True)

        for task in tasks:
            table.add_row(
                Text.from_markup(task.description),
                self.bar(task),
                self._percentage(task),
                self.batches(task),
                self.speed(task),
                self.elapsed(task),
                self.stage_remaining(task),
            )

        return table

    def _percentage(self, task: Task) -> Text:
        if task.total is None or not math.isfinite(task.total):
            return Text("--", style=self.theme.batch_progress)

        return Text(f"{task.percentage:>3.0f}%", style=self.theme.progress_bar_finished)

    def _run(self, task: Task | None, bounded_run: bool) -> Text:
        """The numbers of the run rather than of one loop, which is why they sit below the rows."""
        fields: list[tuple[str, Text]] = [("Run elapsed", self.run_elapsed.render(task))]

        # an unbounded run has no last epoch to count down to
        if bounded_run:
            fields.append(("Run left", self.run_remaining.render(task)))

        fields.append((self.tokens.label, self.tokens.render(task)))
        fields.append((self.objects.label, self.objects.render(task)))

        return self._fields(fields, len(fields))

    def _metric_fields(self, metrics: dict[str, Any]) -> list[tuple[str, Text]]:
        """Whatever the module logged for the progress bar, formatted as the theme asks."""
        fields: list[tuple[str, Text]] = []
        for name, value in metrics.items():
            if isinstance(value, (int, float)):
                shown = f"{value:{self.theme.metrics_format}}"
            else:
                shown = str(value)

            fields.append((name, Text(shown, style=self.theme.metrics)))

        return fields

    def _fields(self, fields: list[tuple[str, Text]], per_row: int) -> Text:
        """`label value` fields in rows of `per_row`, divided the way `nvidia-smi` divides its own."""
        line = Text(no_wrap=True, overflow="ellipsis")
        for index, (label, value) in enumerate(fields):
            if index and index % per_row == 0:
                line.append("\n")
            elif index:
                line.append(" \N{BOX DRAWINGS LIGHT VERTICAL} ", style=self.BORDER_STYLE)

            line.append(f"{label} ", style=self.LABEL_STYLE)
            line.append_text(value)

        return line
