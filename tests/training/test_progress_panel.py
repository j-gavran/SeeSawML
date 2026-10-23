"""The panel the progress display is drawn in, and the layout rules it follows.

What is being checked is mostly what the panel leaves out: a percentage for a loop with no length, a
countdown for a run with no last epoch, and a metrics band before anything has been logged. A number
that cannot be true is worse than no number, and the panel is the place that decides.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest
from lightning.pytorch.callbacks.progress.rich_progress import RichProgressBarTheme
from rich.console import Console
from rich.table import Table
from rich.text import Text
from seesawml.utils.logging.columns import ThroughputColumn
from seesawml.utils.logging.progress_panel import ProgressPanel


def _panel() -> ProgressPanel:
    theme = RichProgressBarTheme(metrics_format=".4g")
    return ProgressPanel(
        theme, ThroughputColumn("Tokens/s", style="white"), ThroughputColumn("Objects/s", style="white")
    )


def _task(description: str = "Epoch 1/7", completed: int = 674, total: float = 1224.0) -> Any:
    """A task of the shape Rich hands a column: only the fields the panel reads."""
    percentage = 0.0 if not math.isfinite(total) else 100.0 * completed / total
    return SimpleNamespace(
        id=0,
        description=f"[white]{description}",
        completed=completed,
        total=total,
        percentage=percentage,
        finished=False,
        elapsed=45.0,
        finished_time=None,
        started=True,
        remaining=total - completed,
        speed=14.92,
        time_remaining=36.0,
        completed_total=False,
        get_time=lambda: 0.0,
    )


def _plain(renderable: Any, width: int = 160) -> str:
    console = Console(width=width, no_color=True, force_terminal=False, record=True)
    console.print(renderable)
    return console.export_text()


def test_every_running_loop_gets_its_own_row() -> None:
    """Training and validation show together, rather than one row replacing the other."""
    rendered = _plain(_panel().render([_task("Epoch 1/7"), _task("Validation")], {}, "SeeSawML", bounded_run=True))

    assert "Epoch 1/7" in rendered
    assert "Validation" in rendered
    # the style Lightning writes into the description is parsed as markup, not printed
    assert "[white]" not in rendered


def test_the_description_is_the_only_thing_the_row_is_named_by() -> None:
    """The bars carry no labels of their own: the header row says what each entry is."""
    rendered = _plain(_panel().render([_task()], {}, "SeeSawML", bounded_run=True))

    for header in ("Stage", "Progress", "Batch", "Speed", "Elapsed", "Left"):
        assert header in rendered

    assert "674/1224" in rendered


def test_a_loop_with_no_length_shows_no_percentage() -> None:
    """`--` rather than the `0%` a total of `inf` divides out to: see `epoch_progress_bar`."""
    panel = _panel()

    assert panel._percentage(_task(total=float("inf"))).plain == "--"
    assert panel._percentage(_task(completed=674, total=1224.0)).plain == " 55%"


def test_an_unbounded_run_leaves_out_the_countdown() -> None:
    """With no last epoch there is nothing to count down to, so a `Run left` would never resolve."""
    panel = _panel()

    assert "Run left" in _plain(panel._run(_task(), bounded_run=True))
    assert "Run left" not in _plain(panel._run(_task(), bounded_run=False))

    # the rates are of the run either way
    assert "Tokens/s" in _plain(panel._run(_task(), bounded_run=False))
    assert "Objects/s" in _plain(panel._run(_task(), bounded_run=False))


def test_the_metrics_band_is_absent_until_something_is_logged() -> None:
    """An empty band would only make the panel change height on the first epoch end."""
    panel = _panel()
    bare = _plain(panel.render([_task()], {}, "SeeSawML", bounded_run=True))
    logged = _plain(panel.render([_task()], {"train_metrics/loss": 0.586}, "SeeSawML", bounded_run=True))

    assert "train_metrics/loss" in logged
    assert bare.count("\N{BOX DRAWINGS LIGHT HORIZONTAL}") < logged.count("\N{BOX DRAWINGS LIGHT HORIZONTAL}")


def test_a_metric_is_formatted_as_the_theme_asks() -> None:
    """`.3f`, which Lightning defaults to, renders every learning rate as a flat `0.000`."""
    fields = _panel()._metric_fields({"loss": 0.58621, "lr-AdamW": 0.000297, "note": "warmup"})
    shown = [value.plain for _, value in fields]

    assert shown == ["0.5862", "0.000297", "warmup"]


def test_the_metrics_wrap_rather_than_running_off_the_panel() -> None:
    """However many the module logs, since a panel wider than the terminal is no panel at all."""
    fields = [(f"metric_{index}", Text(str(index))) for index in range(ProgressPanel.METRICS_PER_ROW + 2)]

    assert len(_panel()._fields(fields, ProgressPanel.METRICS_PER_ROW).plain.splitlines()) == 2


def test_the_run_keeps_its_own_fields_on_one_line() -> None:
    """They are a fixed handful, and wrapping them would move them every time a knob changes."""
    assert len(_panel()._run(_task(), bounded_run=True).plain.splitlines()) == 1


def test_a_band_of_fields_is_one_text_rather_than_a_table_of_cells() -> None:
    """A table measures its columns on every redraw, and the panel is redrawn once a batch."""
    band = _panel()._fields([("Run elapsed", Text("2:51:11"))], 3)

    assert isinstance(band, Text)
    assert not isinstance(band, Table)


def test_a_field_is_divided_from_the_next_but_not_from_its_own_value() -> None:
    fields = [("Run elapsed", Text("2:51:11")), ("Tokens/s", Text("816.81k"))]
    rendered = _plain(_panel()._fields(fields, 2))

    assert "Run elapsed 2:51:11 \N{BOX DRAWINGS LIGHT VERTICAL} Tokens/s 816.81k" in rendered


def test_the_panel_renders_before_any_loop_has_started() -> None:
    """The display opens on `on_train_start`, which is before the first task exists."""
    rendered = _plain(_panel().render([], {}, "SeeSawML - jetclass", bounded_run=True))

    assert "SeeSawML - jetclass" in rendered
    assert "Run elapsed" in rendered


@pytest.mark.parametrize("width", [80, 120, 200])
def test_the_panel_fits_the_terminal_it_is_drawn_in(width: int) -> None:
    """The bar takes the width the fixed entries leave, so nothing wraps at any size."""
    rendered = _plain(_panel().render([_task()], {"train_metrics/loss": 0.586}, "SeeSawML", bounded_run=True), width)

    for line in rendered.splitlines():
        assert len(line) <= width
