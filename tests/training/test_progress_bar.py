"""Token counting and the tokens-per-second column of the training progress bar.

Batches per second hides what actually varies in this data: a jet of 12 constituents and one of 128
are one batch each. Tokens per second is the number that stays comparable, which only works if the
count is of *real* tokens - never the padding a dense layout carries, and never the width of a
tensor that is mostly empty.
"""

from __future__ import annotations

import math
import time
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
import torch
from lightning.pytorch.callbacks import RichProgressBar
from rich.progress import TaskID
from seesawml.utils.logging.columns import (
    BatchesProcessedColumn,
    RemainingEpochColumn,
    RemainingTimeColumn,
    ThroughputColumn,
    TotalTimeColumn,
)
from seesawml.utils.logging.progress_bar import CustomRichProgressBar


def _count(batch: dict | tuple) -> int:
    return int(CustomRichProgressBar.count_real_tokens(batch))


def _varlen_modality(lengths: list[int]) -> tuple[dict, dict, dict]:
    """One packed modality: columns are `(T,)` and `cu_seqlens` says where each sample ends."""
    cu = torch.zeros(len(lengths) + 1, dtype=torch.int32)
    cu[1:] = torch.tensor(lengths, dtype=torch.int32).cumsum(0)
    total = int(cu[-1])
    return ({"part_pt": torch.randn(total)}, {"cu_seqlens": cu, "max_seqlen": max(lengths)}, {})


def _dense_modality(lengths: list[int], width: int) -> tuple[dict, dict, dict]:
    """One padded modality: columns are `(B, width)` and most of the tail is padding."""
    valid = torch.zeros(len(lengths), width, dtype=torch.bool)
    for row, length in enumerate(lengths):
        valid[row, :length] = True
    return ({"part_pt": torch.randn(len(lengths), width)}, {"valid": valid}, {})


def _batch(modalities: dict, source: str = "jetclass") -> dict:
    return {source: (modalities, {})}


def test_a_packed_batch_counts_what_cu_seqlens_holds() -> None:
    lengths = [12, 128, 37, 4]
    batch = _batch({"part": _varlen_modality(lengths)})

    assert _count(batch) == sum(lengths)


def test_a_padded_batch_counts_the_mask_not_the_tensor() -> None:
    """The whole point: a `(B, 128)` tensor of mostly-empty rows is not 128 tokens per row."""
    lengths = [12, 128, 37, 4]
    batch = _batch({"part": _dense_modality(lengths, width=128)})

    assert _count(batch) == sum(lengths)
    assert _count(batch) < len(lengths) * 128


def test_the_two_layouts_of_the_same_data_agree() -> None:
    """A packed run and a padded run of the same jets must report the same throughput."""
    lengths = [9, 64, 1, 40]
    packed = _batch({"part": _varlen_modality(lengths)})
    padded = _batch({"part": _dense_modality(lengths, width=64)})

    assert _count(packed) == _count(padded) == sum(lengths)


def test_metadata_and_event_level_modalities_are_not_tokens() -> None:
    """`metadata` carries labels and weights, and an event modality has no token axis at all."""
    lengths = [5, 7]
    modalities = {
        "part": _varlen_modality(lengths),
        # one row per event, no `valid` and no `cu_seqlens`: the side tokens built from it are a
        # fixed count per event rather than data whose size varies
        "events": ({"jet_pt": torch.randn(len(lengths))}, {}, {}),
        "metadata": ({}, {"y": torch.zeros(len(lengths)), "w": torch.ones(len(lengths))}, {}),
    }

    assert _count(_batch(modalities)) == sum(lengths)


def test_several_modalities_and_several_sources_add_up() -> None:
    first = {"part": _varlen_modality([10, 20]), "tracks": _dense_modality([3, 4], width=8)}
    second = {"part": _varlen_modality([6])}
    batch: dict[str, Any] = {"a": (first, {}), "b": (second, {})}

    assert _count(batch) == (10 + 20) + (3 + 4) + 6


def test_a_bare_single_source_payload_is_accepted() -> None:
    """Lightning hands a 2-tuple through when there is no CombinedLoader map."""
    lengths = [11, 13]
    assert _count(({"part": _varlen_modality(lengths)}, {})) == sum(lengths)


def test_an_empty_sample_contributes_nothing() -> None:
    assert _count(_batch({"part": _varlen_modality([0, 5, 0])})) == 5


def test_the_column_waits_for_a_window_before_reporting() -> None:
    """One sample only marks where the window starts, so there is no rate to show yet."""
    column = ThroughputColumn("Tokens/s", style="white")
    assert "-" in column.render(None).plain

    column.add(1000)
    assert "-" in column.render(None).plain


def test_the_column_reports_the_rate_over_its_window() -> None:
    column = ThroughputColumn("Tokens/s", style="white")
    column.add(0)
    time.sleep(0.15)
    column.add(3000)

    # 3000 tokens in ~0.15 s is of order 20k/s, so it must render with the k suffix
    assert "k" in column.render(None).plain


def test_the_window_forgets_a_stalled_run() -> None:
    """A loop that has stopped feeding the column must not leave a stale rate on the bar."""
    column = ThroughputColumn("Tokens/s", style="white", window_seconds=0.05)
    column.add(1000)
    column.add(1000)
    assert "-" not in column.render(None).plain

    time.sleep(0.1)
    assert "-" in column.render(None).plain


def test_reset_clears_the_window() -> None:
    column = ThroughputColumn("Tokens/s", style="white")
    column.add(10)
    column.add(10)
    column.reset()

    assert "-" in column.render(None).plain


@pytest.mark.parametrize(
    ("value", "expected"),
    [(512.0, "512"), (1234.0, "1.23k"), (2_500_000.0, "2.50M"), (3_000_000_000.0, "3.00G")],
)
def test_the_rate_is_formatted_with_an_si_suffix(value: float, expected: str) -> None:
    assert ThroughputColumn._si(value) == expected


def test_the_count_is_a_tensor_so_the_caller_chooses_when_to_synchronise() -> None:
    """Reading a device scalar drains the queued kernels, so `count_real_tokens` must not do it."""
    counted = CustomRichProgressBar.count_real_tokens(_batch({"part": _varlen_modality([3, 4])}))

    assert isinstance(counted, torch.Tensor)
    assert counted.ndim == 0
    assert int(counted) == 7


def _fake_trainer(max_epochs: int | None) -> Any:
    return SimpleNamespace(max_epochs=max_epochs)


def test_tokens_are_read_once_every_sample_interval_and_none_are_lost(monkeypatch) -> None:
    """The stall is paid every `tokens_sample_every` batches, and the count stays exact.

    Reading a device scalar drains the queued kernels, so the callback holds the per-batch counts
    and reads them together. What must not happen is tokens going missing in the process.
    """
    monkeypatch.setattr(RichProgressBar, "on_train_batch_end", lambda *args, **kwargs: None)
    bar = CustomRichProgressBar(tokens_sample_every=4)

    pushed: list[int] = []
    monkeypatch.setattr(bar.tokens_column, "add", pushed.append)

    lengths = [10, 20]
    batch = _batch({"part": _varlen_modality(lengths)})
    for index in range(9):
        bar.on_train_batch_end(None, None, None, batch, index)  # type: ignore[arg-type]

    # nine batches is two full intervals, with one batch still waiting to be read
    assert pushed == [4 * sum(lengths), 4 * sum(lengths)]
    assert len(bar._pending_tokens) == 1


def test_every_batch_is_read_when_the_interval_is_one(monkeypatch) -> None:
    monkeypatch.setattr(RichProgressBar, "on_train_batch_end", lambda *args, **kwargs: None)
    bar = CustomRichProgressBar(tokens_sample_every=1)

    pushed: list[int] = []
    monkeypatch.setattr(bar.tokens_column, "add", pushed.append)

    batch = _batch({"part": _varlen_modality([7])})
    for index in range(3):
        bar.on_train_batch_end(None, None, None, batch, index)  # type: ignore[arg-type]

    assert pushed == [7, 7, 7]
    assert not bar._pending_tokens


def test_an_unbounded_run_shows_no_epoch_denominator() -> None:
    """`max_epochs = -1` means "until something else stops it", which Lightning renders as `/-2`."""
    bar = CustomRichProgressBar()
    bar._trainer = _fake_trainer(-1)

    assert bar._get_train_description(0) == "Epoch 0"
    assert bar._get_train_description(12) == "Epoch 12"


def test_a_bounded_run_keeps_its_denominator() -> None:
    bar = CustomRichProgressBar()
    bar._trainer = _fake_trainer(8)

    assert bar._get_train_description(3) == "Epoch 3/7"


def test_objects_are_counted_once_per_sample_not_once_per_modality() -> None:
    """An object is one sample of a main modality: a jet in JetClass, whatever it is elsewhere.

    Every modality of a source carries the same samples, so counting them all would multiply the
    rate by the number of modalities.
    """
    lengths = [12, 128, 37, 4]
    modalities = {
        "part": _varlen_modality(lengths),
        "tracks": _dense_modality(lengths, width=64),
        "events": ({"jet_pt": torch.randn(len(lengths))}, {}, {}),
        "metadata": ({}, {"y": torch.zeros(len(lengths))}, {}),
    }

    assert CustomRichProgressBar.count_objects(_batch(modalities)) == len(lengths)


def test_objects_add_up_across_sources() -> None:
    batch: dict[str, Any] = {
        "a": ({"part": _varlen_modality([1, 2, 3])}, {}),
        "b": ({"part": _dense_modality([4, 5], width=8)}, {}),
    }

    assert CustomRichProgressBar.count_objects(batch) == 5


def test_counting_objects_needs_no_synchronisation() -> None:
    """A sample count is a tensor shape, which the host already knows: it must return a plain int."""
    counted = CustomRichProgressBar.count_objects(_batch({"part": _varlen_modality([7, 8])}))

    assert isinstance(counted, int)
    assert counted == 2


def test_both_rates_are_pushed_together(monkeypatch) -> None:
    monkeypatch.setattr(RichProgressBar, "on_train_batch_end", lambda *args, **kwargs: None)
    bar = CustomRichProgressBar(tokens_sample_every=2)

    tokens: list[int] = []
    objects: list[int] = []
    monkeypatch.setattr(bar.tokens_column, "add", tokens.append)
    monkeypatch.setattr(bar.objects_column, "add", objects.append)

    lengths = [10, 20, 30]
    batch = _batch({"part": _varlen_modality(lengths)})
    for index in range(2):
        bar.on_train_batch_end(None, None, None, batch, index)  # type: ignore[arg-type]

    assert tokens == [2 * sum(lengths)]
    assert objects == [2 * len(lengths)]


def test_the_column_carries_its_label_but_renders_the_number_alone() -> None:
    """The panel puts the label in front of the value, so the column must not repeat it."""
    column = ThroughputColumn("Objects/s", style="white")
    assert column.label == "Objects/s"
    assert column.render(None).plain == "-"

    column.add(0)
    time.sleep(0.12)
    column.add(600)
    assert "Objects/s" not in column.render(None).plain


def _fake_loader(worker_events: list[int]) -> Any:
    """A loader whose chunk plan hands `worker_events[i]` events to worker `i`, in two chunks each."""
    rows = []
    for worker_id, events in enumerate(worker_events):
        half = events // 2
        rows.append({"worker_id": worker_id, "start": 0, "stop": half})
        rows.append({"worker_id": worker_id, "start": half, "stop": events})

    dataset = SimpleNamespace(worker_iterators_df=pd.DataFrame(rows))
    return SimpleNamespace(dataset=dataset)


def _fake_builder(sizes: dict[str, int | list[int]], *, batch_size=None, total_batch_size=1024, drop_last=False) -> Any:
    """A built builder of one loader per entry, `sizes` giving its events or its per-worker events."""
    sources, loaders = [], {}
    for name, events in sizes.items():
        sources.append(
            SimpleNamespace(
                name=name,
                sampling=SimpleNamespace(batch_size=batch_size),
                data=SimpleNamespace(drop_last=drop_last),
            )
        )
        loaders[name] = _fake_loader(events if isinstance(events, list) else [events])

    return SimpleNamespace(
        dataloaders=loaders,
        sources=sources,
        config=SimpleNamespace(mixing=SimpleNamespace(total_batch_size=total_batch_size)),
    )


def _trainer_with(
    builder: Any,
    *,
    num_training_batches: float = float("inf"),
    num_val_batches: float = float("inf"),
    sanity_checking: bool = False,
    val_builder: Any = None,
) -> Any:
    builders = {"train": builder, "val": val_builder if val_builder is not None else builder}
    datamodule = SimpleNamespace(builder=lambda stage: builders[stage])
    return SimpleNamespace(
        datamodule=datamodule,
        max_epochs=-1,
        max_steps=-1,
        num_training_batches=num_training_batches,
        num_val_batches=num_val_batches,
        num_sanity_val_batches=2,
        sanity_checking=sanity_checking,
        current_epoch=0,
        fit_loop=SimpleNamespace(max_batches=num_training_batches, epoch_loop=SimpleNamespace(max_steps=-1)),
    )


def _bar_with(trainer: Any, *, enabled: bool = True) -> CustomRichProgressBar:
    bar = CustomRichProgressBar(epoch_progress_bar=enabled)
    bar._trainer = trainer
    return bar


def test_the_epoch_length_is_the_event_count_over_the_batch_size() -> None:
    """The plan holds exact counts, so this is arithmetic rather than an estimate."""
    bar = _bar_with(_trainer_with(_fake_builder({"jetclass": 5_000_000}, total_batch_size=4096)))

    assert bar._epoch_batches("train") == math.ceil(5_000_000 / 4096) == 1221
    assert bar.total_train_batches == 1221.0


def test_a_dropped_last_batch_rounds_down() -> None:
    bar = _bar_with(_trainer_with(_fake_builder({"a": 1000}, total_batch_size=256, drop_last=True)))
    assert bar._epoch_batches("train") == 3

    bar = _bar_with(_trainer_with(_fake_builder({"a": 1000}, total_batch_size=256, drop_last=False)))
    assert bar._epoch_batches("train") == 4


def test_a_per_source_batch_size_wins_over_the_mixing_total() -> None:
    builder = _fake_builder({"a": 800}, batch_size=100, total_batch_size=4096)
    assert _bar_with(_trainer_with(builder))._epoch_batches("train") == 8


def test_every_worker_ends_its_slice_with_a_short_batch() -> None:
    """A worker batches its own slice, so dividing the sum would be one batch per worker too low."""
    builder = _fake_builder({"a": [100, 100, 100]}, total_batch_size=64)

    assert _bar_with(_trainer_with(builder))._epoch_batches("train") == 6
    assert math.ceil(300 / 64) == 5


def test_the_plan_is_already_this_ranks_slice() -> None:
    """Lightning's world size must not be divided out again: the plan is cut before the build."""
    builder = _fake_builder({"a": 1024}, total_batch_size=128)
    assert _bar_with(_trainer_with(builder))._epoch_batches("train") == 8


def test_several_sources_leave_the_epoch_length_unknown() -> None:
    """The epoch then ends on the combine mode rather than on a sum, so the bar must not guess."""
    bar = _bar_with(_trainer_with(_fake_builder({"a": 100, "b": 200}, total_batch_size=10)))

    assert bar._epoch_batches("train") is None
    assert bar.total_train_batches == float("inf")


def test_an_unbuilt_loader_leaves_the_epoch_length_unknown() -> None:
    def raising(stage: str):
        raise RuntimeError("CombinedSourcesBuilder.build() must be called first")

    trainer = _trainer_with(_fake_builder({"a": 10}))
    trainer.datamodule.builder = raising
    bar = _bar_with(trainer)

    assert bar._epoch_batches("train") is None


def test_a_loader_with_no_plan_leaves_the_epoch_length_unknown() -> None:
    builder = _fake_builder({"a": 1000}, total_batch_size=100)
    builder.dataloaders["a"].dataset.worker_iterators_df = None

    assert _bar_with(_trainer_with(builder))._epoch_batches("train") is None


def test_the_validation_bar_gets_its_length_from_the_val_loader() -> None:
    """Lightning has none to give it, and the val loader is a different length from the train one."""
    train = _fake_builder({"a": 5_000_000}, total_batch_size=4096)
    val = _fake_builder({"a": 500_000}, total_batch_size=4096)
    bar = _bar_with(_trainer_with(train, val_builder=val))

    assert bar.total_val_batches_current_dataloader == float(math.ceil(500_000 / 4096))
    assert bar.total_val_batches_current_dataloader != bar.total_train_batches


def test_lightning_wins_for_validation_too_when_it_knows_the_length() -> None:
    """`limit_val_batches` caps the loop, and that cap beats anything the loader reports."""
    builder = _fake_builder({"a": 500_000}, total_batch_size=4096)
    bar = _bar_with(_trainer_with(builder, num_val_batches=32.0))

    assert bar.total_val_batches_current_dataloader == 32.0


def test_the_knob_off_leaves_the_validation_bar_to_lightning() -> None:
    builder = _fake_builder({"a": 500_000}, total_batch_size=4096)
    bar = _bar_with(_trainer_with(builder), enabled=False)

    assert bar.total_val_batches_current_dataloader == float("inf")


def test_the_sanity_check_keeps_the_length_lightning_gives_it() -> None:
    """It runs `num_sanity_val_steps` batches, not the whole loop, so the loader must not answer."""
    builder = _fake_builder({"a": 500_000}, total_batch_size=4096)
    bar = _bar_with(_trainer_with(builder, sanity_checking=True))

    assert bar.total_val_batches_current_dataloader == 2


def test_each_stage_says_once_why_its_bar_is_open_ended() -> None:
    bar = _bar_with(_trainer_with(_fake_builder({"a": 100, "b": 200}, total_batch_size=10)))

    assert bar.total_train_batches == float("inf")
    assert bar.total_val_batches_current_dataloader == float("inf")
    assert bar._epoch_length_warned == {"train", "val"}


def test_the_knob_off_leaves_lightning_in_charge_of_the_train_bar() -> None:
    builder = _fake_builder({"a": 5_000_000}, total_batch_size=4096)
    bar = _bar_with(_trainer_with(builder), enabled=False)

    assert bar.total_train_batches == float("inf")


def test_lightning_wins_when_it_already_knows_the_length() -> None:
    """`limit_train_batches` caps the epoch, and that cap beats anything the sources report."""
    builder = _fake_builder({"a": 5_000_000}, total_batch_size=4096)
    bar = _bar_with(_trainer_with(builder, num_training_batches=64.0))

    assert bar.total_train_batches == 64.0


def test_the_batch_count_shows_a_total_when_there_is_one() -> None:
    column = BatchesProcessedColumn(style="white")

    assert column.render(SimpleNamespace(completed=17, total=None)).plain == "17"
    assert column.render(SimpleNamespace(completed=17, total=float("inf"))).plain == "17"
    assert column.render(SimpleNamespace(completed=17, total=1221)).plain == "17/1221"


def test_the_stage_eta_needs_a_total_to_subtract_from() -> None:
    """Without a loop length there is nothing to count down to, and it says so."""
    column = RemainingEpochColumn(style="white")

    assert column.render(SimpleNamespace(finished=False, time_remaining=None)).plain == "?"  # type: ignore[arg-type]
    assert column.render(SimpleNamespace(finished=True, time_remaining=0.0)).plain == "Done"  # type: ignore[arg-type]
    assert column.render(SimpleNamespace(finished=False, time_remaining=754.0)).plain == "0:12:34"  # type: ignore[arg-type]


def test_the_run_countdown_ignores_the_task_it_is_rendered_next_to() -> None:
    """It counts whole epochs down to the end of the run, which no single task measures."""
    column = RemainingTimeColumn(style="white")

    assert column.render(None).plain == "?"

    column.set_remaining_time(754.0, 3)
    assert column.render(None).plain == "0:12:34"

    # an unbounded run has no last epoch, so there is nothing to count down to
    column.set_remaining_time(None, 4)
    assert column.render(None).plain == "?"


def test_the_run_clock_is_the_wall_clock_of_the_run() -> None:
    column = TotalTimeColumn(style="white")
    column.start_time = time.time() - 754.0

    assert column.render(None).plain == "0:12:34"


def test_the_epoch_label_is_not_padded() -> None:
    """Lightning pads it out to the width of "Validation", which is a gap in front of the bar."""
    bar = CustomRichProgressBar()
    bar._trainer = _fake_trainer(-1)

    assert bar._get_train_description(0) == "Epoch 0"
    assert not bar._get_train_description(0).endswith(" ")


def test_validation_batches_feed_the_same_two_rates(monkeypatch) -> None:
    """Validation moves the same jets through the model, so it has a throughput to report."""
    monkeypatch.setattr(RichProgressBar, "on_validation_batch_end", lambda *args, **kwargs: None)
    bar = CustomRichProgressBar(tokens_sample_every=2)

    tokens: list[int] = []
    objects: list[int] = []
    monkeypatch.setattr(bar.tokens_column, "add", tokens.append)
    monkeypatch.setattr(bar.objects_column, "add", objects.append)

    lengths = [10, 20, 30]
    batch = _batch({"part": _varlen_modality(lengths)})
    for index in range(2):
        bar.on_validation_batch_end(None, None, None, batch, index)  # type: ignore[arg-type]

    assert tokens == [2 * sum(lengths)]
    assert objects == [2 * len(lengths)]


def test_a_stage_boundary_drops_the_windows(monkeypatch) -> None:
    """Validation runs without a backward pass, so its rate must not be blended with training's."""
    monkeypatch.setattr(RichProgressBar, "on_train_batch_end", lambda *args, **kwargs: None)
    monkeypatch.setattr(RichProgressBar, "on_validation_start", lambda *args, **kwargs: None)
    bar = CustomRichProgressBar(tokens_sample_every=1)

    batch = _batch({"part": _varlen_modality([10, 20])})
    for index in range(2):
        bar.on_train_batch_end(None, None, None, batch, index)  # type: ignore[arg-type]
    assert "-" not in bar.tokens_column.render(None).plain

    bar.on_validation_start(None, None)  # type: ignore[arg-type]
    assert "-" in bar.tokens_column.render(None).plain
    assert "-" in bar.objects_column.render(None).plain


def test_a_partial_interval_does_not_cross_a_stage_boundary(monkeypatch) -> None:
    """The batches held back for the next read belong to the stage that produced them."""
    monkeypatch.setattr(RichProgressBar, "on_train_batch_end", lambda *args, **kwargs: None)
    monkeypatch.setattr(RichProgressBar, "on_validation_start", lambda *args, **kwargs: None)
    bar = CustomRichProgressBar(tokens_sample_every=8)

    bar.on_train_batch_end(None, None, None, _batch({"part": _varlen_modality([10])}), 0)  # type: ignore[arg-type]
    assert len(bar._pending_tokens) == 1

    bar.on_validation_start(None, None)  # type: ignore[arg-type]
    assert not bar._pending_tokens
    assert bar._pending_objects == 0


def test_lightning_gets_no_columns_because_the_panel_draws_the_display() -> None:
    """Its one-line task table is what the panel replaces, so there is nothing to put in it."""
    bar = CustomRichProgressBar(epoch_progress_bar=True)

    assert bar.configure_columns(_fake_trainer(-1)) == []


def test_the_panel_is_what_rich_asks_for_on_every_refresh(monkeypatch) -> None:
    """Lightning builds the `Progress` itself, so the panel is hung on Rich's renderable hook."""
    bar = CustomRichProgressBar(epoch_progress_bar=True)
    live = SimpleNamespace(_get_renderable=None)
    progress = SimpleNamespace(live=live, tasks=[])

    def fake_init(self, trainer):
        self.progress = progress

    monkeypatch.setattr(RichProgressBar, "_init_progress", fake_init)
    bar._init_progress(_fake_trainer(8))

    assert live._get_renderable == bar.render_panel
    assert bar.max_epochs == 8


def test_only_the_loops_that_are_running_get_a_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lightning leaves every finished validation task in place, hidden rather than removed."""
    bar = CustomRichProgressBar(epoch_progress_bar=True)
    shown = SimpleNamespace(visible=True)
    bar.progress = SimpleNamespace(tasks=[shown, SimpleNamespace(visible=False)])  # type: ignore[assignment]
    bar._trainer = _fake_trainer(8)

    rendered: dict[str, Any] = {}
    monkeypatch.setattr(
        bar.panel, "render", lambda tasks, metrics, title, bounded_run: rendered.update(tasks=tasks, title=title)
    )
    bar.render_panel()

    assert rendered["tasks"] == [shown]
    assert rendered["title"] == "SeeSawML"


def test_the_panel_is_titled_for_the_experiment() -> None:
    bar = CustomRichProgressBar()
    trainer = _fake_trainer(8)
    trainer.datamodule = SimpleNamespace(dl_name="jetclass")
    bar._trainer = trainer

    assert bar.panel_title == "SeeSawML - jetclass"


def test_the_metrics_reach_the_panel_and_the_countdown_is_set_once_an_epoch(monkeypatch: pytest.MonkeyPatch) -> None:
    bar = CustomRichProgressBar()
    trainer = _fake_trainer(8)
    trainer.current_epoch = 2
    bar._trainer = trainer
    bar.max_epochs = 8
    bar.epoch_durations.append(60.0)

    logged = {"loss": 0.5, "v_num": 7}
    # through the fixture, so the base class gets its own `get_metrics` back for every later test
    monkeypatch.setattr(RichProgressBar, "get_metrics", lambda self, *args, **kwargs: dict(logged))
    metrics = bar.get_metrics(None, None)

    # `v_num` is the logger's version, which is not a number anyone watches while training
    assert metrics == {"loss": 0.5}
    assert bar.metrics == {"loss": 0.5}
    assert bar.panel.run_remaining.current_epoch == 2
    assert bar.panel.run_remaining.remaining_delta == 5 * 60.0


def test_the_redraw_is_paced_by_the_refresh_rate(monkeypatch) -> None:
    """Lightning redraws on the spot at every batch end, and a redraw of the panel is not free."""
    drawn: list[bool] = []
    monkeypatch.setattr(RichProgressBar, "refresh", lambda self, hard=False: drawn.append(hard))
    bar = CustomRichProgressBar(refresh_rate=10)

    clock = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    bar.refresh()
    clock[0] += 0.02
    bar.refresh()
    clock[0] += 0.02
    bar.refresh()

    # three batches inside one tenth of a second draw once, not three times
    assert drawn == [False]

    clock[0] += 0.1
    bar.refresh()
    assert drawn == [False, False]


def test_a_hard_redraw_is_never_skipped(monkeypatch) -> None:
    """The caller only asks for one when the display would otherwise be left wrong."""
    drawn: list[bool] = []
    monkeypatch.setattr(RichProgressBar, "refresh", lambda self, hard=False: drawn.append(hard))
    bar = CustomRichProgressBar(refresh_rate=10)

    monkeypatch.setattr(time, "monotonic", lambda: 100.0)
    bar.refresh()
    bar.refresh(hard=True)

    assert drawn == [False, True]


def test_the_batch_that_finishes_a_loop_is_always_drawn(monkeypatch) -> None:
    """Its row is hidden when the loop ends, so a skipped frame would freeze the bar one batch short."""
    drawn: list[bool] = []
    monkeypatch.setattr(RichProgressBar, "refresh", lambda self, hard=False: drawn.append(hard))
    monkeypatch.setattr(time, "monotonic", lambda: 100.0)

    bar = CustomRichProgressBar(refresh_rate=10)
    bar._enabled = True
    task = SimpleNamespace(total=1224.0)
    bar.progress = SimpleNamespace(tasks=[task], update=lambda *args, **kwargs: None)  # type: ignore[assignment]

    # a first redraw to start the clock, so the two that follow are inside one window
    bar.refresh()
    drawn.clear()

    bar._update(TaskID(0), 1223)
    bar._update(TaskID(0), 1224)

    # the batch before last is paced away, the one that reaches the total is not
    assert drawn == [True]


def test_an_open_ended_loop_has_no_batch_to_force_a_redraw_on(monkeypatch) -> None:
    """With no length there is nothing to reach, so the pace applies to every batch of it."""
    drawn: list[bool] = []
    monkeypatch.setattr(RichProgressBar, "refresh", lambda self, hard=False: drawn.append(hard))
    monkeypatch.setattr(time, "monotonic", lambda: 100.0)

    bar = CustomRichProgressBar(refresh_rate=10)
    bar._enabled = True
    bar.progress = SimpleNamespace(tasks=[SimpleNamespace(total=float("inf"))], update=lambda *args, **kwargs: None)  # type: ignore[assignment]

    bar._update(TaskID(0), 5000)

    assert drawn == [False]
