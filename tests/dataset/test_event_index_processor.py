import awkward as ak
import numpy as np
import pytest

from f9columnar.ml.stage_split import StageSplitProcessor

from seesawml.preprocessing.source_processors import EventIndexProcessor


def _run(processor: EventIndexProcessor, start: int, n_events: int) -> ak.Array:
    processor.reports = {"start": start}
    return processor.run(ak.Array({"pt": np.ones(n_events, dtype=np.float32)}))["arrays"]


def test_index_continues_across_chunks_of_one_file() -> None:
    processor = EventIndexProcessor()

    first = _run(processor, 0, 4)
    second = _run(processor, 4, 3)

    assert first["event_index"].tolist() == [0, 1, 2, 3]
    assert second["event_index"].tolist() == [4, 5, 6]
    assert str(first["event_index"].type) == "4 * int64"


def test_custom_field_name() -> None:
    assert "idx" in _run(EventIndexProcessor(field="idx"), 10, 2).fields


def test_missing_start_raises() -> None:
    processor = EventIndexProcessor()
    processor.reports = {}

    with pytest.raises(RuntimeError, match="reports"):
        processor.run(ak.Array({"pt": np.ones(2, dtype=np.float32)}))


def test_stage_split_on_the_index_partitions_every_event() -> None:
    arrays = _run(EventIndexProcessor(), 0, 100)

    kept = []
    for stage in ("train", "val", "test"):
        splitter = StageSplitProcessor(stage=stage, branch="event_index", divisor=10)
        kept.append(splitter.run(arrays)["arrays"]["event_index"].tolist())

    assert sorted(kept[0] + kept[1] + kept[2]) == list(range(100))
    assert len(kept[0]) == 80
    assert len(kept[1]) == 10
    assert len(kept[2]) == 10
