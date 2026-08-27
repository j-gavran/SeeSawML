import awkward as ak
import numpy as np
import pytest

from seesawml.preprocessing.source_processors import ColumnLabelProcessor


def _arrays() -> ak.Array:
    return ak.Array(
        {
            "is_signal": np.array([1, 0, 1, 0], dtype=np.int64),
            "label_a": np.array([1, 0, 0, 0], dtype=np.int32),
            "label_b": np.array([0, 1, 0, 1], dtype=np.int32),
            "label_c": np.array([0, 0, 1, 0], dtype=np.int32),
            "pt": np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32),
        }
    )


def test_field_becomes_y_and_is_dropped() -> None:
    out = ColumnLabelProcessor(field="is_signal").run(_arrays())["arrays"]

    assert out["y"].tolist() == [1, 0, 1, 0]
    assert str(out["y"].type) == "4 * int64"
    assert "is_signal" not in out.fields
    assert "pt" in out.fields


def test_field_is_kept_with_drop_source_false() -> None:
    out = ColumnLabelProcessor(field="is_signal", drop_source=False).run(_arrays())["arrays"]
    assert "is_signal" in out.fields


def test_one_hot_fields_become_the_argmax() -> None:
    processor = ColumnLabelProcessor(one_hot_fields=["label_a", "label_b", "label_c"])
    out = processor.run(_arrays())["arrays"]

    assert out["y"].tolist() == [0, 1, 2, 1]
    assert not {"label_a", "label_b", "label_c"} & set(out.fields)


def test_value_map_renumbers_and_rejects_unknown_values() -> None:
    out = ColumnLabelProcessor(field="is_signal", value_map={0: 5, 1: 7}).run(_arrays())["arrays"]
    assert out["y"].tolist() == [7, 5, 7, 5]

    with pytest.raises(ValueError, match="not in value_map"):
        ColumnLabelProcessor(field="is_signal", value_map={1: 0}).run(_arrays())


def test_offset_shifts_the_labels() -> None:
    out = ColumnLabelProcessor(field="is_signal", value_map={0: 1, 1: 0}, offset=10).run(_arrays())["arrays"]
    assert out["y"].tolist() == [10, 11, 10, 11]


def test_exactly_one_source_is_required() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        ColumnLabelProcessor()

    with pytest.raises(ValueError, match="exactly one"):
        ColumnLabelProcessor(field="is_signal", one_hot_fields=["label_a", "label_b"])

    with pytest.raises(ValueError, match="at least two"):
        ColumnLabelProcessor(one_hot_fields=["label_a"])


def test_missing_column_raises() -> None:
    with pytest.raises(RuntimeError, match="not in arrays"):
        ColumnLabelProcessor(field="nope").run(_arrays())


def test_one_hot_row_without_a_column_raises() -> None:
    arrays = ak.Array({"is_a": [1, 0, 0], "is_b": [0, 1, 0]})

    with pytest.raises(ValueError, match="every row must set one column"):
        ColumnLabelProcessor(one_hot_fields=["is_a", "is_b"]).run(arrays)
