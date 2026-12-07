import glob
from pathlib import Path
from typing import Any

import awkward as ak
import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import uproot
from f9columnar.utils.pile_shuffler import BUCKETS, COMPLETE, PileShuffler
from omegaconf import OmegaConf
from seesawml.preprocessing.hdf5_converter import convert_to_hdf5

N_EVENTS = 2000
MAX_JETS = 5
N_PILES = 4
LABELS = ["bkg", "sig"]

# two files, every event knows its global index so the piles can be checked against the input
FILE_SLICES = [slice(0, 1200), slice(1200, N_EVENTS)]
EVENT_NUMBER = np.arange(N_EVENTS, dtype=np.int64)
LABEL = (EVENT_NUMBER % 2).astype(np.int32)
N_JETS = EVENT_NUMBER % (MAX_JETS + 1)
JET_PT = np.zeros((N_EVENTS, MAX_JETS), dtype=np.float32)
JET_ETA = np.zeros((N_EVENTS, MAX_JETS), dtype=np.float32)
for _event in range(N_EVENTS):
    for _jet in range(N_JETS[_event]):
        JET_PT[_event, _jet] = 1.0 + _jet + 0.5 * (_event % 7)
        JET_ETA[_event, _jet] = 0.1 * (_jet + 1)


def _jagged(values: np.ndarray, rows: slice = slice(0, N_EVENTS)) -> list[list[float]]:
    out = []
    for event in range(N_EVENTS)[rows]:
        out.append(values[event, : N_JETS[event]].tolist())
    return out


def _write_parquet(in_dir: Path) -> None:
    for part, rows in enumerate(FILE_SLICES):
        table = pa.table(
            {
                "eventNumber": pa.array(EVENT_NUMBER[rows].tolist(), pa.int64()),
                "label": pa.array(LABEL[rows].tolist(), pa.int32()),
                "jet_pt": pa.array(_jagged(JET_PT, rows), pa.list_(pa.float32())),
                "jet_eta": pa.array(_jagged(JET_ETA, rows), pa.list_(pa.float32())),
            }
        )
        pq.write_table(table, in_dir / f"events_{part}.parquet", row_group_size=256)


def _write_padded_hdf5(in_dir: Path) -> None:
    for part, rows in enumerate(FILE_SLICES):
        with h5py.File(in_dir / f"events_{part}.h5", "w") as handle:
            handle["eventNumber"] = EVENT_NUMBER[rows]
            handle["label"] = LABEL[rows]
            handle["jet_pt"] = JET_PT[rows]
            handle["jet_eta"] = JET_ETA[rows]


def _write_structured_hdf5(in_dir: Path) -> None:
    for part, rows in enumerate(FILE_SLICES):
        jets = np.zeros((rows.stop - rows.start, MAX_JETS), dtype=[("pt", "f4"), ("eta", "f4"), ("valid", "?")])
        jets["pt"] = JET_PT[rows]
        jets["eta"] = JET_ETA[rows]
        jets["valid"] = JET_PT[rows] != 0

        with h5py.File(in_dir / f"events_{part}.h5", "w") as handle:
            handle["eventNumber"] = EVENT_NUMBER[rows]
            handle["label"] = LABEL[rows]
            handle["jets"] = jets


def _write_3d_hdf5(in_dir: Path) -> None:
    for part, rows in enumerate(FILE_SLICES):
        with h5py.File(in_dir / f"events_{part}.h5", "w") as handle:
            handle["eventNumber"] = EVENT_NUMBER[rows]
            handle["label"] = LABEL[rows]
            handle["pf"] = np.stack([JET_PT[rows], JET_ETA[rows]], axis=-1)


def _write_hdfstore(in_dir: Path) -> None:
    for part, rows in enumerate(FILE_SLICES):
        columns: dict[str, np.ndarray] = {"eventNumber": EVENT_NUMBER[rows], "label": LABEL[rows]}
        for slot in range(MAX_JETS):
            columns[f"pt_{slot}"] = JET_PT[rows, slot]
            columns[f"eta_{slot}"] = JET_ETA[rows, slot]

        pd.DataFrame(columns).to_hdf(in_dir / f"events_{part}.h5", key="table", format="table")


def _write_npz(in_dir: Path) -> None:
    for part, rows in enumerate(FILE_SLICES):
        np.savez(
            in_dir / f"events_{part}.npz",
            eventNumber=EVENT_NUMBER[rows],
            label=LABEL[rows],
            X=np.stack([JET_PT[rows], JET_ETA[rows]], axis=-1),
        )


def _write_root(in_dir: Path) -> None:
    for part, rows in enumerate(FILE_SLICES):
        with uproot.recreate(in_dir / f"events_{part}.root") as handle:
            handle["tree"] = {
                "eventNumber": EVENT_NUMBER[rows],
                "label": LABEL[rows],
                "jet_pt": ak.Array(_jagged(JET_PT, rows)),
                "jet_eta": ak.Array(_jagged(JET_ETA, rows)),
            }


PADDED_LAYOUT = {
    "flat": {"eventNumber": "eventNumber", "label": "label"},
    "jagged": {
        "jets": {
            "datasets": {"jet_pt": "jet_pt", "jet_eta": "jet_eta"},
            "mask": {"kind": "nonzero", "column": "jet_pt"},
        }
    },
}
STRUCTURED_LAYOUT = {
    "flat": {"eventNumber": "eventNumber", "label": "label"},
    "jagged": {"jets": {"dataset": "jets", "prefix": "jet_", "mask": {"kind": "field", "column": "valid"}}},
}
POSITIONAL_LAYOUT = {
    "flat": {"eventNumber": "eventNumber", "label": "label"},
    "jagged": {
        "jets": {"dataset": "pf", "columns": ["jet_pt", "jet_eta"], "mask": {"kind": "nonzero", "column": "jet_pt"}}
    },
}
NPZ_LAYOUT = {
    "flat": {"eventNumber": "eventNumber", "label": "label"},
    "jagged": {
        "jets": {"dataset": "X", "columns": ["jet_pt", "jet_eta"], "mask": {"kind": "nonzero", "column": "jet_pt"}}
    },
}
HDFSTORE_LAYOUT = {
    "flat": {"eventNumber": "eventNumber", "label": "label"},
    "jagged": {"jets": {"regex": r"^(pt|eta)_(\d+)$", "prefix": "jet_", "mask": {"kind": "nonzero", "column": "pt"}}},
}

# reader name -> (writer, glob, key, layout)
INPUTS: dict[str, tuple[Any, str, str | None, dict[str, Any] | None]] = {
    "parquet": (_write_parquet, "*.parquet", None, None),
    "hdf5_padded": (_write_padded_hdf5, "*.h5", None, PADDED_LAYOUT),
    "hdf5_structured": (_write_structured_hdf5, "*.h5", None, STRUCTURED_LAYOUT),
    "hdf5_3d": (_write_3d_hdf5, "*.h5", None, POSITIONAL_LAYOUT),
    "hdfstore": (_write_hdfstore, "*.h5", "table", HDFSTORE_LAYOUT),
    "npz": (_write_npz, "*.npz", None, NPZ_LAYOUT),
    "root": (_write_root, "*.root", "tree", None),
}


def _config(
    reader: str,
    paths: list[str],
    key: str | None,
    layout: dict[str, Any] | None,
    num_workers: int,
    chain_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    graph: dict[str, Any] = {
        "chain": ["CheckpointProcessor", "ColumnLabelProcessor", "PileWriterProcessor"],
        "CheckpointProcessor": {"name": "input"},
        "ColumnLabelProcessor": {"field": "label"},
        "PileWriterProcessor": {
            "n_piles": N_PILES,
            "default_chunk_shape": 16,
            "pile_assignment": "random",
            "varlen": True,
            "enforce_varlen_max_length": True,
            "append": True,
        },
    }
    graph.update(chain_extra or {})

    data: dict[str, Any] = {"reader": reader, "paths": paths}
    if key is not None:
        data["key"] = key
    if layout is not None:
        data["layout"] = layout

    return {
        "name": "test_readers",
        "convert_config": {
            "step_size": 128,
            "num_workers": num_workers,
            "step_size_split": True,
            "n_piles": N_PILES,
            "chunk_shape": 16,
            "pile_assignment": "random",
            "use_varlen": True,
            "enforce_varlen_max_length": True,
            "filter_file_name": None,
        },
        "labels": LABELS,
        "flat": {"output": ["eventNumber"], "extra_input": ["label"], "extra_output": ["y", "source_id"]},
        "jagged": {"jets": {"output": ["jet_pt", "jet_eta"], "max_length": MAX_JETS, "pad_value": 0.0}},
        "enforce_types": {},
        "scale": {},
        "processors": {"start_graph": graph},
        "sources": [{"name": "src", "id": 0, "data": data, "processors": {"start_graph": graph}}],
    }


def _convert(tmp_path: Path, name: str, num_workers: int, **kwargs: Any) -> Path:
    writer, pattern, key, layout = INPUTS[name]
    reader = "hdf5" if name.startswith("hdf5") else name

    in_dir = tmp_path / f"in_{name}_{num_workers}"
    in_dir.mkdir(parents=True)
    writer(in_dir)

    out_dir = tmp_path / f"out_{name}_{num_workers}"
    out_dir.mkdir(parents=True)

    cfg = OmegaConf.create(_config(reader, [str(in_dir / pattern)], key, layout, num_workers, **kwargs))
    convert_to_hdf5(cfg, output_root=str(out_dir))
    return out_dir / "src"


def _read_piles(source_dir: Path) -> tuple[list[int], list[int], list[list[float]], list[list[float]]]:
    numbers, labels, pts, etas = [], [], [], []
    for pile in sorted(glob.glob(str(source_dir / "p*.hdf5"))):
        with h5py.File(pile, "r") as handle:
            numbers.extend(handle["events"]["eventNumber"][:].tolist())
            labels.extend(handle["events"]["y"][:].tolist())
            counts = np.diff(handle["jets_culens"][:])
            pts.extend(ak.unflatten(handle["jets"]["jet_pt"][:], counts).tolist())
            etas.extend(ak.unflatten(handle["jets"]["jet_eta"][:], counts).tolist())

    return numbers, labels, pts, etas


def _assert_piles_match_input(source_dir: Path) -> None:
    numbers, labels, pts, etas = _read_piles(source_dir)
    assert len(glob.glob(str(source_dir / "p*.hdf5"))) == N_PILES
    assert sorted(numbers) == EVENT_NUMBER.tolist()

    order = np.argsort(numbers)
    assert [labels[i] for i in order] == LABEL.tolist()
    assert [pts[i] for i in order] == _jagged(JET_PT)
    for i, expected in zip(order, _jagged(JET_ETA)):
        assert etas[i] == pytest.approx(expected)


@pytest.mark.parametrize("num_workers", [0, 2])
@pytest.mark.parametrize("name", list(INPUTS))
def test_every_reader_writes_the_same_piles(tmp_path: Path, name: str, num_workers: int) -> None:
    _assert_piles_match_input(_convert(tmp_path, name, num_workers))


def test_sources_with_the_same_output_share_the_piles(tmp_path: Path) -> None:
    parquet_dir, npz_dir = tmp_path / "parquet", tmp_path / "npz"
    parquet_dir.mkdir()
    npz_dir.mkdir()
    _write_parquet(parquet_dir)
    _write_npz(npz_dir)

    cfg_dct = _config("parquet", [str(parquet_dir / "*.parquet")], None, None, 0)
    npz_source = {
        "name": "npz_src",
        "id": 1,
        "output": "shared",
        "data": {"reader": "npz", "paths": [str(npz_dir / "*.npz")], "layout": NPZ_LAYOUT},
        "processors": cfg_dct["sources"][0]["processors"],
    }
    cfg_dct["sources"][0]["output"] = "shared"
    cfg_dct["sources"].append(npz_source)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    convert_to_hdf5(OmegaConf.create(cfg_dct), output_root=str(out_dir))

    assert sorted(p.name for p in out_dir.iterdir()) == ["shared"]
    numbers, _, _, _ = _read_piles(out_dir / "shared")
    assert sorted(numbers) == sorted(EVENT_NUMBER.tolist() * 2)

    source_ids = []
    for pile in sorted(glob.glob(str(out_dir / "shared" / "p*.hdf5"))):
        with h5py.File(pile, "r") as handle:
            source_ids.extend(handle["events"]["source_id"][:].tolist())
    assert sorted(set(source_ids)) == [0, 1]


def test_second_convert_replaces_the_fold_piles(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    _write_parquet(in_dir)

    cfg = _config("parquet", [str(in_dir / "*.parquet")], None, None, 0)
    cfg["processors"]["start_graph"]["PileWriterProcessor"].update({"kfolds_modulo": 2, "kfolds_field": "eventNumber"})

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    # the writer appends, so the second run must start from empty fold directories
    for _ in range(2):
        convert_to_hdf5(OmegaConf.create(cfg), output_root=str(out_dir))

    numbers = []
    for fold in range(2):
        numbers.extend(_read_piles(out_dir / "src" / f"fold_{fold}")[0])

    assert sorted(numbers) == EVENT_NUMBER.tolist()


@pytest.mark.parametrize("kfolds", [False, True])
def test_conversion_mixes_the_piles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kfolds: bool) -> None:
    """Every pile ends with a share of every pile the writer wrote, and every fold keeps its own events."""
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    _write_parquet(in_dir)

    folders = [f"fold_{fold}" for fold in range(2)] if kfolds else ["."]
    piles: dict[bool, dict[str, list[set[int]]]] = {}
    for mix in (False, True):
        cfg = _config("parquet", [str(in_dir / "*.parquet")], None, None, 0)
        if kfolds:
            writer = cfg["processors"]["start_graph"]["PileWriterProcessor"]
            writer.update({"kfolds_modulo": 2, "kfolds_field": "eventNumber"})

        out_dir = tmp_path / f"out_{mix}"
        out_dir.mkdir()
        with monkeypatch.context() as patch:
            if not mix:
                patch.setattr(PileShuffler, "run", lambda self: None)  # the piles as the writer wrote them
            convert_to_hdf5(OmegaConf.create(cfg), output_root=str(out_dir))

        piles[mix] = {}
        for folder in folders:
            piles[mix][folder] = []
            for path in sorted(glob.glob(str(out_dir / "src" / folder / "p*.hdf5"))):
                with h5py.File(path, "r") as handle:
                    piles[mix][folder].append(set(handle["events"]["eventNumber"][:].tolist()))

    for folder in folders:
        written, mixed = piles[False][folder], piles[True][folder]
        assert set().union(*mixed) == set().union(*written)
        for pile in mixed:
            for old in written:
                assert pile & old


def test_conversion_clears_a_stopped_mix(tmp_path: Path) -> None:
    """A mix stopped in the gather leaves its buckets, which must not be gathered into the new piles."""
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    _write_parquet(in_dir)

    stale = tmp_path / "out" / "src" / BUCKETS
    stale.mkdir(parents=True)
    (stale / "p0.hdf5").write_text("a pile of an old conversion")
    (stale / COMPLETE).touch()

    cfg = _config("parquet", [str(in_dir / "*.parquet")], None, None, 0)
    convert_to_hdf5(OmegaConf.create(cfg), output_root=str(tmp_path / "out"))

    assert not stale.exists()
    _assert_piles_match_input(tmp_path / "out" / "src")


def test_hdf5_piles_are_not_an_input(tmp_path: Path) -> None:
    cfg = OmegaConf.create(_config("piles", [str(tmp_path / "*.hdf5")], None, None, 0))

    with pytest.raises(ValueError, match="piles"):
        convert_to_hdf5(cfg, output_root=str(tmp_path))


def test_reader_gated_processor_is_dropped_for_other_readers(tmp_path: Path) -> None:
    # LabelProcessor would fail on these file names, it only runs for the root reader
    gated = {
        "chain": ["CheckpointProcessor", "LabelProcessor", "ColumnLabelProcessor", "PileWriterProcessor"],
        "root_processors": ["LabelProcessor"],
        "LabelProcessor": {"labels": LABELS, "other_label": False},
    }
    _assert_piles_match_input(_convert(tmp_path, "parquet", 0, chain_extra=gated))


def test_event_index_reaches_the_stage_split(tmp_path: Path) -> None:
    """The re-split recipe of the docs: the loader gives `start`, so the index is per file."""
    chain_extra = {
        "chain": [
            "CheckpointProcessor",
            "EventIndexProcessor",
            "ColumnLabelProcessor",
            "StageSplitProcessor",
            "PileWriterProcessor",
        ],
        "EventIndexProcessor": {"field": "event_index"},
        "StageSplitProcessor": {
            "stage": "train",
            "branch": "event_index",
            "divisor": 2,
            "splits": {"train": [0], "val": [1]},
        },
    }
    out_dir = _convert(tmp_path, "parquet", 0, chain_extra=chain_extra)

    event_numbers, _, _, _ = _read_piles(out_dir)

    # the split keeps one half of the events, and the pipeline never raises for a missing `start`
    assert 0 < len(event_numbers) < N_EVENTS


def test_shared_output_without_append_is_refused(tmp_path: Path) -> None:
    """Two sources of one output write over each other unless every one of them appends."""
    in_dir = tmp_path / "in_shared"
    in_dir.mkdir(parents=True)
    _write_parquet(in_dir)

    out_dir = tmp_path / "out_shared"
    out_dir.mkdir(parents=True)

    config = _config("parquet", [str(in_dir / "*.parquet")], None, None, 0)
    graph = config["processors"]["start_graph"]
    first, second = dict(config["sources"][0]), dict(config["sources"][0])
    second["name"], second["id"] = "src_b", 1
    first["output"], second["output"] = "shared", "shared"
    config["sources"] = [first, second]

    convert_to_hdf5(OmegaConf.create(config), output_root=str(out_dir))
    assert (out_dir / "shared").is_dir()  # both sources append, so the conversion runs

    # the same configuration without `append` must stop before it writes anything
    graph["PileWriterProcessor"] = dict(graph["PileWriterProcessor"]) | {"append": False}
    out_again = tmp_path / "out_shared_2"
    out_again.mkdir(parents=True)

    with pytest.raises(ValueError, match="append"):
        convert_to_hdf5(OmegaConf.create(config), output_root=str(out_again))

    assert list(out_again.glob("**/p*.hdf5")) == []


def test_piles_reader_is_refused_before_the_output_is_touched(tmp_path: Path) -> None:
    in_dir = tmp_path / "in_piles"
    in_dir.mkdir(parents=True)
    _write_parquet(in_dir)

    out_dir = tmp_path / "out_piles"
    (out_dir / "src").mkdir(parents=True)
    keep = out_dir / "src" / "p0.hdf5"
    keep.write_bytes(b"not a pile, but it must survive")

    config = _config("parquet", [str(in_dir / "*.parquet")], None, None, 0)
    config["sources"][0]["data"]["reader"] = "piles"

    with pytest.raises(ValueError, match="reader 'piles'"):
        convert_to_hdf5(OmegaConf.create(config), output_root=str(out_dir))

    assert keep.read_bytes() == b"not a pile, but it must survive"
