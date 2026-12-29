import pickle
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import awkward as ak
import dill
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from seesawml.preprocessing import weights_2d as w2d
from seesawml.preprocessing.source_processors import Weights2DProcessor
from seesawml.preprocessing.weights_2d import WeightMap2D, Weights2DConfig, fit_weight_map
from seesawml.utils.constants import METADATA_MODALITY


def _map_2x2() -> WeightMap2D:
    return WeightMap2D(
        x_edges=np.array([10.0, 100.0, 1000.0]),
        y_edges=np.array([0.0, 1.0, 2.5]),
        tables={0: np.array([[1.0, 2.0], [3.0, 4.0]]), 1: np.array([[10.0, 20.0], [30.0, 40.0]])},
        abs_y=True,
    )


def test_map_bin_indices_edges_and_overflow() -> None:
    weight_map = _map_2x2()

    x = np.array([10.0, 99.9, 100.0, 5.0, 5000.0])
    y = np.array([0.0, 0.5, -1.5, 1.0, 99.0])
    i, j = weight_map.bin_indices(x, y)

    # a value on an edge starts the bin of that edge, under- and overflow take the boundary bins
    assert i.tolist() == [0, 0, 1, 0, 1]
    # `abs_y` folds the sign, so -1.5 lands in the second y bin
    assert j.tolist() == [0, 0, 1, 1, 1]


def test_map_signed_axis_without_abs() -> None:
    weight_map = WeightMap2D(
        x_edges=np.array([0.0, 1.0]),
        y_edges=np.array([-2.0, 0.0, 2.0]),
        tables={0: np.array([[1.0, 2.0]])},
    )

    # without `abs_y` the sign selects the bin
    assert weight_map.lookup(np.array([0.5, 0.5]), np.array([-1.0, 1.0]), np.array([0, 0])).tolist() == [1.0, 2.0]


def test_map_lookup_gathers_per_class_and_rejects_unknown_labels() -> None:
    weight_map = _map_2x2()

    x = np.array([50.0, 50.0, 500.0])
    y = np.array([0.5, 0.5, 2.0])
    labels = np.array([0, 1, 0])

    assert weight_map.lookup(x, y, labels).tolist() == [1.0, 10.0, 4.0]

    with pytest.raises(ValueError, match="no weight table"):
        weight_map.lookup(x, y, np.array([0, 2, 0]))


def test_map_survives_the_pickle_round_trip() -> None:
    weight_map = _map_2x2()
    restored = pickle.loads(pickle.dumps(weight_map))

    assert np.array_equal(restored.x_edges, weight_map.x_edges)
    assert np.array_equal(restored.tables[1], weight_map.tables[1])
    assert restored.lookup(np.array([50.0]), np.array([0.5]), np.array([1])).tolist() == [10.0]


def _config(**overrides: Any) -> Weights2DConfig:
    given: dict[str, Any] = {
        "x_field": "jet_pt",
        "y_field": "jet_eta",
        "x_min": 10.0,
        "x_max": 1000.0,
        "y_min": 0.0,
        "y_max": 2.5,
        "x_bins": 2,
        "y_bins": 1,
        "x_spacing": "log",
        "abs_y": True,
    }
    given.update(overrides)
    return Weights2DConfig(**given)


def test_config_edges_follow_the_axis_spacing() -> None:
    x_edges, y_edges = _config().edges()
    assert x_edges.tolist() == pytest.approx([10.0, 100.0, 1000.0])
    assert y_edges.tolist() == pytest.approx([0.0, 2.5])

    # a linear axis can be signed
    x_edges, y_edges = _config(x_spacing="linear", y_min=-2.5, y_bins=2, abs_y=False).edges()
    assert x_edges.tolist() == pytest.approx([10.0, 505.0, 1000.0])
    assert y_edges.tolist() == pytest.approx([-2.5, 0.0, 2.5])


def test_config_validates_the_axes() -> None:
    with pytest.raises(ValueError, match="x_spacing"):
        _config(x_spacing="sqrt")

    with pytest.raises(ValueError, match="x_min < x_max"):
        _config(x_min=1000.0, x_max=10.0)

    with pytest.raises(ValueError, match="log x spacing"):
        _config(x_min=0.0)

    with pytest.raises(ValueError, match="abs_y"):
        _config(y_min=-2.5, abs_y=True)

    with pytest.raises(ValueError, match="needs the key"):
        Weights2DConfig.from_raw({"x_field": "jet_pt", "y_field": "jet_eta"})

    with pytest.raises(ValueError, match="Unknown `weights_2d` key"):
        Weights2DConfig.from_raw(
            {"x_field": "a", "y_field": "b", "x_min": 1.0, "x_max": 2.0, "y_min": 0.0, "y_max": 1.0, "pt_bins": 2}
        )


def test_an_empty_groups_key_means_no_groups() -> None:
    ranges = {"x_min": 1.0, "x_max": 2.0, "y_min": 0.0, "y_max": 1.0}
    assert Weights2DConfig.from_raw({"x_field": "a", "y_field": "b", **ranges, "groups": None}).groups == {}


def test_fit_flat_target_equalizes_the_bins() -> None:
    # class 0: 90 events in the first x bin, 10 in the second
    counts = {0: np.array([[90.0], [10.0]])}
    weight_map, ess = fit_weight_map(counts, _config())

    table = weight_map.tables[0]
    # the weighted content of both bins is equal, and the mean per-event weight is one
    weighted = table[:, 0] * np.array([90.0, 10.0])
    assert weighted[0] == pytest.approx(weighted[1])
    assert (table[:, 0] * np.array([90.0, 10.0])).sum() / 100.0 == pytest.approx(1.0)
    # rare bins get a larger weight than crowded ones
    assert table[1, 0] > table[0, 0]
    assert 0 < ess[0] < 100.0


def test_fit_reference_target_matches_the_reference_class() -> None:
    counts = {
        0: np.array([[50.0], [50.0]]),
        1: np.array([[90.0], [10.0]]),
    }
    weight_map, _ = fit_weight_map(counts, _config(), target_label=0)

    # class 1 is reshaped to the spectrum of class 0: equal weighted content in both bins
    weighted = weight_map.tables[1][:, 0] * np.array([90.0, 10.0])
    assert weighted[0] == pytest.approx(weighted[1])
    # the reference class needs no reshaping, its weights are one
    assert weight_map.tables[0][:, 0].tolist() == pytest.approx([1.0, 1.0])


def test_fit_mean_target_matches_the_average_of_the_classes() -> None:
    # the average of the two spectra holds 70% in the first x bin, however many events each class has
    counts = {
        0: np.array([[50.0], [50.0]]),
        1: np.array([[900.0], [100.0]]),
    }
    weight_map, _ = fit_weight_map(counts, _config(target="mean"))

    for label, share in ((0, [0.5, 0.5]), (1, [0.9, 0.1])):
        assert (weight_map.tables[label][:, 0] * np.array(share)).tolist() == pytest.approx([0.7, 0.3])


def test_the_clip_is_the_percentile_of_all_events() -> None:
    counts = {0: np.random.default_rng(0).integers(0, 200, (12, 8)).astype(np.float64)}
    exact, _ = fit_weight_map(counts, _config(x_bins=12, y_bins=8, clip_percentile=100.0))
    clipped, _ = fit_weight_map(counts, _config(x_bins=12, y_bins=8, clip_percentile=90.0))

    per_event = np.repeat(exact.tables[0], counts[0].astype(np.int64).ravel())
    want = np.minimum(exact.tables[0], np.percentile(per_event, 90.0))
    occupied = counts[0] > 0
    assert clipped.tables[0][occupied] == pytest.approx(want[occupied] / np.average(want, weights=counts[0]))


def test_fit_clips_and_fills_empty_bins() -> None:
    counts = {0: np.array([[9998.0], [2.0], [0.0]])}
    weight_map, _ = fit_weight_map(counts, _config(x_bins=3, clip_percentile=90.0))

    table = weight_map.tables[0][:, 0]
    # the rare bin is clipped, so it cannot dominate, and the empty bin takes the clip value
    assert table[1] == pytest.approx(table[2])
    assert table[1] < (1.0 / 2.0) / (2.0 / 10000.0)  # far below the unclipped weight


def test_fit_suppresses_and_reports_bins_the_reference_class_never_occupied(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # class 1 has 20 events in the second x bin, where the reference class 0 has none
    counts = {
        0: np.array([[100.0], [0.0]]),
        1: np.array([[80.0], [20.0]]),
    }
    with caplog.at_level("WARNING"):
        weight_map, _ = fit_weight_map(counts, _config(), target_label=0)

    # the pseudocount keeps those events, with a strongly suppressed but positive weight
    table = weight_map.tables[1][:, 0]
    assert 0.0 < table[1] < 0.05 * table[0]
    assert "Class 1 suppresses 20.0% in target-empty bins" in caplog.text

    # the flat target has no reference class, so nothing is dropped and nothing is logged
    caplog.clear()
    with caplog.at_level("WARNING"):
        fit_weight_map(counts, _config())

    assert caplog.text == ""


def _batch(labels: list[int], x: list[float], y: list[float]) -> tuple[dict[str, Any], None]:
    metadata = {
        "y": torch.tensor(labels, dtype=torch.long),
        "jet_pt": torch.tensor(x, dtype=torch.float32),
        "jet_eta": torch.tensor(y, dtype=torch.float32),
    }
    return {METADATA_MODALITY: (None, metadata)}, None


class _Progress:
    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def add_task(self, *_args: Any, **_kwargs: Any) -> int:
        return 0

    def update(self, *_args: Any, **_kwargs: Any) -> None:
        pass


class _Builder:
    def __init__(self, batches: dict[str, list[tuple[dict[str, Any], None]]]) -> None:
        self.batches = batches

    def build_source_dataloader(self, source: Any) -> list[tuple[dict[str, Any], None]]:
        return self.batches[source.name]


def _run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    labels: list[str],
    batches: list[tuple[dict[str, Any], None]],
    **block: Any,
) -> dict[str, Any]:
    """Run `seesawml weights-2d` on the batches of one source, and return its pickle."""
    source = SimpleNamespace(name="src", source_id=0)

    dataset_config = OmegaConf.create(
        {
            "sources": [{"name": "src"}],
            "labels": labels,
            "weights_2d": {
                "x_field": "jet_pt",
                "y_field": "jet_eta",
                "x_min": 10.0,
                "x_max": 1000.0,
                "y_min": 0.0,
                "y_max": 2.5,
                "x_bins": 2,
                "y_bins": 1,
                "x_spacing": "log",
                "abs_y": True,
                **block,
            },
        }
    )
    config = SimpleNamespace(dataset_config=dataset_config, setup_dirs=lambda verbose=False: None)
    sources_config = SimpleNamespace(sources=[source])

    monkeypatch.setattr(w2d, "Configuration", SimpleNamespace(from_omegaconf=lambda _cfg: config))
    monkeypatch.setattr(
        w2d,
        "SourcesConfigBuilder",
        SimpleNamespace(from_config=lambda _cfg: SimpleNamespace(build=lambda: sources_config)),
    )
    monkeypatch.setattr(w2d, "apply_preprocessing_overrides", lambda *_args: None)
    monkeypatch.setattr(w2d, "ensure_processors_registered", lambda: None)
    monkeypatch.setattr(w2d, "StaticCombinedSourcesBuilder", lambda **_kwargs: _Builder({"src": batches}))
    monkeypatch.setattr(w2d, "get_batch_progress", _Progress)
    monkeypatch.setattr(w2d, "get_hash_key", lambda *_args, **_kwargs: "fixture")
    monkeypatch.setenv("ANALYSIS_ML_RESULTS_DIR", str(tmp_path))

    w2d._weights_2d_run(OmegaConf.create({}), Namespace(merge_source_ids=False))

    with open(tmp_path / "weights_2d" / "src_fixture.p", "rb") as handle:
        return dill.load(handle)


def test_weights_2d_run_writes_the_pickle(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    batches = [
        _batch([0, 0, 0, 1], [50.0, 60.0, 500.0, 50.0], [0.5, 0.4, 0.3, 1.5]),
        _batch([0, 1], [55.0, 700.0], [0.2, 2.0]),
    ]
    payload = _run(monkeypatch, tmp_path, ["sig", "bkg"], batches)

    weight_map = payload["weight_map"]
    assert sorted(weight_map.tables) == [0, 1]
    assert payload["counts"][0].sum() == 4.0
    assert payload["labels"] == ["sig", "bkg"]
    assert set(payload["ess"]) == {0, 1}


def test_classes_of_a_group_share_a_table(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # `top` holds label 1, between the two classes of the group, and `QCD_c` has no events
    labels = ["QCD_b", "top", "QCD_light", "QCD_c"]
    batches = [_batch([0, 0, 1, 1, 2, 2], [50.0, 500.0, 50.0, 500.0, 50.0, 50.0], [0.5] * 6)]
    groups = {"QCD": ["QCD_b", "QCD_light", "QCD_c"]}
    payload = _run(monkeypatch, tmp_path, labels, batches, groups=groups, target="QCD", clip_percentile=100.0)

    tables = payload["weight_map"].tables
    assert sorted(tables) == [0, 1, 2, 3]
    assert tables[0] is tables[2] is tables[3]

    # `top` gets the spectrum of the whole group, with three of its four events in the first x bin
    assert payload["labels"] == ["QCD", "top"]
    assert payload["counts"][0][:, 0].tolist() == [3.0, 1.0]
    assert tables[1][0, 0] / tables[1][1, 0] == pytest.approx(3.5 / 1.5)  # with the pseudocount of the target

    with pytest.raises(ValueError, match="'QCD_s' is not one of the `labels`"):
        _run(monkeypatch, tmp_path, labels, batches, groups={"QCD": ["QCD_s"]})

    with pytest.raises(ValueError, match=r"\['top'\] name a group and a class"):
        _run(monkeypatch, tmp_path, labels, batches, groups={"top": ["QCD_b"]})


def test_processor_writes_the_2d_weight_next_to_w(tmp_path: Path) -> None:
    from f9columnar.utils.helpers import dump_pickle

    weights_path = str(tmp_path / "map.p")
    dump_pickle(weights_path, {"weight_map": _map_2x2(), "config": _config()})

    arrays = ak.Array({"jet_pt": [50.0, 500.0], "jet_eta": [0.5, 2.0], "y": [1, 0], "w": [2.0, 1.0]})

    out = Weights2DProcessor(x_field="jet_pt", y_field="jet_eta", weights_path=weights_path).run(arrays)["arrays"]
    assert out["w_2d"].tolist() == pytest.approx([10.0, 4.0])
    assert str(out["w_2d"].type) == "2 * float32"
    # the MC weight stays as it is
    assert out["w"].tolist() == [2.0, 1.0]

    # a sample without an MC weight gets the 2D weight all the same
    alone = Weights2DProcessor(x_field="jet_pt", y_field="jet_eta", weights_path=weights_path).run(
        ak.Array({"jet_pt": [50.0], "jet_eta": [0.5], "y": [0]})
    )["arrays"]
    assert alone["w_2d"].tolist() == pytest.approx([1.0])


def test_processor_resolves_the_hashed_pickle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from f9columnar.utils.helpers import dump_pickle

    monkeypatch.setenv("ANALYSIS_ML_RESULTS_DIR", str(tmp_path))
    directory = tmp_path / "weights_2d"
    directory.mkdir()

    with pytest.raises(FileNotFoundError, match="Run `seesawml weights-2d`"):
        Weights2DProcessor(x_field="jet_pt", y_field="jet_eta", source_name="jets")

    dump_pickle(str(directory / "jets_abc123.p"), {"weight_map": _map_2x2(), "config": _config()})

    # one pickle of the source: the processor finds it without the hash
    processor = Weights2DProcessor(x_field="jet_pt", y_field="jet_eta", source_name="jets")
    assert processor.weights_path.endswith("jets_abc123.p")

    # a second fit of the same source is ambiguous, the hash selects one
    dump_pickle(str(directory / "jets_def456.p"), {"weight_map": _map_2x2(), "config": _config()})
    with pytest.raises(RuntimeError, match="Give `weights_hash`"):
        Weights2DProcessor(x_field="jet_pt", y_field="jet_eta", source_name="jets")

    pinned = Weights2DProcessor(x_field="jet_pt", y_field="jet_eta", source_name="jets", weights_hash="def456")
    assert pinned.weights_path.endswith("jets_def456.p")

    with pytest.raises(ValueError, match="not both"):
        Weights2DProcessor(x_field="jet_pt", y_field="jet_eta")


def test_processor_rejects_a_map_fitted_on_other_fields(tmp_path: Path) -> None:
    from f9columnar.utils.helpers import dump_pickle

    weights_path = str(tmp_path / "map.p")
    dump_pickle(weights_path, {"weight_map": _map_2x2(), "config": _config()})

    with pytest.raises(ValueError, match="fitted with x_field='jet_pt'"):
        Weights2DProcessor(x_field="pt", y_field="jet_eta", weights_path=weights_path)

    with pytest.raises(ValueError, match="fitted with y_field='jet_eta'"):
        Weights2DProcessor(x_field="jet_pt", y_field="eta", weights_path=weights_path)

    with pytest.raises(ValueError, match="fitted with label_field='y'"):
        Weights2DProcessor(x_field="jet_pt", y_field="jet_eta", label_field="label", weights_path=weights_path)

    # a map from before the config was stored cannot be checked at all
    old_path = str(tmp_path / "old.p")
    dump_pickle(old_path, {"weight_map": _map_2x2()})
    with pytest.raises(RuntimeError, match="carries no fit config"):
        Weights2DProcessor(x_field="jet_pt", y_field="jet_eta", weights_path=old_path)


N_E2E = 2000


def _write_flat_parquet(in_dir: Path) -> list[str]:
    """Two classes with an unequal pT spectrum: class 0 crowds the low bin, class 1 is even."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    rng = np.random.default_rng(7)

    labels = np.repeat([0, 1], N_E2E // 2)
    pt = np.empty(N_E2E)
    low = rng.uniform(30.0, 80.0, N_E2E)
    high = rng.uniform(200.0, 800.0, N_E2E)
    take_high = np.where(labels == 0, rng.random(N_E2E) < 0.1, rng.random(N_E2E) < 0.5)
    pt = np.where(take_high, high, low)
    eta = rng.uniform(-2.0, 2.0, N_E2E)

    paths = []
    for part, rows in enumerate((slice(0, 1200), slice(1200, N_E2E))):
        table = pa.table(
            {
                "y": pa.array(labels[rows].tolist(), pa.int64()),
                "jet_pt": pa.array(pt[rows].tolist(), pa.float32()),
                "jet_eta": pa.array(eta[rows].tolist(), pa.float32()),
            }
        )
        path = in_dir / f"jets_{part}.parquet"
        pq.write_table(table, path, row_group_size=256)
        paths.append(str(path))

    return paths


def test_fit_on_parquet_and_apply_in_convert(tmp_path: Path) -> None:
    """The requirement end to end: fit the map on parquet files, apply it in the convert chain."""
    import h5py
    from f9columnar.ml.sources import SourcesConfigBuilder, StaticCombinedSourcesBuilder
    from f9columnar.utils.helpers import dump_pickle
    from seesawml.preprocessing.hdf5_converter import convert_to_hdf5
    from seesawml.registry import PROCESSORS_REGISTRY, ensure_processors_registered

    in_dir = tmp_path / "in"
    in_dir.mkdir()
    paths = _write_flat_parquet(in_dir)

    # fit through the real reader path
    sources_yaml = {
        "sources": [
            {
                "name": "jets",
                "id": 0,
                "data": {"reader": "parquet", "paths": paths, "step_size": 256, "num_workers": 0},
                "collate": {
                    "modalities": {"events": ["jet_pt"]},
                    "modalities_metadata": {"events": ["y", "jet_pt", "jet_eta"]},
                },
                "sampling": {"batch_size": 256},
            }
        ],
        "mixing": {"weight_strategy": "user_specified"},
    }
    ensure_processors_registered()
    sources_conf = SourcesConfigBuilder.from_config(sources_yaml).build()
    builder = StaticCombinedSourcesBuilder(
        config=sources_conf, extra_processors=list(PROCESSORS_REGISTRY.values()), stage=None
    )

    config = _config(x_min=20.0, x_bins=8, y_bins=2)
    counts = w2d._accumulate_per_group(sources_conf.sources, builder, config)
    assert counts is not None
    assert counts[0].sum() + counts[1].sum() == N_E2E

    weight_map, _ = fit_weight_map(counts, config)
    weights_path = str(tmp_path / "map_2d.p")
    dump_pickle(weights_path, {"weight_map": weight_map, "config": config})

    # apply in the convert chain and write piles
    graph = {
        "chain": ["CheckpointProcessor", "ConstantBranchesProcessor", "Weights2DProcessor", "PileWriterProcessor"],
        "CheckpointProcessor": {"name": "input"},
        "ConstantBranchesProcessor": {"flat": {"w": 1.0}},
        "Weights2DProcessor": {"x_field": "jet_pt", "y_field": "jet_eta", "weights_path": weights_path},
        "PileWriterProcessor": {
            "n_piles": 2,
            "default_chunk_shape": 64,
            "pile_assignment": "deque",
            "varlen": True,
            "append": True,
        },
    }
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    cfg = {
        "name": "weights_2d_e2e",
        "convert_config": {"step_size": 256, "num_workers": 0, "step_size_split": True, "n_piles": 2},
        "labels": ["a", "b"],
        "flat": {
            "output": ["jet_pt", "jet_eta"],
            "extra_input": ["y"],
            "extra_output": ["y", "w", "w_2d", "source_id"],
        },
        "jagged": {},
        "processors": {"start_graph": graph},
        "sources": [
            {
                "name": "jets",
                "id": 0,
                "data": {"reader": "parquet", "paths": [str(in_dir / "*.parquet")]},
                "processors": {"start_graph": graph},
            }
        ],
    }
    convert_to_hdf5(OmegaConf.create(cfg), output_root=str(out_dir))

    pt, labels, weights = [], [], []
    for pile in sorted((out_dir / "jets").glob("p*.hdf5")):
        with h5py.File(pile) as handle:
            pt.extend(handle["events"]["jet_pt"][:].tolist())
            labels.extend(handle["events"]["y"][:].tolist())
            weights.extend(handle["events"]["w_2d"][:].tolist())

    pt_arr, labels_arr, w_arr = np.array(pt), np.array(labels), np.array(weights)
    assert len(pt_arr) == N_E2E

    x_edges, _ = config.edges()
    for label in (0, 1):
        mask = labels_arr == label
        # the mean weight of each class stays one, so the class totals do not change
        assert w_arr[mask].mean() == pytest.approx(1.0, rel=0.05)

        weighted, _ = np.histogram(pt_arr[mask], bins=x_edges, weights=w_arr[mask])
        occupied = weighted[weighted > 0]
        # the weighted spectrum is flat: every occupied bin holds a similar share
        assert occupied.max() / occupied.min() < 1.5

        raw, _ = np.histogram(pt_arr[mask], bins=x_edges)
        raw_occupied = raw[raw > 0]
        if label == 0:
            # without the weights the same spectrum is far from flat
            assert raw_occupied.max() / raw_occupied.min() > 3.0
