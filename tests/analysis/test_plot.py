import copy
import json
import warnings
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import awkward as ak
import h5py
import numpy as np
import pytest
import seesawml.analysis.plot as plot_module
import seesawml.training.train as train_module
import torch
import uproot
from f9columnar.analysis.dataset_builder import ReaderPhysicsDataset
from f9columnar.ml.collate import CollateConfig
from f9columnar.ml.discriminants import EventCountsArgmax
from f9columnar.ml.inference_server import InferenceServer
from f9columnar.ml.ml_score import KFoldModelProcessor, MLScoreProcessor
from f9columnar.ml.sources import SourcesConfigBuilder
from f9columnar.pipeline.processors import CheckpointProcessor, ProcessorsGraph
from f9columnar.pipeline.readers import get_chunk_reader
from f9columnar.utils.helpers import load_pickle
from hist import Hist
from omegaconf import DictConfig, OmegaConf
from seesawml.analysis.plot import (
    BatchModel,
    Checkpoint,
    ObservableHistograms,
    PayloadCollector,
    PlotInput,
    PlotSettings,
    TrainedModel,
    add_stores,
    fill_histograms,
    make_store,
    plot,
    plot_run_name,
    plot_settings,
    plot_sources,
    training_split,
    user_processors,
    z_scale,
)
from seesawml.analysis.processors import sample_name
from seesawml.models.tasks.classification import ClassificationTask
from seesawml.models.tasks.weight_head import WeightRegressionManager
from seesawml.models.tasks.weight_regression import MeanWeightRegressionTask
from seesawml.registry import ensure_processors_registered
from seesawml.training.batch import ModelInputs
from seesawml.utils.k_folding import KFolding

# per sample: eventWeight, met and the jagged el_pt of each event; the same sample in two directories is one group
NTUPLES: dict[str, dict[str, list[Any]]] = {
    "SLT/ttZ.Nominal.root": {
        "eventWeight": [0.5, -0.25, 2.0, 1.0, 0.0],
        "met": [10.0, 20.0, 30.0, 40.0, 50.0],
        "el_pt": [[1.5, 2.5], [], [3.5], [4.5, 5.5, 0.5], [6.5]],
    },
    "DLT/ttZ.Nominal.root": {"eventWeight": [-3.0], "met": [65.0], "el_pt": [[2.5]]},
    "SLT/signal_500.Nominal.root": {"eventWeight": [1.0e-2, 2.0e-2], "met": [45.0, 15.0], "el_pt": [[7.5], []]},
    "SLT/data.Nominal.root": {"eventWeight": [9.0, 9.0, 9.0], "met": [5.0, 36.0, 55.0], "el_pt": [[1.5], [2.5], []]},
    "SLT/dijet.Nominal.root": {"eventWeight": [], "met": [], "el_pt": []},
}

# two classes in two piles, flat fields only
PILES: dict[str, dict[str, list[float]]] = {
    "p0.hdf5": {"y": [0, 0, 1, 1], "w": [-1.0, 3.0, 2.0, 1.0e-3], "met": [5.0, 15.0, 25.0, 45.0]},
    "p1.hdf5": {"y": [1, 1, 0], "w": [0.5, -0.5, 1.0], "met": [35.0, 55.0, 65.0]},
}

HISTOGRAMS: dict[str, dict[str, Any] | None] = {
    "met": {"hist_bins": 7, "hist_range": [0.0, 70.0], "xlabel": "met"},
    "el_pt": {"hist_bins": 8, "hist_range": [0.0, 8.0], "xlabel": "electron pt"},
}

REGIONS: dict[str, Any] = {"all": {}, "high_met": {"met": [35.0, None]}}

COLLATE = {
    "modalities": {"el": ["el_pt"], "events": ["met"]},
    "modalities_metadata": {"events": ["eventWeight", "y", "w"]},
}

# a padded pile is read only when it holds every dataset of the collate, these piles hold `events` only
PILES_COLLATE = {"modalities": {"events": ["met"]}, "modalities_metadata": {"events": ["y", "w"]}}

# the reader has `step_size` events per chunk, so a worker adds up the histograms of several chunks
STEP_SIZE = 2


@pytest.fixture
def ntuples(tmp_path: Path) -> Path:
    for name, columns in NTUPLES.items():
        path = tmp_path / "ntuples" / name
        path.parent.mkdir(parents=True, exist_ok=True)

        n_events = len(columns["met"])
        with uproot.recreate(path) as handle:
            handle["physics"] = {
                "eventNumber": np.arange(n_events, dtype=np.int64),
                "eventWeight": np.array(columns["eventWeight"], dtype=np.float64),
                "met": np.array(columns["met"], dtype=np.float64),
                "el_pt": ak.Array(columns["el_pt"]) if n_events else ak.Array([[0.0]])[:0],
            }

    return tmp_path / "ntuples"


@pytest.fixture
def piles(tmp_path: Path) -> Path:
    for name, columns in PILES.items():
        events = np.zeros(len(columns["y"]), dtype=[("y", "<i8"), ("w", "<f4"), ("met", "<f4")])
        for field, values in columns.items():
            events[field] = values

        path = tmp_path / "piles" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as handle:
            handle.create_dataset("events", data=events)
            metadata = {"labels": {"signal": 0, "background": 1}, "varlen": False}
            handle.create_dataset("metadata", data=json.dumps(metadata))

    return tmp_path / "piles"


@pytest.fixture
def results_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ANALYSIS_ML_RESULTS_DIR", str(tmp_path / "results"))
    return tmp_path / "results"


# the processors of the test inputs: read the weight, also of the data files
PROCESSORS = {
    "start_graph": {
        "chain": ["CheckpointProcessor", "WeightsProcessor"],
        "root_processors": ["WeightsProcessor"],
        "CheckpointProcessor": {"name": "input"},
        "WeightsProcessor": {"weights_field": "eventWeight", "drop_source": True},
    }
}


def _config(plot_config: dict[str, Any]) -> DictConfig:
    """A config with the plot block only: the plot reads no other config group."""
    return OmegaConf.create({"analysis_config": {"plot": plot_config}})


def _input(data: dict[str, Any], collate: dict[str, Any] = COLLATE) -> dict[str, Any]:
    return {"data": data, "processors": PROCESSORS, "collate": collate}


def _plot_config(**changes: Any) -> dict[str, Any]:
    # the PDFs are drawn in the test process, the tests of the drawing processes set `draw_workers`
    plot_config: dict[str, Any] = {
        "histograms": HISTOGRAMS,
        "stages": None,
        "regions": REGIONS,
        "accelerator": "cpu",
        "draw_workers": 1,
    }
    plot_config.update(changes)
    return plot_config


def _root_data(ntuples: Path, num_workers: int = 0) -> dict[str, Any]:
    return {
        "reader": "root",
        "key": "physics",
        "paths": [str(ntuples / "*" / "*.root")],
        "step_size": STEP_SIZE,
        "num_workers": num_workers,
    }


def _run(cfg: DictConfig, plot_only: bool = False, run_name: str | None = "test") -> None:
    plot.run(cfg, Namespace(plot_only=plot_only, run_name=run_name))


def _expected_sum(group: str, observable: str, low_met: float | None = None) -> tuple[float, float]:
    """The sum of the weights and of the squared weights of `group`, over all its files."""
    total, total_sq = 0.0, 0.0
    for name, columns in NTUPLES.items():
        if Path(name).name.split(".")[0] != group:
            continue

        for weight, met, el_pt in zip(columns["eventWeight"], columns["met"], columns["el_pt"]):
            if low_met is not None and met < low_met:
                continue

            # data is filled without weights
            if group == "data":
                weight = 1.0

            entries = len(el_pt) if observable == "el_pt" else 1
            total += entries * weight
            total_sq += entries * weight**2

    return total, total_sq


def test_sample_pattern_finds_the_sample_in_a_long_file_name(ntuples: Path, results_dir: Path) -> None:
    (ntuples / "SLT" / "ttZ.Nominal.root").rename(ntuples / "SLT" / "user.name.v1.ttZ_processed.root")
    (ntuples / "SLT" / "data.Nominal.root").rename(ntuples / "SLT" / "user.name.v1.data.root")

    data = {**_root_data(ntuples), "paths": [str(ntuples / "SLT" / "user.*.root")]}
    _run(_config(_plot_config(inputs={"toy": _input(data)}, sample_pattern=r"\.(\w+?)(?:_processed)?\.root$")))

    store = load_pickle(str(results_dir / "plots" / "test" / "all" / "toy" / "hists.p"))
    assert sorted(store) == ["data", "ttZ"]
    assert store["ttZ"]["all"]["nominal"]["met"].sum(flow=True).value == 3.25


@pytest.mark.parametrize("pattern", [r"\.(\w+)\.hdf5$", r"\.(\w+)?\.root$"])
def test_sample_pattern_without_a_sample_raises(pattern: str) -> None:
    with pytest.raises(ValueError, match=r"finds no sample in 'user\.\.root'"):
        sample_name("ntuples/user..root", pattern)


@pytest.mark.parametrize("num_workers", [0, 2])
def test_root_inputs_give_one_group_per_sample(ntuples: Path, results_dir: Path, num_workers: int) -> None:
    inputs = {"toy": _input(_root_data(ntuples, num_workers))}
    _run(_config(_plot_config(inputs=inputs, plot_signals=["signal_500"])))

    out_dir = results_dir / "plots" / "test" / "all" / "toy"
    store = load_pickle(str(out_dir / "hists.p"))

    # the empty dijet sample gets no entry
    assert sorted(store) == ["data", "signal_500", "ttZ"]

    for group in store:
        for region, low_met in (("all", None), ("high_met", 35.0)):
            for observable in HISTOGRAMS:
                h = store[group][region]["nominal"][observable]
                total, total_sq = _expected_sum(group, observable, low_met)

                np.testing.assert_allclose(h.sum(flow=True).value, total, atol=1e-12)
                np.testing.assert_allclose(h.sum(flow=True).variance, total_sq, atol=1e-12)

    # no graph.pdf: F9 draws the graph only where Graphviz is installed
    for name in ("all.pdf", "high_met.pdf", "all_yields.txt", "high_met_yields.txt"):
        assert (out_dir / name).exists(), name


def test_piles_give_one_group_per_class(piles: Path, results_dir: Path) -> None:
    data = {"reader": "piles", "paths": [str(piles / "p*.hdf5")], "step_size": STEP_SIZE, "num_workers": 0}
    histograms = {"met": HISTOGRAMS["met"]}

    inputs = {"toy": _input(data, PILES_COLLATE)}
    _run(_config(_plot_config(inputs=inputs, histograms=histograms, regions=None, plot_signals=["signal"])))

    store = load_pickle(str(results_dir / "plots" / "test" / "all" / "toy" / "hists.p"))
    assert sorted(store) == ["background", "signal"]

    for label, group in enumerate(["signal", "background"]):
        weights = []
        for columns in PILES.values():
            for y, w in zip(columns["y"], columns["w"]):
                if y == label:
                    weights.append(np.float32(w))

        h = store[group]["all"]["nominal"]["met"]
        np.testing.assert_allclose(h.sum(flow=True).value, sum(weights), rtol=1e-6)


def test_without_a_stage_the_piles_of_every_stage_are_read(piles: Path, results_dir: Path) -> None:
    stage_paths = {"train": [str(piles / "p0.hdf5")], "test": [str(piles / "p1.hdf5")]}
    data = {"reader": "piles", "stage_paths": stage_paths, "step_size": STEP_SIZE, "num_workers": 0}
    histograms = {"met": HISTOGRAMS["met"]}

    _run(_config(_plot_config(inputs={"toy": _input(data, PILES_COLLATE)}, histograms=histograms, regions=None)))

    store = load_pickle(str(results_dir / "plots" / "test" / "all" / "toy" / "hists.p"))

    total = 0.0
    for group in ("signal", "background"):
        total += store[group]["all"]["nominal"]["met"].sum(flow=True).value

    expected = 0.0
    for columns in PILES.values():
        expected += float(np.sum(np.asarray(columns["w"], dtype=np.float32)))

    np.testing.assert_allclose(total, expected, rtol=1e-6)


def test_an_empty_histogram_gets_no_page_and_an_empty_region_no_pdf(ntuples: Path, results_dir: Path) -> None:
    # the events with 15 <= met < 21 have no electrons, and no event has met >= 100
    regions = {"no_electrons": {"met": [15.0, 21.0]}, "empty": {"met": [100.0, None]}}
    _run(_config(_plot_config(inputs={"toy": _input(_root_data(ntuples))}, regions=regions)))

    out_dir = results_dir / "plots" / "test" / "all" / "toy"
    assert not (out_dir / "empty.pdf").exists()
    assert not (out_dir / "empty_yields.txt").exists()

    yields = (out_dir / "no_electrons_yields.txt").read_text()
    assert "var_name='met'" in yields
    assert "var_name='el_pt'" not in yields


def test_a_blinded_region_is_drawn_without_data(ntuples: Path, results_dir: Path) -> None:
    _run(_config(_plot_config(inputs={"toy": _input(_root_data(ntuples))}, blind_regions=["high_met"])))

    out_dir = results_dir / "plots" / "test" / "all" / "toy"
    for region, shows_data in (("all", True), ("high_met", False)):
        rows = []
        for line in (out_dir / f"{region}_yields.txt").read_text().splitlines():
            if line.strip():
                rows.append(line.split()[0])

        assert ("data" in rows) == shows_data


def test_combine_adds_the_inputs_and_plot_only_draws_again(ntuples: Path, results_dir: Path) -> None:
    inputs = {"slt": _input(_root_data(ntuples)), "dlt": _input(_root_data(ntuples))}
    _run(_config(_plot_config(inputs=inputs, combine=True)))

    stage_dir = results_dir / "plots" / "test" / "all"
    slt = load_pickle(str(stage_dir / "slt" / "hists.p"))
    combined = load_pickle(str(stage_dir / "combined" / "hists.p"))

    h_slt = slt["ttZ"]["all"]["nominal"]["met"]
    h_combined = combined["ttZ"]["all"]["nominal"]["met"]
    np.testing.assert_allclose(h_combined.values(flow=True), 2.0 * h_slt.values(flow=True))

    (stage_dir / "combined" / "all.pdf").unlink()
    _run(_config(_plot_config(inputs=inputs, combine=True)), plot_only=True)
    assert (stage_dir / "combined" / "all.pdf").exists()


def test_combined_com_labels_the_combined_plots(
    ntuples: Path, results_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = {"slt": _input(_root_data(ntuples)), "dlt": _input(_root_data(ntuples))}
    plot_config = _plot_config(inputs=inputs, combine=True, combined_com="13+13.6")
    _run(_config(plot_config))

    labels = {}
    draw = plot_module.pdf_jobs

    def spy(out_dir: str, settings: Any, title: str, com: Any, scale_z: Any) -> Any:
        labels[title] = com
        return draw(out_dir, settings, title, com, scale_z)

    monkeypatch.setattr(plot_module, "pdf_jobs", spy)
    _run(_config(plot_config), plot_only=True)
    assert labels["combined"] == "13+13.6"


def test_the_drawing_processes_draw_the_same_pdfs(ntuples: Path, results_dir: Path) -> None:
    inputs = {"slt": _input(_root_data(ntuples)), "dlt": _input(_root_data(ntuples))}
    plot_config = _plot_config(inputs=inputs, combine=True, plot_signals=["signal_500"])
    _run(_config(plot_config))

    drawn = {}
    for path in (results_dir / "plots" / "test" / "all").glob("*/*_yields.txt"):
        drawn[path] = path.read_text()
        path.unlink()
        path.with_name(path.name.replace("_yields.txt", ".pdf")).unlink()

    _run(_config({**plot_config, "draw_workers": 2}), plot_only=True)

    # 3 inputs and 2 regions
    assert len(drawn) == 6
    for path, yields in drawn.items():
        assert path.read_text() == yields
        assert path.with_name(path.name.replace("_yields.txt", ".pdf")).exists()


def test_an_error_of_a_drawing_process_stops_the_plot(ntuples: Path, results_dir: Path) -> None:
    plot_config = _plot_config(inputs={"toy": _input(_root_data(ntuples))})
    _run(_config(plot_config))

    # the drawing process cannot write the PDF over a directory
    pdf = results_dir / "plots" / "test" / "all" / "toy" / "high_met.pdf"
    pdf.unlink()
    pdf.mkdir()

    with pytest.raises(IsADirectoryError):
        _run(_config({**plot_config, "draw_workers": 2}), plot_only=True)


def test_draw_pdf_returns_each_warning_of_the_drawing_once(
    ntuples: Path, results_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plot_config = _plot_config(inputs={"toy": _input(_root_data(ntuples))})
    _run(_config(plot_config))

    def plot(self: Any, **kwargs: Any) -> tuple[Any, None, None, str]:
        # for example an empty panel on a log scale, on every page
        warnings.warn("Data has no positive values", UserWarning, stacklevel=2)
        return plot_module.plt.figure(), None, None, ""

    monkeypatch.setattr(plot_module.MergedHistsPlotter, "plot", plot)

    settings = PlotSettings(**plot_config)
    job = plot_module.pdf_jobs(str(results_dir / "plots" / "test" / "all" / "toy"), settings, "toy", None, None)[0]
    assert plot_module.draw_pdf(job, settings) == ["Data has no positive values"]


def test_a_histogram_overlays_its_own_signals_and_hides_the_others(
    ntuples: Path, results_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The el_pt pages overlay ttZ, the other pages signal_500. A signal of other pages is not stacked as background."""
    pages: list[tuple[str, list[str], set[str]]] = []

    def plot(self: Any, **kwargs: Any) -> tuple[Any, None, None, str]:
        pages.append((kwargs["variable"], kwargs["plot_signals"], set(kwargs["datasets"])))
        return plot_module.plt.figure(), None, None, ""

    monkeypatch.setattr(plot_module.MergedHistsPlotter, "plot", plot)

    plot_config = _plot_config(
        inputs={"toy": _input(_root_data(ntuples))},
        plot_signals=["signal_500"],
        histogram_signals={"el_pt": ["ttZ"]},
    )
    _run(_config(plot_config))

    assert ("met", ["signal_500"], {"^signal_500$", "^data$"}) in pages
    assert ("el_pt", ["ttZ"], {"^ttZ$", "^data$"}) in pages


def test_histogram_signals_name_a_histogram() -> None:
    with pytest.raises(ValueError, match="histogram_signals names 'mll', which is not in"):
        PlotSettings(histograms=HISTOGRAMS, inputs={"toy": None}, histogram_signals={"mll": ["signal_500"]})


def test_a_region_bins_on_its_own_and_the_plotter_gets_the_names_and_colours(
    ntuples: Path, results_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    passed: dict[str, Any] = {}

    class RecordingPlotter(plot_module.MergedHistsPlotter):
        def __init__(
            self, builder: Any, labels: dict[str, str] | None = None, colors: dict[str, str] | None = None
        ) -> None:
            passed["labels"], passed["colors"] = labels, colors
            super().__init__(builder, labels=labels, colors=colors)

    monkeypatch.setattr(plot_module, "MergedHistsPlotter", RecordingPlotter)

    plot_config = _plot_config(
        inputs={"toy": _input(_root_data(ntuples))},
        region_histograms={"high_met": {"met": {"hist_edges": [35.0, 50.0, 70.0], "xlabel": "high met"}}},
        sample_labels={"ttZ": "$t\\bar{t}Z$"},
        sample_colors={"ttZ": "#123456"},
    )
    _run(_config(plot_config))

    hists = load_pickle(str(results_dir / "plots" / "test" / "all" / "toy" / "hists.p"))
    np.testing.assert_allclose(hists["ttZ"]["high_met"]["nominal"]["met"].axes[0].edges, [35.0, 50.0, 70.0])
    assert len(hists["ttZ"]["all"]["nominal"]["met"].axes[0].edges) == 8

    # the same events: the region keeps every event above 35 in its two bins and the overflow
    high_met = hists["ttZ"]["high_met"]["nominal"]["met"].values(flow=True).sum()
    assert high_met == pytest.approx(_expected_sum("ttZ", "met", low_met=35.0)[0])

    assert passed == {"labels": {"ttZ": "$t\\bar{t}Z$"}, "colors": {"ttZ": "#123456"}}
    assert (results_dir / "plots" / "test" / "all" / "toy" / "high_met.pdf").exists()


def test_sample_datasets_that_list_no_group_raise(piles: Path, results_dir: Path) -> None:
    data = {"reader": "piles", "paths": [str(piles / "p*.hdf5")], "step_size": STEP_SIZE, "num_workers": 0}
    plot_config = _plot_config(
        inputs={"toy": _input(data, PILES_COLLATE)},
        histograms={"met": HISTOGRAMS["met"]},
        sample_datasets={"top": ["ttZ"]},
    )

    with pytest.raises(ValueError, match="lists none of the groups"):
        _run(_config(plot_config))


def test_an_entry_with_a_missing_sample_shows_the_samples_it_has(ntuples: Path, results_dir: Path) -> None:
    """f9columnar drops an entry unless the store holds all its samples, for example a ttbar sample of only one run."""
    plot_config = _plot_config(
        inputs={"toy": _input(_root_data(ntuples))},
        sample_datasets={"top": ["ttZ", "ttW"], "data": ["data"]},
    )
    _run(_config(plot_config))

    table = (results_dir / "plots" / "test" / "all" / "toy" / "all_yields.txt").read_text()
    assert any(line.startswith("top ") for line in table.splitlines())


def test_a_missing_field_names_the_file(ntuples: Path, results_dir: Path) -> None:
    histograms = {"mll": {"hist_bins": 5, "hist_range": [0.0, 1.0]}}

    with pytest.raises(RuntimeError, match="has no \\['mll'\\]"):
        _run(_config(_plot_config(inputs={"toy": _input(_root_data(ntuples))}, histograms=histograms)))


# a binary classifier and a mean weight head with 2 classes
def _tasks() -> list[Any]:
    return [
        ClassificationTask(n_classes=2),
        MeanWeightRegressionTask(n_classes=2, task_name="weight_reg", z_per_class=[0.5, 1.0]),
    ]


class StubBackbone(torch.nn.Module):
    """A backbone whose classification logit of an event is the sum of its electron pt, with a weight head."""

    def __init__(self) -> None:
        super().__init__()
        self.composer = None
        self.tasks = _tasks()
        self.source_names = ["toy"]
        self.source_name_to_index = {"toy": 0}

    def set_compile_kwargs(self, compile_kwargs: dict[str, Any]) -> None:
        self.compile_kwargs = compile_kwargs

    def forward(self, batch: ModelInputs) -> dict[str, torch.Tensor]:
        el = batch.modalities["el"]
        assert el.cu_seqlens is not None
        el_pt = el.columns["el_pt"]
        lengths = el.cu_seqlens.diff().long()
        event = torch.repeat_interleave(torch.arange(len(lengths)), lengths)
        total = torch.zeros(len(lengths), dtype=el_pt.dtype).index_add_(0, event, el_pt)

        # the source of the batch shifts the logit, so a wrong source shows in the probabilities
        shift = 0.0 if batch.source_name == "toy" else 100.0
        logit = (total + shift).unsqueeze(1).float()

        return {"classification": logit, "weight_reg": torch.zeros(len(logit), 2)}


@pytest.mark.parametrize("num_workers", [0, 2])
def test_the_model_scores_through_the_inference_server(ntuples: Path, num_workers: int) -> None:
    collate = CollateConfig(modalities={"el": ["el_pt"]})
    labels = {"signal": 0, "background": 1}
    outputs = ["classification", "classification_corrected"]
    score = MLScoreProcessor(collate, labels, outputs, model_kwargs={"source_name": "toy"})

    observables = PlotSettings._plot_configs(
        {
            "classification_background": {"hist_bins": 10, "hist_range": [0.0, 1.0]},
            "classification_corrected_background": {"hist_bins": 10, "hist_range": [0.0, 1.0]},
        }
    )
    histograms = ObservableHistograms(observables, ["ttZ", "signal_500", "data", "dijet"], {"all": [{}]}, "eventWeight")

    graph = ProcessorsGraph()
    graph.add(CheckpointProcessor("input"), score, histograms)
    graph.chain()

    files = sorted(str(path) for path in ntuples.glob("*/*.root"))
    reader = get_chunk_reader("root", key="physics", fields=["el_pt", "eventWeight", "met"])
    dataset = ReaderPhysicsDataset("toy", files, is_data=False, reader=reader)
    loader_kwargs: dict[str, Any] = {"multiprocessing_context": "forkserver"} if num_workers else {}
    dataset.setup_dataloader(STEP_SIZE, num_workers, **loader_kwargs)

    backbone = StubBackbone()
    composition = WeightRegressionManager(backbone.tasks, "classification", "weight_reg", 1.0e-4)

    server = InferenceServer(
        models={"model": BatchModel(backbone, "classification", composition)},  # type: ignore[arg-type]
        devices=["cpu"],
        num_workers=num_workers,
        to_numpy=True,
        server_id="test_plot",
        multiprocessing_context="forkserver",
    )
    server.start()
    try:
        graph.global_attributes = {"inference_server": server}
        hists = fill_histograms(dataset, graph)
    finally:
        server.shutdown()

    # the ttZ group holds the SLT events and the DLT event
    logits, weights = [], []
    for el_pt, weight in zip(NTUPLES["SLT/ttZ.Nominal.root"]["el_pt"], NTUPLES["SLT/ttZ.Nominal.root"]["eventWeight"]):
        logits.append(sum(el_pt))
        weights.append(weight)

    logits.append(2.5)
    weights.append(-3.0)

    z = torch.tensor(logits).unsqueeze(1)
    plain = torch.softmax(torch.cat([torch.zeros_like(z), z], dim=1), dim=1)[:, 1].numpy()
    composed = composition({"classification": z, "weight_reg": torch.zeros(len(z), 2)}, 0)
    corrected = torch.softmax(composed, dim=1)[:, 1].numpy()

    for name, probabilities in (("classification", plain), ("classification_corrected", corrected)):
        expected, _ = np.histogram(probabilities, bins=10, range=(0.0, 1.0), weights=weights)
        np.testing.assert_allclose(hists[f"ttZ/all/{name}_background"].values(), expected, atol=1e-6)


class ShiftedBackbone(StubBackbone):
    """The stub backbone with the logit shifted by `shift`, so that each fold model gives other scores."""

    def __init__(self, shift: float) -> None:
        super().__init__()
        self.shift = shift

    def forward(self, batch: ModelInputs) -> dict[str, torch.Tensor]:
        outputs = super().forward(batch)
        outputs["classification"] = outputs["classification"] + self.shift
        return outputs


@pytest.mark.parametrize("num_workers", [0, 2])
def test_k_fold_models_score_the_events_of_their_fold(ntuples: Path, num_workers: int) -> None:
    collate = CollateConfig(modalities={"el": ["el_pt"]})
    labels = {"signal": 0, "background": 1}
    score = KFoldModelProcessor(
        collate, labels, ["classification"], ["fold_0", "fold_1"], model_kwargs={"source_name": "toy"}
    )

    observables = PlotSettings._plot_configs({"classification_background": {"hist_bins": 10, "hist_range": [0.0, 1.0]}})
    histograms = ObservableHistograms(observables, ["ttZ", "signal_500", "data", "dijet"], {"all": [{}]}, "eventWeight")

    graph = ProcessorsGraph()
    graph.add(CheckpointProcessor("input"), score, histograms)
    graph.chain()

    files = sorted(str(path) for path in ntuples.glob("*/*.root"))
    reader = get_chunk_reader("root", key="physics", fields=["el_pt", "eventWeight", "eventNumber"])
    dataset = ReaderPhysicsDataset("toy", files, is_data=False, reader=reader)
    loader_kwargs: dict[str, Any] = {"multiprocessing_context": "forkserver"} if num_workers else {}
    dataset.setup_dataloader(STEP_SIZE, num_workers, **loader_kwargs)

    models: dict[str, torch.nn.Module] = {
        "fold_0": BatchModel(ShiftedBackbone(0.0), "classification"),  # type: ignore[arg-type]
        "fold_1": BatchModel(ShiftedBackbone(-3.0), "classification"),  # type: ignore[arg-type]
    }
    server = InferenceServer(
        models=models,
        devices=["cpu"],
        num_workers=num_workers,
        to_numpy=True,
        server_id="test_plot_kfold",
        multiprocessing_context="forkserver",
    )
    server.start()
    try:
        graph.global_attributes = {"inference_server": server}
        hists = fill_histograms(dataset, graph)
    finally:
        server.shutdown()

    # the event numbers of a file are 0, 1, 2, ..., the odd events get the logit of fold 1, shifted by -3
    logits, weights = [], []
    ttz = NTUPLES["SLT/ttZ.Nominal.root"]
    for event_number, (el_pt, weight) in enumerate(zip(ttz["el_pt"], ttz["eventWeight"])):
        shift = -3.0 if event_number % 2 == 1 else 0.0
        logits.append(sum(el_pt) + shift)
        weights.append(weight)

    # the DLT ttZ event has event number 0
    logits.append(2.5)
    weights.append(-3.0)

    probabilities = 1.0 / (1.0 + np.exp(-np.asarray(logits)))
    expected, _ = np.histogram(probabilities, bins=10, range=(0.0, 1.0), weights=weights)
    np.testing.assert_allclose(hists["ttZ/all/classification_background"].values(), expected, atol=1e-6)


class StubFakeFactorBackbone(torch.nn.Module):
    """A fake-factor model of nnsf: `F = el_pt / 10`, with a second bootstrap channel of `2 F`."""

    def fake_factor(self, batch: ModelInputs) -> torch.Tensor:
        nominal = batch.modalities["events"].columns["el_pt"] / 10.0
        return torch.stack([nominal, 2.0 * nominal])


# loose (1) and tight (2) electrons: data, an MC sample whose fakes are subtracted, and one whose fakes are not
FAKE_NTUPLES: dict[str, dict[str, list[Any]]] = {
    "data.Nominal.root": {
        "eventWeight": [1.0, 1.0, 1.0],
        "met": [5.0, 15.0, 25.0],
        "el_pt": [[10.0], [20.0], [30.0]],
        "el_type": [[1], [2], [1]],
    },
    "ttZ.Nominal.root": {
        "eventWeight": [0.5, 2.0],
        "met": [25.0, 5.0],
        "el_pt": [[20.0], [5.0]],
        "el_type": [[1], [2]],
    },
    "Wjets.Nominal.root": {"eventWeight": [3.0], "met": [5.0], "el_pt": [[40.0]], "el_type": [[1]]},
}


@pytest.mark.parametrize(
    ("num_workers", "prefix", "sample_pattern"),
    [(0, "", None), (2, "", None), (2, "user.name.v1.", r"\.v1\.(\w+)\.")],
)
def test_the_fake_factor_models_run_on_the_server_of_the_plot(
    tmp_path: Path,
    results_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    num_workers: int,
    prefix: str,
    sample_pattern: str | None,
) -> None:
    for name, columns in FAKE_NTUPLES.items():
        with uproot.recreate(tmp_path / f"{prefix}{name}") as handle:
            handle["physics"] = {
                "eventNumber": np.arange(len(columns["met"]), dtype=np.int64),
                "eventWeight": np.array(columns["eventWeight"], dtype=np.float64),
                "met": np.array(columns["met"], dtype=np.float64),
                "el_pt": ak.Array(columns["el_pt"]),
                "el_type": ak.Array(columns["el_type"]),
            }

    def load_checkpoint(path: str, disable_compile: bool, disable_trackers: bool) -> SimpleNamespace:
        sources = [{"name": "probe", "collate": {"modalities": {"events": ["el_pt"]}}}]
        return SimpleNamespace(model=StubFakeFactorBackbone(), hparams={"sources_conf": {"sources": sources}})

    monkeypatch.setattr(train_module, "load_checkpoint", load_checkpoint)

    processors = {
        "fakes_graph": {
            "chain": ["FakeFactorProcessor"],
            "FakeFactorProcessor": {
                "fake_factors": {"el": {"model": "el.ckpt"}},
                "meta_samples": {"fakes": ["el"]},
                "subtracted_samples": ["ttZ"],
                "weight_field": "w",
            },
        }
    }
    data: dict[str, Any] = {
        "reader": "root",
        "key": "physics",
        "paths": [str(tmp_path / "*.root")],
        "step_size": 2,
        "num_workers": num_workers,
    }
    if num_workers:
        data["multiprocessing_context"] = "forkserver"
    plot_config = _plot_config(
        inputs={"toy": _input(data)},
        histograms={"met": HISTOGRAMS["met"]},
        regions=None,
        processors=processors,
        meta_groups=["fakes"],
        extra_fields=["el_type"],
        sample_pattern=sample_pattern,
    )

    # no classifier: the server starts for the fake-factor model alone
    _run(_config(plot_config))

    store = load_pickle(str(results_dir / "plots" / "test" / "all" / "toy" / "hists.p"))

    # the fake events leave their samples, Wjets had only a fake event, which enters with weight 0
    assert sorted(store) == ["data", "fakes", "ttZ"]

    # data: F = 1 at MET 5 and F = 3 at MET 25, ttZ subtracts w F = 0.5 * 2 at MET 25
    fakes = store["fakes"]["all"]["nominal"]["met"]
    np.testing.assert_allclose(fakes.values(), [1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0], atol=1e-6)


def test_batch_model_gives_the_backbone_the_training_inputs() -> None:
    arrays = ak.Array({"el_pt": [[1.0, 2.0], [], [3.0]], "met": np.array([5.0, 6.0, 7.0])})
    collate = CollateConfig(modalities={"el": ["el_pt"], "events": ["met"]})
    modalities, _ = collate.resolved_collate_fn()((arrays, {}))

    seen: list[Any] = []

    class Recorder(torch.nn.Module):
        def forward(self, batch: Any) -> dict[str, torch.Tensor]:
            seen.append(batch)
            return {"classification": torch.zeros(3, 1), "weight_reg": torch.ones(3, 2)}

    outputs = BatchModel(Recorder(), "classification")(modalities, source_name="run3")  # type: ignore[arg-type]

    (batch,) = seen
    assert list(batch.modalities) == ["el", "events"]
    assert batch.modalities["el"].columns["el_pt"].tolist() == [1.0, 2.0, 3.0]
    assert batch.modalities["el"].cu_seqlens.tolist() == [0, 2, 2, 3]
    assert batch.modalities["events"].columns["met"].tolist() == [5.0, 6.0, 7.0]
    assert batch.modalities["events"].cu_seqlens is None

    # the layout of the packed stream, here of the electrons alone
    assert batch.combined.perm.tolist() == [0, 1, 2]
    assert batch.combined.cu_seqlens.tolist() == [0, 2, 2, 3]
    assert (batch.combined.max_seqlen, batch.combined.num_pairs) == (2, 4)
    assert batch.source_name == "run3"

    # without a weight head the model gives the classifier only
    assert list(outputs) == ["classification"]
    assert outputs["classification"].shape == (3, 1)


def test_batch_model_compiles_the_backbone_on_its_first_forward() -> None:
    arrays = ak.Array({"el_pt": [[1.0, 2.0], [], [3.0]]})
    collate = CollateConfig(modalities={"el": ["el_pt"]})
    modalities, _ = collate.resolved_collate_fn()((arrays, {}))

    eager = BatchModel(StubBackbone(), "classification")(modalities, source_name="toy")  # type: ignore[arg-type]

    backbone = StubBackbone()
    model = BatchModel(backbone, "classification", compile_kwargs={"backend": "eager"})  # type: ignore[arg-type]
    before = backbone._compiled_call_impl
    assert before is None

    compiled = model(modalities, source_name="toy")

    # the compile happens in the process that runs the forward, the server, not where the model is built
    assert backbone._compiled_call_impl is not None
    assert torch.equal(compiled["classification"], eager["classification"])


def test_the_server_compiles_the_model(ntuples: Path) -> None:
    collate = CollateConfig(modalities={"el": ["el_pt"]})
    score = MLScoreProcessor(
        collate, {"signal": 0, "background": 1}, ["classification"], model_kwargs={"source_name": "toy"}
    )
    observables = PlotSettings._plot_configs({"classification_background": {"hist_bins": 10, "hist_range": [0.0, 1.0]}})
    histograms = ObservableHistograms(observables, ["ttZ", "signal_500", "data"], {"all": [{}]}, "eventWeight")

    graph = ProcessorsGraph()
    graph.add(CheckpointProcessor("input"), score, histograms)
    graph.chain()

    files = sorted(str(path) for path in ntuples.glob("*/*.root"))
    reader = get_chunk_reader("root", key="physics", fields=["el_pt", "eventWeight"])
    dataset = ReaderPhysicsDataset("toy", files, is_data=False, reader=reader)
    dataset.setup_dataloader(STEP_SIZE, 0)

    model = BatchModel(StubBackbone(), "classification", compile_kwargs={"backend": "eager"})  # type: ignore[arg-type]
    server = InferenceServer(models={"model": model}, devices=["cpu"], to_numpy=True, server_id="test_plot_compile")
    server.start()
    try:
        graph.global_attributes = {"inference_server": server}
        hists = fill_histograms(dataset, graph)
    finally:
        server.shutdown()

    # the compiled model gives the same probabilities as the eager one: p(background) = sigmoid(sum of el_pt)
    probabilities, weights = [], []
    for el_pt, weight in zip(NTUPLES["SLT/ttZ.Nominal.root"]["el_pt"], NTUPLES["SLT/ttZ.Nominal.root"]["eventWeight"]):
        probabilities.append(1.0 / (1.0 + np.exp(-sum(el_pt))))
        weights.append(weight)

    probabilities.append(1.0 / (1.0 + np.exp(-2.5)))
    weights.append(-3.0)

    expected, _ = np.histogram(probabilities, bins=10, range=(0.0, 1.0), weights=weights)
    np.testing.assert_allclose(hists["ttZ/all/classification_background"].values(), expected, atol=1e-6)


@pytest.mark.parametrize("num_workers", [0, 2])
def test_each_worker_sends_its_histograms_once_and_no_events(
    ntuples: Path, monkeypatch: pytest.MonkeyPatch, num_workers: int
) -> None:
    received: list[dict[str, Any]] = []
    collect = PayloadCollector.run

    def record(self: PayloadCollector, leaf_results: dict[str, Any]) -> dict[str, Any]:
        received.append(leaf_results)
        return collect(self, leaf_results)

    monkeypatch.setattr(PayloadCollector, "run", record)

    observables = PlotSettings._plot_configs({"met": HISTOGRAMS["met"]})
    histograms = ObservableHistograms(observables, ["ttZ", "signal_500", "data", "dijet"], {"all": [{}]}, "eventWeight")

    graph = ProcessorsGraph()
    graph.add(CheckpointProcessor("input"), histograms)
    graph.chain()

    files = sorted(str(path) for path in ntuples.glob("*/*.root"))
    reader = get_chunk_reader("root", key="physics", fields=["eventWeight", "met"])
    dataset = ReaderPhysicsDataset("toy", files, is_data=False, reader=reader)
    loader_kwargs: dict[str, Any] = {"multiprocessing_context": "forkserver"} if num_workers else {}
    dataset.setup_dataloader(STEP_SIZE, num_workers, **loader_kwargs)

    hists = fill_histograms(dataset, graph)

    # a chunk sends its event count, but not its events and no histograms
    senders = []
    for leaf_results in received:
        metadata = leaf_results["metadata"]
        if metadata["save_payloads"]:
            senders.append(int(metadata["worker_id"]))
        else:
            assert leaf_results[histograms.name]["arrays"] is None

    assert sorted(senders) == list(range(max(num_workers, 1)))

    # every event reached the histograms once
    total, _ = _expected_sum("ttZ", "met")
    np.testing.assert_allclose(hists["ttZ/all/met"].values(flow=True).sum(), total, atol=1e-12)


def _region_histograms(regions: dict[str, Any]) -> ObservableHistograms:
    settings = PlotSettings(histograms={"met": HISTOGRAMS["met"]}, inputs={"toy": None}, regions=regions)
    return ObservableHistograms(settings.histograms, ["ttZ"], settings.regions, "w")


def test_a_region_window_is_half_open_and_equal_bounds_are_an_equality() -> None:
    arrays = ak.Array({"met": np.array([10.0, 20.0, 30.0]), "nzbosonslep": np.array([0, 1, 2])})
    histograms = _region_histograms({"r": {"met": [10.0, 30.0]}, "z": {"nzbosonslep": [1, 1]}})

    # as a TNAnalysis Range: low <= x < high, and low == high keeps x == low
    np.testing.assert_array_equal(histograms._region_mask(arrays, histograms.regions["r"]), [True, True, False])
    np.testing.assert_array_equal(histograms._region_mask(arrays, histograms.regions["z"]), [False, True, False])


def test_an_undefined_value_fails_every_window() -> None:
    # the ntuples write -inf for a quantity with no value, for example the same-sign mass of an OS event
    arrays = ak.Array({"mllSS1": np.array([-np.inf, 250.0, np.nan])})
    histograms = _region_histograms({"open_low": {"mllSS1": [None, 300.0]}})

    np.testing.assert_array_equal(histograms._region_mask(arrays, histograms.regions["open_low"]), [False, True, False])


def test_a_list_of_blocks_keeps_the_events_of_any_block() -> None:
    arrays = ak.Array({"nelectrons": np.array([2, 2, 1, 0]), "met": np.array([10.0, 40.0, 10.0, 40.0])})
    regions = {
        "dbcr": [
            {"nelectrons": [0, 2]},
            # ee events also need MET >= 30
            {"nelectrons": [2, 2], "met": [30.0, None]},
        ]
    }
    histograms = _region_histograms(regions)

    mask = histograms._region_mask(arrays, histograms.regions["dbcr"])
    np.testing.assert_array_equal(mask, [False, True, True, True])


def test_an_undefined_value_is_not_filled() -> None:
    arrays = ak.Array({"met": np.array([15.0, -np.inf, 25.0]), "w": np.array([1.0, 5.0, 2.0])})
    histograms = _region_histograms({"all": {}})
    histograms.reports = {"file": "ttZ.Nominal.root"}

    histograms.run(arrays)

    h = histograms.hists_collection.get_hist("ttZ/all/met")
    assert h.values(flow=True).sum() == pytest.approx(3.0)


def test_an_empty_list_of_blocks_is_refused() -> None:
    with pytest.raises(ValueError, match="empty list"):
        PlotSettings(histograms=HISTOGRAMS, inputs={"toy": None}, regions={"r": []})


def test_make_store_drops_empty_groups_and_add_stores_sums() -> None:
    settings = PlotSettings(histograms={"met": HISTOGRAMS["met"]}, inputs={"toy": None})

    filled = Hist.new.Reg(7, 0.0, 70.0, name="met").Weight()
    filled.fill([10.0, 20.0], weight=[1.0, 2.0])
    empty = Hist.new.Reg(7, 0.0, 70.0, name="met").Weight()

    store = make_store({"ttZ/all/met": filled, "dijet/all/met": empty}, ["ttZ", "dijet"], settings)
    assert list(store) == ["ttZ"]

    combined = add_stores([store, store])
    assert combined["ttZ"]["all"]["nominal"]["met"].sum().value == pytest.approx(6.0)


def test_meta_group_events_leave_their_sample_and_are_weighted() -> None:
    settings = PlotSettings(histograms={"met": HISTOGRAMS["met"]}, inputs={"toy": None}, meta_groups=["fakes"])
    histograms = ObservableHistograms(settings.histograms, ["data"], settings.regions, "w", None, settings.meta_groups)
    histograms.reports = {"file": "data.Nominal.root"}

    arrays = ak.Array(
        {
            "met": np.array([15.0, 25.0, 35.0]),
            "w": np.array([1.0, -2.0, 4.0]),
            "fakes": np.array([False, True, True]),
        }
    )
    histograms.run(arrays)

    # data is filled without weights, the fake events carry their fake-factor weights
    data = histograms.hists_collection.get_hist("data/all/met")
    fakes = histograms.hists_collection.get_hist("fakes/all/met")
    assert data.values(flow=True).sum() == pytest.approx(1.0)
    assert fakes.values(flow=True).sum() == pytest.approx(2.0)


def test_blinded_data_leaves_every_region_and_the_mc_stays() -> None:
    regions: dict[str, Any] = {"all": {}, "SR": {"met": [30.0, None]}, "CR": {"met": [None, 30.0]}}
    settings = PlotSettings(
        histograms={"met": HISTOGRAMS["met"]}, inputs={"toy": None}, regions=regions, blind_regions=["SR"]
    )
    arrays = ak.Array({"met": np.array([15.0, 25.0, 35.0, 45.0]), "w": np.array([1.0, 1.0, 1.0, 1.0])})

    sums: dict[str, dict[str, float]] = {}
    for group in ("data", "ttZ"):
        histograms = ObservableHistograms(
            settings.histograms, [group], settings.regions, "w", None, None, settings.blind_regions
        )
        histograms.reports = {"file": f"{group}.Nominal.root"}
        histograms.run(arrays)

        sums[group] = {}
        for region in regions:
            h = histograms.hists_collection.get_hist(f"{group}/{region}/met")
            sums[group][region] = float(h.values(flow=True).sum())

    # the two data events above 30 are in the signal region, also the region `all` loses them
    assert sums["data"] == {"all": 2.0, "SR": 0.0, "CR": 2.0}
    assert sums["ttZ"] == {"all": 4.0, "SR": 2.0, "CR": 2.0}


def test_a_blinded_region_must_be_a_region() -> None:
    with pytest.raises(ValueError, match=r"blind_regions names 'SR'.*\['all', 'high_met'\]"):
        PlotSettings(histograms=HISTOGRAMS, inputs={"toy": None}, regions=REGIONS, blind_regions=["SR"])


def test_make_store_clips_the_negative_bins_of_a_meta_group() -> None:
    settings = PlotSettings(histograms={"met": HISTOGRAMS["met"]}, inputs={"toy": None}, meta_groups=["fakes"])

    fakes = Hist.new.Reg(7, 0.0, 70.0, name="met").Weight()
    fakes.fill([10.0, 20.0, 20.0], weight=[-1.0, 3.0, -1.0])
    ttz = Hist.new.Reg(7, 0.0, 70.0, name="met").Weight()
    ttz.fill([10.0], weight=[-1.0])

    store = make_store({"fakes/all/met": fakes, "ttZ/all/met": ttz}, ["ttZ", "fakes"], settings)

    # the fakes are data minus prompt MC, an MC sample keeps its negative bins
    np.testing.assert_allclose(store["fakes"]["all"]["nominal"]["met"].values()[1:3], [0.0, 2.0])
    np.testing.assert_allclose(store["ttZ"]["all"]["nominal"]["met"].values()[1], -1.0)


def test_user_processors_must_be_one_chain() -> None:
    ensure_processors_registered()
    chain = {"g": {"chain": ["SafeCastProcessor"], "SafeCastProcessor": {"dtype_dct": {"met": "float32"}}}}
    assert [processor.name for processor in user_processors(chain)] == ["safeCastProcessor"]

    branches = {
        "a": {"chain": ["first"]},
        "b": {"chain": ["second"]},
        "main": {"connect": {"a": ["b", "third"]}, "third": None},
    }
    with pytest.raises(ValueError, match="one chain"):
        user_processors(branches)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"histograms": {}}, "histograms is empty"),
        ({"histograms": {"met": None}}, "histograms is empty"),
        ({"histograms": {"met": {"hist_bins": 5}}}, "hist_edges"),
        ({"inputs": {}}, "inputs is empty"),
        ({"stages": ["validation"]}, "the stages are"),
        ({"stages": ["test", "test"]}, "twice"),
        ({"regions": {"r": {"met": [5.0]}}}, "give \\[low, high\\]"),
        ({"regions": {"r": {"met": [5.0, 1.0]}}}, "low is above high"),
        ({"z_mode": "max"}, "z_mode"),
        ({"per_signal_plots": True}, "plot_signals"),
        ({"discriminants": {"one_vs_rest_log_ratio": {"class_name": "signal"}}}, "discriminants needs a model"),
        ({"weight_task": "weight_reg"}, "weight_task needs a model"),
        ({"compile": True}, "compile needs a model"),
        ({"checkpoints": []}, "checkpoints is empty"),
        ({"checkpoints": ["a.ckpt", "b.ckpt"], "stages": ["test"]}, "Set analysis_config.plot.stages=null"),
        ({"precision": "bf16"}, "precision is 'bf16'"),
        ({"region_histograms": {"nope": {"met": {"hist_edges": [0.0, 10.0]}}}}, "'nope', which is not a region"),
        ({"region_histograms": {"all": {"mll": {"hist_edges": [0.0, 10.0]}}}}, "'mll' is not in"),
        ({"region_histograms": {"all": {"met": {"var_name": "el_pt"}}}}, "`var_name` cannot change"),
        ({"region_histograms": {"all": {"met": {"edges": [0.0, 10.0]}}}}, "are not PlotConfig fields"),
        ({"region_histograms": {"all": {"met": {"hist_bins": 5, "hist_range": None}}}}, "give `hist_edges`"),
        ({"sample_pattern": r"\w+\.root$"}, "one group"),
        ({"sample_pattern": r"(\w+\.root$"}, "sample_pattern .* is not a regular expression"),
        ({"draw_workers": 0}, "draw_workers is 0"),
        ({"draw_workers": -2}, "draw_workers is -2"),
    ],
)
def test_settings_refuse_bad_values(changes: dict[str, Any], message: str) -> None:
    kwargs: dict[str, Any] = {"histograms": HISTOGRAMS, "inputs": {"toy": None}}
    kwargs.update(changes)

    with pytest.raises(ValueError, match=message):
        PlotSettings(**kwargs)


def test_a_null_histogram_is_dropped() -> None:
    # a config removes a histogram of its defaults by setting it to null
    settings = PlotSettings(histograms={**HISTOGRAMS, "ht": None}, inputs={"toy": None})

    assert list(settings.histograms) == ["met", "el_pt"]


def test_a_null_entry_drops_the_region_bins_and_the_signals_of_a_histogram() -> None:
    # a config that replaces a histogram of its defaults sets its other entries to null too
    settings = PlotSettings(
        histograms={**HISTOGRAMS, "met": None},
        inputs={"toy": None},
        regions=REGIONS,
        region_histograms={"high_met": {"met": None, "el_pt": {"hist_bins": 4}}},
        histogram_signals={"met": None, "el_pt": ["signal_500"]},
    )

    assert list(settings.region_histograms["high_met"]) == ["el_pt"]
    assert settings.histogram_signals == {"el_pt": ["signal_500"]}


def test_per_signal_plots_draw_no_copy_for_one_signal() -> None:
    kwargs: dict[str, Any] = {"histograms": HISTOGRAMS, "inputs": {"toy": None}, "per_signal_plots": True}

    one = PlotSettings(**kwargs, plot_signals=["signal_500"])
    assert one.signal_sets == [("", ["signal_500"])]

    two = PlotSettings(**kwargs, plot_signals=["signal_500", "signal_1000"])
    assert two.signal_sets == [
        ("", ["signal_500", "signal_1000"]),
        ("_signal_500", ["signal_500"]),
        ("_signal_1000", ["signal_1000"]),
    ]


def test_draw_workers_minus_one_is_a_process_per_cpu_core(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("os.cpu_count", lambda: 6)
    settings = PlotSettings(histograms=HISTOGRAMS, inputs={"toy": None}, draw_workers=-1)
    assert settings.draw_workers == 6


def test_the_task_is_the_only_classification_task() -> None:
    model = Checkpoint.__new__(Checkpoint)
    model.backbone = SimpleNamespace(tasks=[ClassificationTask(2, task_name="clf")])  # type: ignore[assignment]
    assert model._classification_task(None) == "clf"

    model.backbone = SimpleNamespace(  # type: ignore[assignment]
        tasks=[ClassificationTask(2, task_name="a"), ClassificationTask(3, task_name="b")]
    )
    assert model._classification_task("b") == "b"

    with pytest.raises(ValueError, match=r"set analysis_config.plot.task"):
        model._classification_task(None)

    with pytest.raises(ValueError, match="classification tasks of the model"):
        model._classification_task("c")


class FoldCheckpoint:
    """A checkpoint that only knows its fold, `(current_fold, n_folds)` from the file name `f<fold>_of_<n>`."""

    def __init__(self, path: str, settings: PlotSettings) -> None:
        self.path = path
        name = Path(path).stem
        self.folding: KFolding | None = None
        if name.startswith("f"):
            fold, n_folds = name.removeprefix("f").split("_of_")
            self.folding = KFolding(int(fold), int(n_folds), skip_val=True)


def _fold_paths(tmp_path: Path, names: list[str]) -> list[str]:
    paths = []
    for name in names:
        paths.append(str(tmp_path / f"{name}.ckpt"))

    return paths


def test_fold_checkpoints_go_to_the_fold_they_held_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(plot_module, "Checkpoint", FoldCheckpoint)
    settings = PlotSettings(histograms=HISTOGRAMS, inputs={"toy": None})

    # the list order does not matter, each checkpoint names the fold it held out
    paths = _fold_paths(tmp_path, ["f2_of_3", "f0_of_3", "f1_of_3"])
    checkpoints = TrainedModel._fold_checkpoints(paths, settings)

    names = []
    for checkpoint in checkpoints:
        names.append(Path(checkpoint.path).stem)

    assert names == ["f0_of_3", "f1_of_3", "f2_of_3"]


@pytest.mark.parametrize(
    ("names", "error", "message"),
    [
        (["f0_of_2", "no_folds"], ValueError, "holds out no fold"),
        (["f0_of_3", "f1_of_3"], ValueError, "one of 3 folds"),
        (["f0_of_2", "f0_of_2"], ValueError, "both hold out fold 0"),
    ],
)
def test_fold_checkpoints_must_hold_out_every_fold_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: list[str], error: type[Exception], message: str
) -> None:
    monkeypatch.setattr(plot_module, "Checkpoint", FoldCheckpoint)
    settings = PlotSettings(histograms=HISTOGRAMS, inputs={"toy": None})

    with pytest.raises(error, match=message):
        TrainedModel._fold_checkpoints(_fold_paths(tmp_path, names), settings)


class ServedCheckpoint(FoldCheckpoint):
    """A fold checkpoint with what `served_models` reads, trained with a recompile limit of 4."""

    def __init__(self, path: str, settings: PlotSettings) -> None:
        super().__init__(path, settings)
        self.backbone = torch.nn.Identity()
        self.backbone.source_names = ["toy"]  # type: ignore[assignment]
        self.labels = {"signal": 0, "background": 1}
        self.task = "classification"
        self.composition = None
        self.compile_kwargs = {"backend": "eager"}
        self.recompile_limit = 4


@pytest.mark.parametrize(("names", "limit"), [(["f0_of_3", "f1_of_3", "f2_of_3"], 12), (["single"], 4)])
def test_each_fold_brings_its_recompile_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: list[str], limit: int
) -> None:
    # the folds run one compiled `forward`, torch counts the recompiles of a function over all the models
    monkeypatch.setattr(plot_module, "Checkpoint", ServedCheckpoint)
    settings = PlotSettings(histograms=HISTOGRAMS, inputs={"toy": None}, checkpoints=_fold_paths(tmp_path, names))

    for batch_model in TrainedModel(settings).served_models().values():
        assert isinstance(batch_model, BatchModel)
        assert batch_model.recompile_limit == limit


def test_a_missing_checkpoint_is_named() -> None:
    settings = PlotSettings(histograms=HISTOGRAMS, inputs={"toy": None}, checkpoints=["missing.ckpt"])

    with pytest.raises(FileNotFoundError, match=r"missing.ckpt, which does not exist"):
        Checkpoint("missing.ckpt", settings)


def test_z_scale_shows_the_z_of_all_folds() -> None:
    settings = PlotSettings(histograms=HISTOGRAMS, inputs={"toy": None})
    folding = KFolding(0, 10)

    assert z_scale(settings, folding, "test") == pytest.approx(1.0 / np.sqrt(10.0))
    assert z_scale(settings, folding, "train") == pytest.approx(1.0 / np.sqrt(10.0 / 8.0))
    assert z_scale(settings, None, "test") is None


# the training of the stub checkpoint: the electron pT for the model, the event number for the split, the weight
TRAINING_COLLATE = {
    "modalities": {"el": ["el_pt"]},
    "modalities_metadata": {"events": ["eventNumber", "eventWeight", "source_id"]},
}
TRAINING_PROCESSORS = {
    "start_graph": {
        "chain": ["CheckpointProcessor", "StageSplitProcessor", "WeightsProcessor"],
        "root_processors": ["StageSplitProcessor", "WeightsProcessor"],
        "CheckpointProcessor": {"name": "input"},
        "StageSplitProcessor": {"branch": "eventNumber", "divisor": 2, "splits": {"train": [0], "test": [1]}},
        "WeightsProcessor": {"weights_field": "eventWeight", "drop_source": True},
    }
}


def _stub_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data: dict[str, Any],
    sources: list[str] | None = None,
    composition: bool = True,
    compile_kwargs: dict[str, Any] | None = None,
) -> str:
    """A checkpoint of the stub backbone, fold 1 of 2, with the hyperparameters that a training saves."""
    names = sources or ["toy"]

    training_sources = []
    for index, name in enumerate(names):
        source = {
            "name": name,
            "id": index,
            "data": data,
            "collate": TRAINING_COLLATE,
            "processors": TRAINING_PROCESSORS,
        }
        training_sources.append(source)

    hparams: dict[str, Any] = {
        "run_name": "toy_run_fold1",
        "model_conf": {
            "backbone": {"compile_kwargs": compile_kwargs or {"backend": "eager"}, "recompile_limit": 4},
            "tasks": [{"name": "classification", "classes": ["signal", "background"]}],
            "tracker_composition": {"task": "classification", "weight_task": "weight_reg"},
        },
        "sources_conf": {"sources": training_sources},
        "dataset_conf": {"k_folding": {"current_fold": 1, "n_folds": 2, "skip_val": True}},
    }

    # without the tracker composition the checkpoint has no weight head to correct the classifier
    if not composition:
        del hparams["model_conf"]["tracker_composition"]

    path = tmp_path / "toy_run_fold1.ckpt"
    torch.save({"hyper_parameters": hparams}, path)

    def load_checkpoint(ckpt_path: str, disable_compile: bool, disable_trackers: bool) -> SimpleNamespace:
        backbone = StubBackbone()
        backbone.source_names = list(names)
        return SimpleNamespace(model=backbone, hparams=hparams)

    monkeypatch.setattr(plot_module, "load_checkpoint", load_checkpoint)
    return str(path)


def test_the_server_compiles_a_model_without_cuda_graphs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A training may use them, but the requests to the server have any number of events."""
    compile_kwargs = {"fullgraph": True, "dynamic": True, "mode": "reduce-overhead"}
    path = _stub_checkpoint(tmp_path, monkeypatch, {}, compile_kwargs=compile_kwargs)
    settings = PlotSettings(
        histograms={"met": HISTOGRAMS["met"]}, inputs={"toy": None}, checkpoints=[path], compile=True
    )

    assert Checkpoint(path, settings).compile_kwargs == {"fullgraph": True, "dynamic": True}


def test_a_checkpoint_gives_the_inputs_their_training_source_and_fold(
    ntuples: Path, results_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _stub_checkpoint(tmp_path, monkeypatch, _root_data(ntuples))

    scores = {"hist_bins": 10, "hist_range": [0.0, 1.0]}
    observables = {"classification_background": scores, "classification_corrected_background": scores}

    # the input names no files, no processors and no collate: all of them are those of the training
    plot_config = _plot_config(
        inputs={"slt": {}}, checkpoints=[path], stages=["test"], histograms=observables, regions=None, compile=True
    )
    _run(_config(plot_config), run_name=None)

    # the plot directory is the run of the training
    store = load_pickle(str(results_dir / "plots" / "toy_run_fold1" / "test" / "slt" / "hists.p"))

    # the test fold of fold 1 of 2 holds the odd event numbers: the ttZ events 1 and 3 of the SLT file
    ttz = NTUPLES["SLT/ttZ.Nominal.root"]
    logits, weights = [], []
    for event_number in (1, 3):
        logits.append(sum(ttz["el_pt"][event_number]))
        weights.append(ttz["eventWeight"][event_number])

    probabilities = 1.0 / (1.0 + np.exp(-np.asarray(logits)))
    expected, _ = np.histogram(probabilities, bins=10, range=(0.0, 1.0), weights=weights)
    np.testing.assert_allclose(
        store["ttZ"]["all"]["nominal"]["classification_background"].values(), expected, atol=1e-6
    )

    # the tracker composition of the checkpoint gives the corrected scores
    corrected = store["ttZ"]["all"]["nominal"]["classification_corrected_background"]
    np.testing.assert_allclose(corrected.values(flow=True).sum(), sum(weights), atol=1e-6)


def _region_processor(
    ntuples: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, discriminants: dict[str, Any], composition: bool
) -> MLScoreProcessor:
    """The score processor of the stub checkpoint, whose training yields are 1 for signal and 4 for background."""
    path = _stub_checkpoint(tmp_path, monkeypatch, _root_data(ntuples), composition=composition)
    monkeypatch.setattr(plot_module, "resolve_source_training_yields", lambda *args: {"signal": 1.0, "background": 4.0})

    settings = PlotSettings(**_plot_config(inputs={"slt": {}}, checkpoints=[path], discriminants=discriminants))
    model = TrainedModel(settings)
    source = SourcesConfigBuilder.build_source(model.input_source(settings.inputs["slt"]))

    # one checkpoint scores with one processor, the folds of several checkpoints with a KFoldModelProcessor
    processor = model.score_processor(source, "toy", settings.discriminants)
    assert isinstance(processor, MLScoreProcessor)

    return processor


def test_a_prior_free_kind_scores_only_the_corrected_output(
    ntuples: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    discriminants = {
        "region_physical": {"kind": "argmax", "classes": ["signal", "background"]},
        "region": {"kind": "prior_free_argmax", "classes": ["signal", "background"]},
    }
    processor = _region_processor(ntuples, tmp_path, monkeypatch, discriminants, composition=True)

    assert processor.discriminant_names == {
        "classification": ["region_physical"],
        "classification_corrected": ["region_physical", "region"],
    }


def test_a_prior_free_kind_needs_a_weight_head(ntuples: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    discriminants = {"region": {"kind": "prior_free_argmax", "classes": ["signal", "background"]}}
    with pytest.raises(ValueError, match="needs a weight head"):
        _region_processor(ntuples, tmp_path, monkeypatch, discriminants, composition=False)


class MeanHeadStubBackbone(StubBackbone):
    """The stub backbone with the mean weight head `weight_head`."""

    def __init__(self, weight_head: MeanWeightRegressionTask) -> None:
        super().__init__()
        self.tasks = [ClassificationTask(n_classes=2), weight_head]


def _mean_head_processor(
    ntuples: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    discriminants: dict[str, Any],
    weight_head: MeanWeightRegressionTask,
) -> MLScoreProcessor:
    """The score processor of the stub checkpoint with the mean weight head `weight_head`."""
    path = _stub_checkpoint(tmp_path, monkeypatch, _root_data(ntuples))
    hparams = torch.load(path, weights_only=False)["hyper_parameters"]
    monkeypatch.setattr(
        plot_module,
        "load_checkpoint",
        lambda *args, **kwargs: SimpleNamespace(model=MeanHeadStubBackbone(weight_head), hparams=hparams),
    )
    monkeypatch.setattr(plot_module, "resolve_source_training_yields", lambda *args: {"signal": 1.0, "background": 4.0})

    settings = PlotSettings(**_plot_config(inputs={"slt": {}}, checkpoints=[path], discriminants=discriminants))
    model = TrainedModel(settings)
    source = SourcesConfigBuilder.build_source(model.input_source(settings.inputs["slt"]))
    processor = model.score_processor(source, "toy", settings.discriminants)
    assert isinstance(processor, MLScoreProcessor)

    return processor


def _head_without_background_z() -> MeanWeightRegressionTask:
    """A mean weight head whose only source `toy` has no Z for background, a class without training events there."""
    return MeanWeightRegressionTask(
        n_classes=2,
        task_name="weight_reg",
        z_per_source_class=[[0.5, 0.0]],
        z_per_source_class_valid=[[True, False]],
        z_source_names=["toy"],
    )


def test_event_counts_argmax_divides_by_the_mean_weights_of_the_weight_head(
    ntuples: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weight_head = MeanWeightRegressionTask(n_classes=2, task_name="weight_reg", z_per_class=[0.5, 2.0])
    discriminants = {"region": {"kind": "event_counts_argmax", "classes": ["signal", "background"]}}
    processor = _mean_head_processor(ntuples, tmp_path, monkeypatch, discriminants, weight_head)

    # the classifier alone holds no mean weights to divide out, only the corrected output gets the field
    assert processor.discriminant_names == {"classification": [], "classification_corrected": ["region"]}

    instances = processor.ml_discriminants["classification_corrected"]._discriminant_instances
    assert instances is not None
    region = instances["region"]
    assert isinstance(region, EventCountsArgmax)
    assert region.class_means == [0.5, 2.0]


def test_a_class_without_mean_weight_does_not_stop_the_other_discriminants(
    ntuples: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without `event_counts_argmax` the plot never reads the Z table of the weight head."""
    discriminants = {"region": {"kind": "prior_free_argmax", "classes": ["signal", "background"]}}
    processor = _mean_head_processor(ntuples, tmp_path, monkeypatch, discriminants, _head_without_background_z())

    assert processor.discriminant_names == {"classification": [], "classification_corrected": ["region"]}


def test_event_counts_argmax_names_a_class_without_mean_weight(
    ntuples: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    signal_only = {"region": {"kind": "event_counts_argmax", "classes": ["signal"]}}
    processor = _mean_head_processor(ntuples, tmp_path, monkeypatch, signal_only, _head_without_background_z())

    instances = processor.ml_discriminants["classification_corrected"]._discriminant_instances
    assert instances is not None
    region = instances["region"]
    assert isinstance(region, EventCountsArgmax)
    assert region.class_means == [0.5]

    # background, label index 1, has no Z in the source
    both = {"region": {"kind": "event_counts_argmax", "classes": ["signal", "background"]}}
    with pytest.raises(ValueError, match=r"\[1\] have no mean MC weight"):
        _mean_head_processor(ntuples, tmp_path, monkeypatch, both, _head_without_background_z())


def test_training_split_gives_an_input_the_fold_of_the_checkpoint() -> None:
    source: dict[str, Any] = {"processors": copy.deepcopy(PROCESSORS), "data": {"reader": "root", "paths": ["a.root"]}}
    source["processors"]["start_graph"]["chain"].insert(1, "StageSplitProcessor")
    source["processors"]["start_graph"]["StageSplitProcessor"] = {"branch": "eventNumber"}

    out = training_split(source, {}, KFolding(3, 10))

    split = out["processors"]["start_graph"]["StageSplitProcessor"]
    assert split["divisor"] == 10
    assert split["splits"] == KFolding(3, 10).splits()


def test_training_split_copies_the_split_of_a_checkpoint_without_folds() -> None:
    source: dict[str, Any] = {"processors": copy.deepcopy(PROCESSORS), "data": {"reader": "root", "paths": ["a.root"]}}
    source["processors"]["start_graph"]["chain"].insert(1, "StageSplitProcessor")
    source["processors"]["start_graph"]["StageSplitProcessor"] = {"branch": "eventNumber"}

    training_settings = {"branch": "eventNumber", "divisor": 5, "splits": {"train": [0, 1, 2], "val": [3], "test": [4]}}
    training = {
        "processors": {"start_graph": {"chain": ["StageSplitProcessor"], "StageSplitProcessor": training_settings}}
    }

    out = training_split(source, training, None)

    assert out["processors"]["start_graph"]["StageSplitProcessor"] == training_settings


def test_the_plot_directory_is_the_training_run() -> None:
    one = PlotSettings(histograms=HISTOGRAMS, inputs={"toy": None}, checkpoints=["a.ckpt"])
    folds = PlotSettings(histograms=HISTOGRAMS, inputs={"toy": None}, checkpoints=["a.ckpt", "b.ckpt"])
    hparams = {
        "run_name": "run_fold1",
        "dataset_conf": {"k_folding": {"current_fold": 1, "n_folds": 2, "skip_val": True}},
    }

    assert plot_run_name("mine", one, hparams) == "mine"
    assert plot_run_name(None, one, hparams) == "run_fold1"

    # the folds of one k-fold training share the run name before `_fold<k>`
    assert plot_run_name(None, folds, hparams) == "run"

    # without checkpoints the directory gets the time
    inputs_only = PlotSettings(histograms=HISTOGRAMS, inputs={"toy": None})
    assert plot_run_name(None, inputs_only, None).startswith("plot_")


def test_an_input_reads_a_training_source_of_the_checkpoint(
    ntuples: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _stub_checkpoint(tmp_path, monkeypatch, _root_data(ntuples), sources=["run2", "run3"])
    model = TrainedModel(PlotSettings(histograms=HISTOGRAMS, inputs={"toy": None}, checkpoints=[path]))

    assert model.model_source(PlotInput("slt", source="run3")) == "run3"
    assert model.input_source(PlotInput("slt", source="run3"))["id"] == 1

    with pytest.raises(ValueError, match="set `source`"):
        model.model_source(PlotInput("slt"))

    with pytest.raises(ValueError, match="has no source 'run4'"):
        model.model_source(PlotInput("slt", source="run4"))

    with pytest.raises(ValueError, match="the collate comes from the checkpoint"):
        model.input_source(PlotInput("slt", source="run2", collate=COLLATE))


def test_an_input_without_checkpoints_needs_its_files_and_processors() -> None:
    settings = PlotSettings(histograms=HISTOGRAMS, inputs={"toy": {"data": {"reader": "root", "paths": ["a.root"]}}})
    with pytest.raises(ValueError, match="needs `data` and `processors`"):
        plot_sources(settings, None)

    settings = PlotSettings(histograms=HISTOGRAMS, inputs={"toy": {"source": "run2"}})
    with pytest.raises(ValueError, match="`source` names a training source"):
        plot_sources(settings, None)


def _expand_config(**changes: Any) -> DictConfig:
    """A plot block with one copy of each `{mass}` entry for the masses 500 and 600."""
    # the discriminants need a model, the settings do not open the checkpoint
    plot_config: dict[str, Any] = {
        "inputs": {"toy": None},
        "checkpoints": ["model.ckpt"],
        "expand": {"mass": [500, 600]},
        "discriminants": {
            "log_ratio_m{mass}": {
                "kind": "groups_log_ratio",
                "signal_classes": ["signal_{mass}"],
                "background_classes": ["ttbar"],
            },
        },
        "histograms": {
            "met": {"hist_bins": 10, "hist_range": [0.0, 500.0]},
            "classification_log_ratio_m{mass}": {"hist_bins": 4, "hist_range": [-2.0, 2.0], "xlabel": "$s_{{mass}}$"},
        },
        "regions": {"SR": {"met": [100, None]}},
        "region_histograms": {"SR": {"classification_log_ratio_m{mass}": {"hist_bins": 8}}},
        "blind_regions": ["SR"],
        "sample_labels": {"signal_{mass}": "$H_{{mass}}$"},
    }
    plot_config.update(changes)
    return _config(plot_config)


def test_expand_copies_every_entry_with_the_placeholder() -> None:
    """A copy has the value in its name and in everything below it, the other entries stay as they are."""
    settings = plot_settings(_expand_config())

    assert list(settings.histograms) == ["met", "classification_log_ratio_m500", "classification_log_ratio_m600"]
    assert settings.histograms["classification_log_ratio_m600"].xlabel == "$s_{600}$"
    assert settings.region_histograms["SR"]["classification_log_ratio_m500"].hist_bins == 8
    assert settings.sample_labels == {"signal_500": "$H_{500}$", "signal_600": "$H_{600}$"}

    names = [discriminant.name for discriminant in settings.discriminants]
    assert names == ["log_ratio_m500", "log_ratio_m600"]
    assert settings.discriminants[1].signal_classes == ["signal_600"]


def test_expand_copies_the_strings_of_a_list() -> None:
    settings = plot_settings(
        _expand_config(
            regions={"SR_m{mass}": {"met": [100, None]}}, blind_regions=["SR_m{mass}"], region_histograms=None
        )
    )

    assert list(settings.regions) == ["SR_m500", "SR_m600"]
    assert settings.blind_regions == ["SR_m500", "SR_m600"]


def test_expand_refuses_a_placeholder_outside_a_copied_entry() -> None:
    """A placeholder in the value of an entry without it in the name would stay in the config."""
    with pytest.raises(ValueError, match="only an entry whose name holds \\{mass\\}"):
        plot_settings(_expand_config(weight_field="w_{mass}"))


def test_expand_refuses_a_copy_with_the_name_of_an_entry() -> None:
    histograms = {
        "classification_log_ratio_m500": {"hist_bins": 4, "hist_range": [-2.0, 2.0]},
        "classification_log_ratio_m{mass}": {"hist_bins": 4, "hist_range": [-2.0, 2.0]},
    }
    with pytest.raises(ValueError, match="'classification_log_ratio_m500' twice"):
        plot_settings(_expand_config(histograms=histograms))


def test_expand_refuses_empty_values() -> None:
    with pytest.raises(ValueError, match=r"expand.mass is empty"):
        plot_settings(_expand_config(expand={"mass": []}))
