from pathlib import Path
from typing import Any

import argparse

import hist
import numpy as np
import pytest
import uproot
from f9columnar.utils.helpers import dump_pickle
from hist import Hist
from omegaconf import OmegaConf

from seesawml.analysis.pickle_hists import run_plot_unpickle, unpickle_entries, write_root_files

REGIONS = ["SR", "VR"]


def make_hist(values: list[float], weight: float) -> Hist:
    """Return a 2-bin histogram on [0, 2) with flow bins, filled with `values` at `weight`."""
    h = Hist(hist.axis.Regular(2, 0.0, 2.0, name="mll"), storage=hist.storage.Weight())
    h.fill(mll=values, weight=[weight] * len(values))
    return h


def make_store(weights: dict[str, float]) -> dict[str, Any]:
    """Return a store in the layout of `seesawml plot`, one entry below, one in each bin and one above the axis."""
    store: dict[str, Any] = {}
    for group, weight in weights.items():
        store[group] = {}
        for region in REGIONS:
            store[group][region] = {"nominal": {"mll": make_hist([-1.0, 0.5, 1.5, 3.0], weight)}}

    return store


def test_entries_sum_the_groups_of_sample_datasets() -> None:
    """A group that no entry lists, for example a signal mass that the plots do not show, is an entry of its own."""
    store = make_store({"ttW": 1.0, "ttZ": 2.0, "data": 1.0, "signal_500": 0.5, "signal_600": 0.5})
    sample_datasets = {
        "othertop": ["ttW", "ttZ"],
        "data": ["data"],
        "tau_fakes": ["tau_fakes"],
        "signal_500": ["signal_500"],
    }

    entries = unpickle_entries(store, sample_datasets)

    assert entries == {
        "othertop": ["ttW", "ttZ"],
        "data": ["data"],
        "tau_fakes": [],
        "signal_500": ["signal_500"],
        "signal_600": ["signal_600"],
    }


def test_a_listed_group_without_histograms_warns(caplog: pytest.LogCaptureFixture) -> None:
    """A misspelled group would shrink its entry without a trace."""
    store = make_store({"ttW": 1.0})

    entries = unpickle_entries(store, {"othertop": ["ttW", "ttZZ"]})

    assert entries == {"othertop": ["ttW"]}
    assert "['ttZZ']" in caplog.text


def test_entries_without_sample_datasets_keep_every_group() -> None:
    store = make_store({"ttW": 1.0, "data": 1.0})

    assert unpickle_entries(store, None) == {"ttW": ["ttW"], "data": ["data"]}


def test_entry_name_of_an_unlisted_group_raises() -> None:
    store = make_store({"othertop": 1.0, "ttW": 1.0})

    with pytest.raises(ValueError, match="'othertop' is not in its sample_datasets entry"):
        unpickle_entries(store, {"othertop": ["ttW"]})


def test_write_root_files(tmp_path: Path) -> None:
    """Each region gets a TH1D of each entry, with the flow bins and the sum of the squared weights."""
    store_path = tmp_path / "hists.p"
    dump_pickle(str(store_path), make_store({"ttW": 1.0, "ttZ": 2.0, "data": 1.0}))

    sample_datasets = {"othertop": ["ttW", "ttZ"], "data": ["data"], "tau_fakes": ["tau_fakes"]}
    paths = write_root_files(str(store_path), str(tmp_path / "root"), sample_datasets)

    assert len(paths) == len(REGIONS) * 3
    for region in REGIONS:
        with uproot.open(tmp_path / "root" / region / "othertop.Nominal.root") as root_file:
            h = root_file["mll"]
            assert h.classname == "TH1D"
            np.testing.assert_allclose(h.values(flow=True), [3.0, 3.0, 3.0, 3.0])
            np.testing.assert_allclose(h.variances(flow=True), [5.0, 5.0, 5.0, 5.0])

        # an entry without groups in the store still gets a file, with empty histograms
        with uproot.open(tmp_path / "root" / region / "tau_fakes.Nominal.root") as root_file:
            np.testing.assert_allclose(root_file["mll"].values(flow=True), [0.0, 0.0, 0.0, 0.0])


def test_the_th1d_takes_the_name_of_the_observable(tmp_path: Path) -> None:
    """TRExFitter looks the histogram up by `HistoName`, the observable name, whatever the `Hist` is called."""
    h = Hist(hist.axis.Regular(2, 0.0, 2.0, name="axis"), name="other", storage=hist.storage.Weight())
    store_path = tmp_path / "hists.p"
    dump_pickle(str(store_path), {"ttW": {"SR": {"nominal": {"mllSS1": h}}}})

    write_root_files(str(store_path), str(tmp_path / "root"), None)

    with uproot.open(tmp_path / "root" / "SR" / "ttW.Nominal.root") as root_file:
        assert root_file.keys() == ["mllSS1;1"]
        assert root_file["mllSS1"].member("fName") == "mllSS1"


def test_a_second_run_removes_the_files_of_old_entries(tmp_path: Path) -> None:
    """A TRExFitter config that still names a dropped entry must not read the histograms of an older run."""
    store_path = tmp_path / "hists.p"
    dump_pickle(str(store_path), make_store({"ttW": 1.0, "data": 1.0}))
    write_root_files(str(store_path), str(tmp_path / "root"), None)

    dump_pickle(str(store_path), make_store({"ttW": 1.0}))
    write_root_files(str(store_path), str(tmp_path / "root"), None)

    for region in REGIONS:
        assert sorted(path.name for path in (tmp_path / "root" / region).iterdir()) == ["ttW.Nominal.root"]


def _plot_unpickle_config(stages: list[str] | None) -> Any:
    plot = {
        "inputs": {"SLT": None, "DLT": None},
        "histograms": {"mll": {"hist_bins": 2, "hist_range": [0.0, 2.0]}},
        "stages": stages,
        "combine": True,
    }
    return OmegaConf.create({"analysis_config": {"plot": plot}})


def test_run_writes_every_stage_and_input_of_the_plot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The files follow `<output dir>/<stage>/<input>/<region>/<entry>.Nominal.root`, as in the docs."""
    monkeypatch.setenv("ANALYSIS_ML_RESULTS_DIR", str(tmp_path))
    run_dir = tmp_path / "plots" / "plots_v1"
    for stage in ("val", "test"):
        for name in ("SLT", "DLT", "combined"):
            (run_dir / stage / name).mkdir(parents=True)
            dump_pickle(str(run_dir / stage / name / "hists.p"), make_store({"ttW": 1.0}))

    run_plot_unpickle(_plot_unpickle_config(["val", "test"]), argparse.Namespace(run_name="plots_v1", output_dir=None))

    for stage in ("val", "test"):
        for name in ("SLT", "DLT", "combined"):
            for region in REGIONS:
                assert (run_dir / "root" / stage / name / region / "ttW.Nominal.root").exists()

    # without stages the plot writes to `all`, and --output-dir moves the ROOT files
    (run_dir / "all" / "SLT").mkdir(parents=True)
    dump_pickle(str(run_dir / "all" / "SLT" / "hists.p"), make_store({"ttW": 1.0}))
    config = _plot_unpickle_config(None)
    config.analysis_config.plot.inputs = {"SLT": None}
    config.analysis_config.plot.combine = False

    run_plot_unpickle(config, argparse.Namespace(run_name="plots_v1", output_dir=str(tmp_path / "trex")))

    assert (tmp_path / "trex" / "all" / "SLT" / "SR" / "ttW.Nominal.root").exists()


def test_run_without_the_plot_names_the_run_name_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without checkpoints the default run name is a new timestamp, so the plot run must be named."""
    monkeypatch.setenv("ANALYSIS_ML_RESULTS_DIR", str(tmp_path))

    with pytest.raises(FileNotFoundError, match="Give --run-name of the plot run"):
        run_plot_unpickle(_plot_unpickle_config(None), argparse.Namespace(run_name=None, output_dir=None))


def test_write_root_files_rejects_an_empty_store(tmp_path: Path) -> None:
    store_path = tmp_path / "hists.p"
    dump_pickle(str(store_path), {})

    with pytest.raises(ValueError, match="holds no groups"):
        write_root_files(str(store_path), str(tmp_path / "root"), None)
