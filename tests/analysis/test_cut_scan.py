import argparse
import json
from pathlib import Path
from typing import Any

import hist
import numpy as np
import pytest
from f9columnar.utils.helpers import dump_pickle
from hist import Hist
from omegaconf import OmegaConf
from seesawml.analysis.cut_scan import (
    CutScanSettings,
    render_json,
    run_cut_scan,
    scan_store,
    signal_cut,
)
from seesawml.analysis.plot import PlotSettings

# the centres of 40 bins of 0.25 on [0, 10)
CENTRES = 0.125 + 0.25 * np.arange(40)


def settings(**overrides: Any) -> CutScanSettings:
    kwargs: dict[str, Any] = {
        "observable": "score",
        "regions": {"ee": "SR_ee", "mm": "SR_mm"},
        "masses": [500, 600],
        "signal": "signal_{mass}",
        "inputs": {"Run2": ["SLT"]},
    }
    kwargs.update(overrides)
    return CutScanSettings(**kwargs)


def plot_config() -> dict[str, Any]:
    regions = {
        "SR_ee": {"channel": [0, 0], "score": [1.0, None]},
        "SR_mm": {"channel": [1, 1], "score": [2.0, None]},
        "SR": [{"channel": [0, 0], "score": [1.0, None]}, {"channel": [1, 1], "score": [2.0, None]}],
    }

    return {
        "inputs": {"SLT": None},
        "histograms": {"score": {"hist_bins": 40, "hist_range": [0.0, 10.0]}},
        "regions": regions,
    }


def score_hist(values: np.ndarray) -> Hist:
    """Return a score histogram of 40 bins on [0, 10) with these values, their variances, and empty flow bins."""
    h = Hist(hist.axis.Regular(40, 0.0, 10.0, name="score"), storage=hist.storage.Weight())
    view = h.view(flow=False)
    view["value"] = values
    view["variance"] = values
    return h


def make_store() -> dict[str, Any]:
    """Return a store in the layout of `seesawml plot`: a falling background and signals at high score."""
    shapes = {
        "diboson": 50.0 * np.exp(-CENTRES),
        "signal_500": 0.5 * np.exp(-0.5 * ((CENTRES - 6.0) / 1.0) ** 2),
        "signal_600": 0.5 * np.exp(-0.5 * ((CENTRES - 7.0) / 1.0) ** 2),
    }

    # the regions keep the events at or above their score cut
    above = {"SR_ee": CENTRES >= 1.0, "SR_mm": CENTRES >= 2.0}

    store: dict[str, Any] = {}
    for group, values in shapes.items():
        store[group] = {}
        for region, mask in above.items():
            store[group][region] = {"nominal": {"score": score_hist(values * mask)}}

    return store


def test_signal_cut_keeps_the_fraction_of_the_signal() -> None:
    """Ten bins of one event each: the highest cut that keeps 95 % of the signal is 0, that keeps 70 % is 3."""
    signal = np.ones(10)
    edges = np.arange(11.0)

    assert signal_cut(signal, edges, 0.95) == 0.0
    assert signal_cut(signal, edges, 0.7) == 3.0
    assert signal_cut(np.zeros(10), edges, 0.95) is None


def test_scan_finds_higher_cuts_for_heavier_signals() -> None:
    """The signal of 600 sits higher in the score than that of 500, so its cuts are higher."""
    cuts = scan_store([make_store()], PlotSettings(**plot_config()), settings())

    # 95 % of a Gaussian of width 1 lies above 1.64 below its mean
    assert cuts == {"ee": {500: 4.25, 600: 5.25}, "mm": {500: 4.25, 600: 5.25}}


def test_scan_reads_the_observable_of_each_mass() -> None:
    """With `{mass}` in the observable each mass reads its own score. The same shapes give the same cuts."""
    store = make_store()
    for regions in store.values():
        for variations in regions.values():
            score = variations["nominal"]["score"]
            variations["nominal"] = {"score_m500": score.copy(), "score_m600": score.copy()}

    plot_settings = plot_config()
    plot_settings["histograms"] = {
        "score_m500": {"hist_bins": 40, "hist_range": [0.0, 10.0]},
        "score_m600": {"hist_bins": 40, "hist_range": [0.0, 10.0]},
    }
    plot_settings["regions"] = {"SR_ee": {"channel": [0, 0]}, "SR_mm": {"channel": [1, 1]}, "SR": {"channel": [0, 1]}}
    plot = PlotSettings(**plot_settings)
    scan = settings(observable="score_m{mass}")
    scan.check_plot(plot)

    reference = PlotSettings(**{**plot_settings, "histograms": {"score": {"hist_bins": 40, "hist_range": [0.0, 10.0]}}})
    expected = scan_store([make_store()], reference, settings())

    assert scan_store([store], plot, scan) == expected

    with pytest.raises(ValueError, match="gives 'score_m500' for 500, which the plot does not fill"):
        settings(observable="score_m{mass}").check_plot(reference)


def test_scan_sums_the_stores_of_its_inputs() -> None:
    """The signal of 500 is in one input and that of 600 in the other, so the scan of both finds both cuts."""
    plot = PlotSettings(**plot_config())
    first = make_store()
    del first["signal_600"]
    second = make_store()
    del second["signal_500"]

    assert scan_store([first, second], plot, settings()) == scan_store([make_store()], plot, settings())


def test_json_has_a_row_for_each_mass_and_null_without_a_cut() -> None:
    cuts: dict[str, dict[int, float | None]] = {"ee": {500: -0.25, 600: None}, "mm": {500: 1.5, 600: 2.0}}

    text = render_json(cuts, [500, 600])

    assert text == '{\n  "500": {"ee": -0.25, "mm": 1.5},\n  "600": {"ee": null, "mm": 2.0}\n}\n'


def test_scan_of_a_misspelled_signal_raises() -> None:
    plot = PlotSettings(**plot_config())

    with pytest.raises(ValueError, match="names no entry of the plot at any mass"):
        scan_store([make_store()], plot, settings(signal="sig_{mass}"))


def test_settings_check_the_plot() -> None:
    plot = PlotSettings(**plot_config())

    with pytest.raises(ValueError, match="gives 'mll' for 500, which the plot does not fill"):
        settings(observable="mll").check_plot(plot)

    with pytest.raises(ValueError, match="'SR_em', which is not a region of the plot"):
        settings(regions={"em": "SR_em"}).check_plot(plot)

    with pytest.raises(ValueError, match="'SR', which has 2 blocks"):
        settings(regions={"all": "SR"}).check_plot(plot)

    with pytest.raises(ValueError, match=r"inputs.Run2 names 'combined', which is not an input of the plot"):
        settings(inputs={"Run2": ["SLT", "combined"]}).check_plot(plot)

    with pytest.raises(ValueError, match="give the entry of each mass with"):
        settings(signal="signal_500")

    with pytest.raises(ValueError, match="inputs is empty"):
        settings(inputs={})

    with pytest.raises(ValueError, match=r"inputs.Run2 is empty"):
        settings(inputs={"Run2": []})

    for fraction in (0.0, 1.5):
        with pytest.raises(ValueError, match=f"signal_fraction is {fraction}"):
            settings(signal_fraction=fraction)


def test_run_writes_the_cuts_of_each_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The cuts of a scan go to its stage directory, as `cut_scan_<name>.json`."""
    monkeypatch.setenv("ANALYSIS_ML_RESULTS_DIR", str(tmp_path))
    store_dir = tmp_path / "plots" / "plots_v1" / "all" / "SLT"
    store_dir.mkdir(parents=True)
    dump_pickle(str(store_dir / "hists.p"), make_store())

    scan = {
        "observable": "score",
        "regions": {"ee": "SR_ee", "mm": "SR_mm"},
        "masses": [500, 600],
        "signal": "signal_{mass}",
        "inputs": {"Run2": ["SLT"]},
    }
    config = OmegaConf.create({"analysis_config": {"plot": plot_config(), "cut_scan": scan}})

    run_cut_scan(config, argparse.Namespace(run_name="plots_v1"))

    rows = json.loads((store_dir.parent / "cut_scan_Run2.json").read_text())
    assert rows == {"500": {"ee": 4.25, "mm": 4.25}, "600": {"ee": 5.25, "mm": 5.25}}

    with pytest.raises(FileNotFoundError, match="Give --run-name of the plot run"):
        run_cut_scan(config, argparse.Namespace(run_name="plots_v2"))
