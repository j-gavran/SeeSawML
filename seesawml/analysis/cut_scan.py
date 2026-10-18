import argparse
import json
import os
from typing import Any

import numpy as np
from f9columnar.utils.helpers import load_pickle
from hist import Hist
from omegaconf import DictConfig, OmegaConf

from seesawml.analysis.pickle_hists import entry_histograms, unpickle_entries
from seesawml.analysis.plot import PlotSettings, checkpoint_hparams, plot_run_name, plot_settings
from seesawml.commands import Command
from seesawml.utils.logging import logger


class CutScanSettings:
    """The `analysis_config.cut_scan` block: the regions to scan, the signal, and the fraction of it to keep.

    Parameters
    ----------
    observable : str
        The score histogram of the plot. With `{mass}` each mass reads its own score.
    regions : dict[str, str]
        The regions to scan, `{column: region}`. Each region has one block, for example one channel.
    masses : list[int]
        The signal masses, the rows of the tables.
    signal : str
        The plot entry of each mass, with `{mass}`, for example `signal_{mass}`.
    inputs : dict[str, list[str]]
        The scans, `{name: [plot input, ...]}`. Each scan sums the histograms of its plot inputs and writes its own
        tables, for example `{Run2: [DLT_2L_Run2, SLT_2L_Run2]}`.
    signal_fraction : float
        The fraction of the signal of a mass that the signal region keeps.
    """

    # the placeholder of the mass in `observable` and `signal`
    MASS = "{mass}"

    def __init__(
        self,
        observable: str,
        regions: dict[str, str],
        masses: list[int],
        signal: str,
        inputs: dict[str, list[str]],
        signal_fraction: float = 0.95,
    ) -> None:
        self.observable = str(observable)

        if not regions:
            raise ValueError("analysis_config.cut_scan.regions is empty, give {column: region} of the plot.")

        self.regions = {str(column): str(region) for column, region in regions.items()}

        if not masses:
            raise ValueError("analysis_config.cut_scan.masses is empty, give the mass points of the signal.")

        self.masses = [int(mass) for mass in masses]

        self.signal = str(signal)
        if self.MASS not in self.signal:
            raise ValueError(
                f"analysis_config.cut_scan.signal is {signal!r}, give the entry of each mass with {self.MASS}, for "
                f"example 'signal_{self.MASS}'."
            )

        if not inputs:
            raise ValueError(
                "analysis_config.cut_scan.inputs is empty, give {name: [plot input, ...]} for each scan, for example "
                "{Run2: [DLT_2L_Run2, SLT_2L_Run2]}."
            )

        # each scan sums the histograms of its plot inputs
        self.inputs: dict[str, list[str]] = {}
        for name, input_names in inputs.items():
            if not input_names:
                raise ValueError(f"analysis_config.cut_scan.inputs.{name} is empty, give the plot inputs to sum.")

            self.inputs[str(name)] = [str(input_name) for input_name in input_names]

        if not 0.0 < float(signal_fraction) <= 1.0:
            raise ValueError(
                f"analysis_config.cut_scan.signal_fraction is {signal_fraction}, give a fraction above 0 and up to 1."
            )

        self.signal_fraction = float(signal_fraction)

    def mass_observable(self, mass: int) -> str:
        """Return the score histogram of a mass, `observable` with `{mass}` replaced."""
        return self.observable.replace(self.MASS, str(mass))

    def mass_signal(self, mass: int) -> str:
        """Return the signal entry of a mass, `signal` with `{mass}` replaced."""
        return self.signal.replace(self.MASS, str(mass))

    def check_plot(self, plot: PlotSettings) -> None:
        """Check that the regions, the observable of each mass and the inputs are those of the plot."""
        for mass in self.masses:
            observable = self.mass_observable(mass)
            if observable not in plot.histograms:
                raise ValueError(
                    f"analysis_config.cut_scan.observable gives {observable!r} for {mass}, which the plot does not "
                    f"fill. The histograms are {list(plot.histograms)}."
                )

        for region in self.regions.values():
            if region not in plot.regions:
                raise ValueError(
                    f"analysis_config.cut_scan.regions names {region!r}, which is not a region of the plot. The "
                    f"regions are {list(plot.regions)}."
                )

            if len(plot.regions[region]) != 1:
                raise ValueError(
                    f"analysis_config.cut_scan.regions names {region!r}, which has {len(plot.regions[region])} "
                    "blocks. Scan a region of one block, for example one channel."
                )

        for name, input_names in self.inputs.items():
            for input_name in input_names:
                if input_name not in plot.inputs:
                    raise ValueError(
                        f"analysis_config.cut_scan.inputs.{name} names {input_name!r}, which is not an input of the "
                        f"plot. The inputs are {list(plot.inputs)}."
                    )


def cut_scan_settings(cfg: DictConfig, plot: PlotSettings) -> CutScanSettings:
    """The `analysis_config.cut_scan` block of the config, checked against the plot."""
    analysis_config = cfg.get("analysis_config", None)
    if analysis_config is None or analysis_config.get("cut_scan", None) is None:
        raise ValueError("The config has no analysis_config.cut_scan block, add one next to analysis_config.plot.")

    raw_settings = OmegaConf.to_container(analysis_config.cut_scan, resolve=True)
    if not isinstance(raw_settings, dict):
        raise TypeError("analysis_config.cut_scan must be a mapping.")

    settings_kwargs: dict[str, Any] = {}
    for key, value in raw_settings.items():
        settings_kwargs[str(key)] = value

    settings = CutScanSettings(**settings_kwargs)
    settings.check_plot(plot)

    return settings


def signal_cut(signal: np.ndarray, edges: np.ndarray, signal_fraction: float) -> float | None:
    """Return the highest bin edge that keeps `signal_fraction` of the signal at or above it, `None` without signal."""
    total = signal.sum()
    if total <= 0.0:
        return None

    chosen = None
    above = total
    for i in range(len(signal)):
        if above < signal_fraction * total:
            break

        # the edges of a regular axis carry rounding errors, such as 2.9999999999999982 for 3
        chosen = round(float(edges[i]), 6)
        above -= signal[i]

    return chosen


def summed_histogram(
    sources: list[tuple[dict[str, Any], dict[str, list[str]]]], entry: str, region: str, observable: str
) -> Hist:
    """Return the histogram of an entry, summed over the stores of the inputs that hold it.

    An input without the entry, for example one without this signal, adds nothing.
    """
    total = None
    names = []
    for store, entries in sources:
        for entry_name in entries:
            if entry_name not in names:
                names.append(entry_name)

        if entry not in entries:
            continue

        h = entry_histograms(store, entries[entry], region, list(store)[0])[observable]
        total = h if total is None else total + h

    if total is None:
        raise ValueError(
            f"analysis_config.cut_scan names {entry!r}, which is not an entry of the plot in any input of the scan. "
            f"The entries are {names}."
        )

    return total


def scan_region(
    sources: list[tuple[dict[str, Any], dict[str, list[str]]]], settings: CutScanSettings, region: str
) -> dict[int, float | None]:
    """Return the cut of each mass in one region, `None` for a mass without signal."""
    chosen_cuts: dict[int, float | None] = {}
    for mass in settings.masses:
        chosen_cuts[mass] = None

        entry = settings.mass_signal(mass)
        has_signal = False
        for _, entries in sources:
            if entries.get(entry):
                has_signal = True

        if not has_signal:
            continue

        h = summed_histogram(sources, entry, region, settings.mass_observable(mass))

        # the underflow joins the first bin and the overflow the last
        signal = np.array(h.values(flow=True), dtype=np.float64)
        signal[1] += signal[0]
        signal[-2] += signal[-1]

        chosen_cuts[mass] = signal_cut(signal[1:-1], h.axes[0].edges, settings.signal_fraction)

    return chosen_cuts


def render_json(cuts: dict[str, dict[int, float | None]], masses: list[int]) -> str:
    """Return the cuts as JSON, `{mass: {region: cut}}` with a line for each mass and `null` for no cut."""
    rows = []
    for mass in masses:
        row = {}
        for column, by_mass in cuts.items():
            row[column] = by_mass[mass]

        rows.append(f'  "{mass}": {json.dumps(row)}')

    return "{\n" + ",\n".join(rows) + "\n}\n"


def scan_store(
    stores: list[dict[str, Any]], plot: PlotSettings, settings: CutScanSettings
) -> dict[str, dict[int, float | None]]:
    """Return the cut of each region and mass of the summed `hists.p` stores, `None` for a mass without signal."""
    sources = []
    names = []
    for store in stores:
        if not store:
            raise ValueError("A store holds no groups, there is nothing to scan.")

        entries = unpickle_entries(store, plot.sample_datasets)
        sources.append((store, entries))
        for entry_name in entries:
            if entry_name not in names:
                names.append(entry_name)

    # a wrong signal name would leave every table empty without an error
    signals = []
    for mass in settings.masses:
        entry = settings.mass_signal(mass)
        for _, entries in sources:
            if entries.get(entry) and entry not in signals:
                signals.append(entry)

    if not signals:
        raise ValueError(
            f"analysis_config.cut_scan.signal is {settings.signal!r}, which names no entry of the plot at any mass. The "
            f"entries are {names}."
        )

    cuts: dict[str, dict[int, float | None]] = {}
    for column, region in settings.regions.items():
        cuts[column] = scan_region(sources, settings, region)

    return cuts


def run_cut_scan(cfg: DictConfig, args: argparse.Namespace) -> None:
    plot = plot_settings(cfg)
    settings = cut_scan_settings(cfg, plot)

    # the run name of `seesawml plot`, so that both commands default to the same directory
    hparams = None
    if plot.checkpoints is not None:
        hparams = checkpoint_hparams(plot.checkpoints[0])

    run_name = plot_run_name(args.run_name, plot, hparams)
    run_dir = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "plots", run_name)

    for stage in plot.stages:
        stage_dir = os.path.join(run_dir, stage or "all")
        for name, input_names in settings.inputs.items():
            stores = []
            for input_name in input_names:
                store_path = os.path.join(stage_dir, input_name, "hists.p")
                if not os.path.exists(store_path):
                    raise FileNotFoundError(
                        f"{store_path} is missing. Give --run-name of the plot run, or run `seesawml plot --run-name "
                        f"{run_name}` first."
                    )

                stores.append(load_pickle(store_path))

            text = render_json(scan_store(stores, plot, settings), settings.masses)

            json_path = os.path.join(stage_dir, f"cut_scan_{name}.json")
            with open(json_path, "w") as json_file:
                json_file.write(text)

            logger.info(
                f"The cut scan {name} of {stage or 'all'} ({', '.join(input_names)}), saved to {json_path}:\n{text}"
            )


def _cut_scan_add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="The plot run to scan, <ANALYSIS_ML_RESULTS_DIR>/plots/<RUN_NAME>/. Default: the training run of the "
        "checkpoints, without checkpoints give the --run-name of the plot.",
    )


cut_scan = Command(
    name="cut-scan",
    help="Find the score cut of each mass and region from the histograms of a `seesawml plot` run.",
    add_args=_cut_scan_add_args,
    run=run_cut_scan,
)
