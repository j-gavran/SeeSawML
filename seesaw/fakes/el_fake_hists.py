import json
import os
from typing import Any, Callable

import awkward as ak
import h5py
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
from f9columnar.dataset_builder import Hdf5PhysicsDataset
from f9columnar.histograms import HistogramMerger, HistogramProcessor
from f9columnar.processors import (
    CheckpointPostprocessor,
    CheckpointProcessor,
    PostprocessorsGraph,
    Processor,
    ProcessorsGraph,
)
from f9columnar.run import ColumnarEventLoop
from f9columnar.utils.helpers import load_pickle, set_default_font_family
from f9columnar.utils.loggers import setup_logger
from plothist import plot_error_hist, plot_hist


class NumpyToAwkwardProcessor(Processor):
    def __init__(self, file_path: str) -> None:
        super().__init__(name="numpyToAwkwardProcessor")
        self.hdf_metadata = self._get_metadata(file_path)

    def _get_metadata(self, file_path: str) -> dict[str, Any]:
        with h5py.File(file_path, "r") as f:
            metadata = json.loads(f["metadata"][()])
        return metadata

    def run(self, arrays: np.ndarray) -> dict[str, ak.Array]:
        fields = self.hdf_metadata["mc_columns"]

        dct = {}
        for i, field in enumerate(fields):
            dct[field] = arrays[:, i]

        arrays = ak.Array(dct)

        return {"arrays": arrays}


class ElectronTypeProcessor(Processor):
    def __init__(self, name: str, el_type: str) -> None:
        super().__init__(name)
        if el_type == "strictly_loose":
            self.type_enum = 2
        elif el_type == "tight":
            self.type_enum = 0
        else:
            raise ValueError("Invalid electron type!")

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        mask = arrays["el_type"] == self.type_enum
        return {"arrays": arrays[mask]}


class WeightsHistogram(HistogramProcessor):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.make_hist1d("mc_weights", 200, -200.0, 200.0, overflow=True, underflow=True)
        self.make_hist1d("data_weights", 60, 0.0, 400.0)

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        weights = arrays["weights"]

        if self.is_data:
            self.fill_hist1d("data_weights", weights, None, self.reports)
        else:
            self.fill_hist1d("mc_weights", weights, None, self.reports)

        return {"arrays": arrays}


class MCFakeElectronHistograms(HistogramProcessor):
    def __init__(self, name: str, as_data: bool = False, weights_field: str | None = "weights") -> None:
        super().__init__(name, as_data, weights_field)

        self.make_hist1d("el_pt", 200, 30.0, 500.0)
        self.make_hist1d("el_pt_log", 50, 30.0, 1000.0, overflow=True, log=True)
        self.make_hist1d("met", 200, 0.0, 500.0)
        self.make_hist1d("met_log", 50, 0.0, 1000.0)
        self.make_hist1d("el_eta", 200, -2.5, 2.5)
        self.make_hist1d("el_abs_eta", 200, 0, 2.5)

        self.make_histNd(
            "el_ff",
            {
                "el_pt": {"nbins": 50, "lower": 30.0, "upper": 1000.0, "overflow": True, "log": True},
                "el_abs_eta": {"bins": [0.0, 0.7, 1.37, 1.52, 2.01, 2.47]},
                "met": {"bins": [0.0, 25.0, np.inf]},
            },
        )

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        pass_run, weight = self.init_run(arrays)

        if pass_run:
            return {"arrays": arrays}

        if self.is_data:
            weight = arrays["weights"]  # prescales

        el_pt = arrays["el_pt"] / 1e3
        met = arrays["met"] / 1e3
        el_eta, el_abs_eta = arrays["el_eta"], abs(arrays["el_eta"])

        self.fill_hist1d("el_pt", el_pt, weight, self.reports)
        self.fill_hist1d("el_pt_log", el_pt, weight, self.reports)

        self.fill_hist1d("met", met, weight, self.reports)
        self.fill_hist1d("met_log", met, weight, self.reports)

        self.fill_hist1d("el_eta", el_eta, weight, self.reports)
        self.fill_hist1d("el_abs_eta", el_abs_eta, weight, self.reports)

        self.fill_histNd("el_ff", [el_pt, el_abs_eta, met], weight, self.reports)

        return {"arrays": arrays}


class DataFakeElectronHistograms(MCFakeElectronHistograms):
    def __init__(self, name: str, as_data: bool = True, weights_field: str | None = None):
        super().__init__(name, as_data, weights_field)


def build_el_binned_fakes_analysis(analysis_dir: str, input_file: str) -> tuple[ProcessorsGraph, PostprocessorsGraph]:
    analysis_graph = ProcessorsGraph()
    analysis_graph += CheckpointProcessor("input")
    analysis_graph += NumpyToAwkwardProcessor(input_file)
    analysis_graph += WeightsHistogram("weightsHist")
    analysis_graph += CheckpointProcessor("typeNode")
    analysis_graph.chain()

    loose_graph = ProcessorsGraph()
    loose_graph += ElectronTypeProcessor("strictlyLooseElSelector", "strictly_loose")
    loose_graph += MCFakeElectronHistograms(name="strictlyLooseElFakeMCHist")
    loose_graph += DataFakeElectronHistograms(name="strictlyLooseElFakeDataHist")
    loose_graph.chain()

    tight_graph = ProcessorsGraph()
    tight_graph += ElectronTypeProcessor("tightElSelector", "tight")
    tight_graph += MCFakeElectronHistograms("tightElFakeMCHist")
    tight_graph += DataFakeElectronHistograms("tightElFakeDataHist")
    tight_graph.chain()

    analysis_graph = analysis_graph.extend(tight_graph, "typeNode")
    analysis_graph = analysis_graph.extend(loose_graph, "typeNode")

    analysis_graph.draw(file_path="logs/el_binned_fakes_graph.pdf")

    postprocessors_graph = PostprocessorsGraph()
    postprocessors_graph += CheckpointPostprocessor("input")
    postprocessors_graph += HistogramMerger(
        "weightsHistMerger",
        save_path=f"{analysis_dir}/data/el_weights_hists.p",
        data_hist_name="weightsHist",
        mc_hist_name="weightsHist",
    )
    postprocessors_graph += HistogramMerger(
        "strictlyLooseElHistMerger",
        save_path=f"{analysis_dir}/data/el_loose_binned_fakes_merged_hists.p",
        mc_hist_name="strictlyLooseElFakeMCHist",
        data_hist_name="strictlyLooseElFakeDataHist",
    )
    postprocessors_graph += HistogramMerger(
        "tightElHistMerger",
        save_path=f"{analysis_dir}/data/el_tight_binned_fakes_merged_hists.p",
        mc_hist_name="tightElFakeMCHist",
        data_hist_name="tightElFakeDataHist",
    )
    postprocessors_graph.chain()

    postprocessors_graph.draw(file_path="logs/el_binned_fakes_post_graph.pdf")

    return analysis_graph, postprocessors_graph


class WeightsPlot:
    def __init__(self, analysis_dir: str, hists_name: str) -> None:
        self.hists = load_pickle(f"{analysis_dir}/data/{hists_name}")

    def plot(self) -> None:
        data_weights = self.hists["data"]["data_weights"]
        mc_weights = self.hists["mc"]["mc_weights"]

        fig, axs = plt.subplots(1, 2, figsize=(14, 6))

        plot_hist(data_weights, ax=axs[0], histtype="step", linewidth=1.8)
        plot_hist(mc_weights, ax=axs[1], histtype="step", linewidth=1.8)

        axs[0].set_xlabel("Data prescales")
        axs[1].set_xlabel("MC weights")

        for ax in axs:
            ax.set_ylabel("Entries")

        axs[0].set_yscale("log")
        axs[1].set_yscale("log")

        axs[0].set_xlim(data_weights.axes.edges[0][0] - 20, data_weights.axes.edges[0][-1] + 20)
        axs[1].set_xlim(mc_weights.axes.edges[0][0] - 20, mc_weights.axes.edges[0][-1] + 20)

        hep.atlas.label(
            loc=0,
            llabel="Internal",
            rlabel="",
            ax=axs[0],
            fontsize=12,
            fontname="Latin Modern sans",
        )

        fig.tight_layout()
        fig.savefig("seesaw/fakes/plots/el_fakes/weights.pdf")


class DataMCPlot:
    def __init__(self, analysis_dir: str, loose_hists_name: str, tight_hists_name: str) -> None:
        self.loose_hists = load_pickle(f"{analysis_dir}/data/{loose_hists_name}")
        self.tight_hists = load_pickle(f"{analysis_dir}/data/{tight_hists_name}")

    def plot_variable(
        self,
        variable: str,
        eta_bin_idx: int | Callable | None = None,
        met_bin_idx: int | Callable | None = None,
        xlabel: str | None = None,
        logx: bool = False,
        save: str | None = None,
    ) -> None:
        set_default_font_family()

        if variable == "el_ff" and (eta_bin_idx is None or met_bin_idx is None):
            raise ValueError("eta_bin_idx and met_bin_idx must be specified for variable 'el_ff'!")

        fig, axs = plt.subplots(1, 2, figsize=(14, 6))
        axs = axs.flatten()

        h_loose_data = self.loose_hists["data"][variable]
        h_loose_mc = self.loose_hists["mc"][variable]

        h_tight_data = self.tight_hists["data"][variable]
        h_tight_mc = self.tight_hists["mc"][variable]

        if variable == "el_ff":
            h_loose_data = h_loose_data[:, eta_bin_idx, met_bin_idx]
            h_loose_mc = h_loose_mc[:, eta_bin_idx, met_bin_idx]

            h_tight_data = h_tight_data[:, eta_bin_idx, met_bin_idx]
            h_tight_mc = h_tight_mc[:, eta_bin_idx, met_bin_idx]

        plot_error_hist(h_loose_data, ax=axs[0], color="black", label="data loose")
        plot_hist(h_loose_mc, ax=axs[0], histtype="step", color="C0", linewidth=2, label="MC loose")

        plot_error_hist(h_tight_data, ax=axs[1], color="black", label="data tight")
        plot_hist(h_tight_mc, ax=axs[1], histtype="step", color="C0", linewidth=2, label="MC tight")

        for ax in axs:
            ax.set_ylabel("Events")
            ax.set_yscale("log")

            if xlabel:
                ax.set_xlabel(xlabel)

            if logx:
                ax.set_xscale("log")

            ax.legend()

        axs[0].set_xlim(h_loose_data.axes.edges[0][0] - 5, h_loose_data.axes.edges[0][-1] + 100)
        axs[1].set_xlim(h_tight_data.axes.edges[0][0] - 5, h_tight_data.axes.edges[0][-1] + 100)

        hep.atlas.label(
            loc=0,
            llabel="Internal",
            rlabel="",
            ax=axs[0],
            fontsize=12,
            fontname="Latin Modern sans",
        )

        fig.tight_layout()

        if save:
            if eta_bin_idx is sum:
                eta_bin_idx_label = "all"
            else:
                eta_bin_idx_label = str(eta_bin_idx)

            if met_bin_idx is sum:
                met_bin_idx_label = "all"
            else:
                met_bin_idx_label = str(met_bin_idx)

            if variable == "el_ff":
                save = save.replace(".pdf", f"_eta_{eta_bin_idx_label}_met_{met_bin_idx_label}.pdf")

            fig.savefig(save)


def make_hists(analysis_dir: str, input_file: str, dataloader_config: dict[str, Any]) -> None:
    analysis_graph, postprocessors_graph = build_el_binned_fakes_analysis(analysis_dir, input_file)

    data_dataset = Hdf5PhysicsDataset(
        name="data",
        hdf5_files=[input_file],
        is_data=True,
        dataset_names=["data"],
    )
    data_dataset.setup_dataloader(**dataloader_config).init_dataloader(processors=analysis_graph)

    mc_dataset = Hdf5PhysicsDataset(
        name="mc",
        hdf5_files=[input_file],
        is_data=False,
        dataset_names=["mc"],
    )
    mc_dataset.setup_dataloader(**dataloader_config).init_dataloader(processors=analysis_graph)

    event_loop = ColumnarEventLoop(
        mc_datasets=[mc_dataset],
        data_datasets=[data_dataset],
        postprocessors_graph=postprocessors_graph,
        fit_postprocessors=True,
        cut_flow=False,
    )
    event_loop.run()


if __name__ == "__main__":
    setup_logger(min_level="info")

    analysis_dir = "seesaw/fakes"
    input_file = f"{analysis_dir}/data/Fakes_ML_Preselection_el_v4.hdf5"

    os.makedirs(f"{analysis_dir}/plots/el_fakes", exist_ok=True)

    # make histograms

    dataloader_config = {
        "use_piles": True,
        "num_workers": -1,
        "chunk_size": None,
    }
    make_hists(analysis_dir, input_file, dataloader_config)

    # plot weights distributions

    plt.style.use(hep.style.ATLAS)

    weights_plot = WeightsPlot(analysis_dir, hists_name="el_weights_hists.p")
    weights_plot.plot()

    # plot variable distributions

    data_mc_plot = DataMCPlot(
        analysis_dir,
        loose_hists_name="el_loose_binned_fakes_merged_hists.p",
        tight_hists_name="el_tight_binned_fakes_merged_hists.p",
    )
    data_mc_plot.plot_variable(
        "el_ff",
        eta_bin_idx=sum,
        met_bin_idx=sum,
        xlabel=r"electron $p_{\mathrm{T}}$",
        logx=True,
        save=f"{analysis_dir}/plots/el_fakes/el_fake_variable.pdf",
    )
