import argparse
import logging
import os

import hist
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from plothist import get_color_palette, plot_model
from tqdm import tqdm

from seesaw.dataset_utils.dataloader_helpers import get_hdf5_metadata
from seesaw.dataset_utils.hdf5_ml_dataloader import (
    MLHdf5Iterator,
    StackedDatasets,
    WeightedBatch,
    WeightedDatasetBatch,
    get_ml_hdf5_dataloader,
)
from seesaw.utils.helpers import setup_analysis_dirs
from seesaw.utils.hydra_initalize import get_hydra_config
from seesaw.utils.loggers import setup_logger
from seesaw.utils.plot_piles import fill_hists, make_hists
from seesaw.utils.plots_utils import atlas_label


def plot_signal_setup_func(stacked_datasets: StackedDatasets, ml_iterator: MLHdf5Iterator) -> WeightedDatasetBatch:
    weighted_datase_batch = WeightedDatasetBatch()

    binary_label = ml_iterator.dataset_kwargs.get("binary_label", None)

    X = stacked_datasets["events"].X.astype(np.float32)
    y = stacked_datasets["events"].get_extra("label_type")
    w = stacked_datasets["events"].get_extra("weights")

    if y is None or w is None:
        raise RuntimeError("Events dataset must contain 'label_type' and 'weights'!")

    if binary_label is not None:
        label_mask = y == binary_label
        y[label_mask], y[~label_mask] = 1, 0

    weighted_datase_batch["events"] = WeightedBatch(X, y, w, None)

    for ds_name, ds in stacked_datasets.items():
        if ds_name == "events":
            continue

        X = ds.X.astype(np.float32)

        weighted_datase_batch[ds_name] = WeightedBatch(X, None, None, None)

    return weighted_datase_batch


def plot_signal_hists(
    hs: dict[str, dict[str, list[hist.Hist]]],
    labels: dict[str, int],
    scale: bool,
    weighted: bool,
    signal_name: str | None,
) -> None:
    figs, axs = [], []

    if signal_name is None:
        stacked_labels = list(labels.keys())
        unstacked_labels = []
    else:
        stacked_labels = [label for label in labels.keys() if label != signal_name]
        unstacked_labels = [signal_name]

    if len(stacked_labels) == 1:
        colors = [get_color_palette("YlGnBu_r", 10)[4]]
    else:
        colors = get_color_palette("YlGnBu_r", len(stacked_labels))

    # variable name: label name: list of histograms
    variable_label_hs: dict[str, dict[str, list[hist.Hist]]] = {}
    for label_name, variable_dct in hs.items():
        for h_name, h_lst in variable_dct.items():
            if h_name not in variable_label_hs:
                variable_label_hs[h_name] = {}

            variable_label_hs[h_name][label_name] = h_lst

    for h_name, labels_dct in tqdm(
        variable_label_hs.items(), total=len(variable_label_hs), desc="Plotting histograms", leave=False
    ):
        stacked_components_obj_lst, unstacked_components_obj_lst = [], []
        for label_name, h_lst in labels_dct.items():
            stacked_lst, unstacked_lst = [], []
            for h in h_lst:
                if signal_name is not None and label_name == signal_name:
                    unstacked_lst.append(h)
                else:
                    stacked_lst.append(h)

            if len(stacked_lst) != 0:
                stacked_components_obj_lst.append(stacked_lst)

            if len(unstacked_lst) != 0:
                unstacked_components_obj_lst.append(unstacked_lst)

        n_objects = len(h_lst)

        for i in range(n_objects):
            if signal_name is not None:
                unstacked_components = [h[i] for h in unstacked_components_obj_lst]
            else:
                unstacked_components = []

            stacked_components = [h[i] for h in stacked_components_obj_lst]

            if n_objects > 1:
                xlabel = f"{h_name} (particle {i + 1})"
            else:
                xlabel = h_name

            idx = np.argsort([h.values().sum() for h in stacked_components])

            sorted_stacked_components = [stacked_components[j] for j in idx]
            sorted_stacked_labels = [stacked_labels[j] for j in idx]

            for logy in [False, True]:
                fig, ax = plot_model(
                    stacked_components=sorted_stacked_components,
                    stacked_labels=sorted_stacked_labels,
                    stacked_colors=colors,
                    unstacked_components=unstacked_components,
                    unstacked_labels=unstacked_labels,
                    unstacked_colors=["red"],
                    unstacked_kwargs_list=[{"linestyle": "dotted", "linewidth": 1.2}],
                    xlabel=xlabel,
                    ylabel="Events",
                    model_sum_kwargs={"show": False},
                    model_uncertainty_label="Stat. unc.",
                )

                if logy:
                    ax.set_yscale("log")
                    if weighted:
                        ax.set_ylim(1e-3, None)
                    else:
                        ax.set_ylim(1, None)
                else:
                    ax.set_ylim(0, None)

                ax.legend(loc="upper right", fontsize=8)

                atlas_label(ax, loc=1, fontsize=10)

                figs.append(fig)
                axs.append(ax)
                plt.close(fig)

    save_dir = os.environ["ANALYSIS_ML_RESULTS_DIR"]

    if scale:
        save_name = "scaled_signal"
    else:
        save_name = "signal"

    if weighted:
        save_name += "_weighted"
    else:
        save_name += "_unweighted"

    with PdfPages(os.path.join(save_dir, f"{save_name}.pdf")) as pdf:
        for fig in tqdm(figs, total=len(figs), desc="Saving figures to PDF", leave=False):
            pdf.savefig(fig, bbox_inches="tight")


def run_plot_signal(
    files: str | list[str],
    column_names: list[str],
    dataset_kwargs: dict | None = None,
    dataloader_kwargs: dict | None = None,
    nbins: int = 100,
    scale: bool = False,
    weighted: bool = False,
    signal_name: str | None = None,
    signal_label: int | None = None,
) -> None:
    if dataset_kwargs is None:
        dataset_kwargs = {}

    if dataloader_kwargs is not None and "batch_size" in dataloader_kwargs:
        logging.info("Disabling batch size, will load entire piles.")
        dataloader_kwargs["batch_size"] = None

    metadata = get_hdf5_metadata(files, resolve_path=True)
    labels = metadata.get("labels", None)

    binary_label = dataset_kwargs.get("binary_label", None)

    if labels is None:
        raise ValueError("No labels found in the metadata of the provided files!")

    inverse_labels = {v: k for k, v in labels.items()}

    if signal_name is not None and signal_name not in labels:
        raise ValueError(f"Signal name '{signal_name}' not found in the labels: {list(labels.keys())}.")

    if signal_label is not None and signal_label not in inverse_labels:
        raise ValueError(f"Signal label '{signal_label}' not found in the labels: {list(inverse_labels.keys())}.")

    if binary_label is not None and (signal_name is not None or signal_label is not None):
        raise ValueError("Provide either 'binary_label' in dataset_kwargs or 'signal_name'/'signal_label', not both.")

    if signal_label is not None:
        signal_name = inverse_labels[signal_label]

    if binary_label is not None:
        logging.info(f"Using binary label: {binary_label}.")

        signal_name = inverse_labels[binary_label]
        inverse_labels.pop(binary_label)
        labels = {signal_name: 1, "background": 0}

    logging.info(f"Signal: {signal_name}.")

    if signal_name is None:
        logging.info(f"Background: {list(labels.keys())}.")
    else:
        logging.info(f"Background: {list(set(labels.keys()) - {signal_name})}.")

    dataset_kwargs["setup_func"] = plot_signal_setup_func

    logging.info("[green]Initializing dataloaders...[/green]")
    hdf5_dataloader, selection, num_entries = get_ml_hdf5_dataloader(
        name="signalPlotter",
        files=files,
        column_names=column_names,
        dataset_kwargs=dataset_kwargs,
        dataloader_kwargs=dataloader_kwargs,
    )

    # label name: variable name: list of histograms
    hs_labels: dict[str, dict[str, list[hist.Hist]]] = {}
    for label_name in labels.keys():
        hs, _ = make_hists(selection, nbins, scale, logx=False if scale else True)
        hs_labels[label_name] = hs

    p_bar = tqdm(desc="Iterating events", total=num_entries, leave=False)

    for batch in hdf5_dataloader:
        ds_batch, _ = batch

        n = ds_batch.dim
        p_bar.update(n)

        for label_name, label_value in labels.items():
            mask = ds_batch["events"].y == label_value
            ds_masked_batch = ds_batch.mask(mask)

            fill_hists(ds_masked_batch, selection, hs_labels[label_name], weighted)

    p_bar.close()

    if signal_name is not None:
        labels.pop(signal_name)

    plot_signal_hists(hs_labels, labels, scale, weighted, signal_name)


def main():
    parser = argparse.ArgumentParser(description="Plot hdf5 signal dataset.")

    parser.add_argument(
        "-n",
        "--nbins",
        type=int,
        default=100,
        help="Number of bins for histograms.",
    )
    parser.add_argument(
        "-s",
        "--scale",
        action="store_true",
        help="Scale the features.",
    )
    parser.add_argument(
        "-w",
        "--weighted",
        action="store_true",
        help="Scale the features.",
    )
    parser.add_argument(
        "--signal_name",
        required=False,
        type=str,
        default=None,
        help="Name of the signal process to plot. If not provided, all processes will be plotted.",
    )
    parser.add_argument(
        "--signal_label",
        required=False,
        type=int,
        default=None,
        help="Label of the signal process to plot. If not provided, all processes will be plotted.",
    )

    args = parser.parse_args()

    if args.signal_name is not None and args.signal_label is not None:
        raise ValueError("Please provide either 'signal_name' or 'signal_label', not both.")

    config = get_hydra_config(os.path.join(os.environ["ANALYSIS_ML_CONFIG_DIR"], "signal"), "training_config")
    setup_logger(config.min_logging_level)
    setup_analysis_dirs(config, verbose=False)

    dataset_kwargs = dict(config.dataset_config.dataset_kwargs)

    if args.scale:
        logging.info("Using feature scaling.")
        dataset_kwargs["scaler_type"] = config.dataset_config.feature_scaling.scaler_type
        dataset_kwargs["scaler_path"] = config.dataset_config.feature_scaling.save_path

    run_plot_signal(
        config.dataset_config.files,
        config.dataset_config.features,
        dataset_kwargs=dataset_kwargs,
        dataloader_kwargs=dict(config.dataset_config.dataloader_kwargs),
        nbins=args.nbins,
        scale=args.scale,
        weighted=args.weighted,
        signal_name=args.signal_name,
        signal_label=args.signal_label,
    )


if __name__ == "__main__":
    main()
