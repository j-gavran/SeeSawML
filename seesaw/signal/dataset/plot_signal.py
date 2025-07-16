import argparse
import copy
import logging
import os
from typing import Any

import hist
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.backends.backend_pdf import PdfPages
from omegaconf import ListConfig
from plothist import get_color_palette, plot_data_model_comparison, plot_model
from tqdm import tqdm

from seesaw.dataset_utils.dataloader_helpers import ColumnSelection, column_selection_from_dict, get_hdf5_metadata
from seesaw.dataset_utils.hdf5_ml_dataloader import (
    MLHdf5Iterator,
    StackedDatasets,
    WeightedBatch,
    WeightedDatasetBatch,
    get_ml_hdf5_dataloader,
    remap_labels_lookup,
)
from seesaw.signal.training.sig_bkg_trainer import load_sig_bkg_model
from seesaw.signal.utils import get_classifier_labels, torch_multiclass_discriminant
from seesaw.utils.features import PhysicsFeature
from seesaw.utils.helpers import setup_analysis_dirs
from seesaw.utils.hydra_initalize import get_hydra_config
from seesaw.utils.labels import get_label
from seesaw.utils.loggers import get_batch_progress, setup_logger
from seesaw.utils.plot_piles import fill_hists, make_hists
from seesaw.utils.plots_utils import atlas_label


def plot_signal_setup_func(stacked_datasets: StackedDatasets, ml_iterator: MLHdf5Iterator) -> WeightedDatasetBatch:
    weighted_datase_batch = WeightedDatasetBatch()

    X: np.ndarray = stacked_datasets["events"].X.astype(np.float32)
    y: np.ndarray = stacked_datasets["events"].get_extra("label_type")  # type: ignore[assignment]
    w: np.ndarray = stacked_datasets["events"].get_extra("weights")  # type: ignore[assignment]

    remap_labels: dict[int, int] | None = ml_iterator.dataset_kwargs.get("remap_labels", None)

    if remap_labels is not None:
        max_label = ml_iterator.dataset_kwargs["max_label"]
        y, mask_unmapped = remap_labels_lookup(y, max_label, remap_labels)
        X, w = X[mask_unmapped], w[mask_unmapped]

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
    is_closure: bool = False,
    blinded: bool = True,
) -> None:
    figs, axs = [], []

    if signal_name is None:
        stacked_labels = list(labels.keys())
        unstacked_labels = []
    else:
        stacked_labels = [label for label in labels.keys() if label != signal_name]
        unstacked_labels = [signal_name]

    if not blinded:
        stacked_labels = [label for label in stacked_labels if label != "data"]

    if len(stacked_labels) == 1:
        colors = [get_color_palette("YlGnBu_r", 10)[4]]
    else:
        colors = get_color_palette("YlGnBu_r", len(stacked_labels) + 1)[1:]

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
        stacked_components_obj_lst, unstacked_components_obj_lst, data = [], [], None
        for label_name, h_lst in labels_dct.items():
            if not blinded and label_name == "data":
                data = h_lst
                continue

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

            if data is not None:
                data_i = data[i]

            xlabel_name = str(stacked_components[0].axes[0].name)

            if n_objects > 1:
                xlabel = f"{xlabel_name} (particle {i + 1})"
            else:
                xlabel = xlabel_name

            idx = np.argsort([h.values().sum() for h in stacked_components])

            sorted_stacked_components = [stacked_components[j] for j in idx]
            sorted_stacked_labels = [stacked_labels[j] for j in idx]

            stacked_labels_plot = [get_label(l).latex_name for l in sorted_stacked_labels]
            unstacked_labels_plot = [get_label(l).latex_name for l in unstacked_labels]

            for logy in [False, True]:
                if data is None:
                    fig, ax = plot_model(
                        stacked_components=sorted_stacked_components,
                        stacked_labels=stacked_labels_plot,
                        stacked_colors=colors,
                        unstacked_components=unstacked_components,
                        unstacked_labels=unstacked_labels_plot,
                        unstacked_colors=["red"],
                        unstacked_kwargs_list=[{"linestyle": "dotted", "linewidth": 1.2}],
                        xlabel=xlabel,
                        ylabel="Events",
                        model_sum_kwargs={"show": False},
                        model_uncertainty_label="Stat. unc.",
                    )
                else:
                    fig, ax, _ = plot_data_model_comparison(
                        data_hist=data_i,
                        stacked_components=sorted_stacked_components,
                        stacked_labels=stacked_labels_plot,
                        stacked_colors=colors,
                        unstacked_components=unstacked_components,
                        unstacked_labels=unstacked_labels_plot,
                        unstacked_colors=["red"],
                        unstacked_kwargs_list=[{"linestyle": "dotted", "linewidth": 1.2}],
                        xlabel=xlabel,
                        ylabel="Events",
                        model_sum_kwargs={"show": False},
                        model_uncertainty_label="Stat. unc.",
                        data_uncertainty_type="symmetrical",
                    )

                if logy:
                    ax.set_yscale("log")
                    if weighted:
                        ax.set_ylim(1e-3, None)
                    else:
                        ax.set_ylim(1, None)
                else:
                    ax.set_ylim(0, None)

                ax.legend(loc="upper right", fontsize=7, ncol=2)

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

    if is_closure:
        save_name += "_closure"

    with PdfPages(os.path.join(save_dir, f"{save_name}.pdf")) as pdf:
        for fig in tqdm(figs, total=len(figs), desc="Saving figures to PDF", leave=False):
            pdf.savefig(fig, bbox_inches="tight")


def rescale_dataset_batch(
    ds_masked_batch: WeightedDatasetBatch,
    used_selection: ColumnSelection,
    reports: dict[str, Any],
    has_model: bool = False,
    inverse: bool = True,
) -> WeightedDatasetBatch:
    for dataset_name in ds_masked_batch.keys():
        numer_scalers = reports["numer_feature_scaler_dct"][dataset_name]
        categ_scalers = reports["categ_feature_scaler_dct"][dataset_name]

        offset_numer_columns_idx = used_selection[dataset_name].offset_numer_columns_idx
        offset_categ_columns_idx = used_selection[dataset_name].offset_categ_columns_idx

        n_objects = used_selection[dataset_name].n_objects

        if has_model:
            if n_objects != 1:
                raise NotImplementedError("Model rescaling not implemented for multi-object datasets.")

            y_model = ds_masked_batch[dataset_name].X[:, offset_numer_columns_idx[-1]].numpy()
            offset_numer_columns_idx = offset_numer_columns_idx[:-1]

        if n_objects == 1:
            X_numer = ds_masked_batch[dataset_name].X[:, offset_numer_columns_idx].numpy()
            X_categ = ds_masked_batch[dataset_name].X[:, offset_categ_columns_idx].numpy()

            if inverse:
                X_numer_scaled = numer_scalers[0].inverse_transform(X_numer)
                X_categ_scaled = categ_scalers[0].inverse_transform(X_categ)
            else:
                X_numer_scaled = numer_scalers[0].transform(X_numer)
                X_categ_scaled = categ_scalers[0].transform(X_categ)

            if has_model:
                X_scaled = np.concatenate([X_numer_scaled, y_model[:, None], X_categ_scaled], axis=1)
            else:
                X_scaled = np.concatenate([X_numer_scaled, X_categ_scaled], axis=1)
        else:
            X_numer = ds_masked_batch[dataset_name].X[:, :, offset_numer_columns_idx].numpy()
            X_categ = ds_masked_batch[dataset_name].X[:, :, offset_categ_columns_idx].numpy()

            X_numer_scaled = np.empty_like(X_numer)
            X_categ_scaled = np.empty_like(X_categ)

            for i in range(n_objects):
                if inverse:
                    X_numer_scaled[:, i, :] = numer_scalers[i].inverse_transform(X_numer[:, i, :])
                    X_categ_scaled[:, i, :] = categ_scalers[i].inverse_transform(X_categ[:, i, :])
                else:
                    X_numer_scaled[:, i, :] = numer_scalers[i].transform(X_numer[:, i, :])
                    X_categ_scaled[:, i, :] = categ_scalers[i].transform(X_categ[:, i, :])

            X_scaled = np.concatenate([X_numer_scaled, X_categ_scaled], axis=2)

        ds_masked_batch[dataset_name] = WeightedBatch(
            X_scaled,
            ds_masked_batch[dataset_name].y,
            ds_masked_batch[dataset_name].w,
            ds_masked_batch[dataset_name].y_aux,
        )

    return ds_masked_batch


def run_plot_signal(
    files: str | list[str],
    column_names: list[str],
    dataset_kwargs: dict | None = None,
    dataloader_kwargs: dict | None = None,
    nbins: int = 100,
    scale: bool = False,
    weighted: bool = False,
    signal_name: str | None = None,
    rescale: bool = False,
    model: torch.nn.Module | None = None,
    model_cut: tuple[float, float] = (0.5, 1.0),
    ml_mass: list[float] | None = None,
    use_discriminant: bool = False,
    classes: ListConfig | None = None,
) -> None:
    if dataset_kwargs is None:
        dataset_kwargs = {}

    metadata = get_hdf5_metadata(files, resolve_path=True)
    labels = metadata.get("labels", None)

    if labels is None:
        raise ValueError("No labels found in the metadata of the provided files!")

    dataset_kwargs["max_label"] = max(labels.values())

    if classes is not None:
        labels, remap_labels, _ = get_classifier_labels(classes, labels)
    else:
        remap_labels = None

    if signal_name is not None and signal_name not in labels:
        raise ValueError(f"Signal name '{signal_name}' not found in the labels: {list(labels.keys())}.")

    dataset_kwargs["remap_labels"] = remap_labels

    logging.info(f"Signal: {signal_name}.")

    if signal_name is None:
        logging.info(f"Background: {list(labels.keys())}.")
    else:
        logging.info(f"Background: {list(set(labels.keys()) - {signal_name})}.")

    if "data" in labels:
        blinded = False
        logging.warning("[yellow]Using unblinded dataset!")
    else:
        blinded = True

    if classes is None:
        is_multiclass = False
        logging.info("Running closure without classes (assuming binary classification).")
    elif len(labels) == 2:
        logging.info("Running closure for binary classification.")
        is_multiclass = False
    elif len(labels) > 2:
        logging.info("Running closure for multiclass classification.")
        is_multiclass = True

        signal_idx = labels.get(signal_name, None)
        if signal_idx is None:
            raise ValueError(f"Signal name '{signal_name}' not found in the labels: {list(labels.keys())}.")
        else:
            logging.info(f"Multiclass signal index: {signal_idx}.")
    else:
        raise ValueError(f"Expected at least two labels, got {len(labels)}: {list(labels.keys())}.")

    if use_discriminant and not is_multiclass:
        raise ValueError("Discriminant can only be used for multiclass classification!")

    dataset_kwargs["setup_func"] = plot_signal_setup_func

    logging.info("[green]Initializing dataloaders...[/green]")
    hdf5_dataloader, selection, _ = get_ml_hdf5_dataloader(
        name="signalPlotter",
        files=files,
        column_names=column_names,
        dataset_kwargs=dataset_kwargs,
        dataloader_kwargs=dataloader_kwargs,
    )

    if model is not None:
        if len(selection) != 1:
            raise NotImplementedError(f"Expected only one dataset in the selection, got {len(selection)}.")

        if "events" not in selection:
            raise NotImplementedError("The selection must contain only the 'events' dataset with features and labels.")

        dct_selection = copy.deepcopy(selection["events"]).to_dict()
        dct_selection["all_columns"].append("mva_score")
        dct_selection["used_columns"].append("mva_score")
        dct_selection["numer_columns"].append("mva_score")
        dct_selection["shape"] = (dct_selection["shape"][0], dct_selection["shape"][1] + 1)

        numer_columns_lst = list(dct_selection["numer_columns_idx"])
        dct_selection["numer_columns_idx"] = numer_columns_lst + [len(dct_selection["used_columns"])]

        model_selection = column_selection_from_dict({"events": dct_selection})

    used_selection = model_selection if model else selection

    if ml_mass is not None:
        columns = selection["events"].offset_used_columns
        ml_mass_indices = []
        for i, c in enumerate(columns):
            if "mlmass" in c:
                ml_mass_indices.append(i)

        if len(ml_mass_indices) != len(ml_mass):
            raise ValueError("Number of ML mass values does not match the number of ML mass indices!")

        logging.info(f"Setting ML mass values to {ml_mass} at indices {ml_mass_indices}.")
    else:
        ml_mass_indices = []

    feature_dct = {
        "mva_score": PhysicsFeature(
            "mva_score",
            nbins,
            x_range=model_cut,
            x_range_scaled=model_cut,
            latex_name=f"MVA score cut in range {model_cut}",
            logx=False,
        )
    }

    # label name: variable name: list of histograms
    hs_labels: dict[str, dict[str, list[hist.Hist]]] = {}
    for label_name in labels.keys():
        hs, _ = make_hists(used_selection, nbins, scale, feature_dct=feature_dct)
        hs_labels[label_name] = hs

    counts = {label_name: 0 for label_name in labels.keys()}

    if model is not None:
        device = str(model.device)

    progress = get_batch_progress()
    progress.start()
    bar = progress.add_task("Processing batches", total=None)

    for batch in hdf5_dataloader:
        ds_batch, reports = batch

        for label_name, label_value in labels.items():
            mask = ds_batch["events"].y == label_value
            ds_masked_batch = ds_batch.mask(mask)

            if model is not None:
                if ml_mass is not None:
                    ds_masked_batch = rescale_dataset_batch(ds_masked_batch, selection, reports, has_model=False)

                    X = ds_masked_batch["events"].X

                    for i, ml_mass_idx in enumerate(ml_mass_indices):
                        X[:, ml_mass_idx] = torch.tensor(ml_mass[i], device=X.device, dtype=X.dtype)

                    ds_masked_batch["events"] = WeightedBatch(
                        X,
                        ds_masked_batch["events"].y,
                        ds_masked_batch["events"].w,
                        ds_masked_batch["events"].y_aux,
                    )

                    ds_masked_batch = rescale_dataset_batch(
                        ds_masked_batch, selection, reports, has_model=False, inverse=False
                    )

                X = ds_masked_batch["events"].X.to(device)

                with torch.no_grad():
                    if is_multiclass and not use_discriminant:
                        y_model = torch.softmax(model(X), dim=1)[:, signal_idx].unsqueeze(1)
                    elif is_multiclass and use_discriminant:
                        y_model = torch.softmax(model(X), dim=1)
                        y_model = torch_multiclass_discriminant(y_model)[signal_idx].unsqueeze(1)
                    else:
                        y_model = torch.sigmoid(model(X))

                X = torch.concatenate(
                    [
                        X[:, selection["events"].offset_numer_columns_idx],
                        y_model,
                        X[:, selection["events"].offset_categ_columns_idx],
                    ],
                    dim=1,
                )

                y_model_cut = (model_cut[0] <= y_model) & (y_model <= model_cut[1])

                ds_masked_batch["events"] = WeightedBatch(
                    X.cpu().numpy(),
                    ds_masked_batch["events"].y,
                    ds_masked_batch["events"].w,
                    ds_masked_batch["events"].y_aux,
                )

                ds_masked_batch = ds_masked_batch.mask(y_model_cut.flatten().cpu().numpy())

            counts[label_name] += ds_masked_batch["events"].y.shape[0]

            if rescale:
                ds_masked_batch = rescale_dataset_batch(ds_masked_batch, used_selection, reports, has_model=True)

            fill_hists(ds_masked_batch, used_selection, hs_labels[label_name], weighted)

        progress.update(bar, advance=1)

    progress.stop()

    if signal_name is not None:
        labels.pop(signal_name)

    counts_num_entries = sum(counts.values())
    percent_counts = {k: float(f"{v / counts_num_entries * 100:.3e}") for k, v in counts.items()}

    logging.info("Counts per label:")
    for label, count in counts.items():
        logging.info(f"  {label}: {count}, {percent_counts[label]} %")

    plot_signal_hists(
        hs_labels,
        labels,
        scale,
        weighted,
        signal_name,
        is_closure=True if model is not None else False,
        blinded=blinded,
    )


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
        "--rescale",
        action="store_true",
        help="Rescale features to the original range for plotting.",
    )
    parser.add_argument(
        "--closure",
        action="store_true",
        help="Perform classification closure test. Model information must be provided in the config.",
    )
    parser.add_argument(
        "--cut_low",
        required=False,
        type=float,
        default=0.5,
        help="Lower classification cut for closure test. Default is 0.5.",
    )
    parser.add_argument(
        "--cut_high",
        required=False,
        type=float,
        default=1.0,
        help="Upper classification cut for closure test. Default is 1.0.",
    )
    parser.add_argument(
        "--ml_mass",
        required=False,
        type=str,
        help="Comma-separated ML mass values to set at inference for parameterized models.",
    )
    parser.add_argument(
        "--disc",
        action="store_true",
        help="Cut on the discriminant score instead of the MVA score.",
    )

    args = parser.parse_args()

    config = get_hydra_config(os.path.join(os.environ["ANALYSIS_ML_CONFIG_DIR"], "signal"), "training_config")
    setup_logger(config.min_logging_level)
    setup_analysis_dirs(config, verbose=False)

    dataset_kwargs = dict(config.dataset_config.dataset_kwargs)

    scale = args.scale

    if args.closure and not args.scale:
        logging.warning("Feature scaling is recommended for closure test. Force enabling scaling.")
        scale = True

    if args.rescale:
        scale = True

    if scale:
        logging.info("Using feature scaling.")
        dataset_kwargs["scaler_type"] = config.dataset_config.feature_scaling.scaler_type
        dataset_kwargs["scaler_path"] = config.dataset_config.feature_scaling.save_path

    if args.rescale:
        logging.info("Using feature rescaling to the original range.")

    if args.closure:
        logging.info("[green]Performing classification closure test.")
        device = "cuda" if config.experiment_config.accelerator == "gpu" else "cpu"
        model, load_checkpoint = load_sig_bkg_model(config.model_config, map_location=device)
        logging.info(f"Loaded model {os.path.basename(load_checkpoint)} on {device}.")
    else:
        model = None

    dataloader_kwargs = dict(config.dataset_config.dataloader_kwargs)

    if "batch_size" in dataloader_kwargs and dataloader_kwargs["batch_size"] is not None:
        logging.warning("Batch size is set, consider setting it to None for plotting.")

    closure_cut = (args.cut_low, args.cut_high)

    ml_mass = [float(mass) for mass in args.ml_mass.split(",")] if args.ml_mass else None

    run_plot_signal(
        config.dataset_config.files,
        config.dataset_config.features,
        dataset_kwargs=dataset_kwargs,
        dataloader_kwargs=dataloader_kwargs,
        nbins=args.nbins,
        scale=False if args.rescale else scale,
        weighted=args.weighted,
        signal_name=args.signal_name,
        rescale=args.rescale,
        model=model,
        model_cut=closure_cut,
        ml_mass=ml_mass,
        use_discriminant=args.disc,
        classes=config.dataset_config.get("classes", None),
    )


if __name__ == "__main__":
    main()
