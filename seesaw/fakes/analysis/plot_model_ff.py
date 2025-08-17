import itertools
import logging
import os
from typing import Any

import hydra
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.backends.backend_pdf import PdfPages
from omegaconf import DictConfig
from tqdm import tqdm

from seesaw.dataset_utils.scalers import FeatureScaler
from seesaw.fakes.models.loss import DensityRatio
from seesaw.fakes.training.fakes_trainer import load_ratio_model
from seesaw.models.utils import load_reports
from seesaw.utils.features import get_feature
from seesaw.utils.helpers import get_log_binning, load_dataset_column_from_config, setup_analysis_dirs
from seesaw.utils.loggers import setup_logger


def get_reports(model_config: DictConfig) -> list[dict[str, Any]]:
    load_checkpoint = model_config.load_checkpoint
    pt_sliced_model = model_config.pt_sliced_model

    if load_checkpoint:
        checkpoint_path = os.path.join(model_config.training_config.model_save_path, load_checkpoint)
        reports = [load_reports(checkpoint_path)]
    elif pt_sliced_model:
        checkpoints = pt_sliced_model.checkpoints
        model_save_path = pt_sliced_model.get("model_save_path", None)
        model_save_paths = pt_sliced_model.get("model_save_paths", None)

        if model_save_path:
            checkpoint_path = os.path.join(model_save_path, checkpoints[0])
            reports = [load_reports(checkpoint_path)]
        elif model_save_paths:
            reports = []
            for checkpoint, save_path in zip(checkpoints, model_save_paths):
                checkpoint_path = os.path.join(save_path, checkpoint)
                reports.append(load_reports(checkpoint_path))
        else:
            raise ValueError("Invalid configuration in pt_sliced_model! Provide model_save_path(s).")

    else:
        raise ValueError("Invalid configuration in ratio model! Provide load_checkpoint or pt_sliced_model.")

    return reports


def get_pt_region(reports: list[dict[str, Any]]) -> np.ndarray:
    pt_cuts = []
    for report in reports:
        pt_cuts.append(report["pt_cut"])

    pt_cuts_arr = np.vstack(pt_cuts)
    pt_cuts_arr = pt_cuts_arr[np.argsort(pt_cuts_arr[:, 0])]

    prev_check = pt_cuts_arr[0, 1]
    for i in range(1, len(pt_cuts)):
        pt_cut = pt_cuts[i]

        now_check = pt_cut[0]

        if prev_check - now_check != 0:
            raise ValueError(f"Must have full coverage of pt region! Error in cuts: {pt_cut}.")

        prev_check = pt_cut[1]

    pt_region = np.array([pt_cuts_arr[0, 0], pt_cuts_arr[-1, 1]])

    return pt_region


def get_binning(
    column_names: list[str], plot_config: DictConfig, pt_cut: np.ndarray | None = None
) -> tuple[dict[str, np.ndarray], dict[str, bool]]:
    binning_dct = {}
    use_pt_met_log = {"pt": False, "met": False}

    for column_name in column_names:
        variable_config = plot_config["variables"][column_name]

        x_min, x_max = variable_config.get("x_min", None), variable_config.get("x_max", None)
        use_log = variable_config.get("log", False)

        if "pt" in column_name and x_min == "auto":
            if pt_cut is None:
                raise ValueError("pt cut not found!")

            x_min = pt_cut[0]

        if "pt" in column_name and x_max == "auto":
            if pt_cut is None:
                raise ValueError("pt cut not found!")

            x_max = pt_cut[1]

        if "pt" in column_name and use_log:
            use_pt_met_log["pt"] = True

        if "met" in column_name and use_log:
            use_pt_met_log["met"] = True

        nbins = variable_config.get("nbins", None)

        if nbins is not None and use_log:
            binning = get_log_binning(x_min, x_max, nbins).astype(np.float32)

        if nbins is not None and not use_log:
            binning = np.linspace(x_min, x_max, nbins).astype(np.float32)

        bins = variable_config.get("bins", None)

        if bins and nbins:
            raise ValueError("Provide bins as list or nbins as int and not both!")

        if bins is not None:
            binning = np.array(bins).astype(np.float32)

        binning_dct[column_name] = binning

    return binning_dct, use_pt_met_log


def get_combinations(
    binning_dct: dict[str, np.ndarray],
) -> tuple[list[str], list[np.ndarray], dict[str, np.ndarray], list[str], list[np.ndarray], np.ndarray]:
    combinatoric_binning, combinatoric_variables = [], []
    base_binning_dct, base_variables_dct = {}, {}

    for k, v in binning_dct.items():
        if "pt" in k:
            if "pt" in base_binning_dct:
                raise ValueError("Found second pt variable!")

            base_binning_dct["pt"] = v
            base_variables_dct["pt"] = k

        elif "met" in k:
            if "met" in base_binning_dct:
                raise ValueError("Found second met variable!")

            base_binning_dct["met"] = v
            base_variables_dct["met"] = k

        else:
            combinatoric_binning.append(v)
            combinatoric_variables.append(k)

    base_binning = [base_binning_dct["pt"], base_binning_dct["met"]]
    base_variables = [base_variables_dct["pt"], base_variables_dct["met"]]

    combinations = np.array([i for i in itertools.product(*combinatoric_binning)])

    return base_variables, base_binning, base_binning_dct, combinatoric_variables, combinatoric_binning, combinations


def construct_meshes(
    column_names: list[str],
    base_variables: list[str],
    base_binning: list[np.ndarray],
    combinatoric_variables: list[str],
    combinations: np.ndarray,
) -> np.ndarray:
    meshes_lst = []

    for combination in combinations:
        binning_lst = [None] * len(column_names)

        for base_variable, binning in zip(base_variables, base_binning):
            binning_lst[column_names.index(base_variable)] = binning  # type: ignore

        for combinatoric_variable, single_bin in zip(combinatoric_variables, combination):
            binning_lst[column_names.index(combinatoric_variable)] = np.array(single_bin)  # type: ignore

        meshes = list(np.meshgrid(*binning_lst, indexing="xy"))  # type: ignore
        mesh = np.column_stack([m.flatten() for m in meshes])

        meshes_lst.append(mesh)

    return np.array(meshes_lst)


def scale_mesh(
    mesh: np.ndarray,
    categ_scaler: FeatureScaler,
    categ_column_idx: np.ndarray,
    numer_scaler: FeatureScaler,
    numer_column_idx: np.ndarray,
) -> np.ndarray:
    scaled_mesh = []

    if numer_scaler is not None:
        numer_mesh = mesh[:, numer_column_idx]
        scaled_mesh.append(numer_scaler.transform(numer_mesh))

    if categ_scaler is not None:
        categ_mesh = mesh[:, categ_column_idx]
        scaled_mesh.append(categ_scaler.transform(categ_mesh))

    return np.column_stack(scaled_mesh)


def calculate_ff(
    meshes: np.ndarray,
    model: torch.nn.Module,
    categ_scaler: FeatureScaler,
    categ_column_idx: np.ndarray,
    numer_scaler: FeatureScaler,
    numer_column_idx: np.ndarray,
    density_ratio: DensityRatio | None,
) -> np.ndarray:
    ml_ffs = []

    for n_i in range(len(meshes)):
        mesh = meshes[n_i]
        scaled_mesh = scale_mesh(mesh, categ_scaler, categ_column_idx, numer_scaler, numer_column_idx)
        scaled_tensor_mesh = torch.from_numpy(scaled_mesh).cuda()

        with torch.no_grad():
            if density_ratio is not None:
                ml_ff = density_ratio(model(scaled_tensor_mesh).squeeze())
            else:
                ml_ff = model(scaled_tensor_mesh).squeeze()

        ml_ffs.append(ml_ff.cpu().numpy())

    return np.vstack(ml_ffs)


def get_pt_met_idx(column_names: list[str]) -> tuple[int, int]:
    for i, column_name in enumerate(column_names):
        if "pt" in column_name:
            pt_idx = i
        elif "met" in column_name:
            met_idx = i
        else:
            continue

    return pt_idx, met_idx


def plot_model_ff(
    meshes: np.ndarray,
    base_binning_dct: dict[str, np.ndarray],
    combinations: np.ndarray,
    combinatoric_variables: list[str],
    pt_idx: int,
    met_idx: int,
    use_pt_met_log: dict[str, bool],
    ml_ffs: np.ndarray,
    density_ratio: DensityRatio | None,
) -> None:
    n_pt_bins, n_met_bins = len(base_binning_dct["pt"]), len(base_binning_dct["met"])

    save_path = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "model_ff")
    os.makedirs(save_path, exist_ok=True)

    figs = []
    for n_i in tqdm(range(len(combinations)), total=len(combinations), desc="Plotting"):
        combination = combinations[n_i]

        pt = meshes[n_i][:, pt_idx].reshape(n_met_bins, n_pt_bins)
        met = meshes[n_i][:, met_idx].reshape(n_met_bins, n_pt_bins)
        ml_ff = ml_ffs[n_i].reshape(n_met_bins, n_pt_bins)

        fig, ax = plt.subplots(figsize=(8, 7))
        heatmap = ax.pcolor(pt, met, ml_ff)
        cbar = plt.colorbar(heatmap, ax=ax)

        if density_ratio is not None:
            cbar.ax.set_title("FF")
        else:
            cbar.ax.set_title("Logits")

        if use_pt_met_log["pt"]:
            ax.set_xscale("log")

        if use_pt_met_log["met"]:
            ax.set_yscale("log")

        title = ""

        for i, (c, c_name) in enumerate(zip(combination, combinatoric_variables)):
            if "njets" in c_name:
                c = int(c)
            else:
                c = f"{c:.2f}"

            _title = f"{get_feature(c_name).latex_name}: {c}"
            if i == 0:
                title += f"{_title}"
            else:
                title += f", {_title}"

        ax.set_title(title, fontsize=14)
        ax.set_xlabel(r"$p_{\mathrm{T}}$ [GeV]")
        ax.set_ylabel("MET [GeV]")
        ax.set_rasterized(True)

        figs.append(fig)
        plt.close(fig)

    save_name = "ff_density.pdf" if density_ratio is not None else "ff_logits.pdf"

    with PdfPages(os.path.join(save_path, save_name)) as pdf:
        for fig in tqdm(figs, desc="Saving plots", total=len(figs), leave=False):
            pdf.savefig(fig, bbox_inches="tight", dpi=200)


@hydra.main(
    config_path=os.path.join(os.environ["ANALYSIS_ML_CONFIG_DIR"], "fakes"),
    config_name="training_config",
    version_base=None,
)
def main(config: DictConfig) -> None:
    setup_logger(config.min_logging_level)
    setup_analysis_dirs(config, verbose=False)

    events_column = load_dataset_column_from_config(config, "events")

    plot_config = config.plotting_config.model_ff_plot

    model, _ = load_ratio_model(config)

    if config.model_config.load_checkpoint:
        model = model.model.eval().cuda()  # type: ignore
    else:
        model = model.eval().cuda()

    reports = get_reports(config.model_config)

    try:
        pt_region = get_pt_region(reports)
    except Exception as e:
        logging.warning(f"Failed to get pt region due to {e}. Provide x_min and x_max in pt config.")
        pt_region = None

    report = reports[0]

    unsorted_column_names = list(set(events_column.used_columns) - set(events_column.extra_columns))
    column_names = [c for c in events_column.used_columns if c in unsorted_column_names]

    binning_dct, use_pt_met_log = get_binning(column_names, plot_config, pt_region)

    base_variables, base_binning, base_binning_dct, combinatoric_variables, _, combinations = get_combinations(
        binning_dct
    )

    meshes = construct_meshes(column_names, base_variables, base_binning, combinatoric_variables, combinations)

    categ_scaler, categ_column_idx = report["categ_scaler"], events_column.offset_categ_columns_idx
    numer_scaler, numer_column_idx = report["scaler"], events_column.offset_numer_columns_idx

    if plot_config.use_density:
        density_ratio = DensityRatio(config.model_config.training_config.loss)
    else:
        density_ratio = None

    ml_ffs = calculate_ff(meshes, model, categ_scaler, categ_column_idx, numer_scaler, numer_column_idx, density_ratio)

    pt_idx, met_idx = get_pt_met_idx(column_names)

    plot_model_ff(
        meshes,
        base_binning_dct,
        combinations,
        combinatoric_variables,
        pt_idx,
        met_idx,
        use_pt_met_log,
        ml_ffs,
        density_ratio,
    )


if __name__ == "__main__":
    main()
