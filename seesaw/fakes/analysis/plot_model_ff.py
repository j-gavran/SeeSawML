import itertools
import logging
import os
from typing import Any

import hydra
import matplotlib.pyplot as plt
import numpy as np
import torch
from f9columnar.utils.helpers import load_pickle
from matplotlib.backends.backend_pdf import PdfPages
from omegaconf import DictConfig
from tqdm import tqdm
from uncertainties import unumpy as unp

from seesaw.dataset_utils.scalers import FeatureScaler
from seesaw.fakes.models.loss import DensityRatio
from seesaw.fakes.training.fakes_trainer import load_ratio_model
from seesaw.fakes.training.tracker_plotting import atlas_label
from seesaw.models.utils import load_reports
from seesaw.utils.features import get_feature
from seesaw.utils.helpers import (
    get_log_binning,
    load_dataset_column,
    load_dataset_column_from_config,
    setup_analysis_dirs,
)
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
            binning = np.array(bins)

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
        scaled_tensor_mesh = torch.from_numpy(scaled_mesh).to(torch.float32).cuda()

        with torch.no_grad():
            if density_ratio is not None:
                ml_ff = density_ratio(model(scaled_tensor_mesh).squeeze())
            else:
                ml_ff = model(scaled_tensor_mesh).squeeze()

        ml_ffs.append(ml_ff.cpu().numpy())

    return np.vstack(ml_ffs)


def get_pt_met_eta_idx(column_names: list[str]) -> tuple[int, int, int]:
    for i, column_name in enumerate(column_names):
        if "pt" in column_name:
            pt_idx = i
        elif "met" in column_name:
            met_idx = i
        elif "eta" in column_name:
            eta_idx = i
        else:
            continue

    return pt_idx, met_idx, eta_idx


def make_title(combination: np.ndarray, combinatoric_variables: list[str], extra: str = "") -> str:
    parts = []
    for c, c_name in zip(combination, combinatoric_variables):
        if "njets" in c_name:
            c = int(c)
        else:
            c = f"{c:.2f}"

        parts.append(f"{get_feature(c_name).latex_name}: {c}")

    if extra:
        parts.append(extra)

    return ", ".join(parts)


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
    atlas_marker: str | None = "Internal",
) -> None:
    n_pt_bins, n_met_bins = len(base_binning_dct["pt"]), len(base_binning_dct["met"])

    figs = []
    for n_i in tqdm(range(len(combinations)), total=len(combinations), desc="Plotting density", leave=False):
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

        title = make_title(combination, combinatoric_variables)

        ax.set_title(title, fontsize=14, loc="right")
        ax.set_xlabel(r"$p_{\mathrm{T}}$ [GeV]")
        ax.set_ylabel("MET [GeV]")

        if atlas_marker is not None:
            atlas_label(ax, loc=1, llabel=atlas_marker)

        ax.set_rasterized(True)

        figs.append(fig)
        plt.close(fig)

    save_path = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "model_ff")
    os.makedirs(save_path, exist_ok=True)
    save_name = "ff_density.pdf" if density_ratio is not None else "ff_logits.pdf"

    with PdfPages(os.path.join(save_path, save_name)) as pdf:
        for fig in tqdm(figs, desc="Saving density plots", total=len(figs), leave=False):
            pdf.savefig(fig, bbox_inches="tight", dpi=200)


def _plot_from_combination(
    combinations: np.ndarray,
    meshes: np.ndarray,
    n_pt_bins: int,
    n_met_bins: int,
    n_pt_idx: np.ndarray,
    n_met_idx: np.ndarray,
    combinatoric_variables: list[str],
    pt_idx: int,
    met_idx: int,
    use_pt_met_log: dict[str, bool],
    ml_ffs: np.ndarray,
    ff: np.ndarray,
    ff_bins: dict[str, np.ndarray],
    eta_comb_idx: int,
    overlay_binned_ff: bool,
    atlas_marker: str | None = "Internal",
) -> None:
    pt_figs, met_figs = [], []
    for n_i in tqdm(range(len(combinations)), total=len(combinations), desc="Plotting projection", leave=False):
        combination = combinations[n_i]

        pt = meshes[n_i][:, pt_idx].reshape(n_met_bins, n_pt_bins)
        met = meshes[n_i][:, met_idx].reshape(n_met_bins, n_pt_bins)
        ml_ff = ml_ffs[n_i].reshape(n_met_bins, n_pt_bins)

        for pt_i in n_pt_idx:
            # projection along met for a fixed pt bin
            pt_val = pt[pt_i, 0]  # representative pt value
            met_arr = met[pt_i, :]  # scan along met
            ml_ff_vs_met = ml_ff[pt_i, :]

            title = make_title(combination, combinatoric_variables, extra=r"$p_\mathrm{T}$=" + f"{pt_val:.2f} GeV")

            fig, ax = plt.subplots(figsize=(6, 5.2))

            ax.plot(met_arr, ml_ff_vs_met, color="k")
            ax.scatter(met_arr, ml_ff_vs_met, color="k", s=10, label="ML FF")

            if use_pt_met_log["met"]:
                ax.set_xscale("log")

            ax.set_xlabel(r"$E_{\mathrm{T}}^{\text{miss}}$ [GeV]")
            ax.set_ylabel("Fake Factor")
            ax.set_title(title, fontsize=12)

            ax.legend()
            if atlas_marker is not None:
                atlas_label(ax, loc=1, llabel=atlas_marker)

            met_figs.append(fig)
            plt.close(fig)

        for met_i in n_met_idx:
            # projection along pt for a fixed met bin
            met_val = met[0, met_i]  # representative met value
            pt_arr = pt[:, met_i]  # scan along pt
            ml_ff_vs_pt = ml_ff[:, met_i]

            title = make_title(combination, combinatoric_variables, extra=f"MET = {met_val:.2f} GeV")

            fig, ax = plt.subplots(figsize=(6, 5.2))

            ax.plot(pt_arr, ml_ff_vs_pt, color="k")
            ax.scatter(pt_arr, ml_ff_vs_pt, color="k", s=10, label="ML FF")

            if overlay_binned_ff:
                eta_val = combination[eta_comb_idx]

                if eta_val < 0:
                    raise RuntimeError("Binned ff only supports abs(eta) bins!")

                met_binned_idx = np.clip(np.digitize(met_val, ff_bins["met"]) - 1, 0, len(ff_bins["met"]) - 2)
                eta_binned_idx = np.clip(np.digitize(eta_val, ff_bins["abs_eta"]) - 1, 0, len(ff_bins["abs_eta"]) - 2)

                ff_binned = ff[:, eta_binned_idx, met_binned_idx]
                ff_binned_nom, ff_binned_std = unp.nominal_values(ff_binned), unp.std_devs(ff_binned)

                ax.errorbar(
                    (ff_bins["pt"][:-1] + ff_bins["pt"][1:]) / 2,
                    ff_binned_nom,
                    xerr=np.diff(ff_bins["pt"]) / 2,
                    yerr=ff_binned_std,
                    fmt="o",
                    ms=4,
                    color=f"C{eta_binned_idx}",
                    label="Binned FF",
                )

            if use_pt_met_log["pt"]:
                ax.set_xscale("log")

            ax.set_xlabel(r"$p_{\mathrm{T}}$ [GeV]")
            ax.set_ylabel("Fake Factor")
            ax.set_title(title, fontsize=12)

            ax.legend()
            if atlas_marker is not None:
                atlas_label(ax, loc=1, llabel=atlas_marker)

            pt_figs.append(fig)
            plt.close(fig)

    save_path = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "model_ff")
    os.makedirs(save_path, exist_ok=True)

    with PdfPages(os.path.join(save_path, "ff_met_projection.pdf")) as pdf:
        for fig in tqdm(met_figs, desc="Saving met plots", total=len(met_figs), leave=False):
            pdf.savefig(fig, bbox_inches="tight")

    with PdfPages(os.path.join(save_path, "ff_pt_projection.pdf")) as pdf:
        for fig in tqdm(pt_figs, desc="Saving pt plots", total=len(pt_figs), leave=False):
            pdf.savefig(fig, bbox_inches="tight")


def _plot_from_average(
    mean_mesh: dict[int, dict[int, np.ndarray]],
    mean_ml_ffs: dict[int, dict[int, np.ndarray]],
    std_ml_ffs: dict[int, dict[int, np.ndarray]],
    n_pt_bins: int,
    n_met_bins: int,
    pt_idx: int,
    met_idx: int,
    ff: np.ndarray,
    ff_bins: dict[str, np.ndarray],
    overlay_binned_ff: bool,
    use_pt_met_log: dict[str, bool],
    every_nth_point: int,
    atlas_marker: str | None = "Internal",
) -> None:
    figs = []

    for other_bin_idx in mean_mesh.keys():
        for abs_eta_bin_idx in mean_mesh[other_bin_idx].keys():
            mesh = mean_mesh[other_bin_idx][abs_eta_bin_idx]

            pt = mesh[:, pt_idx].reshape(n_met_bins, n_pt_bins)
            met = mesh[:, met_idx].reshape(n_met_bins, n_pt_bins)

            ml_ff = mean_ml_ffs[other_bin_idx][abs_eta_bin_idx].reshape(n_met_bins, n_pt_bins)
            ml_ff_std = std_ml_ffs[other_bin_idx][abs_eta_bin_idx].reshape(n_met_bins, n_pt_bins)

            for met_i in range(n_met_bins):
                if met_i % every_nth_point != 0:
                    continue

                # projection along pt for a fixed met bin
                met_val = met[0, met_i]  # representative met value
                pt_arr = pt[:, met_i]  # scan along pt
                ml_ff_vs_pt = ml_ff[:, met_i]

                fig, ax = plt.subplots(figsize=(6, 5.2))

                ax.plot(pt_arr, ml_ff_vs_pt, color="k", label="ML FF")
                # ax.scatter(pt_arr, ml_ff_vs_pt, color="k", s=10, label="ML FF")

                # add uncertainty band
                ax.fill_between(
                    pt_arr,
                    ml_ff_vs_pt - ml_ff_std[:, met_i],
                    ml_ff_vs_pt + ml_ff_std[:, met_i],
                    color="gray",
                    alpha=0.5,
                    label="ML FF uncertainty",
                )

                if overlay_binned_ff:
                    met_binned_idx = np.clip(np.digitize(met_val, ff_bins["met"]) - 1, 0, len(ff_bins["met"]) - 2)
                    eta_binned_idx = np.clip(abs_eta_bin_idx, 0, len(ff_bins["abs_eta"]) - 2)

                    ff_binned = ff[:, eta_binned_idx, met_binned_idx]
                    ff_binned_nom, ff_binned_std = unp.nominal_values(ff_binned), unp.std_devs(ff_binned)

                    ax.errorbar(
                        (ff_bins["pt"][:-1] + ff_bins["pt"][1:]) / 2,
                        ff_binned_nom,
                        xerr=np.diff(ff_bins["pt"]) / 2,
                        yerr=ff_binned_std,
                        fmt="o",
                        ms=4,
                        color=f"C{eta_binned_idx}",
                        label="Binned FF",
                    )

                if use_pt_met_log["pt"]:
                    ax.set_xscale("log")

                ax.set_xlabel(r"$p_{\mathrm{T}}$ [GeV]")
                ax.set_ylabel("Fake Factor")

                title = (
                    f"MET = {met_val:.2f} GeV, "
                    rf"{ff_bins['abs_eta'][eta_binned_idx]:.2f} < $|\eta|$ < "
                    f"{ff_bins['abs_eta'][eta_binned_idx + 1]:.2f}"
                )

                ax.set_title(title, fontsize=12)

                ax.legend()
                if atlas_marker is not None:
                    atlas_label(ax, loc=1, llabel=atlas_marker)

                figs.append(fig)
                plt.close(fig)

    save_path = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "model_ff")
    os.makedirs(save_path, exist_ok=True)

    with PdfPages(os.path.join(save_path, "ff_avg_pt_projection.pdf")) as pdf:
        for fig in tqdm(figs, desc="Saving pt plots", total=len(figs), leave=False):
            pdf.savefig(fig, bbox_inches="tight")


def plot_model_projection_ff(
    meshes: np.ndarray,
    base_binning_dct: dict[str, np.ndarray],
    combinations: np.ndarray,
    combinatoric_variables: list[str],
    pt_idx: int,
    met_idx: int,
    use_pt_met_log: dict[str, bool],
    ml_ffs: np.ndarray,
    ff_file_path: str | None = None,
    every_nth_point: int = 10,
    overlay_binned_ff: bool = True,
    average_model_ff: bool = False,
    atlas_marker: str | None = "Internal",
) -> None:
    if average_model_ff and not overlay_binned_ff:
        raise ValueError("average_model_ff requires overlay_binned_ff to be True!")

    if overlay_binned_ff:
        if ff_file_path is None:
            ff_file_path = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "closure", "binned_ff.p")

        if not os.path.isfile(ff_file_path):
            raise FileNotFoundError(f"Binned ff file not found at {ff_file_path}! Run `fakes_closure` first.")

        ff_dct = load_pickle(ff_file_path)
        ff, ff_bins = ff_dct["ff"], ff_dct["bins"]

    n_pt_bins, n_met_bins = len(base_binning_dct["pt"]), len(base_binning_dct["met"])
    n_pt_idx, n_met_idx = np.arange(n_pt_bins)[::every_nth_point], np.arange(n_met_bins)[::every_nth_point]

    if len(combinatoric_variables) != 2:
        raise ValueError("Can only plot projection when there are two combinatoric variables!")

    for i, v in enumerate(combinatoric_variables):
        if "eta" in v:
            eta_comb_idx = i
        else:
            other_comb_idx = i

    if average_model_ff:
        idx = np.argsort(combinations[:, other_comb_idx])

        combinations = combinations[idx]
        meshes = meshes[idx]
        ml_ffs = ml_ffs[idx]

        other_borders = [0] + list(np.where(np.diff(combinations[:, other_comb_idx]))[0] + 1) + [len(combinations)]
        abs_eta_bins = ff_bins["abs_eta"]

        mean_mesh: dict[int, dict[int, np.ndarray]] = {}
        mean_ml_ffs: dict[int, dict[int, np.ndarray]] = {}
        std_ml_ffs: dict[int, dict[int, np.ndarray]] = {}

        for b_i in range(len(other_borders) - 1):
            start, end = other_borders[b_i], other_borders[b_i + 1]
            start_end = np.zeros(len(ml_ffs), dtype=bool)
            start_end[start:end] = True

            abs_eta_vals = combinations[:, eta_comb_idx]

            abs_eta_bin_indices = np.digitize(abs_eta_vals, abs_eta_bins) - 1
            unique_abs_eta_bin_indices = np.unique(abs_eta_bin_indices)

            mean_mesh[b_i] = {}
            mean_ml_ffs[b_i] = {}
            std_ml_ffs[b_i] = {}

            for u in unique_abs_eta_bin_indices:
                m = (abs_eta_bin_indices == u) & start_end
                sel_ml_ffs = ml_ffs[m]

                mesh_sel = meshes[m][0]
                mean_mesh[b_i][u] = mesh_sel

                mean_ml_ffs[b_i][u] = np.mean(sel_ml_ffs, axis=0)
                std_ml_ffs[b_i][u] = np.std(sel_ml_ffs, axis=0)

    if average_model_ff:
        _plot_from_average(
            mean_mesh,
            mean_ml_ffs,
            std_ml_ffs,
            n_pt_bins,
            n_met_bins,
            pt_idx,
            met_idx,
            ff,
            ff_bins,
            overlay_binned_ff,
            use_pt_met_log,
            every_nth_point,
            atlas_marker,
        )
    else:
        _plot_from_combination(
            combinations,
            meshes,
            n_pt_bins,
            n_met_bins,
            n_pt_idx,
            n_met_idx,
            combinatoric_variables,
            pt_idx,
            met_idx,
            use_pt_met_log,
            ml_ffs,
            ff,
            ff_bins,
            eta_comb_idx,
            overlay_binned_ff,
            atlas_marker,
        )


@hydra.main(
    config_path=os.path.join(os.environ["ANALYSIS_ML_CONFIG_DIR"], "fakes"),
    config_name="training_config",
    version_base=None,
)
def main(config: DictConfig) -> None:
    setup_logger(config.min_logging_level)
    setup_analysis_dirs(config, verbose=False)

    pt_sliced_model_config = config.model_config.get("pt_sliced_model", None)

    if pt_sliced_model_config is None:
        events_column = load_dataset_column_from_config(config, "events")
    else:
        checkpoints = pt_sliced_model_config.checkpoints

        if pt_sliced_model_config.get("model_save_path", None):
            model_save_paths = [pt_sliced_model_config.model_save_path] * len(checkpoints)
        else:
            model_save_paths = pt_sliced_model_config.model_save_paths

        events_column = load_dataset_column(
            model_save_paths[0],
            run_name=pt_sliced_model_config.checkpoints[0].split("_epoch")[0],
            dataset="events",
        )

    plot_config = config.plotting_config.model_ff_plot
    atlas_marker = plot_config.get("atlas_label", "Internal")

    model, _ = load_ratio_model(config)

    if config.model_config.load_checkpoint:
        model = model.model.eval().cuda()  # type: ignore
    else:
        model = model.eval().cuda()

    reports = get_reports(config.model_config)

    try:
        pt_region = get_pt_region(reports)
    except Exception:
        logging.info("Failed to get pt region. Provide x_min and x_max in pt config.")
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

    pt_idx, met_idx, _ = get_pt_met_eta_idx(column_names)

    if plot_config.get("model_ff_plot", True):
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
            atlas_marker=atlas_marker,
        )

    if plot_config.get("model_projection_plot", True):
        plot_model_projection_ff(
            meshes,
            base_binning_dct,
            combinations,
            combinatoric_variables,
            pt_idx,
            met_idx,
            use_pt_met_log,
            ml_ffs,
            ff_file_path=plot_config.get("binned_ff_file_path", None),
            every_nth_point=plot_config.get("every_nth_point", 10),
            overlay_binned_ff=plot_config.get("compare_methods", False),
            average_model_ff=plot_config.get("average_model_ff", False),
            atlas_marker=atlas_marker,
        )


if __name__ == "__main__":
    main()
