from __future__ import annotations

import copy
import logging
import os
from typing import Any

import hist
import hydra
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
from omegaconf import DictConfig, open_dict
from torch import multiprocessing
from torch.utils.data import DataLoader
from tqdm import tqdm

from seesaw.dataset_utils.scalers import CategoricalFeatureScaler, NumericalFeatureScaler
from seesaw.fakes.dataset.hdf5_dataloader import IteratorReturnType, SeesawHdf5IterableDataset
from seesaw.fakes.training.fakes_trainer import setup_analysis_dirs
from seesaw.fakes.training.tracker_plotting import atlas_label, make_subplots_grid, save_plot
from seesaw.fakes.utils import get_log_binning
from seesaw.utils.loggers import setup_logger


class FeatureScalingClosure:
    def __init__(
        self,
        column_names: list[str],
        scaler_type: str,
        save_path: str,
        plotting_config: DictConfig,
        categ_columns: list[str] | None = None,
        n_max: int | float | None = None,
    ) -> None:

        _column_names = []
        for column_name in column_names:
            if column_name.endswith("_type") or column_name == "weights":
                continue
            elif categ_columns is not None and column_name in categ_columns:
                continue
            else:
                _column_names.append(column_name)

        self.scaler_type = scaler_type

        self.feature_scaler = NumericalFeatureScaler(scaler_type=self.scaler_type, save_path=save_path)
        self.feature_scaler.load(column_names=_column_names)

        self.plotting_config = plotting_config

        self.n_max: int | float

        if n_max is not None:
            self.n_max = int(n_max)
        else:
            logging.info("No maximum number of events provided! Using all events for closure plotting.")
            self.n_max = np.inf

        self.total = 0

        self._make_hists()

    def _make_hists(self) -> None:
        self.original_hists, self.scaled_hists = {}, {}

        for h_type in ["original", "scaled"]:
            if h_type == "original":
                config = self.plotting_config.original_variables
            else:
                config = self.plotting_config.scaled_variables

            for name, var_config in config.items():
                x_min, x_max, nbins = var_config.x_min, var_config.x_max, var_config.nbins
                logx = var_config.logx

                if logx:
                    bins = get_log_binning(x_min, x_max, nbins)
                else:
                    bins = np.linspace(x_min, x_max, nbins)

                h = hist.Hist(hist.axis.Variable(bins, name=name), storage=hist.storage.Weight())

                if h_type == "original":
                    self.original_hists[name] = h
                else:
                    self.scaled_hists[name] = h

    def fill(self, X: np.ndarray, w: np.ndarray, column_names: list[str]) -> FeatureScalingClosure | None:
        X_scaled = self.feature_scaler.transform(X)

        for column_name in column_names:
            idx = column_names.index(column_name)

            self.original_hists[column_name].fill(X[:, idx], weight=w)
            self.scaled_hists[column_name].fill(X_scaled[:, idx], weight=w)

        self.total += X.shape[0]

        if self.total >= self.n_max:
            logging.info(f"Reached maximum number of events: {self.total}/{self.n_max}!")
            return None
        else:
            return self

    def plot(self):
        h_names = list(self.original_hists.keys())

        for h_type in ["original", "scaled"]:
            if h_type == "original":
                plotting_config = self.plotting_config.original_variables
            else:
                plotting_config = self.plotting_config.scaled_variables

            n_rows, n_cols = make_subplots_grid(len(h_names), ratio=1.0)

            fig, axs = plt.subplots(n_cols, n_rows, figsize=(n_rows * 5.5, n_cols * 5))
            axs = axs.flatten()

            for i, h_name in enumerate(h_names):
                var_config = plotting_config[h_name]
                ax = axs[i]

                if h_type == "original":
                    h = self.original_hists[h_name]
                else:
                    h = self.scaled_hists[h_name]

                hep.histplot(h, ax=ax, histtype="step", color=f"C{i}", lw=1.2)

                if var_config.logx:
                    ax.set_xscale("log")

                if var_config.logy:
                    ax.set_yscale("log")

                ax.set_xlabel(h_name)
                ax.set_ylabel("Events")

                if i == 0:
                    atlas_label(ax)

            save_dir = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "scaling_closure")
            os.makedirs(save_dir, exist_ok=True)

            save_path = os.path.join(save_dir, f"{self.scaler_type}_{h_type}_closure.pdf")
            save_plot(fig, save_path)


def X_collate_fn(batch: IteratorReturnType) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    return batch[0][0].numpy(), batch[0][1].numpy(), batch[0][2].numpy(), batch[1]


def scale_seesaw_dataset(
    dataset_config: DictConfig,
    dataloader_config: DictConfig,
    numer_feature_scaler: NumericalFeatureScaler | None = None,
    categ_feature_scaler: CategoricalFeatureScaler | None = None,
    feature_closure: FeatureScalingClosure | None = None,
) -> None:
    if dataset_config.num_workers == -1:
        num_workers = multiprocessing.cpu_count()
    else:
        num_workers = dataset_config.num_workers

    dataset_kwargs: dict[Any, Any] = {
        "use_data": True,
        "use_mc": True,
        "use_loose": True,
        "use_tight": True,
    }

    dataset_kwargs = dict(dataset_config.dataset_kwargs) | dataset_kwargs

    column_names, categ_columns = dataset_config.column_names, dataset_config.get("categ_columns", [])

    numer_columns = []
    for column_name in column_names:
        if column_name.endswith("_type") or column_name == "weights":
            continue
        elif column_name in categ_columns:
            continue
        else:
            numer_columns.append(column_name)

    hdf5_dataset = SeesawHdf5IterableDataset(
        "seesawDatasetScaling",
        files=dataset_config.files,
        num_workers=num_workers,
        batch_size=np.inf if dataloader_config.batch_size is None else dataloader_config.batch_size,  # type: ignore
        split_n_piles=None,
        column_names=column_names,
        column_names_rescale=dataset_config.column_names_rescale,
        categ_columns=categ_columns,
        dataset_kwargs=dataset_kwargs,
    )

    dataloader_config = copy.deepcopy(dataloader_config)
    with open_dict(dataloader_config):
        dataloader_config.batch_size = None

    hdf5_dataloader = DataLoader(  # type: ignore
        hdf5_dataset,
        num_workers=num_workers,
        collate_fn=X_collate_fn,  # type: ignore
        **dataloader_config,
    )

    p_bar, total = tqdm(desc="Feature scaling", leave=False), 0
    w_p_data, w_m_data, w_p_mc, w_m_mc = 0, 0, 0, 0
    break_fit = False

    for batch in hdf5_dataloader:
        X, y, w, reports = batch

        numer_column_idx, categ_column_idx = reports["numer_column_idx"], reports["categ_column_idx"]
        data_label, mc_label = reports["data_label"], reports["mc_label"]

        if numer_column_idx is not None:
            X_numer = X[:, numer_column_idx]
        else:
            X_numer = None

        if categ_column_idx is not None:
            X_categ = X[:, categ_column_idx]
        else:
            X_categ = None

        w_p_data += len(w[(y == data_label) & (w > 0)])
        w_m_data += len(w[(y == data_label) & (w < 0)])

        w_p_mc += len(w[(y == mc_label) & (w > 0)])
        w_m_mc += len(w[(y == mc_label) & (w < 0)])

        if numer_feature_scaler is not None and X_numer is not None:
            numer_fit_result = numer_feature_scaler.fit(X_numer)

            if numer_fit_result is None:
                break_fit = True

        if categ_feature_scaler is not None and X_categ is not None:
            categ_fit_result = categ_feature_scaler.fit(X_categ)

            if categ_fit_result is None:
                break_fit = True

        if break_fit:
            break

        if feature_closure is not None and X_numer is not None:
            closure_result = feature_closure.fill(X_numer, w, numer_columns)

            if closure_result is None:
                break

        n = X.shape[0]
        total += n
        p_bar.update(n)

    p_bar.close()

    batch_column_names = np.array(reports["column_names"])
    batch_categ_columns = batch_column_names[categ_column_idx]

    if numer_feature_scaler is not None:
        numer_feature_scaler.save(numer_columns)

    if categ_feature_scaler is not None:
        categ_feature_scaler.save(categ_columns)

    if feature_closure is not None:
        feature_closure.plot()

        if categ_feature_scaler is not None:
            categ_feature_scaler.load(categ_columns)

            categ_info = "\n" + 13 * "=" + " categories info " + 13 * "=" + "\n"
            for column_idx, categ_dct in enumerate(categ_feature_scaler.categories):

                categ_info += f"Column {column_idx}, {batch_categ_columns[column_idx]}:\n"
                for k, v in categ_dct.items():
                    categ_info += f"{int(k)}: {int(v)}\n"

            categ_info += 44 * "="
            logging.info(categ_info)

        weights_info = "\n" + 15 * "=" + " weights info " + 15 * "=" + "\n"
        weights_info += f"Total number of events: {total}\n"
        weights_info += f"# positive weights (data): {w_p_data}\n"
        weights_info += f"# negative weights (data): {w_m_data}\n"
        weights_info += f"Negative weight ratio (data): {w_m_data / (w_p_data + w_m_data):.4f}\n"
        weights_info += f"# positive weights (MC): {w_p_mc}\n"
        weights_info += f"# negative weights (MC): {w_m_mc}\n"
        weights_info += f"Negative weight ratio (MC): {w_m_mc / (w_p_mc + w_m_mc):.4f}\n"
        weights_info += 44 * "="
        logging.info(weights_info)

        logging.info("[green]Done with feature scaling closure!")
    else:
        logging.info("[green]Done with feature scaling!")


@hydra.main(
    config_path=os.path.join(os.environ["ANALYSIS_ML_CONFIG_DIR"], "fakes"),
    config_name="training_config",
    version_base=None,
)
def main(config: DictConfig) -> None:
    setup_logger(config.min_logging_level)
    setup_analysis_dirs(config, verbose=False)

    dataset_config = config.dataset_config

    feature_scaling_config = dataset_config.feature_scaling.scaler_config
    dataloader_config = dataset_config.feature_scaling.dataloader_config

    perform_closure = dataset_config.feature_scaling.perform_closure

    categ_scaling = dataset_config.feature_scaling.get("categ_scaling", False)

    if categ_scaling:
        categ_feature_scaler = CategoricalFeatureScaler("categorical", feature_scaling_config.save_path)
    else:
        categ_feature_scaler = None

    if not perform_closure:
        logging.info("[green]Performing feature scaling!")
        logging.info(f"Saving scalers to: {feature_scaling_config.save_path}.")

        numer_feature_scaler = NumericalFeatureScaler(**feature_scaling_config)

        if categ_scaling:
            logging.info("Will save categoris for embedding calculation!")

        feature_closure = None
    else:
        logging.info("[green]Performing feature scaling closure!")

        feature_closure = FeatureScalingClosure(
            dataset_config.column_names,
            feature_scaling_config.scaler_type,
            feature_scaling_config.save_path,
            config.plotting_config.feature_scaling_closure_plot,
            categ_columns=dataset_config.get("categ_columns", None),
            n_max=feature_scaling_config.n_max,
        )
        numer_feature_scaler = None

    scale_seesaw_dataset(
        dataset_config,
        dataloader_config,
        numer_feature_scaler=numer_feature_scaler,
        categ_feature_scaler=categ_feature_scaler,
        feature_closure=feature_closure,
    )


if __name__ == "__main__":
    main()
