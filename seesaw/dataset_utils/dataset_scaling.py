from __future__ import annotations

import logging
import os
from typing import Callable

import hist
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
from omegaconf import DictConfig

from seesaw.dataset_utils.scalers import CategoricalFeatureScaler, NumericalFeatureScaler
from seesaw.fakes.training.tracker_plotting import atlas_label, make_subplots_grid, save_plot
from seesaw.utils.helpers import get_log_binning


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

            if column_name in self.original_hists:
                self.original_hists[column_name].fill(X[:, idx], weight=w)

            if column_name in self.scaled_hists:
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

            if n_rows == 1 and n_cols == 1:
                axs = np.array([axs])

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


ScalingFunctionType = Callable[
    [
        DictConfig,
        DictConfig,
        NumericalFeatureScaler | None,
        CategoricalFeatureScaler | None,
        FeatureScalingClosure | None,
    ],
    None,
]


def scale_dataset(config, scaling_function: ScalingFunctionType) -> None:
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
            logging.info("Will save categories for embedding calculation!")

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

    scaling_function(
        dataset_config,
        dataloader_config,
        numer_feature_scaler,
        categ_feature_scaler,
        feature_closure,
    )
