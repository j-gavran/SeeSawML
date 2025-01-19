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
from f9columnar.utils.helpers import dump_pickle, load_pickle
from f9columnar.utils.loggers import setup_logger
from omegaconf import DictConfig, open_dict
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MaxAbsScaler,
    MinMaxScaler,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)
from torch import multiprocessing
from torch.utils.data import DataLoader
from tqdm import tqdm

from seesaw.fakes.hdf5_dataloader import IteratorReturnType, SeesawHdf5IterableDataset
from seesaw.fakes.plotting import atlas_label, make_subplots_grid, save_plot
from seesaw.fakes.utils import get_log_binning, reset_loggers


class LogitTransform(BaseEstimator, TransformerMixin):
    def __init__(self, alpha: float = 1e-6, validate: bool = True) -> None:
        super().__init__()
        self.alpha = alpha
        self.validate = validate

    def validate_data(self, X: np.ndarray) -> None:
        if self.validate:
            test = (X + self.alpha >= 0) & (X - self.alpha <= 1)
            if not test.all():
                raise ValueError("Input data out of bounds!")

    def logistic_transform(self, x: np.ndarray) -> np.ndarray:
        x = (x - 0.5 * self.alpha) / (1 - self.alpha)
        return 1 / (1 + np.exp(-x))

    def logit_transform(self, x: np.ndarray) -> np.ndarray:
        x = x * (1 - self.alpha) + 0.5 * self.alpha
        return np.log(x / (1 - x))

    def fit(self, X: np.ndarray, y=None) -> LogitTransform:
        return self

    def transform(self, X: np.ndarray, y=None) -> np.ndarray:
        self.validate_data(X)
        return self.logit_transform(X)

    def fit_transform(self, X: np.ndarray, y=None) -> np.ndarray:
        return self.transform(X)

    def inverse_transform(self, X: np.ndarray, y=None) -> np.ndarray:
        return self.logistic_transform(X)


class FeatureScaler:
    def __init__(
        self,
        scale_type: str | None,
        partial_fit: bool = False,
        n_max: int | float | None = None,
        save_path: str | None = None,
        **scaler_kwargs: Any,
    ) -> None:
        self.scale_type = scale_type
        self.save_path = save_path
        self.scaler_kwargs = scaler_kwargs

        if partial_fit:
            if self.scale_type not in ["minmax", "maxabs", "standard"]:
                raise ValueError(f"Invalid scale type: {self.scale_type} for partial fit!")

        self.partial_fit = partial_fit

        self.n_max: int | float

        if n_max is not None:
            self.n_max = int(n_max)
        else:
            logging.info("No maximum number of events provided! Using all events for scaling.")
            self.n_max = np.inf

        self.n_total, self.cat_X = 0, None

        self.scaler = self._select_scaler()

    def _select_scaler(self):
        if self.scale_type == "minmax":
            return MinMaxScaler(**self.scaler_kwargs)
        elif self.scale_type == "maxabs":
            return MaxAbsScaler(**self.scaler_kwargs)
        elif self.scale_type == "standard":
            return StandardScaler(**self.scaler_kwargs)
        elif self.scale_type == "robust":
            return RobustScaler(**self.scaler_kwargs)
        elif self.scale_type == "quantile":
            return QuantileTransformer(**self.scaler_kwargs)
        elif self.scale_type == "power":
            return PowerTransformer(**self.scaler_kwargs)
        elif self.scale_type == "logit":
            return Pipeline(
                steps=[
                    ("minmax", MinMaxScaler()),
                    ("logit", LogitTransform()),
                ],
            )
        elif self.scale_type == "standard_logit":
            return Pipeline(
                steps=[
                    ("sigmoid transform", MinMaxScaler()),
                    ("logit transform", LogitTransform()),
                    ("normal transform", StandardScaler()),
                ]
            )
        elif self.scale_type is None:
            return None
        else:
            raise ValueError(f"Invalid scale type: {self.scale_type}!")

    def fit(self, X: np.ndarray) -> FeatureScaler | None:
        if self.partial_fit:
            return self._partial_fit(X)
        else:
            return self._accumulated_fit(X)

    def _partial_fit(self, X: np.ndarray) -> FeatureScaler | None:
        self.scaler.partial_fit(X)
        self.n_total += X.shape[0]

        if self.n_total >= self.n_max:
            logging.info(f"Reached maximum number of events: {self.n_total}/{self.n_max}!")
            return None
        else:
            return self

    def _accumulated_fit(self, X: np.ndarray) -> FeatureScaler | None:
        if self.cat_X is None:
            self.cat_X = X  # type: ignore
        else:
            self.cat_X = np.concatenate([self.cat_X, X])

        self.n_total += X.shape[0]

        if self.n_total >= self.n_max:
            self.scaler.fit(self.cat_X)
            self.cat_X = None
            logging.info(f"Reached maximum number of events: {self.n_total}/{self.n_max}!")
            return None
        else:
            return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.scaler.transform(X)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        return self.scaler.inverse_transform(X)

    def save(self, column_names: list[str] | None = None) -> None:
        if self.save_path is None or self.scale_type is None:
            raise ValueError("No save path provided!")

        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)

        if column_names is not None:
            save_str = f"{self.scale_type}_{'_'.join(sorted(column_names))}.p"
        else:
            save_str = f"{self.scale_type}.p"

        save_name = os.path.join(self.save_path, save_str)

        logging.info(f"Saving {self.scale_type} scaler as {save_name}.")

        dump_pickle(save_name, self.__dict__)

    def load(self, column_names: list[str] | None = None) -> None:
        if self.save_path is None:
            raise ValueError("No save path provided!")

        if column_names is not None:
            load_str = f"{self.scale_type}_{'_'.join(sorted(column_names))}.p"
        else:
            load_str = f"{self.scale_type}.p"

        load_name = os.path.join(self.save_path, load_str)

        logging.info(f"Loading {self.scale_type} scaler from {load_name}.")

        self.__dict__.update(load_pickle(load_name))


class FeatureScalingClosure:
    def __init__(
        self,
        column_names: list[str],
        scale_type: str,
        save_path: str,
        plotting_config: DictConfig,
        n_max: int | float | None = None,
    ) -> None:
        _column_names = []
        for column_name in column_names:
            if column_name.endswith("_type") or column_name == "weights":
                continue
            else:
                _column_names.append(column_name)

        self.scale_type = scale_type

        self.feature_scaler = FeatureScaler(scale_type=self.scale_type, save_path=save_path)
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

            os.makedirs(self.plotting_config.save_dir, exist_ok=True)

            save_path = os.path.join(self.plotting_config.save_dir, f"{self.scale_type}_{h_type}_closure.pdf")
            save_plot(fig, save_path)


def X_collate_fn(batch: IteratorReturnType) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    return batch[0][0].numpy(), batch[0][2].numpy(), batch[1]


def scale_seesaw_dataset(
    dataset_config: DictConfig,
    dataloader_config: DictConfig,
    feature_scaler: FeatureScaler | None = None,
    feature_closure: FeatureScalingClosure | None = None,
) -> None:
    if dataset_config.num_workers == -1:
        num_workers = multiprocessing.cpu_count()

    dataset_kwargs: dict[Any, Any] = {
        "use_data": True,
        "use_mc": True,
        "use_loose": True,
        "use_tight": True,
    }

    dataset_kwargs = dict(dataset_config.dataset_kwargs) | dataset_kwargs

    column_names = dataset_config.column_names
    categ_column_names = dataset_config.categ_columns

    if categ_column_names is None:
        categ_column_names = []

    cont_column_names = [c for c in column_names if c not in categ_column_names]

    hdf5_dataset = SeesawHdf5IterableDataset(
        "seesawDatasetScaling",
        files=dataset_config.files,
        num_workers=num_workers,
        batch_size=np.inf if dataloader_config.batch_size is None else dataloader_config.batch_size,  # type: ignore
        split_n_piles=None,
        column_names=cont_column_names,
        column_names_rescale=dataset_config.column_names_rescale,
        categ_columns=None,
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
    for batch in hdf5_dataloader:
        X, w, reports = batch

        if feature_scaler is not None:
            fit_result = feature_scaler.fit(X)

            if fit_result is None:
                break

        if feature_closure is not None:
            closure_result = feature_closure.fill(X, w, reports["column_names"])

            if closure_result is None:
                break

        n = X.shape[0]
        total += n
        p_bar.update(n)

    p_bar.close()

    if feature_scaler is not None:
        feature_scaler.save(column_names=reports["column_names"])

    if feature_closure is not None:
        feature_closure.plot()


@hydra.main(config_path="config/ml_config", config_name="training_config", version_base=None)
def run_scaling(config: DictConfig) -> None:
    reset_loggers()
    setup_logger(config.min_logging_level)

    dataset_config = config.dataset_config

    feature_scaling_config = dataset_config.feature_scaling.scaler_config
    dataloader_config = dataset_config.feature_scaling.dataloader_config

    perform_closure = dataset_config.feature_scaling.perform_closure

    if not perform_closure:
        feature_scaler = FeatureScaler(**feature_scaling_config)
        feature_closure = None
    else:
        feature_closure = FeatureScalingClosure(
            dataset_config.column_names,
            feature_scaling_config.scale_type,
            feature_scaling_config.save_path,
            config.plotting_config.feature_scaling_closure,
            n_max=feature_scaling_config.n_max,
        )
        feature_scaler = None

    scale_seesaw_dataset(
        dataset_config,
        dataloader_config,
        feature_scaler=feature_scaler,
        feature_closure=feature_closure,
    )


if __name__ == "__main__":
    run_scaling()
