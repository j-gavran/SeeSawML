from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any

import hist
import lightning as L
import numpy as np
import torch
from omegaconf import DictConfig

from seesaw.fakes.hdf5_dataloader import WeightedBatchType
from seesaw.fakes.models.loss import DensityRatio
from seesaw.fakes.plotting import (
    plot_1d_density_ratio,
    plot_2d_density_ratio,
    plot_flow_latent_space,
    plot_flow_samples,
    plot_num_den_hists,
    plot_num_den_weights,
)
from seesaw.fakes.utils import get_log_binning, get_num_den_weights, nn_reweight, to_cpu_numpy


class Tracker(ABC):
    def __init__(self, experiment_conf: DictConfig, tracker_path: str) -> None:
        self.experiment_conf = experiment_conf
        self.tracker_path = tracker_path

        self.module: L.LightningModule

        self.current_epoch: int
        self.plotting_dirs: dict[str, str]
        self.stage: str

        self.base_dir = f"{self.tracker_path}/{self.experiment_conf['run_name']}/"

    def __call__(self, module: L.LightningModule) -> Tracker:
        self.module = module
        return self

    def on_first_epoch(self) -> None:
        self.create_dirs()

    def create_dirs(self) -> None:
        self.plotting_dirs = self.make_plotting_dirs()

        for d in list(self.plotting_dirs.values()):
            os.makedirs(d, exist_ok=True)

    @abstractmethod
    def make_plotting_dirs(self) -> dict[str, str]:
        pass

    def get_predictions(self, *args: Any, **kwargs: Any) -> None:
        return None

    @abstractmethod
    def compute(self, batch: Any, stage: str) -> bool:
        self.stage, self.current_epoch = stage, self.module.current_epoch

        if self.current_epoch == 0:
            self.on_first_epoch()

        if self.current_epoch % self.experiment_conf["check_metrics_n_epoch"] != 0 and self.stage != "test":
            return False

        self.get_predictions(stage)

        return True

    @abstractmethod
    def plot(self, stage: str) -> bool:
        self.module.logger.experiment.log_artifact(local_path=self.base_dir, run_id=self.module.logger.run_id)  # type: ignore
        return True


class NumDenTracker(Tracker):
    def __init__(
        self,
        experiment_conf: DictConfig,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        plotting_conf: DictConfig,
        tracker_path: str,
        num_den: str,
    ) -> None:
        super().__init__(experiment_conf, tracker_path)
        if num_den not in ["num", "den"]:
            raise ValueError("num_den should be either 'num' or 'den'")

        self.dataset_conf = dataset_conf
        self.model_conf = model_conf
        self.plotting_conf = plotting_conf
        self.num_den = num_den
        self.tracker_epoch = -1

        self.density_ratio = DensityRatio(name=self.model_conf["training_config"]["loss"])

        self.hists: dict[str, dict[str, hist.Hist]]
        self.hists_info: dict[str, dict[str, dict[str, bool | int]]]
        self.weights_hists: dict[str, hist.Hist]

    def _get_all_weights_bins(self, name: str) -> np.ndarray:
        plot_conf = self.plotting_conf["subtraction_plot"]["weights"][name]
        return np.linspace(plot_conf[0], plot_conf[1], plot_conf[2])

    def _all_weights(self) -> None:
        weights_hs = [
            "data_prescales",
            "mc_weights",
            "data_out",
            "mc_out",
            "data_density",
            "mc_density",
            "data_sub",
            "mc_sub",
            "data_reweighted",
            "mc_reweighted",
        ]

        hs = {}
        for h_name in weights_hs:
            hs[h_name] = self._get_all_weights_bins(h_name)

        for h_name, bins in hs.items():
            h = hist.Hist(hist.axis.Variable(bins, name=h_name))
            self.weights_hists[h_name] = h

    def _data_mc_reweighted(self, plot_column: str, column_names: list[str]) -> None:
        plot_conf = self.plotting_conf["subtraction_plot"]["variables"][plot_column]

        x_min, x_max, nbins = plot_conf["x_min"], plot_conf["x_max"], plot_conf["nbins"]

        if plot_conf["logx"] is True:
            bins = get_log_binning(x_min, x_max, nbins)
        else:
            bins = np.linspace(x_min, x_max, nbins)

        for data_mc in [True, False]:
            for is_reweighted in [False, True]:
                if data_mc:
                    k = "data"
                else:
                    k = "mc"

                if is_reweighted:
                    k += "_reweighted"

                self.hists_info[plot_column][k] = {"is_data": False, "is_reweighted": False, "idx": 0}

                self.hists_info[plot_column][k]["is_data"] = True if data_mc else False
                self.hists_info[plot_column][k]["is_reweighted"] = True if is_reweighted else False
                self.hists_info[plot_column][k]["idx"] = column_names.index(plot_column)

                h = hist.Hist(hist.axis.Variable(bins, name=k), storage=hist.storage.Weight())
                self.hists[plot_column][k] = h

                if plot_conf["logx"] is True:
                    setattr(h, "logx", True)
                else:
                    setattr(h, "logx", False)

    def on_new_epoch(self, reports: dict[str, Any]) -> None:
        self.weights_hists = {}
        self._all_weights()

        self.hists, self.hists_info = {}, {}

        column_names = reports["column_names"]
        categ_columns = self.dataset_conf.get("categ_columns", [])
        column_names = [c for c in column_names if c not in categ_columns]

        plot_columns = list(self.plotting_conf["subtraction_plot"]["variables"].keys())

        for plot_column in plot_columns:
            plot_column = str(plot_column)

            if plot_column not in column_names:
                raise RuntimeError(f"Column name {plot_column} not found in the reports!")

            self.hists[plot_column], self.hists_info[plot_column] = {}, {}
            self._data_mc_reweighted(plot_column, column_names)

    def make_plotting_dirs(self) -> dict[str, str]:
        return {"hists": f"{self.base_dir}/hists/"}

    def get_predictions(self, batch: WeightedBatchType) -> None:
        X, y, w, _, reports = batch

        data_label, mc_label = reports["data_label"], reports["mc_label"]

        data_mask, mc_mask = y == data_label, y == mc_label

        X_data, X_mc = X[data_mask], X[mc_mask]
        w_data, w_mc = w[data_mask], w[mc_mask]

        w_nn_data, density_data, f_data = get_num_den_weights(
            self.module,
            X_data,
            reports=reports,
            is_data=True,
            density_ratio=self.density_ratio,
            return_intermediate=True,
        )
        w_nn_mc, density_mc, f_mc = get_num_den_weights(
            self.module,
            X_mc,
            reports=reports,
            is_data=False,
            density_ratio=self.density_ratio,
            return_intermediate=True,
        )

        numer_idx = reports["numer_column_idx"]
        X_data, X_mc = X_data[:, numer_idx], X_mc[:, numer_idx]

        w_nn_data, w_nn_mc = w_nn_data.flatten(), w_nn_mc.flatten()
        density_mc, density_data = density_mc.flatten(), density_data.flatten()
        f_data, f_mc = f_data.flatten(), f_mc.flatten()

        X_data, X_mc, w_data, w_mc = to_cpu_numpy(X_data, X_mc, w_data, w_mc)  # type: ignore
        w_nn_data, w_nn_mc = to_cpu_numpy(w_nn_data, w_nn_mc)  # type: ignore
        density_data, density_mc = to_cpu_numpy(density_data, density_mc)  # type: ignore
        f_data, f_mc = to_cpu_numpy(f_data, f_mc)  # type: ignore

        w_nn_data, w_nn_mc = np.nan_to_num(w_nn_data), np.nan_to_num(w_nn_mc)  # type: ignore

        feature_scaler = reports["scaler"]
        if feature_scaler is not None:
            if X_data.shape[0] >= 1:
                X_data = feature_scaler.inverse_transform(X_data)

            if X_mc.shape[0] >= 1:
                X_mc = feature_scaler.inverse_transform(X_mc)

        self.weights_hists["data_prescales"].fill(w_data)
        self.weights_hists["mc_weights"].fill(w_mc)
        self.weights_hists["data_out"].fill(f_data)
        self.weights_hists["mc_out"].fill(f_mc)
        self.weights_hists["data_density"].fill(density_data)
        self.weights_hists["mc_density"].fill(density_mc)
        self.weights_hists["data_sub"].fill(w_nn_data)
        self.weights_hists["mc_sub"].fill(w_nn_mc)
        self.weights_hists["data_reweighted"].fill(w_data * w_nn_data)
        self.weights_hists["mc_reweighted"].fill(w_mc * w_nn_mc)

        for plot_column, plot_column_dct in self.hists.items():
            for k, h in plot_column_dct.items():
                h_info = self.hists_info[plot_column][k]

                idx = h_info["idx"]

                if h_info["is_reweighted"]:
                    if h_info["is_data"]:
                        h.fill(X_data[:, idx], weight=w_data * w_nn_data)
                    else:
                        h.fill(X_mc[:, idx], weight=w_mc * w_nn_mc)
                else:
                    if h_info["is_data"]:
                        h.fill(X_data[:, idx], weight=w_data)
                    else:
                        h.fill(X_mc[:, idx], weight=w_mc)

    def get_pt_binned_chi2(self):
        for k in self.hists.keys():
            if "pt" in k:
                pt_col = k
                break

        h_data, h_mc = self.hists[pt_col]["data"], self.hists[pt_col]["mc"]
        h_data_reweighted, h_mc_reweighted = self.hists[pt_col]["data_reweighted"], self.hists[pt_col]["mc_reweighted"]

        eps = 1.0e-12
        reference_sub = np.abs(h_data.values() - h_mc.values())
        nn_data_sub, nn_mc_sub = h_data_reweighted.values(), h_mc_reweighted.values()

        chi2_data = np.sum((nn_data_sub - (reference_sub + eps)) ** 2 / (reference_sub + eps))
        chi2_mc = np.sum((nn_mc_sub - (reference_sub + eps)) ** 2 / (reference_sub + eps))

        return chi2_data, chi2_mc

    def compute(self, batch: WeightedBatchType, stage: str) -> bool:
        self.stage, self.current_epoch = stage, self.module.current_epoch

        if self.tracker_epoch == -1:
            self.on_first_epoch()

        if self.current_epoch % self.experiment_conf["check_metrics_n_epoch"] != 0 and stage != "test":
            return False

        if self.current_epoch != self.tracker_epoch:
            self.on_new_epoch(batch[-1])
            self.tracker_epoch = self.current_epoch

        self.get_predictions(batch)

        return True

    def plot(self, stage: str) -> bool:
        self.module.logger.experiment.log_artifact(local_path=self.base_dir, run_id=self.module.logger.run_id)  # type: ignore

        if self.current_epoch % self.experiment_conf["plot_metrics_n_epoch"] != 0 and stage != "test":
            return False

        plot_num_den_weights(
            self.weights_hists,
            save_dir=self.plotting_dirs["hists"],
            save_prefix=f"{self.num_den}_{stage}_{self.current_epoch}_",
        )
        plot_num_den_hists(
            self.hists,
            save_dir=self.plotting_dirs["hists"],
            save_prefix=f"{self.num_den}_{stage}_{self.current_epoch}_",
        )

        return True


class RatioTracker(Tracker):
    def __init__(
        self,
        experiment_conf: DictConfig,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        plotting_conf: DictConfig,
        tracker_path: str,
    ) -> None:
        super().__init__(experiment_conf, tracker_path)

        self.dataset_conf = dataset_conf
        self.model_conf = model_conf
        self.plotting_conf = plotting_conf
        self.tracker_epoch = -1

        self.density_ratio = DensityRatio(name=self.model_conf["training_config"]["loss"])

        self.plot_1d_density: bool
        self.plot_2d_density: bool
        self.order_dct: dict[str, int]
        self.const_mesh: list[np.ndarray]
        self.const_density: list[np.ndarray]
        self.nbins: list[int]
        self.mesh: np.ndarray
        self.density: np.ndarray

    def make_plotting_dirs(self) -> dict[str, str]:
        return {"density1d": f"{self.base_dir}/density1d/", "density2d": f"{self.base_dir}/density2d/"}

    def _check_density_valid(self, column_names: list[str]) -> bool:
        if len(column_names) != 3:
            return False

        plotting_vars = [str(k) for k in self.plotting_conf["density_plot"]["variables"].keys()]

        for name in column_names:
            if name not in plotting_vars:
                return False

            if not any(k in name for k in ["pt", "met", "eta"]):
                return False

        return True

    def _get_column_names_order(self, column_names: list[str]) -> tuple[dict[str, int], dict[str, str]]:
        order_dct, full_name_dct = {}, {}
        for i, c in enumerate(column_names):
            if "pt" in c:
                order_dct["pt"], full_name_dct["pt"] = i, c
            elif "met" in c:
                order_dct["met"], full_name_dct["met"] = i, c
            elif "eta" in c:
                order_dct["eta"], full_name_dct["eta"] = i, c
            else:
                raise RuntimeError(f"Unknown column name {c}!")

        return order_dct, full_name_dct

    def get_1d_density_predictions(self, reports: dict[str, Any]) -> None:
        self.plot_1d_density = True
        column_names = reports["column_names"]

        scaler = reports["scaler"]

        if not self._check_density_valid(column_names):
            self.plot_1d_density = False
            return None

        met_const_bins = self.plotting_conf["density_plot"]["const_variables"]["met_const"]
        eta_const_bins = self.plotting_conf["density_plot"]["const_variables"]["eta_const"]

        plotting_pt_conf = self.plotting_conf["density_plot"]["variables"]["el_pt"]
        x_min, x_max = plotting_pt_conf["x_min"], plotting_pt_conf["x_max"]
        nbins, logx = plotting_pt_conf["nbins"], plotting_pt_conf.get("logx", False)

        if logx:
            pt_bins = get_log_binning(x_min, x_max, nbins).astype(np.float32)
        else:
            pt_bins = np.linspace(x_min, x_max, nbins).astype(np.float32)

        self.order_dct, _ = self._get_column_names_order(column_names)

        self.const_mesh, self.const_density = [], []
        for met_bin in met_const_bins:
            for eta_bin in eta_const_bins:
                met_const_arr = np.full(nbins, met_bin, dtype=np.float32)
                eta_const_arr = np.full(nbins, eta_bin, dtype=np.float32)

                columns = np.empty((nbins, 3), dtype=np.float32)
                columns[:, self.order_dct["pt"]] = pt_bins
                columns[:, self.order_dct["met"]] = met_const_arr
                columns[:, self.order_dct["eta"]] = eta_const_arr

                self.const_mesh.append(columns)

                if scaler is not None:
                    X = torch.from_numpy(scaler.transform(columns)).to(self.module.device)
                else:
                    X = torch.from_numpy(columns).to(self.module.device)

                density = nn_reweight(self.module, X, density_ratio=self.density_ratio).flatten()  # type: ignore
                self.const_density.append(density.cpu().numpy())

    def get_2d_density_predictions(self, reports: dict[str, Any]) -> None:
        self.plot_2d_density = True
        column_names = reports["column_names"]

        scaler = reports["scaler"]

        if not self._check_density_valid(column_names):
            self.plot_2d_density = False
            return None

        bins_lst, self.nbins = [], []

        self.order_dct, full_name_dct = self._get_column_names_order(column_names)
        idx, names = self.order_dct.values(), list(full_name_dct.values())

        plotting_column_names = [names[i] for i in idx]

        for plotting_var in plotting_column_names:
            plotting_var_conf = self.plotting_conf["density_plot"]["variables"][plotting_var]

            x_min, x_max = plotting_var_conf["x_min"], plotting_var_conf["x_max"]
            nbins, logx = plotting_var_conf["nbins"], plotting_var_conf.get("logx", False)

            self.nbins.append(nbins)

            if logx:
                bins = get_log_binning(x_min, x_max, nbins).astype(np.float32)
            else:
                bins = np.linspace(x_min, x_max, nbins).astype(np.float32)

            bins_lst.append(bins)

        meshes = list(np.meshgrid(*bins_lst, indexing="xy"))
        meshes = [m.flatten() for m in meshes]

        self.mesh = np.column_stack(meshes)

        X = torch.from_numpy(self.mesh).to(self.module.device)

        if scaler is not None:
            X = torch.from_numpy(scaler.transform(self.mesh)).to(self.module.device)
        else:
            X = torch.from_numpy(self.mesh).to(self.module.device)

        density = nn_reweight(self.module, X, density_ratio=self.density_ratio).flatten()  # type: ignore
        self.density = density.cpu().numpy()

    def compute(self, batch: WeightedBatchType, stage: str) -> bool:
        self.stage, self.current_epoch = stage, self.module.current_epoch

        if self.tracker_epoch == -1:
            self.on_first_epoch()

        if self.current_epoch % self.experiment_conf["check_metrics_n_epoch"] != 0 and stage != "test":
            return False

        if self.current_epoch != self.tracker_epoch:
            reports = batch[-1]
            self.get_1d_density_predictions(reports)
            self.get_2d_density_predictions(reports)
            self.tracker_epoch = self.current_epoch

        return True

    def plot(self, stage: str):
        self.module.logger.experiment.log_artifact(local_path=self.base_dir, run_id=self.module.logger.run_id)  # type: ignore

        if self.current_epoch % self.experiment_conf["check_metrics_n_epoch"] != 0 and stage != "test":
            return False

        if self.plot_1d_density:
            plot_1d_density_ratio(
                mesh=self.const_mesh,
                density=self.const_density,
                met_const_bins=self.plotting_conf["density_plot"]["const_variables"]["met_const"],
                order_dct=self.order_dct,
                save_dir=self.plotting_dirs["density1d"],
                save_prefix=f"{stage}_{self.current_epoch}_",
            )

        if self.plot_2d_density:
            plot_2d_density_ratio(
                mesh=self.mesh,
                density=self.density,
                nbins=self.nbins,
                order_dct=self.order_dct,
                save_dir=self.plotting_dirs["density2d"],
                save_prefix=f"{stage}_{self.current_epoch}_",
            )

        return True


class FlowTracker(Tracker):
    def __init__(
        self,
        experiment_conf: DictConfig,
        dataset_conf: DictConfig,
        plotting_conf: DictConfig,
        tracker_path: str,
    ) -> None:
        super().__init__(experiment_conf, tracker_path)

        self.dataset_conf = dataset_conf
        self.plotting_conf = plotting_conf
        self.tracker_epoch = -1

        self.column_names: list[str]
        self.batch_input: list[np.ndarray]
        self.batch_latent_space: list[np.ndarray]
        self.samples: list[np.ndarray]

    def make_plotting_dirs(self) -> dict[str, str]:
        return {"samples": f"{self.base_dir}/samples/", "inverse": f"{self.base_dir}/inverse/"}

    def on_new_epoch(self, reports: dict[str, Any]) -> None:
        self.column_names = reports["column_names"]
        self.batch_input = []
        self.samples = []
        self.batch_latent_space = []

    def get_latent_space(self, batch, n_batches=2) -> None:
        if len(self.batch_latent_space) > n_batches:
            return None

        inputs = batch[0].cpu().numpy()
        self.batch_input.append(inputs)

        with torch.no_grad():
            samples = self.module.sample(len(batch[0])).cpu().numpy()
            batch_latent_space = self.module.inverse(batch[0], batch[-1]).cpu().numpy()

        self.samples.append(samples)
        self.batch_latent_space.append(batch_latent_space)

    def compute(self, batch: WeightedBatchType, stage: str) -> bool:
        self.stage, self.current_epoch = stage, self.module.current_epoch

        if self.tracker_epoch == -1:
            self.on_first_epoch()

        if self.current_epoch % self.experiment_conf["check_metrics_n_epoch"] != 0 and stage != "test":
            return False

        if self.current_epoch != self.tracker_epoch:
            self.on_new_epoch(batch[-1])
            self.tracker_epoch = self.current_epoch

        self.get_latent_space(batch)

        return True

    def plot(self, stage: str):
        self.module.logger.experiment.log_artifact(local_path=self.base_dir, run_id=self.module.logger.run_id)  # type: ignore

        if self.current_epoch % self.experiment_conf["check_metrics_n_epoch"] != 0 and stage != "test":
            return False

        plot_flow_samples(
            self.batch_input,
            self.samples,
            self.column_names,
            save_dir=self.plotting_dirs["samples"],
            save_prefix=f"{stage}_{self.current_epoch}_",
        )

        plot_flow_latent_space(
            self.batch_input,
            self.batch_latent_space,
            self.column_names,
            save_dir=self.plotting_dirs["inverse"],
            save_prefix=f"{stage}_{self.current_epoch}_",
        )

        return True
