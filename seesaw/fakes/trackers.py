import os
from typing import Any

import hist
import numpy as np
from f9ml.training.trackers import Tracker
from omegaconf import DictConfig

from seesaw.fakes.hdf5_dataloader import WeightedBatchType
from seesaw.fakes.utils import get_log_binning, get_num_den_weights, to_cpu_numpy


class NumDenTracker(Tracker):
    def __init__(
        self,
        experiment_conf: DictConfig,
        plotting_conf: DictConfig,
        tracker_path: str,
        num_den: str,
    ) -> None:
        super().__init__(experiment_conf, tracker_path)
        if num_den not in ["num", "den"]:
            raise ValueError("num_den should be either 'num' or 'den'")

        self.plotting_conf = plotting_conf
        self.num_den = num_den
        self.tracker_epoch = -1

        self.hists: dict[str, hist.Hist]
        self.hists_info: dict[str, dict[str, bool | int]]

    def on_new_epoch(self, reports: dict[str, Any]) -> None:
        self.hists, self.hists_info = {}, {}

        column_names = reports["column_names"]
        plot_columns = list(self.plotting_conf.keys())

        for plot_column in plot_columns:
            plot_column = str(plot_column)

            if plot_column not in column_names:
                raise RuntimeError(f"Column name {plot_column} not found in the reports!")

            plot_conf = self.plotting_conf[plot_column]

            x_min, x_max, nbins = plot_conf["x_min"], plot_conf["x_max"], plot_conf["nbins"]

            if plot_conf["logx"] is True:
                bins = get_log_binning(x_min, x_max, nbins)
            else:
                bins = np.linspace(x_min, x_max, nbins)

            for data_mc in [True, False]:
                for is_reweighted in [False, True]:
                    k = f"{plot_column}"

                    if data_mc:
                        k += "_data"
                    else:
                        k += "_mc"

                    if is_reweighted:
                        k += "_reweighted"

                    self.hists_info[k] = {"is_data": False, "is_reweighted": False, "idx": 0}

                    self.hists_info[k]["is_data"] = True if data_mc else False
                    self.hists_info[k]["is_reweighted"] = True if is_reweighted else False
                    self.hists_info[k]["idx"] = column_names.index(plot_column)

                    self.hists[k] = hist.Hist(hist.axis.Variable(bins, name=k), storage=hist.storage.Weight())

    def make_plotting_dirs(self) -> dict[str, str]:
        return {"hists": f"{self.base_dir}/hists/"}

    def create_dirs(self) -> None:
        self.plotting_dirs = self.make_plotting_dirs()

        for d in list(self.plotting_dirs.values()):
            os.makedirs(d, exist_ok=True)

    def get_predictions(self, batch: WeightedBatchType) -> None:
        X, y, w, _, reports = batch

        data_label, mc_label = reports["data_label"], reports["mc_label"]

        data_mask, mc_mask = y == data_label, y == mc_label

        X_data, X_mc = X[data_mask], X[mc_mask]
        w_data, w_mc = w[data_mask], w[mc_mask]

        w_nn_data = get_num_den_weights(self.module, X_data, is_data=True, mc_label=mc_label, data_label=data_label)
        w_nn_mc = get_num_den_weights(self.module, X_mc, is_data=False, mc_label=mc_label, data_label=data_label)

        w_nn_data, w_nn_mc = w_nn_data.flatten(), w_nn_mc.flatten()

        X_data, X_mc, w_data, w_mc = to_cpu_numpy(X_data, X_mc, w_data, w_mc)  # type: ignore
        w_nn_data, w_nn_mc = to_cpu_numpy(w_nn_data, w_nn_mc)  # type: ignore

        for k, h in self.hists.items():
            h_info = self.hists_info[k]
            idx = h_info["idx"]

            if h_info["is_reweighted"]:
                if h_info["is_data"]:
                    h.fill(X_data[:, idx], weight=w_data * w_nn_data)
                else:
                    h.fill(X_mc[:, idx], weight=w_mc * w_nn_mc)
            else:
                if h_info["is_data"] == "data":
                    h.fill(X_data[:, idx], weight=w_data)
                else:
                    h.fill(X_mc[:, idx], weight=w_mc)

    def compute(self, batch: WeightedBatchType, stage: str) -> bool:
        self.stage, self.current_epoch = stage, self.module.current_epoch

        if self.current_epoch == 0:
            self.on_first_epoch()

        if self.current_epoch % self.experiment_conf["check_metrics_n_epoch"] != 0 and stage != "test":
            return False

        if self.current_epoch != self.tracker_epoch:
            self.on_new_epoch(batch[-1])
            self.tracker_epoch = self.current_epoch

        self.get_predictions(batch)

        return True

    def plot(self) -> None:
        self.module.logger.experiment.log_artifact(local_path=self.base_dir, run_id=self.module.logger.run_id)
