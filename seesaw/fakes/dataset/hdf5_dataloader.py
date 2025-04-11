import logging
from typing import Any, Type

import h5py
import numpy as np
from omegaconf import DictConfig, ListConfig

from seesaw.dataset_utils.dual_dataset import DualHdf5IterableDataset, DualHdf5Iterator
from seesaw.fakes.utils import handle_fakes_dataset


class FakesSeesawHdf5Iterator(DualHdf5Iterator):
    def __init__(
        self,
        worker_id: int,
        iter_info_dct: dict[str, Any],
        batch_size: int,
        column_idx: np.ndarray,
        column_names: list[str],
        rescale_column_values: np.ndarray,
        dataset_kwargs: dict[str, Any],
    ) -> None:
        super().__init__(
            worker_id,
            iter_info_dct,
            batch_size,
            column_idx,
            column_names,
            rescale_column_values,
            dataset_kwargs,
        )

        # hdf5 iterator setup
        data_file = iter_info_dct["first_file"]
        mc_file = iter_info_dct["second_file"]

        self.data_start_entry = iter_info_dct["first_start_entry"]
        self.data_stop_entry = iter_info_dct["first_stop_entry"]
        self.mc_start_entry = iter_info_dct["second_start_entry"]
        self.mc_stop_entry = iter_info_dct["second_stop_entry"]

        data_file, self.data_pile = data_file.split(":")
        mc_file, self.mc_pile = mc_file.split(":")

        self.data_handle = h5py.File(data_file, "r")
        self.mc_handle = h5py.File(mc_file, "r")

        # physics setup
        self.use_data, self.use_mc = dataset_kwargs["use_data"], dataset_kwargs["use_mc"]
        self.use_loose, self.use_tight = dataset_kwargs["use_loose"], dataset_kwargs["use_tight"]
        self.data_label, self.mc_label = dataset_kwargs["data_label"], dataset_kwargs["mc_label"]

        self.average_prescales = dataset_kwargs.get("average_prescales", False)

        # pt cut setup
        self.pt_cut: np.ndarray | None

        pt_cut = dataset_kwargs.get("pt_cut", None)

        if pt_cut is not None:
            self.pt_cut = np.array([pt_cut["min"], pt_cut["max"]])
        else:
            self.pt_cut = None

        # internal setup
        self.type_idx: int
        self.weight_idx: int
        self.pt_idx: int | None

        self._setup_column_names(column_names)

        # feature scaling
        self.scaler_type = dataset_kwargs.get("scaler_type", None)

        if self.scaler_type is not None:
            scaler_path = dataset_kwargs.get("scaler_path", None)
            self.setup_scalers(scaler_path, self.scaler_type)
        else:
            self.numer_feature_scaler, self.categ_feature_scaler = None, None

    def _setup_column_names(self, column_names: list[str]) -> None:
        _column_names = []
        for i, column_name in enumerate(column_names):
            if column_name.endswith("_type"):
                self.type_idx = i
            elif column_name == "weights":
                self.weight_idx = i
            else:
                _column_names.append(column_name)

        if self.pt_cut is not None:
            for i, c in enumerate(_column_names):
                if "pt" in c:
                    self.pt_idx = i
        else:
            self.pt_idx = None

        self.column_names = _column_names

    def close(self) -> None:
        self.data_handle.close()
        self.mc_handle.close()

    def make_report(self) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "data_pile": self.data_pile,
            "mc_pile": self.mc_pile,
            "batch_size": self.requested_batch_size,
            "total": self.total,
            "current": self.current,
            "column_names": self.column_names,
            "use_data": self.use_data,
            "use_mc": self.use_mc,
            "use_loose": self.use_loose,
            "use_tight": self.use_tight,
            "data_label": self.data_label,
            "mc_label": self.mc_label,
            "categ_column_idx": self.categ_column_idx,
            "numer_column_idx": self.numer_column_idx,
            "pt_cut": self.pt_cut,
            "scaler": self.numer_feature_scaler,
            "categ_scaler": self.categ_feature_scaler,
        }

    def __iter__(self) -> DualHdf5Iterator:
        return self

    def on_iter_start_setup(self) -> None:
        # load data and/or mc
        if self.use_data and self.use_mc:
            data = self.data_handle[self.data_pile][self.data_start_entry : self.data_stop_entry, self.column_idx]
            mc = self.mc_handle[self.mc_pile][self.mc_start_entry : self.mc_stop_entry, self.column_idx]

        elif self.use_data and not self.use_mc:
            data = self.data_handle[self.data_pile][self.data_start_entry : self.data_stop_entry, self.column_idx]
            mc = None

        elif not self.use_data and self.use_mc:
            mc = self.mc_handle[self.mc_pile][self.mc_start_entry : self.mc_stop_entry, self.column_idx]
            data = None

        else:
            raise ValueError("Need one or both of data or mc!")

        # handle data and mc combinations
        self.X, self.y, self.w, self.y_aux = handle_fakes_dataset(
            data,
            mc,
            use_data=self.use_data,
            use_mc=self.use_mc,
            use_loose=self.use_loose,
            use_tight=self.use_tight,
            data_label=self.data_label,
            mc_label=self.mc_label,
            type_idx=self.type_idx,
            weight_idx=self.weight_idx,
            rescale_column_values=self.rescale_column_values,
            shuffle=self.shuffle,
        )

        # apply pt cut if provided
        if self.pt_cut is not None:
            pt_min, pt_max = self.pt_cut[0], self.pt_cut[1]
            pt_mask = (self.X[:, self.pt_idx] >= pt_min) & (self.X[:, self.pt_idx] < pt_max)
            self.X, self.y, self.w, self.y_aux = self.X[pt_mask], self.y[pt_mask], self.w[pt_mask], self.y_aux[pt_mask]

        # average prescales
        if self.average_prescales:
            w_data_mask = self.y == self.data_label
            w_mc_mask = self.y == self.mc_label

            if len(self.w[w_data_mask]) == 0:
                w_mean_prescale = 1.0
            else:
                w_mean_prescale = np.mean(self.w[w_data_mask])

            self.w[w_data_mask] = 1.0
            self.w[w_mc_mask] = self.w[w_mc_mask] / w_mean_prescale

        # feature scaling
        if self.scaler_type is not None:
            self.X = self.feature_scale(self.X)

        # total number of events after cuts
        self.total = len(self.X)

        # set batch size to total if batch size is larger than total
        if self.batch_size > self.total:
            self.batch_size = self.total


class FakesSeesawHdf5IterableDataset(DualHdf5IterableDataset):
    def __init__(
        self,
        name: str,
        files: str | list[str],
        num_workers: int,
        batch_size: int,
        split_n_piles: dict[str, list[int] | int] | DictConfig | None = None,
        stage: str | None = None,
        column_names: list[str] | ListConfig | None = None,
        column_names_rescale: dict[str, float] | DictConfig | None = None,
        categ_columns: list[str] | ListConfig | None = None,
        dataset_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            name,
            files,
            num_workers,
            batch_size,
            dataset_names=["data", "mc"],
            split_n_piles=split_n_piles,
            stage=stage,
            column_names=column_names,
            column_names_rescale=column_names_rescale,
            categ_columns=categ_columns,
            dataset_kwargs=dataset_kwargs,
        )

    @staticmethod
    def _return_iterator() -> Type[FakesSeesawHdf5Iterator]:
        return FakesSeesawHdf5Iterator

    def _set_dataset_kwargs(self, dataset_kwargs: dict[str, Any] | None) -> None:
        default_dataset_kwargs = {
            "use_data": True,
            "use_mc": True,
            "use_loose": True,
            "use_tight": True,
            "data_label": 0,
            "mc_label": 1,
            "categ_column_idx": self.categ_column_idx,
            "numer_column_idx": self.numer_column_idx,
            "drop_last": True,
            "pt_cut": None,
        }

        if dataset_kwargs is None:
            self.dataset_kwargs = default_dataset_kwargs
        else:
            for k in dataset_kwargs.keys():
                if k not in default_dataset_kwargs:
                    logging.info(f"Unknown dataset_kwargs key {k} will be ignored in reports!")

            for k, v in default_dataset_kwargs.items():
                if k not in dataset_kwargs:
                    dataset_kwargs[k] = v

            self.dataset_kwargs = dataset_kwargs

        if self.dataset_kwargs["use_data"] is False and self.dataset_kwargs["use_mc"] is False:
            raise ValueError("use_data and use_mc cannot be both False!")

        if self.dataset_kwargs["use_loose"] is False and self.dataset_kwargs["use_tight"] is False:
            raise ValueError("use_loose and use_tight cannot be both False!")
