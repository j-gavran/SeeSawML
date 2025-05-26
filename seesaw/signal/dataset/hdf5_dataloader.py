import logging
from typing import Any, Type

import h5py
import numpy as np
from omegaconf import DictConfig, ListConfig

from seesaw.dataset_utils.dual_dataset import DualHdf5Dataset, DualHdf5IterableDataset, DualHdf5Iterator
from seesaw.signal.utils import handle_signal_dataset
from seesaw.types import DatasetFuncType


class SignalSeesawHdf5Iterator(DualHdf5Iterator):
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
        bkg_file = iter_info_dct["first_file"]
        sig_file = iter_info_dct["second_file"]

        self.bkg_start_entry = iter_info_dct["first_start_entry"]
        self.bkg_stop_entry = iter_info_dct["first_stop_entry"]
        self.sig_start_entry = iter_info_dct["second_start_entry"]
        self.sig_stop_entry = iter_info_dct["second_stop_entry"]

        bkg_file, self.bkg_pile = bkg_file.split(":")
        sig_file, self.sig_pile = sig_file.split(":")

        self.bkg_handle = h5py.File(bkg_file, "r")
        self.sig_handle = h5py.File(sig_file, "r")

        # physics setup
        self.bkg_label, self.sig_label = dataset_kwargs["bkg_label"], dataset_kwargs["sig_label"]
        self.n_bkg, self.n_sig = dataset_kwargs["n_bkg"], dataset_kwargs["n_sig"]
        self.use_mc_weights = dataset_kwargs["use_mc_weights"]
        self.use_class_weights = dataset_kwargs["use_class_weights"]

        if self.use_class_weights and self.imbalanced_sampler is not None:
            raise ValueError("Cannot use class weights and imbalanced sampler at the same time!")

        # internal setup
        self.weight_idx: int
        self.mass_idx: int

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
            if column_name == "weights":
                self.weight_idx = i
            elif column_name == "sig_type":
                self.mass_idx = i
            else:
                _column_names.append(column_name)

        self.column_names = _column_names

    def close(self) -> None:
        self.bkg_handle.close()
        self.sig_handle.close()

    def make_report(self) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "bkg_pile": self.bkg_pile,
            "sig_pile": self.sig_pile,
            "batch_size": self.requested_batch_size,
            "total": self.total,
            "current": self.current,
            "column_names": self.column_names,
            "categ_column_idx": self.categ_column_idx,
            "numer_column_idx": self.numer_column_idx,
            "scaler": self.numer_feature_scaler,
            "categ_scaler": self.categ_feature_scaler,
            "bkg_label": self.bkg_label,
            "sig_label": self.sig_label,
            "use_mc_weights": self.use_mc_weights,
            "use_class_weights": self.use_class_weights,
            "n_bkg": self.n_bkg,
            "n_sig": self.n_sig,
            "imbalanced_sampler": self.used_imbalanced_sampler,
        }

    def on_iter_start_setup(self) -> None:
        # load bkg and sig
        bkg = self.bkg_handle[self.bkg_pile][self.bkg_start_entry : self.bkg_stop_entry, self.column_idx]
        sig = self.sig_handle[self.sig_pile][self.sig_start_entry : self.sig_stop_entry, self.column_idx]

        # handle data and mc combinations
        self.X, self.y, self.w, self.y_aux = handle_signal_dataset(
            bkg,
            sig,
            bkg_label=self.bkg_label,
            sig_label=self.sig_label,
            mass_idx=self.mass_idx,
            weight_idx=self.weight_idx,
            rescale_column_values=self.rescale_column_values,
            shuffle=self.shuffle,
            imbalanced_sampler=self.imbalanced_sampler,
        )

        # feature scaling
        if self.scaler_type is not None:
            self.X = self.feature_scale(self.X)

        # total number of events after cuts
        self.total = len(self.X)

        # set batch size to total if batch size is larger than total
        if self.batch_size > self.total:
            self.batch_size = self.total


class SignalSeesawHdf5IterableDataset(DualHdf5IterableDataset):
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
            dataset_names=["bkg", "sig"],
            split_n_piles=split_n_piles,
            stage=stage,
            column_names=column_names,
            column_names_rescale=column_names_rescale,
            categ_columns=categ_columns,
            dataset_kwargs=dataset_kwargs,
        )

    @staticmethod
    def return_iterator() -> Type[SignalSeesawHdf5Iterator]:
        return SignalSeesawHdf5Iterator

    def set_dataset_kwargs(self, dataset_kwargs: dict[str, Any] | None) -> None:
        default_dataset_kwargs = {
            "bkg_label": 0,
            "sig_label": 1,
            "categ_column_idx": self.categ_column_idx,
            "numer_column_idx": self.numer_column_idx,
            "drop_last": True,
            "use_mc_weights": False,
            "use_class_weights": False,
            "n_bkg": self.n_first,
            "n_sig": self.n_second,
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


class SignalSeesawHdf5Dataset(DualHdf5Dataset):
    def __init__(
        self,
        name: str,
        file: str,
        split_n_piles: dict[str, list[int] | int] | DictConfig | None = None,
        stage: str | None = None,
        column_names: list[str] | ListConfig | None = None,
        column_names_rescale: dict[str, float] | DictConfig | None = None,
        categ_columns: list[str] | ListConfig | None = None,
        dataset_kwargs: dict[str, Any] | None = None,
    ) -> None:

        super().__init__(
            name,
            file,
            dataset_names=["bkg", "sig"],
            split_n_piles=split_n_piles,
            stage=stage,
            column_names=column_names,
            column_names_rescale=column_names_rescale,
            categ_columns=categ_columns,
            dataset_kwargs=dataset_kwargs,
        )

        if self.dataset_kwargs["use_class_weights"] and self.imbalanced_sampler is not None:
            raise ValueError("Cannot use class weights and imbalanced sampler at the same time!")

    def get_dataset_function(self) -> DatasetFuncType:
        return handle_signal_dataset

    def make_report(self) -> dict[str, Any]:
        return {
            "bkg_label": self.dataset_kwargs["bkg_label"],
            "sig_label": self.dataset_kwargs["sig_label"],
            "categ_column_idx": self.categ_column_idx,
            "numer_column_idx": self.numer_column_idx,
            "drop_last": self.dataset_kwargs.get("drop_last", False),
            "use_mc_weights": self.dataset_kwargs["use_mc_weights"],
            "use_class_weights": self.dataset_kwargs["use_class_weights"],
            "n_bkg": self.n_first,
            "n_sig": self.n_second,
            "column_names": self.column_names,
            "scaler": self.numer_feature_scaler,
            "categ_scaler": self.categ_feature_scaler,
            "imbalanced_sampler": self.used_imbalanced_sampler,
        }
