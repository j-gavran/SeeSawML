from __future__ import annotations

import logging
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
from f9columnar.hdf5_dataloader import Hdf5IterableDataset, Hdf5IteratorDfMaker, Hdf5LoaderIterator
from omegaconf import DictConfig, ListConfig
from torch import multiprocessing

from seesaw.dataset_utils.scalers import CategoricalFeatureScaler, NumericalFeatureScaler
from seesaw.fakes.utils import get_column_selection, handle_fakes_dataset

IteratorReturnType = tuple[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    dict[str, Any],
]
WeightedBatchType = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    dict[str, Any],
]


class SeesawHdf5Iterator:
    def __init__(
        self,
        worker_id: int,
        data_file: str,
        mc_file: str,
        data_start_entry: int,
        data_stop_entry: int,
        mc_start_entry: int,
        mc_stop_entry: int,
        batch_size: int,
        column_idx: np.ndarray,
        column_names: list[str],
        rescale_column_values: np.ndarray,
        dataset_kwargs: dict[str, Any],
    ) -> None:
        # hdf5 iterator setup
        self.worker_id = worker_id

        self.data_file, self.mc_file = data_file, mc_file
        self.data_start_entry, self.data_stop_entry = data_start_entry, data_stop_entry
        self.mc_start_entry, self.mc_stop_entry = mc_start_entry, mc_stop_entry

        self.data_file, self.data_pile = self.data_file.split(":")
        self.mc_file, self.mc_pile = self.mc_file.split(":")

        self.data_handle = h5py.File(self.data_file, "r")
        self.mc_handle = h5py.File(self.mc_file, "r")

        # batch setup
        self.batch_size, self.requested_batch_size = batch_size, batch_size
        self.column_idx = column_idx
        self.rescale_column_values = rescale_column_values
        self.drop_last = dataset_kwargs["drop_last"]
        self.shuffle = dataset_kwargs.get("shuffle", True)

        # physics setup
        self.use_data, self.use_mc = dataset_kwargs["use_data"], dataset_kwargs["use_mc"]
        self.use_loose, self.use_tight = dataset_kwargs["use_loose"], dataset_kwargs["use_tight"]
        self.data_label, self.mc_label = dataset_kwargs["data_label"], dataset_kwargs["mc_label"]

        self.categ_column_idx = dataset_kwargs["categ_column_idx"]  # discrete variables
        self.numer_column_idx = dataset_kwargs["numer_column_idx"]  # continuous variables

        self.average_prescales = dataset_kwargs.get("average_prescales", False)

        # pt cut setup
        self.pt_cut: np.ndarray | None

        pt_cut = dataset_kwargs.get("pt_cut", None)

        if pt_cut is not None:
            self.pt_cut = np.array([pt_cut["min"], pt_cut["max"]])
        else:
            self.pt_cut = None

        # internal setup
        self.total, self.current = 0, 0

        self.type_idx: int
        self.weight_idx: int
        self.pt_idx: int | None
        self.column_names: list[str]

        self._setup_column_names(column_names)

        # feature scaling
        self.scaler_type = dataset_kwargs.get("scaler_type", None)

        self.numer_feature_scaler: NumericalFeatureScaler | None
        self.categ_feature_scaler: CategoricalFeatureScaler | None

        if self.scaler_type is not None:
            scaler_path = dataset_kwargs.get("scaler_path", None)
            self._setup_scalers(scaler_path)
        else:
            self.numer_feature_scaler, self.categ_feature_scaler = None, None

        # internal data types
        self.X: np.ndarray
        self.y: np.ndarray
        self.w: np.ndarray
        self.y_lt: np.ndarray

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

    def _setup_scalers(self, scaler_path: str | None) -> None:
        if scaler_path is None:
            raise ValueError("scaler_path must be provided if scaler_type is provided!")

        if len(self.categ_column_idx) != 0:
            categ_column_names = [self.column_names[i] for i in self.categ_column_idx]
        else:
            categ_column_names = []

        if len(self.numer_column_idx) != 0:
            numer_column_names = [self.column_names[i] for i in self.numer_column_idx]
        else:
            numer_column_names = []

        if len(self.numer_column_idx) != 0:
            self.numer_feature_scaler = NumericalFeatureScaler(self.scaler_type, save_path=scaler_path)
            self.numer_feature_scaler = self.numer_feature_scaler.load(numer_column_names)

            if self.numer_feature_scaler is None:
                raise RuntimeError("Failed to load numerical feature scaler!")
        else:
            self.numer_feature_scaler = None

        if len(self.categ_column_idx) != 0:
            self.categ_feature_scaler = CategoricalFeatureScaler("categorical", save_path=scaler_path)
            self.categ_feature_scaler = self.categ_feature_scaler.load(categ_column_names)

            if self.categ_feature_scaler is None:
                raise RuntimeError("Failed to load categorical feature scaler!")
        else:
            self.categ_feature_scaler = None

        self.column_names = categ_column_names + numer_column_names

    def close(self) -> None:
        self.data_handle.close()
        self.mc_handle.close()

    def _make_report(self) -> dict[str, Any]:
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

    def __iter__(self) -> SeesawHdf5Iterator:
        return self

    def _on_iter_start_setup(self) -> None:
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
        self.X, self.y, self.w, self.y_lt = handle_fakes_dataset(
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
            self.X, self.y, self.w, self.y_lt = self.X[pt_mask], self.y[pt_mask], self.w[pt_mask], self.y_lt[pt_mask]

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
            if self.categ_feature_scaler is not None:
                X_categ = self.categ_feature_scaler.transform(self.X[:, self.categ_column_idx])
            else:
                X_categ = None

            if self.numer_feature_scaler is not None:
                X_numer = self.numer_feature_scaler.transform(self.X[:, self.numer_column_idx])
            else:
                X_numer = None

            if X_categ is not None and X_numer is not None:
                self.X = np.concatenate([X_categ, X_numer], axis=1)
                self.categ_column_idx = np.arange(X_categ.shape[1])
                self.numer_column_idx = np.arange(X_categ.shape[1], X_categ.shape[1] + X_numer.shape[1])
            elif X_categ is not None:
                self.X = X_categ
            elif X_numer is not None:
                self.X = X_numer
            else:
                raise RuntimeError("Both X_categ and X_numer are None!")

        # total number of events after cuts
        self.total = len(self.X)

        # set batch size to total if batch size is larger than total
        if self.batch_size > self.total:
            self.batch_size = self.total

    def __next__(self) -> IteratorReturnType:
        if self.current == 0:
            self._on_iter_start_setup()

        if self.current == self.total:
            self.close()
            raise StopIteration

        next_current = self.current + self.batch_size
        if next_current >= self.total:
            next_current = self.total

        if self.drop_last:
            if next_current - self.current < self.batch_size:
                self.close()
                raise StopIteration

        X, y = self.X[self.current : next_current], self.y[self.current : next_current]
        w, y_lt = self.w[self.current : next_current], self.y_lt[self.current : next_current]

        self.current = next_current

        reports = self._make_report()

        X_t, y_t = torch.from_numpy(X), torch.from_numpy(y)
        w_t, y_lt_t = torch.from_numpy(w), torch.from_numpy(y_lt)

        return (X_t, y_t, w_t, y_lt_t), reports


class SeesawHdf5LoaderIterator(Hdf5LoaderIterator):
    def __init__(
        self,
        name: str,
        iterators_df: pd.DataFrame,
        worker_id: int,
        batch_size: int,
        column_idx: np.ndarray,
        column_names: list[str],
        rescale_column_values: np.ndarray,
        dataset_kwargs: dict[str, Any],
    ) -> None:
        super().__init__(name, iterators_df, worker_id, processors=None)
        self.batch_size = batch_size
        self.column_idx = column_idx
        self.column_names = column_names
        self.rescale_column_values = rescale_column_values
        self.dataset_kwargs = dataset_kwargs

        self.data_iterators_df = self.iterators_df[self.iterators_df["is_data"] == True]
        self.mc_iterators_df = self.iterators_df[self.iterators_df["is_data"] == False]

        if len(self.data_iterators_df) != len(self.mc_iterators_df):
            raise ValueError("Number of data and mc iterators do not match!")

        self.iterators_df: pd.DataFrame = pd.DataFrame({"idx": [i for i in range(len(self.data_iterators_df))]})

    def _make_hdf5_iterator(self, df: pd.Series) -> SeesawHdf5Iterator:
        idx = df["idx"]
        data_df, mc_df = self.data_iterators_df.iloc[idx], self.mc_iterators_df.iloc[idx]

        return SeesawHdf5Iterator(
            self.worker_id,
            data_df["file"],
            mc_df["file"],
            data_df["start"],
            data_df["stop"],
            mc_df["start"],
            mc_df["stop"],
            self.batch_size,
            self.column_idx,
            self.column_names,
            self.rescale_column_values,
            self.dataset_kwargs,
        )


class SeesawHdf5IterableDataset(Hdf5IterableDataset):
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
        if num_workers == -1:
            num_workers = multiprocessing.cpu_count()

        if type(files) is str:
            files = [files]
        elif type(files) is not list:
            raise ValueError("files must be a string or a list of strings!")

        self._set_split_n_piles(split_n_piles)
        self.stage = stage

        super().__init__(name, files, dataset_names=["data", "mc"], num_workers=num_workers, use_piles=True)
        self.batch_size = batch_size

        self.split_n_piles: dict[str, list[int]] | None
        self.total_split_n_piles: int | None
        self.dataset_kwargs: dict[str, Any]
        self.all_column_names: list[str]
        self.used_column_names: list[str]
        self.rescale_column_values: np.ndarray
        self.categ_column_idx: np.ndarray | None
        self.numer_column_idx: np.ndarray | None

        self._set_columns(column_names, categ_columns, column_names_rescale)
        self._set_dataset_kwargs(dataset_kwargs)

    def _set_split_n_piles(self, split_n_piles) -> None:
        if split_n_piles is None:
            self.split_n_piles = None
            self.total_split_n_piles = None
            return None

        check_types = []
        for k in split_n_piles.keys():
            check_types.append(type(split_n_piles[k]))

        if len(set(check_types)) != 1:
            raise ValueError("All values in split_n_piles must be of the same type!")

        is_of_type = check_types[0]

        if is_of_type is list or is_of_type is ListConfig:
            self.split_n_piles = split_n_piles
            self.total_split_n_piles = sum([len(v) for v in split_n_piles.values()])
            return None

        _split_n_piles, current_idx = {}, 0
        for k in split_n_piles.keys():
            _split_n_piles[k] = [i for i in range(current_idx, current_idx + split_n_piles[k])]
            current_idx += split_n_piles[k]

        self.split_n_piles = _split_n_piles
        self.total_split_n_piles = sum([len(v) for v in _split_n_piles.values()])
        return None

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

    def _set_columns(
        self,
        column_names: list[str] | ListConfig | None,
        categ_columns: list[str] | ListConfig | None,
        column_names_rescale: dict[str, float] | DictConfig | None,
    ):
        file_name = self.files[0]
        if len(self.files) > 1:
            logging.warning("Only the first file will be used to set column names and rescale values!")

        self.all_column_names, self.used_column_names, self.column_idx, self.categ_column_idx, self.numer_column_idx = (
            get_column_selection(file_name, column_names, categ_columns)
        )

        self.rescale_column_values = np.ones(len(self.all_column_names))

        if column_names_rescale is not None:
            for k, rescale_value in column_names_rescale.items():
                if type(k) is not str:
                    raise TypeError("Key must be of type str!")

                if k not in self.all_column_names:
                    raise ValueError(f"Column {k} not found in used columns!")

                idx = self.all_column_names.index(k)
                self.rescale_column_values[idx] = rescale_value

        logging.info(f"Using X columns: {self.used_column_names}")

        if column_names_rescale is not None:
            logging.info(f"Rescaling columns: {list(column_names_rescale.keys())}")

        if len(self.categ_column_idx) != 0:
            logging.info(f"Categorical columns: {categ_columns}.")

        if len(self.numer_column_idx) != 0:
            logging.info(f"Numerical columns: {[self.used_column_names[i] for i in self.numer_column_idx]}.")

    def _get_df_iterators(self) -> pd.DataFrame:
        data_piles, mc_piles = {}, {}

        for k, v in self.metadata.items():
            pile_name = k.split(":")[1]
            if "data" in pile_name:
                data_piles[k] = {"shape": v["shape"]}
            elif "mc" in pile_name:
                mc_piles[k] = {"shape": v["shape"]}
            else:
                raise ValueError(f"Unknown pile type in {pile_name}")

        data_keys, mc_keys = list(data_piles.keys()), list(mc_piles.keys())

        if len(data_keys) != len(mc_keys):
            raise ValueError("Number of data and mc piles do not match!")
        else:
            n_piles = len(data_keys)

        if self.total_split_n_piles is not None:
            if self.total_split_n_piles > n_piles:
                raise ValueError("Number of split_n_piles exceeds the number of data and mc piles!")

        if self.stage is not None and self.split_n_piles is not None:
            idx = self.split_n_piles[self.stage]
        else:
            logging.warning("No splits or stage defined. Using all data and mc piles!")
            idx = [i for i in range(n_piles)]

        if self.num_workers > len(idx):
            raise ValueError("Number of workers cannot exceed the number of split_n_piles!")

        data_mc_metadata: dict[str, dict] = {"data": {}, "mc": {}}
        for i in idx:
            data_key, mc_key = data_keys[i], mc_keys[i]
            data_mc_metadata["data"][data_key] = data_piles[data_key]
            data_mc_metadata["mc"][mc_key] = mc_piles[mc_key]

        data_mc_shapes = {}
        for data_mc, shapes_dct in data_mc_metadata.items():
            dim_0, dim_1 = 0, []
            for k, v in shapes_dct.items():
                shape = v["shape"]
                dim_0 += shape[0]
                dim_1.append(shape[1])

            if len(set(dim_1)) != 1:
                raise ValueError("Number of columns in data and mc piles do not match!")

            if data_mc == "data":
                data_size = dim_0
            else:
                mc_size = dim_0

            data_mc_shapes[data_mc] = (dim_0, dim_1[0])

        self.shape = (data_size + mc_size, dim_1[0])
        logging.info(f"Data size: {data_size}, MC size: {mc_size}, columns: {dim_1[0]}")

        data_mc_iterator_dct = {}

        for data_mc in ["data", "mc"]:
            data_mc_iterator_dct[data_mc] = Hdf5IteratorDfMaker(
                self.name,
                data_mc_metadata[data_mc],
                self.num_workers,
                data_mc_shapes[data_mc],
            ).make()

            if data_mc == "data":
                data_mc_iterator_dct[data_mc]["is_data"] = True
            else:
                data_mc_iterator_dct[data_mc]["is_data"] = False

        data_mc_iterator_df = pd.concat([data_mc_iterator_dct["data"], data_mc_iterator_dct["mc"]], ignore_index=True)
        data_mc_iterator_df.drop(["chunk_size", "holdout_range", "shuffle"], axis=1, inplace=True)

        # fix carry over events from previous worker to the next one
        to_merge_df = data_mc_iterator_df[data_mc_iterator_df["start"] != 0]
        data_mc_iterator_df.loc[to_merge_df.index - 1]["stop"] = to_merge_df["stop"]
        data_mc_iterator_df.drop(to_merge_df.index, inplace=True)

        # overwrite worker_id to balance data and mc
        data_iterators_df = data_mc_iterator_df[data_mc_iterator_df["is_data"] == True]
        mc_iterators_df = data_mc_iterator_df[data_mc_iterator_df["is_data"] == False]

        allocate_worker, data_mc_iterator_df_lst = 0, []
        for i in range(len(idx)):
            data_df_i, mc_df_i = data_iterators_df.iloc[[i]].copy(), mc_iterators_df.iloc[[i]].copy()
            data_df_i["worker_id"], mc_df_i["worker_id"] = allocate_worker, allocate_worker

            data_mc_iterator_df_lst += [data_df_i, mc_df_i]

            allocate_worker += 1

            if allocate_worker % self.num_workers == 0:
                allocate_worker = 0

        data_mc_iterator_df = pd.concat(data_mc_iterator_df_lst).reset_index(drop=True)

        return data_mc_iterator_df

    def __iter__(self) -> SeesawHdf5LoaderIterator:
        worker_info = torch.utils.data.get_worker_info()

        if worker_info is None:
            worker_id = 0
        else:
            worker_id = worker_info.id

        iterators_df = self.worker_iterators_df[self.worker_iterators_df["worker_id"] == worker_id].copy()

        return SeesawHdf5LoaderIterator(
            self.name,
            iterators_df,
            worker_id,
            self.batch_size,
            self.column_idx,
            self.all_column_names,
            self.rescale_column_values,
            self.dataset_kwargs,
        )


def tensor_collate_fn(batch) -> WeightedBatchType:
    X, y, w, y_lt = batch[0]
    reports = batch[1]

    return X, y, w, y_lt, reports
