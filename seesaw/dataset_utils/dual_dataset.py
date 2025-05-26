from __future__ import annotations

import glob
import json
import logging
import os
from abc import ABC, abstractmethod
from typing import Any, Callable, Type

import h5py
import numpy as np
import pandas as pd
import torch
from f9columnar.hdf5_dataloader import Hdf5IterableDataset, Hdf5IteratorDfMaker, Hdf5LoaderIterator
from omegaconf import DictConfig, ListConfig
from torch import multiprocessing
from torch.utils.data import Dataset
from tqdm import tqdm

from seesaw.dataset_utils.imbalanced_sampler import ImbalancedSampler
from seesaw.dataset_utils.scalers import CategoricalFeatureScaler, NumericalFeatureScaler
from seesaw.types import (
    ColumnSelectionType,
    DatasetFuncType,
    IteratorReturnType,
    MemoryBatchSamplerType,
    WeightedBatchType,
)


def tensor_collate_fn(batch: IteratorReturnType) -> WeightedBatchType:
    X, y, w, y_aux = batch[0]
    reports = batch[1]

    return X, y, w, y_aux, reports


def tensor_memory_collate_fn(batch: MemoryBatchSamplerType) -> WeightedBatchType:
    X, y, w, y_aux = batch[0][0]
    reports = batch[0][1]

    return X, y, w, y_aux, reports


def get_hdf5_metadata(hdf5_file_path: str) -> dict[str, Any]:
    with h5py.File(hdf5_file_path, "r") as f:
        metadata = json.loads(f["metadata"][()])
    return metadata


def get_hdf5_columns(hdf5_file_path: str, dataset_names: list[str]) -> tuple[list[str], list[str]]:
    metadata = get_hdf5_metadata(hdf5_file_path)
    return metadata[f"{dataset_names[0]}_columns"], metadata[f"{dataset_names[1]}_columns"]


def _find_first_hdf5(pattern: str) -> str | None:
    matches = glob.glob(pattern)

    if len(matches) == 0:
        return None
    else:
        return matches[0]


def resolve_hdf5_path(hdf5_file: str) -> str:
    """Resolves path to an HDF5 file, supporting wildcards and fallback search in the ANALYSIS_ML_DATA_DIR."""

    data_dir = os.environ["ANALYSIS_ML_DATA_DIR"]

    # handle wildcard path
    if hdf5_file.endswith("*"):
        logging.info(f"Wildcard found in {hdf5_file}. Using the first HDF5 file for column selection.")

        wildcard_hdf5_file = _find_first_hdf5(f"{hdf5_file}.hdf5")

        if wildcard_hdf5_file:
            return wildcard_hdf5_file
        else:
            fallback_hdf5_file = _find_first_hdf5(os.path.join(data_dir, "*.hdf5"))

            if fallback_hdf5_file:
                logging.warning(f"Using fallback HDF5 file: {fallback_hdf5_file}")
                return fallback_hdf5_file
            else:
                raise RuntimeError(f"No HDF5 files found matching {hdf5_file} or {data_dir}/*.hdf5!")

    # handle absolute path
    if not os.path.exists(hdf5_file):
        fallback_hdf5_file = os.path.join(data_dir, os.path.basename(hdf5_file))

        if not os.path.exists(fallback_hdf5_file):
            raise RuntimeError(f"HDF5 file not found at '{hdf5_file}' or '{fallback_hdf5_file}'!")

        logging.warning(f"Using fallback HDF5 file: {fallback_hdf5_file}")
        return fallback_hdf5_file

    return hdf5_file


def get_column_selection(
    hdf5_file: str,
    column_names: list[str] | ListConfig | None,
    dataset_names: list[str],
    categ_columns: list[str] | ListConfig | None = None,
    offset_for_scaler: bool = False,
) -> ColumnSelectionType:

    resolved_hdf5_file_path = resolve_hdf5_path(hdf5_file)

    data_columns, mc_columns = get_hdf5_columns(resolved_hdf5_file_path, dataset_names)

    if len(mc_columns) != len(data_columns):
        raise ValueError("Number of data and mc piles do not match!")
    else:
        hdf5_columns = data_columns

    if column_names is None:
        column_names = hdf5_columns

    # indices of columns to select from all saved hdf5 columns
    column_idx = np.sort(np.array([hdf5_columns.index(c) for c in column_names]))
    all_columns = [hdf5_columns[i] for i in column_idx]

    used_columns = []
    for column_name in all_columns:
        # skip type and weights columns because they are not used in X
        if column_name.endswith("_type") or column_name == "weights":
            continue

        used_columns.append(column_name)

    if categ_columns is None:
        return all_columns, used_columns, column_idx, np.array([]), np.arange(len(used_columns) - 2)

    # indices of categorical and numerical columns
    categ_column_idx, numer_column_idx = [], []
    for i, column_name in enumerate(used_columns):
        if column_name in categ_columns:
            categ_column_idx.append(i)
        else:
            numer_column_idx.append(i)

    if not offset_for_scaler:
        return all_columns, used_columns, column_idx, np.array(categ_column_idx), np.array(numer_column_idx)

    # scaler always starts with categorical columns
    offset_used_columns = [used_columns[i] for i in categ_column_idx + numer_column_idx]

    offset_categ_column_idx = np.arange(len(categ_column_idx))
    offset_numer_column_idx = np.arange(len(categ_column_idx), len(categ_column_idx) + len(numer_column_idx))

    return all_columns, offset_used_columns, column_idx, offset_categ_column_idx, offset_numer_column_idx


class DualHdf5Iterator(ABC):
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
        super().__init__()

        # general setup
        self.worker_id = worker_id
        self.column_names = column_names

        # batch setup
        self.batch_size, self.requested_batch_size = batch_size, batch_size
        self.column_idx = column_idx
        self.rescale_column_values = rescale_column_values
        self.drop_last = dataset_kwargs["drop_last"]
        self.shuffle = dataset_kwargs.get("shuffle", True)

        # setup imbalanced class sampling
        self.imbalanced_sampler: ImbalancedSampler | None

        self.used_imbalanced_sampler = dataset_kwargs.get("imbalanced_sampler", None)

        if self.used_imbalanced_sampler is not None:
            imbalanced_sampler_kwargs = dataset_kwargs.get("imbalanced_sampler_kwargs", {})
            self.imbalanced_sampler = ImbalancedSampler(self.used_imbalanced_sampler, **imbalanced_sampler_kwargs)
        else:
            self.imbalanced_sampler = None

        # physics setup
        self.categ_column_idx = dataset_kwargs["categ_column_idx"]  # discrete variables
        self.numer_column_idx = dataset_kwargs["numer_column_idx"]  # continuous variables

        # set by setup_scalers
        self.numer_feature_scaler: NumericalFeatureScaler | None = None
        self.categ_feature_scaler: CategoricalFeatureScaler | None = None

        # internal setup
        self.total, self.current = 0, 0

        # internal data types
        self.X: np.ndarray
        self.y: np.ndarray
        self.w: np.ndarray
        self.y_aux: np.ndarray

    def __iter__(self) -> DualHdf5Iterator:
        return self

    def setup_scalers(self, scaler_path: str | None, scaler_type: str) -> None:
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
            self.numer_feature_scaler = NumericalFeatureScaler(scaler_type, save_path=scaler_path)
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

    def feature_scale(self, X: np.ndarray) -> np.ndarray:
        if self.categ_feature_scaler is not None:
            X_categ = self.categ_feature_scaler.transform(X[:, self.categ_column_idx])
        else:
            X_categ = None

        if self.numer_feature_scaler is not None:
            X_numer = self.numer_feature_scaler.transform(X[:, self.numer_column_idx])
        else:
            X_numer = None

        if X_categ is not None and X_numer is not None:
            X = np.concatenate([X_categ, X_numer], axis=1)
            self.categ_column_idx = np.arange(X_categ.shape[1])
            self.numer_column_idx = np.arange(X_categ.shape[1], X_categ.shape[1] + X_numer.shape[1])
        elif X_categ is not None:
            X = X_categ
        elif X_numer is not None:
            X = X_numer
        else:
            raise RuntimeError("Both X_categ and X_numer are None!")

        return X

    @abstractmethod
    def on_iter_start_setup(self) -> None:
        """Logic to get data from the hdf5 file to iterate."""
        pass

    @abstractmethod
    def make_report(self) -> dict[str, Any]:
        """Make report for the current batch."""
        pass

    @abstractmethod
    def close(self) -> None:
        """Close the h5py file handle."""
        pass

    def __next__(self) -> IteratorReturnType:
        if self.current == 0:
            self.on_iter_start_setup()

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
        w, y_aux = self.w[self.current : next_current], self.y_aux[self.current : next_current]

        self.current = next_current

        reports = self.make_report()

        X_t, y_t = torch.from_numpy(X), torch.from_numpy(y)
        w_t, y_aux_t = torch.from_numpy(w), torch.from_numpy(y_aux)

        return (X_t, y_t, w_t, y_aux_t), reports


class DualHdf5LoaderIterator(Hdf5LoaderIterator):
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
        first_group_name: str,
    ) -> None:
        super().__init__(name, iterators_df, worker_id, processors=None)
        self.batch_size = batch_size
        self.column_idx = column_idx
        self.column_names = column_names
        self.rescale_column_values = rescale_column_values
        self.dataset_kwargs = dataset_kwargs

        self.first_iterators_df = self.iterators_df[self.iterators_df[f"is_{first_group_name}"] == True]
        self.second_iterators_df = self.iterators_df[self.iterators_df[f"is_{first_group_name}"] == False]

        if len(self.first_iterators_df) != len(self.second_iterators_df):
            raise ValueError("Number of iterators in two groups do not match!")

        self.iterators_df: pd.DataFrame = pd.DataFrame({"idx": [i for i in range(len(self.first_iterators_df))]})

        self.seesaw_iterator: Type[DualHdf5Iterator] | None = None

    def set_iterator(self, seesaw_iterator: Type[DualHdf5Iterator]) -> None:
        self.seesaw_iterator = seesaw_iterator

    def _make_hdf5_iterator(self, df: pd.Series) -> DualHdf5Iterator:
        idx = df["idx"]
        first_df, second_df = self.first_iterators_df.iloc[idx], self.second_iterators_df.iloc[idx]

        if self.seesaw_iterator is None:
            raise RuntimeError("Seesaw iterator not set!")

        iter_info_dct = {
            "first_file": first_df["file"],
            "second_file": second_df["file"],
            "first_start_entry": first_df["start"],
            "first_stop_entry": first_df["stop"],
            "second_start_entry": second_df["start"],
            "second_stop_entry": second_df["stop"],
        }

        return self.seesaw_iterator(
            self.worker_id,
            iter_info_dct,
            self.batch_size,
            self.column_idx,
            self.column_names,
            self.rescale_column_values,
            self.dataset_kwargs,
        )


class DualHdf5IterableDataset(ABC, Hdf5IterableDataset):
    def __init__(
        self,
        name: str,
        files: str | list[str],
        num_workers: int,
        batch_size: int,
        dataset_names: list[str] | None = None,
        split_n_piles: dict[str, list[int] | int] | DictConfig | None = None,
        stage: str | None = None,
        column_names: list[str] | ListConfig | None = None,
        column_names_rescale: dict[str, float] | DictConfig | None = None,
        categ_columns: list[str] | ListConfig | None = None,
        dataset_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Iterable dataset with dual datasets (given by `dataset_names`) for HDF5 files."""
        if num_workers == -1:
            num_workers = multiprocessing.cpu_count()

        if type(files) is str:
            if files.endswith("*"):
                files = glob.glob(f"{files}.hdf5")
                logging.info(f"Wildcard found {len(files)} hdf5 files.")
            else:
                files = [files]
        elif type(files) is list:
            pass
        else:
            raise ValueError("files must be a string or a list of strings!")

        if len(files) == 0:
            raise RuntimeError("No hdf5 files found!")

        if dataset_names is None:
            dataset_names = ["data", "mc"]

        self._set_split_n_piles(split_n_piles)
        self.stage = stage

        super().__init__(name, files, dataset_names=dataset_names, num_workers=num_workers, use_piles=True)
        self.batch_size = batch_size

        # internal variables
        self.split_n_piles: dict[str, list[int]] | None
        self.total_split_n_piles: int | None
        self.dataset_kwargs: dict[str, Any]
        self.all_column_names: list[str]
        self.used_column_names: list[str]
        self.rescale_column_values: np.ndarray
        self.categ_column_idx: np.ndarray | None
        self.numer_column_idx: np.ndarray | None

        # internal methods
        self._set_columns(column_names, categ_columns, column_names_rescale)
        self.set_dataset_kwargs(dataset_kwargs)

        # sizes of dual datasets
        self.n_first, self.n_second = 0, 0

    @staticmethod
    @abstractmethod
    def return_iterator() -> Type[DualHdf5Iterator]:
        """This method should be implemented in the child class by the user."""
        pass

    def _set_split_n_piles(self, split_n_piles: dict[str, list[int] | int] | DictConfig | None) -> None:
        if split_n_piles is None:
            self.split_n_piles = None
            self.total_split_n_piles = None
            return None

        check_types = []
        for k in split_n_piles.keys():
            check_types.append(type(split_n_piles[str(k)]))

        if len(set(check_types)) != 1:
            raise TypeError("All values in split_n_piles must be of the same type!")

        is_of_type = check_types[0]

        if is_of_type is list or is_of_type is ListConfig:
            self.split_n_piles = split_n_piles  # type: ignore
            self.total_split_n_piles = sum([len(v) for v in split_n_piles.values()])  # type: ignore
            return None

        _split_n_piles, current_idx = {}, 0
        for k in split_n_piles.keys():
            _split_n_piles[k] = [i for i in range(current_idx, current_idx + split_n_piles[k])]  # type: ignore
            current_idx += split_n_piles[k]  # type: ignore

        self.split_n_piles = _split_n_piles  # type: ignore
        self.total_split_n_piles = sum([len(v) for v in _split_n_piles.values()])
        return None

    @abstractmethod
    def set_dataset_kwargs(self, dataset_kwargs: dict[str, Any] | None) -> None:
        """This method should be implemented in the child class by the user."""
        pass

    def _set_columns(
        self,
        column_names: list[str] | ListConfig | None,
        categ_columns: list[str] | ListConfig | None,
        column_names_rescale: dict[str, float] | DictConfig | None,
    ):
        if column_names is not None and len(column_names) != len(set(column_names)):
            raise ValueError("Found duplicate column names!")

        if categ_columns is not None and len(categ_columns) != len(set(categ_columns)):
            raise ValueError("Found duplicate categorical column names!")

        file_name = self.files[0]
        if len(self.files) > 1:
            logging.warning("Only the first file will be used to set column names and rescale values!")

        self.all_column_names, self.used_column_names, self.column_idx, self.categ_column_idx, self.numer_column_idx = (
            get_column_selection(file_name, column_names, self.dataset_names, categ_columns=categ_columns)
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
        first_piles, second_piles = {}, {}

        first_group, second_group = self.dataset_names[0], self.dataset_names[1]

        for k, v in self.metadata.items():
            pile_name = k.split(":")[1]
            if first_group in pile_name:
                first_piles[k] = {"shape": v["shape"]}
            elif second_group in pile_name:
                second_piles[k] = {"shape": v["shape"]}
            else:
                raise ValueError(f"Unknown pile type in {pile_name}")

        first_file_keys, second_file_keys = list(first_piles.keys()), list(second_piles.keys())

        if len(second_file_keys) != len(first_file_keys):
            raise ValueError("Number of data and mc piles do not match!")
        else:
            n_piles = len(first_file_keys)

        if self.total_split_n_piles is not None:
            if self.total_split_n_piles > n_piles:
                raise ValueError("Number of split_n_piles exceeds the number of data and mc piles!")

        if self.stage is not None and self.split_n_piles is not None:
            pile_idx = self.split_n_piles[self.stage]
        else:
            logging.warning("No splits or stage defined. Using all data and mc piles!")
            pile_idx = [i for i in range(n_piles)]

        if self.num_workers > len(pile_idx):
            raise ValueError("Number of workers cannot exceed the number of split_n_piles!")

        group_metadata: dict[str, dict] = {first_group: {}, second_group: {}}
        for i in pile_idx:
            first_key, second_key = first_file_keys[i], second_file_keys[i]
            group_metadata[first_group][first_key] = first_piles[first_key]
            group_metadata[second_group][second_key] = second_piles[second_key]

        group_shapes = {}
        for group, shapes_dct in group_metadata.items():
            dim_0, dim_1 = 0, []
            for k, v in shapes_dct.items():
                shape = v["shape"]
                dim_0 += shape[0]
                dim_1.append(shape[1])

            if len(set(dim_1)) != 1:
                raise ValueError("Number of columns group piles do not match!")

            if group == first_group:
                first_size = dim_0
            else:
                second_size = dim_0

            group_shapes[group] = (dim_0, dim_1[0])

        self.shape = (first_size + second_size, dim_1[0])
        self.n_first, self.n_second = first_size, second_size
        logging.info(f"{first_group} size: {first_size}, {second_group} size: {second_size}, columns: {dim_1[0]}")

        group_iterator_dct = {}

        for group in [first_group, second_group]:
            group_iterator_dct[group] = Hdf5IteratorDfMaker(
                self.name,
                group_metadata[group],
                self.num_workers,
                group_shapes[group],
            ).make()

            if group == first_group:
                group_iterator_dct[group][f"is_{first_group}"] = True
            else:
                group_iterator_dct[group][f"is_{first_group}"] = False

        group_iterator_df = pd.concat(
            [group_iterator_dct[first_group], group_iterator_dct[second_group]],
            ignore_index=True,
        )
        group_iterator_df.drop(["chunk_size", "holdout_range", "shuffle"], axis=1, inplace=True)

        # fix carry over events from previous worker to the next one
        to_merge_df = group_iterator_df[group_iterator_df["start"] != 0]
        group_iterator_df.loc[to_merge_df.index - 1, "stop"] = to_merge_df["stop"].values
        group_iterator_df.drop(to_merge_df.index, inplace=True)
        group_iterator_df.reset_index(drop=True, inplace=True)

        # overwrite worker_id to balance groups (e.g. data and mc)
        first_iterators_df = group_iterator_df[group_iterator_df[f"is_{first_group}"] == True]
        second_iterators_df = group_iterator_df[group_iterator_df[f"is_{first_group}"] == False]

        allocate_worker, group_iterator_df_lst = 0, []
        for i in range(len(pile_idx)):
            first_df_i, second_df_i = first_iterators_df.iloc[[i]].copy(), second_iterators_df.iloc[[i]].copy()

            first_df_i["worker_id"], second_df_i["worker_id"] = allocate_worker, allocate_worker

            group_iterator_df_lst += [first_df_i, second_df_i]

            allocate_worker += 1

            if allocate_worker % self.num_workers == 0:
                allocate_worker = 0

        group_iterator_df = pd.concat(group_iterator_df_lst).reset_index(drop=True)

        return group_iterator_df

    def __iter__(self) -> DualHdf5LoaderIterator:
        worker_info = torch.utils.data.get_worker_info()

        if worker_info is None:
            worker_id = 0
        else:
            worker_id = worker_info.id

        iterators_df = self.worker_iterators_df[self.worker_iterators_df["worker_id"] == worker_id].copy()

        loader_iterator = DualHdf5LoaderIterator(
            self.name,
            iterators_df,
            worker_id,
            self.batch_size,
            self.column_idx,
            self.all_column_names,
            self.rescale_column_values,
            self.dataset_kwargs,
            self.dataset_names[0],
        )

        loader_iterator.set_iterator(self.return_iterator())

        return loader_iterator


class DualHdf5Dataset(ABC, Dataset):
    def __init__(
        self,
        name: str,
        file: str,
        dataset_names: list[str] | None = None,
        split_n_piles: dict[str, list[int] | int] | DictConfig | None = None,
        stage: str | None = None,
        column_names: list[str] | ListConfig | None = None,
        column_names_rescale: dict[str, float] | DictConfig | None = None,
        categ_columns: list[str] | ListConfig | None = None,
        dataset_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()

        if file.endswith("*"):
            raise NotImplementedError("Wildcard not supported for file names!")

        if type(file) is not str:
            raise NotImplementedError("Only single file is supported!")

        self.file = file

        if dataset_names is None:
            dataset_names = ["data", "mc"]

        if dataset_kwargs is None:
            dataset_kwargs = {}

        self.name = name
        self.dataset_names = dataset_names
        self.split_n_piles = split_n_piles
        self.stage = stage
        self.dataset_kwargs = dataset_kwargs

        self.all_column_names: list[str]
        self.used_column_names: list[str]
        self.column_idx: np.ndarray
        self.categ_column_idx: np.ndarray
        self.numer_column_idx: np.ndarray
        self.rescale_column_values: np.ndarray
        self.weght_idx: int
        self.type_idx: int
        self.imbalanced_sampler: ImbalancedSampler | None

        self.used_imbalanced_sampler = dataset_kwargs.get("imbalanced_sampler", None)

        if self.used_imbalanced_sampler is not None:
            imbalanced_sampler_kwargs = dataset_kwargs.get("imbalanced_sampler_kwargs", {})
            self.imbalanced_sampler = ImbalancedSampler(self.used_imbalanced_sampler, **imbalanced_sampler_kwargs)
        else:
            self.imbalanced_sampler = None

        self._set_columns(column_names, categ_columns, column_names_rescale)

        self.numer_feature_scaler: NumericalFeatureScaler | None = None
        self.categ_feature_scaler: CategoricalFeatureScaler | None = None

        self.scaler_type = dataset_kwargs.get("scaler_type", None)

        if self.scaler_type is not None:
            scaler_path = dataset_kwargs.get("scaler_path", None)
            self._setup_scalers(scaler_path, self.scaler_type)
        else:
            self.numer_feature_scaler, self.categ_feature_scaler = None, None

        self.n_first: int
        self.n_second: int

        self.X: torch.Tensor
        self.y: torch.Tensor
        self.w: torch.Tensor
        self.y_aux: torch.Tensor

        self._read_hdf5_piles_data_to_memory()

    @abstractmethod
    def get_dataset_function(self) -> DatasetFuncType:
        """Set the dataset function to be used here."""
        pass

    @abstractmethod
    def make_report(self) -> dict[str, Any]:
        pass

    def _set_columns(
        self,
        column_names: list[str] | ListConfig | None,
        categ_columns: list[str] | ListConfig | None,
        column_names_rescale: dict[str, float] | DictConfig | None,
    ) -> None:
        if column_names is not None and len(column_names) != len(set(column_names)):
            raise ValueError("Found duplicate column names!")

        if categ_columns is not None and len(categ_columns) != len(set(categ_columns)):
            raise ValueError("Found duplicate categorical column names!")

        self.all_column_names, self.used_column_names, self.column_idx, self.categ_column_idx, self.numer_column_idx = (
            get_column_selection(self.file, column_names, self.dataset_names, categ_columns=categ_columns)
        )

        for i, c in enumerate(self.all_column_names):
            if c.endswith("_type"):
                self.type_idx = i
            elif c == "weights":
                self.weght_idx = i
            else:
                continue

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

    def _setup_scalers(self, scaler_path: str | None, scaler_type: str) -> None:
        if scaler_path is None:
            raise ValueError("scaler_path must be provided if scaler_type is provided!")

        if len(self.categ_column_idx) != 0:
            categ_column_names = [self.used_column_names[i] for i in self.categ_column_idx]
        else:
            categ_column_names = []

        if len(self.numer_column_idx) != 0:
            numer_column_names = [self.used_column_names[i] for i in self.numer_column_idx]
        else:
            numer_column_names = []

        if len(self.numer_column_idx) != 0:
            self.numer_feature_scaler = NumericalFeatureScaler(scaler_type, save_path=scaler_path)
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

    def _feature_scale(self, X: np.ndarray) -> np.ndarray:
        if self.categ_feature_scaler is not None:
            X_categ = self.categ_feature_scaler.transform(X[:, self.categ_column_idx])
        else:
            X_categ = None

        if self.numer_feature_scaler is not None:
            X_numer = self.numer_feature_scaler.transform(X[:, self.numer_column_idx])
        else:
            X_numer = None

        if X_categ is not None and X_numer is not None:
            X = np.concatenate([X_categ, X_numer], axis=1)
            self.categ_column_idx = np.arange(X_categ.shape[1])
            self.numer_column_idx = np.arange(X_categ.shape[1], X_categ.shape[1] + X_numer.shape[1])
        elif X_categ is not None:
            X = X_categ
        elif X_numer is not None:
            X = X_numer
        else:
            raise RuntimeError("Both X_categ and X_numer are None!")

        return X

    def _piles_statistics(self, file_handle: h5py.File, piles: list[str]) -> None:
        first_name, second_name = self.dataset_names[0], self.dataset_names[1]

        first_piles_n, second_piles_n = [], []
        for p in piles:
            first_piles_n.append(file_handle[first_name][p].shape[0])
            second_piles_n.append(file_handle[second_name][p].shape[0])

        self.n_first, self.n_second = np.sum(first_piles_n), np.sum(second_piles_n)

        logging.info(f"HDF5 {self.stage} pile statistics for {self.file}:")
        logging.info(
            f"{first_name} - events: {self.n_first}, min: {np.min(first_piles_n)}, max: {np.max(first_piles_n)}, "
            f"mean: {np.mean(first_piles_n):.3f}, std: {np.std(first_piles_n):.3f}"
        )
        logging.info(
            f"{second_name} - events: {self.n_second}, min: {np.min(second_piles_n)}, max: {np.max(second_piles_n)}, "
            f"mean: {np.mean(second_piles_n):.3f}, std: {np.std(second_piles_n):.3f}"
        )

    def _get_split_n_piles(
        self, split_n_piles: dict[str, list[int] | int] | DictConfig
    ) -> tuple[dict[str, list[int]], int]:

        check_types = []
        for k in split_n_piles.keys():
            check_types.append(type(split_n_piles[str(k)]))

        if len(set(check_types)) != 1:
            raise TypeError("All values in split_n_piles must be of the same type!")

        is_of_type = check_types[0]

        if is_of_type is list or is_of_type is ListConfig:
            return split_n_piles, sum([len(v) for v in split_n_piles.values()])  # type: ignore

        _split_n_piles, current_idx = {}, 0
        for k in split_n_piles.keys():
            _split_n_piles[k] = [i for i in range(current_idx, current_idx + split_n_piles[k])]  # type: ignore
            current_idx += split_n_piles[k]  # type: ignore

        total_split_n_piles = sum([len(v) for v in _split_n_piles.values()])
        return _split_n_piles, total_split_n_piles  # type: ignore

    def _read_hdf5_piles_data_to_memory(self) -> None:
        file_handle = h5py.File(self.file, "r")

        first_name, second_name = self.dataset_names[0], self.dataset_names[1]

        first_piles = list(file_handle[first_name].keys())
        second_piles = list(file_handle[second_name].keys())

        if set(first_piles) != set(second_piles):
            raise ValueError("Dataset piles mismatch!")

        first_data, second_data = [], []

        if self.split_n_piles is None:
            current_stage_piles, n_piles = first_piles, len(first_piles)
        else:
            piles_idx_dct, n_piles = self._get_split_n_piles(self.split_n_piles)

            if self.stage is None:
                raise ValueError("Stage must be defined if split_n_piles is defined!")

            current_stage_piles = [f"p{i}" for i in piles_idx_dct[self.stage]]

        if n_piles > len(first_piles):
            raise ValueError("Number of split_n_piles exceeds the number piles!")

        self._piles_statistics(file_handle, current_stage_piles)

        for p in tqdm(current_stage_piles, total=len(current_stage_piles), desc=f"Reading {self.stage} HDF5 piles"):
            first = file_handle[first_name][p][:, self.column_idx]
            second = file_handle[second_name][p][:, self.column_idx]

            if self.dataset_kwargs.get("shuffle", True):
                np.random.shuffle(first)
                np.random.shuffle(second)

            first_data.append(first)
            second_data.append(second)

        file_handle.close()

        first_data_array = np.concatenate(first_data, axis=0)
        second_data_array = np.concatenate(second_data, axis=0)

        dataset_function = self.get_dataset_function()

        X, y, w, y_aux = dataset_function(
            first_data_array,
            second_data_array,
            self.dataset_kwargs[f"{self.dataset_names[0]}_label"],
            self.dataset_kwargs[f"{self.dataset_names[1]}_label"],
            self.type_idx,
            self.weght_idx,
            self.rescale_column_values,
            False,
            self.imbalanced_sampler,
        )

        if self.scaler_type is not None:
            X = self._feature_scale(X)

        self.X, self.y = torch.from_numpy(X), torch.from_numpy(y)
        self.w, self.y_aux = torch.from_numpy(w), torch.from_numpy(y_aux)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx) -> IteratorReturnType:
        reports = self.make_report()

        X_i, y_i = self.X[idx], self.y[idx]
        w_i, y_aux_i = self.w[idx], self.y_aux[idx]

        return (X_i, y_i, w_i, y_aux_i), reports
