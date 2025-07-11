import copy
import logging
import os
from typing import Any

import lightning as L
import numpy as np
import torch
from f9columnar.utils.helpers import dump_pickle, load_pickle
from torch import multiprocessing
from torch.utils.data import DataLoader, Dataset, Sampler

from seesaw.dataset_utils.hdf5_ml_dataloader import WeightedBatchType
from seesaw.dataset_utils.scalers import NumericalFeatureScaler
from seesaw.utils.helpers import get_splits

IteratorReturnType = tuple[
    tuple[
        torch.Tensor,  # feature matrix X
        torch.Tensor,  # labels y
        torch.Tensor,  # weights w
        torch.Tensor,  # auxiliary labels y_aux
    ],
    dict[str, Any],  # reports dictionary
]


def handle_fakes_dataset(
    data: np.ndarray | None,
    mc: np.ndarray | None,
    use_data: bool,
    use_mc: bool,
    use_loose: bool,
    use_tight: bool,
    data_label: int,
    mc_label: int,
    type_idx: int,
    weight_idx: int,
    rescale_column_values: np.ndarray | None = None,
    tight_label: int = 0,
    loose_label: int = 2,
    shuffle: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # handle data and mc combinations
    if use_data and use_mc:
        if data is None or mc is None:
            raise RuntimeError("Data or MC is None!")

        data, mc = data.astype(np.float32), mc.astype(np.float32)

        X = np.concatenate([data, mc], axis=0)
        y_data, y_mc = np.full(len(data), data_label, dtype=np.float32), np.full(len(mc), mc_label, dtype=np.float32)
        y = np.concatenate([y_data, y_mc], axis=0)

    elif use_data and not use_mc:
        if data is None:
            raise RuntimeError("Data is None!")

        data = data.astype(np.float32)

        X = data
        y = np.full(len(data), data_label, dtype=np.float32)

    elif not use_data and use_mc:
        if mc is None:
            raise RuntimeError("MC is None!")

        mc = mc.astype(np.float32)

        X = mc
        y = np.full(len(mc), mc_label, dtype=np.float32)

    else:
        raise ValueError("Need one or both of data or mc!")

    # rescale all column values by user defined float values
    if rescale_column_values is not None:
        X = X * rescale_column_values.astype(np.float32)

    # handle loose and tight combinations
    if use_loose and use_tight:
        y_lt = X[:, type_idx]
        y_lt[y_lt == tight_label] = 1  # tight
        y_lt[y_lt == loose_label] = 0  # loose

    elif use_loose and not use_tight:
        loose_idx = np.where(X[:, type_idx] == loose_label)[0]
        X = X[loose_idx]
        y = y[loose_idx]
        y_lt = np.zeros(len(loose_idx), dtype=np.float32)

    elif not use_loose and use_tight:
        tight_idx = np.where(X[:, type_idx] == tight_label)[0]
        X = X[tight_idx]
        y = y[tight_idx]
        y_lt = np.ones(len(tight_idx), dtype=np.float32)

    else:
        raise ValueError("Need one or both of loose or tight!")

    # get weights
    w = X[:, weight_idx]

    # remove weight and type columns
    X = np.delete(X, [weight_idx, type_idx], axis=1)

    # shuffle
    if shuffle:
        shuffle_idx = np.random.permutation(len(y))
        X, y = X[shuffle_idx], y[shuffle_idx]
        w, y_lt = w[shuffle_idx], y_lt[shuffle_idx]

    return X, y, w, y_lt


class ToyWeightsDataset(Dataset):
    def __init__(
        self,
        data_file: str,
        mc_file: str,
        batch_size: int,
        dataset_kwargs: dict[str, Any],
        stage: str,
        scaler_save_path: str | None = None,
    ) -> None:
        self.data_file, self.mc_file = data_file, mc_file
        self.batch_size = batch_size
        self.scaler_save_path = scaler_save_path

        self.train_split, self.val_split = dataset_kwargs["train_split"], dataset_kwargs["val_split"]
        self.stage = stage

        self.use_data, self.use_mc = dataset_kwargs["use_data"], dataset_kwargs["use_mc"]
        self.use_loose, self.use_tight = dataset_kwargs["use_loose"], dataset_kwargs["use_tight"]
        self.data_label, self.mc_label = dataset_kwargs["data_label"], dataset_kwargs["mc_label"]

        # TODO: do not do scaling on the fly, save the scaler and load it instead
        self.scaler_type = dataset_kwargs.get("scaler_type", None)

        self.weight_idx, self.type_idx = 1, 2

        self.rescale_column_values = np.array([1.0])
        self.column_names = ["el_pt"]

        os.makedirs("cache", exist_ok=True)

        self.X: np.ndarray
        self.y: np.ndarray
        self.w: np.ndarray
        self.y_lt: np.ndarray

        self._setup()

    def _split_idx(self, X, splits_save_file: str):
        train_idx, val_idx, test_idx = get_splits(len(X), self.train_split, self.val_split, shuffle=False)
        pickle_dct = {
            "train": train_idx,
            "val": val_idx,
            "test": test_idx,
            "split_fractions": {"train": self.train_split, "val": self.val_split},
        }
        dump_pickle(splits_save_file, pickle_dct)

        return train_idx, val_idx, test_idx

    def _get_split_idx(self, X: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        splits_save_file = os.path.join("cache", f"toy_{name}_splits.p")

        if os.path.exists(splits_save_file):
            splits = load_pickle(splits_save_file)
            split_fractions = splits["split_fractions"]

            if split_fractions["train"] != self.train_split or split_fractions["val"] != self.val_split:
                return self._split_idx(X, splits_save_file)

            train_splits, val_splits, test_splits = splits["train"], splits["val"], splits["test"]

            if len(X) == len(train_splits) + len(val_splits) + len(test_splits):
                logging.info(f"Loaded {name} splits from cache.")
                return train_splits, val_splits, test_splits
            else:
                return self._split_idx(X, splits_save_file)
        else:
            return self._split_idx(X, splits_save_file)

    def _setup(self) -> None:
        if self.use_data and self.use_mc:
            data, mc = np.load(self.data_file).astype(np.float32), np.load(self.mc_file).astype(np.float32)
        elif self.use_data and not self.use_mc:
            data = np.load(self.data_file).astype(np.float32)
            mc = None
        elif not self.use_data and self.use_mc:
            data = None
            mc = np.load(self.mc_file).astype(np.float32)
        else:
            raise ValueError("Need one or both of data or mc!")

        if self.use_data:
            if self.stage != "norm":
                train_data_idx, val_data_idx, test_data_idx = self._get_split_idx(data, "data")

            if self.stage == "train":
                data = data[train_data_idx]
            elif self.stage == "val":
                data = data[val_data_idx]
            elif self.stage == "test":
                data = data[test_data_idx]
            elif self.stage == "norm":
                pass
            else:
                raise ValueError("Invalid stage!")

        if self.use_mc:
            if self.stage != "norm":
                train_mc_idx, val_mc_idx, test_mc_idx = self._get_split_idx(mc, "mc")

            if self.stage == "train":
                mc = mc[train_mc_idx]
            elif self.stage == "val":
                mc = mc[val_mc_idx]
            elif self.stage == "test":
                mc = mc[test_mc_idx]
            elif self.stage == "norm":
                pass
            else:
                raise ValueError("Invalid stage!")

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
            tight_label=1,
            loose_label=0,
        )

        if self.scaler_type is not None:
            # TODO: add scaler kwargs if needed
            feature_scaler = NumericalFeatureScaler(scaler_type=self.scaler_type)
            self.X = feature_scaler.fit_transform(self.X)

    def _make_report(self) -> dict[str, Any]:
        return {
            "data_file": self.data_file,
            "mc_file": self.mc_file,
            "batch_size": self.batch_size,
            "column_names": self.column_names,
            "use_data": self.use_data,
            "use_mc": self.use_mc,
            "use_loose": self.use_loose,
            "use_tight": self.use_tight,
            "data_label": self.data_label,
            "mc_label": self.mc_label,
            "scaler_type": self.scaler_type,
        }

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx) -> IteratorReturnType:
        reports = self._make_report()

        X_t, y_t = torch.Tensor(self.X[idx]), torch.Tensor(self.y[idx])
        w_t, y_lt_t = torch.Tensor(self.w[idx]), torch.Tensor(self.y_lt[idx])

        return (X_t, y_t, w_t, y_lt_t), reports


class BatchSampler(Sampler):
    def __init__(self, n_max: int, batch_size: int, shuffle: bool = True, drop_last: bool = False) -> None:
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

        if self.drop_last:
            self.n_max = n_max - (n_max % self.batch_size)
        else:
            self.n_max = n_max

        self._make_idx_batches()

    def _make_idx_batches(self):
        if self.shuffle:
            idx = np.random.permutation(self.n_max)
        else:
            idx = np.arange(self.n_max)

        self.batch_idx = np.array_split(idx, np.ceil(self.n_max / self.batch_size))

    def __iter__(self):
        for idx in self.batch_idx:
            try:
                yield [idx]
            except StopIteration:
                self._make_idx_batches()
                raise StopIteration

    def __len__(self):
        return len(self.batch_size)


def tensor_collate_fn(batch) -> WeightedBatchType:
    X, y, w, y_lt = batch[0][0]
    reports = batch[0][1]

    return X, y, w, y_lt, reports


class ToyNpDataModule(L.LightningDataModule):
    def __init__(
        self,
        name: str,
        data_file: str,
        mc_file: str,
        num_workers: int = 0,
        dataset_kwargs: dict[str, Any] | None = None,
        dataloader_kwargs: dict[str, Any] | None = None,
        scaler_save_path: str | None = None,
    ) -> None:
        super().__init__()
        self.name = name
        self.data_file, self.mc_file = data_file, mc_file
        self.num_workers = num_workers
        self.scaler_save_path = scaler_save_path

        if dataset_kwargs is None:
            self.dataset_kwargs = {}
        else:
            self.dataset_kwargs = dataset_kwargs

        if dataloader_kwargs is None:
            self.dataloader_kwargs = {}
        else:
            self.dataloader_kwargs = dataloader_kwargs

        if self.num_workers == -1:
            self.num_workers = multiprocessing.cpu_count()

    def prepare_data(self) -> None:
        """Lightning internal method to skip."""
        return None

    def _get_dataset(self, stage: str):
        return ToyWeightsDataset(
            data_file=self.data_file,
            mc_file=self.mc_file,
            batch_size=self.dataloader_kwargs["batch_size"],
            dataset_kwargs=self.dataset_kwargs,
            stage=stage,
            scaler_save_path=self.scaler_save_path,
        )

    def setup(self, stage: str | None = None) -> None:
        if stage == "fit" or stage is None:
            self.train = self._get_dataset("train")
            self.val = self._get_dataset("val")

        if stage == "test":
            self.test = self._get_dataset("test")

        if stage == "norm":
            logging.info("Normalizing data only!")
            self._get_dataset("norm")

    def teardown(self, stage: str | None = None) -> None:
        if stage == "fit" or stage is None:
            self.train, self.val = None, None

        if stage == "test":
            self.test = None

        self.stage = stage

    def _get_dataloader(self, dataset: ToyWeightsDataset) -> DataLoader:
        dataloader_kwargs = copy.deepcopy(dict(self.dataloader_kwargs))
        shuffle = dataloader_kwargs.pop("shuffle", True)
        drop_last = dataloader_kwargs.pop("drop_last", False)

        bs = BatchSampler(len(dataset), dataloader_kwargs["batch_size"], shuffle, drop_last)

        dataloader_kwargs.pop("batch_size")
        dataloader_kwargs.pop("num_workers", None)

        return DataLoader(
            dataset,
            shuffle=None,
            num_workers=self.num_workers,
            batch_sampler=bs,
            collate_fn=tensor_collate_fn,
            **dataloader_kwargs,
        )

    def train_dataloader(self) -> DataLoader:
        if self.train is not None:
            return self._get_dataloader(self.train)
        else:
            raise ValueError("Train dataset is not defined.")

    def val_dataloader(self) -> DataLoader:
        if self.val is not None:
            return self._get_dataloader(self.val)
        else:
            raise ValueError("Validation dataset is not defined.")

    def test_dataloader(self) -> DataLoader:
        if self.test is not None:
            return self._get_dataloader(self.test)
        else:
            raise ValueError("Test dataset is not defined.")
