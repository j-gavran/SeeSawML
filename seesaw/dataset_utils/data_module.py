import copy
from typing import Any, Iterator, Type

import lightning as L
import numpy as np
from torch import multiprocessing
from torch.utils.data import DataLoader, Sampler

from seesaw.dataset_utils.dual_dataset import (
    DualHdf5Dataset,
    DualHdf5IterableDataset,
    tensor_collate_fn,
    tensor_memory_collate_fn,
)


class SeesawHdf5DataModule(L.LightningDataModule):
    def __init__(
        self,
        name: str,
        files: str | list[str],
        batch_size: int,
        split_n_piles: dict[str, list[int] | int] | None,
        num_workers: int = 0,
        column_names: list[str] | None = None,
        column_names_rescale: dict[str, float] | None = None,
        categ_columns: list[str] | None = None,
        dataset_kwargs: dict[str, Any] | None = None,
        dataloader_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.name = name
        self.files = files
        self.batch_size = batch_size
        self.split_n_piles = split_n_piles
        self.num_workers = num_workers
        self.column_names = column_names
        self.column_names_rescale = column_names_rescale
        self.categ_columns = categ_columns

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

        if "batch_size" in self.dataloader_kwargs:
            raise ValueError("batch_size should not be provided in dataloader_kwargs.")

        self.iterable_dataset: Type[DualHdf5IterableDataset]

        self.train: DualHdf5IterableDataset | None = None
        self.val: DualHdf5IterableDataset | None = None
        self.test: DualHdf5IterableDataset | None = None

    def set_iterable_dataset(self, iterable_dataset: Type[DualHdf5IterableDataset]) -> None:
        """Call this method to set your iterable dataset class."""
        self.iterable_dataset = iterable_dataset

    def prepare_data(self) -> None:
        """Lightning internal method to skip."""
        return None

    def _get_dataset(self, stage: str, shuffle: bool = True) -> DualHdf5IterableDataset:
        if self.split_n_piles is None:
            pass
        elif stage == "train" and "train" not in self.split_n_piles:
            raise ValueError("Train split is not defined.")
        elif stage == "val" and "val" not in self.split_n_piles:
            raise ValueError("Validation split is not defined.")
        elif stage == "test" and "test" not in self.split_n_piles:
            raise ValueError("Test split is not defined.")
        else:
            pass

        self.dataset_kwargs["shuffle"] = shuffle

        return self.iterable_dataset(
            f"{self.name}_{stage}",
            files=self.files,
            num_workers=self.num_workers,
            batch_size=self.batch_size,
            split_n_piles=self.split_n_piles,
            stage=stage,
            column_names=self.column_names,
            column_names_rescale=self.column_names_rescale,
            categ_columns=self.categ_columns,
            dataset_kwargs=copy.deepcopy(self.dataset_kwargs),
        )

    def setup(self, stage: str | None = None) -> None:
        if stage == "fit" or stage is None:
            self.train = self._get_dataset("train", shuffle=True)
            self.val = self._get_dataset("val", shuffle=False)

        if stage == "test":
            self.test = self._get_dataset("test", shuffle=False)

    def teardown(self, stage: str | None = None) -> None:
        if stage == "fit" or stage is None:
            self.train, self.val = None, None

        if stage == "test":
            self.test = None

        self.stage = stage

    def _get_dataloader(self, dataset: DualHdf5IterableDataset) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=None,
            shuffle=None,
            collate_fn=tensor_collate_fn,  # type: ignore
            num_workers=self.num_workers,
            **self.dataloader_kwargs,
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


class BatchSampler(Sampler):
    def __init__(self, n_max: int, batch_size: int, shuffle: bool = True, drop_last: bool = False) -> None:
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

        if self.drop_last:
            self.n_max = n_max - (n_max % self.batch_size)
        else:
            self.n_max = n_max

        self.dataset_len = int(np.ceil(self.n_max / self.batch_size))
        self.run_idx = True

    def _make_idx_batches(self) -> None:
        if self.shuffle:
            idx = np.random.permutation(self.n_max)
        else:
            idx = np.arange(self.n_max)

        self.batch_idx = np.array_split(idx, self.dataset_len)

    def __len__(self) -> int:
        return self.dataset_len

    def __iter__(self) -> Iterator[list[np.ndarray]]:
        if self.run_idx:
            self.run_idx = False
            self._make_idx_batches()

        for idx in self.batch_idx:
            yield [idx]

        self.run_idx = True


class SeesawHdf5MemoryDataModule(L.LightningDataModule):
    def __init__(
        self,
        name: str,
        files: str,
        batch_size: int,
        split_n_piles: dict[str, list[int] | int] | None,
        num_workers: int = 0,
        column_names: list[str] | None = None,
        column_names_rescale: dict[str, float] | None = None,
        categ_columns: list[str] | None = None,
        dataset_kwargs: dict[str, Any] | None = None,
        dataloader_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()

        if type(files) is not str:
            raise TypeError(f"files should be a string, but got {type(files)}. Please provide a single file.")

        self.name = name
        self.file = files
        self.batch_size = batch_size
        self.split_n_piles = split_n_piles
        self.num_workers = num_workers
        self.column_names = column_names
        self.column_names_rescale = column_names_rescale
        self.categ_columns = categ_columns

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

        if "batch_size" in self.dataloader_kwargs:
            raise ValueError("batch_size should not be provided in dataloader_kwargs.")

        self.memory_dataset: Type[DualHdf5Dataset]

        self.memory_train: DualHdf5Dataset | None = None
        self.memory_val: DualHdf5Dataset | None = None
        self.memory_test: DualHdf5Dataset | None = None

    def set_memory_dataset(self, memory_dataset: Type[DualHdf5Dataset]) -> None:
        """Call this method to set your memory dataset class."""
        self.memory_dataset = memory_dataset

    def prepare_data(self) -> None:
        """Lightning internal method to skip."""
        return None

    def _get_dataset(self, stage: str) -> DualHdf5Dataset:
        if self.split_n_piles is None:
            pass
        elif stage == "train" and "train" not in self.split_n_piles:
            raise ValueError("Train split is not defined.")
        elif stage == "val" and "val" not in self.split_n_piles:
            raise ValueError("Validation split is not defined.")
        elif stage == "test" and "test" not in self.split_n_piles:
            raise ValueError("Test split is not defined.")
        else:
            pass

        return self.memory_dataset(
            f"{self.name}_{stage}",
            file=self.file,
            split_n_piles=self.split_n_piles,
            stage=stage,
            column_names=self.column_names,
            column_names_rescale=self.column_names_rescale,
            categ_columns=self.categ_columns,
            dataset_kwargs=self.dataset_kwargs,
        )

    def setup(self, stage: str | None = None) -> None:
        if stage == "fit" or stage is None:
            self.memory_train = self._get_dataset("train")
            self.memory_val = self._get_dataset("val")

        if stage == "test":
            self.memory_test = self._get_dataset("test")

    def teardown(self, stage: str | None = None) -> None:
        if stage == "fit" or stage is None:
            self.memory_train, self.memory_val = None, None

        if stage == "test":
            self.memory_test = None

        self.stage = stage

    def _get_dataloader(self, dataset: DualHdf5Dataset, shuffle: bool = True) -> DataLoader:
        drop_last = self.dataloader_kwargs.get("drop_last", False)

        batch_sampler = BatchSampler(len(dataset), self.batch_size, shuffle, drop_last)

        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            shuffle=None,
            collate_fn=tensor_memory_collate_fn,  # type: ignore
            num_workers=self.num_workers,
            drop_last=False,
            **self.dataloader_kwargs,
        )

    def train_dataloader(self) -> DataLoader:
        if self.memory_train is not None:
            return self._get_dataloader(self.memory_train, shuffle=True)
        else:
            raise ValueError("Train dataset is not defined.")

    def val_dataloader(self) -> DataLoader:
        if self.memory_val is not None:
            return self._get_dataloader(self.memory_val, shuffle=False)
        else:
            raise ValueError("Validation dataset is not defined.")

    def test_dataloader(self) -> DataLoader:
        if self.memory_test is not None:
            return self._get_dataloader(self.memory_test, shuffle=False)
        else:
            raise ValueError("Test dataset is not defined.")
