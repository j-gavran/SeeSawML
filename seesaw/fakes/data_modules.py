from typing import Any

import lightning as L
from joblib.externals.loky.backend.context import get_context
from torch import multiprocessing
from torch.utils.data import DataLoader

from seesaw.fakes.hdf5_dataloader import SeesawHdf5IterableDataset, tensor_collate_fn


class SeesawHdf5DataModule(L.LightningDataModule):
    def __init__(
        self,
        name: str,
        files: str | list[str],
        batch_size: int,
        split_n_piles: dict[str, list[int] | int],
        num_workers: int = 0,
        column_names: list[str] | None = None,
        column_names_rescale: dict[str, float] | None = None,
        categ_columns: dict[str, int] | None = None,
        dataset_kwargs: dict[str, Any] | None = None,
        dataloader_kwargs: dict[str, Any] | None = None,
        use_optuna: bool = False,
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
        self.use_optuna = use_optuna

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

        self.train: SeesawHdf5IterableDataset | None = None
        self.val: SeesawHdf5IterableDataset | None = None
        self.test: SeesawHdf5IterableDataset | None = None

    def prepare_data(self) -> None:
        """Lightning internal method to skip."""
        return None

    def _get_dataset(self, stage: str) -> SeesawHdf5IterableDataset:
        if stage == "train" and "train" not in self.split_n_piles:
            raise ValueError("Train split is not defined.")

        if stage == "val" and "val" not in self.split_n_piles:
            raise ValueError("Validation split is not defined.")

        if stage == "test" and "test" not in self.split_n_piles:
            raise ValueError("Test split is not defined.")

        return SeesawHdf5IterableDataset(
            f"{self.name}_{stage}",
            files=self.files,
            num_workers=self.num_workers,
            batch_size=self.batch_size,
            split_n_piles=self.split_n_piles,
            stage=stage,
            column_names=self.column_names,
            column_names_rescale=self.column_names_rescale,
            categ_columns=self.categ_columns,
            dataset_kwargs=self.dataset_kwargs,
        )

    def setup(self, stage: str | None = None) -> None:
        if stage == "fit" or stage is None:
            self.train = self._get_dataset("train")
            self.val = self._get_dataset("val")

        if stage == "test":
            self.test = self._get_dataset("test")

    def teardown(self, stage: str | None = None) -> None:
        if stage == "fit" or stage is None:
            self.train, self.val = None, None

        if stage == "test":
            self.test = None

        self.stage = stage

    def _get_dataloader(self, dataset: SeesawHdf5IterableDataset) -> DataLoader:
        dl: DataLoader = DataLoader(
            dataset,
            batch_size=None,
            shuffle=None,
            collate_fn=tensor_collate_fn,
            num_workers=self.num_workers,
            **self.dataloader_kwargs,
        )

        if self.use_optuna:
            dl.multiprocessing_context = get_context("loky")

        return dl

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
