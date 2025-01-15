import copy
import logging
import os
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import omegaconf
import pandas as pd
import torch
from f9columnar.utils.loggers import setup_logger
from torch import multiprocessing
from torch.utils.data import DataLoader
from tqdm import tqdm

from seesaw.fakes.hdf5_dataloader import SeesawHdf5IterableDataset


class MinmaxBatchScaler(ABC):
    def __init__(self) -> None:
        self.mins: list
        self.maxs: list

    @abstractmethod
    def combine(self):
        pass

    def cleanup(self) -> None:
        self.mins, self.maxs = [], []

    @abstractmethod
    def add(self, X: Any) -> None:
        pass


class NpMinmaxBatchScaler(MinmaxBatchScaler):
    def __init__(self) -> None:
        super().__init__()
        self.mins: list[np.ndarray] = []
        self.maxs: list[np.ndarray] = []

    def combine(self) -> tuple[np.ndarray, np.ndarray]:
        min_array, max_array = np.array(self.mins), np.array(self.maxs)

        min_combined = np.min(min_array, axis=0)
        max_combined = np.max(max_array, axis=0)

        return min_combined, max_combined

    def add(self, X: np.ndarray) -> None:
        self.mins.append(np.min(X, axis=0))
        self.maxs.append(np.max(X, axis=0))


class TorchMinmaxBatchScaler(MinmaxBatchScaler):
    def __init__(self, device) -> None:
        super().__init__()
        self.device = device

        self.mins: list[torch.Tensor] = []
        self.maxs: list[torch.Tensor] = []

    def combine(self) -> tuple[torch.Tensor, torch.Tensor]:
        min_tensor, max_tensor = torch.stack(self.mins), torch.stack(self.maxs)

        min_tensor.to(self.device)
        max_tensor.to(self.device)

        min_combined = torch.min(min_tensor, dim=0).values
        max_combined = torch.max(max_tensor, dim=0).values

        return min_combined, max_combined

    def add(self, X: torch.Tensor) -> None:
        self.mins.append(torch.min(X, dim=0).values)
        self.maxs.append(torch.max(X, dim=0).values)


class StandardBatchScaler(ABC):
    def __init__(self) -> None:
        """https://math.stackexchange.com/questions/2971315/how-do-i-combine-standard-deviations-of-two-groups"""
        self.mus: list
        self.vars: list
        self.ns: list

    @abstractmethod
    def combine_sample_mean(self, mu, n):
        pass

    @abstractmethod
    def combine_sample_variance(self, mu, combined_mu, var, n):
        pass

    @abstractmethod
    def combine(self):
        pass

    def cleanup(self) -> None:
        self.mus, self.vars, self.ns = [], [], []

    @abstractmethod
    def add(self, X: Any) -> None:
        pass


class NpStandardBatchScaler(StandardBatchScaler):
    def __init__(self) -> None:
        super().__init__()
        self.mus: list[np.ndarray] = []
        self.vars: list[np.ndarray] = []
        self.ns: list[int] = []

    def combine_sample_mean(self, mu: np.ndarray, n: np.ndarray) -> np.ndarray:
        return np.sum(mu * n, axis=0) / np.sum(n)

    def combine_sample_variance(
        self, mu: np.ndarray, mu_combined: np.ndarray, var: np.ndarray, n: np.ndarray
    ) -> np.ndarray:
        mean_of_var = np.sum(var * n, axis=0) / np.sum(n)
        var_of_means = np.sum(n * (mu - mu_combined) ** 2, axis=0) / np.sum(n)
        return mean_of_var + var_of_means

    def combine(self) -> tuple[np.ndarray, np.ndarray]:
        var_array, mu_array, n_array = (
            np.array(self.vars),
            np.array(self.mus),
            np.array(self.ns).reshape(-1, 1),
        )

        mu_combined = self.combine_sample_mean(mu_array, n_array)
        var_combined = self.combine_sample_variance(mu_array, mu_combined, var_array, n_array)

        return mu_combined, var_combined

    def add(self, X: np.ndarray) -> None:
        self.mus.append(np.mean(X, axis=0))
        self.vars.append(np.var(X, axis=0))
        self.ns.append(X.shape[0])


class TorchStandardBatchScaler(StandardBatchScaler):
    def __init__(self, device) -> None:
        super().__init__()
        self.device = device

        self.mus: list[torch.Tensor] = []
        self.vars: list[torch.Tensor] = []
        self.ns: list[int] = []

    def combine_sample_mean(self, mu: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        return torch.sum(mu * n, dim=0) / torch.sum(n)

    def combine_sample_variance(
        self, mu: torch.Tensor, mu_combined: torch.Tensor, var: torch.Tensor, n: torch.Tensor
    ) -> torch.Tensor:
        mean_of_var = torch.sum(var * n, dim=0) / torch.sum(n)
        var_of_means = torch.sum(n * (mu - mu_combined) ** 2, dim=0) / torch.sum(n)
        return mean_of_var + var_of_means

    def combine(self) -> tuple[torch.Tensor, torch.Tensor]:
        var_tensor, mu_tensor, n_tensor = (
            torch.stack(self.vars),
            torch.stack(self.mus),
            torch.Tensor(self.ns).reshape(-1, 1),
        )

        var_tensor.to(self.device)
        mu_tensor.to(self.device)
        n_tensor.to(self.device)

        mu_combined = self.combine_sample_mean(mu_tensor, n_tensor)
        var_combined = self.combine_sample_variance(mu_tensor, mu_combined, var_tensor, n_tensor)

        return mu_combined, var_combined

    def add(self, X: torch.Tensor) -> None:
        self.mus.append(torch.mean(X, dim=0))
        self.vars.append(torch.var(X, dim=0, correction=0))
        self.ns.append(X.shape[0])


def X_collate_fn(batch: list[Any]) -> tuple[np.ndarray, dict[str, Any]]:
    return batch[0][0], batch[1]


def scale_seesaw_dataset(
    scale_type: str,
    ntuple_hdf5_file: str,
    column_names_rescale: dict[str, float] | None = None,
    pt_cut: dict[str, float] | None = None,
    num_workers: int = -1,
    **dl_kwargs: Any,
) -> tuple[MinmaxBatchScaler | StandardBatchScaler, dict[str, Any]]:
    if num_workers == -1:
        num_workers = multiprocessing.cpu_count()

    dataset_kwargs: dict[str, Any] = {
        "use_data": True,
        "use_mc": True,
        "use_loose": True,
        "use_tight": True,
        "data_label": 0,
        "mc_label": 1,
    }

    if pt_cut is not None:
        dataset_kwargs["pt_cut"] = pt_cut

    hdf5_dataset = SeesawHdf5IterableDataset(
        "seesawDataset",
        files=ntuple_hdf5_file,
        num_workers=num_workers,
        batch_size=np.inf,  # type: ignore
        column_names_rescale=column_names_rescale,
        dataset_kwargs=dataset_kwargs,
    )
    num_events = hdf5_dataset.shape[0]

    hdf5_dataloader: DataLoader = DataLoader(
        hdf5_dataset,
        batch_size=None,
        num_workers=num_workers,
        collate_fn=X_collate_fn,
        **dl_kwargs,
    )

    scaler: MinmaxBatchScaler | StandardBatchScaler

    if scale_type == "minmax":
        scaler = TorchMinmaxBatchScaler(device="cpu")
    elif scale_type == "standard":
        scaler = TorchStandardBatchScaler(device="cpu")
    else:
        raise ValueError(f"Invalid scale type: {scale_type}!")

    p_bar = tqdm(total=num_events, desc="Iterating", leave=False)
    total = 0
    for batch in hdf5_dataloader:
        X, reports = batch
        scaler.add(X)

        n = X.shape[0]
        total += n
        p_bar.update(n)

    p_bar.close()

    return scaler, reports


def get_seesaw_scalers(
    ntuple_hdf5_file: str,
    scale_type: str,
    column_names: list[str],
    ignore_columns: list[str] | None = None,
    save_path: str = "seesaw/fakes/data",
) -> tuple[np.ndarray, np.ndarray]:
    if scale_type not in ["minmax", "standard"]:
        raise ValueError(f"Invalid scale type: {scale_type}!")

    if ignore_columns is None:
        ignore_columns = []

    save_basename = os.path.basename(ntuple_hdf5_file).replace(".hdf5", "")

    scaler_csv_file = f"{save_path}/{save_basename}_{scale_type}_scaling.csv"

    if not os.path.exists(scaler_csv_file):
        raise FileNotFoundError(f"Scaler file {scaler_csv_file} does not exist! Run dataset_scaling.py first.")

    scaler_df = pd.read_csv(scaler_csv_file, index_col=0)

    min_values, max_values = [], []
    mu_values, std_values = [], []

    column_index = copy.deepcopy(list(scaler_df.index))
    for c in scaler_df.index:
        if c not in column_names or c in ignore_columns:
            column_index.remove(c)

    for c in column_index:
        values = scaler_df.loc[c]

        if scale_type == "minmax":
            min_value, max_value = values["min"], values["max"]
            min_values.append(min_value)
            max_values.append(max_value)
        else:
            mu_value, std_value = values["mu"], values["std"]
            mu_values.append(mu_value)
            std_values.append(std_value)

    if scale_type == "minmax":
        return np.array(min_values).astype(np.float32), np.array(max_values).astype(np.float32)
    else:
        return np.array(mu_values).astype(np.float32), np.array(std_values).astype(np.float32)


if __name__ == "__main__":
    setup_logger()

    save_path = "seesaw/fakes/data"

    config = dict(omegaconf.OmegaConf.load("seesaw/fakes/config/ml_config/dataset_config/seesaw_dataset.yaml"))
    ntuple_hdf5_file = config["files"]
    column_names_rescale = config["column_names_rescale"]
    pt_cut = config["dataset_kwargs"]["pt_cut"]

    save_basename = os.path.basename(ntuple_hdf5_file).replace(".hdf5", "")

    # scale dataset with minmax scaler

    logging.info("Scaling dataset with minmax scaler.")
    minmax_scaler, reports = scale_seesaw_dataset(
        "minmax",
        ntuple_hdf5_file,
        column_names_rescale=column_names_rescale,
        pt_cut=pt_cut,
    )

    column_names = reports["column_names"]

    min_values, max_values = minmax_scaler.combine()

    min_dct = {col: min_.item() for col, min_ in zip(column_names, min_values)}
    max_dct = {col: max_.item() for col, max_ in zip(column_names, max_values)}
    minmax_dct = {"min": min_dct, "max": max_dct}

    minmax_df = pd.DataFrame(minmax_dct)
    minmax_df.to_csv(f"{save_path}/{save_basename}_minmax_scaling.csv", index=True)

    minmax_scaler.cleanup()

    # scale dataset with standard scaler

    logging.info("Scaling dataset with standard scaler.")
    standard_scaler, reports = scale_seesaw_dataset(
        "standard",
        ntuple_hdf5_file,
        column_names_rescale=column_names_rescale,
    )

    column_names = reports["column_names"]

    mu_values, var_values = standard_scaler.combine()
    std_values = torch.sqrt(var_values)

    mu_dct = {col: mu.item() for col, mu in zip(column_names, mu_values)}
    std_dct = {col: std.item() for col, std in zip(column_names, std_values)}
    standard_dct = {"mu": mu_dct, "std": std_dct}

    standard_df = pd.DataFrame(standard_dct)
    standard_df.to_csv(f"{save_path}/{save_basename}_standard_scaling.csv", index=True)

    standard_scaler.cleanup()
