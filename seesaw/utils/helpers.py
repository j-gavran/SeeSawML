import logging
import os

import numpy as np
import torch
from omegaconf import DictConfig, open_dict
from sklearn.model_selection import train_test_split


def get_splits(
    n_data: int,
    train_split: float,
    val_split: float | None,
    shuffle: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, list] | tuple[np.ndarray, list, list]:
    idx = np.arange(n_data)

    if train_split == 1.0:
        if shuffle:
            np.random.shuffle(idx)
        return idx, [], []

    remaining, train_idx = train_test_split(idx, test_size=train_split, shuffle=shuffle)

    if val_split is None:
        return train_idx, remaining, []
    else:
        test_idx, val_idx = train_test_split(idx[remaining], test_size=val_split, shuffle=shuffle)

    return train_idx, val_idx, test_idx


def get_log_binning(x_min: float, x_max: float, nbins: int) -> np.ndarray:
    return np.logspace(np.log(x_min), np.log(x_max), nbins, base=np.e)


def to_cpu_numpy(*tensors: torch.Tensor) -> list[np.ndarray]:
    cpu_numpy_tensors = []
    for tensor in tensors:
        cpu_numpy_tensors.append(tensor.cpu().numpy())

    return cpu_numpy_tensors


def setup_analysis_dirs(config: DictConfig, verbose: bool = True) -> None:
    with open_dict(config):
        if config.experiment_config.get("save_dir", None) is None:
            config.experiment_config.save_dir = os.path.join(os.environ["ANALYSIS_ML_LOGS_DIR"], "mlruns")

        if config.experiment_config.get("tracker_path", None) is None:
            config.experiment_config.tracker_path = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "metrics")

        if config.model_config.training_config.get("model_save_path", None) is None:
            config.model_config.training_config.model_save_path = os.path.join(
                os.environ["ANALYSIS_ML_MODELS_DIR"], "checkpoints"
            )

        if config.dataset_config.feature_scaling.scaler_config.get("save_path", None) is None:
            config.dataset_config.feature_scaling.scaler_config.save_path = os.path.join(
                os.environ["ANALYSIS_ML_RESULTS_DIR"], "scalers"
            )

        config.dataset_config.files = os.path.join(os.environ["ANALYSIS_ML_DATA_DIR"], config.dataset_config.files)

    if verbose:
        logging.info(f"Saving mlflow logs in {config.experiment_config.save_dir}.")
        logging.info(f"Saving tracker metrics in {config.experiment_config.tracker_path}.")
        logging.info(f"Checkpointing models in {config.model_config.training_config.model_save_path}.")
        logging.info(f"Using hdf5 data from {config.dataset_config.files}.")
        logging.info(f"Using scalers from {config.dataset_config.feature_scaling.scaler_config.save_path}.")


class InvalidConfigError(Exception):
    def __init__(self, message: str = "Invalid configuration!", errors: dict | None = None):
        super().__init__(message)
        self.errors = errors

    def __str__(self):
        base_message = super().__str__()

        if self.errors:
            detailed_errors = "\n".join(f"{key}: {value}" for key, value in self.errors.items())
            return f"{base_message}\nDetails:\n{detailed_errors}"

        return base_message
