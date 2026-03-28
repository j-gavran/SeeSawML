import hashlib
import logging
import multiprocessing
import os
import shutil
import tempfile
import time

import numpy as np
import torch
from f9columnar.utils.hdf5_dataloader_helpers import DatasetColumn, column_selection_from_dict
from f9columnar.utils.helpers import load_json
from f9columnar.utils.loggers import get_progress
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


def bin_edges_from_centers(bin_centers: np.ndarray) -> np.ndarray:
    bin_width = bin_centers[1] - bin_centers[0]
    bin_edges = np.concatenate(([bin_centers[0] - bin_width / 2], bin_centers + bin_width / 2))
    return bin_edges


def to_cpu_numpy(*tensors: torch.Tensor) -> list[np.ndarray]:
    cpu_numpy_tensors = []
    for tensor in tensors:
        cpu_numpy_tensors.append(tensor.cpu().numpy())

    return cpu_numpy_tensors


def get_hash_key(dataset_conf: DictConfig, to_hash: bool = False, extra_str: str = "") -> str:
    parts = [
        os.environ.get("ANALYSIS_ML_DATA_DIR", ""),
        dataset_conf.get("name", ""),
        str(sorted(str(c) for c in dataset_conf.get("classes", []))),
        str(sorted(str(f) for f in dataset_conf.get("features", []))),
        extra_str,
    ]
    key = "|".join(parts)

    if to_hash:
        return hashlib.md5(key.encode()).hexdigest()

    return key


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

        if config.dataset_config.feature_scaling.get("save_path", None) is None:
            config.dataset_config.feature_scaling.save_path = os.path.join(
                os.environ["ANALYSIS_ML_RESULTS_DIR"], "scalers"
            )

        data_dir = os.environ["ANALYSIS_ML_DATA_DIR"]
        stager = TmpStager(input_dir=data_dir, tag=TmpStager.make_tag(data_dir))
        config.dataset_config.files = os.path.join(stager.input_dir, config.dataset_config.files)

    if verbose:
        logging.info(f"Saving mlflow logs in {config.experiment_config.save_dir}.")
        logging.info(f"Saving tracker metrics in {config.experiment_config.tracker_path}.")
        logging.info(f"Checkpointing models in {config.model_config.training_config.model_save_path}.")
        logging.info(f"Using hdf5 data from {config.dataset_config.files}.")
        logging.info(f"Using scalers from {config.dataset_config.feature_scaling.save_path}.")


def load_dataset_column(model_save_path: str, run_name: str, dataset: str) -> DatasetColumn:
    selection_path = os.path.join(model_save_path, f"{run_name}_selection.json")
    selection_dct = load_json(selection_path)

    selection = column_selection_from_dict(selection_dct)

    return selection[dataset]


def load_dataset_column_from_config(config: DictConfig, dataset: str) -> DatasetColumn:
    return load_dataset_column(
        config.model_config.training_config.model_save_path,
        config.model_config.load_checkpoint.split("_epoch")[0],
        dataset,
    )


def verify_num_workers(num_workers: int, stage_split_piles: dict[str, int | list[int]]) -> None:
    if num_workers == -1:
        num_workers = multiprocessing.cpu_count()

    for key, values in stage_split_piles.items():
        if isinstance(values, list):
            value = len(values)
        else:
            value = values

        if num_workers > value and value != 0:
            raise ValueError(
                f"Number of workers {num_workers} cannot be greater than the number of {key} samples {value}!"
            )


def add_type_fields_to_features(features: list[str], valid_type_values: dict[str, list[int]] | None) -> list[str]:
    """Auto-add type fields to features list if valid_type_values is configured.

    Parameters
    ----------
    features : list[str]
        List of feature names to potentially extend.
    valid_type_values : dict[str, list[int]] | None
        Mapping from object name (e.g., "jets") to valid type values.
        If None or empty, returns features unchanged.

    Returns
    -------
    list[str]
        Features list with type fields added if needed.
    """
    if not valid_type_values:
        return features

    prefix_map = {"jets": "jet", "electrons": "el", "muons": "mu", "taus": "tau"}

    added_fields = []
    for obj_name in valid_type_values:
        prefix = prefix_map.get(obj_name)
        if prefix:
            type_field = f"{prefix}_type"
            if type_field not in features:
                features.append(type_field)
                added_fields.append(type_field)

    if added_fields:
        logging.info(f"[green]Auto-added type fields for masking: {added_fields}.[/green]")

    return features


def _copy_with_retry(src: str, dst: str, retries: int = 3, delay: float = 5.0) -> None:
    for attempt in range(retries):
        try:
            if os.path.isdir(src):
                shutil.copytree(src, dst, dirs_exist_ok=True, copy_function=shutil.copy2)
            else:
                shutil.copy2(src, dst)

            return None

        except OSError as e:
            if attempt < retries - 1:
                logging.warning(f"Copy failed ({e}), retrying in {delay}s... (attempt {attempt + 1}/{retries})")
                time.sleep(delay)
            else:
                raise RuntimeError(f"Failed to copy {src} to {dst} after {retries} attempts: {e}") from e


class TmpStager:
    def __init__(self, input_dir: str, output_dir: str | None = None, tag: str | None = None) -> None:
        """Manages staging files to/from a local /tmp directory.

        When `ANALYSIS_ML_USE_TMP=1` is set, input files are staged to /tmp
        and output is written to /tmp then copied back on :meth:`finalize`.
        Otherwise the original directories are used as-is.

        Parameters
        ----------
        input_dir : str
            Directory to read input files from.
        output_dir : str, optional
            Directory to write output files to. If None, no output staging
            is performed (e.g. during training).
        tag : str, optional
            Deterministic suffix for tmp directory names. If None, random names
            are generated.
        """
        self.use_tmp = os.environ.get("ANALYSIS_ML_USE_TMP", "0") == "1"

        self.tag = tag
        self._final_output_dir: str | None = output_dir
        self.output_dir: str | None = None

        if self.use_tmp:
            self.input_dir = self._stage_input(input_dir)
            if output_dir is not None:
                self.output_dir = self._make_tmp_output_dir()
                logging.info(
                    f"Writing output to tmp dir: {self.output_dir}, will copy to {self._final_output_dir} on finalize."
                )
        else:
            self.input_dir = input_dir
            self.output_dir = output_dir

    @staticmethod
    def make_tag(s: str, length: int = 12) -> str:
        """Create a short, deterministic tag from a string using a hash."""
        return hashlib.sha256(s.encode()).hexdigest()[:length]

    def _make_dir(self, prefix: str) -> str:
        if self.tag is not None:
            d = os.path.join(tempfile.gettempdir(), f"{prefix}{self.tag}")
            os.makedirs(d, exist_ok=True)
            return d

        return tempfile.mkdtemp(prefix=prefix)

    def _stage_input(self, source_dir: str) -> str:
        tmp_dir = self._make_dir("seesawml_staging_")
        files = os.listdir(source_dir)

        if not files:
            raise RuntimeError(f"No files found in {source_dir}!")

        existing = set(os.listdir(tmp_dir))
        to_copy = [f for f in files if f not in existing]

        if not to_copy:
            logging.info(f"All {len(files)} files already staged in {tmp_dir}, skipping.")
            return tmp_dir

        logging.info(f"Staging {len(to_copy)} files from {source_dir} to {tmp_dir} ({len(existing)} already staged)...")

        with get_progress() as progress:
            task = progress.add_task("Staging", total=len(to_copy))
            for f in to_copy:
                src = os.path.join(source_dir, f)
                dst = os.path.join(tmp_dir, f)

                _copy_with_retry(src, dst)

                progress.update(task, advance=1)

        logging.info(f"Staging complete. {len(to_copy)} files copied to {tmp_dir}.")

        return tmp_dir

    def _make_tmp_output_dir(self) -> str:
        if self.tag is not None:
            tmp_dir = os.path.join(tempfile.gettempdir(), f"seesawml_output_{self.tag}")
            if os.path.isdir(tmp_dir):
                logging.info(f"Found existing tmp output dir: {tmp_dir}.")
                return tmp_dir

        tmp_dir = self._make_dir("seesawml_output_")

        logging.info(f"Created tmp output dir: {tmp_dir}")
        return tmp_dir

    def finalize(self, remove_output: bool = False) -> None:
        """Copy results from the tmp output directory back to the final destination."""
        if not self.use_tmp or self._final_output_dir is None or self.output_dir is None:
            return None

        os.makedirs(self._final_output_dir, exist_ok=True)
        files = os.listdir(self.output_dir)

        logging.info(f"Copying {len(files)} files from {self.output_dir} to {self._final_output_dir}...")

        with get_progress() as progress:
            task = progress.add_task("Copying", total=len(files))
            for f in files:
                src = os.path.join(self.output_dir, f)
                dst = os.path.join(self._final_output_dir, f)

                _copy_with_retry(src, dst)

                progress.update(task, advance=1)

        logging.info(f"Copy complete. {len(files)} files copied to {self._final_output_dir}.")

        if remove_output and self.use_tmp:
            logging.info("Removing tmp output dir...")
            shutil.rmtree(self.output_dir)
