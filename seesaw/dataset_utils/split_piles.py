import copy
import json
import logging
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import h5py
import numpy as np

from seesaw.dataset_utils.dual_dataset import get_hdf5_metadata


def split_dataset_piles(
    file_path: str,
    split_file_dir: str,
    metadata: dict[str, Any],
    dataset_keys: list[str],
    first_dataset_values: list[str],
    second_dataset_values: list[str],
    compression: str = "lzf",
    compression_opts: int | None = None,
) -> None:
    handle = h5py.File(file_path, "r")

    for first_dataset_value, second_dataset_value in zip(first_dataset_values, second_dataset_values):
        first_key, second_key = first_dataset_value.split("/")[-1], second_dataset_value.split("/")[-1]

        if first_key != second_key:
            raise RuntimeError(f"Dataset pile names do not match: {first_dataset_value} != {second_dataset_value}")
        else:
            pile_str_idx = first_key

        split_file_path = os.path.join(split_file_dir, f"{pile_str_idx}.hdf5")

        if os.path.exists(split_file_path):
            logging.warning(f"Split file {split_file_path} already exists, overwriting it...")
            os.remove(split_file_path)

        with h5py.File(split_file_path, "w") as split_handle:
            for dataset_key in dataset_keys:
                split_handle.create_group(dataset_key)
                split_handle[dataset_key].create_dataset(
                    pile_str_idx,
                    data=handle[dataset_key][pile_str_idx],
                    compression=compression,
                    compression_opts=compression_opts,
                )

            metadata["piles"] = {
                dataset_keys[0]: [f"{dataset_keys[0]}/{pile_str_idx}"],
                dataset_keys[1]: [f"{dataset_keys[1]}/{pile_str_idx}"],
            }
            split_handle.create_dataset("metadata", data=json.dumps(metadata))

    handle.close()


def run_split_dataset_piles(
    file_path: str,
    split_file_dir: str,
    workers: int = 1,
    compression: str = "lzf",
    compression_opts: int | None = None,
) -> None:
    """Split piles inside one hdf5 file into separate files each containing one pile from the original file.

    Useful for splitting a large hdf5 file into smaller ones for easier access (e.g. on a cluster).

    Parameters
    ----------
    file_path : str
        Path to the hdf5 file containing the dataset with piles.
    split_file_dir : str
        Directory where the split files will be saved as new hdf5 files each containing one pile.
    workers : int, optional
        Number of workers to use for splitting the dataset, by default 1
    compression : str, optional
        Compression algorithm to use for the new hdf5 files, by default "lzf"
    compression_opts : int | None, optional
        Compression options for the new hdf5 files, by default None

    """
    if workers == -1:
        workers = multiprocessing.cpu_count()

    os.makedirs(split_file_dir, exist_ok=True)

    metadata = get_hdf5_metadata(file_path)
    piles_info = metadata["piles"]

    dataset_keys = list(piles_info.keys())
    if len(dataset_keys) != 2:
        raise ValueError(f"Expected 2 datasets in the metadata, but found {len(dataset_keys)}: {dataset_keys}!")

    first_dataset_values, second_dataset_values = piles_info[dataset_keys[0]], piles_info[dataset_keys[1]]
    if len(first_dataset_values) != len(second_dataset_values):
        raise ValueError("Expected equal number of datasets in the metadata!")

    n_jobs = len(first_dataset_values)
    jobs_split = np.array_split(np.arange(n_jobs), workers)

    with ProcessPoolExecutor(max_workers=workers) as executor:
        for job_indices in jobs_split:
            job_first_dataset = [first_dataset_values[i] for i in job_indices]
            job_second_dataset = [second_dataset_values[i] for i in job_indices]
            executor.submit(
                split_dataset_piles,
                file_path,
                split_file_dir,
                copy.deepcopy(metadata),
                dataset_keys,
                job_first_dataset,
                job_second_dataset,
                compression,
                compression_opts,
            )
