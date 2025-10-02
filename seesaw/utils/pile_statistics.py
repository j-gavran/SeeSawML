import glob
import os

import numpy as np

from seesaw.dataset_utils.dataloader_helpers import get_hdf5_shapes


def main(piles_path: str) -> None:
    hdf5_files = glob.glob(os.path.join(piles_path, "*.hdf5"))

    files_stats: dict[int, dict[str, tuple[int, ...]]] = {}

    for i, hdf5_file in enumerate(hdf5_files):
        files_stats[i] = {}

        shapes_dct = get_hdf5_shapes(hdf5_file)
        for key, shape in shapes_dct.items():
            files_stats[i][key] = shape

    file_stats_str = ""

    file_stats_str += f"Found {len(hdf5_files)} HDF5 piles in {piles_path}:\n"

    total_counts: dict[str, int] = {}
    lst_counts_dct: dict[str, list[int]] = {}
    for file_idx, stats in files_stats.items():
        file_stats_str += f"Pile {file_idx}:\n"
        for key, shape in stats.items():
            file_stats_str += f"  {key}: {shape}\n"
            if key not in total_counts:
                total_counts[key] = 0

            if key not in lst_counts_dct:
                lst_counts_dct[key] = []

            total_counts[key] += shape[0]
            lst_counts_dct[key].append(shape[0])

    file_stats_str += "Total counts across all piles:\n"
    for key, total in total_counts.items():
        file_stats_str += f"  {key}: {total}\n"

    file_stats_str += "Mean and std of counts across all piles:\n"
    for key, lst_counts in lst_counts_dct.items():
        mean = np.mean(lst_counts)
        std = np.std(lst_counts)
        file_stats_str += f"  {key}: {mean:.2f} +/- {std:.2f}\n"

    with open(os.path.join(piles_path, "piles_statistics.txt"), "w") as f:
        f.write(file_stats_str)


if __name__ == "__main__":
    piles_path = os.environ["ANALYSIS_ML_DATA_DIR"]

    main(piles_path)
