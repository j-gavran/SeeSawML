import argparse
import glob
import os
import re

import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
from f9columnar.analysis.dataset_builder import PilePhysicsDataset
from f9columnar.utils.pile_helpers import get_pile_metadata, get_pile_shapes
from matplotlib.backends.backend_pdf import PdfPages
from omegaconf import DictConfig

from seesawml.commands import Command
from seesawml.utils.logging.columns import get_batch_progress
from seesawml.utils.logging import logger

hep.style.use(hep.style.ATLAS)


def get_detailed_statistics(
    piles_path: str,
    num_workers: int,
) -> dict[str, dict[str, int]]:
    piles_path_wildcard = os.path.join(piles_path, "*")

    metadata = get_pile_metadata(piles_path_wildcard, resolve_path=True)
    labels = metadata.get("labels", None)
    if labels is None:
        raise RuntimeError(f"No `labels` block in HDF5 metadata under {piles_path!r}.")

    logger.opt(colors=True).info("<green>Initializing dataloaders...</green>")
    ds = PilePhysicsDataset(
        name="hdf5_statistics",
        hdf5_files=piles_path_wildcard,
        column_names=["y"],
    )
    ds.setup_dataloader(num_workers=num_workers)
    ds.init_dataloader()

    progress = get_batch_progress()
    progress.start()
    bar = progress.add_task("Processing batches", total=None)

    detail_stats_dct: dict[str, dict[int, int]] = {}
    total_events = 0

    if ds.dataloader is None:
        raise RuntimeError("Dataloader is not initialized.")

    for batch in ds.dataloader:
        ds_batch, reports = batch

        p_name = os.path.basename(reports["file"]).split(".")[0]
        events_columns, _, _ = ds_batch["events"]
        y = events_columns["y"].numpy()
        un_y = np.unique(y, return_counts=True)

        if p_name not in detail_stats_dct:
            detail_stats_dct[p_name] = {}

        for k, v in zip(un_y[0], un_y[1]):
            k = int(k)
            if k not in detail_stats_dct[p_name]:
                detail_stats_dct[p_name][k] = 0

            detail_stats_dct[p_name][k] += int(v)

        total_events += int(y.shape[0])

        progress.update(bar, advance=1)

    progress.stop()
    logger.info(f"Processed a total of {total_events} events.")

    inv_labels = {v: k for k, v in labels.items()}

    labels_detailed_stats_dct: dict[str, dict[str, int]] = {}
    for p_name, stats in detail_stats_dct.items():
        labels_detailed_stats_dct[p_name] = {}
        for k, v in stats.items():
            label_name = inv_labels[k]
            labels_detailed_stats_dct[p_name][label_name] = v

    return labels_detailed_stats_dct


def _plot_pile_size_hist(files_stats: dict[int, dict[str, tuple[int, ...]]], out_path: str) -> None:
    """Histogram of per-pile event/particle counts, one PDF page per dataset key."""
    keys = sorted({k for v in files_stats.values() for k in v})
    sorted_piles = sorted(files_stats)

    with PdfPages(out_path) as pdf:
        for key in keys:
            vals = np.array([files_stats[p].get(key, (0,))[0] for p in sorted_piles])

            fig, ax = plt.subplots(figsize=(7, 5))
            ax.hist(vals, bins=50, color="steelblue", edgecolor="black", alpha=0.8)
            ax.set_xlabel(f"# {key} per pile")
            ax.set_ylabel("# piles")

            mean, std = float(vals.mean()), float(vals.std())
            ax.axvline(mean, color="firebrick", linestyle="--", lw=1.2, label=f"mean = {mean:.0f}")
            cv = (std / mean) if mean > 0 else 0.0
            ax.set_title(
                f"Per-pile size distribution: {key}\nmean={mean:.0f}  std={std:.0f}  CV={cv:.1%}",
                fontsize=14,
            )
            ax.legend(loc="upper right")
            ax.grid(alpha=0.3)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


def _plot_pile_size_vs_index(files_stats: dict[int, dict[str, tuple[int, ...]]], out_path: str) -> None:
    """Per-pile counts vs pile index (uniformity / drift check)."""
    keys = sorted({k for v in files_stats.values() for k in v})
    piles = np.array(sorted(files_stats))

    fig, ax = plt.subplots(figsize=(11, 4.5))
    for key in keys:
        vals = np.array([files_stats[p].get(key, (0,))[0] for p in piles])
        ax.plot(piles, vals, lw=0.9, alpha=0.8, label=key)

    ax.set_xlabel("pile index")
    ax.set_ylabel("count")
    ax.set_title("Per-pile counts vs pile index", fontsize=14)
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_class_heatmap(detailed_stats_dct: dict[str, dict[str, int]], out_path: str) -> None:
    """Heatmap of per-pile per-class event counts."""
    classes = sorted({c for v in detailed_stats_dct.values() for c in v})
    pile_keys = sorted(detailed_stats_dct, key=lambda k: int(re.search(r"\d+", k).group()))  # type: ignore[union-attr]

    matrix = np.zeros((len(classes), len(pile_keys)), dtype=np.float64)
    for j, p in enumerate(pile_keys):
        for i, c in enumerate(classes):
            matrix[i, j] = detailed_stats_dct[p].get(c, 0)

    fig, ax = plt.subplots(figsize=(13, 0.45 * len(classes) + 2.5))
    im = ax.imshow(matrix, aspect="auto", cmap="viridis")
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes)
    ax.set_xlabel("pile index")
    ax.set_title("Per-pile per-class event counts", fontsize=14)
    fig.colorbar(im, ax=ax, label="events / pile")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_class_fraction_box(detailed_stats_dct: dict[str, dict[str, int]], out_path: str) -> None:
    """Per-class fraction distribution across piles, with overall fraction overlay."""
    classes = sorted({c for v in detailed_stats_dct.values() for c in v})
    pile_keys = list(detailed_stats_dct)

    fractions: dict[str, list[float]] = {c: [] for c in classes}
    for p in pile_keys:
        total = sum(detailed_stats_dct[p].values())
        if total == 0:
            continue

        for c in classes:
            fractions[c].append(detailed_stats_dct[p].get(c, 0) / total)

    overall_total = sum(sum(detailed_stats_dct[p].values()) for p in pile_keys)
    overall_fraction = {c: sum(detailed_stats_dct[p].get(c, 0) for p in pile_keys) / overall_total for c in classes}

    fig, ax = plt.subplots(figsize=(11, 5))
    data = [fractions[c] for c in classes]
    bp = ax.boxplot(
        data,
        tick_labels=classes,
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "black"},
    )
    for patch in bp["boxes"]:
        patch.set_facecolor("steelblue")
        patch.set_alpha(0.7)

    overall_y = [overall_fraction[c] for c in classes]
    ax.plot(range(1, len(classes) + 1), overall_y, "ro", label="overall fraction")

    ax.set_ylabel("class fraction per pile")
    ax.set_title("Per-class fraction distribution across piles", fontsize=14)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_get_stats(piles_path: str, detail: bool, num_workers: int) -> None:
    """Compute statistics of HDF5 piles in the given directory and save to a text file.

    Parameters
    ----------
    piles_path
        Path to the directory containing HDF5 piles for a single source.
    detail
        Whether to include detailed per-class counts for each pile.
    num_workers
        Number of workers for HDF5 data loading.
    """
    hdf5_files = glob.glob(os.path.join(piles_path, "*.hdf5"))
    if not hdf5_files:
        raise FileNotFoundError(f"No HDF5 piles found under {piles_path!r}.")

    if detail:
        detailed_stats_dct = get_detailed_statistics(piles_path, num_workers=num_workers)

    files_stats: dict[int, dict[str, tuple[int, ...]]] = {}

    for hdf5_file in hdf5_files:
        match = re.search(r"\d+", os.path.basename(hdf5_file))
        if match:
            p_number = int(match.group())
        else:
            raise ValueError(f"Could not extract pile number from filename: {hdf5_file}")

        files_stats[p_number] = {}
        shapes_dct = get_pile_shapes(hdf5_file)
        for key, shape in shapes_dct.items():
            files_stats[p_number][key] = shape

    files_stats = dict(sorted(files_stats.items()))

    file_stats_str = f"Found {len(hdf5_files)} HDF5 piles in {piles_path}:\n"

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

        if detail:
            file_stats_str += "  Detailed statistics:\n"
            detail_stats = detailed_stats_dct[f"p{file_idx}"]
            for label_name, count in detail_stats.items():
                file_stats_str += f"    {label_name}: {count}\n"

    file_stats_str += "Total counts across all piles:\n"
    for key, total in total_counts.items():
        file_stats_str += f"  {key}: {total}\n"

    file_stats_str += "Mean and std of counts across all piles:\n"
    for key, lst_counts in lst_counts_dct.items():
        mean = np.mean(lst_counts)
        std = np.std(lst_counts)
        file_stats_str += f"  {key}: {mean:.2f} +/- {std:.2f}\n"

    out_path = os.path.join(piles_path, "piles_statistics.txt")
    with open(out_path, "w") as f:
        f.write(file_stats_str)

    logger.info(f"Wrote statistics to {out_path}.")

    plots_dir = os.path.join(piles_path, "piles_plots")
    os.makedirs(plots_dir, exist_ok=True)

    _plot_pile_size_hist(files_stats, os.path.join(plots_dir, "pile_size_hist.pdf"))
    _plot_pile_size_vs_index(files_stats, os.path.join(plots_dir, "pile_size_vs_index.pdf"))

    if detail:
        _plot_class_heatmap(detailed_stats_dct, os.path.join(plots_dir, "class_counts_per_pile.pdf"))
        _plot_class_fraction_box(detailed_stats_dct, os.path.join(plots_dir, "class_fraction_box.pdf"))

    logger.info(f"Wrote plots to {plots_dir}/.")


def _hdf5_statistics_add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-p",
        "--piles-path",
        type=str,
        default=None,
        help="Path to the directory containing HDF5 piles for a single source. "
        "Defaults to $ANALYSIS_ML_DATA_DIR if unset.",
    )
    parser.add_argument(
        "-d",
        "--detail",
        action="store_true",
        help="Include detailed per-class counts for each pile.",
    )
    parser.add_argument(
        "-w",
        "--num-workers",
        type=int,
        default=0,
        help="Number of workers for HDF5 data loading (-1 = all cores).",
    )


def _hdf5_statistics_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    piles_path = args.piles_path or os.environ.get("ANALYSIS_ML_DATA_DIR")
    if not piles_path:
        raise RuntimeError("hdf5-statistics: --piles-path is required when ANALYSIS_ML_DATA_DIR is not set.")

    run_get_stats(
        piles_path=piles_path,
        detail=args.detail,
        num_workers=args.num_workers,
    )


hdf5_statistics = Command(
    name="hdf5-statistics",
    help="Compute pile-level shape statistics for one HDF5 source directory.\n",
    add_args=_hdf5_statistics_add_args,
    run=_hdf5_statistics_run,
)
