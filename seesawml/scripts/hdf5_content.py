import argparse
import glob
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import h5py
import hdf5plugin  # noqa: F401
import hist
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
from f9columnar.utils.loggers import get_progress
from matplotlib.backends.backend_pdf import PdfPages
from omegaconf import DictConfig

from seesawml.commands import Command
from seesawml.utils.logging import logger

hep.style.use(hep.style.ATLAS)

# fields stored alongside physics columns that aren't useful to histogram
_SKIP_FIELDS: set[str] = {"valid"}


def _discover_columns(pile_file: str) -> dict[str, list[str]]:
    """Return `{modality: [column, ...]}` for every structured dataset in a pile."""
    layout: dict[str, list[str]] = {}
    with h5py.File(pile_file, "r") as f:
        for key in f.keys():
            ds = f[key]
            names = getattr(ds.dtype, "names", None)
            if names is None or key == "metadata":
                continue

            cols = [n for n in names if n not in _SKIP_FIELDS]
            if cols:
                layout[key] = cols

    return layout


def _is_padded(f: h5py.File, modality: str) -> bool:
    """Padding mode = no `<modality>_culens` sibling dataset.

    The PileWriterProcessor emits a per-modality cumulative-lengths dataset
    (`<modality>_culens`) only in varlen mode. When absent, the modality is
    stored as `(n_events, max_length, ...)` padded slots and we mask via the
    `valid` boolean field that the writer also stores.
    """
    return f"{modality}_culens" not in f


def _read_column(ds: h5py.Dataset, col: str, padded: bool) -> np.ndarray:
    """Read one struct field as a flat 1D array, dropping padded slots when needed."""
    column = np.asarray(ds[col])

    if padded and "valid" in ds.dtype.names:
        valid = np.asarray(ds["valid"]).astype(bool)
        column = column[valid]
    else:
        column = column.reshape(-1)

    if np.issubdtype(column.dtype, np.floating):
        column = column[np.isfinite(column)]

    return column


def _scan_one_pile(pile_file: str, layout: dict[str, list[str]]) -> dict[str, dict[str, tuple[float, float]]]:
    """Per-pile worker: compute (min, max) for every (modality, col) in `pile_file`.

    Module-level so it pickles into ProcessPoolExecutor workers.
    """
    out: dict[str, dict[str, tuple[float, float]]] = {modality: {} for modality in layout}

    with h5py.File(pile_file, "r") as f:
        for modality, cols in layout.items():
            if modality not in f:
                continue

            ds = f[modality]
            padded = _is_padded(f, modality)

            for col in cols:
                column = _read_column(ds, col, padded)
                if column.size == 0:
                    out[modality][col] = (np.inf, -np.inf)
                    continue

                out[modality][col] = (float(column.min()), float(column.max()))

    return out


def _scan_ranges(
    pile_files: list[str],
    layout: dict[str, list[str]],
    num_workers: int,
) -> dict[str, dict[str, tuple[float, float]]]:
    """Pass 1 in parallel over piles: workers return per-pile (min, max); reduce here."""
    ranges: dict[str, dict[str, tuple[float, float]]] = {
        modality: {col: (np.inf, -np.inf) for col in cols} for modality, cols in layout.items()
    }

    progress = get_progress(transient=True)
    progress.start()
    bar = progress.add_task("Scanning ranges", total=len(pile_files))

    with ProcessPoolExecutor(max_workers=num_workers) as pool:
        futures = [pool.submit(_scan_one_pile, pf, layout) for pf in pile_files]
        for fut in as_completed(futures):
            partial = fut.result()
            for modality, col_dct in partial.items():
                for col, (lo, hi) in col_dct.items():
                    cur_min, cur_max = ranges[modality][col]
                    ranges[modality][col] = (min(cur_min, lo), max(cur_max, hi))

            progress.update(bar, advance=1)

    progress.stop()

    return ranges


def _build_hists(
    layout: dict[str, list[str]],
    ranges: dict[str, dict[str, tuple[float, float]]],
    nbins: int,
) -> dict[str, dict[str, hist.Hist]]:
    """Build one histogram per (modality, column) using the scanned ranges."""
    hs: dict[str, dict[str, hist.Hist]] = {}
    for modality, cols in layout.items():
        hs[modality] = {}
        for col in cols:
            lo, hi = ranges[modality][col]
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                # constant / empty column: tiny range around the value so the hist still
                # fills and shows a single-bin spike
                center = lo if np.isfinite(lo) else 0.0
                lo, hi = center - 0.5, center + 0.5

            axis = hist.axis.Regular(nbins, lo, hi, name=col, overflow=True, underflow=True)
            hs[modality][col] = hist.Hist(axis, storage=hist.storage.Weight())

    return hs


def _fill_one_pile(
    pile_file: str,
    layout: dict[str, list[str]],
    axes_spec: dict[str, dict[str, tuple[int, float, float]]],
) -> dict[str, dict[str, hist.Hist]]:
    """Per-pile worker: build empty hists from `axes_spec` and fill them from `pile_file`."""
    local_hs: dict[str, dict[str, hist.Hist]] = {}
    for modality, axis_dct in axes_spec.items():
        local_hs[modality] = {}
        for col, (nbins, lo, hi) in axis_dct.items():
            axis = hist.axis.Regular(nbins, lo, hi, name=col, overflow=True, underflow=True)
            local_hs[modality][col] = hist.Hist(axis, storage=hist.storage.Weight())

    with h5py.File(pile_file, "r") as f:
        for modality, cols in layout.items():
            if modality not in f:
                continue

            ds = f[modality]
            padded = _is_padded(f, modality)

            for col in cols:
                column = _read_column(ds, col, padded)
                if column.size == 0:
                    continue

                local_hs[modality][col].fill(column)

    return local_hs


def _axes_spec_from_hists(
    hs: dict[str, dict[str, hist.Hist]],
) -> dict[str, dict[str, tuple[int, float, float]]]:
    spec: dict[str, dict[str, tuple[int, float, float]]] = {}
    for modality, modality_hs in hs.items():
        spec[modality] = {}
        for col, h in modality_hs.items():
            ax = h.axes[0]
            spec[modality][col] = (len(ax), float(ax.edges[0]), float(ax.edges[-1]))

    return spec


def _fill_hists(
    pile_files: list[str],
    layout: dict[str, list[str]],
    hs: dict[str, dict[str, hist.Hist]],
    num_workers: int,
) -> None:
    """Pass 2 in parallel over piles: workers return per-pile filled hists, reduce here."""
    axes_spec = _axes_spec_from_hists(hs)

    progress = get_progress(transient=True)
    progress.start()
    bar = progress.add_task("Filling histograms", total=len(pile_files))

    with ProcessPoolExecutor(max_workers=num_workers) as pool:
        futures = [pool.submit(_fill_one_pile, pf, layout, axes_spec) for pf in pile_files]
        for fut in as_completed(futures):
            partial = fut.result()
            for modality, modality_hs in partial.items():
                for col, h in modality_hs.items():
                    hs[modality][col] += h

            progress.update(bar, advance=1)

    progress.stop()


def _save_pdfs(hs: dict[str, dict[str, hist.Hist]], out_dir: str, logy: bool) -> list[str]:
    """One multi-page PDF per modality (one column per page)."""
    os.makedirs(out_dir, exist_ok=True)
    written: list[str] = []

    for modality, modality_hs in hs.items():
        pdf_path = os.path.join(out_dir, f"{modality}.pdf")
        with PdfPages(pdf_path) as pdf:
            for col, h in modality_hs.items():
                fig, ax = plt.subplots(figsize=(7, 5))
                h.plot1d(ax=ax, histtype="step", linewidth=1.4)

                ax.set_xlabel(col)
                ax.set_ylabel("entries")
                ax.set_title(f"{modality}: {col}", fontsize=11)

                total = float(h.values().sum())
                ax.text(
                    0.98,
                    0.97,
                    f"entries = {total:.0f}",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=9,
                )

                if logy:
                    ax.set_yscale("log")
                else:
                    ax.set_ylim(0, None)

                ax.grid(alpha=0.3)
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)

        written.append(pdf_path)

    return written


def run_hdf5_content(piles_path: str, nbins: int, logy: bool, num_workers: int) -> None:
    """Histogram every column in every pile under `piles_path`.

    Parameters
    ----------
    piles_path
        Path to a single source directory containing `p*.hdf5` piles.
    nbins
        Number of regular bins per histogram.
    logy
        Whether to use log-scaled y-axis.
    num_workers
        Number of worker processes for the parallel scan + fill passes.
        `-1` uses all available CPU cores.
    """
    pile_files = sorted(glob.glob(os.path.join(piles_path, "p*.hdf5")))
    if not pile_files:
        raise FileNotFoundError(f"No HDF5 piles found under {piles_path!r}.")

    if num_workers == -1:
        num_workers = multiprocessing.cpu_count()
    num_workers = max(1, num_workers)

    logger.info(f"[hdf5-content] Discovering columns from {pile_files[0]}.")
    layout = _discover_columns(pile_files[0])
    if not layout:
        raise RuntimeError(f"No structured datasets discovered under {piles_path!r}.")

    counts = {m: len(c) for m, c in layout.items()}
    n_cols = sum(counts.values())
    logger.info(f"[hdf5-content] Found {n_cols} columns across {len(layout)} modalities: {counts}.")

    logger.info(f"[hdf5-content] Scanning {len(pile_files)} piles for per-column ranges ({num_workers} worker(s)).")
    ranges = _scan_ranges(pile_files, layout, num_workers=num_workers)

    hs = _build_hists(layout, ranges, nbins)

    logger.info(f"[hdf5-content] Filling histograms ({num_workers} worker(s)).")
    _fill_hists(pile_files, layout, hs, num_workers=num_workers)

    out_dir = os.path.join(piles_path, "content_plots")
    written = _save_pdfs(hs, out_dir, logy=logy)
    for path in written:
        logger.info(f"[hdf5-content] Wrote {path}.")


def _hdf5_content_add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-p",
        "--piles-path",
        type=str,
        default=None,
        help="Path to the directory containing HDF5 piles for a single source. "
        "Defaults to $ANALYSIS_ML_DATA_DIR if unset.",
    )
    parser.add_argument(
        "-n",
        "--nbins",
        type=int,
        default=80,
        help="Number of regular bins per histogram.",
    )
    parser.add_argument(
        "--logy",
        action="store_true",
        help="Use log-scaled y-axis.",
    )
    parser.add_argument(
        "-w",
        "--num-workers",
        type=int,
        default=0,
        help="Worker processes for the parallel scan + fill passes (-1 = all cores).",
    )


def _hdf5_content_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    piles_path = args.piles_path or os.environ.get("ANALYSIS_ML_DATA_DIR")
    if not piles_path:
        raise RuntimeError("hdf5-content: --piles-path is required when ANALYSIS_ML_DATA_DIR is not set.")

    run_hdf5_content(
        piles_path=piles_path,
        nbins=args.nbins,
        logy=args.logy,
        num_workers=args.num_workers,
    )


hdf5_content = Command(
    name="hdf5-content",
    help="Histogram every column in every HDF5 pile under a single source dir.",
    add_args=_hdf5_content_add_args,
    run=_hdf5_content_run,
)
