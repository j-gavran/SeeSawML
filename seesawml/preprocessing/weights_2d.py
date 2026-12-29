import argparse
import glob
import math
import os
from dataclasses import dataclass, field, replace
from typing import Any

import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import torch
from f9columnar.ml.sources import SourceConfig, SourcesConfigBuilder, StaticCombinedSourcesBuilder
from f9columnar.utils.helpers import dump_pickle
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter, LogLocator
from omegaconf import DictConfig, OmegaConf

from seesawml.commands import Command
from seesawml.configuration import Configuration
from seesawml.preprocessing.overrides import apply_preprocessing_overrides
from seesawml.preprocessing.source_groups import (
    add_merge_source_ids_arg,
    group_sources_by_id,
    log_group_summary,
    resolve_merge_source_ids,
)
from seesawml.registry import PROCESSORS_REGISTRY, ensure_processors_registered
from seesawml.utils.constants import METADATA_MODALITY
from seesawml.utils.helpers import get_hash_key
from seesawml.utils.k_folding import add_folds_arg, per_fold
from seesawml.utils.logging import logger
from seesawml.utils.logging.columns import get_batch_progress

SPACINGS = ("linear", "log")


@dataclass
class WeightMap2D:
    """Per-class 2D weight histograms over `(x, y)`, with the lookup that reads them.

    Parameters
    ----------
    x_edges : np.ndarray
        The `n_x + 1` bin edges of the x axis.
    y_edges : np.ndarray
        The `n_y + 1` bin edges of the y axis.
    tables : dict[int, np.ndarray]
        The `(n_x, n_y)` weight values of each class label.
    abs_x : bool
        If `True`, the lookup bins `|x|` in place of `x`.
    abs_y : bool
        If `True`, the lookup bins `|y|` in place of `y`.
    """

    x_edges: np.ndarray
    y_edges: np.ndarray
    tables: dict[int, np.ndarray] = field(default_factory=dict)
    abs_x: bool = False
    abs_y: bool = False

    def bin_indices(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The bin of each event on both axes, with under- and overflow in the boundary bins."""
        if self.abs_x:
            x = np.abs(x)
        if self.abs_y:
            y = np.abs(y)

        i = np.clip(np.digitize(x, self.x_edges) - 1, 0, len(self.x_edges) - 2)
        j = np.clip(np.digitize(y, self.y_edges) - 1, 0, len(self.y_edges) - 2)

        return i, j

    def lookup(self, x: np.ndarray, y: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """The weight of each event, from the table of its class."""
        unknown = sorted(set(np.unique(labels).tolist()) - set(self.tables))
        if unknown:
            raise ValueError(f"WeightMap2D: no weight table for label(s) {unknown}, has {sorted(self.tables)}.")

        i, j = self.bin_indices(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))

        weights = np.empty(len(i), dtype=np.float64)
        for label in np.unique(labels).tolist():
            mask = labels == label
            weights[mask] = self.tables[label][i[mask], j[mask]]

        return weights


def _axis_edges(spacing: str, low: float, high: float, bins: int) -> np.ndarray:
    if spacing == "log":
        return np.geomspace(low, high, bins + 1)

    return np.linspace(low, high, bins + 1)


@dataclass
class Weights2DConfig:
    """The `dataset_config.weights_2d` block. The axis branches and ranges have no default.

    Parameters
    ----------
    x_field : str
        Branch of the x axis.
    y_field : str
        Branch of the y axis.
    x_min, x_max : float
        Range of the x axis. Events outside the edges take the boundary bins.
    y_min, y_max : float
        Range of the y axis. Events outside the edges take the boundary bins.
    label_field : str
        Branch of the integer class label.
    x_bins : int
        Number of bins of the x axis.
    y_bins : int
        Number of bins of the y axis.
    x_spacing : str
        Bin spacing of the x axis, `linear` or `log`. `log` needs `x_min > 0`.
    y_spacing : str
        Bin spacing of the y axis, `linear` or `log`. `log` needs `y_min > 0`.
    abs_x : bool
        If `True`, bin `|x|` in place of `x`. Needs `x_min >= 0`.
    abs_y : bool
        If `True`, bin `|y|` in place of `y`. Needs `y_min >= 0`.
    target : str
        `flat` gives every class a flat spectrum. `mean` reshapes every class to the average spectrum of
        the classes, and a class name from `labels` to that class.
    groups : dict[str, list[str]]
        Classes that share one table, as the name of the group and its class names. The fit takes a
        group as one class. A class in no group has a table of its own.
    clip_percentile : float
        The weights of each class are clipped at this percentile of its per-event weights.
    save_path : str or None
        Directory of the output pickles. `None` writes to `ANALYSIS_ML_RESULTS_DIR/weights_2d`.
    """

    x_field: str
    y_field: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    label_field: str = "y"
    x_bins: int = 50
    y_bins: int = 50
    x_spacing: str = "linear"
    y_spacing: str = "linear"
    abs_x: bool = False
    abs_y: bool = False
    target: str = "flat"
    groups: dict[str, list[str]] = field(default_factory=dict)
    clip_percentile: float = 99.9
    save_path: str | None = None

    def __post_init__(self) -> None:
        for axis, spacing, low, high, take_abs in (
            ("x", self.x_spacing, self.x_min, self.x_max, self.abs_x),
            ("y", self.y_spacing, self.y_min, self.y_max, self.abs_y),
        ):
            if spacing not in SPACINGS:
                raise ValueError(f"`weights_2d.{axis}_spacing` is one of {SPACINGS}, got {spacing!r}.")

            if low >= high:
                raise ValueError(f"`weights_2d` needs {axis}_min < {axis}_max, got [{low}, {high}].")

            if spacing == "log" and low <= 0.0:
                raise ValueError(f"`weights_2d`: log {axis} spacing needs {axis}_min > 0, got {low}.")

            if take_abs and low < 0.0:
                raise ValueError(f"`weights_2d`: abs_{axis} needs {axis}_min >= 0, got {low}.")

        if not 0.0 < self.clip_percentile <= 100.0:
            raise ValueError(f"`weights_2d.clip_percentile` must be in (0, 100], got {self.clip_percentile}.")

    @classmethod
    def from_raw(cls, raw: dict[str, Any]) -> "Weights2DConfig":
        given = dict(raw)
        groups = given.pop("groups", None) or {}

        missing = [key for key in ("x_field", "y_field", "x_min", "x_max", "y_min", "y_max") if given.get(key) is None]
        if missing:
            raise ValueError(f"`weights_2d` needs the key(s) {missing}, the axis branches and ranges have no default.")

        config = cls(
            x_field=str(given.pop("x_field")),
            y_field=str(given.pop("y_field")),
            x_min=float(given.pop("x_min")),
            x_max=float(given.pop("x_max")),
            y_min=float(given.pop("y_min")),
            y_max=float(given.pop("y_max")),
            label_field=str(given.pop("label_field", cls.label_field)),
            x_bins=int(given.pop("x_bins", cls.x_bins)),
            y_bins=int(given.pop("y_bins", cls.y_bins)),
            x_spacing=str(given.pop("x_spacing", cls.x_spacing)),
            y_spacing=str(given.pop("y_spacing", cls.y_spacing)),
            abs_x=bool(given.pop("abs_x", cls.abs_x)),
            abs_y=bool(given.pop("abs_y", cls.abs_y)),
            target=str(given.pop("target", cls.target)),
            groups={str(name): [str(label) for label in members] for name, members in groups.items()},
            clip_percentile=float(given.pop("clip_percentile", cls.clip_percentile)),
            save_path=None if given.get("save_path") is None else str(given.pop("save_path")),
        )
        given.pop("save_path", None)

        if given:
            raise ValueError(f"Unknown `weights_2d` key(s) {sorted(given)}.")

        return config

    def edges(self) -> tuple[np.ndarray, np.ndarray]:
        """The bin edges of both axes, spaced per `x_spacing` and `y_spacing`."""
        x_edges = _axis_edges(self.x_spacing, self.x_min, self.x_max, self.x_bins)
        y_edges = _axis_edges(self.y_spacing, self.y_min, self.y_max, self.y_bins)

        return x_edges, y_edges


def fit_weight_map(
    counts: dict[int, np.ndarray],
    config: Weights2DConfig,
    target_label: int | None = None,
) -> tuple[WeightMap2D, dict[int, float]]:
    """Turn the per-class counts `N_c(i, j)` into the weight map and the per-class ESS."""
    x_edges, y_edges = config.edges()

    target = None
    target_empty = None
    if target_label is not None:
        target_counts = counts[target_label].astype(np.float64)
        target_empty = target_counts == 0.0
        smoothed = target_counts + 0.5
        target = smoothed / smoothed.sum()
    elif config.target == "mean":
        target = np.mean([class_counts / class_counts.sum() for class_counts in counts.values()], axis=0)

    tables: dict[int, np.ndarray] = {}
    ess: dict[int, float] = {}
    for label, class_counts in counts.items():
        class_counts = class_counts.astype(np.float64)
        total = class_counts.sum()
        if total == 0:
            raise ValueError(f"Class {label} has no events.")

        occupied = class_counts > 0
        probability = class_counts / total

        if target is None:
            bin_target = np.where(occupied, 1.0 / occupied.sum(), 0.0)
        else:
            bin_target = target

        with np.errstate(divide="ignore", invalid="ignore"):
            table = np.where(occupied, bin_target / probability, 0.0)

        if target_empty is not None:
            suppressed = occupied & target_empty
            n_suppressed = float(class_counts[suppressed].sum())
            if n_suppressed > 0.0:
                share = n_suppressed / total
                logger.warning(f"Class {label} suppresses {share:.1%} in target-empty bins.")

        # the clip comes from the per-event weight distribution of the fit sample, a bin counts once per event
        n_events = class_counts[occupied]
        clip = float(np.percentile(table[occupied], config.clip_percentile, weights=n_events, method="inverted_cdf"))
        table = np.minimum(table, clip)

        # an empty bin can only be hit when the map is applied to other files, it gets the clip
        table = np.where(occupied, table, clip)

        # the mean per-event weight of the class is one, so the class totals do not change
        mean = float((table * class_counts).sum() / total)
        table = table / mean

        sum_w = float((table * class_counts).sum())
        sum_w2 = float((table**2 * class_counts).sum())
        ess[label] = sum_w**2 / sum_w2

        tables[label] = table

    weight_map = WeightMap2D(
        x_edges=x_edges,
        y_edges=y_edges,
        tables=tables,
        abs_x=config.abs_x,
        abs_y=config.abs_y,
    )

    return weight_map, ess


def _flatten_batch_metadata(ds_batch: dict[str, Any]) -> dict[str, Any]:
    """The flat metadata of one batch, from the metadata modality and the per-modality entries."""
    flat_meta: dict[str, Any] = {}
    for name, item in ds_batch.items():
        if name == METADATA_MODALITY:
            flat_meta.update(item[1])
            continue

        if not isinstance(item, tuple) or len(item) < 3:
            continue

        _, _, meta = item
        if meta:
            flat_meta.update(meta)

    return flat_meta


def _accumulate_per_source(
    source: SourceConfig,
    builder: StaticCombinedSourcesBuilder,
    config: Weights2DConfig,
) -> dict[int, np.ndarray]:
    """One dataloader pass: the per-class 2D counts over `(x, y)`."""
    x_edges, y_edges = config.edges()

    dl = builder.build_source_dataloader(source)

    counts: dict[int, np.ndarray] = {}

    progress = get_batch_progress()
    progress.start()
    bar = progress.add_task(f"Counting ({source.name})", total=None)

    for batch in dl:
        ds_batch, _ = batch
        flat_meta = _flatten_batch_metadata(ds_batch)

        missing = []
        for name in (config.label_field, config.x_field, config.y_field):
            if flat_meta.get(name) is None:
                missing.append(name)

        if missing:
            raise RuntimeError(f"Source {source.name!r}: missing {missing} in batch metadata. ")

        labels = flat_meta[config.label_field].to(torch.long).numpy()
        x = flat_meta[config.x_field].to(torch.float64).numpy()
        y = flat_meta[config.y_field].to(torch.float64).numpy()

        if config.abs_x:
            x = np.abs(x)

        if config.abs_y:
            y = np.abs(y)

        for label in np.unique(labels).tolist():
            mask = labels == label
            hist, _, _ = np.histogram2d(x[mask], y[mask], bins=(x_edges, y_edges))
            if label not in counts:
                counts[label] = np.zeros((config.x_bins, config.y_bins), dtype=np.float64)
            counts[label] += hist

        progress.update(bar, advance=1)

    progress.stop()

    return counts


def _accumulate_per_group(
    group: list[SourceConfig],
    builder: StaticCombinedSourcesBuilder,
    config: Weights2DConfig,
) -> dict[int, np.ndarray] | None:
    """The pooled per-class counts of every member of `group`, or `None` if all are empty."""
    pooled: dict[int, np.ndarray] = {}
    n_members_with_data = 0

    for source in group:
        logger.opt(colors=True).info(
            f"<green>Starting source {source.name!r} (group source_id={source.source_id}).</green>"
        )
        counts = _accumulate_per_source(source, builder, config)
        if not counts:
            logger.warning(f"Source {source.name!r}: empty dataloader; skipping in group accumulation.")
            continue

        n_members_with_data += 1
        for label, class_counts in counts.items():
            if label not in pooled:
                pooled[label] = np.zeros_like(class_counts)
            pooled[label] += class_counts

    if n_members_with_data == 0:
        return None

    return pooled


def _class_name(labels_list: list[str], label: int) -> str:
    """The name of a class, or its integer label when `labels` does not cover it."""
    if 0 <= label < len(labels_list):
        return labels_list[label]

    return str(label)


def _weight_tick(value: float, _: int) -> str:
    """The colorbar tick label of a weight: `0.5` and `2`, not `5 x 10^-1` and `2 x 10^0`."""
    return f"{value:g}"


def _axis_label(field: str, take_abs: bool) -> str:
    return f"|{field}|" if take_abs else field


def plot_weight_map(
    weight_map: WeightMap2D,
    config: Weights2DConfig,
    labels_list: list[str],
    out_path: str,
    ess: dict[int, float] | None = None,
    counts: dict[int, np.ndarray] | None = None,
) -> None:
    """Draw the weight table of every class into one PDF, on a shared log color scale.

    Parameters
    ----------
    weight_map : WeightMap2D
        The fitted map.
    config : Weights2DConfig
        The block the map was fitted with, for the axis names, spacings and target.
    labels_list : list[str]
        The `labels` of the dataset, to name the panels.
    out_path : str
        The PDF to write.
    ess : dict[int, float] or None
        The per-class effective sample size, written into the panel titles.
    counts : dict[int, np.ndarray] or None
        The per-class counts the map was fitted on, to write the ESS of the panel titles as a
        fraction of the events of the class.
    """

    hep.style.use(hep.style.ATLAS)

    tables = {label: weight_map.tables[label] for label in sorted(weight_map.tables)}

    # a shared scale centred on one, so the panels compare and the colors read as up or down
    positive = np.concatenate([table[table > 0].ravel() for table in tables.values()])
    extent = float(max(positive.max(), 1.0 / positive.min()))
    norm = LogNorm(vmin=1.0 / extent, vmax=extent)

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("lightgrey")

    n_cols = min(4, len(tables))
    n_rows = math.ceil(len(tables) / n_cols)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(3.4 * n_cols + 1.5, 3.2 * n_rows + 0.8),
        squeeze=False,
        layout="constrained",
    )

    x_label = _axis_label(config.x_field, config.abs_x)
    y_label = _axis_label(config.y_field, config.abs_y)

    mesh = None
    for ax, (label, table) in zip(axes.ravel(), tables.items(), strict=False):
        # the table is indexed [x, y], pcolormesh takes [row, column] = [y, x]
        masked = np.ma.masked_less_equal(table.T, 0.0)
        mesh = ax.pcolormesh(
            weight_map.x_edges,
            weight_map.y_edges,
            masked,
            cmap=cmap,
            norm=norm,
            rasterized=True,
        )

        title = _class_name(labels_list, label)
        if ess is not None and counts is not None:
            n_events = float(counts[label].sum())
            if n_events > 0:
                title += f"\nESS {ess[label] / n_events:.2%}"

        ax.set_title(title, fontsize=10)
        ax.set_xlabel(x_label, fontsize=9, loc="center")
        ax.set_ylabel(y_label, fontsize=9, loc="center")
        ax.tick_params(labelsize=8)
        ax.minorticks_off()

        if config.x_spacing == "log":
            ax.set_xscale("log")
        if config.y_spacing == "log":
            ax.set_yscale("log")

    for ax in axes.ravel()[len(tables) :]:
        ax.set_visible(False)

    if mesh is not None:
        bar = fig.colorbar(mesh, ax=axes.ravel().tolist(), fraction=0.03, pad=0.02)
        bar.set_label("event weight", fontsize=16)
        bar.ax.tick_params(labelsize=8)

        for locator, formatter in (
            (bar.ax.yaxis.set_major_locator, bar.ax.yaxis.set_major_formatter),
            (bar.ax.yaxis.set_minor_locator, bar.ax.yaxis.set_minor_formatter),
        ):
            locator(LogLocator(subs=(1.0, 1.5, 2.0, 3.0, 5.0, 7.0)))
            formatter(FuncFormatter(_weight_tick))

    fig.savefig(out_path, dpi=300)  # the resolution of the rasterized meshes
    plt.close(fig)


def _resolve_target_label(config: Weights2DConfig, labels_list: list[str]) -> int | None:
    """The integer label of the reference class, or `None` for the flat and the mean target."""
    if config.target in ("flat", "mean"):
        return None

    if config.target not in labels_list:
        raise ValueError(
            f"`weights_2d.target` is 'flat', 'mean' or one of the `labels` {labels_list}, got {config.target!r}."
        )

    return labels_list.index(config.target)


def _resolve_groups(groups: dict[str, list[str]], labels_list: list[str]) -> tuple[list[str], dict[int, int]]:
    """The names of the groups, and the index of its group for every label."""
    group_of_class: dict[str, str] = {}
    for group, members in groups.items():
        for name in members:
            if name not in labels_list or name in group_of_class:
                raise ValueError(f"`weights_2d.groups`: {name!r} is not one of the `labels`, or it is in two groups.")

            group_of_class[name] = group

    clash = [name for name in labels_list if name in groups and name not in group_of_class]
    if clash:
        raise ValueError(f"`weights_2d.groups`: {clash} name a group and a class that is not in it.")

    # a class in no group is a group of its own
    group_of_label = [group_of_class.get(name, name) for name in labels_list]
    names = list(dict.fromkeys(group_of_label))

    return names, {label: names.index(group) for label, group in enumerate(group_of_label)}


def _pool_groups(counts: dict[int, np.ndarray], group_of: dict[int, int]) -> dict[int, np.ndarray]:
    """The counts of every group, from the counts of its classes."""
    pooled: dict[int, np.ndarray] = {}
    for label, class_counts in counts.items():
        pooled[group_of[label]] = pooled.get(group_of[label], 0.0) + class_counts

    return pooled


def weights_2d_dir(save_path: str | None = None) -> str:
    """The directory of the 2D weight pickles."""
    if save_path is not None:
        return save_path

    return os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "weights_2d")


def _save_path(config: Weights2DConfig, source_name: str, extra_hash: str) -> str:
    directory = weights_2d_dir(config.save_path)
    os.makedirs(directory, exist_ok=True)

    return os.path.join(directory, f"{source_name}_{extra_hash}.p")


def resolve_weights_path(
    source_name: str,
    weights_hash: str | None = None,
    weights_dir: str | None = None,
) -> str:
    """The pickle of `source_name`: the file of `weights_hash`, or the one file that matches."""
    directory = weights_2d_dir(weights_dir)

    if weights_hash is not None:
        path = os.path.join(directory, f"{source_name}_{weights_hash}.p")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"No 2D weight pickle at {path}. Run `seesawml weights-2d`.")

        return path

    matches = sorted(glob.glob(os.path.join(directory, f"{source_name}_*.p")))
    if not matches:
        raise FileNotFoundError(
            f"No 2D weight pickle for source {source_name!r} in {directory}. Run `seesawml weights-2d`."
        )

    if len(matches) > 1:
        raise RuntimeError(
            f"Source {source_name!r} has {len(matches)} 2D weight pickles in {directory}: {matches}. "
            "Give `weights_hash` to select one."
        )

    return matches[0]


@per_fold
def _weights_2d_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    config = Configuration.from_omegaconf(cfg)
    config.setup_dirs(verbose=False)

    dataset_conf = config.dataset_config
    if "sources" not in dataset_conf:
        raise RuntimeError("weights-2d expects a multi-source `dataset_config` (with `sources:` and `mixing:`).")

    raw_block = dataset_conf.get("weights_2d", None)
    if raw_block is None:
        raise RuntimeError("weights-2d expects a `dataset_config.weights_2d` block.")

    raw_weighting: dict[str, Any] = OmegaConf.to_container(raw_block, resolve=True)  # type: ignore[assignment]
    weighting = Weights2DConfig.from_raw(raw_weighting)

    labels_list = list(dataset_conf.get("labels", []) or [])
    group_of: dict[int, int] = {}
    if weighting.groups:
        # the fit, its log and its plot take the groups as the classes
        labels_list, group_of = _resolve_groups(weighting.groups, labels_list)

    target_label = _resolve_target_label(weighting, labels_list)

    sources_yaml: dict[str, Any] = OmegaConf.to_container(dataset_conf, resolve=True)  # type: ignore[assignment]
    sources_conf = SourcesConfigBuilder.from_config(sources_yaml).build()
    apply_preprocessing_overrides(sources_conf, sources_yaml)

    extra_hash = get_hash_key(dataset_conf, to_hash=True)

    ensure_processors_registered()
    builder = StaticCombinedSourcesBuilder(
        config=sources_conf,
        extra_hash=extra_hash,
        extra_processors=list(PROCESSORS_REGISTRY.values()),
    )

    groups = group_sources_by_id(sources_conf.sources, merge=resolve_merge_source_ids(args, sources_yaml))
    log_group_summary(groups, action="weights-2d")

    wrote_any = False
    for group in groups:
        counts = _accumulate_per_group(group, builder, weighting)
        if counts is None:
            continue

        if group_of:
            counts = _pool_groups(counts, group_of)

        weight_map, ess = fit_weight_map(counts, weighting, target_label=target_label)

        width = max((len(_class_name(labels_list, label)) for label in ess), default=0)
        lines = [f"Effective sample size per class (group source_id={group[0].source_id}):"]
        for label in sorted(ess):
            n_events = float(counts[label].sum())
            name = _class_name(labels_list, label)
            lines.append(
                f"  {name:<{width}}  {n_events:>12,.0f} events  ESS {ess[label]:>12,.0f}  ({ess[label] / n_events:>6.1%})"
            )

        logger.info("\n".join(lines))

        saved_map = weight_map
        if group_of:
            # the lookup takes the label of an event, so every class gets the table of its group
            tables = {label: weight_map.tables[i] for label, i in group_of.items() if i in weight_map.tables}
            saved_map = replace(weight_map, tables=tables)

        payload = {
            "weight_map": saved_map,
            "counts": counts,
            "labels": labels_list,
            "config": weighting,
            "ess": ess,
        }

        for source in group:
            out_path = _save_path(weighting, source.name, extra_hash)
            logger.info(f"Saving the 2D weight map of source {source.name!r} to {out_path}.")
            dump_pickle(out_path, payload)

            plot_path = f"{os.path.splitext(out_path)[0]}.pdf"
            logger.info(f"Plotting the 2D weight map of source {source.name!r} to {plot_path}.")
            plot_weight_map(weight_map, weighting, labels_list, plot_path, ess=ess, counts=counts)

            wrote_any = True

    if not wrote_any:
        logger.warning("No source produced any events, nothing to write.")


def _add_weights_2d_args(parser: argparse.ArgumentParser) -> None:
    add_folds_arg(parser)
    add_merge_source_ids_arg(parser)


weights_2d = Command(
    name="weights-2d",
    help="Fit per-class 2D weight maps over two variables, for a flat, mean or reference-class prior.",
    run=_weights_2d_run,
    add_args=_add_weights_2d_args,
)
