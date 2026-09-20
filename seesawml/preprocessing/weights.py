import argparse
import os
from typing import Any

import torch
from f9columnar.ml.sources import SourceConfig, SourcesConfigBuilder, StaticCombinedSourcesBuilder
from f9columnar.utils.helpers import dump_pickle
from omegaconf import DictConfig, OmegaConf
from pytdigest import TDigest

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


def _accumulate_per_source(
    source: SourceConfig,
    builder: StaticCombinedSourcesBuilder,
    track_median_abs_w: bool = True,
) -> tuple[dict[int, int], dict[int, float], dict[int, float], dict[int, float], dict[int, float], dict[int, TDigest]]:
    """One dataloader pass: accumulate per-class `count`, `sum_w`, `sum_w2`, `sum_abs_w`, `max_abs_w`.

    When `track_median_abs_w` is enabled, also stream the per-class `|w|`
    distribution into t-digests for the robust per-class median.
    """
    dl = builder.build_source_dataloader(source)

    counts: dict[int, int] = {}
    sum_w: dict[int, float] = {}
    sum_w2: dict[int, float] = {}
    sum_abs_w: dict[int, float] = {}
    max_abs_w: dict[int, float] = {}
    digests: dict[int, TDigest] = {}

    progress = get_batch_progress()
    progress.start()
    bar = progress.add_task(f"Counting ({source.name})", total=None)

    for batch in dl:
        ds_batch, _ = batch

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

        y = flat_meta.get("y")
        w = flat_meta.get("w")
        if y is None or w is None:
            raise RuntimeError(
                f"Source {source.name!r}: missing 'y' or 'w' in batch metadata. "
                "Declare them in the source's `collate.modalities_metadata.<events>` block "
                "(LabelProcessor / WeightsProcessor must be wired)."
            )

        y = y.to(torch.long)
        w = w.to(torch.float32)
        abs_w = w.abs()

        for label_int in y.unique().tolist():
            mask = y == label_int
            counts[label_int] = counts.get(label_int, 0) + int(mask.sum().item())
            w_label = w[mask]
            abs_w_label = abs_w[mask]
            sum_w[label_int] = sum_w.get(label_int, 0.0) + float(w_label.sum().item())
            sum_w2[label_int] = sum_w2.get(label_int, 0.0) + float((w_label**2).sum().item())
            sum_abs_w[label_int] = sum_abs_w.get(label_int, 0.0) + float(abs_w_label.sum().item())
            max_abs_w[label_int] = max(max_abs_w.get(label_int, 0.0), float(abs_w_label.max().item()))

            if track_median_abs_w:
                digest = digests.setdefault(label_int, TDigest())
                abs_w_np = abs_w_label.numpy()
                if abs_w_np.size == 1:
                    # pytdigest bug: float() fails for 1-element arrays in numpy 2.x.
                    digest.update(abs_w_np.item())
                else:
                    digest.update(abs_w_np)

        progress.update(bar, advance=1)

    progress.stop()

    return counts, sum_w, sum_w2, sum_abs_w, max_abs_w, digests


def _accumulate_per_group(
    group: list[SourceConfig],
    builder: StaticCombinedSourcesBuilder,
    track_median_abs_w: bool = True,
) -> dict[str, Any] | None:
    """Pool the per-source accumulators produced by `_accumulate_per_source` for
    every member of `group` into a single dict.

    `counts`, `sum_w`, `sum_w2`, `sum_abs_w` are summed; `max_abs_w` takes the
    elementwise max. The per-class `|w|` t-digests (for the median) are merged.
    Returns `None` if every member yielded an empty dataloader.
    """
    pooled: dict[str, dict[int, Any]] = {
        "counts": {},
        "sum_w": {},
        "sum_w2": {},
        "sum_abs_w": {},
        "max_abs_w": {},
        "digests": {},
    }
    n_members_with_data = 0

    for src in group:
        logger.opt(colors=True).info(f"<green>Starting source {src.name!r} (group source_id={src.source_id}).</green>")
        counts, sum_w, sum_w2, sum_abs_w, max_abs_w, digests = _accumulate_per_source(
            src,
            builder,
            track_median_abs_w=track_median_abs_w,
        )
        if not counts:
            logger.warning(f"Source {src.name!r}: empty dataloader; skipping in group accumulation.")
            continue

        n_members_with_data += 1
        for label, c in counts.items():
            pooled["counts"][label] = pooled["counts"].get(label, 0) + c
            pooled["sum_w"][label] = pooled["sum_w"].get(label, 0.0) + sum_w.get(label, 0.0)
            pooled["sum_w2"][label] = pooled["sum_w2"].get(label, 0.0) + sum_w2.get(label, 0.0)
            pooled["sum_abs_w"][label] = pooled["sum_abs_w"].get(label, 0.0) + sum_abs_w.get(label, 0.0)
            pooled["max_abs_w"][label] = max(pooled["max_abs_w"].get(label, 0.0), max_abs_w.get(label, 0.0))

            new_digest = digests.get(label)
            if new_digest is not None:
                existing = pooled["digests"].get(label)
                pooled["digests"][label] = new_digest if existing is None else TDigest.combine(existing, new_digest)

    if n_members_with_data == 0:
        return None

    return pooled


def _resolve_inverse_labels(labels: list[str], encountered: set[int]) -> dict[int, str]:
    """Map integer label → human-readable name using the user-supplied ordered list.

    `labels[i]` is the name for integer label `i`. Encountered labels
    outside `[0, len(labels))` fall back to `str(int)`.
    """
    out: dict[int, str] = {}
    for label_int in encountered:
        if 0 <= label_int < len(labels):
            out[label_int] = labels[label_int]
        else:
            out[label_int] = str(label_int)
    return out


def calculate_class_weights(
    counts: dict[int, int],
    inverse_labels: dict[int, str],
    norm: bool = False,
    max_class_weight_ratio: float | None = None,
    power: float = 1.0,
) -> dict[int, float]:
    """Build power-scaled inverse-frequency class weights from per-label counts."""
    if power < 0.0:
        raise ValueError(f"calculate_class_weights: `power` must be >= 0, got {power}.")

    total = sum(counts.values())
    num_classes = len(counts)

    width = max((len(inverse_labels[label]) for label in counts), default=0)
    lines = ["Counts per class:"]
    for label, raw in counts.items():
        lines.append(f"  {inverse_labels[label]:<{width}}  {raw:>12,}  {raw / total:>7.2%} of total events")

    logger.info("\n".join(lines))

    logger.info(f"Total number of classes: {num_classes}. Class-weight power: {power}.")

    # raw_c = counts[c]^(-power), zero counts get zero weight
    raw_w: dict[int, float] = {}
    for label in counts:
        n = counts[label]
        if n > 0:
            raw_w[label] = n ** (-power)
        else:
            raw_w[label] = 0.0

    # weight_sum = sum(raw_c * counts[c]) = sum(counts[c]^(1-power))
    weight_sum = 0.0
    for label in counts:
        weight_sum += raw_w[label] * counts[label]

    class_weights: dict[int, float] = {}
    if norm:
        # sum-to-1 over events: `sum(w_c * counts[c]) = 1`
        for label in counts:
            if weight_sum > 0:
                class_weights[label] = raw_w[label] / weight_sum
            else:
                class_weights[label] = 0.0

        total_weight = 0.0
        for label in counts:
            total_weight += class_weights[label] * counts[label]

        if not abs(total_weight - 1.0) < 1e-6:
            logger.warning(f"Normalized class weights do not sum to 1.0, got {total_weight:.6f} instead.")
    else:
        # mean-per-event = 1.0: `sum(w_c * counts[c]) / total = 1`
        for label in counts:
            if weight_sum > 0:
                class_weights[label] = raw_w[label] * total / weight_sum
            else:
                class_weights[label] = 0.0

    if max_class_weight_ratio is not None:
        min_weight = min(class_weights.values())
        max_allowed = min_weight * max_class_weight_ratio
        for label in class_weights:
            if class_weights[label] > max_allowed:
                logger.info(
                    f"  Clipping {inverse_labels[label]} from {class_weights[label]:.3f} to {max_allowed:.3f} "
                    f"(max ratio: {max_class_weight_ratio}x)"
                )
                class_weights[label] = max_allowed

    width = max((len(inverse_labels[label]) for label in class_weights), default=0)
    lines = ["Class weights:"]
    for label, weight in class_weights.items():
        shown = f"{weight:.3e}" if norm else f"{weight:.3f}"
        lines.append(f"  {inverse_labels[label]:<{width}}  {shown}")

    logger.info("\n".join(lines))

    return class_weights


def calculate_mc_normalization(
    counts: dict[int, int],
    sum_abs_w: dict[int, float],
    max_abs_w: dict[int, float],
    inverse_labels: dict[int, str],
    clip_factor: float = 10.0,
) -> dict[int, dict[str, float]]:
    """Per-class clip threshold and `mean(|w|)` derived from streaming sums.

    `clip = clip_factor * mean(|w|)` (capped at the observed max). The runtime divides
    `min(|w|, clip)` by the per-class `mean(|w|)`, so the average normalized weight is ~1.0.
    """
    out: dict[int, dict[str, float]] = {}
    rows: list[tuple[str, float, float, float, int]] = []

    for label, n in counts.items():
        if n <= 0:
            continue

        mean_val = sum_abs_w.get(label, 0.0) / n
        if mean_val <= 0.0:
            logger.warning(
                f"  {inverse_labels[label]}: mean(|w|) <= 0 ({mean_val:.3e}) - falling back to 1.0 (no normalization)."
            )
            mean_val = 1.0

        clip_val = min(clip_factor * mean_val, max_abs_w.get(label, clip_factor * mean_val))

        out[label] = {"clip": float(clip_val), "mean_clipped": float(mean_val)}
        rows.append((inverse_labels[label], clip_val, mean_val, max_abs_w.get(label, 0.0), n))

    width = max((len(name) for name, *_ in rows), default=0)
    lines = [f"MC weight normalization stats (per-class, clip_factor={clip_factor}):"]
    for name, clip_val, mean_val, max_val, count in rows:
        lines.append(
            f"  {name:<{width}}  clip={clip_val:.3e}  mean(|w|)={mean_val:.3e}  max(|w|)={max_val:.3e}  n={count:>12,}"
        )

    logger.info("\n".join(lines))

    return out


def calculate_median_abs_w(digests: dict[int, TDigest], inverse_labels: dict[int, str]) -> dict[int, float]:
    """Per-class median of `|w|` from the streamed t-digests."""
    out: dict[int, float] = {}
    rows: list[tuple[str, float]] = []
    for label, digest in digests.items():
        median = float(digest.inverse_cdf(0.5))
        out[label] = median
        rows.append((inverse_labels.get(label, str(label)), median))

    width = max((len(name) for name, _ in rows), default=0)
    lines = ["Per-class median |w|:"]
    for name, median in rows:
        lines.append(f"  {name:<{width}}  median(|w|)={median:.3e}")

    logger.info("\n".join(lines))

    return out


def calculate_mc_weights(
    counts: dict[int, int],
    sum_w: dict[int, float],
    sum_w2: dict[int, float],
    inverse_labels: dict[int, str],
    normalization: dict[int, dict[str, float]] | None = None,
    median_abs_w: dict[int, float] | None = None,
) -> dict[str, Any]:
    total_w = sum(w for label, w in sum_w.items() if inverse_labels[label] != "data")
    return {
        "sum_w": sum_w,
        "sum_w2": sum_w2,
        "total_w": total_w,
        "counts": counts,
        "inverse_labels": inverse_labels,
        "normalization": normalization or {},
        "median_abs_w": median_abs_w or {},
    }


@per_fold
def _weights_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    config = Configuration.from_omegaconf(cfg)
    config.setup_dirs(verbose=False)

    dataset_conf = config.dataset_config
    if "sources" not in dataset_conf:
        raise RuntimeError("weights expects a multi-source `dataset_config` (with `sources:` and `mixing:`).")

    weights_calc = dataset_conf.get("weights_calc", None)
    if weights_calc is None:
        raise RuntimeError(
            "weights calculator expects a `dataset_config.weights_calc` block with `labels` "
            "(and optional `mc` / `class` defaults)."
        )

    labels_list = weights_calc.get("labels", None)
    if not labels_list:
        raise RuntimeError("`dataset_config.weights_calc.labels` is required (ordered list of class names).")

    labels_list = list(labels_list)

    cli_picked = bool(args.class_weights) or bool(args.mc_weights)
    if cli_picked:
        do_class = bool(args.class_weights)
        do_mc = bool(args.mc_weights)
    else:
        do_class = bool(weights_calc.get("class", True))
        do_mc = bool(weights_calc.get("mc", True))

    if not (do_class or do_mc):
        logger.warning("Both class and MC weight computations are disabled — nothing to do.")
        return

    sources_yaml = OmegaConf.to_container(dataset_conf, resolve=True)
    sources_conf = SourcesConfigBuilder.from_config(sources_yaml).build()  # type: ignore[arg-type]
    apply_preprocessing_overrides(sources_conf, sources_yaml)  # type: ignore[arg-type]

    extra_hash = get_hash_key(dataset_conf, to_hash=True)

    ensure_processors_registered()
    builder = StaticCombinedSourcesBuilder(
        config=sources_conf,
        extra_hash=extra_hash,
        extra_processors=list(PROCESSORS_REGISTRY.values()),
    )

    class_weights_dir = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "class_weights")
    mc_weights_dir = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "mc_class_weights")
    if do_class:
        os.makedirs(class_weights_dir, exist_ok=True)
    if do_mc:
        os.makedirs(mc_weights_dir, exist_ok=True)

    mc_clip_factor = float(dataset_conf.get("mc_clip_factor", 10.0))

    # pass 1: accumulate per-source stats - with `--merge-source-ids`, sources sharing a
    # `source_id` are pooled into one accumulator
    groups = group_sources_by_id(
        sources_conf.sources,
        merge=resolve_merge_source_ids(args, sources_yaml),  # type: ignore[arg-type]
    )
    log_group_summary(groups, action="weights")

    stats_by_source: dict[str, dict[str, Any]] = {}
    for group in groups:
        pooled = _accumulate_per_group(group, builder, track_median_abs_w=do_mc)
        if pooled is None:
            for src in group:
                logger.warning(f"Source {src.name!r}: empty dataloader, skipping.")
            continue

        for src in group:
            stats_by_source[src.name] = pooled

    if not stats_by_source:
        logger.warning("No source produced any events; nothing to write.")
        return None

    # pass 2a: write one class-weights pickle per source (just the raw counts)
    if do_class:
        for source_name, stats in stats_by_source.items():
            counts = stats["counts"]
            inverse_labels_out = _resolve_inverse_labels(labels_list, set(counts))

            total = sum(counts.values())
            width = max((len(inverse_labels_out[label]) for label in counts), default=0)
            lines = [f"Class counts for source {source_name!r} (n_events={total:,}):"]
            for label, raw in counts.items():
                lines.append(f"  {inverse_labels_out[label]:<{width}}  {raw:>12,}  {raw / total:>7.3%} of total events")

            logger.info("\n".join(lines))

            class_weights_dct: dict[str, Any] = {
                "counts": counts,
                "inverse_labels": inverse_labels_out,
            }
            out_path = os.path.join(class_weights_dir, f"{source_name}_{extra_hash}.p")
            logger.info(f"Saving class-weight counts for source {source_name!r} to {out_path}.")
            dump_pickle(out_path, class_weights_dct)

    # pass 2b: write one mc-weights pickle per source
    if do_mc:
        for source_name, stats in stats_by_source.items():
            logger.info(f"Calculating MC weights for source {source_name!r}.")
            counts = stats["counts"]
            per_source_inverse_labels = _resolve_inverse_labels(labels_list, set(counts))
            normalization = calculate_mc_normalization(
                counts=counts,
                sum_abs_w=stats["sum_abs_w"],
                max_abs_w=stats["max_abs_w"],
                inverse_labels=per_source_inverse_labels,
                clip_factor=mc_clip_factor,
            )

            mc_weights_dct = calculate_mc_weights(
                counts=counts,
                sum_w=stats["sum_w"],
                sum_w2=stats["sum_w2"],
                inverse_labels=per_source_inverse_labels,
                normalization=normalization,
                median_abs_w=calculate_median_abs_w(stats["digests"], per_source_inverse_labels),
            )
            out_path = os.path.join(mc_weights_dir, f"{source_name}_{extra_hash}.p")
            logger.info(f"Saving MC weights for source {source_name!r} to {out_path}.")
            dump_pickle(out_path, mc_weights_dct)


def _add_weights_args(parser: argparse.ArgumentParser) -> None:
    add_folds_arg(parser)
    parser.add_argument(
        "--class",
        dest="class_weights",
        action="store_true",
        help="Cache per-source class counts (training reweights from these).",
    )
    parser.add_argument(
        "--mc",
        dest="mc_weights",
        action="store_true",
        help="Compute per-source MC sum-of-weights and per-class normalization stats.",
    )
    add_merge_source_ids_arg(parser)


weights = Command(
    name="weights",
    help="Cache per-source class counts and/or compute MC sum-of-weights and normalization.",
    run=_weights_run,
    add_args=_add_weights_args,
)
