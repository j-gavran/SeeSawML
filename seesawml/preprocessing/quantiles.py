import argparse
import os
from collections.abc import Mapping
from typing import Any

import numpy as np
from f9columnar.ml.sources import SourcesConfigBuilder, StaticCombinedSourcesBuilder
from f9columnar.utils.helpers import dump_pickle
from omegaconf import DictConfig, OmegaConf
from pytdigest import TDigest

from seesawml.commands import Command
from seesawml.configuration import Configuration
from seesawml.models.embeddings.scaler import get_quantile_bins_path
from seesawml.preprocessing.overrides import apply_preprocessing_overrides
from seesawml.preprocessing.source_groups import (
    add_merge_source_ids_arg,
    group_sources_by_id,
    log_group_summary,
    resolve_merge_source_ids,
)
from seesawml.registry import PROCESSORS_REGISTRY, ensure_processors_registered
from seesawml.utils.helpers import get_hash_key
from seesawml.utils.k_folding import add_folds_arg, per_fold
from seesawml.utils.logging import logger
from seesawml.utils.logging.columns import get_batch_progress


def _quantile_fields_per_modality(embedders_cfg: dict[str, dict]) -> dict[str, list[str]]:
    """Return `{modality: [field_name, ...]}` for fields with `transform=quantile_piecewise`."""
    out: dict[str, list[str]] = {}

    for mod_name, emb_cfg in embedders_cfg.items():
        names: list[str] = []
        for f in emb_cfg.get("fields", []):
            if str(f.get("transform", "")) != "quantile_piecewise":
                continue
            names.append(str(f["name"]))

        if names:
            out[mod_name] = names

    return out


def quantiles_n_max(source: Mapping[str, Any]) -> int | None:
    """Return the number of events of a source to fit quantiles on, or `None` for all of them."""
    n_max = (source.get("feature_scaling", None) or {}).get("quantiles_n_max", None)
    return None if n_max is None else int(n_max)


@per_fold
def _quantiles_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    config = Configuration.from_omegaconf(cfg)
    config.setup_dirs(verbose=False)

    dataset_conf = config.dataset_config

    if "sources" not in dataset_conf:
        raise RuntimeError("quantiles expects a multi-source `dataset_config`!")

    sources_yaml = OmegaConf.to_container(dataset_conf, resolve=True)
    sources_conf = SourcesConfigBuilder.from_config(sources_yaml).build()
    apply_preprocessing_overrides(sources_conf, sources_yaml)  # type: ignore[arg-type]

    if config.features_config.embedders is None:
        logger.info("No `embedders` in the features config - no quantile bins to fit.")
        return None

    embedders_cfg = OmegaConf.to_container(config.features_config.embedders, resolve=True)

    extra_hash = get_hash_key(dataset_conf)

    ensure_processors_registered()
    builder = StaticCombinedSourcesBuilder(
        config=sources_conf,
        extra_hash=extra_hash,
        extra_processors=list(PROCESSORS_REGISTRY.values()),
    )

    targets = _quantile_fields_per_modality(embedders_cfg)  # type: ignore[arg-type]
    if not targets:
        logger.info("No `quantile_piecewise` fields configured - nothing to fit.")
        return None

    # group sources for the optional `--merge-source-ids` pooling - without the flag,
    # each source is its own group
    groups = group_sources_by_id(
        sources_conf.sources,
        merge=resolve_merge_source_ids(args, sources_yaml),  # type: ignore[arg-type]
    )
    log_group_summary(groups, action="quantiles")
    source_confs = {source.name: source for source in dataset_conf.sources}

    for group in groups:
        primary = group[0]
        fs = primary.feature_scaling

        if fs is None or fs.quantile_bins is None:
            for src in group:
                logger.warning(
                    f"Source {src.name!r}: skipping quantile fit "
                    "(`feature_scaling.quantile_bins` not set on the group's primary source)."
                )
            continue

        quantile_bins = int(fs.quantile_bins)
        n_max = quantiles_n_max(source_confs[primary.name])
        save_path = fs.save_path
        if save_path is None:
            save_path = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "scalers")

        if primary.collate_config is None:
            raise ValueError(f"Source {primary.name!r}: missing `collate` block - cannot fit quantiles.")

        member_names = [s.name for s in group]
        logger.info(
            f"Fitting quantiles for group source_id={primary.source_id}, "
            f"members={member_names} (n_bins={quantile_bins}, modalities={sorted(targets)})."
        )

        # one shared digest set per group; every member's dataloader pushes into it
        digests: dict[str, dict[str, TDigest]] = {}

        for src in group:
            dl = builder.build_source_dataloader(src)

            progress = get_batch_progress()
            progress.start()
            bar = progress.add_task(f"Quantiles ({src.name})", total=None)
            n_seen = 0

            for batch in dl:
                mods_dict, _ = batch
                n_events = 0

                for modality, fields in targets.items():
                    if modality not in mods_dict:
                        continue

                    cols, layout, _ = mods_dict[modality]
                    cu_seqlens = layout.get("cu_seqlens", None)  # (B + 1,), None for one value per event

                    for field in fields:
                        tensor = cols.get(field, None)
                        if tensor is None or not tensor.is_floating_point():
                            continue

                        if tensor.dim() != 1:
                            raise ValueError(f"{modality}.{field} is not packed, set `layout: varlen` in the collate.")

                        n_events = len(tensor) if cu_seqlens is None else len(cu_seqlens) - 1

                        x = tensor.numpy()
                        x = x[np.isfinite(x)]
                        if x.size == 0:
                            continue

                        digest = digests.setdefault(modality, {}).setdefault(field, TDigest(compression=1000))
                        if x.size == 1:
                            # pytdigest bug: float() fails for 1-element arrays in numpy 2.x.
                            digest.update(x.item())
                        else:
                            digest.update(x)

                progress.update(bar, advance=1)

                n_seen += n_events
                if n_max is not None and n_seen >= n_max:
                    break

            progress.stop()
            logger.info(f"Source {src.name!r}: read {n_seen:,} events for the quantiles.")

        # `quantile_clip = (lo, hi)` ignores the bottom `lo` and top `1-hi` of the data
        qc_lo, qc_hi = fs.quantile_clip
        bins_range = np.linspace(qc_lo, qc_hi, quantile_bins + 1)
        if (qc_lo, qc_hi) != (0.0, 1.0):
            logger.info(
                f"Group source_id={primary.source_id}: clipping quantile-bin edges to [{qc_lo}, {qc_hi}] "
                "before fitting (`feature_scaling.quantile_clip`)."
            )

        quantile_bins_dct: dict[str, dict[str, np.ndarray]] = {}
        for modality, field_digests in digests.items():
            quantile_bins_dct[modality] = {}
            for field, digest in field_digests.items():
                bins = digest.inverse_cdf(bins_range).astype(np.float32)
                quantile_bins_dct[modality][field] = np.sort(bins)

        modality_width = max((len(repr(modality)) for modality in quantile_bins_dct), default=0)
        field_width = max((len(field) for fields in quantile_bins_dct.values() for field in fields), default=0)

        lines = [f"[{primary.source_id}] quantile bin edges:"]
        full_lines = [f"[{primary.source_id}] quantile bin edges in full:"]

        for modality, field_bins in quantile_bins_dct.items():
            for field, bins in field_bins.items():
                edges = [float(f"{b:.3g}") for b in bins]
                if len(edges) <= 5:
                    shown = ", ".join(str(edge) for edge in edges)
                else:
                    head = ", ".join(str(edge) for edge in edges[:3])
                    shown = f"{head}, ..., {edges[-2]}, {edges[-1]}"

                lines.append(
                    f"  {modality!r:<{modality_width}}  {field:<{field_width}}  n_edges={len(bins):>4}  [{shown}]"
                )
                full_lines.append(f"  {modality!r} {field}: {edges}")

        logger.info("\n".join(lines))
        logger.debug("\n".join(full_lines))

        os.makedirs(save_path, exist_ok=True)
        for src in group:
            out_path = get_quantile_bins_path(save_path, src.name, extra_hash, quantile_bins)
            logger.info(f"Saving quantile bins for source {src.name!r} to {out_path}.")
            dump_pickle(out_path, quantile_bins_dct)


def _add_quantiles_args(parser: argparse.ArgumentParser) -> None:
    add_folds_arg(parser)
    add_merge_source_ids_arg(parser)


quantiles = Command(
    name="quantiles",
    help="Calculate quantile bins for each source.",
    run=_quantiles_run,
    add_args=_add_quantiles_args,
)
