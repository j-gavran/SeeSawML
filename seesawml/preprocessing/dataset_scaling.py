import argparse
from dataclasses import replace

from f9columnar.ml.dataset_scaling import DatasetScaler, MultiSourceDatasetScaler
from f9columnar.ml.sources import SourcesConfigBuilder
from omegaconf import DictConfig, OmegaConf

from seesawml.commands import Command
from seesawml.configuration import Configuration
from seesawml.models.embeddings.scaler import (
    check_source_fields,
    collect_asinh_scales,
    collect_field_kinds,
    collect_field_scaler_types,
)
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


@per_fold
def _scale_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    config = Configuration.from_omegaconf(cfg)
    config.setup_dirs(verbose=False)

    dataset_config = config.dataset_config

    if "sources" not in dataset_config:
        raise RuntimeError("dataset_scaling expects a multi-source `dataset_config` (with `sources:` and `mixing:`).")

    sources_yaml = OmegaConf.to_container(dataset_config, resolve=True)
    extra_hash = get_hash_key(dataset_config)

    sources_conf = SourcesConfigBuilder.from_config(sources_yaml).build()
    apply_preprocessing_overrides(sources_conf, sources_yaml)  # type: ignore[arg-type]

    if config.features_config.embedders is None:
        logger.info("No `embedders` in the features config - no scalers to fit.")
        return None

    # fit only the fields the embedders read
    embedders_cfg = OmegaConf.to_container(config.features_config.embedders, resolve=True)
    check_source_fields(embedders_cfg, sources_conf)  # type: ignore[arg-type]
    field_kinds = collect_field_kinds(embedders_cfg)  # type: ignore[arg-type]
    asinh_scales = collect_asinh_scales(embedders_cfg)  # type: ignore[arg-type]

    ensure_processors_registered()
    ms_scaler = MultiSourceDatasetScaler(
        config=sources_conf,
        extra_hash=extra_hash,
        extra_processors=list(PROCESSORS_REGISTRY.values()),
        field_kinds=field_kinds,
        asinh_scales=asinh_scales,
    )

    merge = resolve_merge_source_ids(args, sources_yaml)  # type: ignore[arg-type]

    # a fit has one type of numerical scaler, so every type that the fields need is one pass over the events
    types_per_modality = collect_field_scaler_types(embedders_cfg).values()  # type: ignore[arg-type]
    needed: list[str | None] = [*sorted({t for fields in types_per_modality for t in fields.values()})]
    for scaler_type in needed or [None]:
        for source in ms_scaler.sources_config.sources:
            scaling = source.feature_scaling
            if scaler_type is not None and scaling is not None and scaling.numer_scaler_type is not None:
                scaling.numer_scaler_type = scaler_type

        _fit_scalers(ms_scaler, merge, extra_hash, field_kinds, asinh_scales)


def _fit_scalers(
    ms_scaler: MultiSourceDatasetScaler,
    merge: bool,
    extra_hash: str,
    field_kinds: dict[str, tuple[list[str], list[str]]],
    asinh_scales: dict[str, dict[str, float]],
) -> None:
    if not merge:
        # default per-source path: one DatasetScaler per source name.
        logger.info("Fitting per-source scalers.")
        ms_scaler.feature_scale()
        return None

    # `--merge-source-ids`: pool sources sharing a `source_id`, fit one
    # `DatasetScaler` per group against the union of member paths, then re-save the
    # same fit state under each member's name
    logger.info("Fitting per-source scalers with --merge-source-ids: pooling sources by `source_id`.")
    groups = group_sources_by_id(ms_scaler.sources_config.sources, merge=True)
    log_group_summary(groups, action="scale")

    for group in groups:
        primary = group[0]
        if primary.feature_scaling is None or primary.collate_config is None:
            raise ValueError(
                f"Group source_id={primary.source_id}: primary source {primary.name!r} "
                "missing `feature_scaling` or `collate` block."
            )

        # union of paths across the group, in yaml order
        merged_paths: list[str] = []
        seen_paths: set[str] = set()
        for src in group:
            for p in src.data.paths:
                if p not in seen_paths:
                    seen_paths.add(p)
                    merged_paths.append(p)

        merged_source = replace(primary, data=replace(primary.data, paths=merged_paths))

        member_names = [s.name for s in group]
        logger.opt(colors=True).info(
            f"<green>MultiSourceDatasetScaler: fitting group source_id={primary.source_id}, "
            f"members={member_names}, primary={primary.name!r}.</green>"
        )

        dl = ms_scaler.build_source_dataloader(merged_source)
        scaler = DatasetScaler(
            dataloader=dl,
            modalities=primary.collate_config.modalities,
            numer_scaler_type=primary.feature_scaling.numer_scaler_type,
            categ_scaler_type=primary.feature_scaling.categ_scaler_type,
            scaler_save_path=primary.feature_scaling.save_path,
            n_max=primary.feature_scaling.n_max,
            extra_hash=extra_hash,
            postfix_prefix=primary.name,
            scaler_kwargs=primary.feature_scaling.scaler_params,
            modalities_metadata=primary.collate_config.modalities_metadata,
            field_kinds=field_kinds,
            asinh_scales=asinh_scales,
        )
        scaler.feature_scale()  # fits + saves under primary.name

        for member in group[1:]:
            for categ in scaler.categ_scalers.values():
                if categ is not None:
                    categ.inverse_categories = []

            scaler.postfix_prefix = member.name
            logger.info(f"Replicating fitted scalers under member name {member.name!r}.")
            scaler._save_all()

    logger.opt(colors=True).info("<green>MultiSourceDatasetScaler: done.</green>")

    return None


def _add_scale_args(parser: argparse.ArgumentParser) -> None:
    add_folds_arg(parser)
    add_merge_source_ids_arg(parser)


scale = Command(
    name="scale",
    help="Fit per-source feature scalers (numerical + categorical).",
    run=_scale_run,
    add_args=_add_scale_args,
)
