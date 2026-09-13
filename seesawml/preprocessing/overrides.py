from typing import Any

from f9columnar.ml.sources import SourcesConfig

from seesawml.utils.logging import logger

# fields that live on `SourceData` itself
_DATA_FIELDS: tuple[str, ...] = ("num_workers", "prefetch_factor", "step_size")

# fields that PyTorch DataLoader consumes - routed via `extra_dataloader_kwargs`
_DATALOADER_KWARG_FIELDS: tuple[str, ...] = (
    "multiprocessing_context",
    "pin_memory",
    "persistent_workers",
)

# fields that live on `SourceSampling`
_SAMPLING_FIELDS: tuple[str, ...] = ("batch_size",)

OVERRIDE_KEYS: frozenset[str] = frozenset(_DATA_FIELDS + _DATALOADER_KWARG_FIELDS + _SAMPLING_FIELDS)


def apply_preprocessing_overrides(
    sources_config: SourcesConfig,
    dataset_dict: dict[str, Any],
) -> dict[str, Any]:
    """Patch every source in `sources_config` with the top-level `preprocessing_overrides`.

    Returns the override dict that was applied (empty when the block is absent),
    so callers can log or assert against it.
    """
    overrides_raw = dataset_dict.get("preprocessing_overrides")
    if not overrides_raw:
        return {}

    overrides = dict(overrides_raw)

    unknown = set(overrides) - OVERRIDE_KEYS
    if unknown:
        raise ValueError(
            f"`preprocessing_overrides` contains unknown keys: {sorted(unknown)}. Allowed: {sorted(OVERRIDE_KEYS)}."
        )

    for source in sources_config.sources:
        for key in _DATA_FIELDS:
            if key in overrides:
                setattr(source.data, key, overrides[key])

        for key in _DATALOADER_KWARG_FIELDS:
            if key in overrides:
                source.data.extra_dataloader_kwargs[key] = overrides[key]

        for key in _SAMPLING_FIELDS:
            if key in overrides:
                setattr(source.sampling, key, overrides[key])

    logger.opt(colors=True).info(
        f"<yellow>Applied preprocessing_overrides to {len(sources_config.sources)} source(s): {overrides}.</yellow>"
    )
    return overrides
