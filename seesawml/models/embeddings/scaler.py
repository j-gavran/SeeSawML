import hashlib
import os
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from f9columnar.ml.nn_scalers import (
    NNAsinhStandardScaler,
    NNCategoricalScaler,
    NNFeatureScaler,
    NNLogitScaler,
    NNLogStandardScaler,
    NNMinMaxScaler,
    NNStandardLogitScaler,
    NNStandardScaler,
)
from f9columnar.ml.scalers import CategoricalFeatureScaler, NumericalFeatureScaler
from f9columnar.ml.sources import FeatureScalingConfig, SourceConfig, SourcesConfig
from f9columnar.utils.helpers import load_pickle
from omegaconf import DictConfig

from seesawml.models.embeddings.config import NN_SCALER_TRANSFORMS
from seesawml.training.batch import ModalityInputs, ModelInputs
from seesawml.utils.helpers import get_hash_key
from seesawml.utils.logging import logger

NUMER_NN_SCALERS: dict[str, type[NNFeatureScaler]] = {
    "standard": NNStandardScaler,
    "log_standard": NNLogStandardScaler,
    "asinh_standard": NNAsinhStandardScaler,
    "minmax": NNMinMaxScaler,
    "logit": NNLogitScaler,
    "standard_logit": NNStandardLogitScaler,
}


def numer_key(modality: str, scaler_type: str) -> str:
    return f"{modality}__{scaler_type}"


class PerFieldFeatureScaler(nn.Module):
    """Apply per-field numerical scalers + per-modality categorical scalers (one source).

    Each numerical field selects its own scaler by its embedder's `transform`;
    different types may coexist inside one modality. Categorical scaling is
    always applied per modality. The composer instantiates one of these per
    source (keyed on `SourceConfig.name`) so per-source distributions stay
    calibrated.
    """

    def __init__(
        self,
        numer_scalers: Mapping[str, NNFeatureScaler],
        categ_scalers: Mapping[str, NNFeatureScaler],
        field_transforms: Mapping[str, Mapping[str, str]],
    ) -> None:
        super().__init__()
        self.numer_scalers = nn.ModuleDict(dict(numer_scalers))
        self.categ_scalers = nn.ModuleDict(dict(categ_scalers))

        # precomputed bucketing: {modality: {scaler_type: [field_names]}}
        self._fields_by_type: dict[str, dict[str, list[str]]] = {}
        for mod_name, field_to_type in field_transforms.items():
            buckets: dict[str, list[str]] = {}
            for field_name, scaler_type in field_to_type.items():
                buckets.setdefault(scaler_type, []).append(field_name)
            self._fields_by_type[mod_name] = buckets

    @torch.no_grad()
    def forward(self, batch: ModelInputs) -> ModelInputs:
        """Return the batch with scaled columns, the given batch stays as it is."""
        modalities: dict[str, ModalityInputs] = {}

        for mod_name, modality in batch.modalities.items():
            columns = dict(modality.columns)

            for scaler_type, fields in self._fields_by_type.get(mod_name, {}).items():
                key = numer_key(mod_name, scaler_type)
                if key not in self.numer_scalers:
                    continue

                numer = self.numer_scalers[key]
                sub = {k: v for k, v in columns.items() if k in fields}
                for name, scaled in numer.forward_batch(sub).items():  # type: ignore[operator]
                    # the scaler fills missing values with 0, but the embedder has to see them
                    columns[name] = scaled.masked_fill(~torch.isfinite(sub[name]), torch.nan)

            if mod_name in self.categ_scalers:
                categ = self.categ_scalers[mod_name]
                columns = categ.forward_batch(columns)  # type: ignore[operator]

            modalities[mod_name] = replace(modality, columns=columns)

        return replace(batch, modalities=modalities)


def select_source_fields(embedders_cfg: Mapping[str, Any], source: SourceConfig) -> dict[str, Any]:
    """Return the embedders with only the fields that `source` has, which its `collate.modalities` lists."""
    if source.collate_config is None:
        return dict(embedders_cfg)

    selected: dict[str, Any] = {}
    for mod_name, emb_cfg in embedders_cfg.items():
        columns = source.collate_config.modalities.get(mod_name, [])
        fields = [f for f in emb_cfg.get("fields", []) if f["name"] in columns]
        if fields:
            selected[mod_name] = {**emb_cfg, "fields": fields}

    return selected


def _field_names(embedders_cfg: Mapping[str, Any]) -> set[str]:
    names: set[str] = set()
    for mod_name, emb_cfg in embedders_cfg.items():
        names.update(f"{mod_name}.{f['name']}" for f in emb_cfg.get("fields", []))

    return names


def check_source_fields(embedders_cfg: Mapping[str, Any], sources_conf: SourcesConfig) -> None:
    """Raise if the embedders and the `collate.modalities` of the sources do not fit together.

    A source may lack fields or whole modalities, the log names them. A field that no source has is a mistake, and so
    is a modality without an embedder.
    """
    all_fields = _field_names(embedders_cfg)
    used_fields: set[str] = set()

    for source in sources_conf.sources:
        if source.collate_config is not None:
            unknown = set(source.collate_config.modalities) - set(embedders_cfg)
            if unknown:
                raise ValueError(
                    f"Source {source.name!r}: `collate.modalities` declares {sorted(unknown)} which are not embedder "
                    f"modalities (known: {sorted(embedders_cfg)})."
                )

        source_fields = _field_names(select_source_fields(embedders_cfg, source))
        used_fields |= source_fields

        missing = all_fields - source_fields
        if missing:
            logger.warning(f"Source {source.name!r} has no {', '.join(sorted(missing))}, the model leaves them out.")

    unused = all_fields - used_fields
    if unused:
        raise ValueError(f"The embedders read {sorted(unused)}, but no source lists them in its `collate.modalities`.")


def collect_field_scaler_types(embedders_cfg: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """Return `{modality: {field_name: scaler_type}}` for NN-scaler fields only."""
    result: dict[str, dict[str, str]] = {}
    for mod_name, emb_cfg in embedders_cfg.items():
        field_to_type: dict[str, str] = {}
        for f in emb_cfg.get("fields", []):
            if f.get("kind") != "continuous":
                continue
            transform = f.get("transform", "none")
            if transform in NN_SCALER_TRANSFORMS:
                field_to_type[str(f["name"])] = transform
        if field_to_type:
            result[mod_name] = field_to_type
    return result


def collect_asinh_scales(embedders_cfg: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """Return `{modality: {field_name: asinh_scale}}` for the fields with `transform: asinh_standard`."""
    result: dict[str, dict[str, float]] = {}
    for mod_name, emb_cfg in embedders_cfg.items():
        scales = {
            str(f["name"]): float(f.get("asinh_scale", 1.0))
            for f in emb_cfg.get("fields", [])
            if f.get("transform") == "asinh_standard"
        }
        if scales:
            result[mod_name] = scales
    return result


def collect_modality_numer_columns(embedders_cfg: Mapping[str, Any]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for mod_name, emb_cfg in embedders_cfg.items():
        cont = [str(f["name"]) for f in emb_cfg.get("fields", []) if f.get("kind") == "continuous"]
        if cont:
            result[mod_name] = sorted(cont)
    return result


def collect_categorical_columns(embedders_cfg: Mapping[str, Any]) -> dict[str, list[str]]:
    """Return `{modality: [sorted_field_name, ...]}` for categorical fields only."""
    result: dict[str, list[str]] = {}
    for mod_name, emb_cfg in embedders_cfg.items():
        cats = [str(f["name"]) for f in emb_cfg.get("fields", []) if f.get("kind") == "categorical"]
        if cats:
            result[mod_name] = sorted(cats)
    return result


def collect_field_kinds(embedders_cfg: Mapping[str, Any]) -> dict[str, tuple[list[str], list[str]]]:
    """Return `{modality: (continuous_fields, categorical_fields)}`, the columns `seesawml scale` fits.

    Collate columns the embedder does not read, like the kinematics of the pairwise features, are left out of the fit.
    """
    numer = collect_modality_numer_columns(embedders_cfg)
    categ = collect_categorical_columns(embedders_cfg)

    modalities = set(numer) | set(categ)

    field_kinds: dict[str, tuple[list[str], list[str]]] = {}
    for modality in sorted(modalities):
        numer_fields = numer.get(modality, [])
        categ_fields = categ.get(modality, [])
        field_kinds[modality] = (numer_fields, categ_fields)

    return field_kinds


def _select_nn_scaler_cls(scaler_type: str) -> type[NNFeatureScaler]:
    if scaler_type not in NUMER_NN_SCALERS:
        raise ValueError(f"Unsupported NN scaler type: {scaler_type!r}.")
    return NUMER_NN_SCALERS[scaler_type]


def _modality_postfix(source_name: str, modality: str) -> str:
    return f"{source_name}_{modality}"


def _scalers_path(feature_scaling: FeatureScalingConfig) -> str:
    """Return the folder with the fits of a source."""
    if feature_scaling.save_path is not None:
        return feature_scaling.save_path

    return os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "scalers")


def _load_numer_scaler(
    scaler_type: str,
    column_names: list[str],
    save_path: str,
    postfix: str,
    extra_hash: str,
    **scaler_kwargs: Any,
) -> NumericalFeatureScaler:
    util = NumericalFeatureScaler(scaler_type, save_path=save_path, **scaler_kwargs)
    loaded_util = util.load(column_names, postfix=postfix, extra_hash=extra_hash)

    if loaded_util is None:
        raise RuntimeError(
            f"Could not load numerical scaler '{scaler_type}' for postfix={postfix!r} (columns={column_names}). "
            "Run dataset_scaling.py first."
        )

    return loaded_util


def _load_categ_scaler(
    scaler_type: str,
    column_names: list[str],
    save_path: str,
    postfix: str,
    extra_hash: str,
) -> CategoricalFeatureScaler:
    util = CategoricalFeatureScaler(scaler_type, save_path=save_path)
    loaded_util = util.load(column_names, postfix=postfix, extra_hash=extra_hash)

    if loaded_util is None:
        raise RuntimeError(
            f"Could not load categorical scaler '{scaler_type}' for postfix={postfix!r} (columns={column_names}). "
            "Run dataset_scaling.py first."
        )

    return loaded_util


def load_categories(
    sources_conf: SourcesConfig,
    dataset_conf: DictConfig,
    embedders_cfg: Mapping[str, Any],
) -> dict[str, dict[str, list[float]]]:
    """Return `{modality: {field: categories}}` with the categories that the fits of all sources found, sorted.

    The position in the list is the row in the embedding table of the field, which all sources share. A fit alone
    cannot give the row, because it only knows the categories of its own source: if all its events have at least two
    jets, the first category of `njets` is 2, otherwise 0.
    """
    extra_hash = get_hash_key(dataset_conf)

    found: dict[str, dict[str, set[float]]] = {}
    for source in sources_conf.sources:
        feature_scaling = source.feature_scaling
        if feature_scaling is None or feature_scaling.categ_scaler_type is None:
            continue

        save_path = _scalers_path(feature_scaling)
        for mod_name, cols in collect_categorical_columns(select_source_fields(embedders_cfg, source)).items():
            postfix = _modality_postfix(source.name, mod_name)
            scaler = _load_categ_scaler(feature_scaling.categ_scaler_type, cols, save_path, postfix, extra_hash)
            for col, categories in zip(cols, scaler.categories, strict=True):
                found.setdefault(mod_name, {}).setdefault(col, set()).update(categories)

    out: dict[str, dict[str, list[float]]] = {}
    for mod_name, fields in found.items():
        out[mod_name] = {field: sorted(fields[field]) for field in sorted(fields)}

    if out:
        lines = ["Loaded the categories of all sources:"]
        for mod_name, categories_per_field in out.items():
            counts = ", ".join(f"{field}={len(categories)}" for field, categories in categories_per_field.items())
            lines.append(f"  {mod_name}: {counts}")
        logger.info("\n".join(lines))

    return out


def _build_categ_scaler(categories_per_field: Mapping[str, list[float]]) -> NNCategoricalScaler:
    """Return the scaler that turns the categories of a modality into their rows, see `load_categories`."""
    scaler = CategoricalFeatureScaler("categorical")
    for categories in categories_per_field.values():
        scaler.categories.append({category: row for row, category in enumerate(categories)})

    scaler.is_fitted = True
    return NNCategoricalScaler(scaler, column_names=list(categories_per_field))


def _build_source_per_field_scaler(
    source: SourceConfig,
    feature_scaling: FeatureScalingConfig,
    embedders_cfg: Mapping[str, Any],
    categories: Mapping[str, Mapping[str, list[float]]],
    extra_hash: str,
) -> PerFieldFeatureScaler:
    save_path = _scalers_path(feature_scaling)
    source_cfg = select_source_fields(embedders_cfg, source)

    field_transforms = collect_field_scaler_types(source_cfg)
    asinh_scales = collect_asinh_scales(source_cfg)
    modality_numer_cols = collect_modality_numer_columns(source_cfg)

    needed_types: set[str] = {t for ft in field_transforms.values() for t in ft.values()}

    numer_modules: dict[str, NNFeatureScaler] = {}
    for scaler_type in sorted(needed_types):
        for mod_name, ft in field_transforms.items():
            if scaler_type not in ft.values():
                continue

            # the fit of a modality has all its continuous fields
            cols = modality_numer_cols[mod_name]
            postfix = _modality_postfix(source.name, mod_name)
            scaler_kwargs: dict[str, Any] = {}
            if scaler_type == "asinh_standard":
                # a fit is saved under the values of its columns, so one with other values is not found
                scaler_kwargs["asinh_scale"] = [asinh_scales[mod_name].get(col, 1.0) for col in cols]

            numer_scaler = _load_numer_scaler(scaler_type, cols, save_path, postfix, extra_hash, **scaler_kwargs)
            nn_cls = _select_nn_scaler_cls(scaler_type)
            numer_modules[numer_key(mod_name, scaler_type)] = nn_cls(numer_scaler, column_names=cols)

    categ_modules: dict[str, NNFeatureScaler] = {}
    if feature_scaling.categ_scaler_type is not None:
        for mod_name, categories_per_field in categories.items():
            categ_modules[mod_name] = _build_categ_scaler(categories_per_field)

    return PerFieldFeatureScaler(
        numer_scalers=numer_modules,
        categ_scalers=categ_modules,
        field_transforms=field_transforms,
    )


def build_per_source_field_feature_scalers(
    sources_conf: SourcesConfig,
    dataset_conf: DictConfig,
    embedders_cfg: Mapping[str, Any],
    categories: Mapping[str, Mapping[str, list[float]]],
) -> dict[str, PerFieldFeatureScaler]:
    """Load the fitted numerical scalers of every source and wrap them with the `categories` of all sources.

    The dict is empty if no source needs a scaler.
    """
    extra_hash = get_hash_key(dataset_conf)

    out: dict[str, PerFieldFeatureScaler] = {}
    for source in sources_conf.sources:
        if source.feature_scaling is not None:
            out[source.name] = _build_source_per_field_scaler(
                source, source.feature_scaling, embedders_cfg, categories, extra_hash
            )

    if not any(len(scaler.numer_scalers) + len(scaler.categ_scalers) for scaler in out.values()):
        return {}

    logger.info(f"Loaded per-source PerFieldFeatureScaler for {sorted(out)}.")
    return out


def get_per_source_cardinalities(
    sources_conf: SourcesConfig,
    embedders_cfg: Mapping[str, Any],
    categories: Mapping[str, Mapping[str, list[float]]],
) -> dict[str, dict[str, dict[str, int]]]:
    """Return `{source_name: {modality: {field: cardinality}}}` for the categorical fields that each source has."""
    out: dict[str, dict[str, dict[str, int]]] = {}
    for source in sources_conf.sources:
        if source.feature_scaling is None or source.feature_scaling.categ_scaler_type is None:
            continue

        for mod_name, cols in collect_categorical_columns(select_source_fields(embedders_cfg, source)).items():
            cardinalities = {col: len(categories[mod_name][col]) for col in cols}
            out.setdefault(source.name, {})[mod_name] = cardinalities

    return out


def get_quantile_bins_path(save_path: str, source_name: str, extra_hash: str, quantile_bins: int) -> str:
    """Per-source pickle path for the PLE quantile fitter."""
    file_hash = hashlib.md5((extra_hash + str(quantile_bins)).encode(), usedforsecurity=False).hexdigest()
    return os.path.join(save_path, f"quantile_bins_{file_hash}_{source_name}.p")


def collect_quantile_columns(embedders_cfg: Mapping[str, Any]) -> dict[str, list[str]]:
    """Return `{modality: [field_name, ...]}` for fields with `transform=quantile_piecewise`."""
    out: dict[str, list[str]] = {}
    for mod_name, emb_cfg in embedders_cfg.items():
        names = [
            str(f["name"]) for f in emb_cfg.get("fields", []) if str(f.get("transform", "")) == "quantile_piecewise"
        ]
        if names:
            out[mod_name] = names
    return out


def build_per_source_quantile_bins(
    sources_conf: SourcesConfig,
    dataset_conf: DictConfig,
    embedders_cfg: Mapping[str, Any],
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Return `{source_name: {modality: {field: bin_edges}}}` from per-source PLE pickles.

    Each source's bins live in its own pickle under
    `feature_scaling.save_path`. Sources missing the pickle (e.g. when
    `seesawml quantiles` hasn't been run) are skipped - the composer
    raises later when it can't build a PLE encoder for a quantile field.
    """
    extra_hash = get_hash_key(dataset_conf)
    quantile_per_modality = collect_quantile_columns(embedders_cfg)
    if not quantile_per_modality:
        return {}

    out: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for source in sources_conf.sources:
        feature_scaling = source.feature_scaling
        if feature_scaling is None:
            continue

        if feature_scaling.quantile_bins is None:
            continue

        save_path = _scalers_path(feature_scaling)
        path = get_quantile_bins_path(save_path, source.name, extra_hash, int(feature_scaling.quantile_bins))
        if not os.path.exists(path):
            raise RuntimeError(
                f"Source {source.name!r}: PLE bins pickle not found at {path}. Run `seesawml quantiles` to fit it."
            )

        bins_dct = load_pickle(path)
        per_modality: dict[str, dict[str, np.ndarray]] = {}
        for mod_name, fields in quantile_per_modality.items():
            mod_bins = bins_dct.get(mod_name, {})
            kept = {f: mod_bins[f] for f in fields if f in mod_bins}
            if kept:
                per_modality[mod_name] = kept

        if per_modality:
            out[source.name] = per_modality

    if out:
        logger.info(f"Loaded per-source quantile bins for {sorted(out)}.")

    return out


def transpose_per_source_to_per_field(
    per_source: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]],
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Reshape `{source: {modality: {field: bins}}}` to `{modality: {field: {source: bins}}}`.

    The composer wants per-modality, per-field source maps so each
    [`PerSourceQuantilePiecewiseEncodingLayer`][seesawml.models.embeddings.piecewise.PerSourceQuantilePiecewiseEncodingLayer] receives only the
    bins for its own field.
    """
    out: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for source, mods in per_source.items():
        for modality, field_bins in mods.items():
            mod_out = out.setdefault(modality, {})
            for field, bins in field_bins.items():
                mod_out.setdefault(field, {})[source] = bins
    return out
