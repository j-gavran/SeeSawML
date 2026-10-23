import hashlib
import os
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from f9columnar.ml.nn_scalers import (
    NNCategoricalScaler,
    NNFeatureScaler,
    NNLogitScaler,
    NNMinMaxScaler,
    NNStandardLogitScaler,
    NNStandardScaler,
)
from f9columnar.ml.scalers import CategoricalFeatureScaler, NumericalFeatureScaler
from f9columnar.ml.sources import SourceConfig, SourcesConfig
from f9columnar.utils.helpers import load_pickle
from omegaconf import DictConfig

from seesawml.models.embeddings.config import NN_SCALER_TRANSFORMS
from seesawml.utils.helpers import get_hash_key
from seesawml.utils.logging import logger

NUMER_NN_SCALERS: dict[str, type[NNFeatureScaler]] = {
    "standard": NNStandardScaler,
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
    def forward(self, batch: dict[str, dict[str, torch.Tensor]]) -> dict[str, dict[str, torch.Tensor]]:
        out: dict[str, dict[str, torch.Tensor]] = {}

        for mod_name, modality in batch.items():
            new_mod = dict(modality)
            scaled_numer_fields: set[str] = set()

            for scaler_type, fields in self._fields_by_type.get(mod_name, {}).items():
                key = numer_key(mod_name, scaler_type)
                if key not in self.numer_scalers:
                    continue

                numer = self.numer_scalers[key]
                field_set = set(fields)
                sub = {k: v for k, v in new_mod.items() if k in field_set}
                new_mod.update(numer.forward_batch(sub))  # type: ignore[operator]
                scaled_numer_fields.update(field_set)

            if mod_name in self.categ_scalers:
                categ = self.categ_scalers[mod_name]
                new_mod = categ.forward_batch(new_mod)  # type: ignore[operator]

            # re-zero invalid positions to keep the dataloader's pad-is-zero contract
            valid = new_mod.get("valid", None)
            if valid is not None:
                invalid = ~valid
                for field_name in scaled_numer_fields:
                    new_mod[field_name] = new_mod[field_name].masked_fill(invalid, 0.0)

            out[mod_name] = new_mod

        return out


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


def _load_numer_scaler(
    scaler_type: str,
    column_names: list[str],
    save_path: str,
    postfix: str,
    extra_hash: str,
) -> NumericalFeatureScaler:
    util = NumericalFeatureScaler(scaler_type, save_path=save_path)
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


def _build_source_per_field_scaler(
    source: SourceConfig,
    embedders_cfg: Mapping[str, Any],
    extra_hash: str,
) -> PerFieldFeatureScaler | None:
    feature_scaling = source.feature_scaling
    if feature_scaling is None:
        return None

    save_path = feature_scaling.save_path
    if save_path is None:
        save_path = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "scalers")

    categ_scaler_type = feature_scaling.categ_scaler_type

    field_transforms = collect_field_scaler_types(embedders_cfg)
    categ_columns_per_modality = collect_categorical_columns(embedders_cfg)
    modality_numer_cols = collect_modality_numer_columns(embedders_cfg)

    needed_types: set[str] = {t for ft in field_transforms.values() for t in ft.values()}

    numer_modules: dict[str, NNFeatureScaler] = {}
    for scaler_type in sorted(needed_types):
        for mod_name, ft in field_transforms.items():
            emb_cols = sorted([f for f, t in ft.items() if t == scaler_type])
            if not emb_cols:
                continue

            load_cols = modality_numer_cols.get(mod_name, emb_cols)
            missing = [c for c in emb_cols if c not in load_cols]
            if missing:
                raise RuntimeError(
                    f"Modality {mod_name!r}: embedder requests NN scaling for {missing} "
                    f"but those fields are not in the modality's continuous-field set "
                    f"{load_cols}. Mark them as `kind: continuous` in the embedder config."
                )

            postfix = _modality_postfix(source.name, mod_name)
            numer_scaler = _load_numer_scaler(scaler_type, load_cols, save_path, postfix, extra_hash)
            nn_cls = _select_nn_scaler_cls(scaler_type)
            numer_modules[numer_key(mod_name, scaler_type)] = nn_cls(numer_scaler, column_names=load_cols)

    # categorical: one CategoricalFeatureScaler per modality
    categ_modules: dict[str, NNFeatureScaler] = {}
    if categ_scaler_type is not None:
        for mod_name, cols in categ_columns_per_modality.items():
            postfix = _modality_postfix(source.name, mod_name)
            categ_scaler = _load_categ_scaler(categ_scaler_type, cols, save_path, postfix, extra_hash)
            categ_modules[mod_name] = NNCategoricalScaler(categ_scaler, column_names=cols)

    if not numer_modules and not categ_modules:
        return None

    return PerFieldFeatureScaler(
        numer_scalers=numer_modules,
        categ_scalers=categ_modules,
        field_transforms=field_transforms,
    )


def build_per_source_field_feature_scalers(
    sources_conf: SourcesConfig,
    dataset_conf: DictConfig,
    embedders_cfg: Mapping[str, Any],
) -> dict[str, PerFieldFeatureScaler]:
    """Load fitted per-source NN scalers and wrap each in a `PerFieldFeatureScaler`."""
    extra_hash = get_hash_key(dataset_conf)

    out: dict[str, PerFieldFeatureScaler] = {}
    for source in sources_conf.sources:
        scaler = _build_source_per_field_scaler(source, embedders_cfg, extra_hash)
        if scaler is None:
            continue
        out[source.name] = scaler

    if out:
        logger.info(f"Loaded per-source PerFieldFeatureScaler for {sorted(out)}.")

    return out


def build_per_source_cardinalities(
    sources_conf: SourcesConfig,
    dataset_conf: DictConfig,
    embedders_cfg: Mapping[str, Any],
) -> dict[str, dict[str, dict[str, int]]]:
    """Return `{source_name: {modality: {field: cardinality}}}` from fitted categorical scalers."""
    extra_hash = get_hash_key(dataset_conf)
    categ_per_modality = collect_categorical_columns(embedders_cfg)

    out: dict[str, dict[str, dict[str, int]]] = {}
    for source in sources_conf.sources:
        feature_scaling = source.feature_scaling
        if feature_scaling is None:
            continue

        if feature_scaling.categ_scaler_type is None:
            continue

        save_path = feature_scaling.save_path
        if save_path is None:
            save_path = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "scalers")

        categ_scaler_type = feature_scaling.categ_scaler_type

        per_modality: dict[str, dict[str, int]] = {}
        for mod_name, cols in categ_per_modality.items():
            postfix = _modality_postfix(source.name, mod_name)
            try:
                scaler = _load_categ_scaler(categ_scaler_type, cols, save_path, postfix, extra_hash)
            except RuntimeError as exc:
                logger.warning(f"Source {source.name}: cardinalities unavailable for modality {mod_name}: {exc}")
                continue
            uniq = scaler.get_unique_categories()
            per_modality[mod_name] = {col: len(uniq[i]) for i, col in enumerate(cols) if i in uniq}

        if per_modality:
            out[source.name] = per_modality

    if out:
        lines = [f"Loaded per-source cardinalities for {sorted(out)}:"]
        for source_name in sorted(out):
            for mod_name in sorted(out[source_name]):
                fields = out[source_name][mod_name]
                pairs = ", ".join(f"{f}={c}" for f, c in sorted(fields.items()))
                lines.append(f"  {source_name}.{mod_name}: {pairs}")
        logger.info("\n".join(lines))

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

        save_path = feature_scaling.save_path
        if save_path is None:
            save_path = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "scalers")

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
