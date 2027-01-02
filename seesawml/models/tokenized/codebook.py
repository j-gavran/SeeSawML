from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from f9columnar.ml.sources import SourcesConfig, SourcesConfigBuilder, StaticCombinedSourcesBuilder
from f9columnar.utils.helpers import dump_pickle, load_pickle
from omegaconf import DictConfig, OmegaConf, open_dict
from pytdigest import TDigest

from seesawml.commands import Command
from seesawml.configuration import Configuration
from seesawml.models.embeddings.scaler import check_source_fields
from seesawml.models.tokenized.features import TokenSpec, read_features
from seesawml.preprocessing.overrides import apply_preprocessing_overrides
from seesawml.preprocessing.quantiles import quantiles_n_max
from seesawml.registry import PROCESSORS_REGISTRY, ensure_processors_registered
from seesawml.training.batch import ModelInputs, source_views
from seesawml.utils.helpers import get_hash_key
from seesawml.utils.k_folding import add_folds_arg, per_fold
from seesawml.utils.logging import logger
from seesawml.utils.logging.columns import get_batch_progress
from seesawml.utils.varlen_ops import real_rows


@dataclass(frozen=True)
class Codebook:
    """The tokens of every feature, as `seesawml codebook` fits them. The `pt` of the kind `jet` has the name `jet_pt`."""

    edges: dict[str, list[float]]  # the increasing bin edges of every continuous feature
    categories: dict[str, list[int]]  # the sorted values of every categorical feature

    def to_dict(self) -> dict[str, Any]:
        """Return plain Python containers, as the backbone config and the checkpoint keep them."""
        return asdict(self)

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any]) -> Codebook:
        """Read a codebook from the backbone config or from the file of `seesawml codebook`."""
        edges: dict[str, list[float]] = {}
        for name, values in cfg["edges"].items():
            edges[str(name)] = [float(value) for value in values]

        categories: dict[str, list[int]] = {}
        for name, values in cfg["categories"].items():
            categories[str(name)] = [int(value) for value in values]

        return cls(edges=edges, categories=categories)


def digest_edges(digest: TDigest, n_bins: int, alpha: float) -> np.ndarray:
    """Return the increasing edges of bins whose density follows `p(x)^alpha`, from the digest of the values `x`.

    `alpha = 1` gives bins with equal numbers of values, `alpha = 0` bins of equal width. Many equal values, such as
    masses that are 0, share one bin, and there are as many bins less.
    """
    # the CDF on a uniform grid, refined towards both ends: one wide interval in a tail would get too many bins
    smallest = min(0.5 / float(digest.weight), 1e-3)
    tail = np.geomspace(smallest, 1e-2, 256)
    u = np.unique(np.concatenate([np.linspace(0.0, 1.0, 4096 + 1), tail, 1.0 - tail]))
    x = np.maximum.accumulate(digest.inverse_cdf(u))

    # the integral of `p^alpha` over every interval, where one without width holds many equal values
    width = np.diff(x)
    density = np.diff(u) / np.where(width > 0, width, 1.0)
    mass = np.where(width > 0, density**alpha * width, 0.0)
    cumulative = np.concatenate([[0.0], np.cumsum(mass)]) / mass.sum()
    edges = np.interp(np.linspace(0.0, 1.0, n_bins + 1), cumulative, x)
    return np.unique(edges.astype(np.float32))  # the model reads float32, where close edges become equal


class CodebookFit:
    """Collects the values of every feature batch by batch, and fits a `Codebook` on them."""

    def __init__(self, spec: TokenSpec) -> None:
        self.spec = spec
        self.digests: dict[str, TDigest] = {}  # the values of every continuous feature
        self.categories: dict[str, set[int]] = {}  # the different values of every categorical feature

        for kind in spec.kinds:
            for feature in kind.features:
                name = f"{kind.name}_{feature}"
                if feature in kind.categorical:
                    self.categories[name] = set()
                else:
                    self.digests[name] = TDigest(compression=1000)

    def update(self, batch: ModelInputs) -> None:
        """Add the values of a batch, except NaN and infinity."""
        for modality, kind in self.spec.modalities.items():
            if modality not in batch.modalities:
                continue

            cu_seqlens = batch.modalities[modality].cu_seqlens
            for feature, values in read_features(batch, kind, modality).items():
                keep = torch.isfinite(values)
                if cu_seqlens is not None:
                    keep &= real_rows(cu_seqlens, values.shape[0])  # no filler

                name = f"{kind.name}_{feature}"
                if feature in kind.categorical:
                    self.categories[name].update(int(value) for value in torch.unique(values[keep]).tolist())
                else:
                    x = values[keep].double().numpy()
                    # pytdigest cannot read an array with one value
                    self.digests[name].update(x.item() if x.size == 1 else x)

    def codebook(self) -> Codebook:
        """Return the bins and categories of the values so far."""
        edges: dict[str, list[float]] = {}
        for name, digest in self.digests.items():
            if digest.weight == 0 or np.ptp(digest.inverse_cdf([0.0, 1.0])) == 0:
                raise RuntimeError(f"Feature {name!r} needs two different finite values to have bins.")

            edges[name] = digest_edges(digest, self.spec.bins, self.spec.alpha).tolist()

        categories: dict[str, list[int]] = {}
        for name, values in self.categories.items():
            if not values:
                raise RuntimeError(f"Feature {name!r} has no finite values.")

            categories[name] = sorted(values)

        return Codebook(edges, categories)


def _check_fields(spec: TokenSpec, sources_conf: SourcesConfig) -> None:
    """Log the fields of the `tokens` block that a source lacks, and raise if no source has one of them."""
    fields: dict[str, dict[str, Any]] = {}
    for modality, kind in spec.modalities.items():
        names = kind.modalities[modality]
        fields[modality] = {"fields": [{"name": names[field]} for field in kind.fields]}

    check_source_fields(fields, sources_conf)


def _sources_config(dataset_conf: DictConfig) -> SourcesConfig:
    return SourcesConfigBuilder.from_config(OmegaConf.to_container(dataset_conf, resolve=True)).build()


def codebook_file(model_conf: DictConfig, dataset_conf: DictConfig) -> str:
    """Return the file in which `seesawml codebook` saves the codebook of a `tokens` block and a dataset."""
    save_path = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "scalers")
    feature_scaling = _sources_config(dataset_conf).sources[0].feature_scaling
    if feature_scaling is not None and feature_scaling.save_path is not None:
        save_path = str(feature_scaling.save_path)

    tokens = OmegaConf.to_container(model_conf.backbone.tokens, resolve=True)
    content = get_hash_key(dataset_conf) + json.dumps(tokens, sort_keys=True, default=str)
    file_hash = hashlib.md5(content.encode(), usedforsecurity=False).hexdigest()
    return os.path.join(save_path, f"codebook_{file_hash}.p")


def add_codebook(model_conf: DictConfig, dataset_conf: DictConfig) -> None:
    """Write the `codebook` into the `backbone` of a model with a `tokens` block.

    The checkpoint keeps it, so a saved model loads without the file. A `codebook` that is a path is read from there,
    so that a model gets the tokens of another one.
    """
    backbone = model_conf.backbone
    if backbone.get("tokens", None) is None or OmegaConf.is_dict(backbone.get("codebook", None)):
        return None

    path = backbone.get("codebook", None) or codebook_file(model_conf, dataset_conf)
    if not os.path.exists(path):
        raise RuntimeError(f"Codebook not found at {path}. Run `seesawml codebook` to fit it.")

    _check_fields(TokenSpec.from_config(backbone.tokens), _sources_config(dataset_conf))

    with open_dict(backbone):
        backbone.codebook = Codebook.from_dict(load_pickle(path)).to_dict()

    logger.info(f"Loaded the codebook {path}.")
    return None


@per_fold
def _codebook_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    config = Configuration.from_omegaconf(cfg)
    config.setup_dirs(verbose=False)

    tokens_cfg = config.backbone_config.backbone.get("tokens", None)
    if tokens_cfg is None:
        logger.info("No `tokens` block in the backbone config - no codebook to fit.")
        return None

    dataset_conf = config.dataset_config
    sources_yaml = OmegaConf.to_container(dataset_conf, resolve=True)
    sources_conf = SourcesConfigBuilder.from_config(sources_yaml).build()
    apply_preprocessing_overrides(sources_conf, sources_yaml)  # type: ignore[arg-type]

    spec = TokenSpec.from_config(tokens_cfg)
    _check_fields(spec, sources_conf)

    ensure_processors_registered()
    builder = StaticCombinedSourcesBuilder(
        config=sources_conf,
        extra_hash=get_hash_key(dataset_conf),
        extra_processors=list(PROCESSORS_REGISTRY.values()),
    )

    # one codebook for all sources, so that a token means the same in each of them
    fit = CodebookFit(spec)
    n_events = 0
    source_confs = {source.name: source for source in dataset_conf.sources}

    for src in sources_conf.sources:
        n_max = quantiles_n_max(source_confs[src.name])
        n_seen = 0
        dl = builder.build_source_dataloader(src)

        progress = get_batch_progress()
        progress.start()
        bar = progress.add_task(f"Codebook ({src.name})", total=None)

        for batch in dl:
            for view in source_views({src.name: batch}, {src.name: 0}):
                fit.update(view.inputs)
                n_seen += view.y.shape[0]

            progress.update(bar, advance=1)
            if n_max is not None and n_seen >= n_max:
                break

        progress.stop()
        n_events += n_seen

    codebook = fit.codebook()

    lines = [f"Codebook of {n_events} events:"]
    for name, edges in codebook.edges.items():
        lines.append(f"  {name}: {len(edges) - 1} bins from {edges[0]:.4g} to {edges[-1]:.4g}")

    for name, values in codebook.categories.items():
        lines.append(f"  {name}: {values}")

    logger.info("\n".join(lines))

    path = codebook_file(config.backbone_config, dataset_conf)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    dump_pickle(path, codebook.to_dict())
    logger.info(f"Saved the codebook to {path}.")


def _add_codebook_args(parser: argparse.ArgumentParser) -> None:
    add_folds_arg(parser)


codebook = Command(
    name="codebook",
    help="Fit the codebook: the bins of every continuous feature and the values of every categorical one.",
    run=_codebook_run,
    add_args=_add_codebook_args,
)
