import argparse
import hashlib
import json
import math
import os
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from f9columnar.ml.sources import SourcesConfig, SourcesConfigBuilder, StaticCombinedSourcesBuilder
from f9columnar.utils.helpers import dump_pickle, load_pickle
from omegaconf import DictConfig, OmegaConf, open_dict
from pytdigest import TDigest

from seesawml.commands import Command
from seesawml.configuration import Configuration
from seesawml.models.autoregressive.generation.features import (
    ObjectTable,
    TokenSpec,
    count_name,
    event_features,
    feature_name,
)
from seesawml.models.autoregressive.generation.tokenizer import Codebook
from seesawml.preprocessing.overrides import apply_preprocessing_overrides
from seesawml.registry import PROCESSORS_REGISTRY, ensure_processors_registered
from seesawml.training.batch import source_views
from seesawml.utils.helpers import get_hash_key
from seesawml.utils.k_folding import add_folds_arg, per_fold
from seesawml.utils.logging import logger
from seesawml.utils.logging.columns import get_batch_progress

DIGEST_COMPRESSION = 1000
N_FINE = 4096


def digest_edges(digest: TDigest, n_bins: int, alpha: float) -> np.ndarray:
    """Return the increasing edges of bins whose density follows `p(x)^alpha`, from the digest of the values `x`.

    `alpha = 1` gives bins with equal numbers of values, `alpha = 0` bins of equal width. Many equal values, such as
    masses that are 0, share one bin, and there are as many bins less.
    """
    # the CDF on a uniform grid, refined towards both ends: one wide interval in a tail would get too many bins
    smallest = min(0.5 / float(digest.weight), 1e-3)
    tail = np.geomspace(smallest, 1e-2, 256)
    u = np.unique(np.concatenate([np.linspace(0.0, 1.0, N_FINE + 1), tail, 1.0 - tail]))
    x = np.maximum.accumulate(digest.inverse_cdf(u))

    # the integral of `p^alpha` over every interval, where one without width holds many equal values
    width = np.diff(x)
    density = np.diff(u) / np.where(width > 0, width, 1.0)
    mass = np.where(width > 0, density**alpha * width, 0.0)
    if mass.sum() <= 0:
        raise ValueError("All values are equal.")

    cumulative = np.concatenate([[0.0], np.cumsum(mass)]) / mass.sum()
    edges = np.interp(np.linspace(0.0, 1.0, n_bins + 1), cumulative, x)
    return np.unique(edges.astype(np.float32))  # the tokenizer reads float32, where close edges become equal


def _update(
    digests: dict[str, TDigest],
    categories: dict[str, set[int]],
    spec: TokenSpec,
    tables: Mapping[str, ObjectTable],
) -> None:
    """Add the values of the events in `tables` to the digest or to the categories of every feature."""
    for kind in spec.kinds:
        table = tables[kind.name]
        if kind.count_token:
            counts = torch.unique(table.valid.sum(dim=1)).tolist()
            categories.setdefault(count_name(kind.name), set()).update(counts)

        for feature in kind.features:
            name = feature_name(kind.name, feature)
            values, valid = table.values[feature], table.valid
            if feature in kind.categorical:
                found = torch.unique(values[valid]).tolist()
                categories.setdefault(name, set()).update(int(value) for value in found)
            elif kind.is_continuous(feature):
                if kind.name == spec.frame and feature == "phi":
                    values, valid = values[:, 1:], valid[:, 1:]  # the leading object is always at 0

                x = values[valid & torch.isfinite(values)].double().numpy()
                if x.size == 1:
                    x = x.item()  # pytdigest cannot read an array with one value

                digests.setdefault(name, TDigest(compression=DIGEST_COMPRESSION)).update(x)


def fit_edges(digests: Mapping[str, TDigest], spec: TokenSpec) -> dict[str, list[float]]:
    """Return the bin edges of every continuous feature from the digest of its values."""
    edges: dict[str, list[float]] = {}
    for kind in spec.kinds:
        for feature in kind.features:
            name = feature_name(kind.name, feature)
            if not kind.is_continuous(feature):
                continue

            if digests[name].weight > 0:
                edges[name] = digest_edges(digests[name], spec.bins, spec.alpha).tolist()
            elif kind.name == spec.frame and feature == "phi" and kind.max_count == 1:
                edges[name] = [-math.pi, math.pi]  # always 0, so never a token
            else:
                raise RuntimeError(f"Feature {name!r} has no finite values.")

    return edges


def _codebook_path(sources_conf: SourcesConfig, extra_hash: str, tokens_cfg: Any) -> str:
    """Return the file of the codebook of a dataset and a `tokens` block."""
    save_path = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "scalers")
    feature_scaling = sources_conf.sources[0].feature_scaling
    if feature_scaling is not None and feature_scaling.save_path is not None:
        save_path = str(feature_scaling.save_path)

    content = extra_hash + json.dumps({"tokens": tokens_cfg, "scale": None}, sort_keys=True, default=str)
    file_hash = hashlib.md5(content.encode(), usedforsecurity=False).hexdigest()
    return os.path.join(save_path, f"codebook_{file_hash}.p")


def _sources_config(dataset_conf: DictConfig) -> SourcesConfig:
    """Return the sources of a dataset config as the preprocessing commands read them."""
    sources_yaml = OmegaConf.to_container(dataset_conf, resolve=True)
    sources_conf = SourcesConfigBuilder.from_config(sources_yaml).build()
    apply_preprocessing_overrides(sources_conf, sources_yaml)  # type: ignore[arg-type]
    return sources_conf


def codebook_file(model_conf: DictConfig, dataset_conf: DictConfig) -> str:
    """Return the path of the codebook that `seesawml codebook` saves for a model and a dataset config."""
    tokens_cfg = OmegaConf.to_container(model_conf.backbone.tokens, resolve=True)
    return _codebook_path(_sources_config(dataset_conf), get_hash_key(dataset_conf), tokens_cfg)


def add_codebook(model_conf: DictConfig, dataset_conf: DictConfig) -> None:
    """Write `codebook` and `n_processes` into the `backbone` of a model with a `tokens` block.

    The checkpoint keeps them, so a saved model loads without the file. A `codebook` that is a path is read from
    there, so that a model gets the tokens of another one.
    """
    backbone = model_conf.backbone
    if backbone.get("tokens", None) is None or OmegaConf.is_dict(backbone.get("codebook", None)):
        return None

    path = backbone.get("codebook", None) or codebook_file(model_conf, dataset_conf)
    if not os.path.exists(path):
        raise RuntimeError(f"Codebook not found at {path}. Run `seesawml codebook` to fit it.")

    with open_dict(backbone):
        backbone.codebook = Codebook.from_dict(load_pickle(path)).to_dict()
        backbone.n_processes = len(model_conf.classes)

    logger.info(f"Loaded the codebook {path}.")
    return None


@per_fold
def _codebook_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    config = Configuration.from_omegaconf(cfg)
    config.setup_dirs(verbose=False)

    if config.backbone_config.backbone.get("tokens", None) is None:
        logger.info("No `tokens` block in the backbone config - no codebook to fit.")
        return None

    tokens_cfg: Any = OmegaConf.to_container(config.backbone_config.backbone.tokens, resolve=True)
    spec = TokenSpec.from_config(tokens_cfg)

    dataset_conf = config.dataset_config
    sources_conf = _sources_config(dataset_conf)
    extra_hash = get_hash_key(dataset_conf)

    ensure_processors_registered()
    builder = StaticCombinedSourcesBuilder(
        config=sources_conf,
        extra_hash=extra_hash,
        extra_processors=list(PROCESSORS_REGISTRY.values()),
    )

    # one codebook for all sources, so that a token means the same in each of them
    digests: dict[str, TDigest] = {}
    categories: dict[str, set[int]] = {}
    n_events = 0
    n_full = {kind.name: 0 for kind in spec.kinds if not kind.per_event}

    for src in sources_conf.sources:
        dl = builder.build_source_dataloader(src)

        progress = get_batch_progress()
        progress.start()
        bar = progress.add_task(f"Codebook ({src.name})", total=None)

        for batch in dl:
            for view in source_views({src.name: batch}, {src.name: 0}):
                tables = event_features([view.inputs], spec)
                _update(digests, categories, spec, tables)

                n_events += view.y.shape[0]
                for name in n_full:
                    n_full[name] += int(tables[name].valid.all(dim=1).sum())

            progress.update(bar, advance=1)

        progress.stop()

    codebook = Codebook(fit_edges(digests, spec), {name: sorted(values) for name, values in categories.items()})

    lines = [f"Codebook of {n_events} events:"]
    for name, edges in codebook.edges.items():
        lines.append(f"  {name}: {len(edges) - 1} bins from {edges[0]:.4g} to {edges[-1]:.4g}")
    for name, values in codebook.categories.items():
        lines.append(f"  {name}: {values}")
    for name, n in n_full.items():
        lines.append(f"  {100.0 * n / n_events:.3f}% of the events fill all `max_count` places of {name!r}")
    logger.info("\n".join(lines))

    path = _codebook_path(sources_conf, extra_hash, tokens_cfg)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    dump_pickle(path, codebook.to_dict())
    logger.info(f"Saved the codebook to {path}.")


def _add_codebook_args(parser: argparse.ArgumentParser) -> None:
    add_folds_arg(parser)


codebook = Command(
    name="codebook",
    help="Fit the codebook of ART: the bins of every continuous feature and the values of every categorical one.",
    run=_codebook_run,
    add_args=_add_codebook_args,
)
