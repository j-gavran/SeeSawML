"""The bin edges that the `quantiles` command fits for the `quantile_piecewise` fields."""

from argparse import Namespace
from pathlib import Path

import awkward as ak
import numpy as np
import pytest
import uproot
from f9columnar.utils.helpers import load_pickle
from omegaconf import DictConfig, OmegaConf
from seesawml.preprocessing.quantiles import _quantiles_run

QUANTILE_BINS = 4


def _config(tmp_path: Path, jet_pt: ak.Array, layout: str) -> DictConfig:
    """Return the config of one source with the jets of `jet_pt`, whose pT is the only quantile field."""
    # every event is in the training split, the one that is fitted
    with uproot.recreate(tmp_path / "toy.root") as file:
        file["physics"] = {"jet_pt": jet_pt, "eventNumber": np.zeros(len(jet_pt), dtype=np.int64)}

    fields = [{"name": "jet_pt", "kind": "continuous", "transform": "quantile_piecewise"}]
    split = {"branch": "eventNumber", "divisor": 3, "splits": {"train": [0], "val": [1], "test": [2]}}
    processors = {
        "chain": ["CheckpointProcessor", "StageSplitProcessor"],
        "CheckpointProcessor": {"name": "input"},
        "StageSplitProcessor": split,
    }
    source = {
        "name": "toy",
        "id": 0,
        "data": {"reader": "root", "paths": [str(tmp_path / "toy.root")], "key": "physics", "step_size": 100},
        "collate": {"modalities": {"events": ["eventNumber"], "jet": ["jet_pt"]}, "layout": layout},
        "sampling": {"batch_size": 100},
        "feature_scaling": {"quantile_bins": QUANTILE_BINS, "save_path": str(tmp_path / "scalers")},
        "processors": {"start_graph": processors},
    }
    return OmegaConf.create(
        {
            "experiment_config": {},
            "dataset_config": {"sources": [source]},
            "backbone_config": {},
            "features_config": {"embedders": {"jet": {"kind": "particle", "fields": fields}}},
            "tasks_config": {},
            "trackers_config": {},
            "training_config": {},
        }
    )


def test_the_edges_are_the_quantiles_of_the_objects(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    counts = rng.integers(0, 4, size=1000)
    values = rng.exponential(50.0, size=counts.sum()).astype(np.float32)
    cfg = _config(tmp_path, ak.unflatten(values, counts), "varlen")

    _quantiles_run(cfg, Namespace(folds=None, merge_source_ids=False))

    (path,) = (tmp_path / "scalers").glob("quantile_bins_*_toy.p")
    edges = load_pickle(str(path))["jet"]["jet_pt"]
    expected = np.quantile(values, np.linspace(0.0, 1.0, QUANTILE_BINS + 1))
    np.testing.assert_allclose(edges, expected, rtol=0.02, atol=0.1)


def test_every_bin_holds_the_same_share(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    counts = rng.integers(0, 4, size=20_000)
    values = rng.exponential(50.0, size=counts.sum()).astype(np.float32)
    cfg = _config(tmp_path, ak.unflatten(values, counts), "varlen")
    cfg.dataset_config.sources[0].feature_scaling.quantile_bins = 64

    _quantiles_run(cfg, Namespace(folds=None, merge_source_ids=False))

    (path,) = (tmp_path / "scalers").glob("quantile_bins_*_toy.p")
    edges = load_pickle(str(path))["jet"]["jet_pt"]
    share = np.histogram(values, edges)[0] / len(values)
    np.testing.assert_allclose(share, 1 / 64, rtol=0.1)


def test_the_edges_are_fitted_on_the_first_events(tmp_path: Path) -> None:
    """`quantiles_n_max` counts events, not objects, and stops after the batch that reaches it."""
    rng = np.random.default_rng(0)
    counts = rng.integers(0, 4, size=1000)
    values = rng.exponential(50.0, size=counts.sum()).astype(np.float32)
    n_objects = counts[:200].sum()  # two batches of 100 events
    values[n_objects:] += 1000.0
    cfg = _config(tmp_path, ak.unflatten(values, counts), "varlen")
    cfg.dataset_config.sources[0].feature_scaling.quantiles_n_max = 150

    _quantiles_run(cfg, Namespace(folds=None, merge_source_ids=False))

    (path,) = (tmp_path / "scalers").glob("quantile_bins_*_toy.p")
    edges = load_pickle(str(path))["jet"]["jet_pt"]
    expected = np.quantile(values[:n_objects], np.linspace(0.0, 1.0, QUANTILE_BINS + 1))
    np.testing.assert_allclose(edges, expected, rtol=0.05, atol=0.5)


def test_padded_objects_are_refused(tmp_path: Path) -> None:
    """The empty slots of a padded batch would enter the quantiles as zeros."""
    cfg = _config(tmp_path, ak.Array([[10.0, 20.0], [], [30.0]]), "padding")

    with pytest.raises(ValueError, match=r"jet\.jet_pt is not packed, set `layout: varlen`"):
        _quantiles_run(cfg, Namespace(folds=None, merge_source_ids=False))
