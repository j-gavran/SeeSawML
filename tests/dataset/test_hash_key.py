import os

import pytest
from omegaconf import OmegaConf

from seesawml.utils.helpers import get_hash_key


@pytest.fixture
def dataset_conf():
    return OmegaConf.create(
        {
            "name": "typeIIseesaw_2L",
            "sources": [
                {
                    "name": "s0",
                    "data": {"paths": ["/data/ml_data/p0.hdf5"], "key": "NOSYS/physics"},
                    "feature_scaling": {"numer_scaler_type": "standard"},
                }
            ],
        }
    )


def _hash(conf, data_dir, monkeypatch):
    monkeypatch.setitem(os.environ, "ANALYSIS_ML_DATA_DIR", data_dir)

    return get_hash_key(conf, to_hash=True)


def test_hash_ignores_where_the_files_live(dataset_conf, monkeypatch):
    """A scaler fitted on one machine has to be found on another.

    The batch node gives every job a new working directory, so a hash that knew
    about paths would never match twice.
    """
    local = _hash(dataset_conf, "/data/ml_data", monkeypatch)

    moved = OmegaConf.create(OmegaConf.to_container(dataset_conf))
    moved.sources[0].data.paths = ["/scratch/slurm/42944131/40db6f679a66/p0.hdf5"]

    assert _hash(moved, "/scratch/slurm/42944131/40db6f679a66", monkeypatch) == local


def test_hash_ignores_the_data_dir(dataset_conf, monkeypatch):
    first = _hash(dataset_conf, "/data/ml_data", monkeypatch)

    assert _hash(dataset_conf, "/somewhere/else", monkeypatch) == first


def test_hash_ignores_the_results_dir(dataset_conf, monkeypatch):
    """`--prepared` carries scalers onto a worker whose results directory is new.

    `Configuration` fills a null `feature_scaling.save_path` with
    `ANALYSIS_ML_RESULTS_DIR/scalers`, so that key must stay out of the hash.
    """
    local = OmegaConf.create(OmegaConf.to_container(dataset_conf))
    local.sources[0].feature_scaling.save_path = "/data/ml_results/scalers"

    on_worker = OmegaConf.create(OmegaConf.to_container(dataset_conf))
    on_worker.sources[0].feature_scaling.save_path = "/scratch/slurm/43172369/4c43376d5733/output/results/scalers"

    assert _hash(on_worker, "/data/ml_data", monkeypatch) == _hash(local, "/data/ml_data", monkeypatch)


def test_hash_ignores_how_many_files_were_given(dataset_conf, monkeypatch):
    first = _hash(dataset_conf, "/data/ml_data", monkeypatch)

    fewer = OmegaConf.create(OmegaConf.to_container(dataset_conf))
    fewer.sources[0].data.paths = ["/data/ml_data/p0.hdf5", "/data/ml_data/p1.hdf5"]

    assert _hash(fewer, "/data/ml_data", monkeypatch) == first


def test_hash_still_separates_datasets(dataset_conf, monkeypatch):
    first = _hash(dataset_conf, "/data/ml_data", monkeypatch)

    other = OmegaConf.create(OmegaConf.to_container(dataset_conf))
    other.name = "typeIIseesaw_4L"

    assert _hash(other, "/data/ml_data", monkeypatch) != first


def test_hash_still_separates_scaling_settings(dataset_conf, monkeypatch):
    first = _hash(dataset_conf, "/data/ml_data", monkeypatch)

    other = OmegaConf.create(OmegaConf.to_container(dataset_conf))
    other.sources[0].feature_scaling.numer_scaler_type = "quantile"

    assert _hash(other, "/data/ml_data", monkeypatch) != first


def test_hash_still_separates_the_tree_key(dataset_conf, monkeypatch):
    first = _hash(dataset_conf, "/data/ml_data", monkeypatch)

    other = OmegaConf.create(OmegaConf.to_container(dataset_conf))
    other.sources[0].data.key = "SYS/physics"

    assert _hash(other, "/data/ml_data", monkeypatch) != first


def test_hash_still_separates_sources(dataset_conf, monkeypatch):
    first = _hash(dataset_conf, "/data/ml_data", monkeypatch)

    other = OmegaConf.create(OmegaConf.to_container(dataset_conf))
    other.sources.append({"name": "s1", "data": {"paths": [], "key": "NOSYS/physics"}})

    assert _hash(other, "/data/ml_data", monkeypatch) != first


def test_duplicate_source_names_raise(dataset_conf, monkeypatch):
    other = OmegaConf.create(OmegaConf.to_container(dataset_conf))
    other.sources.append(OmegaConf.to_container(other.sources[0]))

    with pytest.raises(ValueError, match="Duplicate source name"):
        _hash(other, "/data/ml_data", monkeypatch)


def test_hash_separates_the_folds(dataset_conf, monkeypatch):
    """Two folds train on different events, so they cannot share a scaler or a weights file."""
    first = OmegaConf.create(OmegaConf.to_container(dataset_conf))
    first.k_folding = {"current_fold": 0, "n_folds": 10}

    other = OmegaConf.create(OmegaConf.to_container(first))
    other.k_folding.current_fold = 1

    assert _hash(other, "/data/ml_data", monkeypatch) != _hash(first, "/data/ml_data", monkeypatch)


def test_a_config_without_folds_keeps_the_hash_it_always_had(dataset_conf, monkeypatch):
    """Adding the key unconditionally would invalidate every scaler and weights file on disk."""
    plain = _hash(dataset_conf, "/data/ml_data", monkeypatch)

    assert "k_folding" not in plain
