"""Tests of the codebook: the tempered bins, the values that a batch adds, the file, and a codebook given by its path."""

import math
from pathlib import Path

import numpy as np
import pytest
from f9columnar.utils.helpers import dump_pickle
from omegaconf import DictConfig, OmegaConf
from pytdigest import TDigest
from seesawml.models.autoregressive.generation.codebook import (
    _update,
    add_codebook,
    codebook_file,
    digest_edges,
    fit_edges,
)
from seesawml.models.autoregressive.generation.features import TokenSpec, event_features
from seesawml.models.autoregressive.generation.tokenizer import Codebook
from seesawml.training.batch import ModelInputs

from tests.generation.conftest import tokens_config


def _digest(x: np.ndarray) -> TDigest:
    digest = TDigest(compression=1000)
    digest.update(x)
    return digest


def _power_law() -> np.ndarray:
    return 25.0 * np.random.default_rng(0).random(1_000_000) ** (-1 / 3)  # dN/dx ~ x^-4 above 25


def test_alpha_one_gives_bins_with_equal_numbers_of_values() -> None:
    x = _power_law()
    edges = digest_edges(_digest(x), 64, 1.0)
    b = np.array([16, 32, 48])
    assert np.allclose(edges[b], np.quantile(x, b / 64), rtol=2e-3)


def test_alpha_half_follows_the_square_root_of_the_density() -> None:
    x = _power_law()
    edges = digest_edges(_digest(x), 256, 0.5)
    # p^(1/2) ~ x^-2 integrates to G(x) = (1/25 - 1/x) / (1/25 - 1/x_max)
    g = np.array([0.25, 0.5, 0.75, 0.875])
    expected = 1.0 / (1 / 25 - g * (1 / 25 - 1 / x.max()))
    assert np.allclose(edges[(g * 256).astype(int)], expected, rtol=0.03)


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
def test_many_equal_values_share_one_bin(alpha: float) -> None:
    rng = np.random.default_rng(1)
    edges = digest_edges(_digest(np.concatenate([np.zeros(300_000), rng.exponential(10.0, 700_000)])), 64, alpha)
    assert 60 <= len(edges) <= 65
    assert edges[0] == 0.0
    assert np.all(np.diff(edges) > 0)


def test_values_closer_than_float32_resolves_share_one_bin() -> None:
    rng = np.random.default_rng(1)
    x = np.concatenate([1.0 + 1e-8 * rng.random(400_000), rng.random(600_000)])
    edges = digest_edges(_digest(x), 256, 1.0)
    assert np.all(np.diff(np.float32(edges)) > 0)  # a bin without width gives NaN in `ValueEmbedding`


def test_values_that_are_all_equal_raise() -> None:
    with pytest.raises(ValueError, match="equal"):
        digest_edges(_digest(np.ones(1000)), 64, 0.5)


def test_a_batch_adds_the_values_of_its_objects(spec: TokenSpec, batch: ModelInputs) -> None:
    batch.modalities["jet"].columns["jet_pt"][0] = float("inf")
    digests: dict[str, TDigest] = {}
    categories: dict[str, set[int]] = {}
    for _ in range(2):
        _update(digests, categories, spec, event_features([batch], spec))

    assert digests["lep_phi"].weight == 2 * 3  # without the leading leptons, which are at 0
    assert digests["jet_eta"].weight == 2 * 5
    assert digests["jet_pt"].weight == 2 * 4
    assert digests["met_pt"].weight == 2 * 3
    assert categories == {"jet_tag": {0, 1, 2, 3, 5}, "n_jet": {0, 2, 3}}
    assert set(fit_edges(digests, spec)) == set(digests)


def test_the_phi_of_a_lone_lepton_gets_one_bin(batch: ModelInputs) -> None:
    """It is 0 in every event and never a token. With two leptons, a phi without values is an error."""
    cfg = tokens_config()
    cfg["objects"][0]["max_count"] = 1
    spec = TokenSpec.from_config(cfg)
    digests: dict[str, TDigest] = {}
    _update(digests, {}, spec, event_features([batch], spec))
    assert fit_edges(digests, spec)["lep_phi"] == [-math.pi, math.pi]
    with pytest.raises(RuntimeError, match="lep_phi"):
        fit_edges(digests, TokenSpec.from_config(tokens_config()))


def _dataset_config(name: str = "a") -> DictConfig:
    """Return the dataset config of one source, whose files nobody reads."""
    data = {"reader": "piles", "paths": ["a.hdf5"]}
    return OmegaConf.create({"sources": [{"name": name, "id": 0, "data": data}]})


def test_the_file_follows_the_dataset_and_the_tokens_block(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def path(bins: int, name: str) -> str:
        model_conf = OmegaConf.create({"backbone": {"tokens": {**tokens_config(), "bins": bins}}})
        return codebook_file(model_conf, _dataset_config(name))

    monkeypatch.setenv("ANALYSIS_ML_RESULTS_DIR", str(tmp_path))
    assert Path(path(16, "a")).parent == tmp_path / "scalers"
    assert path(16, "a") == path(16, "a")
    assert len({path(16, "a"), path(32, "a"), path(16, "b")}) == 3


def test_add_codebook_writes_the_codebook_into_the_config(tmp_path: Path) -> None:
    codebook = Codebook(edges={"jet_pt": [25.0, 50.0, 100.0]}, categories={"n_jet": [1, 2]})
    dump_pickle(str(tmp_path / "codebook.p"), codebook.to_dict())
    backbone = {"tokens": tokens_config(), "codebook": str(tmp_path / "codebook.p")}
    model_conf = OmegaConf.create({"classes": ["a", "b"], "backbone": backbone})

    add_codebook(model_conf, OmegaConf.create({}))
    assert OmegaConf.to_container(model_conf.backbone.codebook) == codebook.to_dict()
    assert model_conf.backbone.n_processes == 2

    # a checkpoint has the codebook in its config, and needs no file
    (tmp_path / "codebook.p").unlink()
    add_codebook(model_conf, OmegaConf.create({}))
    assert OmegaConf.to_container(model_conf.backbone.codebook) == codebook.to_dict()


def test_a_codebook_that_is_not_fitted_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANALYSIS_ML_RESULTS_DIR", str(tmp_path))
    model_conf = OmegaConf.create({"classes": ["a"], "backbone": {"tokens": tokens_config()}})
    with pytest.raises(RuntimeError, match="Run `seesawml codebook`"):
        add_codebook(model_conf, _dataset_config())


def test_a_model_without_tokens_needs_no_codebook() -> None:
    model_conf = OmegaConf.create({"classes": ["a"], "backbone": {"particle_attention": {}}})
    add_codebook(model_conf, OmegaConf.create({}))
    assert "codebook" not in model_conf.backbone
