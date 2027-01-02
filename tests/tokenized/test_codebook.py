"""Tests of the codebook: the tempered bins, the values that a batch adds, the file, and a codebook given by its path."""

import logging
from argparse import Namespace
from pathlib import Path

import awkward as ak
import numpy as np
import pytest
import torch
import uproot
from f9columnar.utils.helpers import dump_pickle, load_pickle
from omegaconf import DictConfig, OmegaConf
from pytdigest import TDigest
from seesawml.models.tokenized.codebook import (
    Codebook,
    CodebookFit,
    _check_fields,
    _codebook_run,
    _sources_config,
    add_codebook,
    codebook_file,
    digest_edges,
)
from seesawml.models.tokenized.features import TokenSpec
from seesawml.training.batch import ModelInputs

from tests.dataset.test_quantiles import _config
from tests.filler import FillerCollate
from tests.tokenized.conftest import jet_tokens_config, tokens_config, toy_batch, toy_codebook, toy_jets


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
    assert np.all(np.diff(np.float32(edges)) > 0)  # a bin without width gives NaN in `BinTokens.place`


def test_a_batch_adds_the_values_of_its_objects(spec: TokenSpec, batch: ModelInputs) -> None:
    batch.modalities["jet"].columns["jet_pt"][0] = float("inf")
    fit = CodebookFit(spec)
    fit.update(batch)
    fit.update(batch)
    assert fit.digests["lep_phi"].weight == 2 * 6  # of the electrons and the muons
    assert fit.digests["jet_eta"].weight == 2 * 5
    assert fit.digests["jet_pt"].weight == 2 * 4
    assert fit.digests["met_pt"].weight == 2 * 3

    codebook = fit.codebook()
    assert set(codebook.edges) == set(toy_codebook().edges)
    assert codebook.categories == {"jet_tag": [0, 1, 2, 3, 5]}


def test_the_filler_of_a_batch_adds_nothing(spec: TokenSpec) -> None:
    add_filler = FillerCollate()
    add_filler(toy_batch())
    small = add_filler(toy_batch([2]))  # has the sizes of the batch before
    assert small.modalities["el"].columns["el_pt"].shape[0] > 2

    fit = CodebookFit(spec)
    fit.update(small)
    assert fit.digests["lep_pt"].weight == 2
    assert fit.digests["jet_pt"].weight == 0
    assert fit.categories == {"jet_tag": set()}


def test_a_source_without_a_field_adds_no_values() -> None:
    """All other sources fit it. A field without values in any source is an error."""
    fit = CodebookFit(TokenSpec.from_config(jet_tokens_config()))
    fit.update(toy_jets([4, 90], lean=True))
    assert fit.digests["part_deta"].weight == 94
    assert fit.digests["part_d0"].weight == fit.digests["jet_mass"].weight == 0
    assert fit.categories == {"part_charge": set()}
    with pytest.raises(RuntimeError, match="'jet_mass' needs two different finite values"):
        fit.codebook()

    fit.update(toy_jets([30, 20, 5]))
    assert fit.codebook().categories == {"part_charge": [-1, 0, 1]}


def test_a_feature_with_one_value_raises(spec: TokenSpec, batch: ModelInputs) -> None:
    batch.modalities["jet"].columns["jet_eta"] = torch.full((5,), 0.5)
    fit = CodebookFit(spec)
    fit.update(batch)
    with pytest.raises(RuntimeError, match="'jet_eta' needs two different finite values"):
        fit.codebook()


def test_a_codebook_reads_arrays_and_ignores_other_keys() -> None:
    codebook = toy_codebook()
    stored = {
        "edges": {name: np.asarray(values) for name, values in codebook.edges.items()},
        "categories": {name: np.asarray(values) for name, values in codebook.categories.items()},
        "centroids": {"jet_pt": np.zeros((3, 2))},
    }
    read = Codebook.from_dict(stored)
    assert read == codebook
    assert type(read.edges["jet_pt"][0]) is float and type(read.categories["jet_tag"][0]) is int
    assert Codebook.from_dict(codebook.to_dict()) == codebook


def _two_sources(tmp_path: Path, jet_pt: ak.Array) -> DictConfig:
    """Return the config of two sources with the same jets, `toy` and `lean`, and the pT of the jets as tokens."""
    cfg = _config(tmp_path, jet_pt, "varlen")
    zeros = np.zeros(len(jet_pt), dtype=np.int64)
    with uproot.recreate(tmp_path / "toy.root") as file:
        file["physics"] = {"jet_pt": jet_pt, "eventNumber": zeros, "y": zeros}

    toy = cfg.dataset_config.sources[0]
    toy.collate.modalities = {"jet": ["jet_pt"]}
    toy.collate.modalities_metadata = {"events": ["eventNumber", "y"]}
    toy.feature_scaling.quantiles_n_max = 150
    cfg.dataset_config.sources.append({**toy, "name": "lean", "id": 1})

    jets = {"name": "jet", "features": ["pt"], "modalities": {"jet": {"pt": "jet_pt"}}}
    cfg.backbone_config = {"backbone": {"tokens": {"bins": 8, "alpha": 1.0, "objects": [jets]}}}
    return cfg


def test_the_codebook_is_fitted_on_the_first_events_of_every_source(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    rng = np.random.default_rng(0)
    counts = rng.integers(0, 4, size=1000)
    values = rng.exponential(50.0, size=counts.sum()).astype(np.float32)
    n_objects = counts[:200].sum()  # two batches of 100 events
    values[n_objects:] += 1000.0
    cfg = _two_sources(tmp_path, ak.unflatten(values, counts))

    with caplog.at_level(logging.INFO):
        _codebook_run(cfg, Namespace(folds=None))
    assert any("Codebook of 400 events" in record.message for record in caplog.records)

    (path,) = (tmp_path / "scalers").glob("codebook_*.p")
    expected = np.quantile(values[:n_objects], np.linspace(0.0, 1.0, 9))
    np.testing.assert_allclose(load_pickle(str(path))["edges"]["jet_pt"], expected, rtol=0.05, atol=0.5)


def test_the_fields_that_a_source_lacks_are_logged(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    cfg = _two_sources(tmp_path, ak.Array([[10.0, 20.0], [], [30.0]]))
    tokens = cfg.backbone_config.backbone.tokens
    tokens.objects[0].features.append("charge")
    tokens.objects[0].modalities.jet.charge = "jet_charge"
    spec = TokenSpec.from_config(tokens)
    with pytest.raises(ValueError, match=r"\['jet\.jet_charge'\], but no source"):
        _check_fields(spec, _sources_config(cfg.dataset_config))

    caplog.clear()
    cfg.dataset_config.sources[0].collate.modalities.jet.append("jet_charge")
    with caplog.at_level(logging.WARNING):
        _check_fields(spec, _sources_config(cfg.dataset_config))
    (record,) = caplog.records
    assert "'lean' has no jet.jet_charge" in record.message

    cfg.dataset_config.sources[0].collate.modalities.tau = ["tau_pt"]
    with pytest.raises(ValueError, match=r"'toy': `collate\.modalities` declares \['tau'\]"):
        _check_fields(spec, _sources_config(cfg.dataset_config))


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
    codebook = Codebook(edges={"jet_pt": [25.0, 50.0, 100.0]}, categories={"jet_tag": [1, 2]})
    dump_pickle(str(tmp_path / "codebook.p"), codebook.to_dict())
    backbone = {"tokens": tokens_config(), "codebook": str(tmp_path / "codebook.p")}
    model_conf = OmegaConf.create({"backbone": backbone})

    add_codebook(model_conf, _dataset_config())
    assert OmegaConf.to_container(model_conf.backbone.codebook) == codebook.to_dict()

    # a checkpoint has the codebook in its config, and needs no file
    (tmp_path / "codebook.p").unlink()
    add_codebook(model_conf, OmegaConf.create({}))
    assert OmegaConf.to_container(model_conf.backbone.codebook) == codebook.to_dict()


def test_the_codebook_of_another_model_needs_the_fields_of_the_tokens_block(tmp_path: Path) -> None:
    dump_pickle(str(tmp_path / "codebook.p"), {"edges": {}, "categories": {}})
    backbone = {"tokens": tokens_config(), "codebook": str(tmp_path / "codebook.p")}
    dataset_conf = _dataset_config()
    dataset_conf.sources[0].collate = {"modalities": {"jet": ["jet_pt", "jet_eta", "jet_phi", "jet_e"]}}
    with pytest.raises(ValueError, match=r"'jet\.jet_ftag_quantile', .* no source lists them"):
        add_codebook(OmegaConf.create({"backbone": backbone}), dataset_conf)


def test_a_codebook_that_is_not_fitted_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANALYSIS_ML_RESULTS_DIR", str(tmp_path))
    model_conf = OmegaConf.create({"backbone": {"tokens": tokens_config()}})
    with pytest.raises(RuntimeError, match="Run `seesawml codebook`"):
        add_codebook(model_conf, _dataset_config())


def test_a_model_without_tokens_needs_no_codebook() -> None:
    model_conf = OmegaConf.create({"backbone": {"particle_attention": {}}})
    add_codebook(model_conf, OmegaConf.create({}))
    assert "codebook" not in model_conf.backbone
