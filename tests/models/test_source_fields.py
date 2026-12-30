"""One model for sources with different content.

A source has the fields that its `collate.modalities` lists, which can be fewer than the embedders read.
"""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from f9columnar.ml.collate import CollateConfig
from f9columnar.ml.scalers import CategoricalFeatureScaler, NumericalFeatureScaler
from f9columnar.ml.sources import FeatureScalingConfig, SourceConfig, SourceData, SourcesConfig
from omegaconf import DictConfig, OmegaConf
from seesawml.models.embeddings.composer import Composer, build_model_composer
from seesawml.models.embeddings.embedders import ParticleEmbedder
from seesawml.models.embeddings.scaler import check_source_fields, select_source_fields
from seesawml.training.batch import CombinedLayout, ModalityInputs, ModelInputs
from seesawml.utils.helpers import get_hash_key

_DATASET = OmegaConf.create({})

_NJETS = {"name": "njets", "kind": "categorical"}
_JET_PT = {"name": "jet_pt", "kind": "continuous", "transform": "standard"}
_JET_E = {"name": "jet_e", "kind": "continuous", "transform": "standard"}
_JET_ETA = {"name": "jet_eta", "kind": "continuous", "transform": "none"}
_MU_PT = {"name": "mu_pt", "kind": "continuous", "transform": "standard"}

_EMBEDDERS: dict[str, Any] = {
    "events": {"kind": "event", "fields": [_NJETS]},
    "muons": {"kind": "particle", "fields": [_MU_PT]},
    "jets": {"kind": "particle", "fields": [_JET_PT, _JET_E, _JET_ETA]},
}


def _source(name: str, save_path: Path, data: dict[str, dict[str, list[float]]]) -> SourceConfig:
    """A source that has only the columns of `data`, with their fits on disk."""
    for modality, columns in data.items():
        numer = NumericalFeatureScaler("standard", save_path=str(save_path), partial_fit=True)
        categ = CategoricalFeatureScaler("categorical", save_path=str(save_path))
        categ_names = [column for column in sorted(columns) if column == "njets"]
        numer_names = [column for column in sorted(columns) if column != "njets"]

        for scaler, names in ((numer, numer_names), (categ, categ_names)):
            if names:
                scaler.fit(np.array([columns[column] for column in names], dtype=np.float32).T)
                scaler.save(names, postfix=f"{name}_{modality}", extra_hash=get_hash_key(_DATASET))

    return SourceConfig(
        name,
        source_id=0,
        data=SourceData("root", []),
        collate_config=CollateConfig({modality: list(columns) for modality, columns in data.items()}),
        feature_scaling=FeatureScalingConfig("standard", "categorical", str(save_path)),
    )


def _model_conf(embedders: dict[str, Any]) -> DictConfig:
    return OmegaConf.create({"composer": {"dim": 8, "add_cls": False}, "embedders": embedders})


def _composer(embedders: dict[str, Any], sources: list[SourceConfig]) -> Composer:
    torch.manual_seed(0)
    composer, _ = build_model_composer(_model_conf(embedders), SourcesConfig(sources), _DATASET)
    assert composer is not None
    return composer.eval()


def _event_tokens(composer: Composer, source_name: str, njets: list[float]) -> torch.Tensor:
    """The token of one event per value of `njets`."""
    batch = ModelInputs({"events": ModalityInputs({"njets": torch.tensor(njets)})}, source_name=source_name)
    side = composer(batch).side
    assert side is not None
    return side.tokens[:, 0]


def _one_event(source_name: str, **columns: dict[str, list[float]]) -> ModelInputs:
    """One event with the objects of `columns`."""
    modalities: dict[str, ModalityInputs] = {}
    for name, values in columns.items():
        tensors = {field: torch.tensor(column) for field, column in values.items()}
        n_objects = len(next(iter(values.values())))
        modalities[name] = ModalityInputs(tensors, torch.tensor([0, n_objects], dtype=torch.int32))

    total = sum(int(modality.cu_seqlens[-1]) for modality in modalities.values() if modality.cu_seqlens is not None)
    combined = CombinedLayout(
        perm=torch.arange(total),
        cu_seqlens=torch.tensor([0, total], dtype=torch.int32),
        max_seqlen=total,
        num_pairs=total * (total + 1) // 2,
    )
    return ModelInputs(modalities, combined, source_name)


def test_a_category_has_one_vector_in_all_sources(tmp_path: Path) -> None:
    """The events of `2L` have two jets or more, so the fit of `2L` alone would give 2 the row that 0 has in `0L`."""
    sources = [
        _source("0L", tmp_path, {"events": {"njets": [0, 1, 2, 3]}}),
        _source("2L", tmp_path, {"events": {"njets": [2, 3, 4]}}),
    ]
    composer = _composer({"events": _EMBEDDERS["events"]}, sources)

    # 9 jets are in no fit, 0 and 4 jets are each in the fit of one source
    njets = [0.0, 1.0, 2.0, 3.0, 4.0, 9.0]
    tokens = _event_tokens(composer, "0L", njets)
    assert torch.equal(tokens, _event_tokens(composer, "2L", njets))
    assert len(tokens.unique(dim=0)) == len(njets)


def test_a_source_may_lack_fields_and_modalities(tmp_path: Path) -> None:
    """The jets of `lean` have no energy and no eta, so their tokens are the normed encodings of the scaled pT."""
    sources = [
        _source(
            "full",
            tmp_path,
            {
                "events": {"njets": [1, 2]},
                "muons": {"mu_pt": [20.0, 30.0]},
                "jets": {"jet_pt": [50.0, 60.0], "jet_e": [70.0, 90.0], "jet_eta": [0.5, 1.0]},
            },
        ),
        _source("lean", tmp_path, {"jets": {"jet_pt": [100.0, 300.0]}}),
    ]
    composer = _composer(_EMBEDDERS, sources)

    out = composer(_one_event("lean", jets={"jet_pt": [200.0, 400.0]}))
    jets = composer.embedders["jets"]
    assert isinstance(jets, ParticleEmbedder)
    # mean 200 and standard deviation 100 in the fit of `lean`
    encoded = jets.field_embed.encoders["jet_pt"](torch.tensor([[0.0], [2.0]]))
    torch.testing.assert_close(out.tokens, jets.field_embed.per_field_norm["jet_pt"](encoded))
    assert out.modality_ids.tolist() == [2, 2]
    assert out.side is None

    jet_columns = {"jet_pt": [55.0], "jet_e": [80.0], "jet_eta": [0.5]}
    out = composer(_one_event("full", muons={"mu_pt": [25.0]}, jets=jet_columns))
    assert out.modality_ids.tolist() == [1, 2]


def test_a_source_without_fits_next_to_one_with_fits(tmp_path: Path) -> None:
    embedders = {"muons": _EMBEDDERS["muons"], "jets": {"kind": "particle", "fields": [_JET_ETA]}}
    sources = [
        _source("scaled", tmp_path, {"muons": {"mu_pt": [20.0, 30.0]}}),
        _source("raw", tmp_path, {"jets": {"jet_eta": [0.5, 1.0]}}),
    ]
    composer = _composer(embedders, sources)
    assert composer(_one_event("raw", jets={"jet_eta": [0.5]})).tokens.shape == (1, 8)

    # no source has a fit, so the model has no scalers
    assert _composer({"jets": embedders["jets"]}, sources[1:]).nn_scalers is None


def test_select_source_fields_keeps_the_order_of_the_embedders(tmp_path: Path) -> None:
    source = _source(
        "lean", tmp_path, {"jets": {"jet_eta": [0.5, 1.0], "jet_pt": [1.0, 2.0]}, "events": {"met": [1.0]}}
    )
    selected = select_source_fields(_EMBEDDERS, source)
    assert selected == {"jets": {"kind": "particle", "fields": [_JET_PT, _JET_ETA]}}

    source.collate_config = None
    assert select_source_fields(_EMBEDDERS, source) == _EMBEDDERS


def test_check_source_fields(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    jets = {"jet_pt": [1.0, 2.0], "jet_e": [1.0, 2.0], "jet_eta": [1.0, 2.0]}
    full = _source("full", tmp_path, {"events": {"njets": [1, 2]}, "muons": {"mu_pt": [1.0, 2.0]}, "jets": jets})
    lean = _source(
        "lean", tmp_path, {"events": {"njets": [1, 2]}, "jets": {"jet_pt": [1.0, 2.0], "jet_eta": [1.0, 2.0]}}
    )

    with caplog.at_level(logging.WARNING):
        check_source_fields(_EMBEDDERS, SourcesConfig([full]))
        assert not caplog.records

        check_source_fields(_EMBEDDERS, SourcesConfig([full, lean]))

    (record,) = caplog.records
    assert "'lean' has no jets.jet_e, muons.mu_pt" in record.message

    with pytest.raises(ValueError, match=r"\['jets\.jet_e', 'muons\.mu_pt'\], but no source"):
        check_source_fields(_EMBEDDERS, SourcesConfig([lean]))

    taus = _source("taus", tmp_path, {"taus": {"tau_pt": [1.0, 2.0]}})
    with pytest.raises(ValueError, match=r"'taus'.*\['taus'\]"):
        check_source_fields(_EMBEDDERS, SourcesConfig([full, taus]))
