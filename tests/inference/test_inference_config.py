"""Unit tests for `InferenceConfig.from_embedders` / `infer_modalities_from_embedders`.

The exporter derives its per-modality I/O layout from `model_conf.embedders`
rather than from a hand-listed `flat:`/`jagged:` block. These tests pin
that contract: `kind: "event"` -> flat modality, `kind: "particle"` ->
jagged modality, declaration order is preserved, `modality_overrides`
applies only to particles, and unknown keys raise.
"""

from __future__ import annotations

from typing import Any

import pytest
from seesawml.inference.wrapper import (
    InferenceConfig,
    InferenceFlatModality,
    InferenceJaggedModality,
    infer_modalities_from_embedders,
)


def _embedders() -> dict[str, dict[str, Any]]:
    return {
        "events": {
            "kind": "event",
            "n_tokens": 1,
            "fields": [{"name": "nbjets"}, {"name": "ncjets"}, {"name": "nlightjets"}],
        },
        "met": {
            "kind": "event",
            "n_tokens": 1,
            "fields": [{"name": "met"}, {"name": "metphi"}, {"name": "metsig"}],
        },
        "jet": {
            "kind": "particle",
            "fields": [
                {"name": "jet_e"},
                {"name": "jet_pt"},
                {"name": "jet_eta"},
                {"name": "jet_phi"},
                {"name": "jet_ftag_quantile"},
            ],
        },
        "el": {
            "kind": "particle",
            "fields": [{"name": "el_pt"}, {"name": "el_eta"}, {"name": "el_phi"}],
        },
        "mu": {
            "kind": "particle",
            "fields": [{"name": "mu_pt"}, {"name": "mu_eta"}, {"name": "mu_phi"}],
        },
    }


def test_infer_partitions_by_kind_and_preserves_order() -> None:
    flat, jagged = infer_modalities_from_embedders(_embedders())

    assert [m.modality for m in flat] == ["events", "met"]
    assert flat[0].columns == ["nbjets", "ncjets", "nlightjets"]
    assert flat[1].columns == ["met", "metphi", "metsig"]

    assert [m.modality for m in jagged] == ["jet", "el", "mu"]
    assert jagged[0].columns == ["jet_e", "jet_pt", "jet_eta", "jet_phi", "jet_ftag_quantile"]
    # no overrides -> trailing column is a boolean valid mask, no ONNX rename
    for jm in jagged:
        assert jm.valid_type_field is None
        assert jm.valid_type_values is None
        assert jm.onnx_input is None


def test_modality_overrides_apply_only_to_particles() -> None:
    overrides = {
        "jet": {"valid_type_field": "jet_type", "valid_type_values": [2], "onnx_input": "X_jets"},
        "el": {"valid_type_field": "el_type", "valid_type_values": [2], "onnx_input": "X_electrons"},
    }

    _, jagged = infer_modalities_from_embedders(_embedders(), modality_overrides=overrides)

    by_name = {m.modality: m for m in jagged}
    assert by_name["jet"].valid_type_field == "jet_type"
    assert by_name["jet"].valid_type_values == [2]
    assert by_name["jet"].onnx_input == "X_jets"
    assert by_name["el"].onnx_input == "X_electrons"
    # mu has no override -> defaults
    assert by_name["mu"].valid_type_field is None
    assert by_name["mu"].onnx_input is None


def test_override_for_event_modality_raises() -> None:
    overrides = {"events": {"valid_type_field": "x", "valid_type_values": [1]}}
    with pytest.raises(ValueError, match="only applies to particle"):
        infer_modalities_from_embedders(_embedders(), modality_overrides=overrides)


def test_unknown_override_key_raises() -> None:
    overrides = {"jets": {"onnx_input": "X_jets"}}  # typo: should be "jet"
    with pytest.raises(ValueError, match="unknown embedders"):
        infer_modalities_from_embedders(_embedders(), modality_overrides=overrides)


def test_partial_valid_spec_raises() -> None:
    overrides = {"jet": {"valid_type_field": "jet_type"}}  # missing valid_type_values
    with pytest.raises(ValueError, match="must be set together"):
        infer_modalities_from_embedders(_embedders(), modality_overrides=overrides)


def test_unknown_kind_raises() -> None:
    bad = dict(_embedders())
    bad["weird"] = {"kind": "scalar", "fields": [{"name": "x"}]}
    with pytest.raises(ValueError, match="unsupported kind"):
        infer_modalities_from_embedders(bad)


def test_from_embedders_builds_full_config() -> None:
    inference_raw = {
        "source_id": 0,
        "source_name": "2L_Run2",
        "task": "ttHcc_classification",
        "num_classes": 9,
        "modality_overrides": {
            "jet": {"valid_type_field": "jet_type", "valid_type_values": [2], "onnx_input": "X_jets"},
        },
    }

    cfg = InferenceConfig.from_embedders(_embedders(), inference_raw)

    assert cfg.source_id == 0
    assert cfg.source_name == "2L_Run2"
    assert cfg.task == "ttHcc_classification"
    assert cfg.num_classes == 9
    assert [m.modality for m in cfg.flat] == ["events", "met"]
    assert [m.modality for m in cfg.jagged] == ["jet", "el", "mu"]

    by_name = {m.modality: m for m in cfg.jagged}
    assert by_name["jet"].onnx_input == "X_jets"
    assert by_name["jet"].valid_type_values == [2]
    assert isinstance(cfg.flat[0], InferenceFlatModality)
    assert isinstance(cfg.jagged[0], InferenceJaggedModality)


def test_from_embedders_requires_source_and_task() -> None:
    with pytest.raises(ValueError, match="source_id"):
        InferenceConfig.from_embedders(_embedders(), {})
