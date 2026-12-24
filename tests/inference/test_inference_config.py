"""Unit tests for `InferenceConfig.from_embedders` / `infer_modalities_from_embedders`.

The exporter derives its per-modality I/O layout from `model_conf.embedders`
rather than from a hand-listed `flat:`/`jagged:` block. These tests pin
that contract: `kind: "event"` -> flat modality, `kind: "particle"` ->
jagged modality, declaration order is preserved, and unknown keys raise.
"""

from __future__ import annotations

from typing import Any

import pytest
from seesawml.inference.wrapper import InferenceConfig, infer_modalities_from_embedders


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
    }

    cfg = InferenceConfig.from_embedders(_embedders(), inference_raw)

    assert cfg.source_id == 0
    assert cfg.source_name == "2L_Run2"
    assert cfg.task == "ttHcc_classification"
    assert cfg.num_classes == 9
    assert [m.modality for m in cfg.flat] == ["events", "met"]
    assert [m.modality for m in cfg.jagged] == ["jet", "el", "mu"]


def test_from_embedders_requires_source_and_task() -> None:
    with pytest.raises(TypeError, match="'source_name' and 'task'"):
        InferenceConfig.from_embedders(_embedders(), {})
