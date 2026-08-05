r"""Guards that turn silent composition failures into loud ones.

Two failure modes are pinned here, both of which previously produced a wrong artifact
with no error anywhere:

1. **Stale `weight_correction:` block.** The pre-flattening schema nested `weight_task`
   one level down. A parser that reads only top-level keys sees "no weight task", skips
   the composition entirely, and the ONNX export ships a plain-classifier graph labelled
   `probabilities` -- which the C++ consumer accepts. Physics-wrong, deployable.
2. **Composed metadata provenance.** A composed and an uncomposed export were
   byte-identical in the sidecar, so the artifact could not be audited after the fact.

The composed-export `num_classes: null` rejection is exporter-side and pinned in
`test_onnx_export.py`.
"""

import pytest

from seesawml.inference.onnx_export import ONNXMetadata, _build_metadata
from seesawml.inference.wrapper import InferenceConfig, InferenceFlatModality

_EMBEDDERS = {"evt": {"kind": "event", "fields": [{"name": "a"}]}}


def _raw(**kw):
    base = {"source_name": "run2", "task": "classification", "num_classes": 3}
    base.update(kw)
    return base


# --------------------------------------------------------------------------------------
# 1. unknown / removed inference keys
# --------------------------------------------------------------------------------------


def test_stale_weight_correction_block_raises() -> None:
    raw = _raw(
        weight_correction={
            "enabled": True,
            "classifier_task": "classification",
            "weight_task": "weight_reg",
            "eps": 1.0e-4,
            "mode": "full",
        }
    )
    with pytest.raises(ValueError, match="weight_correction"):
        InferenceConfig.from_dict(raw)


@pytest.mark.parametrize("key,value", [("focal_gamma", 2.0), ("focal_calibration", True)])
def test_removed_focal_keys_raise_rather_than_being_ignored(key, value) -> None:
    """A leftover focal key must not silently parse to a plain wrapper."""
    with pytest.raises(ValueError, match=key):
        InferenceConfig.from_dict(_raw(**{key: value}))


def test_typo_in_an_inference_key_raises() -> None:
    with pytest.raises(ValueError, match="composition_epsilon"):
        InferenceConfig.from_dict(_raw(weight_task="weight_reg", composition_epsilon=1e-4))


def test_from_embedders_applies_the_same_gate() -> None:
    with pytest.raises(ValueError, match="weight_correction"):
        InferenceConfig.from_embedders(_EMBEDDERS, _raw(weight_correction={"enabled": True}))


def test_from_dict_rejects_embedder_only_modality_overrides() -> None:
    with pytest.raises(ValueError, match="modality_overrides"):
        InferenceConfig.from_dict(_raw(modality_overrides={"jet": {"onnx_input": "X_jets"}}))


@pytest.mark.parametrize("key", ["flat", "jagged"])
def test_from_embedders_rejects_explicit_modality_lists(key: str) -> None:
    with pytest.raises(ValueError, match=key):
        InferenceConfig.from_embedders(_EMBEDDERS, _raw(**{key: []}))


def test_valid_composed_config_parses() -> None:
    cfg = InferenceConfig.from_dict(_raw(weight_task="weight_reg", composition_eps=1e-3, constant_wbar=False))
    assert cfg.weight_task == "weight_reg"
    assert cfg.composition_eps == 1e-3


# --------------------------------------------------------------------------------------
# 2. post-init validation
# --------------------------------------------------------------------------------------


def test_constant_wbar_without_weight_task_raises() -> None:
    with pytest.raises(ValueError, match="needs `weight_task`"):
        InferenceConfig(source_name="run2", task="classification", num_classes=3, constant_wbar=True)


@pytest.mark.parametrize("bad_eps", [0.0, -1.0e-4, float("nan"), float("inf")])
def test_non_positive_or_non_finite_composition_eps_raises(bad_eps: float) -> None:
    """`nan <= 0` is False -- the guard must demand finite AND positive."""
    with pytest.raises(ValueError, match="composition_eps must be finite and > 0"):
        InferenceConfig(
            source_name="run2", task="classification", num_classes=3, weight_task="weight_reg", composition_eps=bad_eps
        )


# --------------------------------------------------------------------------------------
# 3. metadata provenance
# --------------------------------------------------------------------------------------


def _meta(**kw) -> ONNXMetadata:
    cfg = InferenceConfig(
        source_name="run2",
        task="classification",
        flat=[InferenceFlatModality(modality="evt", columns=["a"])],
        **kw,
    )
    return _build_metadata(cfg, max_objects={}, class_labels={"sig": 0, "bkg": 1}, source_id=0)


@pytest.mark.parametrize(
    ("kwargs", "expected_output"),
    [
        pytest.param({"num_classes": 2, "weight_task": "weight_reg"}, "physical_posterior", id="composed"),
        pytest.param({"num_classes": 2}, "probabilities", id="plain"),
        pytest.param({"num_classes": None}, "logits", id="raw-logits"),
    ],
)
def test_export_output_labelling(kwargs: dict, expected_output: str) -> None:
    assert _meta(**kwargs).output == expected_output


def test_composed_export_records_the_composition_constants() -> None:
    """Provenance: the sidecar must distinguish a composed from an uncomposed bundle."""
    m = _meta(num_classes=2, weight_task="weight_reg", composition_eps=2.5e-4, constant_wbar=True)
    wc = m.to_dict()["weight_correction"]
    assert wc["method"] == "factorized_mean_weight"
    assert wc["classifier_task"] == "classification"
    assert wc["weight_task"] == "weight_reg"
    assert wc["composition_eps"] == 2.5e-4
    assert wc["constant_wbar"] is True


def test_uncomposed_export_omits_the_block() -> None:
    assert "weight_correction" not in _meta(num_classes=2).to_dict()


# --------------------------------------------------------------------------------------
# 4. constructor-specific keys: accepted-but-ignored is exactly the failure the gate exists for
# --------------------------------------------------------------------------------------


def test_from_dict_rejects_modality_overrides() -> None:
    """`modality_overrides` only means something when modalities come from an embedders
    block; `from_dict` never reads it, so it must be rejected, not silently dropped."""
    with pytest.raises(ValueError, match="modality_overrides"):
        InferenceConfig.from_dict(_raw(modality_overrides={"prt": {"onnx_input": "jets"}}))


def test_from_embedders_rejects_explicit_flat_jagged() -> None:
    """`from_embedders` derives the layout from the embedders block; an explicit
    `flat:`/`jagged:` pin would vanish silently without this gate."""
    with pytest.raises(ValueError, match="flat"):
        InferenceConfig.from_embedders(_EMBEDDERS, _raw(flat=[{"modality": "evt", "columns": ["a"]}]))
    with pytest.raises(ValueError, match="jagged"):
        InferenceConfig.from_embedders(_EMBEDDERS, _raw(jagged=[]))
