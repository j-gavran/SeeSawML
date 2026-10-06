r"""Guards that turn silent composition failures into loud ones.

Two failure modes are pinned here, both of which previously produced a wrong artifact
with no error anywhere:

1. **Unknown inference keys.** A key the wrapper does not know raises instead of being
   ignored, so a mistyped composition key cannot silently export a plain classifier.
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
# 1. unknown inference keys
# --------------------------------------------------------------------------------------


def test_typo_in_an_inference_key_raises() -> None:
    with pytest.raises(ValueError, match="composition_epsilon"):
        InferenceConfig.from_dict(_raw(weight_task="weight_reg", composition_epsilon=1e-4))


def test_from_embedders_applies_the_same_gate() -> None:
    with pytest.raises(ValueError, match="composition_epsilon"):
        InferenceConfig.from_embedders(_EMBEDDERS, _raw(weight_task="weight_reg", composition_epsilon=1e-4))


def test_from_dict_rejects_embedder_only_modality_overrides() -> None:
    with pytest.raises(ValueError, match="modality_overrides"):
        InferenceConfig.from_dict(_raw(modality_overrides={"jet": {"onnx_input": "X_jets"}}))


@pytest.mark.parametrize("key", ["flat", "jagged"])
def test_from_embedders_rejects_explicit_modality_lists(key: str) -> None:
    with pytest.raises(ValueError, match=key):
        InferenceConfig.from_embedders(_EMBEDDERS, _raw(**{key: []}))


def test_valid_composed_config_parses() -> None:
    cfg = InferenceConfig.from_dict(_raw(weight_task="weight_reg", composition_eps=1e-3))
    assert cfg.weight_task == "weight_reg"
    assert cfg.composition_eps == 1e-3


# --------------------------------------------------------------------------------------
# 2. metadata provenance
# --------------------------------------------------------------------------------------


def _meta(z_per_class: list[float] | None = None, **kw) -> ONNXMetadata:
    cfg = InferenceConfig(
        source_name="run2",
        task="classification",
        flat=[InferenceFlatModality(modality="evt", columns=["a"])],
        **kw,
    )
    return _build_metadata(cfg, max_objects={}, class_labels={"sig": 0, "bkg": 1}, source_id=0, z_per_class=z_per_class)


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
    m = _meta(num_classes=2, weight_task="weight_reg", composition_eps=2.5e-4)
    wc = m.to_dict()["weight_correction"]
    assert wc["method"] == "factorized_mean_weight"
    assert wc["classifier_task"] == "classification"
    assert wc["weight_task"] == "weight_reg"
    assert wc["composition_eps"] == 2.5e-4


def test_uncomposed_export_omits_the_block() -> None:
    assert "weight_correction" not in _meta(num_classes=2).to_dict()


def test_composed_export_records_the_class_means() -> None:
    wc = _meta(z_per_class=[0.5, 2.0], num_classes=2, weight_task="weight_reg").to_dict()["weight_correction"]
    assert wc["z_per_class"] == [0.5, 2.0]


def test_composed_export_without_class_means_omits_them() -> None:
    """An MDN head has no class means, its scale is `median|W|`."""
    wc = _meta(num_classes=2, weight_task="weight_reg").to_dict()["weight_correction"]
    assert "z_per_class" not in wc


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
