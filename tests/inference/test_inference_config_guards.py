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

from typing import Any

import pytest
from seesawml.inference.onnx_export import _build_metadata
from seesawml.inference.wrapper import InferenceConfig, InferenceModality

_EMBEDDERS = {"evt": {"kind": "event", "fields": [{"name": "a"}]}}


def _raw(**kw):
    base = {"source_name": "run2", "task": "classification", "num_classes": 3}
    base.update(kw)
    return base


# --------------------------------------------------------------------------------------
# 1. unknown inference keys
# --------------------------------------------------------------------------------------


def test_typo_in_an_inference_key_raises() -> None:
    with pytest.raises(TypeError, match="composition_epsilon"):
        InferenceConfig.from_embedders(_EMBEDDERS, _raw(weight_task="weight_reg", composition_epsilon=1e-4))


@pytest.mark.parametrize("key", ["flat", "jagged"])
def test_from_embedders_rejects_explicit_modality_lists(key: str) -> None:
    """The modalities come from the embedders, an explicit list would be ignored without a word."""
    with pytest.raises(TypeError, match=key):
        InferenceConfig.from_embedders(_EMBEDDERS, _raw(**{key: []}))


def test_valid_composed_config_parses() -> None:
    cfg = InferenceConfig.from_embedders(_EMBEDDERS, _raw(weight_task="weight_reg", composition_eps=1e-3))
    assert cfg.weight_task == "weight_reg"
    assert cfg.composition_eps == 1e-3

    # without the keys there is no composition
    assert InferenceConfig.from_embedders(_EMBEDDERS, _raw()).weight_task is None


# --------------------------------------------------------------------------------------
# 2. metadata provenance
# --------------------------------------------------------------------------------------


def _meta(**kw) -> dict[str, Any]:
    cfg = InferenceConfig(
        source_name="run2",
        task="classification",
        flat=[InferenceModality(modality="evt", columns=["a"])],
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
    """Provenance: the sidecar must distinguish a composed from an uncomposed bundle."""
    assert _meta(**kwargs)["output"] == expected_output
