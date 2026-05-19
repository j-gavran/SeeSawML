# Exporting to ONNX

A model trained using SeeSawML can be exported to the ONNX format for interoperability with other frameworks and tools.

## Metadata

Alongside the `.onnx` file, a `_metadata.json` is saved automatically. This JSON is the contract between the Python training pipeline and C++ inference (made for TNAnalysis) - it contains everything needed to set up input buffers and interpret outputs without inspecting the ONNX graph.

!!! Example "Example metadata for a binary classification model"

    An example metadata file for a jagged (multi-collection) model, written with `sort_keys=True` so keys appear in alphabetical order:

    ```json
    {
      "class_labels": {
        "signal": 0,
        "background": 1
      },
      "feature_names": {
        "electrons": ["el_eta", "el_phi", "el_pt", "el_charge", "el_type"],
        "jets": ["jet_e", "jet_eta", "jet_phi", "jet_pt", "jet_type"],
        "muons": ["mu_eta", "mu_phi", "mu_pt", "mu_charge", "mu_type"],
      },
      "max_objects": {
        "electrons": 2,
        "jets": 5,
        "muons": 2,
        "taus": 2
      },
      "model_type": "jagged",
      "output": "probabilities"
    }
    ```

### Required fields

| Field | Type | Description |
|---|---|---|
| `model_type` | `"jagged"` | Always `"jagged"`. TNAnalysis's `MLManagerFactory` dispatches to `JaggedMLManager` based on this key. SeeSawML exports the flat slice (if any) through the same jagged pipeline as an `events` input. |
| `output` | `"probabilities"` or `"logits"` | `"probabilities"` means sigmoid/softmax is applied inside the ONNX graph. `"logits"` means raw model output. The jagged C++ path requires `"probabilities"`. |
| `class_labels` | `dict[str, int]` | Mapping from class name to output index. |
| `feature_names` | `dict[str, list[str]]` | Column names per input, in the exact order the model expects them. Keys are bare modality names (`jets`, `electrons`, `events`, ...) - the C++ side strips the `X_` prefix from each ONNX input tensor name to derive these. For jagged inputs the last entry is the type/valid field (configurable via `valid_type_field`, defaults to `"valid"`). |
| `max_objects` | `dict[str, int]` | Padding dimension per jagged input, keyed by the same bare modality name as `feature_names`. Omitted for pure-flat exports. |

!!! warning "Metadata key naming"
    The metadata dict keys (`jets`, `events`, ...) are *not* the ONNX input tensor names (`X_jets`, `X_events`, ...). TNAnalysis enumerates the ONNX session's inputs, strips the `X_` prefix from each tensor name, and uses the result as the lookup key into `feature_names` and `max_objects`. SeeSawML's `onnx_export.py` applies the same strip when writing the JSON so the two sides agree.

## C++ Inference in TNAnalysis

The exported `.onnx` model and `_metadata.json` can be used by TNAnalysis C++ code. The inference pipeline is in `src/fill/ml/`.

Export `ANALYSIS_MODELS_DIR` to point to the directory containing the `.onnx` and `_metadata.json` files:

```bash
export ANALYSIS_MODELS_DIR=/path/to/models/onnx_export
```

The C++ code resolves files by convention from the model name:

- `$ANALYSIS_MODELS_DIR/<model_name>.onnx`
- `$ANALYSIS_MODELS_DIR/<model_name>_metadata.json`

In the Python analysis job config (subclass of `JobConfigBase`), set the model name as a class attribute:

```python
class JobConfig(JobConfigBase):
    # Signal/background classifier (flat or jagged - auto-detected from metadata)
    # For multiclass models, also use `binaryClassifierModel` since there is no other dedicated attribute for multiclass models
    binaryClassifierModel = "sigBkgClassifier_ParticleTransformer_Mon_Mar_30_20_28_10_2026_jagged"
```

This is an optional attribute - omit it (or set to `None`) to disable ML inference. Setting it causes `useML()` to return `true` in the C++ job, which initializes the ONNX Runtime environment and loads the models.
