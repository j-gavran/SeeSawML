# Exporting to ONNX

A model trained using SeeSawML can be exported to the ONNX format for interoperability with other frameworks and tools.

## Metadata

Alongside the `.onnx` file, a `_metadata.json` is saved automatically. This JSON is the contract between the Python training pipeline and C++ inference (made for TNAnalysis) - it contains everything needed to set up input buffers and interpret outputs without inspecting the ONNX graph.

Each export bundle is single-source and single-task. The `source_name`, `source_id`, `task_name`, and per-class `training_yields` are made from the choice you make in the inference config (see [the inference config reference](../config/inference.md)).

!!! Example "Example metadata for a multiclass classification model"

    A real metadata file:

    ```json
    {
      "class_labels": {
        "ttH_bb": 1,
        "ttH_cc": 0,
        "ttZ_bb": 3,
        "ttZ_cc": 2,
        "ttbar_bb_HF1b1B": 4,
        "ttbar_bb_HF2bNo1B": 5,
        "ttbar_enhanced_HF1c1C": 6,
        "ttbar_enhanced_HF2cNo1C": 7,
        "ttbar_enhanced_HFlight": 8
      },
      "commit_hash": "0b8809688841c2ab2b174ca84a1b9f99f86d0a50",
      "feature_names": {
        "electrons": ["el_pt", "el_eta", "el_phi", "el_charge", "el_type"],
        "events": ["met", "metphi"],
        "jets": ["jet_e", "jet_pt", "jet_eta", "jet_phi", "jet_ftag_quantile", "jet_type"],
        "muons": ["mu_pt", "mu_eta", "mu_phi", "mu_charge", "mu_type"]
      },
      "framework": "SeeSawML",
      "max_objects": {
        "electrons": 2,
        "jets": 15,
        "muons": 2
      },
      "model_type": "jagged",
      "output": "probabilities",
      "source_id": 0,
      "source_name": "2L_Run2",
      "task_name": "classification",
      "training_yields": {
        "ttH_bb": 372.1073839664459,
        "ttH_cc": 11.997755393385887,
        "ttZ_bb": 154.82524871826172,
        "ttZ_cc": 77.52138340473175,
        "ttbar_bb_HF1b1B": 10623.7260055542,
        "ttbar_bb_HF2bNo1B": 6335.300331115723,
        "ttbar_enhanced_HF1c1C": 14882.081169128418,
        "ttbar_enhanced_HF2cNo1C": 4658.635496139526,
        "ttbar_enhanced_HFlight": 30835.489212036133
      }
    }
    ```

### Required fields

| Field | Type | Description |
|---|---|---|
| `model_type` | `"jagged"` | Always `"jagged"`. TNAnalysis's `MLManagerFactory` dispatches to `JaggedMLManager` based on this key. SeeSawML exports the flat slice (if any) through the same jagged pipeline as an `events` input. |
| `output` | `"probabilities"`, `"logits"`, `"physical_posterior"`, or `"signal_score"` | `"probabilities"` means sigmoid/softmax is applied inside the ONNX graph; `"logits"` is raw model output. `"physical_posterior"` and `"signal_score"` are the [MC-weight-corrected](weight_correction.md) outputs (see [Weight-correction provenance](#weight-correction-provenance)). The jagged C++ path requires `"probabilities"`. |
| `class_labels` | `dict[str, int]` | Mapping from class name to output index. |
| `feature_names` | `dict[str, list[str]]` | Column names per input, in the exact order the model expects them. Keys are bare modality names (`jets`, `electrons`, `events`, ...) - the C++ side strips the `X_` prefix from each ONNX input tensor name to derive these. For jagged inputs the last entry is the type/valid field (configurable via `valid_type_field`, defaults to `"valid"`). |
| `max_objects` | `dict[str, int]` | Padding dimension per jagged input, keyed by the same bare modality name as `feature_names`. Omitted for pure-flat exports. |

### Source, task, and framework fields

These fields pin the single source and task the bundle was exported for, plus enough provenance to trace it back to a training run. They are written when available and omitted otherwise.

| Field | Type | Description |
|---|---|---|
| `source_name` | `str` | The source the bundle was exported for, taken from `inference.source_name`. Every bundle is single-source. |
| `source_id` | `int` | The id-keyed source index resolved for `source_name`. This is the value the model was conditioned on at inference (drives source FiLM and the additive source table). |
| `task_name` | `str` | The task the bundle was exported for, taken from `inference.task`. Every bundle is single-task. |
| `training_yields` | `dict[str, float]` | Per-class MC training yields (sum of weights) for `source_name` only, keyed by class name. Frozen into the checkpoint at training time. Present only for classification tasks that carry yields. |
| `commit_hash` | `str` | Git commit of the SeeSawML checkout that produced the export. |
| `framework` | `"SeeSawML"` | Always `"SeeSawML"`. Identifies the producing framework. |

!!! warning "Metadata key naming"
    The metadata dict keys (`jets`, `events`, ...) are *not* the ONNX input tensor names (`X_jets`, `X_events`, ...). TNAnalysis enumerates the ONNX session's inputs, strips the `X_` prefix from each tensor name, and uses the result as the lookup key into `feature_names` and `max_objects`. SeeSawML's `onnx_export.py` applies the same strip when writing the JSON so the two sides agree.

## Weight-correction provenance

When the export bakes in the [factorized MC-weight correction](weight_correction.md), the graph output is one of two things rather than raw classifier probabilities:

- `output: physical_posterior` — the full composed posterior $\pi(k\mid x)$, shape $(B, K)$ (one probability per class);
- `output: signal_score` — the signal classes' probabilities summed into a single signal-vs-background discriminant $\sum_{k\in\text{signal}}\pi(k\mid x)$, shape $(B, 1)$ (the "sum the signal nodes" score used for a cut or a limit fit).

The ONNX input is still **features-only** — no MC weight, no label — because the weight head is internal to the graph.

Since the output tensor name is unchanged, a consumer tells a composed posterior from raw probabilities by reading the `weight_correction` block that `onnx-export` **automatically writes** into the sidecar for corrected exports:

| Field | Type | Description |
|---|---|---|
| `method` | `"factorized_mc_weight"` | Identifies the correction. |
| `mode` | `"full"` or `"const_z"` | The composition mode baked into the graph. |
| `classifier_task` | `str` | The $q(k\mid x)$ head whose classes are the $K$ output columns. |
| `weight_task` | `str` or `null` | The `mean_weight_regression` head. `null` in `const_z` (the weight head is not evaluated). |
| `eps` | `float` | Inference floor factor ($\bar w_k \leftarrow \max(\bar w_k, \varepsilon Z_k)$). |
| `standardize_by_z` | `bool` | Whether the weight head was trained on the $W / Z_k$ target. |
| `z_per_class` | `list[float]` | The per-class $Z_k$ baked into the graph. |

!!! note "Class labels come from the classifier task"
    For a composed export the `class_labels` and the file-name suffix are taken from the `classifier_task` — its classes are the $K$ columns of the composed posterior. The `signal_mask` used by `signal_score` is **not** serialized into the metadata.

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
