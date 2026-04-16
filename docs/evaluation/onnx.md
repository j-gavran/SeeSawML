# Exporting to ONNX

A model trained using SeeSawML can be exported to the ONNX format for interoperability with other frameworks and tools.

## Configuration

ONNX export settings live in the `onnx_export_config` section of your model configuration YAML (e.g. `model_config/<your_model>.yaml`):

```yaml
onnx_export_config:
  checkpoint_path: null   # absolute path to .ckpt file (optional)
  output_dir: null        # output directory (default: $ANALYSIS_ML_MODELS_DIR/onnx_export)
  timestamp: null         # custom timestamp for the output filename
  name_suffix: null       # additional suffix for the output filename
  output_probabilities: false  # true = sigmoid/softmax probabilities, false = raw logits
  focal_calibration: null      # null = honour training_config.loss.focal_calibration; true/false = force

  # Per-collection type field config for computing valid masks at inference time.
  # The ONNX model expects the type field as the last column of each collection
  # input and computes the valid mask internally. Uses the same format as the
  # HDF5 converter config (type_field + valid_type_values).
  valid_type_fields:
    jets:
      type_field: jet_type
      values: [2]           # Tight jets
    electrons:
      type_field: el_type
      values: [2]           # Tight electrons
    muons:
      type_field: mu_type
      values: [2]           # Tight muons
```

If `checkpoint_path` is not set, the export will resolve the checkpoint from `load_checkpoint` at the top of the model config, using `training_config.model_save_path` (or `$ANALYSIS_ML_MODELS_DIR/checkpoints` by default) as the directory.

If `valid_type_fields` is not set, the ONNX wrapper treats the last column of each collection as a pre-computed boolean valid mask.

## Running the export

To convert a checkpoint to ONNX, run the `onnx_signal` or `onnx_fakes` command after setting up your model config.

The model type (flat or jagged) is auto-detected from the checkpoint. The exported `.onnx` file and accompanying metadata JSON are saved to the output directory.

To inspect the exported model graph, upload the `.onnx` file to [Netron](https://netron.app/).

!!! Note "Particle Transformer Pairwise Export"

    For Particle Transformer models, ONNX export automatically enables an ONNX-compatible pairwise path for the pairwise calculator and embedder. This switches the implementation from triangular indexing to full `N x N` broadcasting so the graph is traceable by ONNX, while keeping the numerics matched to the default eager-mode path.

## Focal-loss posterior calibration in the ONNX graph

Models trained with `multiclass_focal` or `sigmoid_focal` losses produce systematically *underconfident* probabilities — the population minimiser of the focal risk is **not** the Bayes posterior. The fix is the analytic Psi^gamma map from Charoenphakdee et al. ([arXiv:2011.09172](https://arxiv.org/abs/2011.09172)), which maps the focal-loss outputs back to true class posteriors using only standard tensor ops (so it traces cleanly into ONNX).

Opt in by setting the flag in the model config's loss block:

```yaml
training_config:
  loss:
    loss_name: multiclass_focal
    focal_calibration: true            # opt-in: bake Psi^gamma into the ONNX graph
    loss_params:
      gamma: 2.0                        # optional; defaults to 2.0 (must match training)
```

When the flag is true and the loss is focal, `onnx_signal` automatically wraps the model so the exported graph emits Bayes-calibrated probabilities. The metadata JSON gains a `focal_calibration` block recording `{"applied": true, "gamma": <gamma>}` so downstream consumers (TNAnalysis, validation scripts) have an explicit audit trail.

The behaviour is overridable from `onnx_export_config`:

| `onnx_export_config.focal_calibration` | Effect |
|---|---|
| `null` (default) | Honour the `training_config.loss.focal_calibration` flag baked into the checkpoint. |
| `true` | Force the correction on. Errors out if the loss isn't focal or `output_probabilities` is `false`. |
| `false` | Skip the correction even if the flag is set. |

!!! Warning "Probability output is required"

    The Psi^gamma correction acts on probabilities, not logits — the export will refuse to combine `focal_calibration` with `output_probabilities: false`. Argmax (and therefore accuracy) is invariant under the correction, so a missing correction silently degrades calibration without changing classification metrics.

## Metadata

Alongside the `.onnx` file, a `_metadata.json` is saved automatically. This JSON is the contract between the Python training pipeline and C++ inference (made for TNAnalysis) - it contains everything needed to set up input buffers and interpret outputs without inspecting the ONNX graph.

!!! Example "Example Metadata for a Binary Classification Model"

    An example metadata file for a jagged (multi-collection) model:

    ```json
    {
    "model_type": "jagged",
    "output": "probabilities",
    "inputs": ["X_electrons", "X_jets", "X_muons", "X_taus"],
    "class_labels": {
        "signal": 0,
        "background": 1
    },
    "feature_names": {
        "electrons": ["el_eta", "el_phi", "el_pt", "el_charge", "el_type"],
        "jets": ["jet_e", "jet_eta", "jet_phi", "jet_pt", "jet_type"],
        "muons": ["mu_eta", "mu_phi", "mu_pt", "mu_charge", "mu_type"],
        "taus": ["tau_eta", "tau_phi", "tau_pt", "tau_charge", "tau_nTracks", "tau_type"]
    },
    "max_objects": {
        "electrons": 2,
        "jets": 5,
        "muons": 2,
        "taus": 2
    }
    }
    ```

!!! Info "Metadata Fields"

    | Field | Type | Description |
    |---|---|---|
    | `model_type` | `"flat"` or `"jagged"` | Whether the model expects a single 2D input or multiple 3D collections. |
    | `output` | `"probabilities"` or `"logits"` | `"probabilities"` means sigmoid/softmax is applied inside the ONNX graph; `"logits"` means raw model output. |
    | `inputs` | `list[str]` | Ordered ONNX input tensor names (e.g. `["X"]` for flat, `["X_electrons", "X_jets"]` for jagged). C++ creates one buffer per name. |
    | `class_labels` | `dict[str, int]` | Mapping from class name to output index. |
    | `feature_names` | `dict[str, list[str]]` | Column names per collection in the exact order the model expects them. C++ fills input tensors by matching branch names to this list. For jagged models the last entry is the `valid` field (boolean mask). |
    | `max_objects` | `dict[str, int]` or `null` | Padding dimension per collection (jagged models only). |
    | `scaling` | `dict` or `null` | Always `null` when scaling is embedded via `NNDatasetScaler` — C++ passes raw features directly. |
    | `custom_groups` | `dict[str, list[str]]` or `null` | Class groupings for computing aggregated scores (e.g. `{"ttH": ["ttH_bb", "ttH_cc"]}`). |
    | `met_indices` | `{"pt": int, "phi": int}` or `null` | Indices into the `X_events` tensor for MET pt and phi. Only present when the model uses MET injection.
    | `focal_calibration` | `{"applied": true, "gamma": float, "reference": str}` or `null` | When non-null, the ONNX graph already applies the Psi^gamma focal-loss posterior correction. Downstream code must **not** apply it again. |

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
