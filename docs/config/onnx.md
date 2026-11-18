# Exporting to ONNX

A model trained using SeeSawML can be exported to the ONNX format for interoperability with other frameworks and tools.


## Metadata

Alongside the `.onnx` file, a `_metadata.json` is saved automatically. This JSON is the contract between the Python training pipeline and C++ inference (made for TNAnalysis) - it contains everything needed to set up input buffers and interpret outputs without inspecting the ONNX graph.

Each export bundle is single-source and single-task. The `source_name`, `source_id`, `task_name`, and per-class `training_yields` are made from the choice you make in the inference config (see [the inference config reference](inference.md)).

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

### Required Fields

| Field | Type | Description |
|---|---|---|
| `model_type` | `"jagged"` | Always `"jagged"`. TNAnalysis's `MLManagerFactory` dispatches to `JaggedMLManager` based on this key. SeeSawML exports the flat slice (if any) through the same jagged pipeline as an `events` input. |
| `output` | `"probabilities"`, `"logits"`, or `"physical_posterior"` | `"probabilities"` means sigmoid/softmax is applied inside a plain-classifier graph; `"logits"` is raw model output; `"physical_posterior"` means the graph contains the weight-head composition and its `probs` tensor is already the physical posterior. The jagged C++ path accepts `"probabilities"` and `"physical_posterior"`. |
| `class_labels` | `dict[str, int]` | Mapping from class name to output index. |
| `feature_names` | `dict[str, list[str]]` | Column names per input, in the exact order the model expects them. Keys are bare modality names (`jets`, `electrons`, `events`, ...) - the C++ side strips the `X_` prefix from each ONNX input tensor name to derive these. For jagged inputs the last entry is the type/valid field (configurable via `valid_type_field`, defaults to `"valid"`). |
| `max_objects` | `dict[str, int]` | Padding dimension per jagged input, keyed by the same bare modality name as `feature_names`. Omitted for pure-flat exports. |

### Source, Task, and Framework Fields

These fields pin the single source and task the bundle was exported for, plus enough provenance to trace it back to a training run. They are written when available and omitted otherwise.

| Field | Type | Description |
|---|---|---|
| `source_name` | `str` | The source the bundle was exported for, taken from `inference.source_names`. Every bundle is single-source. |
| `source_label` | `str` | The label of the source in `inference.source_names`, the source name itself when `source_names` is a list. The export and `seesawml rucio-model-upload` name the files with it. |
| `source_id` | `int` | The id-keyed source index resolved for `source_name`. This is the value the model was conditioned on at inference (drives the additive source table). |
| `task_name` | `str` | The task the bundle was exported for, taken from `inference.task`. Every bundle is single-task. |
| `training_yields` | `dict[str, float]` | Per-class MC training yields (sum of weights) for `source_name` only, keyed by class name. Frozen into the checkpoint at training time. Present only for classification tasks that carry yields. |
| `commit_hash` | `str` | Git commit of the SeeSawML checkout that produced the export. |
| `framework` | `"SeeSawML"` | Always `"SeeSawML"`. Identifies the producing framework. |

### Composed-Posterior Provenance

A composed export additionally carries a `weight_correction` object recording the
composition settings, so a composed and an uncomposed bundle can be told apart from the
metadata file alone. The C++ scorer does not need it to execute the graph.

| Field | Type | Description |
|---|---|---|
| `weight_correction.method` | `"factorized_mean_weight"` | Identifies $\pi(k\mid x)\propto\bar w_k(x)q(k\mid x)$. |
| `weight_correction.classifier_task` | `str` | Classifier head whose logits are composed. |
| `weight_correction.weight_task` | `str` | Bound `mean_weight_regression` or `mdn_weight_regression` task. |
| `weight_correction.composition_eps` | `float` | Conditional-mean floor factor. |
| `weight_correction.z_per_class` | `list[float]` | The mean MC weight of each class in the exported source, $Z_{sk} = \mathbb{E}[W \mid s, k]$, in the order of `class_labels`. The graph multiplies it into the weight head, so `probs[k] / z_per_class[k]` weights each class by its number of training events instead of its yield. Only for a `mean_weight_regression` head. |

!!! warning "Metadata key naming"
    The metadata dict keys (`jets`, `events`, ...) are *not* the ONNX input tensor names (`X_jets`, `X_events`, ...). TNAnalysis enumerates the ONNX session's inputs, strips the `X_` prefix from each tensor name, and uses the result as the lookup key into `feature_names` and `max_objects`. SeeSawML's `onnx_export.py` applies the same strip when writing the JSON so the two sides agree.

!!! note "MC-weighted models export the physical posterior directly"
    For MC-weighted models the graph contains the [composed posterior](inference.md#composed-posterior), so the `probs` tensor is directly the physical posterior and metadata `output` is `physical_posterior`.

## C++ Inference in TNAnalysis

The exported `.onnx` model and `_metadata.json` can be used by TNAnalysis C++ code. The inference pipeline is in `src/fill/ml/`.

Export `ANALYSIS_MODELS_DIR` to point to the directory containing the `.onnx` and `_metadata.json` files:

```bash
export ANALYSIS_MODELS_DIR=/path/to/models/onnx_export
```

The C++ code resolves files by convention from the model name:

- `$ANALYSIS_MODELS_DIR/<model_name>.onnx`
- `$ANALYSIS_MODELS_DIR/<model_name>_metadata.json`

In the Python analysis job config (subclass of `JobConfigBase`), set the model name as the class attribute
`classifierModel` (TNAnalysis rejects the old name `binaryClassifierModel`). Flat or jagged, binary or multiclass is
read from the metadata:

```python
class JobConfig(JobConfigBase):
    # one model
    classifierModel = "sigBkgClassifier_ParticleTransformer_Mon_Mar_30_20_28_10_2026_jagged"
```

A k-fold training gives one model per fold. List them all, TNAnalysis places each by the `fold` of its metadata and
scores every event with the fold that held its bucket out. A dictionary by run gives the models of Run 2 and Run 3
separately, `None` for a run without models:

```python
class JobConfig(JobConfigBase):
    classifierModel = {"Run2": [f"myClassifier_fold{k}" for k in range(10)], "Run3": None}
```

TNAnalysis gives an event its bucket with `EventReader::eventModulo`, a hash of the event number and the MC sample
identifier, not `eventNumber % n_folds`. The folds of a model that runs in TNAnalysis must hold out the same events:
split its piles and score its plots with [`EventModuloProcessor`](dataset.md#eventmoduloprocessor).

This is an optional attribute - omit it (or set to `None`) to disable ML inference. Setting it causes `useML()` to return `true` in the C++ job, which initializes the ONNX Runtime environment and loads the models.
