# Exporting to ONNX

[`seesawml onnx-export`](../start/run.md#seesawml-onnx-export) writes a trained model as an ONNX graph for one source
and one task, with a `_metadata.json` file next to it. [`backbone_config.inference`](inference.md) says what goes into
the graph. TNAnalysis runs the graph in its C++ event loop.

## The graph

The graph has the interface of a [SALT](https://gitlab.cern.ch/aft/algorithms/salt) graph, so
TNAnalysis runs SeeSawML and SALT models with the same code. The graph scores one event.

| Input | Shape | Holds |
|---|---|---|
| `event_features` | `(1, F)` | The columns of every event modality, one modality after the other, in the order of the config. A model without event modalities has no event input. |
| `<object>_features` | `(n, F)` | The `n` objects of one particle modality, one row per object. `n` is a dynamic axis named `n_<modality>`, and it can be 0. |

The object input takes its name from the modality, without a trailing `s`: `jet` and `jets` both give `jet_features`,
`el` gives `el_features`. The columns are those of the modality's embedder, in their order. An
event without objects of a modality feeds a `(0, F)` tensor. The graph needs no padding, no mask and no type column.

The graph gives one output per class. Each output is one float, a tensor of rank 0, named by the class label. The
outputs follow the index order of the classes. What the value is depends on the [`inference`](inference.md) block:

- with `num_classes`, the probability of the class;
- with `num_classes` and `weight_task`, the physical posterior of the class, see
  [composed posterior](inference.md#composed-posterior);
- without `num_classes`, the logit of the class.

!!! example "The graph of the Type-II 2L model"

    Inputs: `event_features (1, 6)`, `jet_features (n_jet, 5)`, `el_features (n_el, 4)`, `mu_features (n_mu, 4)`
    and `tau_features (n_tau, 4)`. Outputs: `signal_500`, `signal_600`, ..., `ttbar` and `Zjets`, 20 floats.

The graph does not cap the number of objects. To cap them, set
[`composer.expected_max_tokens`](features.md#composer). The metadata then gives the cap of each input as `max_objects`.
Without a cap, the graph gets all selected objects.

## Metadata

The `_metadata.json` file tells TNAnalysis how to fill the inputs and what the outputs mean, without a look into the
graph. The keys of `feature_names` and `max_objects` are the names of the graph inputs.

!!! example "Metadata of the Type-II 2L model"

    The file of fold 0 and Run 2, shortened to three of its 20 classes:

    ```json
    {
      "backbone": "ParticleTransformer",
      "class_labels": {"signal_500": 0, "signal_2000": 15, "Zjets": 19},
      "commit_hash": "79223f72540596a8759a7d1982ba67c352286137",
      "feature_names": {
        "el_features": ["el_pt", "el_eta", "el_phi", "el_charge"],
        "event_features": ["nelectrons", "nmuons", "ntaus", "njets", "met", "metphi"],
        "jet_features": ["jet_e", "jet_pt", "jet_eta", "jet_phi", "jet_ftag_quantile"],
        "mu_features": ["mu_pt", "mu_eta", "mu_phi", "mu_charge"],
        "tau_features": ["tau_pt", "tau_eta", "tau_phi", "tau_charge"]
      },
      "fold": 0,
      "framework": "SeeSawML",
      "max_objects": {"el_features": 2, "jet_features": 10, "mu_features": 2, "tau_features": 1},
      "model_type": "jagged",
      "n_folds": 10,
      "output": "physical_posterior",
      "source_id": 0,
      "source_label": "Run2",
      "source_name": "typeIIseesaw_2L_Run2",
      "task_name": "classification",
      "training_yields": {"signal_500": 4.889107052236795, "signal_2000": 0.0004668878968914214, "Zjets": 2280.2918548583984},
      "z_per_class": {"signal_500": 0.00035387283423915505, "signal_2000": 3.716964513955645e-08, "Zjets": 0.056778762489557266}
    }
    ```

### Fields for TNAnalysis

| Field | Type | Description |
|---|---|---|
| `framework` | `"SeeSawML"` | The framework that made the graph. TNAnalysis reads every output of a SeeSawML graph as a class. |
| `model_type` | `"jagged"` | The same for every backbone. Older TNAnalysis versions need it, newer ones do not read it. |
| `output` | `"probabilities"`, `"physical_posterior"` or `"logits"` | What the outputs hold, see [the graph](#the-graph). TNAnalysis accepts `"probabilities"` and `"physical_posterior"`. |
| `feature_names` | `dict[str, list[str]]` | The columns of each graph input, in the order of the graph. |
| `max_objects` | `dict[str, int]` | The most objects that each object input gets. Only for the inputs with a cap, absent if there are none. |

### Source, Task and Training Fields

These fields name the source and the task of the graph, and the training that made it. A field that does not apply is
absent.

| Field | Type | Description |
|---|---|---|
| `source_name` | `str` | The source of the graph, from `inference.source_names`. |
| `source_label` | `str` | The label of the source in `inference.source_names`, the source name itself when `source_names` is a list. The export and `seesawml rucio-model-upload` name the files with it. |
| `source_id` | `int` | The ID of the source, the conditioning of the model in the graph. |
| `backbone` | `str` | The architecture of the model, from `backbone.model`, for example `"ParticleTransformer"`. |
| `task_name` | `str` | The task of the graph, from `inference.task`. |
| `class_labels` | `dict[str, int]` | The index of each class. The outputs of the graph follow this order, and TNAnalysis reads the class names from them. |
| `training_yields` | `dict[str, float]` | The MC yield (sum of weights) of each class in the training events of the source. Only for a classification task with yields. |
| `z_per_class` | `dict[str, float]` | The mean MC weight of each class in the source, $Z_{sk} = \mathbb{E}[W \mid s, k]$. The graph multiplies it into the weight head, so `output[k] / z_per_class[k]` weights each class by its number of training events instead of its yield. A class that the source has no training events of is left out, the graph gives it the posterior 0. Only for a graph with the [composed posterior](inference.md#composed-posterior). |
| `fold`, `n_folds` | `int` | The fold that the checkpoint held out of its training, and the number of folds. Only for a k-fold training. |
| `commit_hash` | `str` | The commit of the SeeSawML checkout that made the export. |

## C++ Inference in TNAnalysis

`MLManager` in `src/fill/ml/` runs SeeSawML and SALT graphs with one code path. For each graph input it reads
the shape, and finds the input's collection from the start of its name: `event`, `jet`, `el`, `mu` or `tau`. For each
event it then:

1. fills `event_features` with the event quantities named in `feature_names["event_features"]`;
2. fills each object input with the selected objects of its collection, at most `max_objects` of them if set: the jets of
   `selectedJets()` and the leptons of `selected()`, Loose and Tight;
3. runs the graph, and reads one float from each class output.

The name of an output is the label of its class. With `Quantity.MulticlassMLScore` in the `quantitiesML` of a job,
TNAnalysis writes one branch per class, for example `multiclass_score_signal_500`.

[`seesawml rucio-model-upload`](../start/run.md#seesawml-rucio-model-upload) uploads the graphs of a training as one
rucio dataset. In the Python job config (a subclass of `JobConfigBase`), `classifierModel` names this dataset:

```python
from tnanalysis.config import MLModelLoader


class JobConfig(JobConfigBase):
    classifierModel = MLModelLoader("user.<account>.SeeSawML.TypeII.v5.typeIIseesaw_multiclass_2L.r1")
```

Run `tnanalysis setup-models <job> <RSE>` one time to index the dataset. TNAnalysis then reads the files of each run
and fold from the directory `ANALYSIS_MODELS_DIR`:

- `$ANALYSIS_MODELS_DIR/<dataset>/<dataset>.<run>.fold<k>.onnx`
- `$ANALYSIS_MODELS_DIR/<dataset>/<dataset>.<run>.fold<k>_metadata.json`

A k-fold training gives one model per fold. TNAnalysis places each by the `fold` of its metadata, and scores every event
with the fold that held its bucket out.

TNAnalysis gives an event its bucket with `EventReader::eventModulo`, a hash of the event number and the MC sample
identifier, not `eventNumber % n_folds`. The folds of a model that runs in TNAnalysis must hold out the same events:
split its piles and score its plots with [`EventModuloProcessor`](dataset.md#eventmoduloprocessor).

`classifierModel` is an optional attribute - omit it (or set to `None`) to disable ML inference. Setting it causes `useML()` to return `true` in the C++ job, which initializes the ONNX Runtime environment and loads the models.
