# Framework

Everything the framework does is driven by YAML. Each config group lives in a subdirectory of `ANALYSIS_ML_CONFIG_DIR`, and the entry-point YAML selects one file per group via its `defaults` list:

| Group | Content | Optional |
|-------|-------------|---------|
| [`experiment_config`](../start/config_yaml.md#experiment_config-reference) | Trainer settings, logging, checkpointing. Defined inline in the entry-point YAML. | no |
| [`backbone_config`](backbone.md) | Model architecture, attention settings, checkpoint paths, and the inference config. | no |
| [`dataset_config`](dataset.md) | Data sources, file paths, collate settings, preprocessing processors, feature scalers. | no |
| [`features_config`](features.md) | Per-modality embedders, feature transforms, composer, stream fuser. | no |
| [`tasks_config`](tasks.md) | Task heads, loss functions, class list, class weights. | no |
| [`training_config`](training.md) | Optimizer, LR scheduler, EMA, gradient clipping, early stopping. | no |
| [`trackers_config`](trackers.md) | Per-epoch metric trackers and plots. | no |
| [`hdf5_config`](hdf5.md) | HDF5 conversion settings (branches, pile layout). | yes - `convert` only |
| [`analysis_config`](analysis.md) | Block `plot`: inputs, observables, regions and model scores of the plots. Other blocks for analysis scripts. | yes - `plot` only |
| [`tune_config`](tune.md) | The optuna study: the hyperparameters to sample, their ranges, and the score a trial reports. | yes - `tune` only |

## Architectures

Each backbone pairs its architecture notes with the config keys that expose it:

| Backbone | How it works | Config keys |
|----------|--------------|-------------|
| DNN | [Architecture](../models/dnn.md) | [Configuration](dnn.md) |
| Deep Sets | [Architecture](../models/deep_sets.md) | [Configuration](deep_sets.md) |
| Particle Transformer | [Architecture](../models/particle_transformer.md) | [Configuration](particle_transformer.md) |
| Tokenized Particle Transformer | [Architecture](../models/tokenized_particle_transformer.md) | [Configuration](tokenized_particle_transformer.md) |

## Evaluation and Deployment

Two block configs drive the two commands that run after the training:

| Page | Block | Command |
|------|-------|---------|
| [Analysis](analysis.md) | `analysis_config.plot` | [`plot`](../start/run.md#seesawml-plot) fills histograms of the inputs and of the model scores, and draws them. |
| [Inference](inference.md) | `backbone_config.inference` | [`onnx-export`](../start/run.md#seesawml-onnx-export) converts the model wrapper into an ONNX graph. |

`plot` scores the events with the training forward of the model. `onnx-export` scores them with the
exported wrapper. Both compose the physical posterior of a weight head in the same way.
