# Config Reference

Each config group lives in a subdirectory of `ANALYSIS_ML_CONFIG_DIR`. The entry-point YAML selects one file per group via its `defaults` list:

| Group | Content | Optional |
|-------|-------------|---------|
| [`experiment_config`](../start/config_yaml.md#experiment_config-reference) | Trainer settings, logging, checkpointing. Defined inline in the entry-point YAML. | no |
| [`backbone_config`](backbone.md) | Model architecture, attention settings, checkpoint paths. | no |
| [`dataset_config`](dataset.md) | Data sources, file paths, collate settings, preprocessing processors, feature scalers. | no |
| [`features_config`](features.md) | Per-modality embedders, feature transforms, composer, stream fuser. | no |
| [`tasks_config`](tasks.md) | Task heads, loss functions, class list, class weights. | no |
| [`training_config`](training.md) | Optimizer, LR scheduler, EMA, gradient clipping, early stopping. | no |
| [`trackers_config`](trackers.md) | Per-epoch metric trackers and plots. | no |
| [`hdf5_config`](hdf5.md) | HDF5 conversion settings (branches, pile layout). | yes - `convert` only |
| [`inference_config`](inference.md) | Single-source inference, discriminant plots, closure/ONNX settings. | yes - `closure` and `onnx-export` only |
