# Quickstart

This page walks through the full pipeline from ROOT files to a trained and exported model. All steps are driven by the `seesawml` CLI. Each command reads its configuration from the YAML file pointed to by `ANALYSIS_ML_CONFIG_DIR` (and `--config-name`, which defaults to `config`).

## Pipeline overview

| Step | Command | Notes |
|---|---|---|
| Convert ROOT to HDF5 | `seesawml convert` | Optional - direct ROOT loading is also supported |
| Compute feature scalers | `seesawml scale` | Optional - only needed when using continuous feature scaling |
| Compute quantile bins | `seesawml quantiles` | Optional - only needed for quantile transforms |
| Compute class / MC weights | `seesawml weights` | Optional - only needed when using class/MC weights |
| All preprocessing at once | `seesawml prepare` | Optional shortcut - runs scale, weights, and quantiles in sequence |
| Train | `seesawml train` | |
| Combine top-k checkpoints | `seesawml topk-model-average` | Optional - average or ensemble the best checkpoints of a run |
| Export to ONNX | `seesawml onnx-export` | |
| Closure test | `seesawml closure` | |

## Step by step

### 1. Convert ROOT to HDF5 (optional)

```shell
seesawml convert
```

Reads the ROOT files listed under each `hdf5_config.sources[*].data.paths` and writes HDF5 files to `ANALYSIS_ML_DATA_DIR`. Relative source paths are resolved against `ANALYSIS_ML_NTUPLES_DIR`.

### 2. Compute feature scalers (optional)

```shell
seesawml scale
```

Fits per-source feature scalers from the source files and writes pickles to `ANALYSIS_ML_RESULTS_DIR`.

### 3. Compute quantile bins (optional)

```shell
seesawml quantiles
```

Required only when any field uses a `quantile` or `quantile_piecewise` transform. Writes per-source quantile bins alongside the scalers.

### 4. Compute class and MC weights (optional)

```shell
seesawml weights
```

Computes per-source class weights and MC event weights from the source files and writes pickles to `ANALYSIS_ML_RESULTS_DIR/class_weights/` and `ANALYSIS_ML_RESULTS_DIR/mc_class_weights/`.

!!! tip "One-shot preprocessing"
    Steps 2 to 4 can be run with a single command:
    ```shell
    seesawml prepare
    ```
    This runs `scale`, then `weights`, then `quantiles` in sequence. See the [command reference](run.md#seesawml-prepare) for details.

### 5. Train

```shell
seesawml train
```

Runs the full training loop via PyTorch Lightning. Checkpoints are saved to `ANALYSIS_ML_MODELS_DIR`. Logs go to `ANALYSIS_ML_LOGS_DIR`. After training, you can load the best checkpoint and run `seesawml test` to compute metrics and plots on the test set.

### 6. Export to ONNX

```shell
seesawml onnx-export
```

Loads the best checkpoint, swaps the varlen attention to a dense-compatible backend, traces the model, and writes a `.onnx` file plus a metadata json file (class labels, feature names) to `ANALYSIS_ML_RESULTS_DIR`.

### 7. Closure test

```shell
seesawml closure
```

Runs inference over a ROOT ntuples, fills histograms, and saves validation plots to `ANALYSIS_ML_RESULTS_DIR`.

## Additional commands

| Command | Description |
|---|---|
| `seesawml validate` | Run validation on a checkpoint (`backbone_config.checkpoint.load` required). |
| `seesawml test` | Run test set evaluation on a checkpoint (`backbone_config.checkpoint.load` required). |
| `seesawml hdf5-content` | Histogram every column in every HDF5 pile under a source directory. |
| `seesawml hdf5-statistics` | Compute pile-level shape statistics for one HDF5 source directory. |
| `seesawml condor` | Submit any subcommand as an HTCondor job. See the [lxplus guide](lxplus.md). |
| `seesawml info` | Print all populated registries (backbones, tasks, trackers, commands, plugins). |
| `seesawml yaml-config` | Save the fully-resolved Hydra config to a YAML file. |

## Selecting a config

The config name defaults to `config`. Pass `--config-name` to pick a different entry-point YAML from `ANALYSIS_ML_CONFIG_DIR`:

```shell
seesawml train --config-name 1L_plus_2L_config
```

## Overriding config values

Append `key=value` pairs after the subcommand to override any field without editing the YAML:

```shell
seesawml train model_config.training.max_epochs=50
seesawml train +experiment_config.run_name=my_run
seesawml train ~experiment_config.comet_api_key
```

The three prefix styles follow Hydra conventions: no prefix overrides an existing key, `+` adds a missing key, `~` removes a key.

!!! tip "Running on lxplus"
    Run `convert`, `scale`, `quantiles`, and `weights` directly on the lxplus node. Submit `train` as a condor job:
    ```shell
    seesawml condor train --gpu 1 -f workday
    ```
    See the [lxplus guide](lxplus.md) for details.
