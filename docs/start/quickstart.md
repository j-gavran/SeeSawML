# Quickstart

This page walks through the full pipeline from ROOT files to a trained and exported model. All steps are driven by the `seesawml` CLI. Each command reads its configuration from the YAML file pointed to by `ANALYSIS_ML_CONFIG_DIR` (and `--config-name`, which defaults to `config`).

## Pipeline Overview

| Step | Command | Notes |
|---|---|---|
| Write the configs of a new analysis | `seesawml first-time-setup --format {flat,jagged}` | Once - writes the needed YAML files into `ANALYSIS_ML_CONFIG_DIR` |
| Convert ROOT to HDF5 | `seesawml convert` | Optional - direct ROOT loading is also supported |
| Compute feature scalers | `seesawml scale` | Optional - only needed when using continuous feature scaling |
| Compute quantile bins | `seesawml quantiles` | Optional - only needed for quantile transforms |
| Compute class / MC weights | `seesawml weights` | Optional - only needed when using class/MC weights |
| All preprocessing at once | `seesawml prepare` | Optional shortcut - runs scale, weights, quantiles and, for [TokParT](../models/tokenized_particle_transformer.md), the codebook in sequence |
| Train | `seesawml train` | |
| Combine top-k checkpoints | `seesawml topk-model-average` | Optional - average or ensemble the best checkpoints of a run |
| Export to ONNX | `seesawml onnx-export` | |
| Plot inputs and scores | `seesawml plot` | |
| Any step, as a batch job | `seesawml condor` / `seesawml slurm` | Optional - wraps any subcommand above |

## Step by Step

### 1. Convert ROOT to HDF5 (Optional)

```shell
seesawml convert
```

Reads the ROOT files listed under each `hdf5_config.sources[*].data.paths` and writes HDF5 files to `ANALYSIS_ML_DATA_DIR`. Relative source paths are resolved against `ANALYSIS_ML_NTUPLES_DIR`.

### 2. Compute Feature Scalers (Optional)

```shell
seesawml scale
```

Fits per-source feature scalers from the source files and writes pickles to `ANALYSIS_ML_RESULTS_DIR`.

### 3. Compute Quantile Bins (Optional)

```shell
seesawml quantiles
```

Required only when a field uses the `quantile_piecewise` transform. Writes per-source quantile bins alongside the scalers.

### 4. Compute Class and MC Weights (Optional)

```shell
seesawml weights
```

Computes per-source class weights and MC event weights from the source files and writes pickles to `ANALYSIS_ML_RESULTS_DIR/class_weights/` and `ANALYSIS_ML_RESULTS_DIR/mc_class_weights/`.

!!! tip "One-shot preprocessing"
    Steps 2 to 4 can be run with a single command:
    ```shell
    seesawml prepare
    ```
    This runs `scale`, `weights`, `quantiles` and, for [TokParT](../models/tokenized_particle_transformer.md), `codebook` in sequence. See the [command reference](run.md#seesawml-prepare) for details.

### 5. Train

```shell
seesawml train
```

Runs the full training loop via PyTorch Lightning. Checkpoints are saved to `ANALYSIS_ML_MODELS_DIR`. Logs go to `ANALYSIS_ML_LOGS_DIR`. After training, you can load the best checkpoint and run `seesawml test` to compute metrics and plots on the test set.

### 6. Export to ONNX

```shell
seesawml onnx-export --checkpoints "$ANALYSIS_ML_MODELS_DIR/checkpoints/<run_name>"
```

Loads the best checkpoint of the run, traces the model on one event, checks the graph against torch, and writes a `.onnx` file plus a metadata json file (class labels, feature names) to `<run directory>/onnx`. The graph has the inputs and outputs of a SALT graph, see [Exporting to ONNX](../config/onnx.md). See the [command reference](run.md#seesawml-onnx-export) for all the folds of a k-fold training.

### 7. Plots

```shell
seesawml plot
```

Scores the events of the held-out stage with the trained model, fills histograms of the inputs and of the scores,
and saves the plots to `ANALYSIS_ML_RESULTS_DIR/plots`. See [`analysis_config`](../config/analysis.md).

## Selecting a Config

The config name defaults to `config`. Pass `--config-name` to pick a different entry-point YAML from `ANALYSIS_ML_CONFIG_DIR`:

```shell
seesawml train --config-name 1L_plus_2L_config
```

## Overriding Config Values

Append `key=value` pairs after the subcommand to override any field without editing the YAML:

```shell
seesawml train training_config.training.max_epochs=50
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
