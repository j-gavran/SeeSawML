# YAML Configuration

SeeSawML uses [Hydra](https://hydra.cc/docs/intro/) to compose its configuration from multiple YAML files. All config files live under `ANALYSIS_ML_CONFIG_DIR`.

!!! important "New analysis"
    [`seesawml first-time-setup`](run.md#seesawml-first-time-setup) writes all the configs that an analysis needs into this directory. Note that these are just templates: you must edit them to set the correct paths, features, and tasks for your analysis. The models are also just examples: you can use them as-is, or replace them with your own architectures.

## Entry-Point File

Each analysis has one top-level entry-point YAML (e.g. `config.yaml`). It declares a Hydra `defaults` list that selects one file from each config group subdirectory, and sets `experiment_config` inline:

```yaml
hydra:
  output_subdir: null
  run:
    dir: .

defaults:
  - _self_
  - hdf5_config: my_hdf5
  - dataset_config: my_dataset
  - features_config: my_features
  - backbone_config: particle_transformer
  - tasks_config: my_tasks
  - training_config: my_training
  - trackers_config: my_trackers
  - analysis_config: my_analysis
  - override hydra/hydra_logging: disabled

min_logging_level: info  # debug, info, warning, error or critical - overrides --log-level

experiment_config:
  experiment_name: my_analysis
  run_name: null
  ...
```

Pass `--config-name <stem>` to `seesawml` to select a different entry-point file from `ANALYSIS_ML_CONFIG_DIR`.

## Config Groups

Each entry in `defaults` maps to a subdirectory of `ANALYSIS_ML_CONFIG_DIR`. The value is the file stem to load from that subdirectory:

| Group | Subdirectory | Contents | Used by |
|---|---|---|---|
| `experiment_config` | inline in entry-point | Trainer settings, logging, checkpointing | all commands |
| `hdf5_config` | `hdf5_config/` | Source processors, feature definitions for HDF5 conversion | `convert` |
| `dataset_config` | `dataset_config/` | Sources, data paths, feature scaling references | `scale`, `quantiles`, `weights`, `train`, `validate`, `test` |
| `features_config` | `features_config/` | Embedders, composer, stream fuser | `train`, `validate`, `test`, `onnx-export` |
| `backbone_config` | `backbone_config/` | Backbone architecture, checkpoint path | `train`, `validate`, `test`, `onnx-export` |
| `tasks_config` | `tasks_config/` | Task definitions, class list | `train`, `validate`, `test`, `onnx-export` |
| `training_config` | `training_config/` | Optimizer, scheduler, EMA, loss settings | `train` |
| `trackers_config` | `trackers_config/` | Monitoring tracker definitions | `train`, `validate`, `test` |
| `analysis_config` | `analysis_config/` | Block `plot`: inputs, observables, regions and model scores of the plots | `plot` |

`hdf5_config` and `analysis_config` are optional. Omit them from `defaults` if the command does not need them.

## Switching Config Groups

Override a whole group from the command line without editing the entry-point file:

```shell
seesawml train --config-name config backbone_config=deep_sets
```

Override individual fields with `key=value`:

```shell
seesawml train training_config.training.max_epochs=100
seesawml train +experiment_config.run_name=my_run
```

## Resolvers

A key can compute its value from other keys. SeeSawML registers these resolvers on top of the
OmegaConf built-ins:

| Resolver | Result |
|---|---|
| `${len:<list>}` | Length of the list. |
| `${exclude:<list>,<drop>}` | The list without the items in `drop`. |
| `${floordiv:<a>,<b>}` | Integer division `a // b`. |

!!! example "Half the backbone width for the pairwise embedder"
    ```yaml
    pairwise_embedder:
      embedding_dim: ${floordiv:${backbone_config.embedding_dim},2}
    ```

## `experiment_config` Reference

`experiment_config` is the only group defined in the entry-point. Key fields:

| Key | Default | Description |
|---|---|---|
| `experiment_name` | (required) | Name shown in MLflow / Comet and used to build the auto run name. |
| `run_name` | `null` | Run identifier for log subdirs and plot names. `null` auto-generates `<experiment_name>_<model>_<timestamp>`. Prefix with `+` to append a suffix to the auto-generated name. |
| `save_dir` | `ANALYSIS_ML_LOGS_DIR/mlruns` | Directory for MLflow / Comet logs. |
| `tracker_path` | `ANALYSIS_ML_RESULTS_DIR/metrics` | Directory for tracker metric outputs. |
| `accelerator` | `gpu` | PyTorch Lightning accelerator (`gpu`, `cpu`). |
| `devices` | `auto` | Number of devices. Bump to `2` or more to enable multi-GPU training. |
| `precision` | `32-true` | Training precision. Common values: `32-true`, `16-mixed`, `bf16-mixed`. A GPU without bf16, such as a V100, trains with `16-mixed` instead of `bf16-mixed`. |
| `float32_matmul_precision` | `high` | PyTorch float32 matmul precision (`highest`, `high`, `medium`). |
| `strategy` | `auto` | Lightning training strategy. `auto` picks DDP automatically when `devices > 1`. Set to `ddp` to force it. |
| `num_nodes` | `1` | Number of machines in the training job. Increase for multi-node DDP. |
| `find_unused_parameters` | `false` | Read only with DDP. `true` lets a step leave some parameters without a gradient. |
| `sync_batchnorm` | `false` | Replace `BatchNorm` layers with `SyncBatchNorm` under DDP so running statistics are averaged across ranks each step. The pair norm of the `ParticleTransformer` keeps the statistics of the first rank. |
| `seed` | `0` | Global random seed. A run that continues from a checkpoint adds the step it continues from, so it does not draw the same random numbers again. The events keep their order, only neighbouring batches can swap when there are several dataloader workers. |
| `check_eval_n_epoch` | `1` | Run validation every N epochs. |
| `check_metrics_n_epoch` | `1` | Run the trackers (`trackers_config`) on every Nth validation epoch. `null` never runs them during training, which saves their time in short runs like a tuning study. The validation loss is logged either way. |
| `plot_metrics_n_epoch` | `1` | Draw the tracker plots every N epochs. Plots come only on epochs that also run the trackers, so with `check_metrics_n_epoch: 2` and `plot_metrics_n_epoch: 3` they come every 6 epochs. `null` never plots during training but still logs the tracker metrics. |
| `val_check_interval` | `null` | Validate every N training steps of each epoch, counted from the start of the epoch. When set, overrides `check_eval_n_epoch`. A validation also runs at the end of every epoch, which is where the trackers with [`on_epoch_end: true`](../config/trackers.md#common-fields) run. |
| `num_sanity_val_steps` | `0` | Number of sanity validation steps before training starts. |
| `refresh_rate` | `10` | How many times a second the progress panel is redrawn. |
| `log_every_n_steps` | `null` | Log metrics to MLflow / Comet every N steps. When `null`, Lightning's default applies. |
| `limit_train_batches` | `null` | Cap training batches per epoch - useful for quick iteration. |
| `limit_val_batches` | `null` | Cap validation batches per epoch. |
| `profiler` | `null` | Lightning profiler: `simple`, `advanced`, `pytorch`, or `null`. |
| `async_checkpointing` | `true` | When `true`, checkpoint writes run on a background thread via Lightning's `AsyncCheckpointIO` so the end-of-epoch save does not block the next training step. Set to `false` to fall back to synchronous saves. |
| `comet_api_key` | `null` | Set to enable Comet logging (MLflow is the default and is unavailable on lxplus). |
| `comet_project_name` | `null` | Comet project name. Only used when `comet_api_key` is set. |

!!! note "Checkpoint paths"
    `backbone_config.checkpoint.save_path` defaults to `ANALYSIS_ML_MODELS_DIR/checkpoints/<run_name>` when not set. `backbone_config.checkpoint.load` is the filename relative to `save_path` (or an absolute path) of the checkpoint to load.

## Multi-GPU Training (DDP)

SeeSawML supports PyTorch Lightning's `DistributedDataParallel` (DDP) for multi-GPU
and multi-node training.

### Enabling DDP

Bump `devices` in `experiment_config` to the number of GPUs you want, optionally
forcing the strategy:

```yaml
experiment_config:
  accelerator: gpu
  devices: 2          # number of GPUs on this node
  strategy: ddp       # optional - `auto` will pick DDP when devices > 1
  num_nodes: 1        # multi-node: bump and launch with torchrun
  sync_batchnorm: false
```

### Testing Without Multiple GPUs

DDP does not actually require GPUs. PyTorch's `gloo` backend runs DDP across CPU
processes, and Lightning treats this identically to GPU DDP.

Override the entry-point YAML on the command line:

```bash
seesawml train \
  experiment_config.accelerator=cpu \
  experiment_config.devices=2 \
  +experiment_config.strategy=ddp \
  experiment_config.precision=32-true \
  +experiment_config.limit_train_batches=50 \
  +experiment_config.limit_val_batches=20
```

Lightning spawns two worker processes, initialises a `gloo` process group, wraps the
model in `DistributedDataParallel`, and runs both ranks on CPU.
