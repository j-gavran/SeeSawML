# Command Reference

All commands are accessed through the `seesawml` CLI:

```shell
seesawml [global flags] <command> [command flags] [overrides ...]
```

## Global Flags

| Flag | Default | Description |
|---|---|---|
| `--config-dir DIR` | `$ANALYSIS_ML_CONFIG_DIR` | Directory containing the entry-point YAML. |
| `--config-name NAME` | `config` | Stem of the entry-point YAML to load. |
| `--log-level LEVEL` | `info` | One of `debug`, `info`, `warning`, `error`, `critical`. |

## Hydra Overrides

Positional `key=value` arguments after the command override any config field without editing the YAML:

| Syntax | Effect |
|---|---|
| `key=value` | Override an existing key. |
| `+key=value` | Add a key that is not present in the YAML. |
| `~key` | Remove a key. |

!!! example "Override config values"
    ```shell
    seesawml train training_config.training.max_epochs=50
    seesawml train +experiment_config.run_name=my_run
    seesawml train ~experiment_config.comet_api_key
    ```

## Preprocessing

`scale`, `quantiles`, `weights`, and `prepare` all accept `--merge-source-ids`: pool sources that share a `source_id`, fit on the union of the group's events, and write the same result under each member name. Use when multiple source names represent the same physics (e.g. different run periods).

!!! note "Setting the merge in YAML instead"
    Instead of passing the flag on every command, set `merge_source_ids: true` at the top level of `dataset_config`. All preprocessing commands then pick it up automatically. Setting either the flag or the YAML key enables the merge. See the [dataset config reference](../config/dataset.md#top-level).

They also all accept `--folds`, which only matters with a [`k_folding`](../config/dataset.md#k-folding) block. Each fold trains on different events, so each needs scalers, quantile bins and weights of its own, and these commands therefore run once for every fold and write one set of files per fold. The files are keyed by a hash that holds the fold, so nothing has to be named. `--folds` runs only the folds listed, for repeating one that failed.

### `seesawml convert`

Convert ROOT, parquet, HDF5, HDFStore or npz inputs to HDF5 piles via a per-source processors graph.

Reads the files listed under each `hdf5_config.sources[*].data.paths` with the reader named by `data.reader` (`root`, `parquet`, `hdf5`, `hdfstore`, `npz`, see [Input formats](../config/hdf5.md#input-formats)) and writes HDF5 files to `ANALYSIS_ML_DATA_DIR`. Relative source paths are resolved against `ANALYSIS_ML_NTUPLES_DIR`. Once the piles are written, it mixes their events across the piles, so that every pile is a random sample of its directory (see [Mixing](../config/hdf5.md#mixing)). Optional for ROOT inputs - direct ROOT loading is also supported without this step.

### `seesawml scale`

Fit per-source feature scalers (numerical and categorical).

Reads the HDF5 files (or ROOT files if using direct loading) and writes per-source scaler pickles to `ANALYSIS_ML_RESULTS_DIR`. Optional - only needed when any field uses a data-fitted transform such as `standard` (mean/std) or `minmax` (min/max). Fixed transforms like `log` do not require a scaler.

### `seesawml quantiles`

Calculate quantile bins for each source.

Required when a field uses the `quantile_piecewise` transform. Writes per-source bin arrays alongside the scalers.

`scale` and `quantiles` skip a features config with `embedders: null`, as
[TokParT](../config/tokenized_particle_transformer.md) has.

### `seesawml codebook`

Fit the codebook of [TokParT](../models/tokenized_particle_transformer.md): the bins of every continuous feature and the
values of every categorical one, for the objects of the
[`backbone.tokens`](../config/tokenized_particle_transformer.md#backbonetokens) block.

It reads the training events of all sources, or the first [`quantiles_n_max`](../config/dataset.md#feature-scaling) of
each, and writes one `codebook_<hash>.p` next to the scalers. The hash holds the dataset and the `tokens` block, so
another binning gets a file of its own. Accepts `--folds`.

### `seesawml weights`

Cache per-source class counts and/or compute MC sum-of-weights.

| Flag | Description |
|---|---|
| `--class` | Cache per-source class counts. Required when `class_weights: auto` is set on a task. |
| `--mc` | Compute per-source per-class MC weight statistics: counts, signed and squared sums, and the quantiles of the weight `w_quantiles`. Required by the weight-regression pre-passes, and supplies the frozen training yields used by prior-corrected discriminants. |

`--class` and `--mc` can be passed together. Writes pickles to `ANALYSIS_ML_RESULTS_DIR/class_weights/` and `ANALYSIS_ML_RESULTS_DIR/mc_class_weights/`.

### `seesawml weights-2d`

Fit per-class 2D weight maps over any two event variables (for example `(pT, |eta|)` in flavour
tagging), so a classifier cannot use those variables as a label shortcut. The fit streams the
sources of `dataset_config` through their readers. It reads the `dataset_config.weights_2d` block and needs the label and
the two axis branches in `collate.modalities_metadata.events`. Writes one pickle per source, named `<source>_<hash>.p` like the other fitters, to `ANALYSIS_ML_RESULTS_DIR/weights_2d/` (or `weights_2d.save_path`). Apply the map with
`Weights2DProcessor` in a convert chain or in a training source's `processors` graph. The processor
writes the branch `w_2d`, and training uses it through `use_2d_weights: true`. Accepts `--merge-source-ids`. The formulas of the
fit, and how to pick `target`, are in the [dataset config reference](../config/dataset.md#how-the-map-is-fitted).

### `seesawml prepare`

Run the full preprocessing pipeline in one shot: `scale`, then `weights`, then `quantiles`, then `codebook`.

Accepts the same flags as `seesawml weights` (`--class`, `--mc`, forwarded to the weights step) plus `--merge-source-ids`, which applies to the first three steps. Equivalent to running the four commands by hand, so it needs the same config as each individual step. Without a `backbone.tokens` block there is no codebook to fit. With a [`k_folding`](../config/dataset.md#k-folding) block every step runs once per fold, so one `prepare` fills the whole rotation before [`train-kfold`](#seesawml-train-kfold).

!!! note "A failing step does not stop the pipeline"
    If one step fails, the remaining steps still run. The command exits with an error at the end listing which steps failed.

### `seesawml rucio-dataset-upload`

Upload the HDF5 files of a directory to rucio as one dataset, for example to train on them [on the grid](arc.md).

`seesawml convert` calls its files `p0.hdf5`, `p1.hdf5` and so on, in one folder per source and fold. In rucio every name
is unique, and a job gets all files of a dataset in one directory. So the upload puts the tag, the revision and the
folders into the name of each file. The local files keep their names:

```text
ml_data/0L_Run2/fold_0/p0.hdf5  ->  ttHcc.v4.r1.0L_Run2.fold_0.p0.hdf5
```

!!! Example "All sources and folds of a conversion"

    ```shell
    setupATLAS && lsetup "rucio 35.6.0"
    seesawml rucio-dataset-upload --data-dir $ANALYSIS_ML_DATA_DIR --tag ttHcc.v4 --revision 1 \
        --rse SIGNET_LOCALGROUPDISK --dry-run
    ```

    Without `--dry-run` this makes the dataset `user.<account>.ttHcc.v4.r1.hdf5`.

If the upload stops, run the same command again. It continues with the files that the dataset does not hold yet. The
dataset is closed when it holds all its files.

| Flag | Default | Description |
|---|---|---|
| `--data-dir DIR` | required | The directory of the HDF5 files, with all its subdirectories. |
| `-t`, `--tag TAG` | required | The name of the data, for example `ttHcc.v4`. |
| `-r`, `--revision N` | required | The revision of the data. A rucio name can not be used again, not even after the file is deleted, so upload changed files with a new revision. |
| `--rse RSE` | required | The storage for the files, for example `SIGNET_LOCALGROUPDISK`. Your account needs a quota there. |
| `--dry-run` | off | Show the dataset, the folders and the new file names, upload nothing. |

---

## Training

### `seesawml train`

Fit the model on the configured data sources.

Checkpoint behaviour is controlled by `backbone_config.checkpoint`:

| Config | Effect |
|---|---|
| `checkpoint` not set | Fresh training run. |
| `checkpoint.load` set, `continue_training: false` | Load weights only, start a fresh run. |
| `checkpoint.load` set, `continue_training: true` | Resume from checkpoint (restores optimizer, scheduler, and step count). |
| `pretrained.path` set, `checkpoint.load` unset | Read the architecture from the pretrained checkpoint into the config (every change logged), build the model, copy the `transfer` blocks and `embedder_map` embedders from the pretrained checkpoint, start a fresh run. See [`backbone_config.pretrained`](../config/backbone.md#pretrained). |
| `pretrained.path` set, `checkpoint.load` set, `continue_training: true` | Resume the finetune run, the architecture still follows the pretrained checkpoint, the transfer is not applied again. |
| `pretrained.path` set, `checkpoint.load` set, `continue_training: false` | Error, drop one of the two. |

Checkpoints are saved to `ANALYSIS_ML_MODELS_DIR`. Logs go to `ANALYSIS_ML_LOGS_DIR`. At the end of the training, the
run directory also gets `metrics.csv`: every value that the run logged to mlflow or comet.

`seesawml train --resume` keeps a `last.ckpt` and continues from it when the run directory of `experiment_config.run_name`
has one. The same command can then be repeated until the training is done.

#### Reading the progress panel

The display is one panel, redrawn in place. Three of the entries are rates, and they measure different things:

| Column | Counts | Read it for |
|---|---|---|
| `Speed` | Optimizer steps per second (`it/s`). | Nothing on its own. One step is one batch, so this number changes when you change `batch_size` even though the machine is doing exactly the same work. |
| `Objects/s` | Samples per second: one per event. | Epoch time. An epoch is a fixed number of objects, so this is the number that tells you how long it will take. |
| `Tokens/s` | Tokens per second: the particles, jets, leptons the attention runs over. | Throughput. This is the only one that stays comparable across batch sizes and across datasets whose multiplicity differs. |

They convert into each other through the mean number of tokens per object, which is a property of the
dataset rather than of the run:

$$
\text{Objects/s} = \frac{\text{Tokens/s}}{\langle\text{tokens per object}\rangle},
\qquad
\text{Speed} = \frac{\text{Objects/s}}{\texttt{batch\_size}}
$$

### `seesawml train-kfold`

Train one model for each fold of [`dataset_config.k_folding`](../config/dataset.md#k-folding), a
cross validation in one command.

Every fold is trained in turn, in one process, under the run name `<run_name>_fold<k>`. Each fold
therefore keeps its own checkpoint directory, logs and scalers. A fold that fails does not stop the
ones after it: the command finishes the rest, then exits with an error naming the folds that did not
train, so `--folds` can repeat them.

| Flag | Default | Description |
|---|---|---|
| `--folds FOLDS` | every fold | Comma-separated folds to train instead of all of them, for example `--folds 0,3`. Use it to repeat a fold that failed. |

```bash
seesawml train-kfold                    # every fold of the rotation
seesawml train-kfold --folds 2          # just fold 2, after it failed
```

`current_fold` in the config is ignored, since the command sets it for each fold in turn. Use
`seesawml train` for a single fold.

!!! note "On a batch system"
    `seesawml arc train-kfold` sends every fold as a training with its own GPU and its own
    [jobs](arc.md#long-trainings-as-short-jobs).

    `seesawml slurm|condor train-kfold` sends one job that trains the folds one after the
    other, so give it the walltime of all of them together.

    To spread the folds over jobs instead, submit `seesawml train` once per fold and name the fold
    with a Hydra override. The `run_name` keeps the folds apart, since the checkpoints and the job
    files are named after it.

    `slurm` writes `sbatch_<run_name>.sh` and prints the `sbatch` line rather than running it, so
    submit the file the loop just wrote:

    ```bash
    for k in $(seq 0 9); do
        seesawml slurm train -- \
            dataset_config.k_folding.current_fold=$k \
            experiment_config.run_name=cv_2L_fold$k
        sbatch "${ANALYSIS_ML_OUTPUT_DIR}/slurm/batch/sbatch_cv_2L_fold${k}.sh"
    done
    ```

    `condor` is the same, with `batch_<run_name>.job` and `condor_submit`:

    ```bash
    for k in $(seq 0 9); do
        seesawml condor train -- \
            dataset_config.k_folding.current_fold=$k \
            experiment_config.run_name=cv_2L_fold$k
        condor_submit "${ANALYSIS_ML_OUTPUT_DIR}/condor/batch/batch_cv_2L_fold${k}.job"
    done
    ```

### `seesawml tune`

Search for hyperparameters with an [optuna](https://optuna.org) study, one training run per trial.

Each trial samples the hyperparameters listed in [`tune_config`](../config/tune.md), trains under
the run name `<run_name>_trial<n>` with its own checkpoint directory and logs, and reports the best
`tune_config.monitor` score of that run to the study. The study then picks the next trial from what
the ones before it scored. At the end the command logs the best trial and its parameters. The
resolved config next to each trial's checkpoints records what that trial actually trained.

!!! note "Cap the budget of a trial"
    Each trial must terminate for the study to move on, and the WSD schedule has no fixed length.
    [`tune_config.max_epochs`](../config/tune.md#the-study) gives every trial the same bounded
    budget, for the study only, so the model you train afterwards keeps its own schedule. Raise the
    plateau patience to the same budget to hold off the cooldown, which a trial would otherwise
    enter early by luck and score well for the wrong reason:

    ```bash
    seesawml --config-name 2L_config tune ++training_config.training.lr_plateau.patience=10
    ```

A `tune_config.storage` makes the study resumable, which is also how it is run on more than one GPU:

```bash
seesawml tune                                   # 20 trials, or whatever n_trials says
seesawml tune tune_config.n_trials=10           # 10 more trials in the same study
optuna-dashboard sqlite:///<path>/2L_ParT.db    # plot the study in a browser
```

Start the command a second time with the same `storage` and it joins the study instead of beginning
a new one. The two run at the same time, and each one picks its next trial knowing what the other
has already scored. That is how a study is spread over several GPUs.

One trial trains just like `seesawml train`, so `experiment_config.devices` can still give a single
trial more than one GPU. To prune a trial like that, `storage` has to be a database file, because
that file is where its GPUs agree on the decision to stop. An in-memory study has nowhere to write
it, and optuna refuses.

!!! tip "One trial per GPU, from one shell"
    Give each worker its own GPU and let them share the study:

    ```bash
    for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$i seesawml --config-name 2L_config tune & done; wait
    ```

    Each worker runs `n_trials` of its own, so four workers of `n_trials: 20` fill the study with 80
    trials. There is no `n_jobs` to set instead: optuna parallelises in one process with threads,
    which does not hold for a training run.

### `seesawml validate`

Run the validation loop only. Requires `backbone_config.checkpoint.load`.

### `seesawml test`

Run the test loop only. Requires `backbone_config.checkpoint.load`.

`validate` and `test` log to a new mlflow run under their own `run_name`. They do not write into the training run of
the checkpoint, so that run can still be resumed with `continue_training: true`.

---

## Checkpoint Combination

### `seesawml topk-model-average`

Combine the top-k checkpoints of a training run into a single new checkpoint.

Training saves the k best checkpoints ranked by the monitored metric (see `save_top_k` in the [training config reference](../config/training.md)). Because the monitor is noisy on its plateau, the single best checkpoint is partly a lucky draw. This command combines all top-k checkpoints in a run directory into one model, which averages that noise away.

```bash
seesawml topk-model-average <checkpoint_dir>
seesawml topk-model-average <checkpoint_dir> --ensemble --ensemble-mode mean_prob
```

The positional `checkpoint_dir` is the run directory holding the top-k `*.ckpt` files. Every `*.ckpt` inside is a candidate except `last.ckpt` and previous outputs of this command, so re-running it is safe.

| Flag | Default | Description |
|---|---|---|
| `-o` / `--output-name` | `topk_average.ckpt`, or `topk_ensemble.ckpt` with `--ensemble` | Filename of the output checkpoint written into the directory. |
| `-k` / `--top-k` | use all | Keep only the best K checkpoints, ranked by the monitor value parsed from the filename. |
| `--top-k-mode` | `min` | Whether a lower (`min`) or higher (`max`) monitor value is better. Match it to the training `monitor_mode`. |
| `--ensemble` | off | Build a prediction ensemble over the checkpoints instead of averaging their weights. |
| `--ensemble-mode` | `mean_prob` | How the ensemble combines member outputs per event. One of `mean_prob`, `mean_logit`, `max_confidence`. |

!!! warning "Match `--top-k-mode` to your monitor"
    The default `min` fits loss-like monitors. When training monitors significance (`monitor_mode: max`), pass `--top-k-mode max` together with `--top-k`, otherwise the worst checkpoints are selected.

**Weight averaging** (the default) averages the `state_dict` float tensors of all top-k checkpoints. Everything else (epoch counters, `hyper_parameters`, non-float buffers) is taken from the member with the best monitor value parsed from its filename. Optimizer, scheduler, and callback states are dropped since they do not correspond to the averaged weights. The result is an ordinary checkpoint that `validate`, `plot`, and `onnx-export` consume directly.

**Ensemble mode** (`--ensemble`) keeps all member models and combines their predictions per event instead:

- `mean_prob` averages softmax probabilities and returns log-probs, so downstream argmax and softmax behave exactly like logits
- `mean_logit` averages raw logits
- `max_confidence` returns, per event, the logits of the member whose top class probability is highest

The ensemble checkpoint is inference-only. `validate` and `test` detect it and rebuild the ensemble automatically when it is set as `backbone_config.checkpoint.load`, and `plot` when it is in `analysis_config.plot.checkpoints`.

`onnx-export` also consumes the ensemble checkpoint directly. The exported graph runs all members and combines them exactly like the Python model, so the C++ side needs no changes. An ensemble cannot be exported with `inference.weight_task`.

!!! note "Averaging is cheap, ensembling is not"
    The averaged model costs the same as a single model at inference. The ensemble runs every member per event, so an ensemble of 5 checkpoints is 5x slower and 5x larger. Try the average first and reach for the ensemble only if it wins in validation.

---

## Inference

### `seesawml onnx-export`

Export a trained model as a single-source, single-task ONNX graph.

| Flag | Default | Description |
|---|---|---|
| `--checkpoints` | `backbone_config.checkpoint` | Run directories or `.ckpt` files to export. Glob patterns are allowed. |
| `--checkpoint` | `best` | The checkpoint of a run directory: the best monitored value of the top-k files, or `last.ckpt`. A `.ckpt` file is exported as given. |
| `-o` / `--output-dir` | `<run directory>/onnx` | Directory to write the `.onnx` file and metadata `.json`. |
| `-n` / `--name` | `experiment_config.experiment_name` | Base name for the exported files. |
| `--opset` | `17` | ONNX opset version. |

Each source in `backbone_config.inference.source_names` gives one graph. The export writes `<name>.<label>.fold<k>.onnx`
and `<name>.<label>.fold<k>_metadata.json` (source, label, fold, task, class labels, feature names) into the output
directory, for example `typeIIseesaw_multiclass_2L.Run2.fold9.onnx`. A checkpoint without k-folding gives
`<name>.<label>.onnx`. A new export replaces the files of an earlier export with the same name, but only after it
passes the torch/onnxruntime check. Two checkpoints of one command must not give the same name. To export all the folds
of a k-fold training:

```bash
seesawml --config-name typeIIseesaw_multiclass_2L onnx-export \
    --checkpoints "$ANALYSIS_ML_MODELS_DIR/checkpoints/typeIIseesaw_multiclass_2L_fold[0-9]"
```

The export uses the `backbone_config.inference` block of the config for all checkpoints, so export one channel at a time.

!!! note "Overrides after a list flag"
    `--checkpoints` takes all the words that follow it. Put Hydra overrides before this flag, or after `--`.

### `seesawml rucio-model-upload`

Upload trained models to rucio. A model is one checkpoint, the resolved `config.yaml` and the training metrics of each of
its runs, and optionally its ONNX files with their metadata files. Set up rucio first.

!!! warning "Use rucio 35.6.0"
    Set up rucio with `setupATLAS && lsetup "rucio 35.6.0"`. There are some issues with the newer versions that make the upload fail.

!!! Example "Models with their ONNX files"

    ```shell
    setupATLAS && lsetup "rucio 35.6.0"
    seesawml rucio-model-upload --tag TypeII.v4 --revision 1 --rse SIGNET_LOCALGROUPDISK --dry-run \
        --onnx $ANALYSIS_ML_MODELS_DIR/onnx/typeIIseesaw_multiclass_*.onnx \
        --checkpoints $ANALYSIS_ML_MODELS_DIR/checkpoints/typeIIseesaw_multiclass_*_fold[0-9]
    ```

    The tag becomes a container with one container for each model. Each revision of a model is a dataset in it:

    ```text
    user.<account>.SeeSawML.<tag>                                   container, one per tag
    └── user.<account>.SeeSawML.<tag>.<experiment>                  container, one per model
        └── user.<account>.SeeSawML.<tag>.<experiment>.r<revision>  dataset, one per revision
            ├── <dataset>.<label>.fold<k>.onnx                      one per source and fold
            ├── <dataset>.<label>.fold<k>_metadata.json             the metadata of the ONNX file
            ├── <dataset>.fold<k>.ckpt                              one per fold, for all sources
            ├── <dataset>.fold<k>.yaml                              the config.yaml of the run
            └── <dataset>.fold<k>.csv                               the metrics.csv of the run, if it has one
    ```

    `<dataset>` is the full name of the dataset. `<label>` is the `source_label` in the metadata of the ONNX file: its
    label in `backbone_config.inference.source_names`. `<k>` is the fold that the run holds out, 0 without k-folding.
    The upload makes these names. It does not use the names of the local files. With the command above and
    `source_names: {Run2: typeIIseesaw_2L_Run2, Run3: typeIIseesaw_2L_Run3}`, the Run 2 ONNX file of fold 9 of the 2L
    model is:

    ```text
    user.jgavrano.SeeSawML.TypeII.v4.typeIIseesaw_multiclass_2L.r1.Run2.fold9.onnx
    ```

    The upload closes a dataset when it holds all its files, and only then attaches it to the container of its model.

| Flag | Default | Description |
|---|---|---|
| `--onnx PATH [PATH ...]` | none | ONNX files. Each `<name>.onnx` needs its `<name>_metadata.json` next to it. Leave out to upload only the checkpoints and configs. |
| `--checkpoints DIR [DIR ...]` | required | The run directories, each with its `config.yaml`. |
| `--checkpoint` | `best` | `best` is the top-k checkpoint with the best value of `training.monitor`. `last` is `last.ckpt`. Use the checkpoint that you exported. |
| `-t`, `--tag TAG` | required | The release name, for example `TypeII.v4`. The container is `user.<account>.SeeSawML.<tag>`, from `$RUCIO_ACCOUNT`. |
| `-r`, `--revision N` | required | The revision of the models. A rucio name can not be used again, so upload a changed model with a new revision. It goes into the container of the model, next to the older revisions. |
| `--rse RSE` | required | The storage for the files, for example `SIGNET_LOCALGROUPDISK`. Your account needs a quota there. |
| `--dry-run` | off | Show the checkpoints, the datasets and the files, upload nothing. |

!!! Tip "Check the models"

    List all tags and models, the models of a tag, the revisions of a model, the files of a revision and its rule:

    ```shell
    rucio list-dids --filter type=container 'user.jgavrano:user.jgavrano.SeeSawML.*'
    rucio list-content user.jgavrano:user.jgavrano.SeeSawML.TypeII.v4
    rucio list-content user.jgavrano:user.jgavrano.SeeSawML.TypeII.v4.typeIIseesaw_multiclass_2L
    rucio list-files user.jgavrano:user.jgavrano.SeeSawML.TypeII.v4.typeIIseesaw_multiclass_2L.r1
    rucio list-rules user.jgavrano:user.jgavrano.SeeSawML.TypeII.v4.typeIIseesaw_multiclass_2L.r1
    ```

!!! Tip "Download the models"

    Download one revision of a model, all revisions of a model, or all models of a tag:

    ```shell
    rucio download user.jgavrano:user.jgavrano.SeeSawML.TypeII.v4.typeIIseesaw_multiclass_2L.r1
    rucio download user.jgavrano:user.jgavrano.SeeSawML.TypeII.v4.typeIIseesaw_multiclass_2L
    rucio download user.jgavrano:user.jgavrano.SeeSawML.TypeII.v4
    ```

    `rucio download` puts all files into one directory with the name of the DID that you give. It does not make the
    nested directories of the containers. The file names tell the models, revisions, sources and folds apart.

!!! Tip "Delete the models"

    The upload puts one rule on each dataset. Delete that rule to free the space:

    ```shell
    rucio delete-rule --rses SIGNET_LOCALGROUPDISK user.jgavrano:user.jgavrano.SeeSawML.TypeII.v4.typeIIseesaw_multiclass_2L.r1
    ```

    To remove the entries from the catalogue too, erase each dataset, then the container of the model and the
    container of the tag:

    ```shell
    rucio erase user.jgavrano:user.jgavrano.SeeSawML.TypeII.v4.typeIIseesaw_multiclass_2L.r1
    rucio erase user.jgavrano:user.jgavrano.SeeSawML.TypeII.v4.typeIIseesaw_multiclass_2L
    rucio erase user.jgavrano:user.jgavrano.SeeSawML.TypeII.v4
    ```

### `seesawml plot`

Fill histograms of any inputs and of the model scores, and draw them. The command reads ROOT files,
HDF5 piles and the other supported formats, and runs one event loop for each stage and each input of the
[`analysis_config.plot`](../config/analysis.md#plot) block. With checkpoints, it scores the events with the training forward of the checkpoints,
on batches collated as in the training. The command reads no other config group: the model, its inputs and
its training split come from the checkpoints.

| Flag | Default | Description |
|---|---|---|
| `--run-name RUN_NAME` | the training run of the checkpoints | The plots go to `<ANALYSIS_ML_RESULTS_DIR>/plots/<RUN_NAME>/<stage>/<input>/`. The default is the run name that the checkpoint saved, for the folds of a k-fold training without `_fold<k>`. Without checkpoints it is `plot_<time>`, so name the run to draw it again with `--plot-only`. |
| `--plot-only` | off | Skip the event loops and draw the plots again from the `hists.p` files of the run. |

The event loops are slow and the plots are fast. Name the run once, then change the plot controls and draw again:

```bash
seesawml --config-name config plot --run-name plots_v1
seesawml --config-name config plot --plot-only --run-name plots_v1 analysis_config.plot.plot_z=true
```

### `seesawml plot-unpickle`

Write the histograms of a `seesawml plot` run as ROOT files that [TRExFitter](https://trexfitter-docs.web.cern.ch/)
reads with `ReadFrom: HIST`. A fit can then use the regions of the plot, for example the regions that cut on the model
score. Give the same config and `--run-name` as to the plot.

| Flag | Default | Description |
|---|---|---|
| `--run-name RUN_NAME` | the training run of the checkpoints | The plot run to convert, `<ANALYSIS_ML_RESULTS_DIR>/plots/<RUN_NAME>/`. Without checkpoints, give the `--run-name` of the plot. |
| `--output-dir DIR` | `<ANALYSIS_ML_RESULTS_DIR>/plots/<RUN_NAME>/root` | The directory of the ROOT files. |

Each stage, input and region gets one file for each entry:

```
<DIR>/<stage>/<input>/<region>/<entry>.Nominal.root
    <histogram>    TH1D, one for each histogram of the plot, for example mllSS1
```

TRExFitter reads the file `HistoPath + HistoPathSuff + "/" + HistoFile + HistoFileSuff + ".root"` and in it the
histogram `HistoName`. It adds no `/` after `HistoPath`, so end `HistoPath` with `/`. Set `HistoPath` in the `Job`
block, `HistoPathSuff` and `HistoName` in each `Region`, and `HistoFile` and `HistoFileSuff` in each `Sample`.
TRExFitter ignores the underflow and the overflow bins of HIST inputs, unless `MergeUnderOverFlow: TRUE` adds them to
the edge bins.

!!! example "A TRExFitter config for the 2L DLT input of a plot run"
    ```
    Job: "TypeII_ML"
      ReadFrom: HIST
      HistoPath: "/path/to/ml_results/plots/plots_v1/root/"
      MergeUnderOverFlow: TRUE

    Region: "ML_SR2L_ee"
      Type: SIGNAL
      HistoPathSuff: "all/DLT_2L/ML_SR2L_ee"
      HistoName: "mllSS1"

    Sample: "Data"
      Type: DATA
      HistoFile: "data"
      HistoFileSuff: ".Nominal"

    Sample: "Diboson"
      Type: BACKGROUND
      HistoFile: "diboson"
      HistoFileSuff: ".Nominal"

    Sample: "Fakes"
      Type: BACKGROUND
      HistoFile: "fakes"
      HistoFileSuff: ".Nominal"

    Sample: "Signal"
      Type: SIGNAL
      HistoFile: "signal_typeIIseesaw_fast_1000"
      HistoFileSuff: ".Nominal"
    ```

    The `Diboson` sample of `ML_SR2L_ee` reads
    `/path/to/ml_results/plots/plots_v1/root/all/DLT_2L/ML_SR2L_ee/diboson.Nominal.root`, histogram `mllSS1`. The
    region is blinded in the plot, so its data file is empty: fit it with Asimov data, `FitBlind: TRUE` in the `Fit`
    block.

```bash
seesawml --config-name config plot --run-name plots_v1
seesawml --config-name config plot-unpickle --run-name plots_v1
```

### `seesawml cut-scan`

Find the score cut of a signal region for each signal mass, from the histograms of a `seesawml plot` run. The cut is
the highest one that keeps a fraction of the signal of the mass, 95 % by default. Configure it in
[`analysis_config.cut_scan`](../config/analysis.md#cut_scan). Give the same config and `--run-name` as to the plot.

| Flag | Default | Description |
|---|---|---|
| `--run-name RUN_NAME` | the training run of the checkpoints | The plot run to scan, `<ANALYSIS_ML_RESULTS_DIR>/plots/<RUN_NAME>/`. Without checkpoints, give the `--run-name` of the plot. |

Each scan of `analysis_config.cut_scan.inputs` writes its cuts to
`<ANALYSIS_ML_RESULTS_DIR>/plots/<RUN_NAME>/<stage>/cut_scan_<name>.json` and to the log.
Hydra overrides change the scan without a new plot run:

```bash
seesawml --config-name config plot --run-name plots_v1
seesawml --config-name config cut-scan --run-name plots_v1 analysis_config.cut_scan.signal_fraction=0.98
```

---

## Utilities

### `seesawml first-time-setup`

Write all the configs of a new analysis: a small classifier for ROOT ntuples, the conversion to HDF5 piles, and the plots. A file that is already there is not overwritten.

| Flag | Description |
|---|---|
| `--format {flat,jagged}` | Required. `flat`: a [DNN](../config/dnn.md) on event-level branches. `jagged`: a [ParticleTransformer](../config/particle_transformer.md) on objects such as jets. |
| `--dir DIR` | Directory to write to. Default: `$ANALYSIS_ML_CONFIG_DIR`. |

The files of a format end in `_<format>`, so both formats fit in one directory and share the `default` tasks, training, trackers and [tune](../config/tune.md) configs. The entry point is `config_<format>.yaml`, give it to every command with `--config-name`.

`default_root_<format>` reads the ntuples. `dataset_config=default_hdf5_<format>` reads the piles of `seesawml convert` instead. For `flat`, `features_config=direct_flat` gives the branches to the DNN without an encoder for each field.

Fill in each `???`, and replace the example branches with yours. `seesawml yaml-config` names the first `???` that is still open. After `seesawml train`, set `analysis_config.plot.checkpoints` for `seesawml plot`.

```shell
seesawml first-time-setup --format jagged
seesawml --config-name config_jagged yaml-config --save-path config_resolved.yaml
```

### `seesawml hdf5-content`

Histogram every column in every HDF5 pile under a source directory.

### `seesawml hdf5-statistics`

Compute pile-level shape statistics for one HDF5 source directory.

### `seesawml download-atlas-open-data`

Download ATLAS Open Data ROOT files for a given release and skim.

### `seesawml download-dataset`

Download a public dataset from the host it was originally published at.

The [collection](../api/datasets/collection.md) documents each dataset. Files land in `OUTPUT_DIR/<dataset>/`. An interrupted download resumes where it stopped, and every file is compared with its published checksum. CERN Open Data needs the command `xrdcp`.

| Flag | Description |
|---|---|
| `-d`, `--dataset NAME [NAME ...]` | Dataset names from the collection (`--list` shows them). |
| `-o`, `--output-dir DIR` | Directory that receives one sub-directory per dataset. Required to download, not needed with `--dry-run` or `--list`. |
| `--include REGEX` | Only download the files whose path inside the dataset matches the regular expression. |
| `-w`, `--workers N` | Files downloaded in parallel (default 4). |
| `--verify` | Compare the files that are already there with the published checksums and download broken ones again. |
| `--dry-run` | List the files and their sizes without downloading. |
| `--list` | Print the collection and exit. |

### `seesawml info`

Print all populated registries: backbones, tasks, trackers, source processors, and commands (including any loaded plugins).

### `seesawml yaml-config`

Save the fully-resolved Hydra config to a YAML file.

| Flag | Description |
|---|---|
| `--save-path PATH` | Destination `.yaml` file (required). |

### `seesawml renumber-piles`

Give several directories of HDF5 piles one continuous index, so they can be read as one dataset and uploaded to one rucio scope.

| Flag | Description |
|---|---|
| `directories` | Directories to renumber, in the order the indices should run. |
| `--start N` | Index the first pile of the first directory gets (default `0`). |
| `--dry-run` | Print what would be renamed and change nothing. |

```shell
seesawml renumber-piles inputs/train inputs/val inputs/test --dry-run
seesawml renumber-piles inputs/train inputs/val inputs/test
```

It prints the `stage_split_piles` block that reads the result back, so a config that split the stages by directory can split them by index instead:

```yaml
data:
  reader: piles
  paths: ["p*"]
  stage_split_piles: {train: 1024, val: 1024, test: 1024}
```

### `seesawml chain`

Run the commands of a YAML file one after another, for example the trainings of a size scan. The file is in the directory `chain_config` of `ANALYSIS_ML_CONFIG_DIR`, and `--chain` takes its name without `.yaml`.

```yaml
# chain_config/sizes.yaml
config_name: all_part_config
overrides: [training_config.training.max_epochs=1]
keep_going: true

steps:
  - {name: prepare, command: prepare, args: "--folds 0"}
  - {name: part_128, vram: 5, overrides: [backbone_config.embedding_dim=128]}
  - {name: part_256, vram: 7, overrides: [backbone_config.embedding_dim=256]}
  - {name: part_1024, overrides: [backbone_config.embedding_dim=1024]}
```

```shell
seesawml chain --chain sizes --dry-run    # check every config and show the commands
seesawml chain --chain sizes
```

`command` (default `train`), `config_name` (default `--config-name`) and `overrides` at the top hold for every step. A step adds:

| Key | Description |
|---|---|
| `name` | Required. Names the log `$ANALYSIS_ML_LOGS_DIR/chain/<name>.log`, and the run of a training that sets no `run_name`. Two trainings cannot have the same run name, because it is the directory of their checkpoints. |
| `command`, `config_name` | Replace the ones at the top. |
| `overrides` | Hydra overrides, after the ones at the top. |
| `args` | Flags of the command, for example `"--folds 0"`. |
| `vram` | GPU memory in GB. The step gets one GPU and starts next to the running steps if this much is left on it. Without `vram` it runs alone, and can use all GPUs. |
| `cpus` | CPUs that only this step uses. Set it for trainings that run at the same time, so that their dataloaders do not slow each other down. |

The steps start in the order of the file. After a failed step no new one starts, unless `keep_going` is `true`. Every step is a process of its own, so its GPU memory is free again when it ends, also after a crash.

`--resume` goes on after a crash or a reboot: the steps that are done are skipped, and the `train` steps continue from their `last.ckpt`. All other commands, also `train-kfold`, start again. Use it from the start, a training without it may not keep a `last.ckpt`.

!!! warning "The memory is not measured"
    `vram` is only what you write. A training that takes more can run out of memory, and take the ones next to it down.

[`seesawml arc chain`](arc.md#several-commands-in-one-job) sends a chain as one job.

### `seesawml arc`

Submit any `seesawml` subcommand as an ARC job on the GPUs of Vega or Arnes, or a long training as [one short job after another](arc.md#long-trainings-as-short-jobs). Unlike `condor` and `slurm` this submits the job, use `--dry-run` to only write the files. `seesawml arc status`, `track`, `kill` and `clean` handle the jobs that were sent before. See the [ARC guide](arc.md) for the full flag reference, the container and staging rules, and how to ask for more than one GPU.

### `seesawml condor`

Submit any `seesawml` subcommand as an HTCondor job. See the [lxplus guide](lxplus.md) for full flag reference and examples.

### `seesawml slurm`

Submit any `seesawml` subcommand as a Slurm job. See the [Slurm guide](slurm.md) for full flag reference and examples.
