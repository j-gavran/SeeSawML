# Tuning

`tune_config` describes one [optuna](https://optuna.org) study: which hyperparameters
[`seesawml tune`](../start/run.md#seesawml-tune) samples, over what ranges, and which score decides
whether a trial was good. One trial is one training run.

The group is optional. Add it to the `defaults` of the entry-point YAML to tune:

```yaml
defaults:
  - training_config: 2L_training
  - tune_config: 2L_tune
```

Every other command ignores the group, so one entry point serves both a plain `train` and a `tune`.

## The study

| Key | Default | Description |
|---|---|---|
| `study_name` | required | Name of the study. Rerunning with the same name and `storage` continues it instead of starting over. |
| `storage` | required (may be `null`) | Where optuna keeps the trials, usually a `sqlite:///<file>.db`. The directory is created if it does not exist. `null` keeps the study in memory, so it is lost when the command exits. |
| `monitor` | required | The metric a trial reports. The best value a monitored checkpoint saw during that run, which is the same signal `training_config.training.monitor` watches. |
| `direction` | `minimize` | `minimize` for a loss, `maximize` for an accuracy or an AUC. |
| `max_epochs` | `null` | Epochs of one trial. It overrides `epochs` and `max_epochs` of `training_config.training` for the study only, so the model you train afterwards keeps its own schedule. `null` leaves the schedule alone. |
| `sampler` | `TPESampler` | Any class of `optuna.samplers`. `TPESampler` learns from the trials so far, `RandomSampler` is a plain scan. |
| `pruner` | `null` | Any class of `optuna.pruners`, for example `MedianPruner` to stop a trial whose score trails the trials before it. `null` runs every trial to the end. |
| `n_trials` | required | How many trials this process runs. |
| `timeout` | `null` | Seconds after which no new trial is started. `null` is no limit. |

`sampler` and `pruner` take either the name of the class, or a mapping of its `name` and the
arguments to build it with.

!!! example "The study of the 2L ParT"
    ```yaml
    study_name: 2L_ParT
    storage: sqlite:///${oc.env:ANALYSIS_ML_OUTPUT_DIR}/optuna/2L_ParT.db
    monitor: val_metrics/total_classification_loss
    direction: minimize
    max_epochs: 10
    sampler: TPESampler
    pruner:
      name: MedianPruner
      n_warmup_steps: 3
    n_trials: 20
    timeout: null
    ```

!!! note "Cap the budget of a trial"
    A trial has to finish for the study to move on, and the WSD schedule has no fixed length: it
    trains until the validation loss stalls and the cooldown has run. Set `max_epochs` to give every
    trial the same, bounded budget. Without it the first trial can run for days.

    Hold off the cooldown as well, by raising the plateau patience to the same budget. A patience of
    the whole budget never fires, so no trial cools down early and scores well by luck:

    ```bash
    seesawml --config-name 2L_config tune ++training_config.training.lr_plateau.patience=10
    ```

    `++` writes the key whether or not the config already has one. A plain `key=value` fails when
    the `lr_plateau` block leaves `patience` out.

## The hyperparameters

Each entry names one hyperparameter: how it is sampled, and the config keys the sampled value is
written to.

| Key | Description |
|---|---|
| `suggest` | `int`, `float` or `categorical`. |
| `low`, `high` | The range, for `int` and `float`. Both ends are included. |
| `log` | Sample the range logarithmically. Use it for a learning rate or a weight decay, where the interesting steps are factors, not differences. |
| `step` | The grid the range is sampled on, for example `0.05` for a dropout. Cannot be combined with `log`. |
| `choices` | The list a `categorical` is drawn from. |
| `targets` | The dotted config keys the sampled value is written to. |

!!! example "One entry of each kind"
    ```yaml
    hyperparameters:
      lr: # log-uniform, into the two keys that hold the same learning rate
        suggest: float
        low: 1.0e-4
        high: 1.0e-3
        log: true
        targets:
          - training_config.training.optimizer.optimizer_params.lr
          - training_config.training.scheduler.scheduler_params.max_lr

      attn_dropout: # a float on a grid of 0.05, so 0.0, 0.05, 0.1 ...
        suggest: float
        low: 0.0
        high: 0.2
        step: 0.05
        targets:
          - backbone_config.backbone.attention.attn_dropout

      depth: # an int, every second value from 4 to 10
        suggest: int
        low: 4
        high: 10
        step: 2
        targets:
          - backbone_config.backbone.depth

      heads: # a categorical, for a value with no useful range
        suggest: categorical
        choices: [4, 8, 16]
        targets:
          - backbone_config.backbone.attention.heads

      embedding_dim: # one value into every key the anchor copied it to
        suggest: categorical
        choices: [96, 128, 192]
        targets:
          - backbone_config.embedding_dim
          - backbone_config.backbone.attention.embedding_dim
          - backbone_config.backbone.particle_attention.pairwise_embedder.embedding_dim
    ```

!!! note "Why `targets` is a list"
    YAML ties values together with an anchor, and the anchor is gone once the file is read:

    ```yaml
    lr: &lr 3.0e-4        # the optimizer lr
    max_lr: *lr           # the stable-phase lr of the WSD schedule, the same number
    ```

    Both keys now hold their own copy, so a trial writing only to the first would train with one
    learning rate and report another. Two targets sample the value once and write it to both.

    A key that reads another through an interpolation (`${backbone_config.embedding_dim}`) needs no
    target, it follows whatever the trial wrote. A target that is not a key of the composed config
    fails the trial by name, so a typo cannot quietly tune nothing.

## The variants

A hyperparameter writes one value. A variant picks one block of config keys, for settings that
only work together.

A variant is a categorical whose choices are blocks. Optuna records which block it picked, so the
study says which one scored better.

| Key | Description |
|---|---|
| `<variant>` | Name of the choice optuna records, for example `pooling`. It takes two or more blocks. |
| `<variant>.<choice>` | Name of one block, and under it the dotted config keys that block sets. |

Blocks are applied before the hyperparameters, so a hyperparameter sharing a key wins. A block may
write a key the config does not have yet, and a `null` counts as absent, which is how a block drops
a key that belongs to another choice.

A study needs `hyperparameters`, `variants`, or both. Two rules come with that, both checked before
the study starts:

- A name is either a hyperparameter or a variant, never both.
- Nothing writes a `tune_config` key. The study is built from them before the first trial, so a
  trial cannot change them.

!!! example "Pooling after the encoder, against a global token"
    ```yaml
    variants:
      pooling:
        multi_query:
          backbone_config.backbone.pooling.kind: cross
          backbone_config.backbone.pooling.mode: multi_query
          backbone_config.backbone.pooling.n_queries: 4
          backbone_config.backbone.pooling.combine: concat
          features_config.composer.add_cls: false
          features_config.stream_fuser.pre_backbone_groups: [met]

        global_token:
          backbone_config.backbone.pooling.kind: class
          backbone_config.backbone.pooling.mode: shared
          backbone_config.backbone.pooling.group: cls
          backbone_config.backbone.pooling.n_queries: null
          backbone_config.backbone.pooling.combine: null
          backbone_config.backbone.pooling.query_dropout: null
          features_config.composer.add_cls: true
          features_config.stream_fuser.pre_backbone_groups: [met, cls]
    ```

    Both readouts are described under [`backbone.pooling`](backbone.md#backbonepooling). The `null`
    keys matter: the cross-pool keys are only valid with `mode: multi_query`, so leaving them set
    would fail every `global_token` trial.
