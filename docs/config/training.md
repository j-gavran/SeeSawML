# `training_config`

## `training`

| Key | Default | Description |
|-----|---------|-------------|
| `epochs` | `null` | The value that `max_epochs` interpolates. `seesawml tune` sets both to the epochs of a trial. |
| `max_epochs` | `null` | Maximum number of training epochs. An epoch is one pass over the training events. `null` is unbounded, see [Unbounded runs](#unbounded-runs). Normally interpolated from `epochs`. |
| `max_steps` | `-1` | Absolute global-step budget. `-1` is unbounded. Global steps are restored on resume, so a run that continues from step $N$ needs `max_steps` counted from 0, not from $N$. |
| `max_time` | `null` | Wall-clock budget as `"DD:HH:MM:SS"`. The run stops and writes a checkpoint instead of being killed mid-write when the job runs out of time. |
| `early_stop_patience` | `null` | Stop training if `monitor` does not improve for this many validations. `null` disables early stopping, for example when the cooldown of [`lr_plateau`](#traininglr_plateau) ends the run. |
| `early_stop_min_delta` | `0.0` | How much `monitor` has to improve to count as an improvement, as an absolute difference. `0.0` counts every improvement. |
| `lr_plateau` | `null` | Watch the monitored metric and lower the learning rate when it stalls. See [`training.lr_plateau`](#traininglr_plateau). |
| `monitor` | `val_metrics/loss` | Metric to monitor for early stopping and checkpoint selection. |
| `monitor_mode` | `min` | `min` or `max`. |
| `save_top_k` | `3` | Number of best checkpoints to keep. |
| `save_weights_only` | `false` | Write only the weights into a checkpoint. See the warning below. |
| `save_last` | `false` | Write a resumable `last.ckpt`. Off by default (only needed to resume/continue a run, useless for a normal local run). Set automatically by [`seesawml slurm --n-resubmit`](../start/slurm.md#self-resubmitting-chains). |
| `periodic_checkpointing` | `null` | Step or wall-clock for refreshing `last.ckpt`. See [Periodic checkpointing](#periodic-checkpointing). |
| `gradient_clip_val` | `null` | Gradient norm clip value. `null` disables. |
| `accumulate_grad_batches` | `1` | Number of batches to accumulate before one optimizer step. Use it to train with a large effective batch on a small GPU. |
| `loss` | `null` | Default loss block for the tasks. A task without its own `loss` block uses this one. Same shape as the task-level [`loss`](tasks.md#loss). |
| `source_weights` | `null` | Per-source loss reweighting. `auto` uses power-scaled inverse-frequency, or an explicit `{source_idx: weight}` dict. The logged loss of each task uses the same weights. |
| `source_weight_power` | `1.0` | Exponent for `auto` mode. `1.0` = inverse frequency, `0.0` = uniform. |

!!! warning "`save_weights_only` removes the EMA state"
    A checkpoint written with `save_weights_only: true` holds no averaged weights of the [EMA](#trainingema). A run that resumes from such a checkpoint starts the EMA again from the weights of the model. The trainer writes a warning when it sees the two settings together.

### Unbounded Runs

This kind of run does not know its own length. It trains until the loss stops improving
or until the job runs out of wall clock, and only then is the learning rate annealed.
Set `epochs: null` for that. Two things follow from it:

- `max_epochs: null` becomes Lightning's `-1` (no limit).
- `early_stop_patience: null` removes the `EarlyStopping` callback, which can stop the
  run before the learning rate is annealed. Set a number only for a run that is never
  annealed, such as one at a constant learning rate with an [EMA](#trainingema). It then
  ends after that many validations in a row without an improvement of more than
  `early_stop_min_delta`.

The run still validates at the end of each epoch. To validate and to write the checkpoints more often, set
[`experiment_config.val_check_interval`](../start/config_yaml.md#experiment_config-reference) to a number of steps.

Bound the run with `max_steps`, with `max_time`, or by stopping it yourself. With
[`lr_plateau`](#traininglr_plateau) in `cooldown` mode the run also stops by itself, at the first validation
after the cooldown. Keep
[`periodic_checkpointing`](#periodic-checkpointing) on so there is always a recent
`last.ckpt` to continue from:

```yaml
training:
  epochs: null
  max_epochs: ${training_config.training.epochs}
  early_stop_patience: null
  max_time: "00:11:30:00"     # stop and checkpoint before a 12h SLURM job is killed
```

### Periodic Checkpointing

With [`save_last`](#training) on, `last.ckpt` is written by the monitored checkpoint at the end of each validation epoch. With large batches or models an epoch can take longer than a whole job, so the job may end (walltime or preemption) before any epoch boundary and leave no resumable `last.ckpt`. Set one of the keys under `periodic_checkpointing` to instead refresh `last.ckpt` on a step or wall-clock.

| Key | Default | Description |
|-----|---------|-------------|
| `periodic_checkpointing.every_n_train_steps` | `null` | Refresh `last.ckpt` every N optimizer steps. |
| `periodic_checkpointing.train_time_interval_minutes` | `null` | Refresh `last.ckpt` at the first logged step (`experiment_config.log_every_n_steps`) past every N minutes. |

```yaml
training:
  periodic_checkpointing:
    every_n_train_steps: null         # set one of these
    train_time_interval_minutes: 20
```

This is what makes [self-resubmitting chains](../start/slurm.md#self-resubmitting-chains) usable for long epochs. Each chain link then resumes from the most recent step rather than the last completed epoch. A job of [`seesawml arc`](../start/arc.md#long-trainings-as-short-jobs) saves `last.ckpt` before it ends, so there it limits what a crash loses.

## `training.optimizer`

| Key | Default | Description |
|-----|---------|-------------|
| `optimizer_name` | (required) | Optimizer class. PyTorch optimizer or any optimizer from [pytorch-optimizer](https://pytorch-optimizers.readthedocs.io/en/latest/). `Muon` trains the hidden layers with Muon and everything else with AdamW. |
| `optimizer_params.lr` | (required) | Peak learning rate. Must equal `scheduler_params.max_lr` if provided. |
| `optimizer_params.no_decay_1d` | `false` | When `true`, 1D parameters (biases, norm scales, embeddings) are placed in a separate param group with `weight_decay=0`. The key also works one level up, directly under `optimizer`. |
| `optimizer_params.muon` | `null` | `Muon` only. Settings passed to [`torch.optim.Muon`](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html), such as `momentum`, `nesterov`, `ns_steps` or `adjust_lr_fn`. `adjust_lr_fn` defaults to `match_rms_adamw`. |
| `optimizer_params.adamw` | `null` | `Muon` only. Settings passed to [`torch.optim.AdamW`](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) for the parameters Muon does not train, such as `betas`, `eps` or `fused`. |

All other keys under `optimizer_params` (`weight_decay`, `betas`, `eps`, `momentum`, etc.) are forwarded straight to the optimizer's constructor. Defaults and accepted keys depend on which optimizer you picked - check [torch.optim](https://docs.pytorch.org/docs/stable/optim.html#algorithms) or the [pytorch-optimizer](https://pytorch-optimizers.readthedocs.io/en/latest/) reference for the specific class. `Muon` is the exception: it takes `lr` and `weight_decay` only, and every other key goes under `muon` or `adamw`, so a `betas` at the top level raises a `TypeError`.

!!! example "AdamW vs Lion"
    ```yaml
    optimizer:
      optimizer_name: AdamW
      optimizer_params:
        lr: 5.0e-4
        weight_decay: 5.0e-2
        betas: [0.9, 0.999]
        no_decay_1d: true

    optimizer:
      optimizer_name: Lion
      optimizer_params:
        lr: 3.0e-5            # Lion typically wants ~10x smaller LR than AdamW
        weight_decay: 0.5     # and ~10x larger weight decay
        betas: [0.95, 0.98]
        no_decay_1d: true
    ```

!!! example "Muon with the AdamW settings shared"
    ```yaml
    optimizer:
      optimizer_name: Muon
      optimizer_params:
        lr: 3.0e-4
        weight_decay: 0.01
        no_decay_1d: true
        muon:
          momentum: 0.95
        adamw:
          betas: [0.9, 0.95]
    ```

## `training.finetune`

Per-block learning rates for a run started by [`backbone_config.pretrained`](backbone.md#pretrained). A block is the start of a parameter name, as PyTorch names the parameters of the backbone: `main_encoder` covers every parameter under the encoder, such as `main_encoder.layers.0.attn.to_q.weight`, and `composer.embedders.jet` covers the jet embedder only. When two blocks cover the same parameter, the longer, more specific one wins.

| Key | Default | Description |
|-----|---------|-------------|
| `freeze` | `[]` | Blocks that train at learning rate zero during the first stage. |
| `unfreeze_after_steps` | `null` | Optimizer steps of the first stage. After that many steps the frozen blocks train at their `lr_scales` value. `null` keeps them frozen for the whole run. |
| `lr_scales` | `{}` | Multiplier of the scheduled learning rate per block, `1.0` for blocks not listed. |

A frozen block keeps its parameters in the optimizer and its gradients flowing, only its learning rate is zero (AdamW then changes nothing, weight decay included). The scale is applied after every scheduler step, so the block needs a `training.scheduler` with `interval: step`.

!!! example "Finetune recipe"
    Stage 1 (the warmup epoch): the pretrained body sits still while the fresh embedders, the pair bias, and the head learn to speak to it. Stage 2: everything trains, the body at a tenth of the peak rate, the reused embedder at a third.
    ```yaml
    training:
      optimizer:
        optimizer_name: AdamW
        optimizer_params: {lr: 5.0e-4, weight_decay: 0.01, no_decay_1d: true}
      scheduler:
        scheduler_name: OneCycleLRWithTail
        interval: step
        scheduler_params: {steps_per_epoch: 4096, epochs: 20, max_lr: 5.0e-4, pct_start: 0.05}
      finetune:
        freeze: [main_encoder, pool, query_combiner]
        unfreeze_after_steps: 4096
        lr_scales: {main_encoder: 0.1, pool: 0.1, query_combiner: 0.1, composer.embedders.jet: 0.3}
    ```

## `training.scheduler`

The whole block is optional. Remove `scheduler` from the config to train at the constant learning rate of `optimizer_params.lr`. Do not write `scheduler_name: null` for this, because the run then stops with a `TypeError`.

| Key | Default | Description |
|-----|---------|-------------|
| `scheduler_name` | (required) | Scheduler class. See [Choosing a scheduler](#choosing-a-scheduler) below. |
| `scheduler_params` | `{}` | Scheduler-specific parameters passed straight to the constructor. |
| `interval` | `step` | When the scheduler advances. `step` or `epoch`. |
| `monitor` | `val_metrics/loss` | Metric watched by plateau-style schedulers. Ignored otherwise. |

### Choosing a Scheduler

Most fixed-budget runs use `OneCycleLR` or `OneCycleLRWithTail`. Use `WSD` when the run has no known length: it warms up, holds at the peak indefinitely, and only anneals once something tells it to. The `WarmupFlat*Decay` family is the fixed-budget, per-epoch counterpart.

| `scheduler_name` | Shape | Use when |
|---|---|---|
| `OneCycleLR` | warmup -> cosine decay to `final_lr` | Fixed-budget run. Raises `ValueError` if stepped past `total_steps`. |
| `OneCycleLRWithTail` | same as `OneCycleLR`, then pinned at `final_lr` | Same shape, but training continues at the floor LR past `total_steps` instead of erroring out. |
| `WSD` | warmup -> flat at peak -> cooldown to `final_lr`, then held | A run with **no known length**. The cooldown boundary is left open and decided later. See [The WSD scheduler](#the-wsd-scheduler). |
| `SWALR` | anneal from the optimizer's `lr` to `swa_lr`, then held | The SWA recipe of `torch.optim.swa_utils`: a constant learning rate while the weights are averaged. Pair with [`training.ema`](#trainingema). See the example below. |
| `CosineSWALR` | cosine -> anneal to `swa_lr` at `swa_start`, then held | The full SWA recipe in one scheduler: the cosine until `swa_start`, then the constant rate of `SWALR`. Pair with [`training.ema`](#trainingema). See the example below. |
| `WarmupFlatCosineDecay` | warmup -> flat -> cosine decay to `min_lr` (per-epoch) | Same shape as WSD but parameters are in epochs, not steps. |
| `WarmupFlatLinearDecay` | warmup -> flat -> linear decay to `min_lr` (per-epoch) | As above, with a linear cooldown. |
| `CosineWarmup` | warmup -> single cosine decay to `min_lr` | Simple warmup + cosine, no flat-at-peak phase. |
| `LinearWarmup` | linear warmup -> constant `max_lr` | Warmup-only, no decay. |
| `FlatDecay` | constant -> decay | Warmup is handled elsewhere or unnecessary. |
| `AttentionWarmup`, `SqrtExpWarmup` | Transformer-style $1/\sqrt{t}$ shape | Reproducing the original "Attention Is All You Need" schedule. |

Any scheduler in [PyTorch's `torch.optim.lr_scheduler`](https://docs.pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate) or [pytorch-optimizer](https://pytorch-optimizers.readthedocs.io/en/latest/) is also resolvable by class name (for example `cosine_annealing_with_warmup`).

!!! tip "Training past the planned budget"
    Stock `OneCycleLR` raises `ValueError` once stepped past `total_steps`. To extend training at the floor LR without rewriting the schedule, switch to `OneCycleLRWithTail`. It is a drop-in subclass with identical parameters that pins LR at `final_lr` after `total_steps`. The cosine shape inside the budget is unchanged.

!!! warning "Interval must match `STEP_UNIT`"
    Each scheduler declares a per-step or per-epoch step unit via a `STEP_UNIT` class attribute. The `OneCycleLR*`, `WSD`, `CosineSWALR`, `LinearWarmup`, `CosineWarmup`, `AttentionWarmup`, and `SqrtExpWarmup` schedulers are per-step. The `FlatDecay` and `WarmupFlat*Decay` schedulers are per-epoch. Set `scheduler.interval` to match, otherwise training raises at startup with a message naming the expected unit. Schedulers from PyTorch or pytorch-optimizer, `SWALR` included, declare no unit and follow whatever `interval` says.

!!! example "Cosine annealing with warmup"
    Resolved via `pytorch-optimizer`. Cosine decay from `max_lr` to `min_lr` over `first_cycle_steps` after a linear warmup. `cycle_mult` and `gamma` control multi-cycle behavior (cycle length grows by `cycle_mult` and peak LR multiplies by `gamma` each restart). Set `cycle_mult: 1.0` and let the run end inside the first cycle for a plain single-decay schedule.

    ```yaml
    scheduler:
      scheduler_name: cosine_annealing_with_warmup
      scheduler_params:
        first_cycle_steps: 66240    # max_epochs x steps/epoch
        cycle_mult: 1.0             # 1.0 = no cycle-length growth
        max_lr: 1.0e-4
        min_lr: 1.0e-6
        warmup_steps: 4416          # ~6.7% of first_cycle_steps
        gamma: 0.8                  # peak LR multiplier per restart (unused when cycle_mult=1)
    ```

!!! example "Constant learning rate with EMA (SWA style)"
    `SWALR` anneals from `optimizer_params.lr` to `swa_lr` over `anneal_epochs` and then holds there for the rest of the run. With `interval: step` (the default) `anneal_epochs` counts optimizer steps, so the same block gives a warmup when `lr` is below `swa_lr` and an anneal down when it is above. The averaged weights come from the [`ema`](#trainingema) block, which is independent of the scheduler: any scheduler can be paired with it.

    ```yaml
    optimizer:
      optimizer_name: AdamW
      optimizer_params:
        lr: 3.0e-4              # SWALR anneals from here...

    scheduler:
      scheduler_name: SWALR
      interval: step
      scheduler_params:
        swa_lr: 1.0e-4          # ...to here, then holds
        anneal_epochs: 2000     # optimizer steps, because interval is step
        anneal_strategy: linear # linear | cos

    ema:
      window_steps: 2000
    ```

!!! example "Cosine, then SWA (the torch recipe)"
    `CosineSWALR` is the two-phase recipe of the `AveragedModel` docs in one scheduler: a cosine from `optimizer_params.lr` to `min_lr` over `T_max` steps, cut off at `swa_start`, where the rate is annealed to the constant `swa_lr` over `anneal_steps` and held. Set `T_max` equal to `swa_start` to let the cosine finish before the switch. The [`ema`](#trainingema) block averages the weights from the switch on: `average: swa` with `start_at_step` equal to `swa_start` is the textbook uniform average, `window_steps` instead gives an exponential one that needs no start step because the cosine phase fades out of it on its own.

    ```yaml
    optimizer:
      optimizer_name: AdamW
      optimizer_params:
        lr: 3.0e-4              # peak of the cosine

    scheduler:
      scheduler_name: CosineSWALR
      interval: step
      scheduler_params:
        T_max: 300000           # cosine horizon, in optimizer steps
        swa_start: 160000       # switch to the constant rate here
        swa_lr: 1.0e-4
        min_lr: 1.0e-6
        anneal_steps: 2000      # from the cosine's rate at the switch to swa_lr
        anneal_strategy: cos    # cos | linear

    ema:
      average: swa            # uniform average of the SWA phase
      start_at_step: 160000   # = swa_start
    ```

### The WSD Scheduler

`WSD` (warmup, stable, decay) is the scheduler for a run with no known length. It warms
up, then holds at `max_lr` for as long as the run lasts, and enters its decay phase only
once `decay_start_step` becomes known.

| Key | Default | Description |
|-----|---------|-------------|
| `warmup_steps` | (required) | Linear warmup length in optimizer steps. `0` starts straight at `max_lr`. |
| `max_lr` | (required) | Stable-phase learning rate. |
| `decay_steps` | `null` | Length of the decay phase in optimizer steps. Leave it out for a run that never decays, such as [`lr_plateau`](#traininglr_plateau) in `drop` mode. Asking for a decay without it or `decay_steps_perc` is an error. |
| `decay_steps_perc` | `null` | Length of the decay phase as a fraction of the stable-phase steps, `0.1` is 10%. Set this or `decay_steps`, not both. |
| `min_lr` | `1e-6` | Learning rate at step 0. |
| `final_lr` | `1e-6` | Learning rate at the end of the decay phase, held from then on. `null` keeps the default. |
| `anneal_strategy` | `linear` | Cooldown shape: `linear`, `inv_sqrt` ($1-\sqrt{p}$) or `cos`. `null` keeps the default. |
| `decay_start_step` | `null` | Global step the decay begins at. `null` stays in the stable phase. |

There are three ways to bring the learning rate down. All three use this same scheduler,
and the choice is made in the YAML, not in the code.

**1. Manual, two runs.** Leave `decay_start_step: null` and configure no
[`lr_plateau`](#traininglr_plateau) block. Watch `val_metrics/loss`, stop the run when it
turns up, then start a second run that resumes the checkpoint and names the step to
anneal from. The step is in the checkpoint filename (`..._step=<N>_...`):

```bash
seesawml --config-name your_model train \
  training_config.training.scheduler.scheduler_params.decay_start_step=<N> \
  training_config.training.max_steps=<N + decay_steps> \
  backbone_config.checkpoint.load=<dir>/last.ckpt \
  backbone_config.checkpoint.continue_training=true
```

With `decay_steps_perc`, the decay length is `decay_steps_perc x (N - warmup_steps)`.

**2. Automatic cooldown.** Set `lr_plateau.mode: cooldown`. One run: when the monitored
metric stalls, the scheduler enters its decay phase once, and the run stops at the first
validation after the decay phase.

**3. Automatic drops.** Set `lr_plateau.mode: drop`. The decay phase is never entered.
Instead the stable learning rate is multiplied by `factor` on every stall, which is what
`ReduceLROnPlateau` does, but keeping the warmup phase.

!!! warning "The schedule comes from the config, not from the checkpoint"
    `WSDScheduler.load_state_dict` restores only the step counter. Everything else, the
    learning rates, `decay_steps`, `decay_steps_perc`, `anneal_strategy`, comes from the
    YAML of the run being started. Without this, a cooldown run resuming a stable-phase
    checkpoint would inherit that checkpoint's `decay_start_step: null` and silently never
    anneal.

    `decay_start_step` is the one exception: when the config leaves it `null`, the value
    in the checkpoint is used instead, so a cooldown that `lr_plateau` started survives a
    resubmit.

## `training.lr_plateau`

Optional. Watches a validation metric and lowers the learning rate when it stops
improving, so an unbounded run can finish without babysitting. It drives the
[`WSD` scheduler](#the-wsd-scheduler) and raises at startup with any other scheduler.
Omit the block for the manual two-run flow.

| Key | Default | Description |
|-----|---------|-------------|
| `mode` | `cooldown` | `cooldown` fires once and hands the rest of the run to the decay phase, and the run stops at the first validation after it. `drop` stays armed and multiplies the stable learning rate by `factor` on every stall. |
| `monitor` | `val_metrics/loss` | Metric key to watch. A rising validation loss is the signal WSD cares about, and it moves before accuracy does. |
| `monitor_mode` | `min` | `min` or `max`. |
| `patience` | `3` | Validations without improvement before firing. |
| `min_delta` | `0.0` | How much the metric has to move to count as an improvement. |
| `factor` | `0.3` | `drop` mode only. Multiplier applied on each stall. |
| `min_lr` | `1e-6` | `drop` mode only. Floor the drops clamp to. |

```yaml
lr_plateau:
  mode: cooldown
  monitor: val_metrics/loss
  monitor_mode: min
  patience: 3
```

The trigger persists its counters, so `patience` is not reset by a resubmit. In `drop`
mode it also replays the drops it already made, because the scheduler itself takes
`max_lr` from the config.

## `training.ema`

Exponential moving average of the model weights via `EMACallback`, built on Lightning's
[`WeightAveraging`](https://pytorch-lightning.readthedocs.io/en/2.6.1/pytorch/api/lightning.pytorch.callbacks.WeightAveraging.html)
callback and [`torch.optim.swa_utils.AveragedModel`](https://docs.pytorch.org/docs/stable/optim.html#weight-averaging-swa-and-ema).

The averaged copy is a second set of the model parameters, updated once per optimizer
step with a constant decay and never used in the forward or backward pass of training.
For validation the averaged parameters are swapped into the model, so the metrics reflect
them, and swapped back out before the next training step. The update
rule is the one of [arxiv:1703.01780](https://arxiv.org/abs/1703.01780).

| Key | Default | Description |
|-----|---------|-------------|
| `average` | `ema` | `ema` for the exponential average, `swa` for the uniform average of `torch.optim.swa_utils`, every update weighted equally. `swa` takes no `decay` or `window_steps`. |
| `window_steps` | `null` | Averaging window in optimizer steps, `decay = 1 - 1 / window_steps`. Set exactly one of `window_steps` or `decay`. |
| `decay` | `null` | The decay itself, in (0, 1). Set exactly one of `decay` or `window_steps`. |
| `start_at_step` | `null` | Global step of the first update. Until then validation, checkpoints and the end of training use the live weights. `null` averages from the first step. A uniform `swa` average needs it, or everything before the SWA phase lands in the average. |
| `tasks` | `null` | Average only the heads of these tasks (the `name` or `task_name` of each). Every other parameter stays live in validation, checkpoints and at the end of training. Use it for a head whose loss is much noisier than the rest of the model. `null` averages the whole model. |
| `until_decay` | `false` | Average in the stable phase of the `WSD` scheduler only. The decay phase then starts from the averaged weights, and from there on validation, checkpoints and the end of training use the live weights. |

!!! example "EMA config"
    ```yaml
    ema:
      window_steps: 15000       # decay = 1 - 1/15000
    ```

!!! example "EMA of the weight head only"
    ```yaml
    ema:
      window_steps: 1000
      tasks: [weight_reg]
    ```

!!! example "EMA of the stable phase, then a cooldown from it"
    [`lr_plateau`](#traininglr_plateau) then watches the validation loss of the averaged weights, which is less noisy.

    ```yaml
    ema:
      window_steps: 1000
      until_decay: true
    ```

!!! example "Uniform SWA average"
    ```yaml
    ema:
      average: swa
      start_at_step: 160000     # the switch step of a CosineSWALR schedule
    ```

The decay and `start_at_step` are never stored in the checkpoint. A resumed run takes them
from its own config.

!!! tip "Sizing the window"
    A window of one to two thousand steps already removes most of the step-to-step noise of
    the weights, and at a few percent of a WSD `decay_steps` it never lags the cooldown, so
    the average at the end of the anneal is the annealed model. A longer window gives
    smoother weights during the stable phase but lags further behind once the learning rate
    moves.
