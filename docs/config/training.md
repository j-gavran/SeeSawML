# `training_config`

## `training`

| Key | Default | Description |
|-----|---------|-------------|
| `max_epochs` | (required) | Maximum number of training epochs. |
| `early_stop_patience` | (required) | Stop training if `monitor` metric does not improve for this many epochs. `null` gives the patience the value of `max_epochs`, which stops the early stopping. The key itself must be present. |
| `monitor` | `val_metrics/loss` | Metric to monitor for early stopping and checkpoint selection. |
| `monitor_mode` | `min` | `min` or `max`. |
| `save_top_k` | `3` | Number of best checkpoints to keep. |
| `save_weights_only` | `false` | Write only the weights into a checkpoint. See the warning below. |
| `save_last` | `false` | Write a resumable `last.ckpt`. Off by default (only needed to resume/continue a run, useless for a normal local run). Set automatically by [`seesawml slurm --n-resubmit`](../start/slurm.md#self-resubmitting-chains). |
| `periodic_checkpointing` | `null` | Step or wall-clock for refreshing `last.ckpt`. See [Periodic checkpointing](#periodic-checkpointing). |
| `gradient_clip_val` | `null` | Gradient norm clip value. `null` disables. |
| `accumulate_grad_batches` | `1` | Number of batches to accumulate before one optimizer step. Use it to train with a large effective batch on a small GPU. |
| `loss` | `null` | Default loss block for the tasks. A task without its own `loss` block uses this one. Same shape as the task-level [`loss`](tasks.md#loss). |
| `source_weights` | `null` | Per-source loss reweighting. `auto` uses power-scaled inverse-frequency, or an explicit `{source_idx: weight}` dict. |
| `source_weight_power` | `1.0` | Exponent for `auto` mode. `1.0` = inverse frequency, `0.0` = uniform. |

!!! warning "`save_weights_only` removes the EMA state"
    A checkpoint written with `save_weights_only: true` holds no shadow weights and no step counter of the [EMA](#trainingema). A run that resumes from such a checkpoint starts the EMA again from the weights of the model. The trainer writes a warning when it sees the two settings together.

### Periodic Checkpointing

With [`save_last`](#training) on, `last.ckpt` is written by the monitored checkpoint at the end of each validation epoch. With large batches or models an epoch can take longer than a whole job, so the job may end (walltime or preemption) before any epoch boundary and leave no resumable `last.ckpt`. Set one of the keys under `periodic_checkpointing` to instead refresh `last.ckpt` on a step or wall-clock.

| Key | Default | Description |
|-----|---------|-------------|
| `periodic_checkpointing.every_n_train_steps` | `null` | Refresh `last.ckpt` every N optimizer steps. |
| `periodic_checkpointing.train_time_interval_minutes` | `null` | Refresh `last.ckpt` at the first batch past every N minutes. |

```yaml
training:
  periodic_checkpointing:
    every_n_train_steps: null         # set one of these
    train_time_interval_minutes: 20
```

This is what makes [self-resubmitting chains](../start/slurm.md#self-resubmitting-chains) usable for long epochs. Each chain link then resumes from the most recent step rather than the last completed epoch.

## `training.optimizer`

| Key | Default | Description |
|-----|---------|-------------|
| `optimizer_name` | (required) | Optimizer class. PyTorch optimizer or any optimizer from [pytorch-optimizer](https://pytorch-optimizers.readthedocs.io/en/latest/). |
| `optimizer_params.lr` | (required) | Peak learning rate. Must equal `scheduler_params.max_lr` if provided. |
| `optimizer_params.no_decay_1d` | `false` | When `true`, 1D parameters (biases, norm scales, embeddings) are placed in a separate param group with `weight_decay=0`. The key also works one level up, directly under `optimizer`. |

All other keys under `optimizer_params` (`weight_decay`, `betas`, `eps`, `momentum`, etc.) are forwarded straight to the optimizer's constructor. Defaults and accepted keys depend on which optimizer you picked - check [torch.optim](https://docs.pytorch.org/docs/stable/optim.html#algorithms) or the [pytorch-optimizer](https://pytorch-optimizers.readthedocs.io/en/latest/) reference for the specific class.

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

## `training.scheduler`

The whole block is optional. Remove `scheduler` from the config to train at the constant learning rate of `optimizer_params.lr`. Do not write `scheduler_name: null` for this, because the run then stops with a `TypeError`.

| Key | Default | Description |
|-----|---------|-------------|
| `scheduler_name` | (required) | Scheduler class. See [Choosing a scheduler](#choosing-a-scheduler) below. |
| `scheduler_params` | `{}` | Scheduler-specific parameters passed straight to the constructor. |
| `interval` | `step` | When the scheduler advances. `step` or `epoch`. |
| `monitor` | `val_metrics/loss` | Metric watched by plateau-style schedulers. Ignored otherwise. |

### Choosing a Scheduler

Most fixed-budget runs use `OneCycleLR` or `OneCycleLRWithTail`. Use `WSD` if you want a long flat-at-peak phase and a sharp cooldown, typically for continual-training setups. The `WarmupFlat*Decay` family is the per-epoch counterpart of WSD.

| `scheduler_name` | Shape | Use when |
|---|---|---|
| `OneCycleLR` | warmup -> cosine decay to `final_lr` | Fixed-budget run. Raises `ValueError` if stepped past `total_steps`. |
| `OneCycleLRWithTail` | same as `OneCycleLR`, then pinned at `final_lr` | Same shape, but training continues at the floor LR past `total_steps` instead of erroring out. |
| `WSD` | warmup -> flat at peak -> cosine or `1-sqrt` cooldown to `min_lr_ratio * lr` | Continual training, where a long flat-at-peak phase is desired and the decay boundary is known up front. Pair with [`ema.reset_at_step`](#setting-reset_at_step-and-decay_after_reset). |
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
    Each scheduler declares a per-step or per-epoch step unit via a `STEP_UNIT` class attribute. The `OneCycleLR*`, `WSD`, `LinearWarmup`, `CosineWarmup`, `AttentionWarmup`, and `SqrtExpWarmup` schedulers are per-step. The `FlatDecay` and `WarmupFlat*Decay` schedulers are per-epoch. Set `scheduler.interval` to match, otherwise training raises at startup with a message naming the expected unit.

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

## `training.ema`

Exponential moving average of model weights via `EMACallback`. For the callback of Lightning instead, see [`training.lit_ema`](#traininglit_ema). Set one of the two blocks. Both blocks together stop the run with an error.

Shadow weights are a second copy of the model parameters maintained alongside the
training weights. They are never used during the forward or backward pass - training
always runs on the original (fast) weights. At validation and test time the shadow
weights are swapped into the model so that metrics reflect the averaged parameters, then
swapped back out before the next training step. Checkpoints also save the shadow weights,
so inference uses the averaged model. The update rule is the one of
[arxiv:1703.01780](https://arxiv.org/abs/1703.01780), which keeps the
same kind of averaged copy of the weights.

Configure the decay warmup the same way as the `OneCycleLR` scheduler block: describe the
run by steps per epoch and epochs, and the warmup length as a fraction of the run. The
raw decay parameters are derived from these, so there is nothing to hand-solve.

| Key | Default | Description |
|-----|---------|-------------|
| `steps_per_epoch` | (required) | Optimizer steps per epoch. Keep equal to the scheduler value. |
| `epochs` | (required) | Total training epochs. `total_steps = steps_per_epoch * epochs`. |
| `pct_start` | (required) | Fraction of total steps in (0, 1) at which the warmup ramp reaches the target decay. |
| `decay` | `null` | Target EMA decay. Set exactly one of `decay` or `window_pct`. |
| `window_pct` | `null` | Averaging window as a fraction of total steps. Derives `decay`. |
| `warmup_power` | `0.6667` | Ramp shape exponent (> 0). `2/3` matches Adam's default EMA warmup. |
| `min_decay` | `0.0` | Minimum decay during warmup. `0.0` lets decay grow from 0. |
| `reset_at_step` | `null` | One-time shadow weight reset at this global step (WSD cooldown boundary). `null` disables. |
| `decay_after_reset` | `null` | EMA decay to use after the reset fires. `null` keeps `decay`. |

!!! example "EMA config"
    ```yaml
    ema:
      steps_per_epoch: 4096   # keep equal to the OneCycleLR value
      epochs: 50
      pct_start: 0.048        # warmed up after ~4.8% of training
      window_pct: 0.0049      # ~1000-step averaging window -> decay ~0.999
    ```

The derived values are logged at startup. With $T$ the total steps,
$w$ = `window_pct`, $t_w$ = `pct_start` $\cdot\ T$ and $p$ = `warmup_power`,
the resolver computes

$$
\alpha = 1 - \frac{1}{w \cdot T}
\qquad
\gamma = \frac{t_w}{(1 - \alpha)^{-1/p} - 1}
$$

so that the raw warmup ramp crosses the target decay exactly at step $t_w$, after which
the clamp holds it there.

!!! tip "Sizing the schedule"
    A window of roughly 0.5-2% of the total steps is a practical starting point, so
    `window_pct` between `0.005` and `0.02`. A larger window produces smoother shadow
    weights but makes the EMA lag further behind the model as it converges. Set
    `pct_start` to 5-10% so the EMA is fully warmed up for most of the run. Because both
    knobs are fractions, a base config can fix them once and channel configs only need to
    override `steps_per_epoch` and `epochs` to match their scheduler.

!!! warning "Config inheritance"
    Exactly one of `decay` or `window_pct` must be set. When a channel config inherits a
    base that sets one of the pair and switches to the other, it must null out the key it
    replaces. `warmup_gamma` is no longer a config key - it is derived from `pct_start`,
    so remove it from any old config (a leftover value is ignored, not read).

### Warmup Formula

The config above resolves to a decay $\alpha$ and a scale $\gamma$. The effective decay
the callback applies at step $t$ is

$$
d(t) = 1 - \left(1 + \frac{t}{\gamma}\right)^{-p}
$$

$$
\alpha_t = \operatorname{clamp}(d(t),\ \alpha_{\min},\ \alpha)
$$

where $p$ = `warmup_power`, $\alpha_{\min}$ = `min_decay`, and $\alpha$ is the target
decay. At step 0, $\alpha_0 = \alpha_{\min}$. As $t \to \infty$, $d(t) \to 1$ and the
clamp holds $\alpha_t$ at $\alpha$.

$\alpha_t$ is the decay used directly in the shadow weight update each step:

$$
\text{shadow} \leftarrow \alpha_t \cdot \text{shadow} + (1 - \alpha_t) \cdot \theta
$$

where $\theta$ is the current model parameters. During warmup $\alpha_t$ is small, so
the shadow tracks the model closely. After the ramp it stabilizes at the target decay
and the shadow averages over a window of $\approx 1/(1-\alpha)$ steps.

The target decay sets the EMA averaging window - the characteristic number of steps
over which the shadow weights are averaged, $\text{window} = 1/(1 - \alpha)$:

| `decay` | window | character |
|---|---|---|
| 0.990 | 100 steps | very responsive, tracks model closely |
| 0.999 | 1 000 steps | moderate |
| 0.9999 | 10 000 steps | slow, lags behind recent updates |

### Setting `reset_at_step` and `decay_after_reset`

These are only relevant for WSD-style schedules (Warmup-Stable-Decay). Leave both
`null` when using `OneCycleLR` or cosine annealing.

The problem `reset_at_step` solves: during the stable phase the shadow accumulates a
long-running average of stable-phase weights. When the decay/cooldown phase starts, the
model weights shift rapidly downward in loss. The shadow lags behind, dominated by the
stable-phase soup, and the EMA checkpoint at the end of cooldown is contaminated by it.

`reset_at_step` fires a one-time hard copy of the current model parameters into the
shadow at the start of the decay phase. After the reset the warmup ramp does **not**
re-engage - the new `decay_after_reset` takes effect immediately and stays constant.

**Setting `reset_at_step`**

Set it to the first step of the decay phase:

```python
reset_at_step = num_warmup_steps + num_stable_steps
# e.g. 10853 + 188120 = 198973
```

**Setting `decay_after_reset`**

The cooldown phase is typically much shorter than the stable phase, so the post-reset
window should be smaller to avoid the shadow still lagging at the end of training. A
window of 5-10% of the decay-phase length is a reasonable starting point:

```python
decay_steps = num_decay_steps  # e.g. 162797
window_after = decay_steps * 0.05  # 8140 steps
decay_after_reset = 1 - 1 / window_after  # ≈ 0.9999
```

If `decay_after_reset` is `null`, it inherits `decay` - the same window as before the
reset. That is usually too large for a short cooldown phase.

!!! warning "WSD reset and OneCycleLR"
    `reset_at_step` must be `null` for `OneCycleLR` and cosine schedules. The reset is
    designed for the sharp stable-to-decay boundary in WSD and has no meaningful
    analogue in smooth schedules.

### Other Parameters

**`warmup_power`** shapes the curvature of the ramp. The default $\tfrac{2}{3}$ matches
the EMA warmup exponent used in Adam. Set to `0` to disable the ramp entirely and use
a constant `decay` from step 0 (equivalent to the standard EMA without warmup).

**`min_decay`** is the floor applied during warmup. The default `0.0` lets the effective
decay start at 0, making the shadow a pure copy of the model at step 1 and ramping up
from there. A non-zero value (e.g. `0.5`) forces the shadow to carry at least some
memory from the very first step, which can reduce early-epoch val metric noise if the
model changes rapidly at the start of training.

## `training.lit_ema`

The other way to average the weights. This block builds the `EMAWeightAveraging` callback of Lightning in place of the `EMACallback` of SeeSawML. It holds the decay constant, so it has no warmup ramp and no reset. Use [`training.ema`](#trainingema) when you want those two.

Set `ema` or `lit_ema`, not both. Two blocks together stop the run with an error.

| Key | Default | Description |
|-----|---------|-------------|
| `decay` | `0.999` | EMA decay. The averaging window is `1 / (1 - decay)` steps. |
| `update_every_n_steps` | `1` | Number of steps between two updates of the average. |
| `update_starting_at_step` | `null` | First step of the averaging. `null` starts at the first step. |
| `update_starting_at_epoch` | `null` | First epoch of the averaging. `null` starts at the first epoch. |
| `device` | `null` | Device that holds the averaged weights. `null` keeps them on the device of the model. Use `cpu` to save GPU memory. |
| `use_buffers` | `true` | Average the buffers of the model as well as the parameters. |

!!! example "Lightning EMA config"
    ```yaml
    lit_ema:
      decay: 0.999
      update_every_n_steps: 1
      device: cpu
    ```
