"""EMA (Exponential Moving Average) callback.

EMA maintains a running average of model parameters for smoother evaluation.

Memory note: EMA stores a full copy of all trainable parameters (shadow).
During validation, a second copy (backup) is briefly held. Total overhead
is 2x model size permanently, 3x during validation.
"""

from __future__ import annotations

import logging
from typing import Any

import lightning as L
import torch


class EMACallback(L.Callback):
    """Exponential Moving Average of model parameters.

    Maintains shadow weights updated each training step:

    $$
    \\text{shadow} \\leftarrow \\alpha \\cdot \\text{shadow} + (1 - \\alpha) \\cdot \\theta
    $$

    During validation and testing, shadow weights are swapped into the model
    so that metrics reflect the averaged parameters. Training always uses the
    original (fast) weights.

    **Checkpoint behaviour**

    Lightning reorders callbacks internally, placing Checkpoint
    subclasses (`ModelCheckpoint`) *last* in `on_validation_end`.
    This means the EMA swap-back to training weights happens *before*
    the checkpoint is saved. To handle this robustly,
    `on_save_checkpoint` replaces the captured `state_dict` with EMA
    shadow weights regardless of hook firing order, and saves the
    training (fast) weights separately for correct resume.

    `save_weights_only` must be `False` on the trainer's
    `ModelCheckpoint` when EMA is active so that `on_save_checkpoint`
    fires and the EMA shadow state is persisted across checkpoints.

    **Warmup**

    Without warmup, the shadow at step $t$ is
    $\\alpha^t \\theta_0 + (1 - \\alpha^t) \\bar{\\theta}$,
    where $\\bar{\\theta}$ is the running weighted average of all past parameters
    (the value the shadow converges to once $\\alpha^t \\to 0$).
    With `decay=0.99999`, the init component is still ~69% after one 37.8k-step epoch,
    so early-epoch val metrics reflect a near-random model. The warmup schedule
    (timm-style) uses a time-varying effective decay:

    $$
    \\alpha_t = 1 - \\left(1 + \\frac{t}{\\gamma}\\right)^{-p}, \\quad
    \\alpha_t = \\mathrm{clamp}(\\alpha_t,\\, \\alpha_{\\min},\\, \\alpha)
    $$

    The ramp starts near 0 (shadow tracks the model closely) and the raw formula
    asymptotes to 1, not `decay`. The clamp applies two bounds: the ceiling
    `decay` ($\\alpha$) prevents the effective decay from ever exceeding the
    target window, and the floor `min_decay` ($\\alpha_{\\min}$) keeps the shadow
    from being a pure copy of the model on early steps. Defaults
    `warmup_gamma=1, warmup_power=2/3` reach ~0.999 by step ~31.6k
    (roughly one epoch at typical HEP batch sizes) - set `warmup_power=0` to
    disable the ramp and fall back to constant decay.

    Parameters
    ----------
    decay : float
        Target EMA decay rate in (0, 1). Effective averaging window ~ 1/(1-decay) steps.
        Typical values: 0.999 (short training), 0.9999 (long), 0.99999 (very long).
    warmup_gamma : float
        Warmup schedule gamma (> 0). Controls the step scale of the ramp.
    warmup_power : float
        Warmup schedule power (>= 0). 0 disables the ramp (constant decay).
    min_decay : float
        Floor for effective decay during warmup. Useful if you want the shadow to
        carry at least some memory even at step 1.
    reset_at_step : int | None
        If set, perform a one-time warm-restart on the Nth training-batch update
        (1-indexed: ``reset_at_step=1`` resets on the very first update).
        On that step, shadow weights are copied from current model parameters
        (and BN buffers) — that step's lerp is replaced by the copy. Subsequent
        steps update normally. Designed for WSD-style schedules: pass the step
        at which the decay (cooldown) phase begins so the EMA averages the
        actually-decayed weights instead of the stable-phase soup.
    decay_after_reset : float | None
        Target decay to use after the reset fires. Defaults to ``decay`` when
        ``None`` (same window before and after — only the shadow is restarted).
        Set to a smaller value (e.g. 0.99 vs 0.9999) to give the cooldown-phase
        EMA a shorter averaging window — usually the whole point of cooldown
        EMA, since the cooldown phase itself is short and a long window would
        still be dominated by the post-reset transient. The warmup ramp does
        not re-engage after reset; the new decay takes effect immediately.
        Ignored if ``reset_at_step`` is None or the reset never fires.

    """

    def __init__(
        self,
        decay: float = 0.9999,
        warmup_gamma: float = 1.0,
        warmup_power: float = 2.0 / 3.0,
        min_decay: float = 0.0,
        reset_at_step: int | None = None,
        decay_after_reset: float | None = None,
    ) -> None:
        super().__init__()
        if not 0.0 < decay < 1.0:
            raise ValueError(f"EMA decay must be in (0, 1), got {decay}")
        if warmup_gamma <= 0.0:
            raise ValueError(f"warmup_gamma must be > 0, got {warmup_gamma}")
        if warmup_power < 0.0:
            raise ValueError(f"warmup_power must be >= 0, got {warmup_power}")
        if not 0.0 <= min_decay <= decay:
            raise ValueError(f"min_decay must be in [0, decay={decay}], got {min_decay}")
        if reset_at_step is not None and reset_at_step < 1:
            raise ValueError(f"reset_at_step must be >= 1 or None, got {reset_at_step}")
        if decay_after_reset is not None and not 0.0 < decay_after_reset < 1.0:
            raise ValueError(f"decay_after_reset must be in (0, 1) or None, got {decay_after_reset}")
        self.decay = decay
        self.warmup_gamma = warmup_gamma
        self.warmup_power = warmup_power
        self.min_decay = min_decay
        self.reset_at_step = reset_at_step
        # Defaults to the same decay — same window before and after.
        self.decay_after_reset = decay_after_reset if decay_after_reset is not None else decay
        self._shadow: dict[str, torch.Tensor] = {}
        self._backup: dict[str, torch.Tensor] = {}
        self._initialized = False
        self._step: int = 0
        self._reset_done: bool = False

    @classmethod
    def from_schedule(
        cls,
        steps_per_epoch: int | None,
        epochs: int | None,
        pct_start: float | None,
        decay: float | None = None,
        window_pct: float | None = None,
        warmup_power: float = 2.0 / 3.0,
        min_decay: float = 0.0,
        reset_at_step: int | None = None,
        decay_after_reset: float | None = None,
    ) -> EMACallback:
        """Build an EMA callback from an OneCycleLR-style schedule description.

        Describes the warmup the same way `OneCycleLR` describes the LR cycle:
        the run length via `steps_per_epoch` and `epochs`, and the warmup
        length as a fraction `pct_start` of the total steps. The raw warmup
        ramp then crosses the target decay exactly at
        $t_w = \\text{pct\\_start} \\cdot \\text{total\\_steps}$, after which the
        clamp holds it there. This fixes `warmup_gamma` in closed form:

        $$
        \\gamma = \\frac{t_w}{(1 - \\alpha)^{-1/p} - 1}
        $$

        The target decay can be given directly (`decay`) or derived from the
        averaging window expressed as a fraction of the run (`window_pct`):

        $$
        \\alpha = 1 - \\frac{1}{\\text{window\\_pct} \\cdot \\text{total\\_steps}}
        $$

        Parameters
        ----------
        steps_per_epoch : int
            Optimizer steps per epoch. Keep equal to the scheduler value.
        epochs : int
            Total training epochs. `total_steps = steps_per_epoch * epochs`.
        pct_start : float
            Fraction of `total_steps` in (0, 1) at which the warmup ramp
            reaches the target decay.
        decay : float | None
            Target EMA decay in (0, 1). Set either this or `window_pct`.
        window_pct : float | None
            Averaging window as a fraction of `total_steps` in (0, 1).
            Derives `decay` via the window relation above. Set either this
            or `decay`.
        warmup_power : float
            Ramp shape exponent. Must be > 0 in this style (a zero power
            disables the ramp, which contradicts `pct_start`).
        min_decay, reset_at_step, decay_after_reset
            Passed through unchanged, see the class docstring.
        """
        if steps_per_epoch is None or epochs is None or pct_start is None:
            raise ValueError("Schedule-style EMA config requires steps_per_epoch, epochs and pct_start.")

        if not 0.0 < pct_start < 1.0:
            raise ValueError(f"pct_start must be in (0, 1), got {pct_start}.")

        if decay is not None and window_pct is not None:
            raise ValueError("Set exactly one of decay or window_pct, got both.")

        if warmup_power <= 0.0:
            raise ValueError(f"warmup_power must be > 0, got {warmup_power}.")

        total_steps = steps_per_epoch * epochs

        if window_pct is not None:
            if not 0.0 < window_pct < 1.0:
                raise ValueError(f"window_pct must be in (0, 1), got {window_pct}.")

            window_steps = window_pct * total_steps
            if window_steps <= 1.0:
                raise ValueError(
                    f"window_pct * total_steps must be > 1 step, got {window_steps:.2f} "
                    f"(window_pct={window_pct}, total_steps={total_steps})."
                )
            decay = 1.0 - 1.0 / window_steps

        elif decay is None:
            raise ValueError("Set exactly one of decay or window_pct, got neither.")

        warmup_steps = pct_start * total_steps
        warmup_gamma = warmup_steps / ((1.0 - decay) ** (-1.0 / warmup_power) - 1.0)

        logging.info(
            f"EMA resolved: total_steps={total_steps}, "
            f"warmup ends at step {round(warmup_steps)} ({100.0 * pct_start:.1f}% of training), "
            f"decay={decay:.6f} (window ~{1.0 / (1.0 - decay):.0f} steps), "
            f"warmup_gamma={warmup_gamma:.4f}."
        )

        return cls(
            decay=decay,
            warmup_gamma=warmup_gamma,
            warmup_power=warmup_power,
            min_decay=min_decay,
            reset_at_step=reset_at_step,
            decay_after_reset=decay_after_reset,
        )

    def _effective_decay(self) -> float:
        """Step-dependent decay (timm-style warmup).

        At step 0 returns `min_decay`. Asymptotes to `self.decay` as step grows.
        With `warmup_power == 0` returns `self.decay` unchanged.

        After the reset has fired, returns `decay_after_reset` directly.
        The warmup ramp does not re-engage so the new decay takes effect immediately.
        """
        if self._reset_done:
            return self.decay_after_reset
        if self.warmup_power == 0.0:
            return self.decay
        d = 1.0 - (1.0 + self._step / self.warmup_gamma) ** (-self.warmup_power)
        return max(min(d, self.decay), self.min_decay)

    def _init_shadow(self, pl_module: L.LightningModule) -> None:
        """Initialize shadow weights as a copy of current model parameters and BN buffers."""
        for name, param in pl_module.named_parameters():
            if param.requires_grad:
                self._shadow[name] = param.data.clone()
        # Also track BN running statistics so EMA weights get matching BN stats
        for name, buf in pl_module.named_buffers():
            if "running_mean" in name or "running_var" in name:
                self._shadow[name] = buf.data.clone()
        self._initialized = True
        n_params = sum(p.numel() for p in self._shadow.values())
        warmup_desc = (
            "constant (warmup disabled)"
            if self.warmup_power == 0.0
            else f"warmup gamma={self.warmup_gamma}, p={self.warmup_power:.3f}, min_decay={self.min_decay}"
        )
        logging.info(
            f"EMA initialized: target decay={self.decay}, "
            f"window~{1.0 / (1.0 - self.decay):.0f} steps, "
            f"{warmup_desc}, "
            f"{len(self._shadow)} params ({n_params:,} elements)."
        )

    @torch.no_grad()
    def _update(self, pl_module: L.LightningModule) -> None:
        """Update shadow: shadow = decay_t * shadow + (1-decay_t) * param (and BN buffers).

        ``self._step`` is incremented first, so it counts the 1-indexed update
        number (i.e. after the first batch ``self._step == 1``). The reset
        fires on the update where ``self._step == reset_at_step`` for the
        first time and replaces that update's lerp with a copy.
        """
        self._step += 1

        if self.reset_at_step is not None and not self._reset_done and self._step >= self.reset_at_step:
            for name, param in pl_module.named_parameters():
                if name in self._shadow:
                    if self._shadow[name].device != param.device:
                        self._shadow[name] = self._shadow[name].to(param.device)
                    self._shadow[name].copy_(param.data)
            for name, buf in pl_module.named_buffers():
                if name in self._shadow:
                    if self._shadow[name].device != buf.device:
                        self._shadow[name] = self._shadow[name].to(buf.device)
                    self._shadow[name].copy_(buf.data)
            self._reset_done = True
            logging.info(
                f"EMA reset: shadow <- model params at step {self._step} (post-reset decay={self.decay_after_reset})."
            )
            return

        decay = self._effective_decay()
        lerp_weight = 1.0 - decay
        for name, param in pl_module.named_parameters():
            if name in self._shadow:
                # Lazy device migration (handles checkpoint loaded on CPU, model on GPU)
                if self._shadow[name].device != param.device:
                    self._shadow[name] = self._shadow[name].to(param.device)
                self._shadow[name].lerp_(param.data, lerp_weight)
        # Update BN running stats in lockstep with parameter EMA
        for name, buf in pl_module.named_buffers():
            if name in self._shadow:
                if self._shadow[name].device != buf.device:
                    self._shadow[name] = self._shadow[name].to(buf.device)
                self._shadow[name].lerp_(buf.data, lerp_weight)

    def _swap_to_ema(self, pl_module: L.LightningModule) -> None:
        """Replace model params and BN buffers with EMA shadow, backup training state."""
        self._backup.clear()
        for name, param in pl_module.named_parameters():
            if name in self._shadow:
                self._backup[name] = param.data.clone()
                # Lazy device migration for swap path
                if self._shadow[name].device != param.device:
                    self._shadow[name] = self._shadow[name].to(param.device)
                param.data.copy_(self._shadow[name])
        for name, buf in pl_module.named_buffers():
            if name in self._shadow:
                self._backup[name] = buf.data.clone()
                if self._shadow[name].device != buf.device:
                    self._shadow[name] = self._shadow[name].to(buf.device)
                buf.data.copy_(self._shadow[name])

    def _swap_to_training(self, pl_module: L.LightningModule) -> None:
        """Restore training weights and BN buffers from backup."""
        for name, param in pl_module.named_parameters():
            if name in self._backup:
                param.data.copy_(self._backup[name])
        for name, buf in pl_module.named_buffers():
            if name in self._backup:
                buf.data.copy_(self._backup[name])
        self._backup.clear()

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        if not self._initialized:
            self._init_shadow(pl_module)
        self._update(pl_module)

    def on_validation_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if self._initialized:
            self._swap_to_ema(pl_module)

    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if self._initialized and self._backup:
            self._swap_to_training(pl_module)

    def on_test_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if self._initialized:
            self._swap_to_ema(pl_module)

    def on_test_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if self._initialized and self._backup:
            self._swap_to_training(pl_module)

    def on_save_checkpoint(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        checkpoint: dict[str, Any],
    ) -> None:
        # Lightning reorders callbacks so ModelCheckpoint fires last in
        # on_validation_end. By the time on_save_checkpoint fires (inside
        # dump_checkpoint), the EMA swap-back has already happened and the
        # model holds training weights. We fix this by replacing the
        # state_dict values with the EMA shadow — this is ordering-independent.
        if self._initialized:
            for name, shadow_tensor in self._shadow.items():
                if name in checkpoint.get("state_dict", {}):
                    checkpoint["state_dict"][name] = shadow_tensor.clone()

        # Save training weights (including BN buffers) for resume.  If _backup
        # is populated we're mid-validation (model currently has EMA weights);
        # otherwise Lightning has already swapped back and model holds training weights.
        training_weights: dict[str, torch.Tensor] = {}
        if self._backup:
            training_weights = {k: v.clone() for k, v in self._backup.items()}
        else:
            for name, param in pl_module.named_parameters():
                if name in self._shadow:
                    training_weights[name] = param.data.clone()
            for name, buf in pl_module.named_buffers():
                if name in self._shadow:
                    training_weights[name] = buf.data.clone()

        # Clone all tensors to prevent async checkpoint corruption.
        state: dict[str, Any] = {
            "shadow": {k: v.clone() for k, v in self._shadow.items()},
            "decay": self.decay,
            "warmup_gamma": self.warmup_gamma,
            "warmup_power": self.warmup_power,
            "min_decay": self.min_decay,
            "reset_at_step": self.reset_at_step,
            "decay_after_reset": self.decay_after_reset,
            "reset_done": self._reset_done,
            "step": self._step,
            "training_weights": training_weights,
        }
        checkpoint["ema_callback"] = state

    def on_load_checkpoint(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        checkpoint: dict[str, Any],
    ) -> None:
        if "ema_callback" not in checkpoint:
            logging.warning(
                "EMA callback active but checkpoint has no EMA state "
                "(likely saved with save_weights_only=True). "
                "Shadow will be initialized from checkpoint weights on first training step. "
                "If resuming training, consider using save_weights_only=False."
            )
            return

        state = checkpoint["ema_callback"]
        # Clone to avoid aliasing with the checkpoint dict
        self._shadow = {k: v.clone() for k, v in state["shadow"].items()}
        self.decay = state.get("decay", self.decay)
        self.warmup_gamma = state.get("warmup_gamma", self.warmup_gamma)
        self.warmup_power = state.get("warmup_power", self.warmup_power)
        self.min_decay = state.get("min_decay", self.min_decay)
        # reset_at_step is intentionally taken from the checkpoint to keep the
        # reset schedule consistent across resume; _reset_done prevents double-firing.
        self.reset_at_step = state.get("reset_at_step", self.reset_at_step)
        self.decay_after_reset = state.get("decay_after_reset", self.decay_after_reset)
        self._reset_done = state.get("reset_done", False)
        # Older checkpoints predate the warmup step counter — default to a
        # fully-ramped state so the shadow already lives in steady-state
        # `self.decay` regime on resume.  The clamp in `_effective_decay`
        # turns any sufficiently large step into exactly `self.decay`.
        self._step = state.get("step", 10**9)
        self._initialized = bool(self._shadow)

        # Restore training (fast) weights if available.
        # The checkpoint state_dict has EMA weights; for correct training resume
        # we need the fast weights in the model.
        training_weights = state.get("training_weights", {})
        if training_weights:
            restored = 0
            for name, param in pl_module.named_parameters():
                if name in training_weights:
                    param.data.copy_(training_weights[name])
                    restored += 1
            # Also restore BN buffers from training state
            for name, buf in pl_module.named_buffers():
                if name in training_weights:
                    buf.data.copy_(training_weights[name])
                    restored += 1
            logging.info(f"EMA: restored {restored} training weights/buffers from checkpoint for correct resume.")
        else:
            logging.warning(
                "EMA checkpoint has no training weights backup. "
                "Model starts from EMA weights (checkpoint was saved outside validation, "
                "or is from an older version). First few training steps may be slightly off."
            )

        logging.info(f"EMA state loaded from checkpoint (decay={self.decay}).")
