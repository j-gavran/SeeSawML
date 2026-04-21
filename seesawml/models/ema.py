"""EMA (Exponential Moving Average) and Schedule-Free optimizer callbacks.

EMA maintains a running average of model parameters for smoother evaluation.
ScheduleFreeCallback handles the train/eval mode switching required by
schedule-free optimizers (e.g. ScheduleFreeAdamW from pytorch-optimizer).

Memory note: EMA stores a full copy of all trainable parameters (shadow).
During validation, a second copy (backup) is briefly held. Total overhead
is 2x model size permanently, 3x during validation.
"""

import logging
from typing import Any

import lightning as L
import torch


class EMACallback(L.Callback):
    """Exponential Moving Average of model parameters.

    Maintains shadow weights updated each training step as::

        shadow = decay * shadow + (1 - decay) * param

    During validation and testing, shadow weights are swapped into the model
    so that metrics reflect the averaged parameters. Training always uses the
    original (fast) weights.

    Checkpoint behaviour:
        Lightning reorders callbacks so that ``ModelCheckpoint`` always fires
        *after* other callbacks in ``on_validation_end``. This means the EMA
        swap-back to training weights happens *before* the checkpoint is saved.
        To handle this robustly, ``on_save_checkpoint`` replaces the captured
        ``state_dict`` with EMA shadow weights, and saves the training (fast)
        weights separately for correct resume.

        Requires ``save_weights_only=False`` in ``ModelCheckpoint`` for the
        callback state to persist across checkpoints.

    Warmup:
        Without warmup, the shadow at step t is ``decay**t * θ_init + (1-decay**t) * θ̄_train``.
        With ``decay=0.99999``, the init component is still ~69% after one 37.8k-step epoch,
        so early-epoch val metrics reflect a near-random model. The warmup schedule
        (timm-style) uses a time-varying effective decay::

            decay_t = 1 - (1 + step / warmup_gamma) ** (-warmup_power)
            decay_t = clamp(decay_t, min_decay, decay)

        which starts near 0 (shadow tracks the model closely) and asymptotes to ``decay``.
        Defaults ``warmup_gamma=1, warmup_power=2/3`` reach ~0.999 by step ~31.6k
        (roughly one epoch at typical HEP batch sizes) — set ``warmup_power=0`` to
        disable the ramp and fall back to constant decay.

    Parameters
    ----------
    decay : float
        Target EMA decay rate in (0, 1). Effective averaging window ~ 1/(1-decay) steps.
        Typical values: 0.999 (short training), 0.9999 (long), 0.99999 (very long).
    warmup_gamma : float
        Warmup schedule γ (> 0). Controls the step scale of the ramp.
    warmup_power : float
        Warmup schedule power (≥ 0). 0 disables the ramp (constant decay).
    min_decay : float
        Floor for effective decay during warmup. Useful if you want the shadow to
        carry at least some memory even at step 1.

    """

    def __init__(
        self,
        decay: float = 0.9999,
        warmup_gamma: float = 1.0,
        warmup_power: float = 2.0 / 3.0,
        min_decay: float = 0.0,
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
        self.decay = decay
        self.warmup_gamma = warmup_gamma
        self.warmup_power = warmup_power
        self.min_decay = min_decay
        self._shadow: dict[str, torch.Tensor] = {}
        self._backup: dict[str, torch.Tensor] = {}
        self._initialized = False
        self._step: int = 0

    def _effective_decay(self) -> float:
        """Step-dependent decay (timm-style warmup).

        At step 0 returns ``min_decay``; asymptotes to ``self.decay`` as step grows.
        With ``warmup_power == 0`` returns ``self.decay`` unchanged.
        """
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
            else f"warmup γ={self.warmup_gamma}, p={self.warmup_power:.3f}, min_decay={self.min_decay}"
        )
        logging.info(
            f"EMA initialized: target decay={self.decay}, "
            f"window~{1.0 / (1.0 - self.decay):.0f} steps, "
            f"{warmup_desc}, "
            f"{len(self._shadow)} params ({n_params:,} elements)."
        )

    @torch.no_grad()
    def _update(self, pl_module: L.LightningModule) -> None:
        """Update shadow: shadow = decay_t * shadow + (1-decay_t) * param (and BN buffers)."""
        self._step += 1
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

    # -- Lightning hooks --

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
        # Older checkpoints predate the warmup step counter — default to a
        # fully-ramped state so the shadow already lives in steady-state
        # ``self.decay`` regime on resume.  The clamp in ``_effective_decay``
        # turns any sufficiently large step into exactly ``self.decay``.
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


class ScheduleFreeCallback(L.Callback):
    """Switches schedule-free optimizers between train/eval mode.

    Schedule-free optimizers (e.g. ScheduleFreeAdamW) maintain two parameter
    sequences: a fast iterate (y) for gradient steps and a slow averaged
    iterate (x) for evaluation. This callback calls ``optimizer.train()``
    during training and ``optimizer.eval()`` during validation/testing so
    that metrics and checkpoints use the averaged (better-generalising) x.

    Checkpoint behaviour
    --------------------
    Lightning reorders callbacks so that ``ModelCheckpoint`` fires last in
    ``on_validation_end``. By the time the checkpoint is saved, the optimizer
    has already been switched back to train mode (y-iterate). To ensure
    checkpoints contain x-iterate weights, ``on_save_checkpoint`` temporarily
    switches to eval mode, captures the x-iterate state_dict, and switches
    back.

    BatchNorm handling
    ------------------
    If the model contains BatchNorm layers, their ``running_mean``/``running_var``
    are accumulated during training at the y iterate. When we switch to x for
    evaluation, those running stats are stale.

    To handle this, after switching the optimizer to eval we set all BatchNorm
    modules back to training mode (``m.training = True``). This forces them to
    use per-batch statistics (computed at the x iterate) during validation,
    rather than the poisoned running statistics accumulated at y.

    Running stats are saved before validation and restored afterward to prevent
    contamination from the validation set distribution.

    See: https://github.com/facebookresearch/schedule_free#caveats

    """

    def __init__(self) -> None:
        super().__init__()
        self._has_batchnorm: bool | None = None  # lazy-detected
        self._bn_stats: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, float | None]] = {}
        # x-iterate BN stats accumulated during validation (for consistent checkpoints)
        self._x_iterate_bn_stats: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    @staticmethod
    def _set_mode(trainer: L.Trainer, mode: str) -> None:
        for optimizer in trainer.optimizers:
            actual_opt = getattr(optimizer, "optimizer", optimizer)
            fn = getattr(actual_opt, mode, None)
            if fn is not None and callable(fn):
                fn()

    @staticmethod
    def _model_has_batchnorm(module: torch.nn.Module) -> bool:
        for m in module.modules():
            if isinstance(m, (torch.nn.modules.batchnorm._BatchNorm,)):
                return True
        return False

    def _save_bn_stats(self, pl_module: L.LightningModule) -> None:
        """Snapshot BN running stats and momentum so we can restore after validation."""
        self._bn_stats.clear()
        for name, m in pl_module.named_modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                assert m.running_mean is not None  # guaranteed when track_running_stats=True
                assert m.running_var is not None
                assert m.num_batches_tracked is not None
                self._bn_stats[name] = (
                    m.running_mean.clone(),
                    m.running_var.clone(),
                    m.num_batches_tracked.clone(),
                    m.momentum,
                )

    def _restore_bn_stats(self, pl_module: L.LightningModule) -> None:
        """Restore BN running stats and momentum from pre-validation snapshot."""
        for name, m in pl_module.named_modules():
            if name in self._bn_stats:
                mean, var, count, momentum = self._bn_stats[name]
                m.running_mean.copy_(mean)
                m.running_var.copy_(var)
                m.num_batches_tracked.copy_(count)
                m.momentum = momentum
        self._bn_stats.clear()

    def _reset_bn_for_x_iterate(self, pl_module: L.LightningModule) -> None:
        """Reset BN running stats and switch to cumulative moving average.

        Called at the start of validation so that BN modules accumulate fresh
        statistics at the x iterate (eval weights) from scratch, rather than
        blending with stale y-iterate running stats.
        """
        for m in pl_module.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                assert m.running_mean is not None  # guaranteed when track_running_stats=True
                assert m.running_var is not None
                assert m.num_batches_tracked is not None
                m.running_mean.zero_()
                m.running_var.fill_(1.0)
                m.num_batches_tracked.zero_()
                m.momentum = None  # cumulative moving average for stable accumulation

    def _capture_x_iterate_bn_stats(self, pl_module: L.LightningModule) -> None:
        """Capture BN running stats accumulated during validation at x iterate.

        These are stored separately and injected into checkpoints so that saved
        models have BN stats consistent with the x-iterate weights.
        """
        self._x_iterate_bn_stats.clear()
        for name, m in pl_module.named_modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                assert m.num_batches_tracked is not None  # guaranteed when track_running_stats=True
                assert m.running_mean is not None
                assert m.running_var is not None
                if m.num_batches_tracked.item() > 0:
                    self._x_iterate_bn_stats[name] = (
                        m.running_mean.clone(),
                        m.running_var.clone(),
                        m.num_batches_tracked.clone(),
                    )

    def _set_bn_training(self, pl_module: L.LightningModule) -> None:
        """Set BatchNorm modules to training mode (use batch stats at x).

        Lightning has already called ``model.eval()`` by the time
        ``on_validation_start`` fires. We selectively switch BatchNorm
        modules back to training mode so they compute statistics from
        the current batch (at the x iterate) rather than using the stale
        running statistics (accumulated at the y iterate during training).

        Running stats are saved before and restored after validation to
        prevent contamination from the validation set distribution.
        """
        for m in pl_module.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.training = True

    def _enter_eval(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Switch optimizer to eval and handle BatchNorm if present."""
        self._set_mode(trainer, "eval")

        # Lazy-detect BatchNorm on first use
        if self._has_batchnorm is None:
            self._has_batchnorm = self._model_has_batchnorm(pl_module)
            if self._has_batchnorm:
                logging.info(
                    "Schedule-free: model has BatchNorm layers. "
                    "Setting BN to training mode during eval so batch stats "
                    "are computed at the x iterate (not the stale y-iterate "
                    "running stats)."
                )

        if self._has_batchnorm:
            self._save_bn_stats(pl_module)  # save y-iterate stats + original momentum
            self._set_bn_training(pl_module)
            # Reset running stats so validation accumulates clean x-iterate
            # statistics from scratch. This does NOT affect validation metrics
            # because BN is in training mode (uses per-batch statistics).
            self._reset_bn_for_x_iterate(pl_module)

    def _exit_eval(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Switch optimizer back to train and restore BN running stats + training flag."""
        self._set_mode(trainer, "train")
        if self._has_batchnorm:
            # Capture x-iterate BN stats before restoring y-iterate state.
            # These will be injected into checkpoints for consistency.
            self._capture_x_iterate_bn_stats(pl_module)
            self._restore_bn_stats(pl_module)  # restores y-iterate stats + original momentum
            # Restore BN to eval mode (undoing _set_bn_training from _enter_eval)
            for m in pl_module.modules():
                if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                    m.training = False

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._set_mode(trainer, "train")
        logging.info("Schedule-free optimizer: switched to train mode.")

    def on_validation_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._enter_eval(trainer, pl_module)

    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._exit_eval(trainer, pl_module)

    def on_test_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._enter_eval(trainer, pl_module)

    def on_test_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._exit_eval(trainer, pl_module)

    def on_save_checkpoint(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        checkpoint: dict[str, Any],
    ) -> None:
        # Lightning reorders callbacks so ModelCheckpoint fires last. By the
        # time on_save_checkpoint fires, the optimizer is back in train mode
        # (y-iterate). Temporarily switch to eval to capture x-iterate weights.
        self._set_mode(trainer, "eval")
        checkpoint["state_dict"] = {k: v.clone() for k, v in pl_module.state_dict().items()}
        checkpoint["schedulefree_x_iterate"] = True

        # Replace stale y-iterate BN stats with x-iterate stats accumulated
        # during the most recent validation pass. This makes the checkpoint
        # self-consistent: x-iterate weights paired with x-iterate BN stats.
        if self._x_iterate_bn_stats:
            for mod_name, (mean, var, count) in self._x_iterate_bn_stats.items():
                mean_key = f"{mod_name}.running_mean"
                var_key = f"{mod_name}.running_var"
                count_key = f"{mod_name}.num_batches_tracked"
                if mean_key in checkpoint["state_dict"]:
                    checkpoint["state_dict"][mean_key] = mean.clone()
                    checkpoint["state_dict"][var_key] = var.clone()
                    checkpoint["state_dict"][count_key] = count.clone()
            logging.info(
                f"Schedule-free: replaced BN stats in checkpoint with x-iterate "
                f"stats ({len(self._x_iterate_bn_stats)} BN modules)."
            )
        elif self._has_batchnorm:
            logging.warning(
                "Schedule-free: checkpoint saved before first validation — "
                "BN running stats are stale (y-iterate). Run at least one "
                "validation epoch before exporting to ONNX."
            )

        self._set_mode(trainer, "train")
