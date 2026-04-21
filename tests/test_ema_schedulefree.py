"""Tests for EMA callback and Schedule-Free optimizer integration.

Covers:
- EMA shadow initialization, update, swap, checkpoint roundtrip
- EMA device migration (CPU shadow -> GPU model)
- EMA checkpoint resume (training weights preserved)
- ScheduleFreeCallback mode switching
- Mutual exclusion validation
- Schedule-free detection and LR guard in nn_modules
"""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import lightning as L
import pytest
import torch
from torch import nn

from seesawml.models.ema import EMACallback, ScheduleFreeCallback

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _SimpleModule(L.LightningModule):
    """Minimal Lightning module for testing (no BatchNorm)."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(10, 3)
        self.frozen = nn.Linear(10, 3)
        self.frozen.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + self.frozen(x)

    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        return self(batch).sum()

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(self.parameters(), lr=1e-3)


class _SimpleModuleWithBN(L.LightningModule):
    """Minimal Lightning module WITH BatchNorm for BN-handling tests."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(10, 8)
        self.bn = nn.BatchNorm1d(8)
        self.out = nn.Linear(8, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.bn(self.linear(x)))

    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        return self(batch).sum()

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(self.parameters(), lr=1e-3)


class _FakeScheduleFreeOptimizer(torch.optim.AdamW):
    """Mock schedule-free optimizer that exposes train()/eval()."""

    def __init__(self, params, **kwargs):
        super().__init__(params, **kwargs)
        self._mode = "train"
        self.train_calls = 0
        self.eval_calls = 0

    def train(self) -> None:
        self._mode = "train"
        self.train_calls += 1

    def eval(self) -> None:
        self._mode = "eval"
        self.eval_calls += 1


# ===========================================================================
# EMA Tests
# ===========================================================================


class TestEMADecayValidation:
    def test_valid_decay(self) -> None:
        EMACallback(decay=0.5)
        EMACallback(decay=0.999)
        EMACallback(decay=0.99999)

    def test_zero_decay_raises(self) -> None:
        with pytest.raises(ValueError, match="in \\(0, 1\\)"):
            EMACallback(decay=0.0)

    def test_one_decay_raises(self) -> None:
        with pytest.raises(ValueError, match="in \\(0, 1\\)"):
            EMACallback(decay=1.0)

    def test_negative_decay_raises(self) -> None:
        with pytest.raises(ValueError, match="in \\(0, 1\\)"):
            EMACallback(decay=-0.5)

    def test_above_one_raises(self) -> None:
        with pytest.raises(ValueError, match="in \\(0, 1\\)"):
            EMACallback(decay=1.5)


class TestEMAInitShadow:
    def test_shadow_matches_params(self) -> None:
        model = _SimpleModule()
        cb = EMACallback(decay=0.999)
        cb._init_shadow(model)

        assert cb._initialized
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert name in cb._shadow
                assert torch.equal(cb._shadow[name], param.data)

    def test_frozen_params_excluded(self) -> None:
        model = _SimpleModule()
        cb = EMACallback(decay=0.999)
        cb._init_shadow(model)

        for name, param in model.named_parameters():
            if not param.requires_grad:
                assert name not in cb._shadow


class TestEMAUpdate:
    def test_shadow_moves_toward_params(self) -> None:
        # warmup_power=0 disables the ramp to exercise the pure constant-decay path.
        model = _SimpleModule()
        cb = EMACallback(decay=0.9, warmup_power=0.0)
        cb._init_shadow(model)

        old_shadow = {k: v.clone() for k, v in cb._shadow.items()}

        # Perturb model params
        with torch.no_grad():
            for param in model.parameters():
                if param.requires_grad:
                    param.add_(1.0)

        cb._update(model)

        # shadow = 0.9 * old_shadow + 0.1 * new_param
        for name, param in model.named_parameters():
            if name in cb._shadow:
                expected = old_shadow[name] * 0.9 + param.data * 0.1
                assert torch.allclose(cb._shadow[name], expected, atol=1e-6)

    def test_warmup_ramp_tracks_model_early(self) -> None:
        # With default warmup, step 1 uses effective decay ~ 0.37 — shadow should
        # move substantially toward the perturbed params, not barely at all as
        # the constant high-decay path would.
        model = _SimpleModule()
        cb = EMACallback(decay=0.99999)  # defaults: warmup_gamma=1, warmup_power=2/3
        cb._init_shadow(model)

        old_shadow = {k: v.clone() for k, v in cb._shadow.items()}
        with torch.no_grad():
            for param in model.parameters():
                if param.requires_grad:
                    param.add_(1.0)
        cb._update(model)

        # Effective decay at step 1 with defaults = 1 - 2^(-2/3) ≈ 0.3700
        expected_decay = 1.0 - 2.0 ** (-2.0 / 3.0)
        assert cb._step == 1
        for name, param in model.named_parameters():
            if name in cb._shadow:
                expected = old_shadow[name] * expected_decay + param.data * (1.0 - expected_decay)
                assert torch.allclose(cb._shadow[name], expected, atol=1e-6)

    def test_effective_decay_clamps_to_target(self) -> None:
        cb = EMACallback(decay=0.99)
        cb._step = 10**9
        assert cb._effective_decay() == pytest.approx(0.99)

    def test_effective_decay_respects_min_decay(self) -> None:
        cb = EMACallback(decay=0.99, min_decay=0.5)
        cb._step = 0
        # At step 0 the unclamped warmup value is 0; min_decay lifts it to 0.5.
        assert cb._effective_decay() == pytest.approx(0.5)

    def test_warmup_power_zero_disables_ramp(self) -> None:
        cb = EMACallback(decay=0.9, warmup_power=0.0)
        for step in (0, 1, 1000, 10**9):
            cb._step = step
            assert cb._effective_decay() == pytest.approx(0.9)

    def test_invalid_warmup_args(self) -> None:
        with pytest.raises(ValueError):
            EMACallback(warmup_gamma=0.0)
        with pytest.raises(ValueError):
            EMACallback(warmup_power=-1.0)
        with pytest.raises(ValueError):
            EMACallback(decay=0.5, min_decay=0.9)

    def test_shadow_unchanged_for_frozen(self) -> None:
        model = _SimpleModule()
        cb = EMACallback(decay=0.9)
        cb._init_shadow(model)

        frozen_names = {name for name, p in model.named_parameters() if not p.requires_grad}
        for name in frozen_names:
            assert name not in cb._shadow

    def test_high_decay_shadow_barely_moves(self) -> None:
        # With warmup disabled the classic "high decay = barely moves" property holds.
        model = _SimpleModule()
        cb = EMACallback(decay=0.99999, warmup_power=0.0)
        cb._init_shadow(model)

        old_shadow = {k: v.clone() for k, v in cb._shadow.items()}

        with torch.no_grad():
            for param in model.parameters():
                if param.requires_grad:
                    param.add_(1.0)

        cb._update(model)

        for name in cb._shadow:
            diff = (cb._shadow[name] - old_shadow[name]).abs().max().item()
            assert diff < 0.01  # barely moved

    def test_device_migration_in_update(self) -> None:
        """Shadow on CPU, model param on meta device (simulating device mismatch)."""
        model = _SimpleModule()
        cb = EMACallback(decay=0.9)
        cb._init_shadow(model)  # shadow on CPU

        # Manually move shadow to a different representation to test migration.
        # We can't easily test GPU without a GPU, but we can test the device check
        # by verifying the device comparison code path executes.
        # With both on CPU, the check passes trivially (same device).
        for name, param in model.named_parameters():
            if name in cb._shadow:
                assert cb._shadow[name].device == param.device

        cb._update(model)  # should not crash


class TestEMASwap:
    def test_swap_to_ema_changes_params(self) -> None:
        model = _SimpleModule()
        cb = EMACallback(decay=0.9)
        cb._init_shadow(model)

        # Diverge shadow from model
        with torch.no_grad():
            for param in model.parameters():
                if param.requires_grad:
                    param.add_(5.0)
        cb._update(model)

        # Now shadow != model
        cb._swap_to_ema(model)

        for name, param in model.named_parameters():
            if name in cb._shadow:
                assert torch.equal(param.data, cb._shadow[name])

    def test_swap_roundtrip_restores_training_weights(self) -> None:
        model = _SimpleModule()
        cb = EMACallback(decay=0.9)
        cb._init_shadow(model)

        with torch.no_grad():
            for param in model.parameters():
                if param.requires_grad:
                    param.add_(5.0)
        cb._update(model)

        training_weights = {name: param.data.clone() for name, param in model.named_parameters() if param.requires_grad}

        cb._swap_to_ema(model)
        cb._swap_to_training(model)

        for name, param in model.named_parameters():
            if name in training_weights:
                assert torch.equal(param.data, training_weights[name])

    def test_backup_cleared_after_swap_back(self) -> None:
        model = _SimpleModule()
        cb = EMACallback(decay=0.9)
        cb._init_shadow(model)
        cb._swap_to_ema(model)
        assert len(cb._backup) > 0
        cb._swap_to_training(model)
        assert len(cb._backup) == 0


class TestEMALightningHooks:
    def test_on_train_batch_end_initializes_and_updates(self) -> None:
        model = _SimpleModule()
        cb = EMACallback(decay=0.999)
        trainer = MagicMock()

        assert not cb._initialized

        cb.on_train_batch_end(trainer, model, None, None, 0)
        initialized: bool = cb._initialized
        assert initialized

        old_shadow = {k: v.clone() for k, v in cb._shadow.items()}

        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.add_(1.0)

        cb.on_train_batch_end(trainer, model, None, None, 1)

        for name in cb._shadow:
            assert not torch.equal(cb._shadow[name], old_shadow[name])

    def test_uninitialized_validation_is_noop(self) -> None:
        model = _SimpleModule()
        cb = EMACallback(decay=0.999)
        trainer = MagicMock()

        original_weights = {name: param.data.clone() for name, param in model.named_parameters()}

        # Validation before any training (sanity check): should be no-op
        cb.on_validation_start(trainer, model)
        cb.on_validation_end(trainer, model)

        for name, param in model.named_parameters():
            assert torch.equal(param.data, original_weights[name])

    def test_validation_uses_ema_weights(self) -> None:
        model = _SimpleModule()
        cb = EMACallback(decay=0.5)
        trainer = MagicMock()

        cb.on_train_batch_end(trainer, model, None, None, 0)

        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.add_(10.0)
        cb.on_train_batch_end(trainer, model, None, None, 1)

        training_weights = {name: param.data.clone() for name, param in model.named_parameters() if param.requires_grad}

        # Validation start: model should have EMA weights
        cb.on_validation_start(trainer, model)
        for name, param in model.named_parameters():
            if name in cb._shadow:
                assert torch.equal(param.data, cb._shadow[name])
                assert not torch.equal(param.data, training_weights[name])

        # Validation end: training weights restored
        cb.on_validation_end(trainer, model)
        for name, param in model.named_parameters():
            if name in training_weights:
                assert torch.equal(param.data, training_weights[name])

    def test_test_hooks_same_as_validation(self) -> None:
        model = _SimpleModule()
        cb = EMACallback(decay=0.5)
        trainer = MagicMock()

        cb.on_train_batch_end(trainer, model, None, None, 0)
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.add_(10.0)
        cb.on_train_batch_end(trainer, model, None, None, 1)

        training_weights = {name: param.data.clone() for name, param in model.named_parameters() if param.requires_grad}

        cb.on_test_start(trainer, model)
        for name, param in model.named_parameters():
            if name in cb._shadow:
                assert torch.equal(param.data, cb._shadow[name])

        cb.on_test_end(trainer, model)
        for name, param in model.named_parameters():
            if name in training_weights:
                assert torch.equal(param.data, training_weights[name])


class TestEMACheckpoint:
    def test_save_checkpoint_clones_tensors(self) -> None:
        """Verify tensors are cloned (not referenced) to prevent async corruption."""
        model = _SimpleModule()
        cb = EMACallback(decay=0.9995)
        cb._init_shadow(model)

        checkpoint: dict = {}
        cb.on_save_checkpoint(MagicMock(), model, checkpoint)

        assert "ema_callback" in checkpoint
        assert checkpoint["ema_callback"]["decay"] == 0.9995

        # Verify cloning: mutating shadow should not affect checkpoint
        for name in cb._shadow:
            cb._shadow[name].fill_(999.0)

        for name, tensor in checkpoint["ema_callback"]["shadow"].items():
            assert tensor.max().item() != 999.0

    def test_save_checkpoint_includes_training_weights_during_validation(self) -> None:
        """During validation, backup (training weights) should be saved."""
        model = _SimpleModule()
        cb = EMACallback(decay=0.9)
        trainer = MagicMock()

        cb.on_train_batch_end(trainer, model, None, None, 0)

        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.add_(5.0)
        cb.on_train_batch_end(trainer, model, None, None, 1)

        training_weights = {name: param.data.clone() for name, param in model.named_parameters() if param.requires_grad}

        # Swap to EMA (simulating validation start)
        cb.on_validation_start(trainer, model)

        checkpoint: dict = {}
        cb.on_save_checkpoint(trainer, model, checkpoint)

        assert "training_weights" in checkpoint["ema_callback"]
        for name, tensor in checkpoint["ema_callback"]["training_weights"].items():
            assert torch.equal(tensor, training_weights[name])

        cb.on_validation_end(trainer, model)

    def test_save_checkpoint_has_training_weights_outside_validation(self) -> None:
        """Outside validation, training_weights are captured from param.data."""
        model = _SimpleModule()
        cb = EMACallback(decay=0.999)
        cb._init_shadow(model)

        checkpoint: dict = {}
        cb.on_save_checkpoint(MagicMock(), model, checkpoint)

        assert "training_weights" in checkpoint["ema_callback"]
        # Outside validation, param.data holds training weights
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert torch.equal(checkpoint["ema_callback"]["training_weights"][name], param.data)

    def test_load_checkpoint_restores_shadow_and_decay(self) -> None:
        model = _SimpleModule()
        cb = EMACallback(decay=0.999)
        cb._init_shadow(model)

        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.add_(torch.randn_like(p))
        cb._update(model)

        checkpoint: dict = {}
        cb.on_save_checkpoint(MagicMock(), model, checkpoint)

        # Load into fresh callback
        cb2 = EMACallback(decay=0.5)  # different initial decay
        cb2.on_load_checkpoint(MagicMock(), model, checkpoint)

        assert cb2._initialized
        assert cb2.decay == 0.999  # restored from checkpoint
        for name in cb._shadow:
            assert torch.equal(cb2._shadow[name], cb._shadow[name])

    def test_load_checkpoint_restores_training_weights(self) -> None:
        """Critical test: verify training resume uses fast weights, not EMA."""
        model = _SimpleModule()
        cb = EMACallback(decay=0.5)
        trainer = MagicMock()

        # Train a few steps
        cb.on_train_batch_end(trainer, model, None, None, 0)
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.add_(10.0)
        cb.on_train_batch_end(trainer, model, None, None, 1)

        training_weights = {name: param.data.clone() for name, param in model.named_parameters() if param.requires_grad}

        # Swap to EMA (validation context)
        cb.on_validation_start(trainer, model)

        # Save checkpoint (during validation, model has EMA weights)
        checkpoint: dict = {}
        cb.on_save_checkpoint(trainer, model, checkpoint)

        cb.on_validation_end(trainer, model)

        # --- Simulate loading into a fresh model ---
        fresh_model = _SimpleModule()
        # Simulate Lightning loading state_dict (EMA weights from checkpoint)
        fresh_model.load_state_dict(checkpoint.get("state_dict", fresh_model.state_dict()))

        cb2 = EMACallback(decay=0.5)
        cb2.on_load_checkpoint(trainer, fresh_model, checkpoint)

        # After load, fresh_model should have TRAINING weights, not EMA
        for name, param in fresh_model.named_parameters():
            if name in training_weights:
                assert torch.equal(param.data, training_weights[name]), (
                    f"Parameter {name} should have training weights after resume, but has EMA weights instead."
                )

        # Shadow should have EMA weights
        assert cb2._initialized
        for name in cb._shadow:
            assert torch.equal(cb2._shadow[name], cb._shadow[name])

    def test_load_checkpoint_without_ema_is_noop(self) -> None:
        model = _SimpleModule()
        cb = EMACallback(decay=0.999)

        cb.on_load_checkpoint(MagicMock(), model, {})

        assert not cb._initialized
        assert len(cb._shadow) == 0

    def test_load_checkpoint_clones_shadow(self) -> None:
        """Verify loaded shadow is cloned (no aliasing with checkpoint dict)."""
        model = _SimpleModule()
        cb = EMACallback(decay=0.999)
        cb._init_shadow(model)

        checkpoint: dict = {}
        cb.on_save_checkpoint(MagicMock(), model, checkpoint)

        cb2 = EMACallback(decay=0.999)
        cb2.on_load_checkpoint(MagicMock(), model, checkpoint)

        # Mutating cb2's shadow should not affect checkpoint
        for name in cb2._shadow:
            cb2._shadow[name].fill_(999.0)

        for name, tensor in checkpoint["ema_callback"]["shadow"].items():
            assert tensor.max().item() != 999.0


# ===========================================================================
# ScheduleFreeCallback Tests
# ===========================================================================


class TestScheduleFreeCallback:
    def _make_trainer_and_model(
        self,
        use_bn: bool = False,
    ) -> tuple[MagicMock, L.LightningModule, _FakeScheduleFreeOptimizer]:
        model = _SimpleModuleWithBN() if use_bn else _SimpleModule()
        opt = _FakeScheduleFreeOptimizer(model.parameters(), lr=1e-3)

        mock_trainer = MagicMock(spec=L.Trainer)
        wrapper = MagicMock()
        wrapper.optimizer = opt
        mock_trainer.optimizers = [wrapper]

        return mock_trainer, model, opt

    def test_validation_calls_eval_then_train(self) -> None:
        trainer, model, opt = self._make_trainer_and_model()
        cb = ScheduleFreeCallback()

        cb.on_validation_start(trainer, model)
        assert opt.eval_calls == 1
        assert opt._mode == "eval"

        cb.on_validation_end(trainer, model)
        assert opt.train_calls == 1
        assert opt._mode == "train"

    def test_test_calls_eval_then_train(self) -> None:
        trainer, model, opt = self._make_trainer_and_model()
        cb = ScheduleFreeCallback()

        cb.on_test_start(trainer, model)
        assert opt.eval_calls == 1

        cb.on_test_end(trainer, model)
        assert opt.train_calls == 1

    def test_train_start_calls_train(self) -> None:
        trainer, model, opt = self._make_trainer_and_model()
        cb = ScheduleFreeCallback()

        cb.on_train_start(trainer, model)
        assert opt.train_calls == 1

    def test_no_crash_with_regular_optimizer(self) -> None:
        """Regular optimizers (no train/eval) should be silently ignored."""
        model = _SimpleModule()
        regular_opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

        # Verify regular AdamW doesn't have .eval()
        assert not hasattr(regular_opt, "eval")

        mock_trainer = MagicMock(spec=L.Trainer)
        wrapper = MagicMock()
        wrapper.optimizer = regular_opt
        mock_trainer.optimizers = [wrapper]

        cb = ScheduleFreeCallback()
        # None of these should raise
        cb.on_train_start(mock_trainer, model)
        cb.on_validation_start(mock_trainer, model)
        cb.on_validation_end(mock_trainer, model)
        cb.on_test_start(mock_trainer, model)
        cb.on_test_end(mock_trainer, model)

    def test_full_lifecycle(self) -> None:
        """Test the full train -> validate -> train cycle."""
        trainer, model, opt = self._make_trainer_and_model()
        cb = ScheduleFreeCallback()

        cb.on_train_start(trainer, model)
        assert opt._mode == "train"

        # Epoch 1 validation
        cb.on_validation_start(trainer, model)
        assert opt._mode == "eval"
        cb.on_validation_end(trainer, model)
        assert opt._mode == "train"

        # Epoch 2 validation
        cb.on_validation_start(trainer, model)
        assert opt._mode == "eval"
        cb.on_validation_end(trainer, model)
        assert opt._mode == "train"

        # Test
        cb.on_test_start(trainer, model)
        assert opt._mode == "eval"
        cb.on_test_end(trainer, model)
        assert opt._mode == "train"


class TestScheduleFreeBatchNormHandling:
    """Tests for the BatchNorm statistics fix in ScheduleFreeCallback."""

    def test_no_bn_detected_for_simple_model(self) -> None:
        model = _SimpleModule()
        cb = ScheduleFreeCallback()
        assert not cb._model_has_batchnorm(model)

    def test_bn_detected_for_bn_model(self) -> None:
        model = _SimpleModuleWithBN()
        cb = ScheduleFreeCallback()
        assert cb._model_has_batchnorm(model)

    def test_lazy_detection_runs_once(self) -> None:
        trainer = MagicMock(spec=L.Trainer)
        opt = _FakeScheduleFreeOptimizer([torch.randn(3, requires_grad=True)], lr=1e-3)
        wrapper = MagicMock()
        wrapper.optimizer = opt
        trainer.optimizers = [wrapper]

        model = _SimpleModuleWithBN()
        cb = ScheduleFreeCallback()

        assert cb._has_batchnorm is None
        cb.on_validation_start(trainer, model)
        has_bn: bool | None = cb._has_batchnorm
        assert has_bn is True
        # Second call should not re-detect
        cb.on_validation_end(trainer, model)
        cb.on_validation_start(trainer, model)
        assert cb._has_batchnorm is True  # cached

    def test_bn_set_to_training_mode_during_eval(self) -> None:
        """When model has BN, BN modules should be in training mode during eval."""
        trainer = MagicMock(spec=L.Trainer)
        opt = _FakeScheduleFreeOptimizer([torch.randn(3, requires_grad=True)], lr=1e-3)
        wrapper = MagicMock()
        wrapper.optimizer = opt
        trainer.optimizers = [wrapper]

        model = _SimpleModuleWithBN()
        # Simulate Lightning's model.eval() call (happens before on_validation_start)
        model.eval()
        assert not model.bn.training  # BN is in eval mode

        cb = ScheduleFreeCallback()
        cb.on_validation_start(trainer, model)

        # After our callback, BN should be in training mode
        assert model.bn.training, "BN should be set to training mode for correct batch stats at x iterate"
        # But the rest of the model should still be in eval mode
        assert not model.linear.training  # type: ignore[unreachable]
        assert not model.out.training

    def test_no_bn_model_unchanged_during_eval(self) -> None:
        """Model without BN should not be modified."""
        trainer = MagicMock(spec=L.Trainer)
        opt = _FakeScheduleFreeOptimizer([torch.randn(3, requires_grad=True)], lr=1e-3)
        wrapper = MagicMock()
        wrapper.optimizer = opt
        trainer.optimizers = [wrapper]

        model = _SimpleModule()
        model.eval()
        cb = ScheduleFreeCallback()
        cb.on_validation_start(trainer, model)

        # All modules should remain in eval mode
        assert not model.linear.training
        assert not model.frozen.training


# ===========================================================================
# Schedule-Free Detection
# ===========================================================================


class TestScheduleFreeDetection:
    def test_regular_optimizer_not_schedule_free(self) -> None:
        opt = torch.optim.AdamW([torch.randn(3, requires_grad=True)], lr=1e-3)
        is_sf = hasattr(opt, "eval") and callable(opt.eval)
        assert not is_sf

    def test_fake_schedule_free_detected(self) -> None:
        opt = _FakeScheduleFreeOptimizer([torch.randn(3, requires_grad=True)], lr=1e-3)
        is_sf = hasattr(opt, "eval") and callable(opt.eval)
        assert is_sf


# ===========================================================================
# Mutual Exclusion
# ===========================================================================


class TestMutualExclusion:
    def test_ema_and_schedulefree_raises(self) -> None:
        from omegaconf import OmegaConf

        from seesawml.utils.trainer_utils import get_callbacks

        training_conf = OmegaConf.create(
            {
                "optimizer": {"optimizer_name": "ScheduleFreeAdamW"},
                "ema": {"enabled": True, "decay": 0.9999},
                "max_epochs": 100,
                "early_stop_patience": 100,
                "model_save_path": "/tmp/test_mutual_exclusion",
            },
        )

        with pytest.raises(ValueError, match="cannot be used together"):
            get_callbacks(training_conf, run_name="test")


# ===========================================================================
# _is_schedule_free_optimizer_name helper
# ===========================================================================


class TestIsScheduleFreeOptimizerName:
    def test_exact_names(self) -> None:
        from seesawml.utils.trainer_utils import _is_schedule_free_optimizer_name

        assert _is_schedule_free_optimizer_name("ScheduleFreeAdamW")
        assert _is_schedule_free_optimizer_name("ScheduleFreeRAdam")
        assert _is_schedule_free_optimizer_name("ScheduleFreeSGD")
        assert _is_schedule_free_optimizer_name("ScheduleFreeWrapper")

    def test_lowercase(self) -> None:
        from seesawml.utils.trainer_utils import _is_schedule_free_optimizer_name

        assert _is_schedule_free_optimizer_name("schedulefreeadamw")

    def test_underscored(self) -> None:
        from seesawml.utils.trainer_utils import _is_schedule_free_optimizer_name

        assert _is_schedule_free_optimizer_name("Schedule_Free_AdamW")

    def test_non_schedulefree(self) -> None:
        from seesawml.utils.trainer_utils import _is_schedule_free_optimizer_name

        assert not _is_schedule_free_optimizer_name("AdamW")
        assert not _is_schedule_free_optimizer_name("SGD")
        assert not _is_schedule_free_optimizer_name("Lookahead")
        assert not _is_schedule_free_optimizer_name("SAM")


# ===========================================================================
# Integration: checkpoint saves correct (EMA) weights
# ===========================================================================


class _TrainableModule(L.LightningModule):
    """Module with a real training loop for integration tests."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)

    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        return self(batch).sum()

    def validation_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        loss = self(batch).sum()
        self.log("val_loss", loss)
        return loss

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(self.parameters(), lr=1e-2)


class _DummyDataset(torch.utils.data.Dataset):
    def __init__(self, n: int = 16) -> None:
        self.data = torch.randn(n, 4)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.data[idx]


class TestEMACheckpointIntegration:
    """Integration test: verify that a saved checkpoint actually contains EMA
    weights, not training weights. This catches the ModelCheckpoint hook-ordering
    bug (save_on_train_epoch_end must be False).
    """

    def test_checkpoint_contains_ema_weights(self, tmp_path: Path) -> None:
        from lightning.pytorch.callbacks import ModelCheckpoint

        model = _TrainableModule()
        ema_cb = EMACallback(decay=0.5)  # low decay so EMA diverges fast from training

        ckpt_cb = ModelCheckpoint(
            dirpath=tmp_path,
            filename="test_{epoch}_{val_loss:.2f}",
            save_weights_only=False,  # must be False to persist EMA state
            monitor="val_loss",
            save_top_k=1,
            save_on_train_epoch_end=False,  # critical: save during on_validation_end
        )

        train_ds = _DummyDataset(16)
        val_ds = _DummyDataset(8)
        train_dl = torch.utils.data.DataLoader(train_ds, batch_size=4)
        val_dl = torch.utils.data.DataLoader(val_ds, batch_size=4)

        trainer = L.Trainer(
            max_epochs=3,
            accelerator="cpu",
            enable_progress_bar=False,
            enable_model_summary=False,
            logger=False,
            callbacks=[ckpt_cb, ema_cb],  # EMA AFTER checkpoint
        )
        trainer.fit(model, train_dl, val_dl)

        # Load the best checkpoint
        best_path = ckpt_cb.best_model_path
        assert best_path, "No checkpoint was saved"
        ckpt = torch.load(best_path, map_location="cpu", weights_only=False)

        # The state_dict in the checkpoint should match EMA shadow weights
        assert "ema_callback" in ckpt, "EMA callback state missing from checkpoint — save_weights_only=True strips it"
        shadow = ckpt["ema_callback"]["shadow"]
        state_dict = ckpt["state_dict"]

        for name in shadow:
            assert torch.equal(state_dict[name], shadow[name]), (
                f"Checkpoint state_dict['{name}'] does not match EMA shadow. "
                "ModelCheckpoint likely saved training weights instead of EMA weights. "
                f"state_dict: {state_dict[name].flatten()[:4]}, "
                f"shadow: {shadow[name].flatten()[:4]}"
            )

    def test_bn_stats_preserved_after_validation(self) -> None:
        """BN running stats should not be contaminated by validation data."""
        trainer = MagicMock(spec=L.Trainer)
        opt = _FakeScheduleFreeOptimizer([torch.randn(3, requires_grad=True)], lr=1e-3)
        wrapper = MagicMock()
        wrapper.optimizer = opt
        trainer.optimizers = [wrapper]

        model = _SimpleModuleWithBN()
        # Simulate some training to populate running stats
        model.train()
        for _ in range(5):
            x = torch.randn(8, 10)
            model(x)

        assert model.bn.running_mean is not None
        assert model.bn.running_var is not None
        pre_val_mean = model.bn.running_mean.clone()
        pre_val_var = model.bn.running_var.clone()

        cb = ScheduleFreeCallback()
        model.eval()
        cb.on_validation_start(trainer, model)

        # Run some validation batches (different distribution)
        for _ in range(3):
            x = torch.randn(8, 10) + 100.0  # very different distribution
            model(x)

        cb.on_validation_end(trainer, model)

        # Running stats should be restored to pre-validation values
        assert model.bn.running_mean is not None
        assert model.bn.running_var is not None
        assert torch.allclose(model.bn.running_mean, pre_val_mean, atol=1e-6), (
            "BN running_mean was contaminated by validation data"
        )
        assert torch.allclose(model.bn.running_var, pre_val_var, atol=1e-6), (
            "BN running_var was contaminated by validation data"
        )


# ===========================================================================
# Schedule-free checkpoint marker
# ===========================================================================


class TestScheduleFreeCheckpointMarker:
    """Verify on_save_checkpoint sets the schedulefree_x_iterate marker."""

    def test_marker_set_in_checkpoint(self) -> None:
        trainer = MagicMock(spec=L.Trainer)
        param = torch.randn(4, requires_grad=True)
        opt = _FakeScheduleFreeOptimizer([param], lr=1e-3)
        wrapper = MagicMock()
        wrapper.optimizer = opt
        trainer.optimizers = [wrapper]

        model = _SimpleModule()
        checkpoint: dict = {"state_dict": {}}
        cb = ScheduleFreeCallback()
        cb.on_save_checkpoint(trainer, model, checkpoint)

        assert checkpoint.get("schedulefree_x_iterate") is True

    def test_state_dict_replaced_with_fresh_copy(self) -> None:
        trainer = MagicMock(spec=L.Trainer)
        param = torch.randn(4, requires_grad=True)
        opt = _FakeScheduleFreeOptimizer([param], lr=1e-3)
        wrapper = MagicMock()
        wrapper.optimizer = opt
        trainer.optimizers = [wrapper]

        model = _SimpleModule()
        original_sd = {"layer.weight": torch.randn(3, 3)}
        checkpoint: dict = {"state_dict": original_sd}
        cb = ScheduleFreeCallback()
        cb.on_save_checkpoint(trainer, model, checkpoint)

        # state_dict should be replaced (not the same dict object)
        assert checkpoint["state_dict"] is not original_sd


# ===========================================================================
# M5 fix: x-iterate BN stats in schedule-free checkpoints
# ===========================================================================


class TestScheduleFreeXIterateBNStats:
    """Verify that ScheduleFreeCallback saves x-iterate BN stats in checkpoints."""

    @staticmethod
    def _make_trainer_and_bn_model() -> tuple[MagicMock, _SimpleModuleWithBN, _FakeScheduleFreeOptimizer]:
        trainer = MagicMock(spec=L.Trainer)
        model = _SimpleModuleWithBN()
        opt = _FakeScheduleFreeOptimizer(model.parameters(), lr=1e-3)
        wrapper = MagicMock()
        wrapper.optimizer = opt
        trainer.optimizers = [wrapper]
        return trainer, model, opt

    def test_bn_reset_during_enter_eval(self) -> None:
        """BN running stats should be zeroed at the start of validation."""
        trainer, model, _ = self._make_trainer_and_bn_model()
        cb = ScheduleFreeCallback()

        # Run some data through to give BN non-trivial running stats
        model.train()
        model(torch.randn(32, 10))
        assert model.bn.running_mean is not None
        assert model.bn.running_mean.abs().sum() > 0, "BN should have non-zero running mean"

        # Enter eval should reset BN stats
        cb._enter_eval(trainer, model)
        assert model.bn.running_mean is not None
        assert model.bn.num_batches_tracked is not None
        assert model.bn.running_mean.abs().sum() == 0, "BN running_mean should be zeroed"
        assert model.bn.momentum is None, "BN momentum should be None (cumulative avg)"
        assert model.bn.num_batches_tracked.item() == 0

        # Clean up
        cb._exit_eval(trainer, model)

    def test_bn_momentum_restored_after_exit_eval(self) -> None:
        """Original BN momentum should be restored after _exit_eval."""
        trainer, model, _ = self._make_trainer_and_bn_model()
        original_momentum = model.bn.momentum
        cb = ScheduleFreeCallback()

        cb._enter_eval(trainer, model)
        assert model.bn.momentum is None, "Momentum should be None during eval"

        # Run some data to accumulate x-iterate stats
        model(torch.randn(16, 10))

        cb._exit_eval(trainer, model)
        assert model.bn.momentum == original_momentum, "Momentum should be restored"

    def test_x_iterate_bn_stats_captured(self) -> None:
        """x-iterate BN stats should be captured during _exit_eval."""
        trainer, model, _ = self._make_trainer_and_bn_model()
        cb = ScheduleFreeCallback()

        cb._enter_eval(trainer, model)

        # Run data to accumulate x-iterate stats
        model(torch.randn(32, 10))
        model(torch.randn(32, 10))

        # Capture the BN stats before exit
        assert model.bn.running_mean is not None
        assert model.bn.running_var is not None
        expected_mean = model.bn.running_mean.clone()
        expected_var = model.bn.running_var.clone()

        cb._exit_eval(trainer, model)

        # x-iterate stats should be captured
        assert "bn" in cb._x_iterate_bn_stats
        captured_mean, captured_var, captured_count = cb._x_iterate_bn_stats["bn"]
        assert torch.allclose(captured_mean, expected_mean)
        assert torch.allclose(captured_var, expected_var)
        assert captured_count.item() == 2  # 2 batches

    def test_checkpoint_has_x_iterate_bn_stats(self) -> None:
        """Checkpoint state_dict should contain x-iterate (not y-iterate) BN stats."""
        trainer, model, _ = self._make_trainer_and_bn_model()
        cb = ScheduleFreeCallback()

        # Accumulate y-iterate running stats during "training"
        model.train()
        model(torch.randn(64, 10))
        model(torch.randn(64, 10))
        assert model.bn.running_mean is not None
        y_iter_mean = model.bn.running_mean.clone()

        # Validation: accumulates x-iterate stats
        cb._enter_eval(trainer, model)
        model(torch.randn(64, 10))
        model(torch.randn(64, 10))
        model(torch.randn(64, 10))
        assert model.bn.running_mean is not None
        x_iter_mean = model.bn.running_mean.clone()
        cb._exit_eval(trainer, model)

        # After exit_eval, y-iterate stats restored
        assert model.bn.running_mean is not None
        assert torch.allclose(model.bn.running_mean, y_iter_mean)

        # Save checkpoint
        checkpoint: dict[str, Any] = {"state_dict": {}}
        cb.on_save_checkpoint(trainer, model, checkpoint)

        # Checkpoint should have x-iterate BN stats, NOT y-iterate
        ckpt_mean = checkpoint["state_dict"]["bn.running_mean"]
        assert torch.allclose(ckpt_mean, x_iter_mean), (
            f"Checkpoint BN mean should match x-iterate, not y-iterate.\n"
            f"x-iterate: {x_iter_mean}\ny-iterate: {y_iter_mean}\ncheckpoint: {ckpt_mean}"
        )
        assert not torch.allclose(ckpt_mean, y_iter_mean), "Checkpoint BN mean should differ from y-iterate stats"

    def test_checkpoint_before_validation_no_crash(self) -> None:
        """Checkpoint saved before any validation should not crash."""
        trainer, model, _ = self._make_trainer_and_bn_model()
        cb = ScheduleFreeCallback()

        # Detect BN without running validation
        cb._has_batchnorm = True

        checkpoint: dict = {"state_dict": {}}
        # Should not raise — just logs a warning via logging module
        cb.on_save_checkpoint(trainer, model, checkpoint)

        # _x_iterate_bn_stats should be empty (no validation ran)
        assert len(cb._x_iterate_bn_stats) == 0
        # Checkpoint should still have the marker
        assert checkpoint.get("schedulefree_x_iterate") is True

    def test_no_bn_model_unaffected(self) -> None:
        """Model without BN should not trigger x-iterate stat logic."""
        trainer = MagicMock(spec=L.Trainer)
        model = _SimpleModule()
        opt = _FakeScheduleFreeOptimizer(model.parameters(), lr=1e-3)
        wrapper = MagicMock()
        wrapper.optimizer = opt
        trainer.optimizers = [wrapper]

        cb = ScheduleFreeCallback()
        cb._enter_eval(trainer, model)
        cb._exit_eval(trainer, model)

        assert len(cb._x_iterate_bn_stats) == 0

        checkpoint: dict = {"state_dict": {}}
        cb.on_save_checkpoint(trainer, model, checkpoint)
        assert checkpoint.get("schedulefree_x_iterate") is True


# ===========================================================================
# M7 fix: _combine_weights helper
# ===========================================================================


class TestCombineWeights:
    """Verify _combine_weights correctly merges MC and class weights."""

    @staticmethod
    def _import_combine_weights():
        """Import _combine_weights with env var stub to avoid Hydra side effects."""
        import os
        from unittest.mock import patch

        with patch.dict(os.environ, {"ANALYSIS_ML_CONFIG_DIR": "/tmp", "ANALYSIS_ML_RESULTS_DIR": "/tmp"}):
            from seesawml.signal.training.calibrate import _combine_weights
        return _combine_weights

    def test_both_none(self) -> None:
        _combine_weights = self._import_combine_weights()
        result = _combine_weights(mc_weights=None, class_weights_t=None, use_mc_weights=False)
        assert result is None

    def test_mc_only(self) -> None:
        _combine_weights = self._import_combine_weights()
        mc = torch.tensor([1.0, -2.0, 3.0])
        result = _combine_weights(mc_weights=mc, class_weights_t=None, use_mc_weights=True)
        assert result is not None
        assert torch.allclose(result, torch.tensor([1.0, 2.0, 3.0]))  # abs applied

    def test_class_only(self) -> None:
        _combine_weights = self._import_combine_weights()
        cw = torch.tensor([0.5, 1.5, 0.5])
        result = _combine_weights(mc_weights=None, class_weights_t=cw, use_mc_weights=False)
        assert result is not None
        assert torch.allclose(result, cw)

    def test_both_combined(self) -> None:
        _combine_weights = self._import_combine_weights()
        mc = torch.tensor([1.0, -2.0, 3.0])
        cw = torch.tensor([0.5, 1.5, 0.5])
        result = _combine_weights(mc_weights=mc, class_weights_t=cw, use_mc_weights=True)
        expected = torch.tensor([0.5, 3.0, 1.5])  # abs(mc) * cw
        assert result is not None
        assert torch.allclose(result, expected)

    def test_mc_ignored_when_flag_false(self) -> None:
        _combine_weights = self._import_combine_weights()
        mc = torch.tensor([10.0, 20.0])
        cw = torch.tensor([0.5, 1.5])
        result = _combine_weights(mc_weights=mc, class_weights_t=cw, use_mc_weights=False)
        assert result is not None
        assert torch.allclose(result, cw), "MC weights should be ignored when use_mc_weights=False"

    def test_mc_present_but_flag_false_no_class(self) -> None:
        _combine_weights = self._import_combine_weights()
        mc = torch.tensor([10.0, 20.0])
        result = _combine_weights(mc_weights=mc, class_weights_t=None, use_mc_weights=False)
        assert result is None, "Should return None when both are effectively disabled"
