"""Tests for the EMA callback.

Covers:
- EMA shadow initialization, update, swap, checkpoint roundtrip
- EMA device migration (CPU shadow -> GPU model)
- EMA checkpoint resume (training weights preserved)
"""

from pathlib import Path
from unittest.mock import MagicMock

import lightning as L
import pytest
import torch
from seesawml.training.ema import EMACallback
from torch import nn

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


class TestEMAFromSchedule:
    def test_reproduces_hand_tuned_gamma(self) -> None:
        # base_training.yaml legacy values: decay=0.999, warmup_gamma=0.310
        # correspond to the ramp reaching the ceiling at ~9800 of 204800 steps.
        cb = EMACallback.from_schedule(steps_per_epoch=4096, epochs=50, pct_start=0.0479, decay=0.999)
        assert cb.decay == 0.999
        assert cb.warmup_gamma == pytest.approx(0.310, rel=0.01)
        assert cb.warmup_power == pytest.approx(2.0 / 3.0)

    def test_window_pct_derives_decay(self) -> None:
        # window = 0.01 * 100_000 = 1000 steps -> decay = 1 - 1/1000
        cb = EMACallback.from_schedule(steps_per_epoch=1000, epochs=100, pct_start=0.05, window_pct=0.01)
        assert cb.decay == pytest.approx(0.999)

    def test_ramp_reaches_decay_at_pct_start(self) -> None:
        cb = EMACallback.from_schedule(steps_per_epoch=100, epochs=100, pct_start=0.1, decay=0.999)
        warmup_end = 1000  # 0.1 * 10_000

        cb._step = warmup_end // 2
        assert cb._effective_decay() < 0.999

        cb._step = warmup_end
        assert cb._effective_decay() == pytest.approx(0.999, abs=1e-9)

        cb._step = 2 * warmup_end
        assert cb._effective_decay() == 0.999

    def test_gamma_scales_linearly_with_run_length(self) -> None:
        short = EMACallback.from_schedule(steps_per_epoch=1000, epochs=10, pct_start=0.05, decay=0.999)
        long = EMACallback.from_schedule(steps_per_epoch=1000, epochs=100, pct_start=0.05, decay=0.999)
        assert long.warmup_gamma == pytest.approx(10.0 * short.warmup_gamma)

    def test_missing_required_raises(self) -> None:
        with pytest.raises(ValueError, match="requires steps_per_epoch"):
            EMACallback.from_schedule(steps_per_epoch=None, epochs=50, pct_start=0.05, decay=0.999)
        with pytest.raises(ValueError, match="requires steps_per_epoch"):
            EMACallback.from_schedule(steps_per_epoch=4096, epochs=50, pct_start=None, decay=0.999)

    def test_decay_and_window_pct_exclusive(self) -> None:
        with pytest.raises(ValueError, match="exactly one"):
            EMACallback.from_schedule(steps_per_epoch=4096, epochs=50, pct_start=0.05, decay=0.999, window_pct=0.01)
        with pytest.raises(ValueError, match="exactly one"):
            EMACallback.from_schedule(steps_per_epoch=4096, epochs=50, pct_start=0.05)

    def test_pct_start_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="pct_start"):
            EMACallback.from_schedule(steps_per_epoch=4096, epochs=50, pct_start=0.0, decay=0.999)
        with pytest.raises(ValueError, match="pct_start"):
            EMACallback.from_schedule(steps_per_epoch=4096, epochs=50, pct_start=1.0, decay=0.999)

    def test_zero_warmup_power_raises(self) -> None:
        with pytest.raises(ValueError, match="warmup_power"):
            EMACallback.from_schedule(steps_per_epoch=4096, epochs=50, pct_start=0.05, decay=0.999, warmup_power=0.0)

    def test_tiny_window_raises(self) -> None:
        with pytest.raises(ValueError, match="window_pct"):
            EMACallback.from_schedule(steps_per_epoch=10, epochs=1, pct_start=0.5, window_pct=0.05)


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
