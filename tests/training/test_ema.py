"""Tests for the EMA callback built on Lightning's `WeightAveraging`."""

from pathlib import Path
from unittest.mock import MagicMock

import lightning as L
import pytest
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from seesawml.models.components.masked_batchnorm import MaskedBatchNorm1d
from seesawml.training.ema import EMACallback
from seesawml.training.lr_plateau import LRPlateauTrigger
from seesawml.training.lr_schedulers import WSDScheduler
from torch import nn
from torch.utils.data import DataLoader, Dataset


class _SimpleModule(L.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(10, 3)
        self.bn = MaskedBatchNorm1d(3)
        # a diagnostic buffer the module zeroes before validation, it must never be swapped
        self.register_buffer("_diag", torch.zeros(()), persistent=False)


def _fitted(cb: EMACallback, module: L.LightningModule) -> MagicMock:
    """Run `setup` the way `fit` does, so the averaged copy exists."""
    trainer = MagicMock()
    trainer.global_step = 0
    cb.setup(trainer, module, "fit")
    return trainer


def _update(cb: EMACallback, trainer: MagicMock, module: L.LightningModule, global_step: int) -> None:
    trainer.global_step = global_step
    cb.on_train_batch_end(trainer, module, None, None, 0)


def _averaged(cb: EMACallback) -> dict[str, torch.Tensor]:
    return dict(cb._averaged.module.named_parameters())


def _n_averaged(cb: EMACallback) -> int:
    return int(cb._averaged.n_averaged)


class TestEMAValidation:
    def test_decay(self) -> None:
        assert EMACallback(decay=0.999).decay == 0.999

    def test_window_steps_sets_the_decay(self) -> None:
        assert EMACallback(window_steps=1000).decay == pytest.approx(0.999)

    @pytest.mark.parametrize("decay", [0.0, 1.0, -0.5, 1.5])
    def test_decay_out_of_range_raises(self, decay: float) -> None:
        with pytest.raises(ValueError, match="in \\(0, 1\\)"):
            EMACallback(decay=decay)

    def test_decay_and_window_steps_exclusive(self) -> None:
        with pytest.raises(ValueError, match="exactly one"):
            EMACallback(decay=0.999, window_steps=1000)
        with pytest.raises(ValueError, match="exactly one"):
            EMACallback()

    def test_tiny_window_raises(self) -> None:
        with pytest.raises(ValueError, match="window_steps"):
            EMACallback(window_steps=1)


class TestEMAUpdate:
    def test_first_update_copies_the_model(self) -> None:
        module = _SimpleModule()
        cb = EMACallback(decay=0.9)
        trainer = _fitted(cb, module)

        module.linear.weight.data.fill_(3.0)
        _update(cb, trainer, module, 1)

        assert torch.equal(_averaged(cb)["linear.weight"], module.linear.weight)
        assert _n_averaged(cb) == 1

    def test_second_update_lerps_with_the_decay(self) -> None:
        module = _SimpleModule()
        cb = EMACallback(decay=0.9)
        trainer = _fitted(cb, module)

        module.linear.weight.data.fill_(1.0)
        _update(cb, trainer, module, 1)
        module.linear.weight.data.fill_(2.0)
        _update(cb, trainer, module, 2)

        expected = torch.full_like(module.linear.weight, 0.9 * 1.0 + 0.1 * 2.0)
        assert torch.allclose(_averaged(cb)["linear.weight"], expected)

    def test_one_update_per_optimizer_step(self) -> None:
        # with accumulate_grad_batches several batches share one global step
        module = _SimpleModule()
        cb = EMACallback(decay=0.9)
        trainer = _fitted(cb, module)

        for _ in range(3):
            _update(cb, trainer, module, 1)

        assert _n_averaged(cb) == 1

    def test_checkpoint_holds_the_live_buffers(self) -> None:
        module = _SimpleModule()
        cb = EMACallback(decay=0.9)
        trainer = _fitted(cb, module)

        module.get_buffer("bn.running_mean").fill_(1.0)
        _update(cb, trainer, module, 1)
        module.get_buffer("bn.running_mean").fill_(5.0)
        _update(cb, trainer, module, 2)

        checkpoint: dict = {"state_dict": module.state_dict()}
        cb.on_save_checkpoint(trainer, module, checkpoint)
        assert torch.all(checkpoint["state_dict"]["bn.running_mean"] == 5.0)

        # the averaged copy has old buffers, the model must not get them at the end
        cb.on_train_end(trainer, module)
        assert torch.all(module.get_buffer("bn.running_mean") == 5.0)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_update_does_not_wait_for_the_gpu(self) -> None:
        module = _SimpleModule()
        cb = EMACallback(decay=0.9)
        trainer = _fitted(cb, module)
        module.cuda()
        cb.on_fit_start(trainer, module)

        torch.cuda.set_sync_debug_mode("error")
        try:
            for step in range(1, 4):
                _update(cb, trainer, module, step)
        finally:
            torch.cuda.set_sync_debug_mode("default")

        assert _n_averaged(cb) == 3


class TestEMASwap:
    def test_validation_swaps_parameters_only(self) -> None:
        module = _SimpleModule()
        cb = EMACallback(decay=0.9)
        trainer = _fitted(cb, module)

        module.linear.weight.data.fill_(1.0)
        _update(cb, trainer, module, 1)
        module.linear.weight.data.fill_(2.0)
        module.get_buffer("bn.running_mean").fill_(5.0)
        module.get_buffer("_diag").fill_(9.0)

        cb.on_validation_epoch_start(trainer, module)
        assert torch.all(module.linear.weight == 1.0)
        assert torch.all(module.get_buffer("bn.running_mean") == 5.0)
        assert module.get_buffer("_diag") == 9.0

        cb.on_validation_epoch_end(trainer, module)
        assert torch.all(module.linear.weight == 2.0)

    def test_no_swap_outside_fit(self) -> None:
        # `validate` and `test` runs load the averaged weights from the checkpoint directly
        module = _SimpleModule()
        cb = EMACallback(decay=0.9)
        module.linear.weight.data.fill_(2.0)

        cb.on_validation_epoch_start(MagicMock(), module)
        assert torch.all(module.linear.weight == 2.0)


class _TrainableModule(L.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 1)

    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        return self.linear(batch).pow(2).mean()

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.1)


class _Data(Dataset):
    def __len__(self) -> int:
        return 16

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.full((4,), float(index))


def _fit(
    tmp_path: Path, cb: EMACallback, max_steps: int, ckpt_path: Path | None = None, every_n: int | None = None
) -> L.Trainer:
    """Fit a toy model on the CPU, checkpointing at `max_steps`, optionally resuming."""
    checkpoint = ModelCheckpoint(dirpath=tmp_path, every_n_train_steps=every_n or max_steps, save_top_k=-1)
    trainer = L.Trainer(
        max_steps=max_steps,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[cb, checkpoint],
    )
    trainer.fit(_TrainableModule(), DataLoader(_Data(), batch_size=2), ckpt_path=ckpt_path)
    return trainer


class TestEMACheckpointIntegration:
    def test_checkpoint_holds_averaged_and_training_weights(self, tmp_path: Path) -> None:
        _fit(tmp_path, EMACallback(decay=0.5), max_steps=4)

        ckpt = torch.load(tmp_path / "epoch=0-step=4.ckpt", weights_only=False)
        assert int(ckpt["averaging_state"]["n_averaged"]) == 4
        # `state_dict` is what inference loads, `current_model_state` is what a resume continues from
        assert not torch.equal(ckpt["state_dict"]["linear.weight"], ckpt["current_model_state"]["linear.weight"])

    def test_resume_takes_the_decay_from_the_config(self, tmp_path: Path) -> None:
        _fit(tmp_path, EMACallback(decay=0.9), max_steps=4)

        resumed = EMACallback(decay=0.5)
        _fit(tmp_path, resumed, max_steps=6, ckpt_path=tmp_path / "epoch=0-step=4.ckpt")

        assert resumed.decay == 0.5
        assert _n_averaged(resumed) == 6


class TestSWA:
    def test_swa_takes_no_decay(self) -> None:
        with pytest.raises(ValueError, match="swa"):
            EMACallback(average="swa", decay=0.9)
        with pytest.raises(ValueError, match="swa"):
            EMACallback(average="swa", window_steps=100)

    def test_unknown_average_raises(self) -> None:
        with pytest.raises(ValueError, match="average"):
            EMACallback(average="mean", decay=0.9)

    def test_start_at_step_below_one_raises(self) -> None:
        with pytest.raises(ValueError, match="start_at_step"):
            EMACallback(decay=0.9, start_at_step=0)

    def test_every_update_weighs_the_same(self) -> None:
        module = _SimpleModule()
        cb = EMACallback(average="swa")
        trainer = _fitted(cb, module)

        for step, value in enumerate((1.0, 2.0, 3.0), start=1):
            module.linear.weight.data.fill_(value)
            _update(cb, trainer, module, step)

        assert torch.allclose(_averaged(cb)["linear.weight"], torch.full_like(module.linear.weight, 2.0))
        assert cb.decay is None

    def test_updates_begin_at_start_at_step(self) -> None:
        module = _SimpleModule()
        cb = EMACallback(average="swa", start_at_step=3)
        trainer = _fitted(cb, module)

        for step, value in enumerate((1.0, 2.0, 3.0, 4.0), start=1):
            module.linear.weight.data.fill_(value)
            _update(cb, trainer, module, step)

        # steps 1 and 2 are skipped, 3 is the copy, 4 the first average
        assert _n_averaged(cb) == 2
        assert torch.allclose(_averaged(cb)["linear.weight"], torch.full_like(module.linear.weight, 3.5))

    def test_epoch_end_never_updates(self) -> None:
        assert not EMACallback(decay=0.9).should_update(epoch_idx=3)

    def test_live_weights_are_used_before_the_first_update(self) -> None:
        module = _SimpleModule()
        cb = EMACallback(average="swa", start_at_step=3)
        trainer = _fitted(cb, module)
        module.linear.weight.data.fill_(5.0)
        _update(cb, trainer, module, 1)

        cb.on_validation_epoch_start(trainer, module)
        assert torch.all(module.linear.weight == 5.0)
        cb.on_validation_epoch_end(trainer, module)

        checkpoint: dict = {"state_dict": module.state_dict()}
        cb.on_save_checkpoint(trainer, module, checkpoint)
        assert "averaging_state" not in checkpoint
        assert torch.all(checkpoint["state_dict"]["linear.weight"] == 5.0)

        cb.on_train_end(trainer, module)
        assert torch.all(module.linear.weight == 5.0)


class TestSWACheckpointIntegration:
    def test_checkpoints_before_and_after_the_start(self, tmp_path: Path) -> None:
        _fit(tmp_path, EMACallback(average="swa", start_at_step=3), max_steps=4, every_n=2)

        before = torch.load(tmp_path / "epoch=0-step=2.ckpt", weights_only=False)
        assert "averaging_state" not in before
        assert "current_model_state" not in before

        after = torch.load(tmp_path / "epoch=0-step=4.ckpt", weights_only=False)
        assert int(after["averaging_state"]["n_averaged"]) == 2

    def test_resume_from_a_checkpoint_before_the_start(self, tmp_path: Path) -> None:
        _fit(tmp_path, EMACallback(average="swa", start_at_step=3), max_steps=2)

        resumed = EMACallback(average="swa", start_at_step=3)
        _fit(tmp_path, resumed, max_steps=4, ckpt_path=tmp_path / "epoch=0-step=2.ckpt")

        assert _n_averaged(resumed) == 2


class _DecayModule(L.LightningModule):
    """One weight that moves by -0.2 per step at the stable learning rate, and a validation loss that never improves."""

    def __init__(self, decay_start_step: int | None = None) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(()))
        self.decay_start_step = decay_start_step
        self.trained: list[float] = []  # the weight at the start of every training step
        self.validated: list[float] = []  # the weight in every validation

    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        self.trained.append(self.weight.item())
        return 2.0 * self.weight

    def validation_step(self, batch: torch.Tensor, batch_idx: int) -> None:
        self.validated.append(self.weight.item())
        self.log("val_metrics/loss", torch.tensor(1.0))

    def configure_optimizers(self) -> OptimizerLRScheduler:
        optimizer = torch.optim.SGD(self.parameters(), lr=0.1)
        scheduler = WSDScheduler(
            optimizer, warmup_steps=0, max_lr=0.1, decay_steps=4, decay_start_step=self.decay_start_step
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


def _fit_decay(
    path: Path, module: _DecayModule, extra: list[L.Callback] | None = None, ckpt_path: Path | None = None
) -> None:
    """Train for 8 steps with a validation and a checkpoint every 2."""
    ema = EMACallback(decay=0.5, until_decay=True)
    checkpoint = ModelCheckpoint(dirpath=path, every_n_train_steps=2, save_top_k=-1)
    trainer = L.Trainer(
        max_steps=8,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        val_check_interval=2,
        callbacks=[ema, *(extra or []), checkpoint],
    )
    trainer.fit(module, DataLoader(_Data(), batch_size=2), DataLoader(_Data(), batch_size=16), ckpt_path=ckpt_path)


class TestUntilDecay:
    def test_a_triggered_decay_starts_from_the_average(self, tmp_path: Path) -> None:
        module = _DecayModule()
        _fit_decay(tmp_path, module, [LRPlateauTrigger(mode="cooldown", patience=1)])

        # the decay is triggered at step 4, where the live weight is -0.8 and the average -0.625
        assert module.trained[3:5] == pytest.approx([-0.6, -0.625])
        # the stable phase validates the average, the decay phase the live weight
        assert module.validated[:3] == pytest.approx([-0.3, -0.625, module.trained[6]])

        stable = torch.load(tmp_path / "epoch=0-step=2.ckpt", weights_only=False)
        assert stable["state_dict"]["weight"].item() == pytest.approx(-0.3)
        decayed = torch.load(tmp_path / "epoch=0-step=8.ckpt", weights_only=False)
        assert "averaging_state" not in decayed
        assert decayed["state_dict"]["weight"] == module.weight

    @pytest.mark.parametrize("step", [2, 4, 6])
    def test_a_resumed_run_takes_the_same_steps(self, tmp_path: Path, step: int) -> None:
        # resumed in the stable phase, right where the decay starts, and inside the decay phase
        whole, resumed = _DecayModule(decay_start_step=4), _DecayModule(decay_start_step=4)
        _fit_decay(tmp_path, whole)
        _fit_decay(tmp_path / "resumed", resumed, ckpt_path=tmp_path / f"epoch=0-step={step}.ckpt")

        assert len(whole.trained) == 8
        assert resumed.trained == pytest.approx(whole.trained[step:])

    def test_needs_the_wsd_scheduler(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="WSD"):
            _fit(tmp_path, EMACallback(decay=0.9, until_decay=True), max_steps=2)


class _HeadsModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Linear(4, 4)
        self.heads = nn.ModuleDict({"classification": nn.Linear(4, 1), "weight_reg": nn.Linear(4, 1)})


class _HeadsModule(L.LightningModule):
    """A backbone with two task heads under `model.heads`, the layout of the unified module."""

    def __init__(self) -> None:
        super().__init__()
        self.model = _HeadsModel()

    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        features = self.model.backbone(batch)
        out = self.model.heads["classification"](features) + self.model.heads["weight_reg"](features)
        return out.pow(2).mean()

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.01)


class TestEMATasks:
    def test_empty_tasks_raise(self) -> None:
        with pytest.raises(ValueError, match="tasks"):
            EMACallback(decay=0.9, tasks=[])

    def test_unknown_task_raises(self) -> None:
        cb = EMACallback(decay=0.9, tasks=["missing"])
        with pytest.raises(ValueError, match="missing"):
            _fitted(cb, _HeadsModule())

    def test_validation_swaps_only_the_task_head(self) -> None:
        module = _HeadsModule()
        cb = EMACallback(decay=0.9, tasks=["weight_reg"])
        trainer = _fitted(cb, module)

        for parameter in module.parameters():
            parameter.data.fill_(1.0)
        _update(cb, trainer, module, 1)
        for parameter in module.parameters():
            parameter.data.fill_(2.0)

        weight_reg = module.model.heads["weight_reg"]
        classification = module.model.heads["classification"]
        assert isinstance(weight_reg, nn.Linear)
        assert isinstance(classification, nn.Linear)

        cb.on_validation_epoch_start(trainer, module)
        assert torch.all(weight_reg.weight == 1.0)
        assert torch.all(classification.weight == 2.0)
        assert torch.all(module.model.backbone.weight == 2.0)

        cb.on_validation_epoch_end(trainer, module)
        assert torch.all(weight_reg.weight == 2.0)

    def test_train_end_copies_only_the_task_head(self) -> None:
        module = _HeadsModule()
        cb = EMACallback(decay=0.9, tasks=["weight_reg"])
        trainer = _fitted(cb, module)

        for parameter in module.parameters():
            parameter.data.fill_(1.0)
        _update(cb, trainer, module, 1)
        for parameter in module.parameters():
            parameter.data.fill_(2.0)

        weight_reg = module.model.heads["weight_reg"]
        assert isinstance(weight_reg, nn.Linear)

        cb.on_train_end(trainer, module)
        assert torch.all(weight_reg.weight == 1.0)
        assert torch.all(module.model.backbone.weight == 2.0)

    def test_checkpoint_averages_only_the_task_head(self, tmp_path: Path) -> None:
        cb = EMACallback(decay=0.5, tasks=["weight_reg"])
        checkpoint = ModelCheckpoint(dirpath=tmp_path, every_n_train_steps=4, save_top_k=-1)
        trainer = L.Trainer(
            max_steps=4,
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            callbacks=[cb, checkpoint],
        )
        trainer.fit(_HeadsModule(), DataLoader(_Data(), batch_size=2))

        ckpt = torch.load(tmp_path / "epoch=0-step=4.ckpt", weights_only=False)
        averaged, live = ckpt["state_dict"], ckpt["current_model_state"]
        assert not torch.equal(averaged["model.heads.weight_reg.weight"], live["model.heads.weight_reg.weight"])
        assert torch.equal(averaged["model.heads.classification.weight"], live["model.heads.classification.weight"])
        assert torch.equal(averaged["model.backbone.weight"], live["model.backbone.weight"])
