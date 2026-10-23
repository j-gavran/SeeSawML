"""Tests for the finetune schedule: per-block parameter groups and the frozen-then-scaled learning rates."""

import copy
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock

import pytest
import torch
from conftest import ttHcc2L
from lightning.pytorch.utilities.types import OptimizerLRSchedulerConfig
from omegaconf import OmegaConf
from seesawml.training.finetune import FinetuneSchedule
from seesawml.training.optimizers import split_no_decay_param_groups
from seesawml.training.unified import UnifiedLightningModule, build_unified_module
from torch import nn

from tests.training.test_tthcc_signal_training import _CLASSES, _model_config, _sources_config


class _Backbone(nn.Module):
    """Stand-in with the block names a schedule refers to."""

    def __init__(self) -> None:
        super().__init__()
        self.main_encoder = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
        self.pool = nn.Linear(4, 4)
        self.heads = nn.ModuleDict({"classification": nn.Linear(4, 2)})
        self.table = nn.Embedding(3, 4)


# ---------------------------------------------------------------------------
# FinetuneSchedule
# ---------------------------------------------------------------------------


class TestFinetuneSchedule:
    def test_unknown_key_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown keys"):
            FinetuneSchedule.from_yaml({"freeze": ["pool"], "unfreeze": 3}, _Backbone())

    def test_prefix_without_parameters_raises_listing_the_blocks(self) -> None:
        with pytest.raises(ValueError, match=r"matches no parameter.*main_encoder"):
            FinetuneSchedule.from_yaml({"freeze": ["encoder"]}, _Backbone())

    def test_unfreeze_without_freeze_raises(self) -> None:
        with pytest.raises(ValueError, match="`freeze` is empty"):
            FinetuneSchedule.from_yaml({"unfreeze_after_steps": 3, "lr_scales": {"pool": 0.1}}, _Backbone())

    def test_empty_block_raises(self) -> None:
        with pytest.raises(ValueError, match="neither"):
            FinetuneSchedule.from_yaml({}, _Backbone())

    def test_negative_scale_raises(self) -> None:
        with pytest.raises(ValueError, match=">= 0"):
            FinetuneSchedule.from_yaml({"lr_scales": {"pool": -0.1}}, _Backbone())

    def test_frozen_until_the_step_then_scaled(self) -> None:
        schedule = FinetuneSchedule.from_yaml(
            {"freeze": ["main_encoder"], "unfreeze_after_steps": 3, "lr_scales": {"main_encoder": 0.1, "pool": 0.5}},
            _Backbone(),
        )

        assert schedule.scale_at("main_encoder", 0) == 0.0
        assert schedule.scale_at("main_encoder", 2) == 0.0
        assert schedule.scale_at("main_encoder", 3) == 0.1
        assert schedule.scale_at("pool", 0) == 0.5
        assert schedule.scale_at("", 0) == 1.0

    def test_null_keeps_the_block_frozen(self) -> None:
        schedule = FinetuneSchedule.from_yaml({"freeze": ["main_encoder"]}, _Backbone())
        assert schedule.scale_at("main_encoder", 10**9) == 0.0

    def test_longest_prefix_wins(self) -> None:
        schedule = FinetuneSchedule.from_yaml(
            {"freeze": ["main_encoder"], "lr_scales": {"main_encoder.1": 1.0}}, _Backbone()
        )

        assert schedule.prefix_of("main_encoder.0.weight") == "main_encoder"
        assert schedule.prefix_of("main_encoder.1.weight") == "main_encoder.1"
        assert schedule.prefix_of("pool.weight") == ""
        # the sub-block is not in `freeze`, so it trains from the start
        assert schedule.scale_at("main_encoder.1", 0) == 1.0


# ---------------------------------------------------------------------------
# Parameter groups
# ---------------------------------------------------------------------------


class TestParamGroups:
    def test_every_parameter_lands_in_one_named_group(self) -> None:
        model = _Backbone()
        schedule = FinetuneSchedule.from_yaml({"freeze": ["main_encoder"], "lr_scales": {"pool": 0.5}}, model)

        groups = split_no_decay_param_groups(model, weight_decay=0.01, prefix_of=schedule.prefix_of)

        seen: list[int] = []
        for group in groups:
            for param in group["params"]:
                seen.append(id(param))

        assert sorted(seen) == sorted(id(p) for p in model.parameters())
        assert len(seen) == len(list(model.parameters()))

        names = [group["name"] for group in groups]
        assert len(names) == len(set(names))
        assert set(names) == {
            "main_encoder.decay",
            "main_encoder.no_decay",
            "pool.decay",
            "pool.no_decay",
            "rest.decay",
            "rest.no_decay",
        }

        by_name = {group["name"]: group for group in groups}
        assert by_name["main_encoder.decay"]["prefix"] == "main_encoder"
        assert by_name["rest.no_decay"]["prefix"] == ""
        assert by_name["rest.no_decay"]["weight_decay"] == 0.0
        assert by_name["rest.decay"]["weight_decay"] == 0.01
        # the embedding table is 2-D but still lands in the no-decay group
        assert any(param is model.table.weight for param in by_name["rest.no_decay"]["params"])

    def test_default_call_keeps_the_two_unnamed_groups(self) -> None:
        groups = split_no_decay_param_groups(_Backbone(), weight_decay=0.01)

        assert [group["weight_decay"] for group in groups] == [0.01, 0.0]
        assert all("name" not in group for group in groups)

    def test_prefix_groups_without_the_decay_split(self) -> None:
        model = _Backbone()
        schedule = FinetuneSchedule.from_yaml({"freeze": ["pool"]}, model)

        groups = split_no_decay_param_groups(model, weight_decay=0.01, no_decay_1d=False, prefix_of=schedule.prefix_of)

        assert [group["name"] for group in groups] == ["rest.decay", "pool.decay"]


# ---------------------------------------------------------------------------
# Learning rates through the Lightning module
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sources_cfg(tthcc_2l: ttHcc2L) -> dict:
    return _sources_config(Path(tthcc_2l.root_data_dir), batch_size=32)


def _module(sources_cfg: dict, training: dict) -> UnifiedLightningModule:
    cfg = _model_config(pooling="cross", pooling_mode="multi_query")
    cfg["training"] = {**cfg["training"], **copy.deepcopy(training)}
    return build_unified_module(
        OmegaConf.create(cfg),
        sources_cfg,
        dataset_conf=OmegaConf.create({}),
        shared_task_kwargs={"classes": _CLASSES},
    )


_FINETUNE = {
    "freeze": ["main_encoder"],
    "unfreeze_after_steps": 2,
    "lr_scales": {"main_encoder": 0.1, "pool": 0.5},
}


def _lr_of(optimizer: torch.optim.Optimizer, name: str) -> float:
    for group in optimizer.param_groups:
        if group["name"] == name:
            return float(group["lr"])

    raise KeyError(name)


def _step(module: UnifiedLightningModule, scheduler: torch.optim.lr_scheduler.LRScheduler, global_step: int) -> None:
    module._trainer = MagicMock(global_step=global_step)
    module.lr_scheduler_step(scheduler, None)


class TestLearningRates:
    def test_frozen_blocks_sit_at_zero_until_the_step(self, sources_cfg: dict) -> None:
        module = _module(
            sources_cfg,
            {
                "finetune": _FINETUNE,
                "optimizer": {"optimizer_name": "AdamW", "optimizer_params": {"lr": 1.0e-3, "no_decay_1d": True}},
                "scheduler": {
                    "scheduler_name": "OneCycleLRWithTail",
                    "interval": "step",
                    "scheduler_params": {"max_lr": 1.0e-3, "total_steps": 10},
                },
            },
        )
        # `configure_optimizers` returns Lightning's wide union, a TypedDict cannot be narrowed at runtime
        out = cast(OptimizerLRSchedulerConfig, module.configure_optimizers())
        optimizer = out["optimizer"]
        lr_scheduler = out["lr_scheduler"]
        assert isinstance(lr_scheduler, dict)
        scheduler = lr_scheduler["scheduler"]

        # right after construction: step 0, the encoder is frozen and the pool is scaled
        base = dict(zip([g["name"] for g in optimizer.param_groups], scheduler.get_last_lr(), strict=True))
        assert _lr_of(optimizer, "main_encoder.decay") == 0.0
        assert _lr_of(optimizer, "pool.decay") == pytest.approx(0.5 * base["pool.decay"])
        assert _lr_of(optimizer, "rest.decay") == pytest.approx(base["rest.decay"])

        _step(module, scheduler, global_step=1)
        assert _lr_of(optimizer, "main_encoder.decay") == 0.0

        _step(module, scheduler, global_step=2)
        base = dict(zip([g["name"] for g in optimizer.param_groups], scheduler.get_last_lr(), strict=True))
        assert base["main_encoder.decay"] > 0.0
        assert _lr_of(optimizer, "main_encoder.decay") == pytest.approx(0.1 * base["main_encoder.decay"])
        assert _lr_of(optimizer, "main_encoder.no_decay") == pytest.approx(0.1 * base["main_encoder.no_decay"])
        assert _lr_of(optimizer, "pool.decay") == pytest.approx(0.5 * base["pool.decay"])
        assert _lr_of(optimizer, "rest.decay") == pytest.approx(base["rest.decay"])

    def test_recursive_scheduler_does_not_compound_the_scale(self, sources_cfg: dict) -> None:
        module = _module(
            sources_cfg,
            {
                "finetune": {"lr_scales": {"pool": 0.5}},
                "optimizer": {"optimizer_name": "AdamW", "optimizer_params": {"lr": 1.0e-3}},
                "scheduler": {
                    "scheduler_name": "ExponentialLR",
                    "interval": "step",
                    "scheduler_params": {"gamma": 0.5},
                },
            },
        )
        out = cast(OptimizerLRSchedulerConfig, module.configure_optimizers())
        optimizer = out["optimizer"]
        lr_scheduler = out["lr_scheduler"]
        assert isinstance(lr_scheduler, dict)
        scheduler = lr_scheduler["scheduler"]

        for k in range(1, 4):
            _step(module, scheduler, global_step=k)
            assert _lr_of(optimizer, "rest.decay") == pytest.approx(1.0e-3 * 0.5**k)
            assert _lr_of(optimizer, "pool.decay") == pytest.approx(0.5 * 1.0e-3 * 0.5**k)

    def test_without_a_scheduler_raises(self, sources_cfg: dict) -> None:
        module = _module(sources_cfg, {"finetune": {"lr_scales": {"pool": 0.5}}})
        with pytest.raises(ValueError, match="interval: step"):
            module.configure_optimizers()

    def test_epoch_scheduler_raises(self, sources_cfg: dict) -> None:
        module = _module(
            sources_cfg,
            {
                "finetune": {"lr_scales": {"pool": 0.5}},
                "scheduler": {
                    "scheduler_name": "ExponentialLR",
                    "interval": "epoch",
                    "scheduler_params": {"gamma": 0.5},
                },
            },
        )
        with pytest.raises(ValueError, match="interval: step"):
            module.configure_optimizers()

    def test_without_finetune_the_groups_stay_unnamed(self, sources_cfg: dict) -> None:
        module = _module(
            sources_cfg,
            {"optimizer": {"optimizer_name": "AdamW", "optimizer_params": {"lr": 1.0e-3, "no_decay_1d": True}}},
        )
        out = module.configure_optimizers()
        assert isinstance(out, dict)
        assert all("name" not in group for group in out["optimizer"].param_groups)
