"""Tests for a training cut into jobs, which is the same as one that never stopped."""

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import lightning as L
import pandas as pd
import pytest
import torch
from conftest import ttHcc2L
from lightning.fabric.plugins.io.torch_io import TorchCheckpointIO
from lightning.pytorch.utilities import rank_zero_only
from omegaconf import DictConfig
from seesawml.training.train import _train_run
from seesawml.training.trainer_utils import get_logger
from seesawml.training.walltime import WalltimeCheckpoint
from seesawml.utils.submit.progress import PROGRESS_FILE_VARIABLE, STOP_TIME_VARIABLE, read_progress, update_progress

from tests.training.test_finetune_pipeline import _full_cfg
from tests.training.test_pretrained import _config


@pytest.fixture
def start_job(tthcc_2l: ttHcc2L, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Run `seesawml train --resume` as one job. Its progress and its run directory come back."""
    for name in ("results", "models", "logs", "data"):
        monkeypatch.setenv(f"ANALYSIS_ML_{name.upper()}_DIR", str(tmp_path / name))

    monkeypatch.setenv("ANALYSIS_ML_USE_TMP", "0")

    def config(run_name: str, **training_extra: Any) -> DictConfig:
        training = {
            "max_epochs": 2,
            "accumulate_grad_batches": 2,
            "save_top_k": -1,
            "ema": {"decay": 0.5},
            **training_extra,
        }
        cfg = _full_cfg(Path(tthcc_2l.root_data_dir), _config(), run_name=run_name, training_extra=training)
        # 4 optimizer steps in an epoch, with a validation after every second one
        cfg.experiment_config.update({"limit_train_batches": 8, "val_check_interval": 4, "log_every_n_steps": 3})

        return cfg

    def start(run_name: str, stop_time: float, **training_extra: Any) -> tuple[dict, Path]:
        progress_file = tmp_path / f"{run_name}.json"
        monkeypatch.setenv(STOP_TIME_VARIABLE, str(stop_time))
        monkeypatch.setenv(PROGRESS_FILE_VARIABLE, str(progress_file))
        _train_run(config(run_name, **training_extra), argparse.Namespace(resume=True))

        return read_progress(progress_file), tmp_path / "models" / "checkpoints" / run_name

    return start


def _validations(run_dir: Path) -> tuple[list[int], list[float]]:
    metrics = pd.read_csv(run_dir / "metrics.csv")
    loss = metrics[metrics["metric"] == "val_metrics/loss"].sort_values("step")

    return list(loss["step"]), list(loss["value"])


def test_a_training_cut_into_jobs_takes_the_same_steps(start_job) -> None:
    progress, whole = start_job("whole", stop_time=float("inf"))
    assert (progress["state"], progress["step"], progress["steps"], progress["seconds_left"]) == ("done", 8, 8, 0)

    # a stop time in the past ends a job at its first check, at every third step
    jobs, seeds = [], []
    for _ in range(3):
        jobs.append(start_job("cut", stop_time=0.0))
        seeds.append(torch.initial_seed())

    progress, cut = jobs[-1]

    # a validation follows step 6, so the second job runs it and stops one step later
    assert [(job["state"], job["step"]) for job, _ in jobs] == [("stopped", 3), ("stopped", 7), ("done", 8)]
    # every job draws other random numbers, but reads the events in the same order
    assert seeds == [0, 3, 7]

    steps, losses = _validations(whole)
    assert len(steps) == 4
    assert _validations(cut)[0] == steps
    # a new process fills up its batches to other lengths, so the same events give another last digit
    assert _validations(cut)[1] == pytest.approx(losses, rel=1.0e-6)
    assert progress["loss"] == pytest.approx(losses[-1], rel=1.0e-6)

    names = sorted(path.name.removeprefix("whole") for path in whole.glob("whole_*.ckpt"))
    assert len(names) == 4
    assert sorted(path.name.removeprefix("cut") for path in cut.glob("cut_*.ckpt")) == names
    # `last-v1.ckpt` would mean that the callbacks do not share one `last.ckpt`
    assert len(list(cut.glob("last*.ckpt"))) == 1

    for name in names:
        expected = torch.load(whole / f"whole{name}", map_location="cpu", weights_only=False)["state_dict"]
        got = torch.load(cut / f"cut{name}", map_location="cpu", weights_only=False)["state_dict"]
        assert expected.keys() == got.keys()
        assert all(torch.allclose(expected[key], got[key], rtol=0.0, atol=1.0e-6) for key in expected), name


def test_a_crash_loses_only_the_steps_since_the_last_save(
    start_job, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    on_train_batch_end = WalltimeCheckpoint.on_train_batch_end

    def crash_after_step_four(self: WalltimeCheckpoint, trainer: L.Trainer, *args: Any) -> None:
        on_train_batch_end(self, trainer, *args)
        if trainer.global_step == 4:
            raise RuntimeError("out of memory")

    monkeypatch.setattr(WalltimeCheckpoint, "on_train_batch_end", crash_after_step_four)

    with pytest.raises(RuntimeError, match="out of memory"):
        start_job("crashed", float("inf"), periodic_checkpointing={"train_time_interval_minutes": 0.0})

    # the clock is read at every third step
    last = tmp_path / "models/checkpoints/crashed/last.ckpt"
    assert torch.load(last, map_location="cpu", weights_only=False)["global_step"] == 3


def test_an_error_of_the_training_is_not_taken_for_the_stop(start_job, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("out of memory")

    monkeypatch.setattr("seesawml.training.train._fit", broken)

    with pytest.raises(RuntimeError, match="out of memory"):
        start_job("broken", stop_time=0.0)


def test_a_checkpoint_that_could_not_be_written_is_not_a_stop(
    start_job, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        # in the thread of `async_checkpointing`, while the training goes on
        time.sleep(0.5)
        raise RuntimeError("no space left")

    monkeypatch.setattr(TorchCheckpointIO, "save_checkpoint", fail)

    with pytest.raises(RuntimeError, match="no space left"):
        start_job("full", stop_time=0.0)

    assert read_progress(tmp_path / "full.json")["state"] == "running"


def test_resume_needs_a_run_name(tthcc_2l: ttHcc2L) -> None:
    cfg = _full_cfg(Path(tthcc_2l.root_data_dir), _config(), run_name="+suffix")

    with pytest.raises(ValueError, match="run_name"):
        _train_run(cfg, argparse.Namespace(resume=True))


_TWO_RANKS = """
import os, sys, time
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from seesawml.training import walltime
from torch.utils.data import DataLoader

folder, rank = Path(sys.argv[1]), int(os.environ["RANK"])


class Module(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    def training_step(self, batch, batch_idx):
        # rank one is far behind, and after three steps rank zero has no time left for a validation
        walltime.time.time = lambda: 100.0 if rank == 0 and batch_idx >= 2 else 0.0
        return (self.weight * batch.mean()).sum()

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


trainer = L.Trainer(
    accelerator="cpu", devices=2, strategy="ddp", max_epochs=1, logger=False, enable_progress_bar=False,
    log_every_n_steps=1,
    callbacks=[ModelCheckpoint(dirpath=folder, save_last=True), walltime.WalltimeCheckpoint(105.0, folder / "p.json")],
)
try:
    trainer.fit(Module(), DataLoader(torch.ones(40, 1), batch_size=2))
except RuntimeError:
    (folder / f"rank_{rank}").write_text(str(trainer.global_step))
"""


def test_all_ranks_stop_at_the_same_step(tmp_path: Path) -> None:
    script = tmp_path / "two_ranks.py"
    script.write_text(_TWO_RANKS)
    # from the job before
    update_progress(tmp_path / "p.json", validation_seconds=10.0)

    argv = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2", str(script)]
    result = subprocess.run([*argv, str(tmp_path)], capture_output=True, text=True, timeout=120)

    assert result.returncode == 0, result.stderr
    assert [(tmp_path / f"rank_{rank}").read_text() for rank in (0, 1)] == ["3", "3"]
    assert torch.load(tmp_path / "last.ckpt", weights_only=False)["global_step"] == 3
    assert read_progress(tmp_path / "p.json")["state"] == "stopped"


@pytest.mark.parametrize("comet_api_key", [None, "a key"])
def test_the_other_ranks_leave_the_database_and_the_ids_to_rank_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, comet_api_key: str | None
) -> None:
    monkeypatch.setattr(rank_zero_only, "rank", 1)
    get_logger("experiment", "run", str(tmp_path), comet_api_key, resume_state_path=tmp_path / "logger_state.json")

    assert list(tmp_path.iterdir()) == []
