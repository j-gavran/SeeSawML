from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any

import lightning as L
from omegaconf import DictConfig


class Tracker(ABC):
    def __init__(self, experiment_conf: DictConfig, tracker_path: str) -> None:
        self.experiment_conf = experiment_conf
        self.tracker_path = tracker_path

        self.module: L.LightningModule

        self.current_epoch: int
        self.plotting_dirs: dict[str, str]
        self.stage: str

        self.base_dir = f"{self.tracker_path}/{self.experiment_conf['run_name']}/"

    def __call__(self, module: L.LightningModule) -> Tracker:
        self.module = module
        return self

    def on_first_epoch(self) -> None:
        self.create_dirs()

    def create_dirs(self) -> None:
        self.plotting_dirs = self.make_plotting_dirs()

        for d in list(self.plotting_dirs.values()):
            os.makedirs(d, exist_ok=True)

    @abstractmethod
    def make_plotting_dirs(self) -> dict[str, str]:
        pass

    def get_predictions(self, *args: Any, **kwargs: Any) -> None:
        return None

    @abstractmethod
    def compute(self, batch: Any, stage: str) -> bool:
        self.stage, self.current_epoch = stage, self.module.current_epoch

        if self.current_epoch == 0:
            self.on_first_epoch()

        if self.current_epoch % self.experiment_conf["check_metrics_n_epoch"] != 0 and self.stage != "test":
            return False

        self.get_predictions(stage)

        return True

    @abstractmethod
    def plot(self, stage: str) -> bool:
        self.module.logger.experiment.log_artifact(local_path=self.base_dir, run_id=self.module.logger.run_id)  # type: ignore
        return True
