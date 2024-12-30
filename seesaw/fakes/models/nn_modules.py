import logging
from abc import ABC, abstractmethod
from typing import Any, Callable

import lightning as L
import torch
from f9ml.training.trackers import Tracker
from lightning.pytorch.core.optimizer import LightningOptimizer
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from omegaconf import DictConfig
from torch.optim import Optimizer

from seesaw.fakes.dataset_scaling import get_seesaw_scalers
from seesaw.fakes.models.warmup import AttentionWarmupScheduler, SqrtExpScheduler, WarmupSchedulerType


class BaseLightningModule(ABC, L.LightningModule):
    def __init__(
        self,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        training_conf: DictConfig,
        tracker: Tracker | None = None,
    ) -> None:
        """Abstract base class for pytorch-lightning training.

        Parameters
        ----------
        dataset_conf : dict
            Dataset configuration.
        model_conf : dict
            Model configuration.
        training_conf : dict
            Training configuration.
        tracker : object or None, optional
            Class for tracking (plots and metrices).

        """
        super().__init__()
        self.dataset_conf, self.model_conf, self.training_conf = dataset_conf, model_conf, training_conf
        self.output_dim = model_conf.get("output_dim", None)
        self.tracker = tracker

        self.loss_func: Callable[..., torch.Tensor]
        self.model: torch.nn.Module

        if self.tracker is not None:
            self.tracker = self.tracker(self)

        self._setup_norm()

    def _setup_norm(self) -> None:
        if "scaler_save_path" not in self.dataset_conf:
            logging.info("No scaler_save_path provided. Skipping normalization!")
            self.standard_norm, self.minmax_norm = False, False
            return None

        categ_columns = self.dataset_conf.get("categ_columns", None)
        if categ_columns is not None:
            ignore_columns = list(categ_columns.keys())
        else:
            ignore_columns = []

        if self.dataset_conf["dataset_kwargs"].get("standard_norm", False):
            mu, std = get_seesaw_scalers(
                ntuple_hdf5_file=self.dataset_conf["files"],
                scale_type="standard",
                column_names=self.dataset_conf["column_names"],
                ignore_columns=ignore_columns,
                save_path=self.dataset_conf["scaler_save_path"],
            )
            self.mu, self.std = torch.Tensor(mu), torch.Tensor(std)

            logging.info(f"mu: {self.mu}, std: {self.std}.")
            self.standard_norm = True
        else:
            self.standard_norm = False

        if self.dataset_conf["dataset_kwargs"].get("minmax_norm", False):
            min_, max_ = get_seesaw_scalers(
                ntuple_hdf5_file=self.dataset_conf["files"],
                scale_type="minmax",
                column_names=self.dataset_conf["column_names"],
                ignore_columns=ignore_columns,
                save_path=self.dataset_conf["scaler_save_path"],
            )
            self.min, self.max = torch.Tensor(min_), torch.Tensor(max_)

            logging.info(f"min: {self.min}, max: {self.max}.")
            self.minmax_norm = True
        else:
            self.minmax_norm = False

        if self.standard_norm and self.minmax_norm:
            raise ValueError("Both standard and minmax normalization cannot be used together!")

        if not self.standard_norm and not self.minmax_norm:
            logging.warning("Normalization will not be used!")

    def _norm(self, X: torch.Tensor) -> torch.Tensor:
        if self.standard_norm:
            if self.device != self.mu.device:
                self.mu, self.std = self.mu.to(self.device), self.std.to(self.device)

            X = (X - self.mu) / self.std

        if self.minmax_norm:
            if self.device != self.min.device:
                self.min, self.max = self.min.to(self.device), self.max.to(self.device)

            X = (X - self.min) / (self.max - self.min)

        return X

    def configure_optimizers(self) -> OptimizerLRScheduler:
        get_optimizer = getattr(torch.optim, self.training_conf["optimizer"])
        optimizer_params = self.training_conf.get("optimizer_params", {})
        torch_optimizer = get_optimizer(self.parameters(), **optimizer_params)

        scheduler = self.training_conf.get("scheduler", False)
        warmup_scheduler = self.training_conf.get("warmup_scheduler", False)
        self.warmup_scheduler: WarmupSchedulerType | None = None

        if scheduler and warmup_scheduler:
            raise ValueError("Both warmup and regular schedulers cannot be used together!")

        if scheduler:
            scheduler_name = self.training_conf["scheduler"]["scheduler_name"]
            scheduler_params = self.training_conf["scheduler"].get("scheduler_params", {})

            get_scheduler = getattr(torch.optim.lr_scheduler, scheduler_name)
            torch_scheduler = get_scheduler(torch_optimizer, **scheduler_params)

            interval = self.training_conf["scheduler"].get("interval", "step")

            return {
                "optimizer": torch_optimizer,
                "lr_scheduler": {
                    "scheduler": torch_scheduler,
                    "monitor": "val_loss",
                    "interval": interval,
                },
            }

        elif warmup_scheduler:
            scheduler_name = self.training_conf["warmup_scheduler"]["scheduler_name"]
            scheduler_params = self.training_conf["warmup_scheduler"].get("scheduler_params", {})

            if scheduler_name == "AttentionWarmup":
                self.warmup_scheduler = AttentionWarmupScheduler(torch_optimizer, **scheduler_params)
            elif scheduler_name == "SqrtExpWarmup":
                self.warmup_scheduler = SqrtExpScheduler(torch_optimizer, **scheduler_params)
            else:
                raise ValueError("Invalid warmup scheduler!")

            return {"optimizer": torch_optimizer}

        else:
            return {"optimizer": torch_optimizer}

    def optimizer_step(
        self,
        epoch: int,
        batch_idx: int,
        optimizer: Optimizer | LightningOptimizer,
        optimizer_closure: Callable[[], Any] | None = None,
    ) -> None:
        if self.warmup_scheduler is not None:
            optimizer.step(closure=optimizer_closure)

            self.warmup_scheduler.step()
            optimizer.zero_grad()

            return None
        else:
            return super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        pass

    @abstractmethod
    def get_loss(self, batch: Any) -> Any:
        pass

    @abstractmethod
    def training_step(self, batch: Any, *args: tuple[Any]) -> torch.Tensor:
        pass

    @abstractmethod
    def validation_step(self, batch: Any, *args: tuple[Any]) -> None:
        pass

    @abstractmethod
    def test_step(self, batch: Any, *args: tuple[Any]) -> None:
        pass

    def on_train_start(self) -> None:
        self.logger.experiment.log_text(self.logger.run_id, str(self), "model_str.txt")  # type: ignore
