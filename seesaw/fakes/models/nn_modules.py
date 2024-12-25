from abc import ABC, abstractmethod
from typing import Any, Callable

import lightning as L
import torch
from f9ml.training.trackers import Tracker
from lightning.pytorch.core.optimizer import LightningOptimizer
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from omegaconf import DictConfig
from torch.optim import Optimizer

from seesaw.fakes.warmup import AttentionWarmupScheduler, SqrtExpScheduler, WarmupSchedulerType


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
    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        pass

    @abstractmethod
    def get_loss(self, batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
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
