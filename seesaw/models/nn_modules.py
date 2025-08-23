import logging
import os
from abc import ABC, abstractmethod
from typing import Any, Callable, Iterator

import lightning as L
import psutil
import torch
from f9columnar.utils.helpers import dump_pickle
from lightning.pytorch.core.optimizer import LightningOptimizer
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from omegaconf import DictConfig
from torch.optim import Optimizer

from seesaw.dataset_utils.hdf5_ml_dataloader import WeightedBatchType
from seesaw.models.tracker import Tracker
from seesaw.models.warmup import AttentionWarmupScheduler, SqrtExpScheduler, WarmupScheduler


class BaseLightningModule(ABC, L.LightningModule):
    def __init__(
        self,
        dataset_conf: DictConfig,
        training_conf: DictConfig,
        tracker: Tracker | None = None,
    ) -> None:
        """Abstract base class for pytorch-lightning training.

        Parameters
        ----------
        dataset_conf : dict
            Dataset configuration.
        training_conf : dict
            Training configuration.
        tracker : object or None, optional
            Class for tracking (plots and metrices).

        """
        super().__init__()
        self.dataset_conf, self.training_conf = dataset_conf, training_conf

        self._log_train_memory = self.training_conf.get("log_train_memory", False)

        self.loss_func: Callable[..., torch.Tensor]
        self.model: torch.nn.Module

        self.set_tracker(tracker)

    def set_tracker(self, tracker: Tracker | None) -> None:
        if tracker is None:
            self.tracker = None
        else:
            self.tracker = tracker(self)

    def configure_optimizers(self) -> OptimizerLRScheduler:
        get_optimizer = getattr(torch.optim, self.training_conf["optimizer"])
        optimizer_params = self.training_conf.get("optimizer_params", {})
        torch_optimizer = get_optimizer(self.parameters(), **optimizer_params)

        scheduler = self.training_conf.get("scheduler", False)
        warmup_scheduler = self.training_conf.get("warmup_scheduler", False)
        self.warmup_scheduler: WarmupScheduler | None = None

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
    def get_loss(self, batch: WeightedBatchType, stage: str | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        pass

    @abstractmethod
    def get_accuracy(self, y_hat: torch.Tensor, batch: WeightedBatchType) -> torch.Tensor | None:
        return None

    def training_step(self, batch: WeightedBatchType, *args: Any) -> torch.Tensor:
        loss, _ = self.get_loss(batch, "train")
        self.log("train_loss", loss, batch_size=batch[0].size()[0], prog_bar=True)

        if self.global_step == 0:
            try:
                save_path = os.path.join(
                    self.training_conf["model_save_path"],
                    f"{self.logger._run_name}_reports.p",  # type: ignore
                )
                dump_pickle(save_path, batch[-1])
            except Exception as e:
                logging.warning(f"Could not save reports: {e}")

        if self._log_train_memory:
            process = psutil.Process()
            self.log(
                "train_memory_usage",
                process.memory_info().rss / 1024**2,
                on_step=True,
                on_epoch=True,
                batch_size=batch[0].size()[0],
            )

        return loss

    def validation_step(self, batch: WeightedBatchType, *args: Any) -> None:
        loss, y_hat = self.get_loss(batch, "val")
        self.log("val_loss", loss, batch_size=batch[0].size()[0], prog_bar=True)

        if y_hat is not None:
            val_acc = self.get_accuracy(y_hat, batch)
            if val_acc is not None:
                self.log("val_accuracy", val_acc, batch_size=batch[0].size()[0])

        if self.tracker:
            self.tracker.compute(batch, stage="val")

    def on_validation_epoch_end(self) -> None:
        if self.tracker:
            self.tracker.plot(stage="val")

    def test_step(self, batch: WeightedBatchType, *args: Any) -> None:
        loss, y_hat = self.get_loss(batch, "test")
        self.log("test_loss", loss, batch_size=batch[0].size()[0])

        if y_hat is not None:
            test_acc = self.get_accuracy(y_hat, batch)
            if test_acc is not None:
                self.log("test_accuracy", test_acc, batch_size=batch[0].size()[0])

        if self.tracker:
            self.tracker.compute(batch, stage="test")

    def on_test_epoch_end(self) -> None:
        if self.tracker:
            self.tracker.plot(stage="test")

    def on_train_start(self) -> None:
        try:
            self.logger.experiment.log_text(self.logger.run_id, str(self), "model_str.txt")  # type: ignore
        except AttributeError:
            pass

    def on_train_epoch_end(self) -> None:
        if self.training_conf.get("scheduler", False):
            reduce_lr_on_epoch = self.training_conf["scheduler"].get("reduce_lr_on_epoch", None)
            if reduce_lr_on_epoch is not None:
                self.lr_schedulers().base_lrs = [self.lr_schedulers().base_lrs[0] * reduce_lr_on_epoch]  # type: ignore

            if self.training_conf["scheduler"].get("interval", "step") == "epoch":
                self.lr_schedulers().step()  # type: ignore

        reduce_lr_on_epoch = self.training_conf.get("reduce_lr_on_epoch", None)
        if reduce_lr_on_epoch is not None:
            for param_group in self.optimizers().optimizer.param_groups:  # type: ignore
                param_group["lr"] = param_group["lr"] * reduce_lr_on_epoch


class BatchCompletedLightningModule(BaseLightningModule):
    def __init__(
        self,
        dataset_conf: DictConfig,
        training_conf: DictConfig,
        tracker: Tracker | None = None,
    ) -> None:
        super().__init__(dataset_conf, training_conf, tracker)

    @abstractmethod
    def get_loss(self, batch: WeightedBatchType, stage: str | None = None) -> Any:
        pass

    @staticmethod
    def _cat_batch(X, X_cat, y, y_cat, w, w_cat, y_lt, y_lt_cat):
        X_cat, y_cat = torch.cat((X_cat, X), dim=0), torch.cat((y_cat, y), dim=0)
        w_cat, y_lt_cat = torch.cat((w_cat, w), dim=0), torch.cat((y_lt_cat, y_lt), dim=0)

        return X_cat, y_cat, w_cat, y_lt_cat

    @staticmethod
    def _cut_batch(X_cat, y_cat, w_cat, y_lt_cat, cut):
        X_cat, y_cat = X_cat[:cut], y_cat[:cut]
        w_cat, y_lt_cat = w_cat[:cut], y_lt_cat[:cut]

        return X_cat, y_cat, w_cat, y_lt_cat

    def training_step(self, dataloader_iter: Iterator) -> torch.Tensor | None:  # type: ignore
        batch: WeightedBatchType

        current_batch_size = 0
        while True:
            try:
                batch, _, _ = next(dataloader_iter)
            except StopIteration:
                return None

            X, y, w, y_lt, reports = batch
            actual_batch_size, expected_batch_size = len(X), reports["batch_size"]

            if current_batch_size == 0:
                X_cat, y_cat, w_cat, y_lt_cat = X, y, w, y_lt

                if actual_batch_size == expected_batch_size:
                    break
            else:
                X_cat, y_cat, w_cat, y_lt_cat = self._cat_batch(X, X_cat, y, y_cat, w, w_cat, y_lt, y_lt_cat)

            current_batch_size += actual_batch_size

            if current_batch_size == expected_batch_size:
                break

            if current_batch_size > expected_batch_size:
                X_cat, y_cat, w_cat, y_lt_cat = self._cut_batch(X_cat, y_cat, w_cat, y_lt_cat, expected_batch_size)
                break

        X_cat, y_cat = X_cat.to(self.device), y_cat.to(self.device)
        w_cat, y_lt_cat = w_cat.to(self.device), y_lt_cat.to(self.device)

        cat_batch = (X_cat, y_cat, w_cat, y_lt_cat, reports)

        loss, extra = self.get_loss(cat_batch, "train")
        self.log("train_loss", loss, batch_size=cat_batch[0].size()[0])

        if type(extra) is dict:
            for key, value in extra.items():
                self.log(f"train_{key}", value, batch_size=cat_batch[0].size()[0])

        if self.global_step == 0:
            try:
                save_path = os.path.join(
                    self.training_conf["model_save_path"],
                    f"{self.logger._run_name}_reports.p",  # type: ignore
                )
                dump_pickle(save_path, reports)
            except Exception as e:
                logging.warning(f"Could not save reports: {e}")

        return loss
