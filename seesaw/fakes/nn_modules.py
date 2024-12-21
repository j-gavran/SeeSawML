import logging
from abc import ABC, abstractmethod
from typing import Any, Callable

import lightning as L
import pytorch_warmup as warmup
import torch
from f9ml.nn.mlp import BasicMLP, BasicResMLP
from f9ml.training.trackers import Tracker
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from omegaconf import DictConfig
from torchmetrics.classification import BinaryAccuracy

from seesaw.fakes.dataset_scaling import get_seesaw_scalers
from seesaw.fakes.hdf5_dataloader import WeightedBatchType
from seesaw.fakes.utils import get_num_den_weights


def get_warmup_scheduler(name: str) -> Callable:
    if name == "RAdamWarmup":
        return warmup.radam.RAdamWarmup
    elif name == "UntunedExponentialWarmup":
        return warmup.untuned.UntunedExponentialWarmup
    elif name == "UntunedLinearWarmup":
        return warmup.untuned.UntunedLinearWarmup
    elif name == "ExponentialWarmup":
        return warmup.base.ExponentialWarmup
    elif name == "LinearWarmup":
        return warmup.base.LinearWarmup
    else:
        raise ValueError(f"Unknown warmup scheduler: {name}.")


class Module(ABC, L.LightningModule):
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
        optimizer = getattr(torch.optim, self.training_conf["optimizer"])
        optimizer_params = self.training_conf.get("optimizer_params", {})
        optimizer = optimizer(self.parameters(), **optimizer_params)

        self.warmup_scheduler, self.scheduler = None, None
        scheduler_key = None

        if self.training_conf.get("warmup_scheduler", False) and self.training_conf.get("scheduler", False):
            raise ValueError("Both warmup and regular schedulers cannot be used together!")

        if self.training_conf.get("scheduler", False):
            scheduler_key = "scheduler"

        if self.training_conf.get("warmup_scheduler", False):
            scheduler_key = "warmup_scheduler"

        if scheduler_key == "scheduler":
            get_scheduler = getattr(torch.optim.lr_scheduler, self.training_conf["scheduler"]["scheduler_name"])
            scheduler_params = self.training_conf["scheduler"].get("scheduler_params", {})
            scheduler = get_scheduler(optimizer, **scheduler_params)

            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val_loss",
                    "interval": self.training_conf["scheduler"]["interval"],
                },
            }

        elif scheduler_key == "warmup_scheduler":
            warmup_base_conf = self.training_conf["warmup_scheduler"]["scheduler"]
            warmup_conf = self.training_conf["warmup_scheduler"]

            get_scheduler = getattr(torch.optim.lr_scheduler, warmup_base_conf["scheduler_name"])
            scheduler_params = warmup_base_conf.get("scheduler_params", {})
            self.scheduler = get_scheduler(optimizer, **scheduler_params)

            get_scheduler = get_warmup_scheduler(warmup_conf["scheduler_name"])
            scheduler_params = warmup_conf.get("scheduler_params", {})
            self.warmup_scheduler = get_scheduler(optimizer, **scheduler_params)

            return {"optimizer": optimizer}

        else:
            return {"optimizer": optimizer}

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
        if self.warmup_scheduler is None:
            return super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)
        else:
            optimizer.step(closure=optimizer_closure)

            with self.warmup_scheduler.dampening():
                self.scheduler.step()

            optimizer.zero_grad()

            return None

    @abstractmethod
    def forward(self, batch: Any) -> torch.Tensor:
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

    def on_train_epoch_end(self) -> None:
        if "scheduler" in self.training_conf:
            reduce_lr_on_epoch = self.training_conf["scheduler"].get("reduce_lr_on_epoch", None)
            if reduce_lr_on_epoch is not None:
                self.lr_schedulers().base_lrs = [self.lr_schedulers().base_lrs[0] * reduce_lr_on_epoch]  # type: ignore


class NNClassifier(Module):
    def __init__(
        self,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        training_conf: DictConfig,
        tracker: Tracker | None = None,
    ) -> None:
        super().__init__(dataset_conf, model_conf, training_conf, tracker)

        if self.model_conf["model"] == "MLP":
            self.model = BasicMLP(
                [self.model_conf["input_dim"]] + self.model_conf["hidden_dim"] + [1],
                act=self.model_conf["act"],
                act_out=None,
                batchnorm=self.model_conf.get("batchnorm", False),
                act_first=self.model_conf.get("act_first", True),
                dropout=self.model_conf.get("dropout", None),
            )
        elif self.model_conf["model"] == "ResMLP":
            self.model = BasicResMLP(
                [self.model_conf["input_dim"]] + self.model_conf["hidden_dim"] + [1],
                act=self.model_conf["act"],
                act_out=None,
                batchnorm=self.model_conf["batchnorm"],
                act_first=self.model_conf.get("act_first", True),
                dropout=self.model_conf.get("dropout", None),
                repeats=self.model_conf.get("repeats", 2),
            )
        else:
            raise NotImplementedError("The model set in the params is not yet implemented!")

        self.loss_func = torch.nn.BCEWithLogitsLoss(reduction="none")
        self.binary_acc = BinaryAccuracy().to(self.device)

        self.save_hyperparameters(ignore=["tracker", "loss_func"])

    def get_accuracy(self, y_hat, y):
        return self.binary_acc(y_hat, y)


class WeightedNNClassifier(NNClassifier):
    def __init__(
        self,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        training_conf: DictConfig,
        tracker: Tracker | None = None,
    ) -> None:
        super().__init__(dataset_conf, model_conf, training_conf, tracker)

        if "loss" in self.training_conf:
            logging.warning("Ignoring provided loss. Using BCEWithLogitsLoss!")

        if "act_out" in self.model_conf:
            logging.warning("Ignoring provided act_out. Using logits as output!")

        super().__init__(dataset_conf, model_conf, training_conf, tracker)

        if self.training_conf.get("standard_norm", False):
            mu, std = get_seesaw_scalers(
                ntuple_hdf5_file=dataset_conf["files"],
                scale_type="standard",
                column_names=dataset_conf["column_names"],
                save_path=dataset_conf["scaler_save_path"],
            )
            self.mu, self.std = torch.tensor(mu), torch.tensor(std)
            self.standard_norm = True
        else:
            self.standard_norm = False

        if self.training_conf.get("minmax_norm", False):
            min_, max_ = get_seesaw_scalers(
                ntuple_hdf5_file=dataset_conf["files"],
                scale_type="minmax",
                column_names=dataset_conf["column_names"],
                save_path=dataset_conf["scaler_save_path"],
            )
            self.min, self.max = torch.tensor(min_), torch.tensor(max_)
            self.minmax_norm = True
        else:
            self.minmax_norm = False

        if self.standard_norm and self.minmax_norm:
            raise ValueError("Both standard and minmax normalization cannot be used together!")

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        if self.standard_norm:
            if self.device != self.mu.device:
                self.mu, self.std = self.mu.to(self.device), self.std.to(self.device)

            X = (X - self.mu) / self.std

        if self.minmax_norm:
            if self.device != self.min.device:
                self.min, self.max = self.min.to(self.device), self.max.to(self.device)

            X = (X - self.min) / (self.max - self.min)

        return self.model(X)

    @abstractmethod
    def get_loss(self, batch: WeightedBatchType) -> tuple[torch.Tensor, torch.Tensor]:
        pass

    def training_step(self, batch: WeightedBatchType, *args: Any) -> torch.Tensor:
        loss, _ = self.get_loss(batch)
        self.log("train_loss", loss, batch_size=batch[0].size()[0])
        return loss

    def validation_step(self, batch: WeightedBatchType, *args: Any) -> None:
        loss, y_hat = self.get_loss(batch)
        self.log("val_loss", loss, batch_size=batch[0].size()[0])

        val_acc = self.get_accuracy(y_hat, batch[1])
        self.log("val_accuracy", val_acc, batch_size=batch[0].size()[0])

        if self.tracker:
            self.tracker.compute(batch, stage="val")

    def on_validation_epoch_end(self) -> None:
        if self.tracker:
            self.tracker.plot(stage="val")

    def test_step(self, batch: WeightedBatchType, *args: Any) -> None:
        loss, y_hat = self.get_loss(batch)
        self.log("test_loss", loss, batch_size=batch[0].size()[0])

        test_acc = self.get_accuracy(y_hat, batch[1])
        self.log("test_accuracy", test_acc, batch_size=batch[0].size()[0])

        if self.tracker:
            self.tracker.compute(batch, stage="test")

    def on_test_epoch_end(self) -> None:
        if self.tracker:
            self.tracker.plot(stage="test")


class DenNumClassifier(WeightedNNClassifier):
    def __init__(
        self,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        training_conf: DictConfig,
        tracker: Tracker | None = None,
    ) -> None:
        super().__init__(dataset_conf, model_conf, training_conf, tracker)

    def get_loss(self, batch: WeightedBatchType) -> tuple[torch.Tensor, torch.Tensor]:
        X, y, w, _, reports = batch

        if reports["use_data"] is False or reports["use_mc"] is False:
            raise RuntimeError("Invalid data/mc configuration!")

        y_hat = self(X).flatten()

        loss = torch.mean(w * self.loss_func(y_hat, y))

        return loss, y_hat


class RatioClassifier(WeightedNNClassifier):
    def __init__(
        self,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        training_conf: DictConfig,
        num_model: torch.nn.Module,
        den_model: torch.nn.Module,
        tracker: Tracker | None = None,
    ) -> None:
        super().__init__(dataset_conf, model_conf, training_conf, tracker)
        self.num_model = num_model.eval()
        self.den_model = den_model.eval()

    def get_loss(self, batch: WeightedBatchType) -> tuple[torch.Tensor, torch.Tensor]:
        X, _, w, y_lt, reports = batch

        if reports["use_loose"] is False or reports["use_tight"] is False:
            raise RuntimeError("Invalid loose/tight configuration!")

        if reports["use_data"] is True and reports["use_mc"] is False:
            is_data = True
        elif reports["use_data"] is False and reports["use_mc"] is True:
            is_data = False
        else:
            raise RuntimeError("Invalid data/mc configuration!")

        # tight -> numerator
        tight_mask = y_lt == 1.0
        tight_idx = torch.argwhere(tight_mask).flatten()

        tight = X[tight_mask]

        tight_reweighted = get_num_den_weights(
            self.num_model,
            tight,
            mc_label=reports["mc_label"],
            data_label=reports["data_label"],
            is_data=is_data,
        )
        tight_reweighted = tight_reweighted.flatten()
        tight_w = tight_reweighted * w[tight_mask]

        w[tight_idx] = tight_w

        # loose -> denominator
        loose_mask = y_lt == 0.0
        loose_idx = torch.argwhere(loose_mask).flatten()

        loose = X[loose_mask]
        loose_reweighted = get_num_den_weights(
            self.den_model,
            loose,
            mc_label=reports["mc_label"],
            data_label=reports["data_label"],
            is_data=is_data,
        )
        loose_reweighted = loose_reweighted.flatten()
        loose_w = loose_reweighted * w[loose_mask]

        w[loose_idx] = loose_w

        y_hat = self(X).flatten()

        loss = torch.mean(w * self.loss_func(y_hat, y_lt))

        return loss, y_hat
