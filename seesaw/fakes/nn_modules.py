import logging
from abc import ABC, abstractmethod
from typing import Any, Callable

import lightning as L
import numpy as np
import torch
from f9ml.nn.mlp import BasicMLP, BasicResMLP
from f9ml.training.trackers import Tracker
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from torchmetrics.classification import BinaryAccuracy

from seesaw.fakes.hdf5_dataloader import WeightedBatchType


class Module(ABC, L.LightningModule):
    def __init__(
        self,
        model_conf: dict[str, Any],
        training_conf: dict[str, Any],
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
        self.model_conf, self.training_conf = model_conf, training_conf
        self.output_dim = model_conf.get("output_dim", None)
        self.tracker = tracker

        self.loss_func: Callable[..., torch.Tensor]
        self.model: torch.nn.Module

        if self.tracker is not None:
            self.tracker = self.tracker(self)

    def configure_optimizers(self) -> OptimizerLRScheduler:
        optimizer = getattr(torch.optim, self.training_conf["optimizer"])
        optimizer = optimizer(
            self.parameters(),
            lr=self.training_conf["learning_rate"],
            weight_decay=self.training_conf["weight_decay"],
        )

        if self.training_conf["scheduler"]["scheduler_name"]:
            get_scheduler = getattr(torch.optim.lr_scheduler, self.training_conf["scheduler"]["scheduler_name"])
            scheduler = get_scheduler(optimizer, **self.training_conf["scheduler"]["scheduler_params"])
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val_loss",
                    "interval": self.training_conf["scheduler"]["interval"],
                },
            }
        else:
            return {"optimizer": optimizer}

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
        if self.training_conf["scheduler"]["scheduler_name"]:
            reduce_lr_on_epoch = self.training_conf["scheduler"].get("reduce_lr_on_epoch", None)
            if reduce_lr_on_epoch is not None:
                self.lr_schedulers().base_lrs = [self.lr_schedulers().base_lrs[0] * reduce_lr_on_epoch]  # type: ignore

    def on_validation_epoch_end(self) -> None:
        if self.tracker:
            self.tracker.compute(stage="val")
            self.tracker.plot()

    def on_test_start(self) -> None:
        if self.tracker:
            self.tracker.compute(stage="test")
            self.tracker.plot()


class NNClassifier(Module):
    def __init__(
        self,
        model_conf: dict[str, Any],
        training_conf: dict[str, Any],
        tracker: Tracker | None = None,
    ) -> None:
        super().__init__(model_conf, training_conf, tracker=tracker)

        if model_conf["model"] == "MLP":
            self.model = BasicMLP(
                [model_conf["input_dim"]] + model_conf["hidden_dim"] + [model_conf["output_dim"]],
                act=model_conf["activation_function"],
                act_out=model_conf.get("act_out", None),
                batchnorm=model_conf["batchnorm"],
                act_first=model_conf.get("act_first", True),
                dropout=model_conf["dropout"],
            )
        elif model_conf["model"] == "ResMLP":
            self.model = BasicResMLP(
                [model_conf["input_dim"]] + model_conf["hidden_dim"] + [model_conf["output_dim"]],
                act=model_conf["activation_function"],
                act_out=model_conf.get("act_out", None),
                batchnorm=model_conf["batchnorm"],
                act_first=model_conf.get("act_first", True),
                dropout=model_conf["dropout"],
                repeats=model_conf.get("repeats", 2),
            )
        else:
            raise NotImplementedError("The model set in the params is not yet implemented!")

        self.loss_func = getattr(torch.nn, training_conf["loss"])()
        self.binary_acc = BinaryAccuracy().to(self.device)

        self.save_hyperparameters(ignore=["tracker", "loss_func"])

    def get_accuracy(self, y_hat, y):
        return self.binary_acc(y_hat, y)


class WeightedNNClassifier(NNClassifier):
    def __init__(
        self,
        model_conf: dict[str, Any],
        training_conf: dict[str, Any],
        tracker: Tracker | None = None,
    ) -> None:

        if "loss" in training_conf:
            logging.warning("Ignoring provided loss. Using BCEWithLogitsLoss!")

        training_conf["loss"] = "BCEWithLogitsLoss"

        if "act_out" in model_conf:
            logging.warning("Ignoring provided act_out. Using logits as output!")

        model_conf["act_out"] = None

        super().__init__(model_conf, training_conf, tracker)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.model(X)

    def get_loss(self, batch: WeightedBatchType) -> tuple[torch.Tensor, torch.Tensor]:
        X, y, w, y_lt, reports = batch
        y_hat = self(X)

        if reports["use_data"] is True and reports["use_mc"] is True:
            loss = torch.mean(w * self.loss_func(y_hat, y))
        elif reports["use_loose"] is True and reports["use_tight"] is True:
            loss = torch.mean(w * self.loss_func(y_hat, y_lt))
        else:
            raise RuntimeError("Invalid data/mc or loose/tight configuration!")

        return loss, y_hat

    def training_step(self, batch, *args) -> torch.Tensor:
        loss, _ = self.get_loss(batch)
        self.log("train_loss", loss, batch_size=batch[0].size()[0])
        return loss

    def validation_step(self, batch, *args) -> None:
        loss, y_hat = self.get_loss(batch)
        self.log("val_loss", loss, batch_size=batch[0].size()[0])

        val_acc = self.get_accuracy(y_hat, batch[1])
        self.log("val_accuracy", val_acc, batch_size=batch[0].size()[0])

    def test_step(self, batch, *args) -> None:
        loss, y_hat = self.get_loss(batch)
        self.log("test_loss", loss, batch_size=batch[0].size()[0])

        test_acc = self.get_accuracy(y_hat, batch[1])
        self.log("test_accuracy", test_acc, batch_size=batch[0].size()[0])


class DenNumClassifier(WeightedNNClassifier):
    def __init__(
        self,
        model_conf: dict[str, Any],
        training_conf: dict[str, Any],
        tracker: Tracker | None = None,
    ) -> None:
        super().__init__(model_conf, training_conf, tracker)


def nn_reweight(
    model: torch.nn.Module,
    X: torch.Tensor,
    use_sigmoid: bool = True,
    to_numpy: bool = True,
) -> torch.Tensor | np.ndarray:

    with torch.no_grad():
        f = model(X)

        if use_sigmoid:
            f = torch.sigmoid(f)

        weights = f / (1.0 - f)

    if to_numpy:
        weights = weights.cpu().numpy()
        return np.nan_to_num(weights).flatten()
    else:
        return weights


def get_num_den_weights(
    model: torch.nn.Module,
    X: torch.Tensor,
    is_data: bool = True,
    mc_label: int = 1,
    data_label: int = 0,
    **kwargs: Any,
) -> torch.Tensor | np.ndarray:

    if mc_label == 1 and data_label == 0:
        if is_data:
            w = 1.0 - nn_reweight(model, X, **kwargs)
        else:
            w = 1.0 / nn_reweight(model, X, **kwargs) - 1.0

    elif mc_label == 0 and data_label == 1:
        if is_data:
            w = 1.0 - 1.0 / nn_reweight(model, X, **kwargs)
        else:
            w = nn_reweight(model, X, **kwargs) - 1.0

    else:
        raise ValueError(f"Invalid labels: mc_label={mc_label}, data_label={data_label}")

    return w


class RatioClassifier(WeightedNNClassifier):
    def __init__(
        self,
        model_conf: dict[str, Any],
        training_conf: dict[str, Any],
        tracker: Tracker | None = None,
    ) -> None:
        super().__init__(model_conf, training_conf, tracker)
