import logging
from abc import ABC, abstractmethod
from typing import Any, Callable

import lightning as L
import torch
from f9ml.nn.mlp import BasicMLP, BasicResMLP
from f9ml.training.trackers import Tracker
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from torchmetrics.classification import BinaryAccuracy

from seesaw.fakes.hdf5_dataloader import WeightedBatchType
from seesaw.fakes.utils import combine_sample_mean, combine_sample_variance, get_num_den_weights


class FeatureLayerNorm(torch.nn.Module):
    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.elementwise_affine = elementwise_affine

        if self.elementwise_affine:
            self.weight = torch.nn.Parameter(torch.empty(num_features))
            if bias:
                self.bias = torch.nn.Parameter(torch.empty(num_features))
            else:
                self.register_parameter("bias", None)
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.elementwise_affine:
            torch.nn.init.ones_(self.weight)
            if self.bias is not None:
                torch.nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 0 or x.shape[0] == 1:
            return x

        mu, std = torch.mean(x, dim=0), torch.std(x, dim=0)

        y = (x - mu) / (std + self.eps)

        if self.weight is not None:
            y = y * self.weight

        if self.bias is not None:
            y = y + self.bias

        return y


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
            lr=self.training_conf["lr"],
            weight_decay=self.training_conf["weight_decay"],
        )

        if "scheduler" in self.training_conf:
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
        if "scheduler" in self.training_conf:
            reduce_lr_on_epoch = self.training_conf["scheduler"].get("reduce_lr_on_epoch", None)
            if reduce_lr_on_epoch is not None:
                self.lr_schedulers().base_lrs = [self.lr_schedulers().base_lrs[0] * reduce_lr_on_epoch]  # type: ignore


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
                [model_conf["input_dim"]] + model_conf["hidden_dim"] + [1],
                act=model_conf["act"],
                act_out=None,
                batchnorm=model_conf.get("batchnorm", False),
                act_first=model_conf.get("act_first", True),
                dropout=model_conf.get("dropout", None),
            )
        elif model_conf["model"] == "ResMLP":
            self.model = BasicResMLP(
                [model_conf["input_dim"]] + model_conf["hidden_dim"] + [1],
                act=model_conf["act"],
                act_out=None,
                batchnorm=model_conf["batchnorm"],
                act_first=model_conf.get("act_first", True),
                dropout=model_conf.get("dropout", None),
                repeats=model_conf.get("repeats", 2),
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
        model_conf: dict[str, Any],
        training_conf: dict[str, Any],
        tracker: Tracker | None = None,
    ) -> None:

        if "loss" in training_conf:
            logging.warning("Ignoring provided loss. Using BCEWithLogitsLoss!")

        if "act_out" in model_conf:
            logging.warning("Ignoring provided act_out. Using logits as output!")

        super().__init__(model_conf, training_conf, tracker)
        self.feat_layer_norm: FeatureLayerNorm | None

        self.mu, self.std = torch.empty(self.model_conf["input_dim"]), torch.empty(self.model_conf["input_dim"])
        # self.total_N = 0

        self.mus: list[torch.Tensor] | None
        self.vars: list[torch.Tensor] | None
        self.ns: list[int] | None

        if self.training_conf.get("epoch_norm", False):
            self.mus, self.vars, self.ns = [], [], []
            self.epoch_norm = True
        else:
            self.mus, self.vars, self.ns = None, None, None
            self.epoch_norm = False

        if training_conf.get("start_with_layer_norm", False):
            self.feat_layer_norm = FeatureLayerNorm(model_conf["input_dim"])
        else:
            self.feat_layer_norm = None

        if self.epoch_norm and self.feat_layer_norm is not None:
            raise ValueError("Both epoch and layer normalization are enabled!")

    def _normalize_inputs(self, X):
        if self.current_epoch != 0 or self.training is False:
            if self.mus is not None:
                self.mus, self.vars, self.ns = None, None, None

            return (X - self.mu) / self.std

        self.mus.append(torch.mean(X, dim=0))
        self.vars.append(torch.var(X, dim=0, correction=0))
        self.ns.append(X.shape[0])

        self.mu = combine_sample_mean(self.mus, self.ns, is_numpy=False)
        self.std = torch.sqrt(combine_sample_variance(self.vars, self.mus, self.ns, is_numpy=False))

        return (X - self.mu) / self.std

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        if self.epoch_norm:
            X = self._normalize_inputs(X)

        if self.feat_layer_norm is not None:
            X = self.feat_layer_norm(X)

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
        model_conf: dict[str, Any],
        training_conf: dict[str, Any],
        tracker: Tracker | None = None,
    ) -> None:
        super().__init__(model_conf, training_conf, tracker)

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
        model_conf: dict[str, Any],
        training_conf: dict[str, Any],
        num_model: torch.nn.Module,
        den_model: torch.nn.Module,
        tracker: Tracker | None = None,
    ) -> None:
        super().__init__(model_conf, training_conf, tracker)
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
