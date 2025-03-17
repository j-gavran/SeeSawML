import logging
from abc import abstractmethod
from typing import Any

import torch
from omegaconf import DictConfig
from torchmetrics.classification import BinaryAccuracy

from seesaw.fakes.dataset.hdf5_dataloader import WeightedBatchType
from seesaw.fakes.models.loss import DensityRatio, DensityRatioLoss
from seesaw.fakes.models.nn_modules import WeightedBatchLightningModule
from seesaw.fakes.training.trackers import Tracker
from seesaw.fakes.utils import get_num_den_weights
from seesaw.models.utils import build_network


class WeightedNNClassifier(WeightedBatchLightningModule):
    def __init__(
        self,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        training_conf: DictConfig,
        tracker: Tracker | None = None,
        flow: torch.nn.Module | None = None,
    ) -> None:
        super().__init__(dataset_conf, training_conf, tracker)

        self.model_conf = model_conf
        self.model, self.model_name = build_network(dataset_conf, model_conf)

        self.flow: torch.nn.Module | None

        if flow is not None:
            logging.info("Using flow latent space!")
            self.flow = flow.eval()
        else:
            self.flow = flow

        self.binary_acc = BinaryAccuracy().to(self.device)

    @abstractmethod
    def get_accuracy(self, y_hat: torch.Tensor, batch: WeightedBatchType) -> torch.Tensor:
        pass

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        if self.flow is not None:
            categ_idx, numer_idx = self.model._categ_idx, self.model._numer_idx
            X_categ, X_numer = X[:, categ_idx], X[:, numer_idx]

            X_flow = self.flow(X_numer)
            X = torch.cat([X_categ, X_flow], dim=1)

        model_pred = self.model(X)
        return model_pred

    def validation_step(self, batch: WeightedBatchType, *args: Any) -> None:
        loss, y_hat = self.get_loss(batch)
        self.log("val_loss", loss, batch_size=batch[0].size()[0])

        if y_hat is not None:
            val_acc = self.get_accuracy(y_hat, batch)
            self.log("val_accuracy", val_acc, batch_size=batch[0].size()[0])

        if self.tracker:
            self.tracker.compute(batch, stage="val")

    def on_validation_epoch_end(self) -> None:
        if self.tracker:
            self.tracker.plot(stage="val")

    def test_step(self, batch: WeightedBatchType, *args: Any) -> None:
        loss, y_hat = self.get_loss(batch)
        self.log("test_loss", loss, batch_size=batch[0].size()[0])

        if y_hat is not None:
            test_acc = self.get_accuracy(y_hat, batch)
            self.log("test_accuracy", test_acc, batch_size=batch[0].size()[0])

        if self.tracker:
            self.tracker.compute(batch, stage="test")

    def on_test_epoch_end(self) -> None:
        if self.tracker:
            self.tracker.plot(stage="test")


class NumDenClassifier(WeightedNNClassifier):
    def __init__(
        self,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        training_conf: DictConfig,
        tracker: Tracker | None = None,
        flow: torch.nn.Module | None = None,
    ) -> None:
        super().__init__(dataset_conf, model_conf, training_conf, tracker, flow)

        self.loss_func = DensityRatioLoss(self.training_conf["loss"], class_weight=None)

        self.save_hyperparameters(ignore=["tracker", "loss_func", "model", "flow"])

    def get_accuracy(self, y_hat: torch.Tensor, batch: WeightedBatchType) -> torch.Tensor:
        return self.binary_acc(y_hat, batch[1])

    def get_loss(self, batch: WeightedBatchType) -> tuple[torch.Tensor, torch.Tensor]:
        X, y, w, _, reports = batch

        if reports["use_data"] is False or reports["use_mc"] is False:
            raise RuntimeError("Invalid data/mc configuration!")

        y_hat = self(X).flatten()

        loss = self.loss_func(y_hat, y, w)

        return loss, y_hat

    def on_validation_epoch_end(self) -> None:
        if self.tracker:
            self.tracker.plot(stage="val")

            chi2_data, chi2_mc = self.tracker.get_pt_binned_chi2()  # type: ignore
            self.log("val_chi2_data", chi2_data)
            self.log("val_chi2_mc", chi2_mc)
            self.log("val_chi2", chi2_data + chi2_mc)


class RatioClassifier(WeightedNNClassifier):
    def __init__(
        self,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        training_conf: DictConfig,
        num_model: torch.nn.Module | None = None,
        den_model: torch.nn.Module | None = None,
        tracker: Tracker | None = None,
        flow: torch.nn.Module | None = None,
    ) -> None:
        super().__init__(dataset_conf, model_conf, training_conf, tracker, flow)

        if num_model is not None:
            self.num_model = num_model.eval()

        if den_model is not None:
            self.den_model = den_model.eval()

        self.loss_func = DensityRatioLoss(self.training_conf["loss"], class_weight=None)
        self.density_ratio = DensityRatio(self.training_conf["loss"])

        self.save_hyperparameters(
            ignore=["tracker", "loss_func", "density_ratio", "model", "num_model", "den_model", "flow"]
        )

    def state_dict(self) -> dict[str, Any]:  # type: ignore
        return {k: v for k, v in super().state_dict().items() if k.startswith("model.") or k.startswith("flow.")}

    def get_accuracy(self, y_hat: torch.Tensor, batch: WeightedBatchType) -> torch.Tensor:
        return self.binary_acc(y_hat, batch[3])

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
            reports=reports,
            is_data=is_data,
            density_ratio=self.density_ratio,
        )
        tight_reweighted = tight_reweighted.flatten()  # type: ignore
        tight_w = tight_reweighted * w[tight_mask]

        w[tight_idx] = tight_w

        # loose -> denominator
        loose_mask = y_lt == 0.0
        loose_idx = torch.argwhere(loose_mask).flatten()

        loose = X[loose_mask]
        loose_reweighted = get_num_den_weights(
            self.den_model,
            loose,
            reports=reports,
            is_data=is_data,
            density_ratio=self.density_ratio,
        )
        loose_reweighted = loose_reweighted.flatten()  # type: ignore
        loose_w = loose_reweighted * w[loose_mask]

        w[loose_idx] = loose_w

        y_hat = self(X).flatten()

        loss = self.loss_func(y_hat, y_lt, w)

        return loss, y_hat
