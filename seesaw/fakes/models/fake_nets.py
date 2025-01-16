import logging
from abc import abstractmethod
from typing import Any

import torch
from omegaconf import DictConfig
from torchmetrics.classification import BinaryAccuracy

from seesaw.fakes.hdf5_dataloader import WeightedBatchType
from seesaw.fakes.models.loss import DensityRatio, DensityRatioLoss
from seesaw.fakes.models.nn_modules import WeightedBatchLightningModule
from seesaw.fakes.models.utils import build_network
from seesaw.fakes.trackers import Tracker
from seesaw.fakes.utils import get_num_den_weights, softabs


class WeightedNNClassifier(WeightedBatchLightningModule):
    def __init__(
        self,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        training_conf: DictConfig,
        tracker: Tracker | None = None,
        flow: torch.nn.Module | None = None,
    ) -> None:
        super().__init__(dataset_conf, model_conf, training_conf, tracker)

        if "act_out" in self.model_conf:
            logging.warning("Ignoring provided act_out. Using logits as output!")

        super().__init__(dataset_conf, model_conf, training_conf, tracker)

        self.model, self.model_name = build_network(dataset_conf, model_conf)

        self.flow: torch.nn.Module | None

        if flow is not None:
            logging.info("Using flow latent space!")
            self.flow = flow.eval()
        else:
            self.flow = flow

        self.binary_acc = BinaryAccuracy().to(self.device)

        self.use_softabs = self.dataset_conf.get("use_softabs", False)

        if self.use_softabs:
            dataset_kwargs = self.dataset_conf["dataset_kwargs"]
            if dataset_kwargs["mc_label"] != 0 and dataset_kwargs["data_label"] != 1:
                raise ValueError("Softabs can only be used with mc_label=0 and data_label=1!")
            else:
                logging.info("Using softabs!")

    @abstractmethod
    def get_accuracy(self, y_hat: torch.Tensor, batch: WeightedBatchType) -> torch.Tensor:
        pass

    def get_X(self, X: torch.Tensor, reports: dict[str, Any]) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self.flow is not None:
            X_numer, X_categ = super().get_X(X, reports)
            return self.flow.inverse(X_numer), X_categ
        else:
            return super().get_X(X, reports)

    def forward(self, X: torch.Tensor, reports: dict[str, Any]) -> torch.Tensor:
        X_numer, X_categ = self.get_X(X, reports)

        if self.model_name == "FTTransformer":
            model_pred = self.model(X_categ, X_numer)
        else:
            model_pred = self.model(X_numer)

        if self.use_softabs:
            model_pred = softabs(model_pred)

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
        self._setup_norm()

        class_weight = self._get_class_weight()
        self.loss_func = DensityRatioLoss(self.training_conf["loss"], class_weight=class_weight)

        self.save_hyperparameters(ignore=["tracker", "loss_func", "model", "flow"])

    def _get_class_weight(self):
        # only implemented for toy data and num/den
        if self.balance_classes:
            logging.info("Balancing classes!")

            if self.tracker.num_den == "num":  # type: ignore
                if self.dataset_conf["dataset_kwargs"]["data_label"] == 1:
                    class_weight = self.class_weights["sub_data_tight"]
                else:
                    class_weight = self.class_weights["sub_mc_tight"]
            else:
                if self.dataset_conf["dataset_kwargs"]["data_label"] == 1:
                    class_weight = self.class_weights["sub_data_loose"]
                else:
                    class_weight = self.class_weights["sub_mc_loose"]
        else:
            class_weight = None

        return class_weight

    def get_accuracy(self, y_hat: torch.Tensor, batch: WeightedBatchType) -> torch.Tensor:
        return self.binary_acc(y_hat, batch[1])

    def get_loss(self, batch: WeightedBatchType) -> tuple[torch.Tensor, torch.Tensor]:
        X, y, w, _, reports = batch

        if reports["use_data"] is False or reports["use_mc"] is False:
            raise RuntimeError("Invalid data/mc configuration!")

        y_hat = self(X, reports).flatten()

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
        num_model: torch.nn.Module,
        den_model: torch.nn.Module,
        tracker: Tracker | None = None,
        flow: torch.nn.Module | None = None,
    ) -> None:
        super().__init__(dataset_conf, model_conf, training_conf, tracker, flow)
        self._setup_norm()

        self.num_model = num_model.eval()
        self.den_model = den_model.eval()

        self.loss_func = DensityRatioLoss(self.training_conf["loss"], class_weight=None)
        self.density_ratio = DensityRatio(self.training_conf["loss"])

        self.save_hyperparameters(ignore=["tracker", "loss_func", "density_ratio", "model"])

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
            reports=reports,
            is_data=is_data,
            density_ratio=self.density_ratio,
        )
        loose_reweighted = loose_reweighted.flatten()
        loose_w = loose_reweighted * w[loose_mask]

        w[loose_idx] = loose_w

        y_hat = self(X, reports).flatten()

        loss = self.loss_func(y_hat, y_lt, w)

        return loss, y_hat
