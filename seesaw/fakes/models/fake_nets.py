import logging
from abc import abstractmethod
from typing import Any, Iterator

import torch
from f9ml.training.trackers import Tracker
from omegaconf import DictConfig
from torchmetrics.classification import BinaryAccuracy

from seesaw.fakes.hdf5_dataloader import WeightedBatchType
from seesaw.fakes.models.nn_modules import BaseLightningModule
from seesaw.fakes.models.utils import build_network
from seesaw.fakes.utils import get_num_den_weights, softabs


class NNClassifier(BaseLightningModule):
    def __init__(
        self,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        training_conf: DictConfig,
        tracker: Tracker | None = None,
    ) -> None:
        super().__init__(dataset_conf, model_conf, training_conf, tracker)
        self.model, self.model_name = build_network(dataset_conf, model_conf)

        self.loss_func = torch.nn.BCEWithLogitsLoss(reduction="none")
        self.binary_acc = BinaryAccuracy().to(self.device)

        self.save_hyperparameters(ignore=["tracker", "loss_func"])

    @abstractmethod
    def get_accuracy(self, y_hat, batch) -> torch.Tensor:
        pass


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

        self.use_softabs = self.dataset_conf.get("use_softabs", False)

        if self.use_softabs:
            dataset_kwargs = self.dataset_conf["dataset_kwargs"]
            if dataset_kwargs["mc_label"] != 0 and dataset_kwargs["data_label"] != 1:
                raise ValueError("Softabs can only be used with mc_label=0 and data_label=1!")

    def forward(self, X: torch.Tensor, reports: dict[str, Any]) -> torch.Tensor:
        categ_column_idx = reports.get("categ_column_idx", None)
        numer_column_idx = reports.get("numer_column_idx", None)

        if categ_column_idx is not None:
            X_categ = X[:, categ_column_idx].to(torch.int64)
        else:
            X_categ = None

        if numer_column_idx is not None:
            X_numer = X[:, numer_column_idx]
            X_numer = self._norm(X_numer)
        else:
            X_numer = None

        if X_numer is None and X_categ is None:
            X_numer = self._norm(X)

        if self.model_name == "FTTransformer":
            model_pred = self.model(X_categ, X_numer)
        else:
            model_pred = self.model(X_numer)

        if self.use_softabs:
            model_pred = softabs(model_pred)

        return model_pred

    @abstractmethod
    def get_loss(self, batch: WeightedBatchType) -> tuple[torch.Tensor, torch.Tensor]:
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

        loss, _ = self.get_loss(cat_batch)
        self.log("train_loss", loss, batch_size=cat_batch[0].size()[0])
        return loss

    def validation_step(self, batch: WeightedBatchType, *args: Any) -> None:
        loss, y_hat = self.get_loss(batch)
        self.log("val_loss", loss, batch_size=batch[0].size()[0])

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
    ) -> None:
        super().__init__(dataset_conf, model_conf, training_conf, tracker)

    def get_accuracy(self, y_hat: torch.Tensor, batch: WeightedBatchType) -> torch.Tensor:
        return self.binary_acc(y_hat, batch[1])

    def get_loss(self, batch: WeightedBatchType) -> tuple[torch.Tensor, torch.Tensor]:
        X, y, w, _, reports = batch

        if reports["use_data"] is False or reports["use_mc"] is False:
            raise RuntimeError("Invalid data/mc configuration!")

        y_hat = self(X, reports).flatten()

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

        self.use_exp = self.dataset_conf.get("use_exp_reweighting", False)
        self.save_hyperparameters(ignore=["tracker", "loss_func", "num_model", "den_model"])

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
            use_exp=self.use_exp,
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
            use_exp=self.use_exp,
        )
        loose_reweighted = loose_reweighted.flatten()
        loose_w = loose_reweighted * w[loose_mask]

        w[loose_idx] = loose_w

        y_hat = self(X, reports).flatten()

        loss = torch.mean(w * self.loss_func(y_hat, y_lt))

        return loss, y_hat
