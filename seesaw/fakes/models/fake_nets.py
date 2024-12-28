import logging
from abc import abstractmethod
from typing import Any

import torch
from f9ml.training.trackers import Tracker
from omegaconf import DictConfig
from torchmetrics.classification import BinaryAccuracy

from seesaw.fakes.hdf5_dataloader import WeightedBatchType
from seesaw.fakes.models.nn_modules import BaseLightningModule
from seesaw.fakes.models.tre import DimensionMixingWaymarkBuilder, HardSharingNetwork, WaymarkDatasetType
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

        if self.use_softabs:
            dataset_kwargs = self.dataset_conf["dataset_kwargs"]
            if dataset_kwargs["mc_label"] != 0 and dataset_kwargs["data_label"] != 1:
                raise ValueError("Softabs can only be used with mc_label=0 and data_label=1!")

    def forward(self, X: torch.Tensor, reports: dict[str, Any]) -> torch.Tensor:
        categ_column_idx, numer_column_idx = reports["categ_column_idx"], reports["numer_column_idx"]

        if categ_column_idx is not None:
            X_categ = X[:, categ_column_idx].to(torch.int64)
        else:
            X_categ = None

        if numer_column_idx is not None:
            X_numer = X[:, numer_column_idx]
            X_numer = self._norm(X_numer)
        else:
            X_numer = None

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


class DensityBridgeClassifier(BaseLightningModule):
    def __init__(
        self,
        dataset_conf: DictConfig,
        shared_model_conf: DictConfig,
        task_model_conf: DictConfig,
        training_conf: DictConfig,
        tracker: Tracker | None = None,
    ) -> None:
        super().__init__(dataset_conf, {}, training_conf, tracker)  # type: ignore
        self.shared_model_conf = shared_model_conf
        self.task_model_conf = task_model_conf

        n_tasks = dataset_conf["n_tasks"]
        self.waymark_builder = DimensionMixingWaymarkBuilder(n_tasks)
        self.n_tasks = n_tasks

        self.model = HardSharingNetwork(shared_model_conf, task_model_conf, n_tasks=self.n_tasks)

        self.loss_func = torch.nn.BCEWithLogitsLoss(reduction="none")

        self.save_hyperparameters(ignore=["tracker", "loss_func"])

    def forward(self, batch: WeightedBatchType | torch.Tensor) -> list[torch.Tensor] | WaymarkDatasetType:
        X_waymarks: list[torch.Tensor] | torch.Tensor

        if type(batch) is torch.Tensor:
            X_waymarks = batch
        else:
            X, y, w, _, _ = batch
            waymark_dataset = self.waymark_builder.from_weighted_batch(X, y, w)
            X_waymarks, y_waymarks, w_waymarks = waymark_dataset

        model_preds = []
        for task_idx in range(self.n_tasks):
            if type(batch) is torch.Tensor:
                X = self._norm(X_waymarks)  # type: ignore
                model_pred = self.model(X, task_idx)
            else:
                X = X_waymarks[task_idx]
                X = self._norm(X)
                model_pred = self.model(X, task_idx)

            model_preds.append(model_pred)

        if type(batch) is torch.Tensor:
            return model_preds
        else:
            return model_preds, y_waymarks, w_waymarks

    def get_loss(self, batch: WeightedBatchType):
        model_preds, y_waymarks, w_waymarks = self(batch)

        task_loss = torch.empty((self.n_tasks), dtype=torch.float32, device=self.device)
        for idx in range(self.n_tasks):
            model_pred, y, w = model_preds[idx].flatten(), y_waymarks[idx], w_waymarks[idx]

            logistic_loss = self.loss_func(model_pred, y)
            weighted_loss = torch.mean(w * logistic_loss)

            task_loss[idx] = weighted_loss

        task_loss = torch.mean(task_loss)

        return task_loss

    def training_step(self, batch: WeightedBatchType, *args: Any) -> torch.Tensor:
        loss = self.get_loss(batch)
        self.log("train_loss", loss, batch_size=batch[0][0].size()[0])
        return loss

    def validation_step(self, batch: WeightedBatchType, *args: Any) -> None:
        loss = self.get_loss(batch)
        self.log("val_loss", loss, batch_size=batch[0][0].size()[0])

        if self.tracker:
            self.tracker.compute(batch, stage="val")

    def on_validation_epoch_end(self) -> None:
        if self.tracker:
            self.tracker.plot(stage="val")

    def test_step(self, batch: WeightedBatchType, *args: Any) -> None:
        loss = self.get_loss(batch)
        self.log("test_loss", loss, batch_size=batch[0][0].size()[0])

        if self.tracker:
            self.tracker.compute(batch, stage="test")

    def on_test_epoch_end(self) -> None:
        if self.tracker:
            self.tracker.plot(stage="test")
