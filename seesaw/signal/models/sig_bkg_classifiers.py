import logging

import torch
from omegaconf import DictConfig
from torchmetrics.classification import BinaryAccuracy

from seesaw.models.loss import select_nn_loss
from seesaw.models.nn_modules import BaseLightningModule
from seesaw.models.tracker import Tracker
from seesaw.models.utils import build_events_network
from seesaw.types import WeightedBatchType


class SigBkgNNClassifier(BaseLightningModule):
    def __init__(
        self,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        run_name: str | None = None,
        tracker: Tracker | None = None,
    ) -> None:
        super().__init__(dataset_conf, model_conf.training_config, tracker)

        self.model_conf = model_conf
        self.model, self.model_name = build_events_network(dataset_conf, model_conf, run_name=run_name)

        if type(model_conf.training_config.loss) is str:
            loss_name = model_conf.training_config.loss
            loss_params = {}
        else:
            loss_name = model_conf.training_config.loss.loss_name
            loss_params = dict(model_conf.training_config.loss.get("loss_params", {}))

        logging.info(f"Using {loss_name} loss function with parameters: {loss_params}.")
        self.loss_func = select_nn_loss(loss_name, **loss_params)

        self.binary_acc = BinaryAccuracy()

        self.save_hyperparameters(ignore=["tracker", "loss_func", "binary_acc", "model"])

    def forward(self, X: torch.Tensor, use_sigmoid: bool = True) -> torch.Tensor:
        if not self.training and use_sigmoid:
            return torch.sigmoid(self.model(X))
        else:
            return self.model(X)

    def get_loss(self, batch: WeightedBatchType) -> tuple[torch.Tensor, torch.Tensor]:
        X, y, w, _, reports = batch

        y_hat = self(X).flatten()

        loss = self.loss_func(y_hat, y)

        if reports["use_mc_weights"]:
            loss = torch.abs(w) * loss

        if reports["use_class_weights"]:
            n_bkg, n_sig = reports["n_bkg"], reports["n_sig"]

            if reports["sig_label"] == 1:
                class_weight = n_sig / (n_bkg + n_sig)
            else:
                class_weight = n_bkg / (n_bkg + n_sig)

            pos_weight, neg_weight = 1 / class_weight, 1 / (1 - class_weight)

            pos_loss, neg_loss = loss[y == 1.0], loss[y == 0.0]
            pos_loss, neg_loss = pos_weight * pos_loss, neg_weight * neg_loss
            loss = torch.cat([pos_loss, neg_loss])

        loss = torch.mean(loss)

        return loss, y_hat

    def get_accuracy(self, y_hat: torch.Tensor, batch: WeightedBatchType) -> torch.Tensor:
        return self.binary_acc(y_hat, batch[1])

    def on_validation_epoch_end(self):
        if self.tracker:
            self.tracker.plot(stage="val")
            self.log("val_auroc", self.tracker.auroc)
            self.log("val_auprc", self.tracker.auprc)
