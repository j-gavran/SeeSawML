import logging
import os
from typing import Any

import torch
from f9columnar.hdf5_dataloader import FullWeightedBatchType, WeightedBatchType
from f9columnar.utils.helpers import load_pickle
from omegaconf import DictConfig
from torchmetrics.classification import BinaryAccuracy, MulticlassAccuracy

from seesawml.models.disco import distance_corr
from seesawml.models.losses import select_nn_loss
from seesawml.models.nn_modules import BaseEventsLightningModule, BaseFullLightningModule
from seesawml.models.tracker import Tracker
from seesawml.models.utils import build_network
from seesawml.utils.batches import JaggedPaddedInputs, JaggedVarlenInputs
from seesawml.utils.helpers import get_hash_key


class BaseSigBkgNNClassifier:
    def __init__(self, dataset_conf: DictConfig, model_conf: DictConfig, run_name: str | None = None) -> None:
        self.dataset_conf = dataset_conf
        self.model_conf = model_conf

        self.use_class_weights = dataset_conf.get("use_class_weights", False)
        self.use_mc_weights = dataset_conf.get("use_mc_weights", False)

        self.model, self.model_name, self.selection, self.events_only = build_network(
            dataset_conf, model_conf, run_name=run_name
        )

        if type(model_conf.training_config.loss) is str:
            loss_name = model_conf.training_config.loss
            loss_params = {}
        else:
            loss_name = model_conf.training_config.loss.loss_name
            loss_params = dict(model_conf.training_config.loss.get("loss_params", {}))

        self.loss_func = select_nn_loss(loss_name, **loss_params)

        classes = dataset_conf.get("classes", None)
        if classes is not None:
            self.num_classes = len(classes)
        else:
            self.num_classes = 2

        self.binary_acc: BinaryAccuracy | None = None
        self.multi_acc: MulticlassAccuracy | None = None

        if self.num_classes == 2:
            self.binary_acc = BinaryAccuracy()
        else:
            self.multi_acc = MulticlassAccuracy(num_classes=self.num_classes)

        classes = dataset_conf.get("classes", None)
        if classes is not None:
            self.is_multiclass = True if len(classes) > 2 else False
        else:
            self.is_multiclass = False

        self.class_weights: dict[str, dict[int, float]] = {}
        self._setup_weights()

        self._setup_disco()

    def _setup_weights(self) -> None:
        if not self.use_class_weights:
            return None

        classes = self.dataset_conf.get("classes", None)
        if classes is None:
            raise ValueError("No classes defined in the dataset configuration for class weights.")

        weights_file_name = get_hash_key(self.dataset_conf, to_hash=True)
        class_weights_dir = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "class_weights")

        logging.info("Loading class weights.")
        try:
            self.class_weights = load_pickle(os.path.join(class_weights_dir, f"{weights_file_name}.p"))
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Class weights file not found in {class_weights_dir}. Please run calculate_class_weights first."
            )

    def _setup_disco(self) -> None:
        disco_config = self.model_conf.training_config.get("disco", None)

        if disco_config is None:
            self.use_disco = False
            return None

        used_columns = self.selection["events"].offset_used_columns
        disco_variables = disco_config["variables"]

        disco_idx = []
        for v in disco_variables:
            disco_idx.append(used_columns.index(v))

        if len(disco_idx) != len(disco_variables):
            raise ValueError(f"Disco variables {disco_variables} not found in used columns {used_columns}. ")

        self.disco_idx = torch.tensor(disco_idx, dtype=torch.long)
        self.disco_lambda = disco_config["lambda"]
        self.disco_power = disco_config.get("power", 1.0)
        self.disco_weighted = disco_config.get("weighted", False)

        logging.info(f"Decorrelating variables: {disco_config['variables']} using disco.")

        if self.is_multiclass:
            self.disco_multiclass_reduction = disco_config.get("multiclass_reduction", "logits")
            logging.info(f"Using multiclass disco reduction method: {self.disco_multiclass_reduction}.")
            if self.disco_weighted:
                self.disco_weighted = False
                logging.warning("Setting disco_weighted to False for multiclass disco!")

        self.dcorr = 0.0
        self.use_disco = True

    def _get_dcorr(
        self,
        X: torch.Tensor,
        y_hat: torch.Tensor,
        y: torch.Tensor,
        reports: dict[str, Any],
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        signal_idx = reports["class_labels"]["signal"]

        y_bkg_idx = torch.where(y != signal_idx)[0]
        X, y_hat = X[y_bkg_idx], y_hat[y_bkg_idx]

        if weights is not None:
            weights = weights[y_bkg_idx]

        disco_vars = X[:, self.disco_idx]

        dcorrs = []

        if not self.is_multiclass:
            for i in range(len(self.disco_idx)):
                target_var = disco_vars[:, i].squeeze()
                dcorrs.append(distance_corr(target_var, y_hat, self.disco_power, weights))

            dcorr = torch.stack(dcorrs).sum()

            return dcorr

        elif self.disco_multiclass_reduction == "entropy":
            probs = torch.softmax(y_hat, dim=1)
            entropy = -torch.sum(probs * torch.log(probs + 1e-6), dim=1)

            for i in range(disco_vars.shape[1]):
                target_var = disco_vars[:, i].squeeze()
                dcorrs.append(distance_corr(target_var, entropy, self.disco_power, weights))

            dcorr = torch.stack(dcorrs).sum()

            return dcorr

        elif self.disco_multiclass_reduction == "logits":
            for i in range(disco_vars.shape[1]):
                target_var = disco_vars[:, i].squeeze()

                logit_dcorrs = []
                for c in range(y_hat.shape[1]):
                    dcorr = distance_corr(target_var, y_hat[:, c], self.disco_power, weights)
                    logit_dcorrs.append(dcorr)

                logit_dcorr = torch.stack(logit_dcorrs).sum()
                dcorrs.append(logit_dcorr)

            dcorr = torch.stack(dcorrs).sum()

            return dcorr

        else:
            raise ValueError(f"Invalid disco multiclass reduction method: {self.disco_multiclass_reduction}. ")

    def get_classifier_loss(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        w: torch.Tensor,
        y_hat: torch.Tensor,
        reports: dict[str, Any],
        stage: str | None = None,
    ) -> torch.Tensor:
        if not self.is_multiclass:
            y, y_hat = y.to(X.dtype), y_hat.squeeze(1)

        loss = self.loss_func(y_hat, y)

        if self.use_mc_weights:
            loss = w * loss

        if self.use_class_weights:
            class_weights = torch.zeros_like(y, dtype=X.dtype)

            if stage is None:
                raise RuntimeError("Stage must be provided when using class weights!")

            for class_label, class_weight in self.class_weights[stage].items():
                class_weights[y == class_label] = class_weight

            loss = class_weights * loss

        if self.use_disco:
            disco_weights = torch.ones_like(w, dtype=X.dtype)

            if self.disco_weighted and self.use_mc_weights:
                disco_weights = disco_weights * w

            if self.disco_weighted and self.use_class_weights:
                disco_weights = disco_weights * class_weights

            dcorr = self.disco_lambda * self._get_dcorr(X, y_hat, y, reports, weights=disco_weights)
            loss = torch.mean(loss) + dcorr
            self.dcorr = dcorr.item()
        else:
            loss = torch.mean(loss)

        return loss

    def on_validation_epoch_end(self):
        super().on_validation_epoch_end()
        self._log_rel_gen_gap()

    def _log_rel_gen_gap(self) -> None:
        """Log the relative generalization gap `(val_loss - train_loss) / train_loss`.

        Useful as a one-number diagnostic: flat ~= healthy, monotonically rising -> overfitting onset.
        Interpretation is intuitive: 0.0 = val tracks train, 0.1 = val is 10% worse,
        negative = val beats train (usually regularization/dropout effect).

        """
        metrics = self.trainer.callback_metrics  # type: ignore[attr-defined]
        train_loss = metrics.get("train_loss")
        val_loss = metrics.get("val_loss")

        if train_loss is None or val_loss is None:
            return None

        train_val = float(train_loss)
        if train_val == 0.0:
            return None

        rel_gen_gap = (float(val_loss) - train_val) / train_val
        self.log("relative_generalization_gap", rel_gen_gap, prog_bar=False)  # type: ignore[attr-defined]


class SigBkgEventsNNClassifier(BaseSigBkgNNClassifier, BaseEventsLightningModule):
    def __init__(
        self,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        tracker: Tracker | None = None,
        run_name: str | None = None,
    ) -> None:
        BaseEventsLightningModule.__init__(
            self,
            dataset_conf,
            model_conf,
            run_name=run_name,
            tracker=tracker,
        )
        BaseSigBkgNNClassifier.__init__(
            self,
            dataset_conf,
            model_conf,
            run_name=run_name,
        )

        if self.use_class_weights and self.tracker is not None:
            self.tracker.add_class_weights(self.class_weights)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.model(X)

    def get_loss(self, batch: WeightedBatchType, stage: str | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        X, y, w, _, reports = self.batch_handler.unpack(batch)

        y_hat = self(X)

        loss = self.get_classifier_loss(X, y, w, y_hat, reports, stage)  # type: ignore[arg-type]

        if self.use_disco:
            if stage == "val":
                self.log_val_metric("val_dcorr", self.dcorr, batch_size=self.get_batch_size(batch))
            else:
                self.log(f"{stage}_dcorr", self.dcorr, batch_size=self.get_batch_size(batch))

        return loss, y_hat

    def get_accuracy(self, y_hat: torch.Tensor, batch: WeightedBatchType) -> torch.Tensor:
        _, y, _, _, _ = self.batch_handler.unpack(batch)

        if self.binary_acc is not None:
            return self.binary_acc(y_hat.squeeze(1), y)
        elif self.multi_acc is not None:
            return self.multi_acc(y_hat, y)
        else:
            raise RuntimeError("No accuracy metric defined for this model!")


class SigBkgFullNNClassifier(BaseSigBkgNNClassifier, BaseFullLightningModule):
    def __init__(
        self,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        tracker: Tracker | None = None,
        run_name: str | None = None,
    ) -> None:
        BaseFullLightningModule.__init__(
            self,
            dataset_conf,
            model_conf,
            run_name=run_name,
            tracker=tracker,
        )
        BaseSigBkgNNClassifier.__init__(
            self,
            dataset_conf,
            model_conf,
            run_name=run_name,
        )

        if self.use_class_weights and self.tracker is not None:
            self.tracker.add_class_weights(self.class_weights)

    def forward(
        self,
        X_events: torch.Tensor,
        Xs: list[torch.Tensor],
        valid: list[torch.Tensor],
        culens: torch.Tensor | None = None,
        culens_perm: torch.Tensor | None = None,
        max_len: int | None = None,
    ) -> torch.Tensor:
        return self.model(
            X_events,
            Xs,
            valid=valid,
            culens=culens,
            culens_perm=culens_perm,
            max_len=max_len,
        )

    def prepare_padded_inputs(self, batch: FullWeightedBatchType) -> JaggedPaddedInputs:
        return self.batch_handler.prepare_padded_inputs(batch)

    def prepare_varlen_inputs(self, batch: FullWeightedBatchType) -> JaggedVarlenInputs:
        return self.batch_handler.prepare_varlen_inputs(batch)

    def get_loss(
        self, batch: FullWeightedBatchType, stage: str | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, reports = batch

        events = self.batch_handler.unpack(batch, "events")
        if events.y is None or events.w is None:
            raise RuntimeError("'events' dataset must provide y and w for loss computation!")

        if reports["is_varlen"]:
            varlen = self.prepare_varlen_inputs(batch)
            y_hat = self(
                varlen.X_events,
                varlen.Xs,
                valid=varlen.valid,
                culens=varlen.culens,
                culens_perm=varlen.culens_perm,
                max_len=varlen.max_len,
            )
            X_events = varlen.X_events
        else:
            padded = self.prepare_padded_inputs(batch)
            y_hat = self(
                padded.X_events,
                padded.Xs,
                valid=padded.valid,
            )
            X_events = padded.X_events

        loss = self.get_classifier_loss(X_events, events.y, events.w, y_hat, events.reports, stage)

        if self.use_disco:
            if stage == "val":
                self.log_val_metric("val_dcorr", self.dcorr, batch_size=self.get_batch_size(batch))
            else:
                self.log(f"{stage}_dcorr", self.dcorr, batch_size=self.get_batch_size(batch))

        return loss, y_hat

    def get_accuracy(self, y_hat: torch.Tensor, batch: FullWeightedBatchType) -> torch.Tensor:
        events = self.batch_handler.unpack(batch, "events")
        if events.y is None:
            raise RuntimeError("'events' dataset must provide y for accuracy computation!")

        if self.binary_acc is not None:
            return self.binary_acc(y_hat.squeeze(1), events.y)
        elif self.multi_acc is not None:
            return self.multi_acc(y_hat, events.y)
        else:
            raise RuntimeError("No accuracy metric defined for this model!")
