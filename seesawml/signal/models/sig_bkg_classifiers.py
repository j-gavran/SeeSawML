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
        disco_variables = list(disco_config["variables"])

        missing = [v for v in disco_variables if v not in used_columns]
        if missing:
            raise ValueError(f"Disco variables {missing} not found in used columns {used_columns}.")

        # Column names — disco reads them directly from the per-event-column
        # dict emitted by the new dataloader, so no positional indices.
        self.disco_variables = disco_variables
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
        events: dict[str, torch.Tensor],
        y_hat: torch.Tensor,
        y: torch.Tensor,
        reports: dict[str, Any],
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        signal_idx = reports["class_labels"]["signal"]

        y_bkg_idx = torch.where(y != signal_idx)[0]
        y_hat = y_hat[y_bkg_idx]

        if weights is not None:
            weights = weights[y_bkg_idx]

        # Gather disco columns from the events dict and stack into (B_bkg, n_disco).
        disco_vars = torch.stack(
            [events[name].to(y_hat.dtype)[y_bkg_idx] for name in self.disco_variables],
            dim=-1,
        )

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
        events: dict[str, torch.Tensor],
        y: torch.Tensor,
        w: torch.Tensor,
        y_hat: torch.Tensor,
        reports: dict[str, Any],
        stage: str | None = None,
    ) -> torch.Tensor:
        # Dtype casts follow y_hat (the model output) rather than an input
        # tensor, since with the per-column dict layout there is no single
        # "X features" tensor — `events` is a dict keyed by column name.
        dtype = y_hat.dtype

        if not self.is_multiclass:
            y, y_hat = y.to(dtype), y_hat.squeeze(1)

        loss = self.loss_func(y_hat, y)

        if self.use_mc_weights:
            loss = w * loss

        if self.use_class_weights:
            class_weights = torch.zeros_like(y, dtype=dtype)

            if stage is None:
                raise RuntimeError("Stage must be provided when using class weights!")

            for class_label, class_weight in self.class_weights[stage].items():
                class_weights[y == class_label] = class_weight

            loss = class_weights * loss

        if self.use_disco:
            disco_weights = torch.ones_like(w, dtype=dtype)

            if self.disco_weighted and self.use_mc_weights:
                disco_weights = disco_weights * w

            if self.disco_weighted and self.use_class_weights:
                disco_weights = disco_weights * class_weights

            dcorr = self.disco_lambda * self._get_dcorr(events, y_hat, y, reports, weights=disco_weights)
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

    def forward(self, X: dict[str, torch.Tensor] | torch.Tensor) -> torch.Tensor:
        # Accepts either the events dict directly (stream-native models) or a
        # pre-stacked `(B, F)` tensor (legacy events-only MLP/ResNet/… that
        # still expects `numer+categ` concatenated as float32).
        return self.model(X)

    def _stack_events_features(self, events: dict[str, torch.Tensor]) -> torch.Tensor:
        """Concatenate the feature columns of the events dict into `(B, F)` float32.

        Column order follows :attr:`ColumnSelection.events.offset_used_columns`
        (numer ++ categ) so positional indices in the legacy preprocessor
        stay valid for models that still use them.
        """
        cols = self.selection["events"].offset_used_columns
        parts = []
        for c in cols:
            if c not in events:
                continue
            t = events[c]
            if not t.is_floating_point():
                t = t.to(torch.float32)
            parts.append(t)
        return torch.stack(parts, dim=-1)

    def get_loss(self, batch: WeightedBatchType, stage: str | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        unpacked = self.batch_handler.unpack(batch)

        # Legacy events-only models consume a stacked (B, F) tensor; the
        # stream-native variant would take the dict. We pass the stacked
        # tensor until those legacy models are migrated.
        X = self._stack_events_features(unpacked.events)
        y_hat = self(X)

        loss = self.get_classifier_loss(unpacked.events, unpacked.y, unpacked.w, y_hat, unpacked.reports, stage)

        if self.use_disco:
            if stage == "val":
                self.log_val_metric("val_dcorr", self.dcorr, batch_size=self.get_batch_size(batch))
            else:
                self.log(f"{stage}_dcorr", self.dcorr, batch_size=self.get_batch_size(batch))

        return loss, y_hat

    def get_accuracy(self, y_hat: torch.Tensor, batch: WeightedBatchType) -> torch.Tensor:
        unpacked = self.batch_handler.unpack(batch)

        if self.binary_acc is not None:
            return self.binary_acc(y_hat.squeeze(1), unpacked.y)
        elif self.multi_acc is not None:
            return self.multi_acc(y_hat, unpacked.y)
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

    def forward(self, batch: dict[str, dict[str, torch.Tensor]]) -> torch.Tensor:
        # The stream-native ParticleTransformer takes the per-modality
        # batch dict directly (composer handles tokenisation/scaling, the
        # optional StreamFuser handles side-token routing).
        return self.model(batch)

    def get_loss(
        self, batch: FullWeightedBatchType, stage: str | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        unpacked = self.batch_handler.unpack(batch)

        y_hat = self(unpacked.modalities)
        loss = self.get_classifier_loss(
            unpacked.events, unpacked.y, unpacked.w, y_hat, unpacked.reports, stage
        )

        if self.use_disco:
            if stage == "val":
                self.log_val_metric("val_dcorr", self.dcorr, batch_size=self.get_batch_size(batch))
            else:
                self.log(f"{stage}_dcorr", self.dcorr, batch_size=self.get_batch_size(batch))

        return loss, y_hat

    def get_accuracy(self, y_hat: torch.Tensor, batch: FullWeightedBatchType) -> torch.Tensor:
        unpacked = self.batch_handler.unpack(batch)

        if self.binary_acc is not None:
            return self.binary_acc(y_hat.squeeze(1), unpacked.y)
        elif self.multi_acc is not None:
            return self.multi_acc(y_hat, unpacked.y)
        else:
            raise RuntimeError("No accuracy metric defined for this model!")
