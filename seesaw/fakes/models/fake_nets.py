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

        self.loss_func = DensityRatioLoss(self.training_conf["loss"], class_weight=None)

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


class MultiTaskFakeNetwork(WeightedBatchLightningModule):
    def __init__(
        self,
        dataset_conf: DictConfig,
        num_model_conf: DictConfig,
        den_model_conf: DictConfig,
        ratio_model_conf: DictConfig,
        training_conf: DictConfig,
        tracker: Tracker | None = None,
    ) -> None:
        super().__init__(dataset_conf, training_conf, tracker)

        logging.warning("[yellow]Using MultiTaskFakeNetwork, work in progress!!")

        self.num_model, _ = build_network(dataset_conf, num_model_conf)
        self.den_model, _ = build_network(dataset_conf, den_model_conf)
        self.ratio_model, _ = build_network(dataset_conf, ratio_model_conf)

        loss_name = training_conf["loss"]

        self.num_loss = DensityRatioLoss(loss_name, class_weight=None)
        self.den_loss = DensityRatioLoss(loss_name, class_weight=None)
        self.ratio_loss = DensityRatioLoss(loss_name, class_weight=None)

        self.num_density = DensityRatio(loss_name)
        self.den_density = DensityRatio(loss_name)
        self.ratio_density = DensityRatio(loss_name)

        self.use_data_in_ratio = dataset_conf["use_data_in_ratio"]

    def _get_sub_weights(
        self,
        y_model: torch.Tensor,
        density_ratio: DensityRatio,
        data_label: int,
        mc_label: int,
        is_data: bool = True,
    ) -> torch.Tensor:

        r = density_ratio.ratio(y_model)

        if mc_label == 1 and data_label == 0:
            if is_data:
                w = 1.0 - r
            else:
                w = 1.0 / r - 1.0

        elif mc_label == 0 and data_label == 1:
            if is_data:
                w = 1.0 - 1.0 / r
            else:
                w = r - 1.0

        else:
            raise ValueError(f"Invalid labels: mc_label={mc_label}, data_label={data_label}")

        return w

    def forward(self, X: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self.ratio_model(X)

    def get_loss(self, batch: WeightedBatchType) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # TODO: add better batch handling
        # idea: split dataset into data/mc/tight, data/mc/loose, data/loose/tight, mc/loose/tight
        # use separate dataloader for each split
        # see: https://lightning.ai/docs/pytorch/LTS/guides/data.html
        X, y, w, y_lt, reports = batch

        if not (reports["use_data"] and reports["use_mc"] and reports["use_tight"] and reports["use_loose"]):
            raise RuntimeError("Invalid data/mc/tight/loose configuration!")

        data_label, mc_label = reports["data_label"], reports["mc_label"]
        tight_label, loose_label = 1, 0

        m_data = y == data_label
        m_mc = y == mc_label
        m_tight = y_lt == tight_label
        m_loose = y_lt == loose_label

        do_sub_num = True if len(X[m_tight]) > 0 else False
        do_sub_den = True if len(X[m_loose]) > 0 else False

        if do_sub_num:
            sub_num = self.num_model(X[m_tight]).flatten()
            loss_num = self.num_loss(sub_num, y[m_tight], w[m_tight])

        if do_sub_den:
            sub_den = self.den_model(X[m_loose]).flatten()
            loss_den = self.den_loss(sub_den, y[m_loose], w[m_loose])

        if self.use_data_in_ratio:
            m_ratio_num = m_data & m_tight
            m_ratio_den = m_data & m_loose
            do_ratio = True if len(X[m_data]) > 10 else False
        else:
            m_ratio_num = m_mc & m_tight
            m_ratio_den = m_mc & m_loose
            do_ratio = True if len(X[m_mc]) > 10 else False

        if do_ratio:
            with torch.no_grad():
                ratio_sub_num = self.num_model(X[m_ratio_num]).flatten()
                ratio_sub_den = self.den_model(X[m_ratio_den]).flatten()

                w_re_num = self._get_sub_weights(
                    ratio_sub_num, self.num_density, data_label, mc_label, self.use_data_in_ratio
                )
                w_re_den = self._get_sub_weights(
                    ratio_sub_den, self.den_density, data_label, mc_label, self.use_data_in_ratio
                )

            w_ratio = torch.cat([w[m_ratio_num] * w_re_num, w[m_ratio_den] * w_re_den])

            X_ratio = torch.cat([X[m_ratio_num], X[m_ratio_den]])
            y_lt_ratio = torch.cat([y_lt[m_ratio_num], y_lt[m_ratio_den]])

            ratio = self.ratio_model(X_ratio).flatten()
            loss_ratio = self.ratio_loss(ratio, y_lt_ratio, w_ratio)

        loss_dct = {}
        if do_sub_num and do_sub_den and do_ratio:
            loss = loss_num + loss_den + loss_ratio
            loss_dct = {"loss_num": loss_num, "loss_den": loss_den, "loss_ratio": loss_ratio}
        elif do_sub_num and do_sub_den and not do_ratio:
            loss = loss_num + loss_den
            loss_dct = {"loss_num": loss_num, "loss_den": loss_den}
        elif do_sub_num and not do_sub_den and do_ratio:
            loss = loss_num + loss_ratio
            loss_dct = {"loss_num": loss_num, "loss_ratio": loss_ratio}
        elif not do_sub_num and do_sub_den and do_ratio:
            loss = loss_den + loss_ratio
            loss_dct = {"loss_den": loss_den, "loss_ratio": loss_ratio}
        elif do_sub_num and not do_sub_den and not do_ratio:
            loss = loss_num
            loss_dct = {"loss_num": loss_num}
        elif not do_sub_num and do_sub_den and not do_ratio:
            loss = loss_den
            loss_dct = {"loss_den": loss_den}
        elif not do_sub_num and not do_sub_den and do_ratio:
            loss = loss_ratio
            loss_dct = {"loss_ratio": loss_ratio}
        else:
            raise RuntimeError("Invalid sub-task configuration!")

        return loss, loss_dct

    def validation_step(self, batch: WeightedBatchType, *args: Any) -> None:
        loss, loss_dct = self.get_loss(batch)
        self.log("val_loss", loss, batch_size=batch[0].size()[0])

        for k, v in loss_dct.items():
            self.log(f"val_{k}", v, batch_size=batch[0].size()[0])

        if self.tracker:
            self.tracker.compute(batch, stage="val")

    def on_validation_epoch_end(self) -> None:
        if self.tracker:
            self.tracker.plot(stage="val")

    def test_step(self, batch: WeightedBatchType, *args: Any) -> None:
        loss, loss_dct = self.get_loss(batch)
        self.log("test_loss", loss, batch_size=batch[0].size()[0])

        for k, v in loss_dct.items():
            self.log(f"test_{k}", v, batch_size=batch[0].size()[0])

        if self.tracker:
            self.tracker.compute(batch, stage="test")

    def on_test_epoch_end(self) -> None:
        if self.tracker:
            self.tracker.plot(stage="test")
