import logging
from typing import Any

import torch
from omegaconf import DictConfig

from seesaw.fakes.hdf5_dataloader import WeightedBatchType
from seesaw.fakes.models.loss import DensityRatio, DensityRatioLoss
from seesaw.fakes.models.nn_modules import WeightedBatchLightningModule
from seesaw.fakes.models.utils import build_network
from seesaw.fakes.trackers import Tracker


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
