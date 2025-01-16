import logging
from abc import ABC, abstractmethod
from typing import Any, Callable, Iterator

import lightning as L
import torch
from f9columnar.utils.helpers import load_pickle
from lightning.pytorch.core.optimizer import LightningOptimizer
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from omegaconf import DictConfig
from torch.optim import Optimizer

from seesaw.fakes.dataset_scaling import get_seesaw_scalers
from seesaw.fakes.hdf5_dataloader import WeightedBatchType
from seesaw.fakes.models.warmup import AttentionWarmupScheduler, SqrtExpScheduler, WarmupSchedulerType
from seesaw.fakes.trackers import Tracker


class BaseLightningModule(ABC, L.LightningModule):
    def __init__(
        self,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        training_conf: DictConfig,
        tracker: Tracker | None = None,
    ) -> None:
        """Abstract base class for pytorch-lightning training.

        Parameters
        ----------
        dataset_conf : dict
            Dataset configuration.
        model_conf : dict
            Model configuration.
        training_conf : dict
            Training configuration.
        tracker : object or None, optional
            Class for tracking (plots and metrices).

        """
        super().__init__()
        self.dataset_conf, self.model_conf, self.training_conf = dataset_conf, model_conf, training_conf
        self.output_dim = model_conf.get("output_dim", None)
        self.tracker = tracker

        self.loss_func: Callable[..., torch.Tensor]
        self.model: torch.nn.Module

        if self.tracker is not None:
            self.tracker = self.tracker(self)

    def configure_optimizers(self) -> OptimizerLRScheduler:
        get_optimizer = getattr(torch.optim, self.training_conf["optimizer"])
        optimizer_params = self.training_conf.get("optimizer_params", {})
        torch_optimizer = get_optimizer(self.parameters(), **optimizer_params)

        scheduler = self.training_conf.get("scheduler", False)
        warmup_scheduler = self.training_conf.get("warmup_scheduler", False)
        self.warmup_scheduler: WarmupSchedulerType | None = None

        if scheduler and warmup_scheduler:
            raise ValueError("Both warmup and regular schedulers cannot be used together!")

        if scheduler:
            scheduler_name = self.training_conf["scheduler"]["scheduler_name"]
            scheduler_params = self.training_conf["scheduler"].get("scheduler_params", {})

            get_scheduler = getattr(torch.optim.lr_scheduler, scheduler_name)
            torch_scheduler = get_scheduler(torch_optimizer, **scheduler_params)

            interval = self.training_conf["scheduler"].get("interval", "step")

            return {
                "optimizer": torch_optimizer,
                "lr_scheduler": {
                    "scheduler": torch_scheduler,
                    "monitor": "val_loss",
                    "interval": interval,
                },
            }

        elif warmup_scheduler:
            scheduler_name = self.training_conf["warmup_scheduler"]["scheduler_name"]
            scheduler_params = self.training_conf["warmup_scheduler"].get("scheduler_params", {})

            if scheduler_name == "AttentionWarmup":
                self.warmup_scheduler = AttentionWarmupScheduler(torch_optimizer, **scheduler_params)
            elif scheduler_name == "SqrtExpWarmup":
                self.warmup_scheduler = SqrtExpScheduler(torch_optimizer, **scheduler_params)
            else:
                raise ValueError("Invalid warmup scheduler!")

            return {"optimizer": torch_optimizer}

        else:
            return {"optimizer": torch_optimizer}

    def optimizer_step(
        self,
        epoch: int,
        batch_idx: int,
        optimizer: Optimizer | LightningOptimizer,
        optimizer_closure: Callable[[], Any] | None = None,
    ) -> None:
        if self.warmup_scheduler is not None:
            optimizer.step(closure=optimizer_closure)

            self.warmup_scheduler.step()
            optimizer.zero_grad()

            return None
        else:
            return super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        pass

    @abstractmethod
    def get_loss(self, batch: Any) -> Any:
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


class WeightedBatchLightningModule(BaseLightningModule):
    def __init__(
        self,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        training_conf: DictConfig,
        tracker: Tracker | None = None,
    ) -> None:
        super().__init__(dataset_conf, model_conf, training_conf, tracker)
        self.standard_norm, self.minmax_norm = False, False
        self.balance_classes = False

    def _setup_toy_pt_norm(self):
        if self.dataset_conf["dataset_kwargs"].get("standard_norm", False):
            norm_dct = load_pickle(f"{self.dataset_conf['scaler_save_path']}/standard_toy.p")
            self.mu, self.std = torch.Tensor(norm_dct["mu"]), torch.Tensor(norm_dct["std"])
            self.standard_norm = True

        if self.dataset_conf["dataset_kwargs"].get("minmax_norm", False):
            norm_dct = load_pickle(f"{self.dataset_conf['scaler_save_path']}/minmax_toy.p")
            self.min, self.max = torch.Tensor(norm_dct["min"]), torch.Tensor(norm_dct["max"])
            self.minmax_norm = True

        if self.dataset_conf.get("balance_classes", False):
            n_dct = load_pickle(f"{self.dataset_conf['scaler_save_path']}/toy_class_ratios.p")

            sub_data_tight_w = n_dct["data_tight"] / (n_dct["data_tight"] + n_dct["mc_tight"])
            sub_data_loose_w = n_dct["data_loose"] / (n_dct["data_loose"] + n_dct["mc_loose"])
            r_data_tight_w = n_dct["data_tight"] / (n_dct["data_tight"] + n_dct["data_loose"])
            r_mc_tight_w = n_dct["mc_tight"] / (n_dct["mc_tight"] + n_dct["mc_loose"])

            self.class_weights = {
                "sub_data_tight": sub_data_tight_w,
                "sub_mc_tight": 1 - sub_data_tight_w,
                "sub_data_loose": sub_data_loose_w,
                "sub_mc_loose": 1 - sub_data_loose_w,
                "r_data_tight": r_data_tight_w,
                "r_data_loose": 1 - r_data_tight_w,
                "r_mc_tight": r_mc_tight_w,
                "r_mc_loose": 1 - r_mc_tight_w,
            }

            self.balance_classes = True

    def _setup_seesaw_norm(self):
        categ_columns = self.dataset_conf.get("categ_columns", None)

        if categ_columns is not None:
            ignore_columns = list(categ_columns.keys())
        else:
            ignore_columns = []

        if self.dataset_conf["dataset_kwargs"].get("standard_norm", False):
            mu, std = get_seesaw_scalers(
                ntuple_hdf5_file=self.dataset_conf["files"],
                scale_type="standard",
                column_names=self.dataset_conf["column_names"],
                ignore_columns=ignore_columns,
                save_path=self.dataset_conf["scaler_save_path"],
            )
            self.mu, self.std = torch.Tensor(mu), torch.Tensor(std)

            logging.info("Using standard normalization.")
            self.standard_norm = True

        if self.dataset_conf["dataset_kwargs"].get("minmax_norm", False):
            min_, max_ = get_seesaw_scalers(
                ntuple_hdf5_file=self.dataset_conf["files"],
                scale_type="minmax",
                column_names=self.dataset_conf["column_names"],
                ignore_columns=ignore_columns,
                save_path=self.dataset_conf["scaler_save_path"],
            )
            self.min, self.max = torch.Tensor(min_), torch.Tensor(max_)

            logging.info("Using minmax normalization.")
            self.minmax_norm = True

    def _setup_norm(self) -> None:
        if "scaler_save_path" not in self.dataset_conf:
            logging.info("No scaler_save_path provided. Skipping normalization!")
            return None

        if self.dataset_conf["name"] == "toyPt":
            self._setup_toy_pt_norm()
        elif self.dataset_conf["name"] == "seesawElectrons":
            self._setup_seesaw_norm()
        else:
            raise ValueError("Invalid dataset name!")

        if self.standard_norm and self.minmax_norm:
            raise ValueError("Both standard and minmax normalization cannot be used together!")

        if not self.standard_norm and not self.minmax_norm:
            logging.warning("Normalization will not be used!")

    def _norm(self, X: torch.Tensor) -> torch.Tensor:
        if self.standard_norm:
            if self.device != self.mu.device:
                self.mu, self.std = self.mu.to(self.device), self.std.to(self.device)

            X = (X - self.mu) / self.std

        if self.minmax_norm:
            if self.device != self.min.device:
                self.min, self.max = self.min.to(self.device), self.max.to(self.device)

            X = (X - self.min) / (self.max - self.min)

        return X

    @abstractmethod
    def get_loss(self, batch: WeightedBatchType) -> tuple[torch.Tensor, torch.Tensor | None]:
        pass

    def get_X(self, X: torch.Tensor, reports: dict[str, Any]) -> tuple[torch.Tensor | None, torch.Tensor | None]:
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

        return X_numer, X_categ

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
