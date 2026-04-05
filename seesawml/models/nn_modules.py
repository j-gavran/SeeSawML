import logging
import os
import re
from abc import ABC, abstractmethod
from typing import Any, Callable, Type

import lightning as L
import psutil
import torch
from f9columnar.hdf5_dataloader import FullWeightedBatchType, WeightedBatchType
from f9columnar.utils.helpers import dump_pickle
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from omegaconf import DictConfig

from seesawml.models.lr_schedulers import select_nn_lr_scheduler
from seesawml.models.optimizers import select_nn_optimizer
from seesawml.models.tracker import Tracker


class BaseLightningModule(ABC, L.LightningModule):
    def __init__(
        self,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        run_name: str | None = None,
        tracker: Tracker | None = None,
    ) -> None:
        """Abstract base class for pytorch-lightning training.

        Parameters
        ----------
        dataset_conf : dict
            Dataset configuration.
        run_name : str, optional
            Run name for logging and model saving. If None, a name will be generated based
            on the model configuration and current time.
        tracker : object or None, optional
            Class for tracking (plots and metrices).

        """
        super().__init__()
        self.dataset_conf, self.model_conf = dataset_conf, model_conf
        self.training_conf = self.model_conf.training_config
        self.run_name = run_name

        self._log_train_memory = self.training_conf.get("log_train_memory", False)

        self._train_loss_sum, self._train_loss_weight = 0.0, 0
        self._val_loss_sum, self._val_loss_weight = 0.0, 0

        self.loss_func: Callable[..., torch.Tensor]
        self.model: torch.nn.Module

        self.set_tracker(tracker)

    def set_tracker(self, tracker: Tracker | None) -> None:
        if tracker is None:
            self.tracker = None
        else:
            self.tracker = tracker(self)

    def wrap_model(self, model_wrapper: Type[torch.nn.Module], **kwargs: Any) -> None:
        self.model = model_wrapper(self.model, **kwargs)

    def recompile(self, **kwargs: Any) -> None:
        self.model.compile(**kwargs)

    @property
    def _is_step_based_validation(self) -> bool:
        return self.trainer.check_val_every_n_epoch is None and self.trainer.val_check_interval is not None

    def configure_optimizers(self) -> OptimizerLRScheduler:
        optimizer = select_nn_optimizer(
            self.training_conf.optimizer.optimizer_name,
            self.parameters(),
            self.training_conf.optimizer.get("optimizer_params", None),
        )

        scheduler_config = self.training_conf.get("scheduler", None)

        if scheduler_config is not None:
            scheduler = select_nn_lr_scheduler(
                scheduler_config.scheduler_name,
                optimizer,
                scheduler_config.get("scheduler_params", None),
            )

            interval = scheduler_config.get("interval", "step")
            monitor = scheduler_config.get("monitor", "val_loss")

            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": monitor,
                    "interval": interval,
                },
            }
        else:
            return {"optimizer": optimizer}

    def _training_step(self, loss: torch.Tensor, batch_size: int, reports: dict[str, Any], *args: Any) -> torch.Tensor:
        self._train_loss_sum += float(loss.detach().item()) * batch_size
        self._train_loss_weight += batch_size

        if self.global_step == 0:
            try:
                save_path = os.path.join(
                    self.training_conf["model_save_path"],
                    f"{self.logger._run_name}_reports.p",  # type: ignore[union-attr]
                )
                dump_pickle(save_path, reports)
            except Exception as e:
                logging.warning(f"Could not save reports: {e}")

        if self._log_train_memory:
            process = psutil.Process()
            self.log(
                "train_memory_usage",
                process.memory_info().rss / 1024**2,
                on_step=True,
                on_epoch=True,
                batch_size=batch_size,
            )

        return loss

    @staticmethod
    def _clean_model_str(text: str) -> str:
        pattern = r"\s*\([^)]+\): ParameterList\([\s\S]*?\)\n"

        try:
            text = re.sub(pattern, r"\n", text)
            text = re.sub(r"\n\s*\n", r"\n", text)
        except Exception:
            pass

        return text

    def on_train_start(self) -> None:
        try:
            self.logger.experiment.log_text(self.logger.run_id, self._clean_model_str(str(self)), "model_str.txt")  # type: ignore[union-attr]
        except AttributeError:
            pass

    def on_test_start(self) -> None:
        try:
            self.logger.experiment.log_text(self.logger.run_id, self._clean_model_str(str(self)), "model_str.txt")  # type: ignore[union-attr]
        except AttributeError:
            pass

    def on_train_epoch_end(self) -> None:
        if self.training_conf.get("scheduler", False):
            reduce_lr_on_epoch = self.training_conf["scheduler"].get("reduce_lr_on_epoch", None)
            if reduce_lr_on_epoch is not None:
                self.lr_schedulers().base_lrs = [self.lr_schedulers().base_lrs[0] * reduce_lr_on_epoch]  # type: ignore[union-attr]

        reduce_lr_on_epoch = self.training_conf.get("reduce_lr_on_epoch", None)
        if reduce_lr_on_epoch is not None:
            for param_group in self.optimizers().optimizer.param_groups:  # type: ignore[union-attr]
                param_group["lr"] = param_group["lr"] * reduce_lr_on_epoch

    def on_validation_start(self) -> None:
        if self._train_loss_weight > 0:
            mean_train_loss = self._train_loss_sum / self._train_loss_weight
            self.log("train_loss", mean_train_loss, prog_bar=True)

        self._train_loss_sum, self._train_loss_weight = 0.0, 0
        self._val_loss_sum, self._val_loss_weight = 0.0, 0

    def accumulate_val_loss(self, loss: torch.Tensor, batch_size: int) -> None:
        self._val_loss_sum += float(loss.detach().item()) * batch_size
        self._val_loss_weight += batch_size

    def on_validation_epoch_end(self) -> None:
        if self._is_step_based_validation and self._val_loss_weight > 0:
            mean_val_loss = self._val_loss_sum / self._val_loss_weight
            self.log("val_loss", mean_val_loss, prog_bar=True)

        if self.tracker:
            self.tracker.plot(stage="val")

    def on_test_epoch_end(self) -> None:
        if self.tracker:
            self.tracker.plot(stage="test")

    def log_val_metric(self, name: str, value: float | torch.Tensor, batch_size: int, prog_bar: bool = False) -> None:
        # for intra-epoch validation, skip per-batch logging entirely
        # val_loss is accumulated and logged once in on_validation_epoch_end
        if self._is_step_based_validation:
            return None

        self.log(name, value, batch_size=batch_size, prog_bar=prog_bar, on_step=False, on_epoch=True)

    @abstractmethod
    def get_batch_size(self, batch: Any) -> int:
        pass

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        pass


class BaseEventsLightningModule(BaseLightningModule):
    def __init__(
        self,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        run_name: str | None = None,
        tracker: Tracker | None = None,
    ) -> None:
        super().__init__(dataset_conf, model_conf, run_name, tracker)
        self.save_hyperparameters(
            ignore=[
                "tracker",
                "loss_func",
                "binary_acc",
                "multi_acc",
                "model",
                "num_model",
                "den_model",
            ]
        )

    @abstractmethod
    def get_loss(self, batch: WeightedBatchType, stage: str | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        pass

    def get_accuracy(self, y_hat: torch.Tensor, batch: WeightedBatchType) -> torch.Tensor | None:
        return None

    def get_batch_size(self, batch: WeightedBatchType) -> int:
        X = batch[0]["X"]
        if X is None:
            return 0

        return X.size()[0]

    def training_step(self, batch: WeightedBatchType, *args: Any) -> torch.Tensor:
        batch_size = self.get_batch_size(batch)

        loss, _ = self.get_loss(batch, "train")
        return self._training_step(loss, batch_size, batch[-1], *args)

    def validation_step(self, batch: WeightedBatchType, *args: Any) -> None:
        batch_size = self.get_batch_size(batch)

        loss, y_hat = self.get_loss(batch, "val")

        self.accumulate_val_loss(loss, batch_size)
        self.log_val_metric("val_loss", loss, batch_size=batch_size, prog_bar=True)

        if y_hat is not None:
            val_acc = self.get_accuracy(y_hat, batch)
            if val_acc is not None:
                self.log_val_metric("val_accuracy", val_acc, batch_size=batch_size)

        if self.tracker:
            self.tracker.compute(batch, stage="val")

    def test_step(self, batch: WeightedBatchType, *args: Any) -> None:
        batch_size = self.get_batch_size(batch)

        loss, y_hat = self.get_loss(batch, "test")
        self.log("test_loss", loss, batch_size=batch_size)

        if y_hat is not None:
            test_acc = self.get_accuracy(y_hat, batch)
            if test_acc is not None:
                self.log("test_accuracy", test_acc, batch_size=batch_size)

        if self.tracker:
            self.tracker.compute(batch, stage="test")


class BaseFullLightningModule(BaseLightningModule):
    def __init__(
        self,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        run_name: str | None = None,
        tracker: Tracker | None = None,
    ) -> None:
        super().__init__(dataset_conf, model_conf, run_name, tracker)
        self.save_hyperparameters(ignore=["tracker", "loss_func", "binary_acc", "multi_acc", "model"])

    @abstractmethod
    def get_loss(
        self, batch: FullWeightedBatchType, stage: str | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        pass

    def get_accuracy(self, y_hat: torch.Tensor, batch: FullWeightedBatchType) -> torch.Tensor | None:
        return None

    def get_batch_size(self, batch: FullWeightedBatchType) -> int:
        first_key = next(iter(batch[0]))
        X = batch[0][first_key]["X"]

        if X is None:
            return 0

        return X.size()[0]

    def training_step(self, batch: FullWeightedBatchType, *args: Any) -> torch.Tensor:
        batch_size = self.get_batch_size(batch)

        loss, _ = self.get_loss(batch, "train")
        return self._training_step(loss, batch_size, batch[-1], *args)

    def validation_step(self, batch: FullWeightedBatchType, *args: Any) -> None:
        batch_size = self.get_batch_size(batch)

        loss, y_hat = self.get_loss(batch, "val")

        self.accumulate_val_loss(loss, batch_size)
        self.log_val_metric("val_loss", loss, batch_size=batch_size, prog_bar=True)

        if y_hat is not None:
            val_acc = self.get_accuracy(y_hat, batch)
            if val_acc is not None:
                self.log_val_metric("val_accuracy", val_acc, batch_size=batch_size)

        if self.tracker:
            self.tracker.compute(batch, stage="val")

    def test_step(self, batch: FullWeightedBatchType, *args: Any) -> None:
        batch_size = self.get_batch_size(batch)

        loss, y_hat = self.get_loss(batch, "test")
        self.log("test_loss", loss, batch_size=batch_size)

        if y_hat is not None:
            test_acc = self.get_accuracy(y_hat, batch)
            if test_acc is not None:
                self.log("test_accuracy", test_acc, batch_size=batch_size)

        if self.tracker:
            self.tracker.compute(batch, stage="test")
