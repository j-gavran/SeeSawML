import gc

import numpy as np
import torch
from omegaconf import DictConfig
from torcheval.metrics.functional import binary_auprc
from torchmetrics.classification import BinaryAUROC, BinaryConfusionMatrix, BinaryPrecisionRecallCurve, BinaryROC

from seesaw.dataset_utils.dual_dataset import WeightedBatchType
from seesaw.models.tracker import Tracker
from seesaw.signal.training.tracker_plotting import (
    plot_binary_confusion_matrix,
    plot_binary_precision_recall,
    plot_binary_roc,
    plot_model_score,
)


class SigBkgClassifierTracker(Tracker):
    def __init__(
        self,
        experiment_conf: DictConfig,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        plotting_conf: DictConfig,
        tracker_path: str,
    ) -> None:
        super().__init__(experiment_conf, tracker_path)

        self.dataset_conf = dataset_conf
        self.model_conf = model_conf
        self.plotting_conf = plotting_conf

        self.sig_label: int
        self.bkg_label: int

        self.auroc, self.auprc = 0.0, 0.0

        self.on_new_epoch()

    def on_new_epoch(self) -> None:
        self.roc_metric = BinaryROC(thresholds=None)
        self.prc_metric = BinaryPrecisionRecallCurve(thresholds=None)
        self.auroc_metric = BinaryAUROC(thresholds=None)
        self.bcm = BinaryConfusionMatrix()

        self.accumulated_true: list[torch.Tensor] = []
        self.accumulated_pred: list[torch.Tensor] = []

        gc.collect()
        torch.cuda.empty_cache()

    def make_plotting_dirs(self) -> dict[str, str]:
        return {
            "roc": f"{self.base_dir}/roc/",
            "confmat": f"{self.base_dir}/confmat/",
            "scores": f"{self.base_dir}/score/",
        }

    def calculate_roc(self, y_true: torch.Tensor, y_pred: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        fpr, tpr, _ = self.roc_metric(y_pred, y_true)
        fpr, tpr = fpr.numpy(), tpr.numpy()

        self.auroc = self.auroc_metric(y_pred, y_true)

        return fpr, tpr

    def calulate_prc(self, y_true: torch.Tensor, y_pred: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        precision, recall, _ = self.prc_metric(y_pred, y_true)
        precision, recall = precision.numpy(), recall.numpy()

        self.auprc = binary_auprc(y_pred, y_true).item()

        return precision, recall

    def calculate_bcm(self, y_true: torch.Tensor, y_pred: torch.Tensor) -> np.ndarray:
        bcm = self.bcm(y_pred, y_true)
        bcm = bcm.numpy()

        return bcm

    def compute(self, batch: WeightedBatchType, stage: str) -> bool:
        self.stage, self.current_epoch = stage, self.module.current_epoch

        if self.current_epoch == 0:
            self.on_first_epoch()

        if self.current_epoch % self.experiment_conf["check_metrics_n_epoch"] != 0 and self.stage != "test":
            return False

        X, y_true, _, _, reports = batch

        self.sig_label, self.bkg_label = reports["sig_label"], reports["bkg_label"]

        y_pred = self.module(X)

        self.accumulated_true.append(y_true.cpu())
        self.accumulated_pred.append(y_pred.cpu().squeeze())

        return True

    def plot(self, stage: str) -> bool:
        try:
            self.module.logger.experiment.log_artifact(local_path=self.base_dir, run_id=self.module.logger.run_id)  # type: ignore
        except AttributeError:
            pass

        if self.current_epoch % self.experiment_conf["plot_metrics_n_epoch"] != 0 and stage != "test":
            return False

        self.accumulated_true = torch.cat(self.accumulated_true).to(torch.int64)  # type: ignore
        self.accumulated_pred = torch.cat(self.accumulated_pred)  # type: ignore

        fpr, tpr = self.calculate_roc(self.accumulated_true, self.accumulated_pred)  # type: ignore
        precision, recall = self.calulate_prc(self.accumulated_true, self.accumulated_pred)  # type: ignore
        bcm = self.calculate_bcm(self.accumulated_true, self.accumulated_pred)  # type: ignore

        plot_binary_roc(
            fpr,
            tpr,
            self.auroc,
            save_path=self.plotting_dirs["roc"],
            save_prefix=f"{stage}_{self.current_epoch}_",
        )

        plot_binary_precision_recall(
            precision,
            recall,
            self.auprc,
            save_path=self.plotting_dirs["roc"],
            save_prefix=f"{stage}_{self.current_epoch}_",
        )

        plot_binary_confusion_matrix(
            bcm,
            self.sig_label,
            self.bkg_label,
            save_path=self.plotting_dirs["confmat"],
            save_prefix=f"{stage}_{self.current_epoch}_",
        )

        plot_model_score(
            self.accumulated_pred.numpy(),  # type: ignore
            self.accumulated_true.numpy(),  # type: ignore
            self.sig_label,
            self.bkg_label,
            save_path=self.plotting_dirs["scores"],
            save_prefix=f"{stage}_{self.current_epoch}_",
        )

        self.on_new_epoch()

        return True
