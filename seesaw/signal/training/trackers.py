import logging
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig
from torcheval.metrics.functional import binary_auprc
from torchmetrics.classification import (
    BinaryAUROC,
    BinaryConfusionMatrix,
    BinaryPrecisionRecallCurve,
    BinaryROC,
    MulticlassConfusionMatrix,
)

from seesaw.dataset_utils.hdf5_ml_dataloader import WeightedBatchType
from seesaw.models.tracker import Tracker
from seesaw.signal.training.tracker_plotting import (
    plot_binary_bkg_rej_vs_sig_eff,
    plot_binary_confusion_matrix,
    plot_binary_model_score,
    plot_binary_precision_recall,
    plot_binary_roc,
    plot_multiclass_confusion_matrix,
    plot_multiclass_discriminant,
    plot_multiclass_discriminant_one_vs_rest,
    plot_multiclass_model_score,
    plot_multiclass_one_vs_rest_roc,
    plot_multiclass_one_vs_rest_score,
    plot_multiclass_tsne_pca,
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

        # stop accumulating results after max events to avoid memory issues
        self._max_events = 10**7

        self.on_new_epoch()

    def on_new_epoch(self) -> None:
        self.roc_metric = BinaryROC(thresholds=None)
        self.prc_metric = BinaryPrecisionRecallCurve(thresholds=None)
        self.auroc_metric = BinaryAUROC(thresholds=None)
        self.bcm = BinaryConfusionMatrix()

        self.accumulated_true: list[torch.Tensor] = []
        self.accumulated_pred: list[torch.Tensor] = []
        self.accumulated_logit_pred: list[torch.Tensor] = []
        self.accumulated_mc_weights: list[torch.Tensor] = []

        self._current_events = 0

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

        if self.current_epoch == 0 and self._current_events == 0:
            self.on_first_epoch()

        if self.current_epoch % self.experiment_conf["check_metrics_n_epoch"] != 0 and self.stage != "test":
            return False

        if self._current_events >= self._max_events:
            return False

        X, y_true, mc_weights, _, reports = batch

        if "signal" not in reports["class_labels"] or "background" not in reports["class_labels"]:
            logging.warning("Expected 'signal' and 'background' labels in class_labels, but they are missing.")
            return False

        self.sig_label = reports["class_labels"]["signal"]
        self.bkg_label = reports["class_labels"]["background"]

        y_pred_logits = self.module(X)
        y_pred = torch.sigmoid(y_pred_logits)

        self.accumulated_true.append(y_true.cpu())
        self.accumulated_pred.append(y_pred.cpu().squeeze())
        self.accumulated_logit_pred.append(y_pred_logits.cpu().squeeze())
        self.accumulated_mc_weights.append(mc_weights.cpu())

        self._current_events += X.shape[0]

        return True

    def plot(self, stage: str) -> bool:
        try:
            self.module.logger.experiment.log_artifact(local_path=self.base_dir, run_id=self.module.logger.run_id)  # type: ignore
        except AttributeError:
            pass

        if self.current_epoch % self.experiment_conf["plot_metrics_n_epoch"] != 0 and stage != "test":
            return False

        accumulated_true = torch.cat(self.accumulated_true).to(torch.int64)
        accumulated_pred = torch.cat(self.accumulated_pred)
        accumulated_logit_pred = torch.cat(self.accumulated_logit_pred)
        accumulated_mc_weights = torch.cat(self.accumulated_mc_weights)

        self.on_new_epoch()

        fpr, tpr = self.calculate_roc(accumulated_true, accumulated_pred)
        precision, recall = self.calulate_prc(accumulated_true, accumulated_pred)
        bcm = self.calculate_bcm(accumulated_true, accumulated_pred)

        plot_binary_roc(
            fpr,
            tpr,
            self.auroc,
            save_path=self.plotting_dirs["roc"],
            save_postfix=f"{stage}_{self.current_epoch}",
        )
        plot_binary_bkg_rej_vs_sig_eff(
            fpr,
            tpr,
            save_path=self.plotting_dirs["roc"],
            save_postfix=f"{stage}_{self.current_epoch}",
        )
        plot_binary_precision_recall(
            precision,
            recall,
            self.auprc,
            save_path=self.plotting_dirs["roc"],
            save_postfix=f"{stage}_{self.current_epoch}",
        )
        plot_binary_confusion_matrix(
            bcm,
            self.sig_label,
            self.bkg_label,
            save_path=self.plotting_dirs["confmat"],
            save_postfix=f"{stage}_{self.current_epoch}",
        )

        accumulated_true_np = accumulated_true.numpy()
        accumulated_pred_np = accumulated_pred.numpy()
        accumulated_logit_pred_np = accumulated_logit_pred.numpy()
        accumulated_mc_weights_np = accumulated_mc_weights.numpy()

        model_scores = {
            "normalised_weighted": (True, True),
            "normalised_unweighted": (True, False),
            "unnormalised_weighted": (False, True),
            "unnormalised_unweighted": (False, False),
        }

        sigmoid_plot_conf = self.plotting_conf.score_plot.sigmoid_plot
        logit_plot_conf = self.plotting_conf.score_plot.logit_plot

        for use_sigmoid in [True, False]:
            if use_sigmoid:
                score, plot_conf = accumulated_pred_np, sigmoid_plot_conf
            else:
                score, plot_conf = accumulated_logit_pred_np, logit_plot_conf

            for score_type, (use_density, use_mc_weights) in model_scores.items():
                if not plot_conf[score_type]:
                    continue

                save_postfix = f"{stage}_{self.current_epoch}_{score_type}"

                if use_sigmoid:
                    save_postfix += "_sigmoid"

                plot_binary_model_score(
                    score,
                    accumulated_true_np,
                    self.sig_label,
                    self.bkg_label,
                    x_min=plot_conf.x_min,
                    x_max=plot_conf.x_max,
                    n_bins=plot_conf.n_bins,
                    density=use_density,
                    mc_weights=accumulated_mc_weights_np if use_mc_weights else None,
                    save_path=self.plotting_dirs["scores"],
                    save_postfix=save_postfix,
                )

        return True


class SigBkgMulticlassClassifierTracker(Tracker):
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

        self.num_classes = len(self.dataset_conf.classes)

        self._max_events = 5 * 10**6

        self.on_new_epoch()

        self.class_labels: dict[str, int]

    def set_class_labels(self, reports: dict[str, Any]) -> None:
        self.class_labels = reports.get("class_labels", None)

        if self.class_labels is None:
            raise RuntimeError("Class labels are not provided in the reports. ")

    def on_new_epoch(self) -> None:
        self.accumulated_true: list[torch.Tensor] = []
        self.accumulated_pred: list[torch.Tensor] = []

        self.accumulated_logits: list[torch.Tensor] = []

        self.tsne_pca_X = np.array([])
        self.tsne_pca_y_true = np.array([])
        self.tsne_pca_y_pred = np.array([])

        self._current_events = 0

    def make_plotting_dirs(self) -> dict[str, str]:
        return {
            "roc": f"{self.base_dir}/roc/",
            "confmat": f"{self.base_dir}/confmat/",
            "scores": f"{self.base_dir}/score/",
        }

    def calculate_cm(self, y_true: torch.Tensor, y_pred: torch.Tensor) -> np.ndarray:
        cm = MulticlassConfusionMatrix(self.num_classes)
        return cm(torch.argmax(y_pred, dim=1), torch.argmax(y_true, dim=1)).numpy()

    def compute(self, batch: WeightedBatchType, stage: str) -> bool:
        self.stage, self.current_epoch = stage, self.module.current_epoch

        if self.current_epoch == 0 and self._current_events == 0:
            self.on_first_epoch()
            self.set_class_labels(batch[-1])

        if self.current_epoch % self.experiment_conf["check_metrics_n_epoch"] != 0 and self.stage != "test":
            return False

        if self._current_events >= self._max_events:
            return False

        X, y_true, _, _, _ = batch
        y_true = y_true.cpu()

        y_pred_logits = self.module(X)
        y_pred = torch.softmax(y_pred_logits, dim=1).cpu()

        if self._current_events == 0:
            self.tsne_pca_X = X.cpu().numpy()
            self.tsne_pca_y_pred = torch.argmax(y_pred, dim=1).numpy()
            self.tsne_pca_y_true = torch.argmax(y_true, dim=1).numpy()

        self.accumulated_logits.append(y_pred_logits.cpu())
        self.accumulated_true.append(y_true)
        self.accumulated_pred.append(y_pred)

        self._current_events += X.shape[0]

        return True

    def plot(self, stage: str) -> bool:
        try:
            self.module.logger.experiment.log_artifact(local_path=self.base_dir, run_id=self.module.logger.run_id)  # type: ignore
        except AttributeError:
            pass

        if self.current_epoch % self.experiment_conf["plot_metrics_n_epoch"] != 0 and stage != "test":
            return False

        accumulated_true = torch.cat(self.accumulated_true).to(torch.int64)
        accumulated_pred = torch.cat(self.accumulated_pred)
        accumulated_logits = torch.cat(self.accumulated_logits)

        cm = self.calculate_cm(accumulated_true, accumulated_pred)

        np_accumulated_true = accumulated_true.numpy()
        np_accumulated_pred = accumulated_pred.numpy()
        np_accumulated_logits = accumulated_logits.numpy()

        plot_multiclass_confusion_matrix(
            cm,
            self.class_labels,
            save_path=self.plotting_dirs["confmat"],
            save_postfix=f"{stage}_{self.current_epoch}",
        )
        plot_multiclass_model_score(
            np_accumulated_pred,
            self.class_labels,
            save_path=self.plotting_dirs["scores"],
            save_postfix=f"{stage}_{self.current_epoch}",
            is_softmax=True,
        )
        plot_multiclass_model_score(
            np_accumulated_logits,
            self.class_labels,
            save_path=self.plotting_dirs["scores"],
            save_postfix=f"{stage}_{self.current_epoch}",
            is_softmax=False,
        )
        for pca_tsne in [True, False]:
            plot_multiclass_tsne_pca(
                self.tsne_pca_X,
                self.tsne_pca_y_pred,
                self.tsne_pca_y_true,
                self.class_labels,
                save_path=self.plotting_dirs["scores"],
                save_postfix=f"{stage}_{self.current_epoch}",
                use_pca=pca_tsne,
            )
        plot_multiclass_one_vs_rest_roc(
            np_accumulated_pred,
            np_accumulated_true,
            self.class_labels,
            save_path=self.plotting_dirs["roc"],
            save_postfix=f"{stage}_{self.current_epoch}",
        )
        plot_multiclass_discriminant(
            np_accumulated_pred,
            self.class_labels,
            save_path=self.plotting_dirs["scores"],
            save_postfix=f"{stage}_{self.current_epoch}",
        )
        plot_multiclass_one_vs_rest_score(
            np_accumulated_pred,
            np_accumulated_true,
            self.class_labels,
            save_path=self.plotting_dirs["scores"],
            save_postfix=f"{stage}_{self.current_epoch}",
        )
        plot_multiclass_discriminant_one_vs_rest(
            np_accumulated_pred,
            np_accumulated_true,
            self.class_labels,
            save_path=self.plotting_dirs["scores"],
            save_postfix=f"{stage}_{self.current_epoch}",
        )

        self.on_new_epoch()

        return True
