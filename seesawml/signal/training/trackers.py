import glob
import logging
import os
from typing import Any

import matplotlib

matplotlib.use("Agg")

import mplhep as hep
import numpy as np
import torch
from f9columnar.hdf5_dataloader import FullWeightedBatchType, WeightedBatchType
from omegaconf import DictConfig
from torchmetrics.classification import (
    BinaryAUROC,
    BinaryAveragePrecision,
    BinaryConfusionMatrix,
    BinaryPrecisionRecallCurve,
    BinaryROC,
    MulticlassConfusionMatrix,
    MulticlassF1Score,
)

from seesawml.models.tracker import Tracker
from seesawml.signal.training.group_plotting import (
    plot_group_one_vs_rest_discriminant,
    plot_group_one_vs_rest_roc,
    plot_group_one_vs_rest_score,
    plot_multiclass_group_discriminant,
    plot_multiclass_group_score,
)
from seesawml.signal.training.significance import (
    binned_significance,
    compute_signal_score,
    scan_significance,
)
from seesawml.signal.training.tracker_plotting import (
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
    plot_significance_summary,
)
from seesawml.utils.batches import FlatBatchHandler, JaggedBatchHandler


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

        self.batch_handler = FlatBatchHandler()
        self.dataset_conf = dataset_conf
        self.model_conf = model_conf
        self.plotting_conf = plotting_conf

        self._max_events = 10**7

        self.sig_label: int
        self.bkg_label: int

        self.roc_metric = BinaryROC(thresholds=None)
        self.prc_metric = BinaryPrecisionRecallCurve(thresholds=None)
        self.auroc_metric = BinaryAUROC(thresholds=None)
        self.auprc_metric = BinaryAveragePrecision(thresholds=None)
        self.bcm = BinaryConfusionMatrix()

        self.accumulated_true: list[torch.Tensor] = []
        self.accumulated_pred: list[torch.Tensor] = []
        self.accumulated_logit_pred: list[torch.Tensor] = []
        self.accumulated_mc_weights: list[torch.Tensor] = []

        self.current_events = 0

    def reset(self) -> None:
        self.roc_metric.reset()
        self.prc_metric.reset()
        self.auroc_metric.reset()
        self.auprc_metric.reset()
        self.bcm.reset()

        self.accumulated_true.clear()
        self.accumulated_pred.clear()
        self.accumulated_logit_pred.clear()
        self.accumulated_mc_weights.clear()

        self.current_events = 0

    @property
    def plotting_dirs(self) -> dict[str, str]:
        return {
            "roc": f"{self.base_dir}/roc/",
            "confmat": f"{self.base_dir}/confmat/",
            "scores": f"{self.base_dir}/score/",
        }

    def calculate_roc(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        fpr, tpr, _ = self.roc_metric(y_pred, y_true)
        fpr, tpr = self.to_float32_numpy(fpr), self.to_float32_numpy(tpr)

        return fpr, tpr

    def calulate_prc(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        precision, recall, _ = self.prc_metric(y_pred, y_true)
        precision, recall = self.to_float32_numpy(precision), self.to_float32_numpy(recall)

        return precision, recall

    def calculate_bcm(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> np.ndarray:
        bcm = self.bcm(y_pred, y_true)
        bcm = self.to_int64_numpy(bcm)

        return bcm

    @torch.no_grad()
    def compute(self, batch: WeightedBatchType, stage: str) -> bool:
        self.stage, self.current_epoch = stage, self.module.current_epoch

        if not self.validate_compute():
            return False

        if self.current_events >= self._max_events:
            return False

        unpacked = self.batch_handler.unpack(batch)
        X, y_true, mc_weights, reports = unpacked.X, unpacked.y, unpacked.w, unpacked.reports

        if "signal" not in reports["class_labels"] or "background" not in reports["class_labels"]:
            logging.warning("Expected 'signal' and 'background' labels in class_labels, but they are missing.")
            return False

        self.sig_label = reports["class_labels"]["signal"]
        self.bkg_label = reports["class_labels"]["background"]

        y_pred_logits = self.module(X).detach().squeeze()
        y_pred = torch.sigmoid(y_pred_logits)

        y_true = y_true.long()

        y_pred_cpu = y_pred.cpu()
        y_true_cpu = y_true.cpu()

        self.accumulated_true.append(y_true_cpu)
        self.accumulated_pred.append(y_pred_cpu)
        self.accumulated_logit_pred.append(y_pred_logits.cpu())
        self.accumulated_mc_weights.append(mc_weights.cpu())

        self.auroc_metric.update(y_pred_cpu, y_true_cpu)
        self.auprc_metric.update(y_pred_cpu, y_true_cpu)

        self.current_events += X.shape[0]

        return True

    def plot(self, stage: str) -> bool:
        if self.validate_compute():
            auroc = self.auroc_metric.compute().item()
            auprc = self.auprc_metric.compute().item()

            self.module.log(f"{stage}_auroc", auroc)
            self.module.log(f"{stage}_auprc", auprc)

        if not self.validate_plot():
            self.reset()
            return False

        hep.style.use(hep.style.ATLAS)

        accumulated_true = torch.cat(self.accumulated_true)
        accumulated_pred = torch.cat(self.accumulated_pred)
        accumulated_logit_pred = torch.cat(self.accumulated_logit_pred)
        accumulated_mc_weights = torch.cat(self.accumulated_mc_weights)

        self.accumulated_true.clear()
        self.accumulated_pred.clear()
        self.accumulated_logit_pred.clear()
        self.accumulated_mc_weights.clear()

        fpr, tpr = self.calculate_roc(accumulated_pred, accumulated_true)
        precision, recall = self.calulate_prc(accumulated_pred, accumulated_true)
        bcm = self.calculate_bcm(accumulated_pred, accumulated_true)

        save_postfix = self.get_save_postfix(stage)

        plot_binary_roc(
            fpr,
            tpr,
            auroc,
            save_path=self.plotting_dirs["roc"],
            save_postfix=save_postfix,
        )
        plot_binary_bkg_rej_vs_sig_eff(
            fpr,
            tpr,
            save_path=self.plotting_dirs["roc"],
            save_postfix=save_postfix,
        )
        plot_binary_precision_recall(
            precision,
            recall,
            auprc,
            save_path=self.plotting_dirs["roc"],
            save_postfix=save_postfix,
        )
        plot_binary_confusion_matrix(
            bcm,
            self.sig_label,
            self.bkg_label,
            save_path=self.plotting_dirs["confmat"],
            save_postfix=save_postfix,
        )

        accumulated_true_np = self.to_int64_numpy(accumulated_true)
        accumulated_pred_np = self.to_float32_numpy(accumulated_pred)
        accumulated_logit_pred_np = self.to_float32_numpy(accumulated_logit_pred)
        accumulated_mc_weights_np = self.to_float32_numpy(accumulated_mc_weights)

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

                _save_postfix = f"{score_type}_{save_postfix}"

                if use_sigmoid:
                    _save_postfix += "_sigmoid"

                plot_binary_model_score(
                    score,
                    accumulated_true_np,
                    self.sig_label,
                    self.bkg_label,
                    n_bins=plot_conf.n_bins,
                    density=use_density,
                    mc_weights=accumulated_mc_weights_np if use_mc_weights else None,
                    save_path=self.plotting_dirs["scores"],
                    save_postfix=_save_postfix,
                )

        self.log_artifacts()
        self.reset()

        return True


class SigBkgMulticlassTrackerBase(Tracker):
    """Base class for multiclass signal/background trackers.

    Provides shared functionality for multiclass classification tracking
    including significance logging, class label management, and common
    accumulator setup.

    Subclasses must implement `compute` and `plot` methods.
    """

    def __init__(
        self,
        experiment_conf: DictConfig,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        plotting_conf: DictConfig,
        tracker_path: str,
        significance_conf: DictConfig | None = None,
    ) -> None:
        super().__init__(experiment_conf, tracker_path)

        self.dataset_conf = dataset_conf
        self.model_conf = model_conf
        self.plotting_conf = plotting_conf
        self.significance_conf = significance_conf

        self._max_events = 10**7

        self.num_classes = len(self.dataset_conf.classes)

        self._class_labels: dict[str, int] | None = None

        self.accumulated_true: list[torch.Tensor] = []
        self.accumulated_pred: list[torch.Tensor] = []
        self.accumulated_logits: list[torch.Tensor] = []
        self.accumulated_mc_weights: list[torch.Tensor] = []

        self.tsne_pca_X: list[torch.Tensor] = []
        self.tsne_pca_y_true: list[torch.Tensor] = []
        self.tsne_pca_y_pred: list[torch.Tensor] = []

        self.f1 = MulticlassF1Score(num_classes=self.num_classes, average="none")

        self.current_events = 0

        # Per-stage weight scale: mc_weights get multiplied by total_piles / stage_piles
        # so that significance yields reflect the full generated sample (full lumi),
        # not just the fraction of piles used for val/test.
        self._stage_weight_scales = self._compute_stage_weight_scales()

    @staticmethod
    def _compute_stage_weight_scales_from(data_dir: str | None, stage_split_piles: Any) -> dict[str, float]:
        if not data_dir:
            logging.warning("ANALYSIS_ML_DATA_DIR not set; significance will not be pile-scaled.")
            return {}

        total_piles = len(glob.glob(os.path.join(data_dir, "**", "*.hdf5"), recursive=True))
        if total_piles == 0:
            logging.warning("No hdf5 piles found in %s; significance will not be pile-scaled.", data_dir)
            return {}

        scales: dict[str, float] = {}
        for stage, n in dict(stage_split_piles).items():
            if not isinstance(n, int) or n <= 0:
                logging.warning("Stage '%s' has non-integer/zero piles (%r); no pile-scaling applied.", stage, n)
                continue
            scales[str(stage)] = total_piles / n
        return scales

    def _compute_stage_weight_scales(self) -> dict[str, float]:
        data_dir = os.environ.get("ANALYSIS_ML_DATA_DIR", "")
        stage_split_piles = self.dataset_conf.get("stage_split_piles", {})
        scales = self._compute_stage_weight_scales_from(data_dir, stage_split_piles)
        if scales:
            logging.info(
                "Significance weight scales (total/stage): %s",
                {k: round(v, 3) for k, v in scales.items()},
            )
        return scales

    def reset(self) -> None:
        self.accumulated_true.clear()
        self.accumulated_pred.clear()
        self.accumulated_logits.clear()
        self.accumulated_mc_weights.clear()

        self.tsne_pca_X.clear()
        self.tsne_pca_y_true.clear()
        self.tsne_pca_y_pred.clear()

        self.f1.reset()

        self.current_events = 0

    @property
    def class_labels(self) -> dict[str, int]:
        if self._class_labels is None:
            raise RuntimeError("Class labels have not been set.")
        return self._class_labels

    def _set_class_labels(self, reports: dict[str, Any]) -> None:
        self._class_labels = reports.get("class_labels", None)
        if self._class_labels is None:
            raise RuntimeError("Class labels are not provided in the reports.")

    @property
    def plotting_dirs(self) -> dict[str, str]:
        return {
            "roc": f"{self.base_dir}/roc/",
            "confmat": f"{self.base_dir}/confmat/",
            "scores": f"{self.base_dir}/score/",
            "custom_scores": f"{self.base_dir}/custom_score/",
            "significance": f"{self.base_dir}/significance/",
        }

    def calculate_cm(self, y_true: torch.Tensor, y_pred: torch.Tensor) -> np.ndarray:
        cm = MulticlassConfusionMatrix(self.num_classes)
        return self.to_int64_numpy(cm(torch.argmax(y_pred, dim=1), y_true))

    def _log_significance(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        mc_weights: np.ndarray,
        stage: str,
        save_postfix: str,
        do_plot: bool = True,
    ) -> None:
        """Compute and log significance metrics to MLflow with plots.

        Parameters
        ----------
        predictions : np.ndarray
            Softmax predictions, shape `(n_events, n_classes)`.
        labels : np.ndarray
            True class labels, shape `(n_events,)`.
        mc_weights : np.ndarray
            MC weights per event, shape `(n_events,)`. These are scaled
            internally by `total_piles / stage_piles` so the computed Z
            reflects the expected full-lumi yield.
        stage : str
            Training stage name (e.g., "train", "val", "test").
        save_postfix : str
            Suffix for saved plot filenames.
        do_plot : bool
            If True, also emit the significance summary plot. Scalars are
            always logged to MLflow regardless of this flag.
        """
        if self.significance_conf is None:
            return

        scale = self._stage_weight_scales.get(stage, 1.0)
        scaled_weights = mc_weights * scale if scale != 1.0 else mc_weights

        for name, sig_def in self.significance_conf.items():
            sig_classes = list(sig_def.signal)
            bkg_classes = list(sig_def.background)

            sig_indices = [self.class_labels[c] for c in sig_classes if c in self.class_labels]
            bkg_indices = [self.class_labels[c] for c in bkg_classes if c in self.class_labels]

            if not sig_indices or not bkg_indices:
                logging.warning("Skipping significance '%s': missing classes in labels.", name)
                continue

            scores = compute_signal_score(predictions, sig_indices, bkg_indices)
            is_signal = np.isin(labels, sig_indices)

            scan_result = scan_significance(scores, scaled_weights, is_signal)
            self.module.log(f"{stage}_significance_max_{str(name)}", scan_result.max_significance)

            binned_result = binned_significance(scores, scaled_weights, is_signal, n_bins=10)
            self.module.log(f"{stage}_significance_integrated_{str(name)}", binned_result.integrated_significance)

            if not do_plot:
                continue

            plot_significance_summary(
                scan_result.thresholds,
                scan_result.significances,
                scan_result.max_significance,
                scan_result.optimal_threshold,
                binned_result.integrated_significance,
                binned_result.bin_centers,
                binned_result.bin_significances,
                name,
                save_path=self.plotting_dirs["significance"],
                save_postfix=save_postfix,
            )


class SigBkgMulticlassClassifierTracker(SigBkgMulticlassTrackerBase):
    def __init__(
        self,
        experiment_conf: DictConfig,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        plotting_conf: DictConfig,
        tracker_path: str,
        significance_conf: DictConfig | None = None,
    ) -> None:
        super().__init__(experiment_conf, dataset_conf, model_conf, plotting_conf, tracker_path, significance_conf)
        self.batch_handler = FlatBatchHandler()

    @torch.no_grad()
    def compute(self, batch: WeightedBatchType, stage: str) -> bool:
        self.stage, self.current_epoch = stage, self.module.current_epoch

        unpacked = self.batch_handler.unpack(batch)
        X, y_true, mc_weights, reports = unpacked.X, unpacked.y, unpacked.w, unpacked.reports

        if (self.current_epoch == 0 and self.current_events == 0) or self.stage == "test" or self._class_labels is None:
            self._set_class_labels(reports)

        if not self.validate_compute():
            return False

        if self.current_events >= self._max_events:
            return False

        y_true = y_true.cpu()
        mc_weights = mc_weights.cpu()

        y_pred_logits = self.module(X).detach()
        y_pred = torch.softmax(y_pred_logits, dim=1).cpu()

        if self.current_events == 0:
            self.tsne_pca_X.append(X.detach().cpu())
            self.tsne_pca_y_pred.append(torch.argmax(y_pred, dim=1))
            self.tsne_pca_y_true.append(y_true)

        self.accumulated_logits.append(y_pred_logits.cpu())
        self.accumulated_true.append(y_true)
        self.accumulated_pred.append(y_pred)
        self.accumulated_mc_weights.append(mc_weights)

        self.f1.update(y_pred, y_true)

        self.current_events += X.shape[0]

        return True

    def plot(self, stage: str) -> bool:
        if not self.validate_compute():
            self.reset()
            return False

        do_plot = self.validate_plot()

        f1 = self.f1.compute()

        if self.has_class_weights:
            weights = self.get_class_weights_tensor(stage, dtype=f1.dtype).to(f1.device)
        else:
            weights = torch.ones_like(f1)

        weighted_f1 = torch.mean(f1 * weights).item()

        self.module.log(f"{stage}_F1", weighted_f1)

        accumulated_true = torch.cat(self.accumulated_true)
        accumulated_pred = torch.cat(self.accumulated_pred)
        np_accumulated_logits = self.to_float32_numpy(torch.cat(self.accumulated_logits))
        np_accumulated_mc_weights = self.to_float32_numpy(torch.cat(self.accumulated_mc_weights))

        np_accumulated_true = self.to_int64_numpy(accumulated_true)
        np_accumulated_pred = self.to_float32_numpy(accumulated_pred)

        save_postfix = self.get_save_postfix(stage)

        # Log significance scalars every compute epoch; plot only on plot epochs.
        self._log_significance(
            np_accumulated_pred,
            np_accumulated_true,
            np_accumulated_mc_weights,
            stage,
            save_postfix,
            do_plot=do_plot,
        )

        if not do_plot:
            self.reset()
            return False

        hep.style.use(hep.style.ATLAS)

        if not self.plotting_conf.get("disable_projections", True):
            tsne_pca_X = self.to_float32_numpy(torch.cat(self.tsne_pca_X))
            tsne_pca_y_true = self.to_float32_numpy(torch.cat(self.tsne_pca_y_true))
            tsne_pca_y_pred = self.to_float32_numpy(torch.cat(self.tsne_pca_y_pred))

        cm = self.calculate_cm(accumulated_true, accumulated_pred)

        plot_multiclass_confusion_matrix(
            cm,
            self.class_labels,
            save_path=self.plotting_dirs["confmat"],
            save_postfix=save_postfix,
        )
        plot_multiclass_model_score(
            np_accumulated_pred,
            self.class_labels,
            save_path=self.plotting_dirs["scores"],
            save_postfix=save_postfix,
            is_softmax=True,
        )
        plot_multiclass_model_score(
            np_accumulated_logits,
            self.class_labels,
            save_path=self.plotting_dirs["scores"],
            save_postfix=save_postfix,
            is_softmax=False,
        )
        if not self.plotting_conf.get("disable_projections", True):
            for pca_tsne in [True, False]:
                plot_multiclass_tsne_pca(
                    tsne_pca_X,
                    tsne_pca_y_pred,
                    tsne_pca_y_true,
                    self.class_labels,
                    save_path=self.plotting_dirs["scores"],
                    save_postfix=save_postfix,
                    use_pca=pca_tsne,
                )
        # Always produce per-class ROC curves
        plot_multiclass_one_vs_rest_roc(
            np_accumulated_pred,
            np_accumulated_true,
            self.class_labels,
            save_path=self.plotting_dirs["roc"],
            save_postfix=save_postfix,
        )
        plot_multiclass_discriminant(
            np_accumulated_pred,
            self.class_labels,
            save_path=self.plotting_dirs["scores"],
            save_postfix=save_postfix,
        )
        plot_multiclass_one_vs_rest_score(
            np_accumulated_pred,
            np_accumulated_true,
            self.class_labels,
            save_path=self.plotting_dirs["scores"],
            save_postfix=save_postfix,
        )
        plot_multiclass_discriminant_one_vs_rest(
            np_accumulated_pred,
            np_accumulated_true,
            self.class_labels,
            save_path=self.plotting_dirs["scores"],
            save_postfix=save_postfix,
        )

        # Optional grouped outputs when dataset defines groups
        custom_groups = None
        if "custom_groups" in self.dataset_conf:
            custom_groups = self.dataset_conf.custom_groups
        elif "scores" in self.dataset_conf:
            custom_groups = self.dataset_conf.scores

        if custom_groups:
            if self.class_labels is None:
                raise RuntimeError("Class labels are not set; cannot compute custom group plots.")
            name_to_idx: dict[str, int] = self.class_labels
            group_indices: dict[str, list[int]] = {}
            for gname, members in dict(custom_groups).items():
                idxs = [name_to_idx[m] for m in list(members) if m in name_to_idx]
                if len(idxs) > 0:
                    group_indices[str(gname)] = idxs

            if len(group_indices) > 0:
                plot_multiclass_group_score(
                    np_accumulated_pred,
                    np_accumulated_true,
                    group_indices,
                    save_path=self.plotting_dirs["custom_scores"],
                    save_postfix=save_postfix,
                )
                plot_multiclass_group_discriminant(
                    np_accumulated_pred,
                    np_accumulated_true,
                    group_indices,
                    save_path=self.plotting_dirs["custom_scores"],
                    save_postfix=save_postfix,
                )

        # Optional per-group OVR from plotting config
        if "custom_groups" in self.plotting_conf:
            for gname, members in self.plotting_conf.custom_groups.items():
                members_list = list(members)
                plot_group_one_vs_rest_score(
                    np_accumulated_pred,
                    np_accumulated_true,
                    self.class_labels,
                    gname,
                    members_list,
                    save_path=self.plotting_dirs["scores"],
                    save_postfix=save_postfix,
                )
                plot_group_one_vs_rest_roc(
                    np_accumulated_pred,
                    np_accumulated_true,
                    self.class_labels,
                    gname,
                    members_list,
                    save_path=self.plotting_dirs["roc"],
                    save_postfix=save_postfix,
                )
                plot_group_one_vs_rest_discriminant(
                    np_accumulated_pred,
                    np_accumulated_true,
                    self.class_labels,
                    gname,
                    members_list,
                    save_path=self.plotting_dirs["scores"],
                    save_postfix=save_postfix,
                )

        self.log_artifacts()
        self.reset()

        return True


class JaggedSigBkgClassifierTracker(Tracker):
    def __init__(
        self,
        experiment_conf: DictConfig,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        plotting_conf: DictConfig,
        tracker_path: str,
    ) -> None:
        super().__init__(experiment_conf, tracker_path)

        self.batch_handler = JaggedBatchHandler()
        self.dataset_conf = dataset_conf
        self.model_conf = model_conf
        self.plotting_conf = plotting_conf

        self._max_events = 10**7

        self.sig_label: int
        self.bkg_label: int

        self.roc_metric = BinaryROC(thresholds=None)
        self.prc_metric = BinaryPrecisionRecallCurve(thresholds=None)
        self.auroc_metric = BinaryAUROC(thresholds=None)
        self.auprc_metric = BinaryAveragePrecision(thresholds=None)
        self.bcm = BinaryConfusionMatrix()

        self.accumulated_true: list[torch.Tensor] = []
        self.accumulated_pred: list[torch.Tensor] = []
        self.accumulated_logit_pred: list[torch.Tensor] = []
        self.accumulated_mc_weights: list[torch.Tensor] = []

        self.current_events = 0

    def reset(self) -> None:
        self.roc_metric.reset()
        self.prc_metric.reset()
        self.auroc_metric.reset()
        self.auprc_metric.reset()
        self.bcm.reset()

        self.accumulated_true.clear()
        self.accumulated_pred.clear()
        self.accumulated_logit_pred.clear()
        self.accumulated_mc_weights.clear()

        self.current_events = 0

    @property
    def plotting_dirs(self) -> dict[str, str]:
        return {
            "roc": f"{self.base_dir}/roc/",
            "confmat": f"{self.base_dir}/confmat/",
            "scores": f"{self.base_dir}/score/",
        }

    def calculate_roc(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        fpr, tpr, _ = self.roc_metric(y_pred, y_true)
        fpr, tpr = self.to_float32_numpy(fpr), self.to_float32_numpy(tpr)

        return fpr, tpr

    def calulate_prc(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        precision, recall, _ = self.prc_metric(y_pred, y_true)
        precision, recall = self.to_float32_numpy(precision), self.to_float32_numpy(recall)

        return precision, recall

    def calculate_bcm(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> np.ndarray:
        bcm = self.bcm(y_pred, y_true)
        bcm = self.to_int64_numpy(bcm)

        return bcm

    @torch.no_grad()
    def compute(self, batch: FullWeightedBatchType, stage: str) -> bool:
        self.stage, self.current_epoch = stage, self.module.current_epoch

        if not self.validate_compute():
            return False

        if self.current_events >= self._max_events:
            return False

        reports = batch[-1]

        events = self.batch_handler.unpack(batch, "events")

        if events.y is None or events.w is None:
            raise ValueError("y or w is None!")

        if "signal" not in reports["class_labels"] or "background" not in reports["class_labels"]:
            logging.warning("Expected 'signal' and 'background' labels in class_labels, but they are missing.")
            return False

        self.sig_label = reports["class_labels"]["signal"]
        self.bkg_label = reports["class_labels"]["background"]

        if reports["is_varlen"]:
            inputs = self.module.prepare_varlen_inputs(batch)  # type: ignore[operator]
            culens, culens_perm, max_len = inputs.culens, inputs.culens_perm, inputs.max_len
        else:
            inputs = self.module.prepare_padded_inputs(batch)  # type: ignore[operator]
            culens, culens_perm, max_len = None, None, None

        y_pred_logits = self.module(
            inputs.X_events,
            inputs.Xs,
            valid=inputs.valid,
            culens=culens,
            culens_perm=culens_perm,
            max_len=max_len,
        )
        y_pred_logits = y_pred_logits.detach().squeeze()

        y_pred = torch.sigmoid(y_pred_logits)

        y_true = events.y.long()

        y_pred_cpu = y_pred.cpu()
        y_true_cpu = y_true.cpu()

        self.accumulated_true.append(y_true_cpu)
        self.accumulated_pred.append(y_pred_cpu)
        self.accumulated_logit_pred.append(y_pred_logits.cpu())
        self.accumulated_mc_weights.append(events.w.cpu())

        self.auroc_metric.update(y_pred_cpu, y_true_cpu)
        self.auprc_metric.update(y_pred_cpu, y_true_cpu)

        self.current_events += inputs.X_events.shape[0]  # type: ignore[union-attr]

        return True

    def plot(self, stage: str) -> bool:
        if self.validate_compute():
            auroc = self.auroc_metric.compute().item()
            auprc = self.auprc_metric.compute().item()

            self.module.log(f"{stage}_auroc", auroc)
            self.module.log(f"{stage}_auprc", auprc)

        if not self.validate_plot():
            self.reset()
            return False

        hep.style.use(hep.style.ATLAS)

        accumulated_true = torch.cat(self.accumulated_true)
        accumulated_pred = torch.cat(self.accumulated_pred)
        accumulated_logit_pred = torch.cat(self.accumulated_logit_pred)
        accumulated_mc_weights = torch.cat(self.accumulated_mc_weights)

        self.accumulated_true.clear()
        self.accumulated_pred.clear()
        self.accumulated_logit_pred.clear()
        self.accumulated_mc_weights.clear()

        fpr, tpr = self.calculate_roc(accumulated_pred, accumulated_true)
        precision, recall = self.calulate_prc(accumulated_pred, accumulated_true)
        bcm = self.calculate_bcm(accumulated_pred, accumulated_true)

        save_postfix = self.get_save_postfix(stage)

        plot_binary_roc(
            fpr,
            tpr,
            auroc,
            save_path=self.plotting_dirs["roc"],
            save_postfix=save_postfix,
        )
        plot_binary_bkg_rej_vs_sig_eff(
            fpr,
            tpr,
            save_path=self.plotting_dirs["roc"],
            save_postfix=save_postfix,
        )
        plot_binary_precision_recall(
            precision,
            recall,
            auprc,
            save_path=self.plotting_dirs["roc"],
            save_postfix=save_postfix,
        )
        plot_binary_confusion_matrix(
            bcm,
            self.sig_label,
            self.bkg_label,
            save_path=self.plotting_dirs["confmat"],
            save_postfix=save_postfix,
        )

        accumulated_true_np = self.to_int64_numpy(accumulated_true)
        accumulated_pred_np = self.to_float32_numpy(accumulated_pred)
        accumulated_logit_pred_np = self.to_float32_numpy(accumulated_logit_pred)
        accumulated_mc_weights_np = self.to_float32_numpy(accumulated_mc_weights)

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

                _save_postfix = f"{score_type}_{save_postfix}"

                if use_sigmoid:
                    _save_postfix += "_sigmoid"

                plot_binary_model_score(
                    score,
                    accumulated_true_np,
                    self.sig_label,
                    self.bkg_label,
                    n_bins=plot_conf.n_bins,
                    density=use_density,
                    mc_weights=accumulated_mc_weights_np if use_mc_weights else None,
                    save_path=self.plotting_dirs["scores"],
                    save_postfix=_save_postfix,
                )

        self.log_artifacts()
        self.reset()

        return True


class JaggedSigBkgMulticlassClassifierTracker(SigBkgMulticlassTrackerBase):
    """Multiclass classifier tracker for jagged batches.

    Handles `FullWeightedBatchType` inputs with variable-length sequences
    for multiclass signal/background classification.
    """

    def __init__(
        self,
        experiment_conf: DictConfig,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        plotting_conf: DictConfig,
        tracker_path: str,
        significance_conf: DictConfig | None = None,
    ) -> None:
        super().__init__(experiment_conf, dataset_conf, model_conf, plotting_conf, tracker_path, significance_conf)
        self.batch_handler = JaggedBatchHandler()

    @torch.no_grad()
    def compute(self, batch: FullWeightedBatchType, stage: str) -> bool:
        self.stage, self.current_epoch = stage, self.module.current_epoch

        if not self.validate_compute():
            return False

        if self.current_events >= self._max_events:
            return False

        reports = batch[-1]
        if self._class_labels is None:
            self._set_class_labels(reports)

        events = self.batch_handler.unpack(batch, "events")
        if events.y is None:
            raise RuntimeError("'events' dataset must provide y!")

        y_true = events.y.cpu()
        mc_weights = events.w.cpu() if events.w is not None else torch.ones_like(y_true, dtype=torch.float32)

        if reports["is_varlen"]:
            inputs = self.module.prepare_varlen_inputs(batch)  # type: ignore[operator]
            culens, culens_perm, max_len = inputs.culens, inputs.culens_perm, inputs.max_len
        else:
            inputs = self.module.prepare_padded_inputs(batch)  # type: ignore[operator]
            culens, culens_perm, max_len = None, None, None

        y_pred_logits = self.module(
            inputs.X_events,
            inputs.Xs,
            valid=inputs.valid,
            culens=culens,
            culens_perm=culens_perm,
            max_len=max_len,
        ).detach()
        y_pred = torch.softmax(y_pred_logits, dim=1).cpu()

        if self.current_events == 0:
            self.tsne_pca_X.append(inputs.X_events.detach().cpu())
            self.tsne_pca_y_pred.append(torch.argmax(y_pred, dim=1))
            self.tsne_pca_y_true.append(y_true)

        self.accumulated_logits.append(y_pred_logits.cpu())
        self.accumulated_true.append(y_true)
        self.accumulated_pred.append(y_pred)
        self.accumulated_mc_weights.append(mc_weights)

        self.f1.update(y_pred, y_true)

        self.current_events += inputs.X_events.shape[0]

        return True

    def plot(self, stage: str) -> bool:
        if not self.validate_compute():
            self.reset()
            return False

        do_plot = self.validate_plot()

        f1 = self.f1.compute()

        if self.has_class_weights:
            weights = self.get_class_weights_tensor(stage, dtype=f1.dtype).to(f1.device)
        else:
            weights = torch.ones_like(f1)

        weighted_f1 = torch.mean(f1 * weights).item()

        self.module.log(f"{stage}_F1", weighted_f1)

        accumulated_true = torch.cat(self.accumulated_true)
        accumulated_pred = torch.cat(self.accumulated_pred)
        np_accumulated_logits = self.to_float32_numpy(torch.cat(self.accumulated_logits))
        np_accumulated_mc_weights = self.to_float32_numpy(torch.cat(self.accumulated_mc_weights))

        np_accumulated_true = self.to_int64_numpy(accumulated_true)
        np_accumulated_pred = self.to_float32_numpy(accumulated_pred)

        save_postfix = self.get_save_postfix(stage)

        # Log significance scalars every compute epoch; plot only on plot epochs.
        self._log_significance(
            np_accumulated_pred,
            np_accumulated_true,
            np_accumulated_mc_weights,
            stage,
            save_postfix,
            do_plot=do_plot,
        )

        if not do_plot:
            self.reset()
            return False

        hep.style.use(hep.style.ATLAS)

        if not self.plotting_conf.get("disable_projections", True):
            tsne_pca_X = self.to_float32_numpy(torch.cat(self.tsne_pca_X))
            tsne_pca_y_true = self.to_float32_numpy(torch.cat(self.tsne_pca_y_true))
            tsne_pca_y_pred = self.to_float32_numpy(torch.cat(self.tsne_pca_y_pred))

        cm = self.calculate_cm(accumulated_true, accumulated_pred)

        plot_multiclass_confusion_matrix(
            cm,
            self.class_labels,
            save_path=self.plotting_dirs["confmat"],
            save_postfix=save_postfix,
        )
        plot_multiclass_model_score(
            np_accumulated_pred,
            self.class_labels,
            save_path=self.plotting_dirs["scores"],
            save_postfix=save_postfix,
            is_softmax=True,
        )
        plot_multiclass_model_score(
            np_accumulated_logits,
            self.class_labels,
            save_path=self.plotting_dirs["scores"],
            save_postfix=save_postfix,
            is_softmax=False,
        )
        if not self.plotting_conf.get("disable_projections", True):
            for pca_tsne in [True, False]:
                plot_multiclass_tsne_pca(
                    tsne_pca_X,
                    tsne_pca_y_pred,
                    tsne_pca_y_true,
                    self.class_labels,
                    save_path=self.plotting_dirs["scores"],
                    save_postfix=save_postfix,
                    use_pca=pca_tsne,
                )
        # Always produce per-class ROC curves
        plot_multiclass_one_vs_rest_roc(
            np_accumulated_pred,
            np_accumulated_true,
            self.class_labels,
            save_path=self.plotting_dirs["roc"],
            save_postfix=save_postfix,
        )
        plot_multiclass_discriminant(
            np_accumulated_pred,
            self.class_labels,
            save_path=self.plotting_dirs["scores"],
            save_postfix=save_postfix,
        )
        plot_multiclass_one_vs_rest_score(
            np_accumulated_pred,
            np_accumulated_true,
            self.class_labels,
            save_path=self.plotting_dirs["scores"],
            save_postfix=save_postfix,
        )
        plot_multiclass_discriminant_one_vs_rest(
            np_accumulated_pred,
            np_accumulated_true,
            self.class_labels,
            save_path=self.plotting_dirs["scores"],
            save_postfix=save_postfix,
        )

        # Optional grouped outputs when dataset defines groups
        groups_cfg = None
        if "custom_groups" in self.dataset_conf:
            groups_cfg = self.dataset_conf.custom_groups
        elif "scores" in self.dataset_conf:
            groups_cfg = self.dataset_conf.scores

        if not groups_cfg and "custom_groups" in self.plotting_conf:
            groups_cfg = self.plotting_conf.custom_groups

        if groups_cfg:
            name_to_idx = self.class_labels
            group_indices = {}
            for gname, members in dict(groups_cfg).items():
                idxs = [name_to_idx[m] for m in list(members) if m in name_to_idx]
                if len(idxs) > 0:
                    group_indices[str(gname)] = idxs

            if len(group_indices) > 0:
                plot_multiclass_group_score(
                    np_accumulated_pred,
                    np_accumulated_true,
                    group_indices,
                    save_path=self.plotting_dirs["custom_scores"],
                    save_postfix=save_postfix,
                )
                plot_multiclass_group_discriminant(
                    np_accumulated_pred,
                    np_accumulated_true,
                    group_indices,
                    save_path=self.plotting_dirs["custom_scores"],
                    save_postfix=save_postfix,
                )

        self.log_artifacts()
        self.reset()

        return True
