from abc import abstractmethod
from typing import Any

import torch
from f9columnar.hdf5_dataloader import WeightedBatchType
from omegaconf import DictConfig
from torchmetrics.classification import BinaryAccuracy

from seesawml.fakes.models.crack_veto_model import get_crack_veto_model
from seesawml.fakes.models.loss import DensityRatio, DensityRatioLoss
from seesawml.fakes.utils import Reweighter, sample_subtraction_weights
from seesawml.models.ensembles import StackedEnsembleNetWrapper, _bernoulli_entropy
from seesawml.models.nn_modules import BaseEventsLightningModule
from seesawml.models.tracker import Tracker
from seesawml.models.utils import build_network
from seesawml.utils.batches import unpack_weighted_batch


class FakesNNClassifier(BaseEventsLightningModule):
    def __init__(
        self,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        run_name: str | None = None,
        tracker: Tracker | None = None,
    ) -> None:
        super().__init__(dataset_conf, model_conf, run_name, tracker)

        self.model_conf = model_conf
        model, self.model_name, selection = build_network(dataset_conf, model_conf, run_name)

        self.has_ensemble = False
        ensemble_config = model_conf.architecture_config.get("ensemble", None)

        self.mc_norm_sigma = self.training_conf.get("mc_norm_sigma", 0.0)
        # Poisson bootstrap: multiply per-event weights by Poisson(1) draws independently
        # per ensemble member during training - this is the Bayesian bootstrap — each member
        # effectively trains on a different resampled dataset
        self.poisson_bootstrap: bool = self.training_conf.get("poisson_bootstrap", False)

        # diversity regularization: penalize low variance across ensemble channels
        # to prevent channel collapse during joint optimization
        diversity_lambda = self.training_conf.get("diversity_lambda", None)
        self.diversity_lambda: float
        if diversity_lambda is not None:
            self.diversity_lambda = diversity_lambda
        else:
            self.diversity_lambda = 0.0

        if model_conf.architecture_config.model == "EnsembleNet":
            self.has_ensemble = True
        elif ensemble_config is not None:
            loss_name = model_conf.training_config.loss
            if loss_name != "bce":
                raise ValueError("Ensemble is only supported for BCE loss!")

            if model_conf.architecture_config.output_dim is None:
                raise ValueError("Backbone output dimension must be specified for ensemble!")

            model = StackedEnsembleNetWrapper(
                model,
                backbone_output_dim=model_conf.architecture_config.output_dim,
                use_log_var=False,
                **ensemble_config,
            )
            self.has_ensemble = True

        self.loss_func = DensityRatioLoss(
            self.training_conf["loss"],
            class_weight=None,
            w_lambda=self.training_conf.get("w_lambda", None),
            ess_lambda=self.training_conf.get("ess_lambda", None),
        )

        if dataset_conf.get("crack_veto", False):
            crack_veto_model = get_crack_veto_model(dataset_conf, selection)

            if model_conf.architecture_config.get("compile", False):
                compile_kwargs = model_conf.architecture_config.get("compile_kwargs", {})
                crack_veto_model.compile(**compile_kwargs)

            self.model = torch.nn.Sequential(crack_veto_model, model)
        else:
            self.model = model

        self.binary_acc = BinaryAccuracy()

    def get_batch_size(self, batch):
        X, _, _, _, _ = unpack_weighted_batch(batch)
        if X is None:
            return 0
        return X.size()[0]

    @abstractmethod
    def get_accuracy(self, y_hat: torch.Tensor, batch: WeightedBatchType) -> torch.Tensor:
        pass

    def forward(self, X: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return self.model(X)

    @torch.no_grad()
    def _log_ratio_stats(self, y_hat: torch.Tensor, batch: WeightedBatchType, stage: str) -> None:
        batch_size = self.get_batch_size(batch)

        if self.has_ensemble:
            logits = y_hat.squeeze(-1)  # (channels, batch)
            f_median = torch.median(logits, dim=0).values

            # compute quantiles in log-space, then exp - avoids inf when logits are large
            log_r_median = torch.median(logits, dim=0).values
            log_r_lo = torch.quantile(logits, 0.16, dim=0)
            log_r_hi = torch.quantile(logits, 0.84, dim=0)

            r_median = torch.exp(log_r_median)
            r_lo = torch.exp(log_r_lo)
            r_hi = torch.exp(log_r_hi)

            logits_for_stats = f_median
            log_r = f_median
        else:
            logits_for_stats = y_hat
            log_r = y_hat

        # log-space ESS: avoids overflow in exp
        log_ess = 2 * torch.logsumexp(log_r, dim=0) - torch.logsumexp(2 * log_r, dim=0)
        ess = torch.exp(log_ess)

        self.log(f"{stage}_ess", ess, batch_size=batch_size)

        self.log(f"{stage}_mean_r", torch.mean(logits_for_stats), batch_size=batch_size)
        self.log(f"{stage}_std_r", torch.std(logits_for_stats), batch_size=batch_size)

        self.log(f"{stage}_max_r", torch.max(logits_for_stats), batch_size=batch_size)
        self.log(f"{stage}_min_r", torch.min(logits_for_stats), batch_size=batch_size)

        if self.has_ensemble:
            # ensemble spread statistics (all mean-aggregated over events)
            self.log(f"{stage}_mean_r_ensemble", torch.mean(r_median), batch_size=batch_size)
            self.log(f"{stage}_r_lo_ensemble", torch.mean(r_lo), batch_size=batch_size)
            self.log(f"{stage}_r_hi_ensemble", torch.mean(r_hi), batch_size=batch_size)

            # mean relative band width: (p84 - p16) / median, averaged over events
            rel_band = torch.mean((r_hi - r_lo) / (r_median + 1e-9))
            self.log(f"{stage}_rel_band_r", rel_band, batch_size=batch_size)

            # aleatoric / epistemic decomposition via mutual information
            p_k = torch.sigmoid(logits)  # (channels, batch)
            p_bar = torch.mean(p_k, dim=0)  # (batch,)
            H_total = _bernoulli_entropy(p_bar)
            H_aleatoric = torch.mean(_bernoulli_entropy(p_k), dim=0)
            H_epistemic = H_total - H_aleatoric

            self.log(f"{stage}_H_total", torch.mean(H_total), batch_size=batch_size)
            self.log(f"{stage}_H_aleatoric", torch.mean(H_aleatoric), batch_size=batch_size)
            self.log(f"{stage}_H_epistemic", torch.mean(H_epistemic), batch_size=batch_size)

            # fraction of total uncertainty that is irreducible (class overlap)
            # high values (~1) mean the two distributions genuinely overlap,
            # low values mean the ensemble members disagree (model uncertainty)
            aleatoric_fraction = H_aleatoric / (H_total + 1e-8)
            self.log(f"{stage}_aleatoric_frac", torch.mean(aleatoric_fraction), batch_size=batch_size)


class NumDenClassifier(FakesNNClassifier):
    def __init__(
        self,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        run_name: str | None = None,
        tracker: Tracker | None = None,
    ) -> None:
        super().__init__(dataset_conf, model_conf, run_name, tracker)

    def get_accuracy(self, y_hat: torch.Tensor, batch: WeightedBatchType) -> torch.Tensor:
        _, y, _, _, _ = unpack_weighted_batch(batch)
        if y is None:
            raise ValueError("y is None, cannot compute accuracy!")

        if self.has_ensemble:
            y_hat = y_hat.mean(dim=0).squeeze(-1)  # (channels, batch, 1) -> (batch,)

        return self.binary_acc(y_hat, y)

    def get_loss(self, batch: WeightedBatchType, stage: str | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        X, y, w, _, reports = unpack_weighted_batch(batch)

        if X is None or y is None:
            raise ValueError("X or y is None, cannot compute loss!")

        if reports["use_data"] is False or reports["use_mc"] is False:
            raise RuntimeError("Invalid data/mc configuration!")

        y_hat = self(X)

        if not self.has_ensemble:
            y_hat = y_hat.flatten()

        # MC normalization variation: each member sees a different global MC scale,
        # sampled from LogNormal(0, mc_norm_sigma)
        # this encodes the uncertainty on the MC normalization into the ensemble spread
        # mc_norm_sigma = log(1.1) ~ 0.0953 corresponds to a +-10% normalization uncertainty
        if self.has_ensemble and self.training and w is not None and self.mc_norm_sigma > 0.0:
            channels = y_hat.shape[0]
            w = w.unsqueeze(0).expand(channels, -1)
            mc_mask = (y == 0).unsqueeze(0)  # (1, batch); MC events have label 0
            log_scales = torch.randn(channels, 1, device=w.device) * self.mc_norm_sigma
            mc_scales = torch.exp(log_scales).expand(channels, w.shape[1])
            w = torch.where(mc_mask, w * mc_scales, w)

        if self.has_ensemble and self.training and self.poisson_bootstrap and w is not None:
            channels = y_hat.shape[0]
            if w.dim() == 1:
                w = w.unsqueeze(0).expand(channels, -1)

            w = w * torch.poisson(torch.ones_like(w))

        loss = self.loss_func(y_hat, y, w)

        if self.has_ensemble and self.training and self.diversity_lambda > 0.0:
            logits = y_hat.squeeze(-1)  # (channels, batch)
            var = torch.var(logits, dim=0)
            diversity_loss = -self.diversity_lambda * torch.mean(torch.log(var / (var + 1) + 1e-8))
            loss = loss + diversity_loss

        stage = "train" if self.training else "val"
        self._log_ratio_stats(y_hat, batch, stage)

        return loss, y_hat

    def on_validation_epoch_end(self) -> None:
        super().on_validation_epoch_end()

        if self.tracker:
            chi2_data, chi2_mc = self.tracker.get_binned_chi2()  # type: ignore[attr-defined]
            self.log("val_chi2_data", chi2_data)
            self.log("val_chi2_mc", chi2_mc)
            self.log("val_chi2", chi2_data + chi2_mc)


class RatioClassifier(FakesNNClassifier):
    def __init__(
        self,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        run_name: str | None = None,
        num_model: torch.nn.Module | None = None,
        den_model: torch.nn.Module | None = None,
        tracker: Tracker | None = None,
    ) -> None:
        super().__init__(dataset_conf, model_conf, run_name, tracker)

        self.density_ratio = DensityRatio(self.training_conf["loss"])
        self.reweighter = Reweighter(self.density_ratio)

        # quantile threshold for per-channel weight clipping during ratio training.
        self.weight_clip_quantile: float | None = self.training_conf.get("weight_clip_quantile", None)

        if num_model is not None:
            self.num_model = num_model.eval()

        if den_model is not None:
            self.den_model = den_model.eval()

    def state_dict(self) -> dict[str, Any]:  # type: ignore[override]
        return {k: v for k, v in super().state_dict().items() if k.startswith("model.")}

    def get_accuracy(self, y_hat: torch.Tensor, batch: WeightedBatchType) -> torch.Tensor:
        _, _, _, y_aux, _ = unpack_weighted_batch(batch)
        if y_aux is None:
            raise ValueError("y_aux is None, cannot compute accuracy!")

        return self.binary_acc(y_hat, y_aux)

    def get_loss(self, batch: WeightedBatchType, stage: str | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        X, _, w, y_lt, reports = unpack_weighted_batch(batch)

        if X is None or y_lt is None or w is None:
            raise ValueError("X, y_aux, or w is None, cannot compute loss!")

        if reports["use_loose"] is False or reports["use_tight"] is False:
            raise RuntimeError("Invalid loose/tight configuration!")

        if reports["use_data"] is True and reports["use_mc"] is False:
            is_data = True
        elif reports["use_data"] is False and reports["use_mc"] is True:
            is_data = False
        else:
            raise RuntimeError("Invalid data/mc configuration!")

        tight_mask = y_lt == 1.0
        tight_idx = torch.argwhere(tight_mask).flatten()
        tight = X[tight_mask]

        loose_mask = y_lt == 0.0
        loose_idx = torch.argwhere(loose_mask).flatten()
        loose = X[loose_mask]

        y_hat = self(X)

        if self.has_ensemble:
            channels = y_hat.shape[0]

            # per-member subtraction weights (channels, n_tight/loose)

            # during training each ratio-ensemble member k is paired with an
            # independently sampled subtraction-ensemble member, so all events
            # for ratio member k share the same subtraction network

            # during validation the mean logit across subtraction members is used
            w_sub_tight = sample_subtraction_weights(
                self.num_model,
                tight,
                channels,
                is_data=is_data,
                training=self.training,
            )  # (channels, n_tight)
            w_sub_loose = sample_subtraction_weights(
                self.den_model,
                loose,
                channels,
                is_data=is_data,
                training=self.training,
            )  # (channels, n_loose)

            w_tight_orig = w[tight_mask].unsqueeze(0).expand(channels, -1)  # (channels, n_tight)
            w_loose_orig = w[loose_mask].unsqueeze(0).expand(channels, -1)  # (channels, n_loose)

            w_full = torch.zeros(channels, X.shape[0], device=X.device)
            w_full[:, tight_idx] = w_sub_tight * w_tight_orig
            w_full[:, loose_idx] = w_sub_loose * w_loose_orig

            if self.training and self.poisson_bootstrap:
                w_full = w_full * torch.poisson(torch.ones_like(w_full))

            if self.training and self.weight_clip_quantile is not None:
                clip_vals = torch.quantile(w_full, self.weight_clip_quantile, dim=1, keepdim=True)
                w_full = torch.clamp(w_full, max=clip_vals)

            loss = self.loss_func(y_hat, y_lt, w_full)

            if self.training and self.diversity_lambda > 0.0:
                logits = y_hat.squeeze(-1)  # (channels, batch)
                var = torch.var(logits, dim=0)
                diversity_loss = -self.diversity_lambda * torch.mean(torch.log(var / (var + 1) + 1e-8))
                loss = loss + diversity_loss

        else:
            y_hat = y_hat.flatten()

            tight_res = self.reweighter.reweight_with_subtraction(self.num_model, tight, is_data=is_data)
            w[tight_idx] = tight_res.w.flatten() * w[tight_mask]

            loose_res = self.reweighter.reweight_with_subtraction(self.den_model, loose, is_data=is_data)
            w[loose_idx] = loose_res.w.flatten() * w[loose_mask]

            if self.training and self.weight_clip_quantile is not None:
                clip_val = torch.quantile(w, self.weight_clip_quantile)
                w = torch.clamp(w, max=clip_val)

            loss = self.loss_func(y_hat, y_lt, w)

        stage = "train" if self.training else "val"
        self._log_ratio_stats(y_hat, batch, stage)

        return loss, y_hat
