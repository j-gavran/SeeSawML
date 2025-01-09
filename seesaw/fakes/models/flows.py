from typing import Any

import normflows as nf
import torch
from omegaconf import DictConfig

from seesaw.fakes.hdf5_dataloader import WeightedBatchType
from seesaw.fakes.models.nn_modules import WeightedBatchLightningModule
from seesaw.fakes.trackers import Tracker


class FlowBuilder:
    def __init__(self, flow_type: str, model_conf: DictConfig) -> None:
        self.flow_type = flow_type
        self.model_conf = model_conf

    def build(self) -> nf.NormalizingFlow:
        if self.flow_type == "real_nvp":
            return self.make_real_nvp()
        elif self.flow_type == "maf":
            return self.make_maf()
        elif self.flow_type == "nsf":
            return self.make_nsf()
        else:
            raise NotImplementedError(f"Flow type {self.flow_type} not implemented!")

    def make_real_nvp(self) -> nf.NormalizingFlow:
        model_config = self.model_conf[self.flow_type]

        if model_config.input_dim % 2 != 0:
            raise ValueError("Input dimension must be even!")

        base = nf.distributions.base.DiagGaussian(model_config.input_dim)

        flows = []
        for i in range(model_config.num_flows):
            if i == 0:
                input_layers = [model_config.input_dim // 2] + model_config.layers_dim + [model_config.input_dim]
                param_map = nf.nets.MLP(input_layers, init_zeros=True)
            else:
                input_layers = [model_config.input_dim // 2] + model_config.layers_dim + [model_config.input_dim]
                param_map = nf.nets.MLP(input_layers, init_zeros=True)

            flows.append(nf.flows.AffineCouplingBlock(param_map))
            flows.append(nf.flows.Permute(model_config.input_dim, mode="swap"))

        return nf.NormalizingFlow(base, flows)

    def make_maf(self):
        model_config = self.model_conf[self.flow_type]

        base = nf.distributions.base.DiagGaussian(model_config.input_dim)

        flows = []
        for _ in range(model_config.num_flows):
            block = nf.flows.MaskedAffineAutoregressive(
                model_config.input_dim,
                model_config.hidden_dim,
                num_blocks=model_config.hidden_layers,
                use_batch_norm=model_config.get("use_batchnorm", False),
                dropout_probability=model_config.get("dropout", 0.0),
            )
            flows.append(block)

            if model_config.use_lu:
                flows.append(nf.flows.LULinearPermute(model_config.input_dim))
            else:
                flows.append(nf.flows.Permute(model_config.input_dim, mode="swap"))

        return nf.NormalizingFlow(base, flows)

    def make_nsf(self) -> nf.NormalizingFlow:
        model_config = self.model_conf[self.flow_type]

        base = nf.distributions.base.DiagGaussian(model_config.input_dim)

        flows = []
        for _ in range(model_config.num_flows):
            block = nf.flows.AutoregressiveRationalQuadraticSpline(
                model_config.input_dim,
                model_config.hidden_layers,
                model_config.hidden_dim,
                dropout_probability=model_config.get("dropout", 0.0),
                tail_bound=model_config.get("tail_bound", 5.0),
                num_bins=model_config.num_bins,
            )
            flows.append(block)

            if model_config.use_lu:
                flows.append(nf.flows.LULinearPermute(model_config.input_dim))
            else:
                flows.append(nf.flows.Permute(model_config.input_dim, mode="swap"))

        return nf.NormalizingFlow(base, flows)


class NormalizingFlow(WeightedBatchLightningModule):
    def __init__(
        self,
        dataset_conf: DictConfig,
        model_conf: DictConfig,
        training_conf: DictConfig,
        tracker: Tracker | None = None,
    ) -> None:
        super().__init__(dataset_conf, model_conf, training_conf, tracker)
        self._setup_norm()

        self.model = FlowBuilder(model_conf.flow_type, model_conf).build()

        self.save_hyperparameters(ignore=["tracker", "model"])

    def forward(self, X, reports: dict[str, Any] | None = None) -> torch.Tensor:
        if reports is not None:
            X_numer, _ = self.get_X(X, reports)
            return self.model.forward(X_numer)
        else:
            return self.model.forward(X)

    def inverse(self, X, reports: dict[str, Any] | None = None) -> torch.Tensor:
        if reports is not None:
            X_numer, _ = self.get_X(X, reports)
            return self.model.inverse(X_numer)
        else:
            return self.model.inverse(X)

    def log_prob(self, X) -> torch.Tensor:
        return self.model.log_prob(X)

    def sample(self, num_samples) -> torch.Tensor:
        samples, _ = self.model.sample(num_samples)
        return samples

    def get_loss(self, batch: WeightedBatchType) -> tuple[torch.Tensor, torch.Tensor | None]:
        X, _, _, _, reports = batch

        X_numer, _ = self.get_X(X, reports)
        loss = self.model.forward_kld(X_numer)

        return loss, None

    def validation_step(self, batch: WeightedBatchType, *args: Any) -> None:
        loss, _ = self.get_loss(batch)
        self.log("val_loss", loss, batch_size=batch[0].size()[0])

        if self.tracker:
            self.tracker.compute(batch, stage="val")

    def on_validation_epoch_end(self) -> None:
        if self.tracker:
            self.tracker.plot(stage="val")

    def test_step(self, batch: WeightedBatchType, *args: Any) -> None:
        loss, _ = self.get_loss(batch)
        self.log("test_loss", loss, batch_size=batch[0].size()[0])

        if self.tracker:
            self.tracker.compute(batch, stage="test")

    def on_test_epoch_end(self) -> None:
        if self.tracker:
            self.tracker.plot(stage="test")
