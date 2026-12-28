"""Diagnostics that the Lightning module logs next to the losses and the trackers."""

import lightning as L
import torch
from torch import nn
from torchmetrics import Metric

from seesawml.models.embeddings.embedders import FieldEmbedder


class EventMean(Metric):
    """Keep the mean of a value over the events of an epoch.

    `self.log` is slow. It needs a tensor in every step, but this metric only once per epoch.
    """

    full_state_update = False

    total: torch.Tensor
    n_events: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.add_state("total", torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("n_events", torch.tensor(0), dist_reduce_fx="sum")

    def update(self, value: torch.Tensor, n_events: int) -> None:
        """Add the value of one batch.

        Parameters
        ----------
        value : torch.Tensor
            Mean over the events of the batch, a scalar.
        n_events : int
            Number of events of the batch, the weight of its value in the mean.
        """
        self.total = self.total + value.detach() * n_events
        self.n_events = self.n_events + n_events

    def compute(self) -> torch.Tensor:
        """Return the mean over the events of all batches and ranks, a scalar."""
        return self.total / self.n_events


def log_rel_gen_gap(module: L.LightningModule, train_loss: torch.Tensor, val_loss: torch.Tensor) -> None:
    """Log the relative generalization gap `(val_loss - train_loss) / train_loss`.

    One-number overfitting diagnostic: 0 = val tracks train, 0.1 = val is 10% worse, negative = val beats train
    (typically a regulariser). Skipped when the train loss is exactly zero.

    Parameters
    ----------
    module : L.LightningModule
        The module that logs the gap, as `val_metrics/relative_generalization_gap`.
    train_loss : torch.Tensor
        Mean loss of the training steps, a scalar.
    val_loss : torch.Tensor
        Mean loss of the validation steps, a scalar.
    """
    if float(train_loss) == 0.0:
        return None

    module.log(
        "val_metrics/relative_generalization_gap",
        ((val_loss - train_loss) / train_loss).detach(),
        prog_bar=False,
        sync_dist=False,
        rank_zero_only=True,
    )


def log_field_embedder_alphas(module: L.LightningModule, model: nn.Module, stage: str) -> None:
    """Log the learnable per-field scalar weights of every `FieldEmbedder`.

    Parameters
    ----------
    module : L.LightningModule
        The module that logs the weights, as `<stage>_field_alpha/<field>`.
    model : nn.Module
        The model with the field embedders.
    stage : str
        The stage in the logged keys, `train` or `val`.
    """
    for _, embedder in model.named_modules():
        if not isinstance(embedder, FieldEmbedder):
            continue

        if embedder.per_field_weight is None:
            continue

        for field_name, alpha in embedder.per_field_weight.items():
            module.log(
                f"{stage}_field_alpha/{field_name}",
                alpha.detach(),
                on_step=False,
                on_epoch=True,
                sync_dist=False,
                rank_zero_only=True,
            )


def log_model_str(module: L.LightningModule) -> None:
    """Upload the printed module as `model_str.txt`, with a logger that takes text.

    Parameters
    ----------
    module : L.LightningModule
        The module to print, and whose logger gets the text.
    """
    try:
        module.logger.experiment.log_text(  # type: ignore[union-attr]
            module.logger.run_id,  # type: ignore[union-attr]
            str(module),
            "model_str.txt",
        )
    except AttributeError:
        pass
