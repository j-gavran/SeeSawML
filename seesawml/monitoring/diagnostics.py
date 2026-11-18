"""Diagnostics that the Lightning module logs next to the losses and the trackers."""

from collections.abc import Iterator

import lightning as L
import torch
from torch import nn

from seesawml.models.components.moe import MoEFFN
from seesawml.models.embeddings.embedders import FieldEmbedder


class RunningLoss:
    """Keep the event-weighted running mean of the loss of each stage, on this rank."""

    def __init__(self) -> None:
        self._sum: dict[str, torch.Tensor] = {}
        self._n: dict[str, int] = {}

    def reset(self, stage: str) -> None:
        """Forget the loss of a stage.

        Parameters
        ----------
        stage : str
            The stage to start again, `train` or `val`.
        """
        self._sum.pop(stage, None)
        self._n.pop(stage, None)

    def add(self, stage: str, loss: torch.Tensor, n_events: int) -> None:
        """Add the loss of one step to a stage.

        Parameters
        ----------
        stage : str
            The stage of the step, `train` or `val`.
        loss : torch.Tensor
            Mean loss of the step, a scalar.
        n_events : int
            Number of events of the step, the weight of its loss in the mean.
        """
        inc = loss.detach() * n_events
        prev = self._sum.get(stage)
        self._sum[stage] = inc if prev is None else prev + inc
        self._n[stage] = self._n.get(stage, 0) + n_events

    def mean(self, stage: str) -> torch.Tensor | None:
        """Return the mean loss of a stage.

        Parameters
        ----------
        stage : str
            The stage to read, `train` or `val`.

        Returns
        -------
        torch.Tensor | None
            The mean over the events added since the last reset, a scalar. `None` before the first step.
        """
        total = self._sum.get(stage)
        n_events = self._n.get(stage, 0)
        if total is None or n_events == 0:
            return None

        return total / n_events


def log_rel_gen_gap(module: L.LightningModule, running_loss: RunningLoss) -> None:
    """Log the relative generalization gap `(val_loss - train_loss) / train_loss`.

    One-number overfitting diagnostic: 0 = val tracks train, 0.1 = val is 10% worse, negative = val beats train
    (typically a regulariser). Skipped when either loss is missing or the train loss is exactly zero.

    Parameters
    ----------
    module : L.LightningModule
        The module that logs the gap, as `val_metrics/relative_generalization_gap`.
    running_loss : RunningLoss
        The running losses of the `train` and the `val` stage.
    """
    train_loss = running_loss.mean("train")
    val_loss = running_loss.mean("val")
    if train_loss is None or val_loss is None or float(train_loss) == 0.0:
        return None

    module.log(
        "val_metrics/relative_generalization_gap",
        ((val_loss - train_loss) / train_loss).detach(),
        prog_bar=False,
        sync_dist=False,
        rank_zero_only=True,
    )


def _moe_modules(model: nn.Module) -> Iterator[tuple[str, MoEFFN]]:
    """Iterate over the MoE blocks of a model.

    Parameters
    ----------
    model : nn.Module
        The model to search.

    Yields
    ------
    tuple[str, MoEFFN]
        The name of the block in `model.named_modules()` and the block.
    """
    for name, module in model.named_modules():
        if isinstance(module, MoEFFN):
            yield name, module


def log_moe_block_metrics(module: L.LightningModule, model: nn.Module, stage: str) -> None:
    """Log the running aux loss and the expert utilization of every MoE block, then reset them.

    A block that saw no batch since its last reset is not logged.

    Parameters
    ----------
    module : L.LightningModule
        The module that logs the values, under `<stage>_moe/L<block>_...`.
    model : nn.Module
        The model with the MoE blocks.
    stage : str
        The stage that the blocks just ran, `train` or `val`.
    """
    for name, moe in _moe_modules(model):
        if int(moe._aux_loss_count.item()) == 0:
            continue

        parts = name.split(".")
        if "layers" in parts:
            pos = parts.index("layers") + 1
            idx_str = parts[pos]
        else:
            idx_str = name.replace(".", "_")

        tag = f"L{idx_str}"

        module.log(
            f"{stage}_moe/{tag}_aux_loss",
            moe.get_aux_loss().detach(),
            on_epoch=True,
            sync_dist=False,
            rank_zero_only=True,
        )

        util = moe.get_expert_utilization().detach()

        # quick collapse-detection summaries
        module.log(
            f"{stage}_moe/{tag}_util_max",
            util.max().detach(),
            on_epoch=True,
            sync_dist=False,
            rank_zero_only=True,
        )
        module.log(
            f"{stage}_moe/{tag}_util_min",
            util.min().detach(),
            on_epoch=True,
            sync_dist=False,
            rank_zero_only=True,
        )

        # per-source per-expert utilization (diagnostic)
        util_ps = moe.get_expert_utilization_per_source().detach()
        if util_ps.numel() > 0:
            for source_idx in range(util_ps.shape[0]):
                row = util_ps[source_idx]
                module.log(
                    f"{stage}_moe/{tag}_src{source_idx}_util_max",
                    row.max().detach(),
                    on_epoch=True,
                    sync_dist=False,
                    rank_zero_only=True,
                )
                module.log(
                    f"{stage}_moe/{tag}_src{source_idx}_util_min",
                    row.min().detach(),
                    on_epoch=True,
                    sync_dist=False,
                    rank_zero_only=True,
                )

    for _, moe in _moe_modules(model):
        moe.reset_aux()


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
