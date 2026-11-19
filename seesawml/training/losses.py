from typing import Any

import torch
import torch.nn.functional as F
from pytorch_optimizer import get_supported_loss_functions
from pytorch_optimizer.loss import LOSS_FUNCTIONS
from torch import nn

from seesawml.utils.logging import logger


def sigmoid_focal_loss(
    output: torch.Tensor,
    target: torch.Tensor,
    gamma: float = 2.0,
    smoothing: float = 0.0,
    weight: torch.Tensor | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Focal loss for imbalanced binary classification.

    See: https://arxiv.org/abs/1708.02002

    Parameters
    ----------
    output : torch.Tensor
        The output tensor from the model.
    target : torch.Tensor
        The target tensor.
    gamma : float, optional
        The gamma value for the focal loss, by default 2.
    smoothing : float, optional
        The label smoothing value, by default 0.0.
    weight : torch.Tensor | None, optional
        Per-class manual rescaling weight, shape `(2,)` ordered as
        `[w_neg, w_pos]`. Each per-sample loss is multiplied by
        `weight[target.long()]`. Default None (no class weighting).
    reduction : str, optional
        The reduction method for the loss, by default "mean".

    Returns
    -------
    torch.Tensor
        The computed focal loss.

    References
    ----------
    - Focal Loss for Dense Object Detection: https://arxiv.org/abs/1708.02002

    """
    hard_target = target.long().view_as(output) if weight is not None else None

    if smoothing > 0.0:
        target = target * (1 - smoothing) + 0.5 * smoothing

    ce_loss = F.binary_cross_entropy_with_logits(output, target.view_as(output), reduction="none")
    p = torch.sigmoid(output)
    p_t = p * target + (1 - p) * (1 - target)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if weight is not None:
        loss = loss * weight.to(loss.dtype)[hard_target]

    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError(f"Invalid reduction method: {reduction}. Choose from 'mean', 'sum', or 'none'.")


def _smooth_labels(num_classes: int, target: torch.Tensor, smoothing: float = 0.1) -> torch.Tensor:
    if target.dim() != 1:
        raise ValueError(
            f"_smooth_labels expects 1D integer class indices, got shape {target.shape}. "
            "Pass class indices (shape [B]), not one-hot targets (shape [B, C]).",
        )
    with torch.no_grad():
        smoothing_value = smoothing / num_classes
        confidence = 1.0 - smoothing + smoothing_value

        true_dist = torch.full((target.size(0), num_classes), smoothing_value, device=target.device)
        true_dist.scatter_(1, target.unsqueeze(1), confidence)

    return true_dist


def multiclass_focal_loss(
    output: torch.Tensor,
    target: torch.Tensor,
    gamma: float = 2.0,
    smoothing: float = 0.0,
    weight: torch.Tensor | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Multiclass focal loss for imbalanced multi-class classification.

    Parameters
    ----------
    output : torch.Tensor
        The output tensor from the model.
    target : torch.Tensor
        The target tensor.
    gamma : float, optional
        The gamma value for the focal loss, by default 2.0.
    smoothing : float, optional
        The label smoothing value, by default 0.0.
    weight : torch.Tensor | None, optional
        Per-class manual rescaling weight, shape `(C,)`. Each per-sample
        loss is multiplied by `weight[target[i]]` (using the hard target,
        regardless of label smoothing). Default None (no class weighting).
    reduction : str, optional
        The reduction method for the loss, by default "mean".

    Returns
    -------
    torch.Tensor
        The computed multiclass focal loss.

    References
    ----------
    - Multi-class Focal Loss: https://github.com/AdeelH/pytorch-multi-class-focal-loss

    """
    log_p = F.log_softmax(output, dim=-1)

    all_rows = torch.arange(len(output), device=output.device)
    pt = log_p[all_rows, target].exp()

    if smoothing > 0.0:
        smooth_target = _smooth_labels(output.size(1), target, smoothing)
        # per-sample CE with soft targets: -sum(target_dist * log_p, dim=-1)
        ce = -(smooth_target * log_p).sum(dim=-1)
    else:
        # per-sample CE with hard targets
        ce = F.nll_loss(log_p, target, reduction="none")

    # compute focal term: (1 - pt)^gamma
    focal_term = (1 - pt) ** gamma

    # the full loss: ((1 - pt)^gamma) * ce
    loss = focal_term * ce

    if weight is not None:
        loss = loss * weight.to(loss.dtype)[target]

    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError(f"Invalid reduction method: {reduction}. Choose from 'mean', 'sum', or 'none'.")


class FocalLoss(nn.Module):
    """Wrapper for sigmoid focal loss."""

    weight: torch.Tensor | None

    def __init__(
        self,
        gamma: float = 2.0,
        smoothing: float = 0.0,
        weight: torch.Tensor | list[float] | None = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.smoothing = smoothing
        self.reduction = reduction

        if weight is None:
            self.register_buffer("weight", None, persistent=False)
        else:
            w = weight if isinstance(weight, torch.Tensor) else torch.tensor(list(weight), dtype=torch.float32)
            self.register_buffer("weight", w, persistent=False)

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return sigmoid_focal_loss(
            inputs,
            targets,
            gamma=self.gamma,
            smoothing=self.smoothing,
            weight=self.weight,
            reduction=self.reduction,
        )


class MulticlassFocalLoss(nn.Module):
    """Wrapper for multiclass focal loss."""

    weight: torch.Tensor | None

    def __init__(
        self,
        gamma: float = 2.0,
        smoothing: float = 0.0,
        weight: torch.Tensor | list[float] | None = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.smoothing = smoothing
        self.reduction = reduction

        if weight is None:
            self.register_buffer("weight", None, persistent=False)
        else:
            w = weight if isinstance(weight, torch.Tensor) else torch.tensor(list(weight), dtype=torch.float32)
            self.register_buffer("weight", w, persistent=False)

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return multiclass_focal_loss(
            inputs,
            targets,
            gamma=self.gamma,
            smoothing=self.smoothing,
            weight=self.weight,
            reduction=self.reduction,
        )


class SmoothedWeightedCrossEntropy(nn.Module):
    """Cross-entropy with label smoothing and a class `weight` from the true class.

    `W` is `weight`, `eps` is `label_smoothing` and `C` is the number of classes. The loss of an event of class `y` is:

    - `nn.CrossEntropyLoss`: `(1 - eps) * W[y] * -log p_y + eps / C * sum_c W[c] * -log p_c`
    - this module: `W[y] * ((1 - eps) * -log p_y + eps / C * sum_c -log p_c)`

    This module also uses `W[y]` for the smoothing term, so the weight only sets how much the event counts. In
    `nn.CrossEntropyLoss`, the smoothing term moves all events to the classes with a large `W[c]`.
    """

    weight: torch.Tensor

    def __init__(self, weight: torch.Tensor | list[float], label_smoothing: float, reduction: str = "none") -> None:
        super().__init__()
        self.smoothing = float(label_smoothing)
        self.reduction = reduction
        w = weight if isinstance(weight, torch.Tensor) else torch.tensor(list(weight), dtype=torch.float32)
        self.register_buffer("weight", w, persistent=False)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits, dim=-1)
        nll = F.nll_loss(log_p, target, reduction="none")

        if self.smoothing > 0.0:
            smooth_loss = -log_p.mean(dim=-1)
            ce = (1.0 - self.smoothing) * nll + self.smoothing * smooth_loss
        else:
            ce = nll

        loss = ce * self.weight.to(ce.dtype)[target]
        if self.reduction == "mean":
            return loss.mean()

        if self.reduction == "sum":
            return loss.sum()

        return loss


class FactorizedCrossEntropy(nn.Module):
    """Cross-entropy with a separate weight on the split between the signal classes.

    The cross-entropy of an event of class `y` is `-log p_y = -log p_G - log(p_y / p_G)`. `p_y` is the softmax
    probability of the class `y`. `G` is the group of `y`, the signal classes or the background classes, and `p_G` is
    the sum of the probabilities of the classes in `G`. The first term separates the signal from the background, the
    second picks the class inside the group. `weight` scales the second term of the signal events, and `weight = 1`
    is the plain cross-entropy.
    """

    is_signal: torch.Tensor

    def __init__(
        self,
        n_classes: int,
        signal_classes: list[int],
        weight: float = 1.0,
        reduction: str = "none",
    ) -> None:
        super().__init__()
        self.weight = float(weight)
        self.reduction = reduction

        if self.weight <= 0:
            raise ValueError(f"factorized_ce: weight is {self.weight}, it must be above 0.")

        is_signal = torch.zeros(int(n_classes), dtype=torch.bool)
        for index in signal_classes:
            if not 0 <= int(index) < n_classes:
                raise ValueError(f"Signal class {index} is not a class index, 0 to {n_classes - 1}.")

            is_signal[int(index)] = True

        n_signal = int(is_signal.sum().item())
        if n_signal == 0 or n_signal == n_classes:
            raise ValueError("Give at least one signal class and leave at least one background class.")

        self.register_buffer("is_signal", is_signal, persistent=False)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits, dim=-1)

        # log p_G of the signal and of the background group
        log_p_signal = torch.logsumexp(log_p.masked_fill(~self.is_signal, float("-inf")), dim=-1)
        log_p_background = torch.logsumexp(log_p.masked_fill(self.is_signal, float("-inf")), dim=-1)

        event_is_signal = self.is_signal[target]
        log_p_group = torch.where(event_is_signal, log_p_signal, log_p_background)
        log_p_class = log_p.gather(-1, target.unsqueeze(-1)).squeeze(-1)

        split_weight = torch.where(event_is_signal, self.weight, 1.0)
        loss = -log_p_group - split_weight * (log_p_class - log_p_group)

        if self.reduction == "mean":
            return loss.mean()

        if self.reduction == "sum":
            return loss.sum()

        return loss


class SymexpTwohotLoss(nn.Module):
    """Two-hot loss from https://arxiv.org/abs/2301.04104 on given bins, with its own bins for each group.

    A group is for example a class. `bins` is `(n_groups, n_bins)` and increases along each row.
    """

    bins: torch.Tensor

    def __init__(self, bins: torch.Tensor) -> None:
        super().__init__()
        if bins.ndim != 2 or bins.shape[1] < 2:
            raise ValueError(f"bins must have the shape (n_groups, n_bins >= 2), got {tuple(bins.shape)}.")

        for g in range(bins.shape[0]):
            if not bool((bins[g].diff() > 0).all()):
                raise ValueError(f"The bins of group {g} must increase.")

        self.n_bins = int(bins.shape[1])
        self.register_buffer("bins", bins.float(), persistent=False)

    def _twohot(self, y: torch.Tensor, group: torch.Tensor) -> torch.Tensor:
        """Split each `y` over the two bins of its group around it. y, group: (B,) -> target: (B, n_bins)."""
        bins = self.bins.to(y.device)[group]  # (B, n_bins)
        y = y.clamp(bins[:, 0], bins[:, -1]).unsqueeze(1)  # (B, 1)

        # the bins below and above y, y on the last bin uses the last pair
        below = (torch.searchsorted(bins, y, right=True) - 1).clamp(0, self.n_bins - 2)  # (B, 1)
        above = below + 1

        bin_below, bin_above = bins.gather(1, below), bins.gather(1, above)  # (B, 1)
        w_above = (y - bin_below) / (bin_above - bin_below)  # (B, 1), from 0 at the bin below to 1 at the bin above

        target = torch.zeros_like(bins)
        target.scatter_(1, below, 1.0 - w_above)
        target.scatter_(1, above, w_above)

        return target

    def forward(self, logits: torch.Tensor, y: torch.Tensor, group: torch.Tensor) -> torch.Tensor:
        """logits: (B, n_bins), y, group: (B,) -> loss: (B,)."""
        return -(self._twohot(y.detach(), group) * F.log_softmax(logits, -1)).sum(-1)

    def inverse(self, logits: torch.Tensor) -> torch.Tensor:
        """logits: (..., n_groups, n_bins) -> prediction: (..., n_groups)."""
        return (F.softmax(logits, -1) * self.bins.to(logits.device)).sum(-1)


def load_loss_function(loss_name: str) -> type[nn.Module]:
    if loss_name.lower() in LOSS_FUNCTIONS:
        return LOSS_FUNCTIONS[loss_name.lower()]  # type: ignore[return-value]
    raise ValueError(f"Loss function {loss_name} not supported!")


def select_nn_loss(loss_name: str, reduction: str = "none", **kwargs: Any) -> nn.Module:
    if loss_name == "bce" or loss_name == "BCEWithLogitsLoss":
        return torch.nn.BCEWithLogitsLoss(reduction=reduction, **kwargs)
    if loss_name == "mse" or loss_name == "MSELoss":
        return torch.nn.MSELoss(reduction=reduction, **kwargs)
    if loss_name == "ce" or loss_name == "CrossEntropyLoss":
        weight = kwargs.get("weight")
        smoothing = float(kwargs.get("label_smoothing", 0.0))
        if weight is not None and smoothing > 0.0:
            return SmoothedWeightedCrossEntropy(weight=weight, label_smoothing=smoothing, reduction=reduction)
        return torch.nn.CrossEntropyLoss(reduction=reduction, **kwargs)
    if loss_name == "sigmoid_focal" or loss_name == "SigmoidFocalLoss":
        return FocalLoss(reduction=reduction, **kwargs)
    if loss_name == "multiclass_focal" or loss_name == "MulticlassFocalLoss":
        return MulticlassFocalLoss(reduction=reduction, **kwargs)
    if loss_name == "factorized_ce":
        return FactorizedCrossEntropy(reduction=reduction, **kwargs)
    if loss_name.lower() in get_supported_loss_functions():
        return load_loss_function(loss_name)(reduction=reduction, **kwargs)
    logger.info(f"Supported pytorch-optimizer loss functions: {get_supported_loss_functions()}")
    raise ValueError(f"Loss function {loss_name} not supported!")
