import torch
import torch.nn.functional as F
from torch import nn


def select_nn_loss(loss_name: str, **kwargs) -> nn.Module:
    if loss_name == "bce":
        return torch.nn.BCEWithLogitsLoss(**kwargs)
    elif loss_name == "mse":
        return torch.nn.MSELoss(**kwargs)
    elif loss_name == "focal":
        return FocalLoss(**kwargs)
    else:
        raise ValueError(f"Loss function {loss_name} not supported!")


@torch.compile
def sigmoid_focal_loss(
    output: torch.Tensor,
    target: torch.Tensor,
    gamma: float = 2.0,
    pos_weight: float = 1.0,
    smoothing: float = 0.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Focal loss for imbalanced binary classification.

    Parameters
    ----------
    output : torch.Tensor
        The output tensor from the model.
    target : torch.Tensor
        The target tensor.
    gamma : float, optional
        The gamma value for the focal loss, by default 2.
    pos_weight : float, optional
        The positive class weight, by default 1.
    smoothing : float, optional
        The label smoothing value, by default 0.05.
    reduction : str, optional
        The reduction method for the loss, by default "mean".
    """

    if smoothing > 0:
        target = target - (target - 0.5).sign() * torch.rand_like(target) * smoothing

    ce_loss = F.binary_cross_entropy_with_logits(output, target.view_as(output), reduction="none")
    p = torch.sigmoid(output)
    p_t = p * target + (1 - p) * (1 - target)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if pos_weight != 1:
        weight = 1 + (pos_weight - 1) * target
        loss = weight * loss

    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    elif reduction == "none":
        return loss
    else:
        raise ValueError(f"Invalid reduction method: {reduction}. Choose from 'mean', 'sum', or 'none'.")


class FocalLoss(nn.Module):
    def __init__(
        self,
        gamma: float = 2.0,
        pos_weight: float = 1.0,
        smoothing: float = 0.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight
        self.smoothing = smoothing
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return sigmoid_focal_loss(
            inputs,
            targets,
            gamma=self.gamma,
            pos_weight=self.pos_weight,
            smoothing=self.smoothing,
            reduction=self.reduction,
        )
