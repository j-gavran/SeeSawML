"""Analytic focal loss calibration correction.

Recovers true class-posterior probabilities from focal-loss-trained
network outputs using the closed-form map Psi^gamma from Theorem 11 of
Charoenphakdee et al. (2020), "On Focal Loss for Class-Posterior
Probability Estimation: A Theoretical Perspective" (arXiv:2011.09172).

For gamma > 0 the population minimiser of the focal risk outputs
systematically underconfident probabilities.  The correction is:

    eta_i = h^gamma(v_i) / sum_j h^gamma(v_j)

where
    h^gamma(v) = v / phi^gamma(v)
    phi^gamma(v) = (1-v)^gamma  -  gamma * (1-v)^{gamma-1} * v * log(v)

Properties:
    - Reduces to the identity when gamma = 0 (CE is strictly proper).
    - Preserves argmax (decision boundaries unchanged).
    - Output sums to 1 (valid probability simplex).
    - Uses only standard tensor ops (ONNX-compatible).
"""

from __future__ import annotations

import torch
from torch import nn

# Clamp bounds to avoid log(0) and 0/0 in phi
_EPS = 1e-7


def _phi_gamma(v: torch.Tensor, gamma: float) -> torch.Tensor:
    r"""Compute phi^gamma(v) = (1-v)^gamma - gamma*(1-v)^{gamma-1}*v*log(v).

    Parameters
    ----------
    v : torch.Tensor
        Probability values, clamped to (_EPS, 1-_EPS) by caller.
    gamma : float
        Focal loss focusing parameter (> 0).

    Returns
    -------
    torch.Tensor
        phi^gamma evaluated element-wise.

    """
    one_minus_v = 1.0 - v
    log_v = torch.log(v)
    return one_minus_v.pow(gamma) - gamma * one_minus_v.pow(gamma - 1.0) * v * log_v


def _h_gamma(v: torch.Tensor, gamma: float) -> torch.Tensor:
    r"""Compute h^gamma(v) = v / phi^gamma(v).

    Parameters
    ----------
    v : torch.Tensor
        Probability values in (0, 1).
    gamma : float
        Focal loss focusing parameter (> 0).

    Returns
    -------
    torch.Tensor
        h^gamma evaluated element-wise (non-negative, strictly increasing).

    """
    v_safe = v.clamp(min=_EPS, max=1.0 - _EPS)
    phi = _phi_gamma(v_safe, gamma)
    # phi^gamma(v) > 0 for all v in (0, 1), but clamp for float safety
    phi = phi.clamp(min=_EPS)
    return v_safe / phi


def focal_posterior_correction(
    probs: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    r"""Apply Psi^gamma correction to focal-loss softmax/sigmoid outputs.

    Maps the (underconfident) focal-loss minimiser back to the true
    Bayes-optimal class posterior.

    Parameters
    ----------
    probs : torch.Tensor
        Network output probabilities.
        Shape ``(B, K)`` for multiclass (K >= 3, post-softmax) or
        ``(B,)`` for binary (post-sigmoid, probability of positive class).
    gamma : float
        Focal loss focusing parameter used during training.
        gamma = 0 returns the input unchanged (CE is proper).

    Returns
    -------
    torch.Tensor
        Calibrated posterior probabilities, same shape as input.
        Sums to 1 along the class dimension.

    """
    if gamma < 0.0:
        raise ValueError(f"gamma must be >= 0, got {gamma}")

    if gamma == 0.0:
        return probs

    if probs.dim() == 1:
        # Binary: expand to (B, 2), correct, extract positive-class column
        probs_2d = torch.stack([1.0 - probs, probs], dim=-1)
        h = _h_gamma(probs_2d, gamma)
        corrected = h / h.sum(dim=-1, keepdim=True)
        return corrected[:, 1]

    # Multiclass: (B, K)
    h = _h_gamma(probs, gamma)
    return h / h.sum(dim=-1, keepdim=True)


class FocalPosteriorCorrection(nn.Module):
    """Differentiable module wrapper for :func:`focal_posterior_correction`.

    Suitable for embedding in an ONNX graph — all operations are standard
    tensor ops (pow, log, clamp, stack, sum, div).

    Parameters
    ----------
    gamma : float
        Focal loss focusing parameter.
    num_classes : int
        Number of output classes (2 for binary, > 2 for multiclass).

    """

    def __init__(self, gamma: float, num_classes: int) -> None:
        super().__init__()
        self.gamma = gamma
        self.num_classes = num_classes

    def forward(self, probs: torch.Tensor) -> torch.Tensor:
        """Apply correction.  Identity when ``gamma == 0``."""
        return focal_posterior_correction(probs, self.gamma)

    def extra_repr(self) -> str:
        return f"gamma={self.gamma}, num_classes={self.num_classes}"
