"""Shared kinematic utility functions for pairwise and triplet feature computation.

All functions operate on batched tensors and are designed to be called under
``@torch.no_grad()`` context in their respective calculators.
"""

from __future__ import annotations

import torch
from torch import Tensor


def compute_4momenta(
    pt: Tensor,
    eta: Tensor,
    phi: Tensor,
    energy: Tensor,
) -> Tensor:
    """Build 4-momentum vectors from kinematic variables.

    Parameters
    ----------
    pt, eta, phi, energy : Tensor
        Shape ``(B, N)``.

    Returns
    -------
    Tensor
        Shape ``(B, N, 4)`` with columns ``(E, px, py, pz)``.

    """
    px = pt * torch.cos(phi)
    py = pt * torch.sin(phi)
    # Use exp-based sinh for ONNX compatibility: sinh(x) = (e^x - e^(-x)) / 2
    sinh_eta = (torch.exp(eta) - torch.exp(-eta)) * 0.5
    pz = pt * sinh_eta
    return torch.stack([energy, px, py, pz], dim=-1)


def compute_pairwise_invariant_mass_sq(p4: Tensor) -> Tensor:
    """Pairwise invariant mass squared from 4-momenta.

    Parameters
    ----------
    p4 : Tensor
        Shape ``(B, N, 4)`` with columns ``(E, px, py, pz)``.

    Returns
    -------
    Tensor
        Shape ``(B, N, N)`` - raw ``m^2_ij`` (not log-transformed).

    """
    # (B, N, 1, 4) + (B, 1, N, 4) -> (B, N, N, 4)
    p_sum = p4.unsqueeze(1) + p4.unsqueeze(2)
    # Minkowski metric (+, -, -, -)
    return p_sum[..., 0] ** 2 - p_sum[..., 1] ** 2 - p_sum[..., 2] ** 2 - p_sum[..., 3] ** 2


def log1p_clamp(x: Tensor, eps: float = 1e-6) -> Tensor:
    """Numerically stable ``ln(1 + max(x, eps))``."""
    return torch.log1p(torch.clamp(x, min=eps))


def signed_log1p(x: Tensor) -> Tensor:
    """Signed log transform: ``sign(x) * ln(1 + |x|)``.

    Compresses dynamic range while preserving sign - suitable for
    parity-odd or otherwise signed quantities (e.g. scalar triple product,
    energy-weighted Legendre kernels).
    """
    return torch.sign(x) * torch.log1p(torch.abs(x))
