import torch
from torch import nn


class ParticleFeatureCalculator(nn.Module):
    """Base class for particle feature calculators.

    Provides shared numerical utilities (log-clamping, delta-phi wrapping)
    used by both pairwise and MET-particle feature calculators.
    """

    def __init__(self, epsilon: float = 1e-6) -> None:
        super().__init__()
        self.epsilon = epsilon

    def _log_clamp(self, x: torch.Tensor) -> torch.Tensor:
        return torch.log(torch.clamp(x, min=self.epsilon))

    def _log1p_clamp(self, x: torch.Tensor) -> torch.Tensor:
        return torch.log1p(torch.clamp(x, min=self.epsilon))

    @staticmethod
    def _wrap_delta_phi(delta_phi: torch.Tensor) -> torch.Tensor:
        """Wrap phi into [-pi, pi]."""
        return (delta_phi + torch.pi) % (2 * torch.pi) - torch.pi

    @staticmethod
    def _signed_log1p(x: torch.Tensor) -> torch.Tensor:
        """Signed log: ``sign(x) * ln(1 + |x|)``.  Handles negative values."""
        return torch.sign(x) * torch.log1p(torch.abs(x))
