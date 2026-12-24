import torch
import torch.nn as nn

from seesawml.models.components.norms import Norm


class SetNorm(Norm):
    def __init__(self, feature_dim: int, eps: float = 1e-5) -> None:
        """Equivariant layer normalization for sets.

        References
        ----------
        - Set Norm and Equivariant Skip Connections: Putting the Deep in Deep Sets: https://arxiv.org/abs/2206.11925
        - DeepSets++ and SetTransformer++: https://github.com/rajesh-lab/deep_permutation_invariant
        """
        super().__init__()
        self.eps = eps

        self.weights = nn.Parameter(torch.empty(feature_dim))
        torch.nn.init.constant_(self.weights, 1.0)

        self.biases = nn.Parameter(torch.empty(feature_dim))
        torch.nn.init.constant_(self.biases, 0.0)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        b, n, _ = x.shape

        if mask is None:
            mask = torch.ones((b, n), dtype=torch.bool, device=x.device)

        mask_expanded = mask.unsqueeze(-1)
        num_valid = torch.clamp(mask.sum(dim=1).float(), min=1.0).unsqueeze(1)  # (B, 1)

        means = (x * mask_expanded).sum(dim=1) / num_valid  # (B, F)
        means = means.unsqueeze(1)  # (B, 1, F)

        std = torch.sqrt(((x - means).square() * mask_expanded).sum(dim=1) / num_valid + self.eps)  # (B, F)
        std = std.unsqueeze(1)  # (B, 1, F)

        out = (x - means) / std
        out = out * self.weights + self.biases
        out = out * mask_expanded

        return out
