from typing import Any

import torch
import torch.nn as nn


class Norm(nn.Module):
    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        raise NotImplementedError

    def varlen_forward(self, x: torch.Tensor, culens: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class NormIdentity(Norm):
    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return x

    def varlen_forward(self, x: torch.Tensor, culens: torch.Tensor) -> torch.Tensor:
        return x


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

    def varlen_forward(self, x: torch.Tensor, culens: torch.Tensor) -> torch.Tensor:
        """SetNorm for packed variable-length sequences.

        Parameters
        ----------
        x : (T, F)
            Packed features with no padding.
        culens : (B+1,)
            Cumulative sequence lengths.

        """
        num_samples = culens.shape[0] - 1
        lengths = (culens[1:] - culens[:-1]).float()  # (B,)
        lengths = torch.clamp(lengths, min=1.0)

        batch_idx = torch.arange(num_samples, device=x.device).repeat_interleave(
            (culens[1:] - culens[:-1]).long()
        )  # (T,)

        means = torch.zeros(num_samples, x.shape[1], device=x.device, dtype=x.dtype)
        means.scatter_add_(0, batch_idx.unsqueeze(-1).expand_as(x), x)
        means = means / lengths.unsqueeze(1)  # (B, F)

        sample_means = means[batch_idx]  # (T, F)
        sq_dev = torch.zeros(num_samples, x.shape[1], device=x.device, dtype=x.dtype)
        sq_dev.scatter_add_(0, batch_idx.unsqueeze(-1).expand_as(x), (x - sample_means).square())
        std = torch.sqrt(sq_dev / lengths.unsqueeze(1) + self.eps)  # (B, F)

        sample_std = std[batch_idx]  # (T, F)
        out = (x - sample_means) / sample_std
        out = out * self.weights + self.biases

        return out


class LayerNorm(Norm):
    def __init__(self, normalized_shape: int, eps: float = 1e-5) -> None:
        super().__init__()
        self._norm = nn.LayerNorm(normalized_shape, eps=eps)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self._norm(x).to(x.dtype)

    def varlen_forward(self, x: torch.Tensor, culens: torch.Tensor) -> torch.Tensor:
        return self._norm(x).to(x.dtype)


class _ManualRMSNorm(nn.Module):
    def __init__(self, normalized_shape: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(normalized_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x_f32 * rms * self.weight.float()


class RMSNorm(Norm):
    def __init__(self, normalized_shape: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self._norm = _ManualRMSNorm(normalized_shape, eps=eps)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self._norm(x).to(x.dtype)

    def varlen_forward(self, x: torch.Tensor, culens: torch.Tensor) -> torch.Tensor:
        return self._norm(x).to(x.dtype)


def select_norm(
    norm_type: str | None,
    *args: Any,
    allowed: set[str] | None = None,
    **kwargs: Any,
) -> tuple[Norm, bool]:
    if norm_type is None or norm_type.lower() == "none":
        return NormIdentity(), False

    norm_type = norm_type.lower()

    if allowed is not None and norm_type not in {n.lower() for n in allowed}:
        raise ValueError(f"Normalization type '{norm_type}' is not in the allowed set: {allowed}!")

    if norm_type == "setnorm":
        return SetNorm(*args, **kwargs), True  # needs mask
    elif norm_type == "layernorm":
        return LayerNorm(*args, **kwargs), False
    elif norm_type == "rmsnorm":
        return RMSNorm(*args, **kwargs), False
    else:
        raise ValueError(f"Unsupported normalization type: {norm_type}")
