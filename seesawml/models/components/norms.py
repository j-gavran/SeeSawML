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


class LayerNorm(Norm):
    def __init__(self, normalized_shape: int, eps: float = 1e-5) -> None:
        super().__init__()
        self._norm = nn.LayerNorm(normalized_shape, eps=eps)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self._norm(x).to(x.dtype)

    def varlen_forward(self, x: torch.Tensor, culens: torch.Tensor) -> torch.Tensor:
        return self._norm(x).to(x.dtype)


class RMSNorm(Norm):
    def __init__(self, normalized_shape: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(normalized_shape))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * rms * self.weight.float()).to(x.dtype)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self._norm(x)

    def varlen_forward(self, x: torch.Tensor, culens: torch.Tensor) -> torch.Tensor:
        return self._norm(x)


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
        from seesawml.models.sets.set_norm import SetNorm

        return SetNorm(*args, **kwargs), True  # needs mask
    elif norm_type == "layernorm":
        return LayerNorm(*args, **kwargs), False
    elif norm_type == "rmsnorm":
        return RMSNorm(*args, **kwargs), False
    else:
        raise ValueError(f"Unsupported normalization type: {norm_type}")
