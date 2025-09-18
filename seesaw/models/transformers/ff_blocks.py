import torch
import torch.nn.functional as F
from torch import nn

from seesaw.models.activations import GeGLU


class ReLUNet(nn.Module):
    def __init__(
        self,
        dim: int,
        mult: int = 2,
        dropout: float = 0.1,
        dim_out: int | None = None,
    ) -> None:
        super().__init__()
        if mult <= 0:
            raise ValueError("mult must be a positive integer!")

        if dim_out is None:
            dim_out = dim

        self.linear_1 = nn.Linear(dim, dim * mult)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(dim * mult, dim_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (batch, seq_len, dim) -> (batch, seq_len, d_ff) -> (batch, seq_len, dim)
        return self.linear_2(self.dropout(self.relu(self.linear_1(x))))


class GELUNet(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        dropout: float = 0.1,
        use_layernorm: bool = True,
        dim_out: int | None = None,
    ) -> None:
        super().__init__()
        if dim_out is None:
            dim_out = dim

        self.use_layernorm = use_layernorm

        if self.use_layernorm:
            self.norm = nn.LayerNorm(dim)

        self.layers = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim_out),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_layernorm:
            x = self.norm(x)

        return self.layers(x)


class GeGLUNet(nn.Module):
    def __init__(
        self,
        dim: int,
        mult: int = 4,
        dropout: float = 0.1,
        use_layernorm: bool = True,
        dim_out: int | None = None,
    ) -> None:
        super().__init__()
        if mult <= 0:
            raise ValueError("mult must be a positive integer!")

        if dim_out is None:
            dim_out = dim

        self.use_layernorm = use_layernorm

        if self.use_layernorm:
            self.norm = nn.LayerNorm(dim)

        self.layers = nn.Sequential(
            nn.Linear(dim, dim * mult * 2),
            GeGLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mult, dim_out),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_layernorm:
            x = self.norm(x)

        return self.layers(x)


class SwiGLUNet(nn.Module):
    def __init__(
        self,
        dim: int,
        mult: int = 2,
        dropout: float = 0.1,
        use_layernorm: bool = True,
        dim_out: int | None = None,
    ) -> None:
        super().__init__()
        if mult <= 0:
            raise ValueError("mult must be a positive integer!")

        if dim_out is None:
            dim_out = dim

        self.use_layernorm = use_layernorm

        if self.use_layernorm:
            self.norm = nn.LayerNorm(dim)

        self.linear_1 = nn.Linear(dim, 2 * mult * dim)
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(mult * dim, dim_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_layernorm:
            x = self.norm(x)

        x1, x2 = self.linear_1(x).chunk(2, dim=-1)

        return self.linear_2(self.dropout(F.silu(x1) * x2))  # Swish activation function
