import math

import torch
from torch import nn

from seesawml.models.components.activations import get_activation


class StackedLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, channels: int, expand_first: bool = False) -> None:
        """Efficient implementation of linear layers for ensembles of networks.

        Parameters
        ----------
        in_features : int
            Number of input features.
        out_features : int
            Number of output features.
        channels : int
            Number of linear layers (channels) to stack.
        expand_first : bool, optional
            Whether to expand the input tensor along the first dimension, by default False.

        References
        ----------
        [1] - https://github.com/luigifvr/ljubljana_ml4physics_25/blob/main/src/stackedlinear.py

        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.channels = channels
        self.expand_first = expand_first

        self.weight = nn.Parameter(torch.empty((channels, out_features, in_features)))
        self.bias = nn.Parameter(torch.empty((channels, out_features)))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        for i in range(self.channels):
            torch.nn.init.kaiming_uniform_(self.weight[i], a=math.sqrt(5))

            fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(self.weight[i])
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            torch.nn.init.uniform_(self.bias[i], -bound, bound)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, channels={self.channels}"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.expand_first:
            x = x.unsqueeze(0).expand(self.channels, -1, -1)

        ensemble = torch.baddbmm(self.bias[:, None, :], x, self.weight.transpose(1, 2))

        return ensemble  # (channels, batch, out)


class StackedLayerNorm(nn.Module):
    """LayerNorm with per-channel (per-head) learnable affine parameters.

    Input shape: (channels, batch, features)

    parameters
    ----------
    normalized_shape : int
        The number of features in the input tensor (last dimension).
    channels : int
        The number of channels (ensemble members) to stack.
    eps : float, optional
        A value added to the denominator for numerical stability, by default 1e-5.
    affine : bool, optional
        Learn a per-channel gain and bias on the normalized output, by default True.
    """

    weight: nn.Parameter | None
    bias: nn.Parameter | None

    def __init__(self, normalized_shape: int, channels: int, eps: float = 1e-5, affine: bool = True) -> None:
        super().__init__()
        self.normalized_shape = normalized_shape
        self.channels = channels
        self.eps = eps
        self.affine = affine

        if affine:
            self.weight = nn.Parameter(torch.ones(channels, 1, normalized_shape))
            self.bias = nn.Parameter(torch.zeros(channels, 1, normalized_shape))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def extra_repr(self) -> str:
        return ", ".join(
            [
                f"normalized_shape={self.normalized_shape}",
                f"channels={self.channels}",
                f"eps={self.eps}",
                f"affine={self.affine}",
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x = (x - mean) / torch.sqrt(var + self.eps)

        if self.weight is None or self.bias is None:
            return x

        return x * self.weight + self.bias


class StackedLinearBlock(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        channels: int,
        act: str | None,
        dropout: float = 0.0,
        use_layernorm: bool = False,
        residual: bool = False,
    ) -> None:
        super().__init__()
        self.linear = StackedLinear(in_features, out_features, channels)
        self.act = get_activation(act)

        self.use_dropout = dropout > 0.0
        if self.use_dropout:
            self.dropout = nn.Dropout(dropout)

        self.use_layernorm = use_layernorm

        if self.use_layernorm:
            self.norm = StackedLayerNorm(in_features, channels)

        self.residual = residual and (in_features == out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.residual:
            identity = x

        if self.use_layernorm:
            x = self.norm(x)

        x = self.linear(x)
        x = self.act(x)

        if self.use_dropout:
            x = self.dropout(x)

        if self.residual:
            x = x + identity

        return x
