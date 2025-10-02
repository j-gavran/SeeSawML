import math
from typing import Any

import torch
from torch import nn

from seesaw.models.activations import get_activation


class FeedForwardLayer(nn.Module):
    def __init__(
        self,
        n_in: int,
        n_out: int,
        act: str | None,
        use_batchnorm: bool = False,
        dropout: float = 0.0,
        pre_act: bool = False,
        act_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()

        if act_kwargs is None:
            act_kwargs = {}

        self.layers = nn.ModuleList()

        if pre_act:
            if use_batchnorm:
                self.layers.append(nn.BatchNorm1d(n_in))

            self.layers.append(get_activation(act, **act_kwargs))
            self.layers.append(nn.Linear(n_in, n_out))

            if dropout > 0.0:
                self.layers.append(nn.Dropout(dropout))
        else:
            self.layers.append(nn.Linear(n_in, n_out))

            if dropout > 0.0:
                self.layers.append(nn.Dropout(dropout))

            if use_batchnorm:
                self.layers.append(nn.BatchNorm1d(n_in))

            self.layers.append(get_activation(act, **act_kwargs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class ResidualFeedForwardLayer(nn.Module):
    def __init__(
        self,
        layers_dim: list[int],
        act: str | None,
        use_batchnorm: bool = True,
        dropout: float = 0.0,
        **act_kwargs: Any,
    ) -> None:
        super().__init__()

        self.layers = nn.ModuleList()

        for i in range(len(layers_dim) - 1):
            _n_in, _n_out = layers_dim[i], layers_dim[i + 1]

            layer = FeedForwardLayer(
                n_in=_n_in,
                n_out=_n_out,
                act=act,
                use_batchnorm=use_batchnorm,
                dropout=0.0,
                pre_act=True,
                **act_kwargs,
            )
            self.layers.add_module(f"layer{i}", layer)

            if i < len(layers_dim) - 2 and dropout > 0.0:
                self.layers.add_module(f"dropout{i}", nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x
        for layer in self.layers:
            x = layer(x)
        return x + z


class FeatureWiseLinear(nn.Module):
    def __init__(self, n_features: int, n_out: int, feature_idx: int = 1, bias: bool = True) -> None:
        super().__init__()
        self.feature_idx = feature_idx
        self.n_features = n_features

        self.linear_layers = nn.ModuleList([nn.Linear(1, n_out, bias=bias) for _ in range(n_features)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_split = torch.unbind(x, dim=self.feature_idx)

        x_lin = [self.linear_layers[i](x_split[i].unsqueeze(-1)) for i in range(self.n_features)]

        return torch.stack(x_lin, dim=self.feature_idx)


class StackedLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, channels: int) -> None:
        """Efficient implementation of linear layers for ensembles of networks.

        References
        ----------
        [1] - https://github.com/luigifvr/ljubljana_ml4physics_25/blob/main/src/stackedlinear.py

        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.channels = channels

        self.weight = nn.Parameter(torch.empty((channels, out_features, in_features)))
        self.bias = nn.Parameter(torch.empty((channels, out_features)))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        for i in range(self.channels):
            torch.nn.init.kaiming_uniform_(self.weight[i], a=math.sqrt(5))

            fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(self.weight[i])
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            torch.nn.init.uniform_(self.bias[i], -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.baddbmm(self.bias[:, None, :], x, self.weight.transpose(1, 2))
