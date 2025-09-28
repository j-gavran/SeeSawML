import logging
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from seesaw.models.activations import get_activation
from seesaw.models.flat_preprocessor import FlatPreprocessor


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


class MLP(nn.Module):
    def __init__(
        self,
        numer_idx: np.ndarray,
        categ_idx: np.ndarray,
        output_dim: int | None = None,
        n_layers: int | None = None,
        n_hidden: int | None = None,
        layers_dim: list[int] | None = None,
        act: str = "ReLU",
        act_out: str | None = None,
        use_batchnorm: bool = False,
        dropout: float = 0.0,
        categories: np.ndarray | None = None,
        embedding_config_dct: dict[str, Any] | None = None,
        disable_embeddings: bool = False,
        **act_kwargs: Any,
    ) -> None:
        """Multi-layer perceptron (MLP) neural network.

        Note
        ----
        There are two ways to define the network architecture: either by specifying the input dimension, number of
        hidden layers, and number of hidden units in each layer, or by providing a list of layer dimensions.

        Parameters
        ----------
        numer_idx : np.ndarray
            Indices of numerical features in X.
        categ_idx : np.ndarray
            Indices of categorical features in X.
        output_dim : int, optional
            Dimension of the output tensor, by default None.
        n_layers : int, optional
            Number of hidden layers, by default None.
        n_hidden : int, optional
            Number of hidden units in each layer, by default None.
        layers_dim : list[int], optional
            List of layer dimensions.
        act : str, optional
            Activation function, by default "ReLU". See `torch.nn` for available activations.
        act_out : str | None, optional
            Activation function for the output layer, by default None. If None, Identity is applied.
        use_batchnorm : bool, optional
            Whether to use batch normalization, by default False.
        dropout : float, optional
            Dropout rate, by default 0.0.
        categories : np.ndarray, optional
            Array of categories for each categorical feature, by default None. If provided, the network will include an
            embedding layer before the first hidden layer.
        embedding_config_dct : dict[str, Any] | None, optional
            Configuration dictionary for embeddings, by default None.
        disable_embeddings : bool, optional
            If True, embeddings are disabled and raw features are used, by default False.
        act_kwargs : Any, optional
            Additional arguments to pass to the activation function. Does not apply to the output layer.
        """
        super().__init__()

        if layers_dim is None:
            if n_layers is None or n_hidden is None or output_dim is None:
                raise ValueError("n_layers, n_hidden and output_dim must be provided if layers_dim is None.")

            layers_dim = [len(numer_idx) + len(categ_idx)] + [n_hidden] * n_layers + [output_dim]
        else:
            if n_layers is not None or n_hidden is not None:
                logging.warning("Ignoring n_layers and n_hidden as layers_dim is provided.")

        embedding_dim = layers_dim[1]

        if embedding_config_dct is None:
            embedding_config_dct = {}

        self.flat_preprocessor = FlatPreprocessor(
            embedding_dim=embedding_dim,
            numer_idx=numer_idx,
            categ_idx=categ_idx,
            categories=categories,
            embedding_reduction=embedding_config_dct.get("reduction", "mean"),
            post_embeddings_dct=embedding_config_dct.get("post_embeddings_dct", None),
            disable_embeddings=disable_embeddings,
        )

        layers_dim[0] = self.flat_preprocessor.output_dim

        self.layers = nn.ModuleList()

        input_layer = FeedForwardLayer(
            n_in=layers_dim[0],
            n_out=layers_dim[1],
            act=act,
            use_batchnorm=use_batchnorm,
            dropout=dropout,
            act_kwargs=act_kwargs,
        )
        self.layers.add_module("input_layer", input_layer)

        for i in range(1, len(layers_dim) - 2):
            n_in, n_out = layers_dim[i], layers_dim[i + 1]
            layer = FeedForwardLayer(
                n_in=n_in,
                n_out=n_out,
                act=act,
                use_batchnorm=use_batchnorm,
                dropout=dropout,
                act_kwargs=act_kwargs,
            )
            self.layers.add_module(f"layer{i}", layer)

        output_layer = FeedForwardLayer(
            n_in=layers_dim[-2],
            n_out=layers_dim[-1],
            act=act_out,
            use_batchnorm=False,
            dropout=0.0,
        )
        self.layers.add_module("output_layer", output_layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flat_preprocessor(x)

        for layer in self.layers:
            x = layer(x)

        return x
