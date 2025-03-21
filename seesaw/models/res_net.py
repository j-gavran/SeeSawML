import logging
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from seesaw.models.activations import get_activation
from seesaw.models.categ_embeddings import CategoricalEmbedder
from seesaw.models.mlp import FeedforwardLayer


class ResidualFeedforwardLayer(nn.Module):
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

        for i in range(len(layers_dim) - 2):
            _n_in, _n_out = layers_dim[i], layers_dim[i + 1]

            layer = FeedforwardLayer(
                n_in=_n_in,
                n_out=_n_out,
                act=act,
                use_batchnorm=use_batchnorm,
                dropout=dropout,
                **act_kwargs,
            )
            self.layers.add_module(f"layer{i}", layer)

        output_layer = FeedforwardLayer(
            n_in=layers_dim[-2],
            n_out=layers_dim[-1],
            act=None,
            use_batchnorm=False,
            dropout=dropout,
            **act_kwargs,
        )

        self.layers.add_module("output_layer", output_layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x
        for layer in self.layers:
            x = layer(x)
        return x + z


class ResNetInput(nn.Module):
    def __init__(
        self,
        n_in: int,
        n_out: int,
        act: str,
        use_batchnorm_input: bool,
        use_layernorm_input: bool,
        dropout: float = 0.0,
        **act_kwargs: Any,
    ) -> None:
        super().__init__()
        self.input_layer = FeedforwardLayer(
            n_in=n_in,
            n_out=n_out,
            act=act,
            use_batchnorm=use_batchnorm_input,
            use_layernorm=use_layernorm_input,
            dropout=dropout,
            **act_kwargs,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.input_layer(x)


class ResNetPrediction(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        act: str = "ReLU",
        act_out: str | None = None,
        use_batchnorm: bool = True,
        **act_kwargs: Any,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()

        if use_batchnorm:
            self.layers.append(nn.BatchNorm1d(input_dim))

        act_func = get_activation(act, **act_kwargs)
        self.layers.append(act_func)

        self.layers.append(nn.Linear(input_dim, output_dim))

        act_out_func = get_activation(act_out)
        self.layers.append(act_out_func)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class ResNet(nn.Module):
    def __init__(
        self,
        numer_idx: np.ndarray,
        categ_idx: np.ndarray,
        output_dim: int,
        num_blocks: int | None = None,
        n_hidden: int | None = None,
        block_size: int = 2,
        res_layers: list[list[int]] | None = None,
        act: str = "ReLU",
        act_out: str | None = None,
        use_batchnorm: bool = True,
        use_batchnorm_input: bool = False,
        use_layernorm_input: bool = False,
        dropout: float = 0.0,
        reset_last_layer: bool = False,
        categories: np.ndarray | None = None,
        **act_kwargs: Any,
    ) -> None:
        """Implementation of ResNet model.

        This module implements the following:

        ResNet(x) = Prediction(ResNetBlock(...(ResNetBlock(Linear(x)))))
        ResNetBlock(x) = x + Dropout(Linear(Dropout(Act(Linear(BatchNorm(x))))))
        Prediction(x) = Linear(Act(BatchNorm(x)))

        Parameters
        ----------
        input_dim : int
            The number of input features.
        output_dim : int
            The number of output features.
        num_blocks : int, optional
            The number of residual blocks, by default None.
        n_hidden : int, optional
            The number of hidden units in the residual blocks, by default None.
        block_size : int, optional
            The number of layers in each residual block, by default 2.
        res_layers : list[list[int]]
            The dimensions of the residual layers. For example [[x, y, z], [z, y, x]] will create two residual layers,
            or 4 blocks, with the given dimensions: x -> y -> z -> y -> x.
        act : str, optional
            The activation function to use in the hidden layers, by default "ReLU".
        act_out : str, optional
            The activation function to use in the output layer, by default "Identity".
        use_batchnorm : bool, optional
            Whether to use batch normalization, by default True.
        use_batchnorm_input : bool, optional
            Whether to use batch normalization in the input layer, by default False.
        use_layernorm_input : bool, optional
            Whether to use feature layer normalization in the input layer, by default False.
        dropout : float, optional
            The dropout probability, by default 0.0.
        reset_last_layer : bool, optional
            If True will set weights to 1 and bias to 0 in the output layer, by default False.
        categories : np.ndarray, optional
            Array of categories for each categorical feature, by default None. If provided, the network will include an
            embedding layer before the first hidden layer.
        act_kwargs : Any, optional
            Additional arguments to pass to the activation function. Does not apply to the output layer.

        References
        ----------
        [1] - Identity Mappings in Deep Residual Networks: https://arxiv.org/abs/1603.05027.
        [2] - Revisiting Deep Learning Models for Tabular Data: https://arxiv.org/abs/2106.11959v2

        """
        super().__init__()

        if len(numer_idx) == 0:
            raise NotImplementedError("No numerical features found!")

        input_dim = len(numer_idx)

        self.numer_idx = nn.parameter.Parameter(torch.tensor(numer_idx, dtype=torch.int64), requires_grad=False)
        self.categ_idx = nn.parameter.Parameter(torch.tensor(categ_idx, dtype=torch.int64), requires_grad=False)

        if use_batchnorm_input and use_layernorm_input:
            raise ValueError("Cannot use both batchnorm and layernorm in the input layer.")

        if res_layers is None:
            if num_blocks is None or n_hidden is None:
                raise ValueError("num_blocks and n_hidden must be provided if res_layers is None.")

            res_layers = [[n_hidden] * (block_size + 1)] * num_blocks
        else:
            if num_blocks is not None or n_hidden is not None:
                logging.warning("Ignoring num_blocks and n_hidden as res_layers is provided.")

        if categories is not None:
            embedding_dim = res_layers[0][0]

            if embedding_dim % 2 != 0:
                raise ValueError("Number of hidden units must be even for categorical embeddings.")

            self.embed = True

            self.numer_embedding = nn.Linear(input_dim, embedding_dim // 2)
            self.categ_embedding = CategoricalEmbedder(categories, embedding_dim // 2, sum_embeddings=True)
        else:
            self.embed = False

        self.layers = nn.ModuleList()

        if self.embed:
            self.layers.append(get_activation(act, **act_kwargs))
            self.layers.append(nn.Dropout(dropout))
        else:
            input_layer = ResNetInput(
                n_in=input_dim if not self.embed else res_layers[0][0],
                n_out=res_layers[0][0],
                act=act,
                use_batchnorm_input=use_batchnorm_input,
                use_layernorm_input=use_layernorm_input,
                dropout=dropout,
                **act_kwargs,
            )
            self.layers.add_module("input_layer", input_layer)

        for i, layers_dim in enumerate(res_layers):
            res_layer = ResidualFeedforwardLayer(
                layers_dim=layers_dim,
                act=act,
                use_batchnorm=use_batchnorm,
                dropout=dropout,
                **act_kwargs,
            )
            self.layers.add_module(f"res_layer{i}", res_layer)

        output_layer = ResNetPrediction(
            input_dim=res_layers[-1][-1],
            output_dim=output_dim,
            act=act,
            act_out=act_out,
            use_batchnorm=use_batchnorm,
            **act_kwargs,
        )
        self.layers.add_module("output_layer", output_layer)

        self.reset_last_layer = reset_last_layer
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.reset_last_layer:
            self.layers.output_layer.layers[0].weight.data.fill_(1.0)
            self.layers.output_layer.layers[0].bias.data.fill_(0.0)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        if self.embed:
            X_categ = X[:, self.categ_idx].to(torch.int64)
            X_numer = X[:, self.numer_idx]

            X_categ = self.categ_embedding(X_categ).squeeze(dim=1)
            X_numer = self.numer_embedding(X_numer)

            X = torch.cat([X_categ, X_numer], dim=1)

        for layer in self.layers:
            X = layer(X)

        return X
