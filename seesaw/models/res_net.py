import logging
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from seesaw.models.categ_embeddings import setup_categ_embeddings
from seesaw.models.mlp import FeedforwardLayer
from seesaw.models.numer_embeddings import setup_numer_embeddings
from seesaw.models.ple import PiecewiseEncodingLayer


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
        input_dropout: float = 0.0,
        categories: np.ndarray | None = None,
        numer_embedding_config_dct: dict[str, Any] | None = None,
        categ_embedding_config_dct: dict[str, Any] | None = None,
        ple_config_dct: dict[str, Any] | None = None,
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
        categories : np.ndarray, optional
            Array of categories for each categorical feature, by default None. If provided, the network will include an
            embedding layer before the first hidden layer.
        numer_embedding_config_dct : dict[str, Any] | None, optional
            Configuration dictionary for numerical embeddings, by default None.
        categ_embedding_config_dct : dict[str, Any] | None, optional
            Configuration dictionary for categorical embeddings, by default None.
        ple_config_dct : dict[str, Any] | None, optional
            Configuration dictionary for Piecewise Encoding Layer, by default None. If None, no PLE is used.
        act_kwargs : Any, optional
            Additional arguments to pass to the activation function. Does not apply to the output layer.

        References
        ----------
        [1] - Identity Mappings in Deep Residual Networks: https://arxiv.org/abs/1603.05027.
        [2] - Revisiting Deep Learning Models for Tabular Data: https://arxiv.org/abs/2106.11959v2

        """
        super().__init__()
        self.has_numer, self.has_categ = len(numer_idx) > 0, len(categ_idx) > 0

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

        self.ple: PiecewiseEncodingLayer | None = None

        if ple_config_dct is not None:
            if not self.has_numer:
                raise ValueError("PiecewiseEncodingLayer requires numerical features!")

            if ple_config_dct.get("per_feature", False):
                ple_config_dct["num_features"] = len(numer_idx)

            ple_config_dct.pop("per_feature", None)
            self.ple = PiecewiseEncodingLayer(**ple_config_dct)

        embedding_dim = res_layers[0][0]

        self.categorical_embedder = setup_categ_embeddings(
            categ_idx,
            categories,
            embedding_dim,
            categ_embedding_config_dct=categ_embedding_config_dct,
            valid_reductions=["sum", "mean", "reshape"],
        )

        if self.ple is not None and numer_embedding_config_dct is not None:
            numer_embedding_config_dct["input_dim"] = self.ple.bins

        self.numerical_embedder = setup_numer_embeddings(
            numer_idx,
            embedding_dim,
            numer_embedding_config_dct=numer_embedding_config_dct,
            valid_reductions=["sum", "mean", "reshape"],
        )

        embedding_output_dim = 0

        if self.categorical_embedder is not None:
            categ_reduction = self.categorical_embedder.embedding_reduction

            if categ_reduction == "reshape":
                embedding_output_dim += embedding_dim * len(categ_idx)
            else:
                embedding_output_dim += embedding_dim
        else:
            embedding_output_dim += len(categ_idx)

        if self.numerical_embedder is not None:
            numer_reduction = self.numerical_embedder.embedding_reduction

            if numer_reduction == "reshape":
                embedding_output_dim += embedding_dim * len(numer_idx)
            else:
                embedding_output_dim += embedding_dim
        else:
            embedding_output_dim += len(numer_idx)

        self.layers = nn.ModuleList()

        if embedding_output_dim != embedding_dim:
            input_layer = FeedforwardLayer(
                n_in=embedding_output_dim,
                n_out=embedding_dim,
                act=None,
                use_batchnorm=False,
                dropout=input_dropout if dropout == 0.0 else dropout,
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

        output_layer = FeedforwardLayer(
            n_in=res_layers[-1][-1],
            n_out=output_dim,
            act=act_out,
            use_batchnorm=False,
            **act_kwargs,
        )
        self.layers.add_module("output_layer", output_layer)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        if self.has_categ:
            X_categ = X[:, self.categ_idx]

        if self.has_numer:
            X_numer = X[:, self.numer_idx]

        if self.ple is not None:
            X_numer = self.ple(X_numer)

        if self.categorical_embedder is not None:
            X_categ = self.categorical_embedder(X_categ)

        if self.numerical_embedder is not None:
            X_numer = self.numerical_embedder(X_numer)

        if self.has_categ and self.has_numer:
            X = torch.cat([X_categ, X_numer], dim=1)
        elif self.has_categ:
            X = X_categ
        else:
            X = X_numer

        for layer in self.layers:
            X = layer(X)

        return X
