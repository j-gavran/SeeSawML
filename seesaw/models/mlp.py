import logging
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from seesaw.models.activations import get_activation
from seesaw.models.categ_embeddings import setup_categ_embeddings
from seesaw.models.numer_embeddings import setup_numer_embeddings
from seesaw.models.ple import PiecewiseEncodingLayer


class FeatureLayerNorm(nn.Module):
    def __init__(
        self,
        input_dim: int,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        bias: bool = True,
    ) -> None:
        """Layer normalization for features (dim=0).

        See: https://afterhoursresearch.hashnode.dev/batch-normalization-layer-normalization-and-root-mean-square-layer-normalization-a-comprehensive-guide-with-python-implementations

        Parameters
        ----------
        input_dim : int
            Dimension of the input tensor.
        eps : float, optional
            Epsilon value to avoid division by zero, by default 1e-5
        elementwise_affine : bool, optional
            Apply a learnable affine transformation after normalization, by default True.
        bias : bool, optional
            Use bias in affine transformation, by default True.
        """
        super().__init__()

        self.input_dim = input_dim
        self.eps = eps
        self.elementwise_affine = elementwise_affine

        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.empty(self.input_dim))
            if bias:
                self.bias = nn.Parameter(torch.empty(self.input_dim))
            else:
                self.register_parameter("bias", None)
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.elementwise_affine:
            nn.init.ones_(self.weight)
            if self.bias is not None:
                nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if len(x) == 0 or x.shape[0] == 1:
            return x

        var, mean = torch.var_mean(x, dim=0, keepdim=True, correction=0)
        x = (x - mean) / torch.sqrt(var + self.eps)

        if self.elementwise_affine:
            if self.bias is not None:
                x = x * self.weight + self.bias
            else:
                x = x * self.weight  # type: ignore[unreachable]

        return x


class FeedforwardLayer(nn.Module):
    def __init__(
        self,
        n_in: int,
        n_out: int,
        act: str | None,
        use_batchnorm: bool,
        use_layernorm: bool = False,
        dropout: float = 0.0,
        act_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()

        if act_kwargs is None:
            act_kwargs = {}

        self.layers = nn.ModuleList()

        if use_batchnorm:
            self.layers.append(nn.BatchNorm1d(n_in))

        if use_layernorm:
            self.layers.append(FeatureLayerNorm(n_in))

        self.layers.append(nn.Linear(n_in, n_out))

        act_func = get_activation(act, **act_kwargs)
        self.layers.append(act_func)

        if dropout > 0.0:
            self.layers.append(nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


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
        use_batchnorm_input : bool, optional
            Whether to use batch normalization in the input layer, by default False.
        dropout : float, optional
            Dropout rate, by default 0.0.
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
        """
        super().__init__()
        self.has_numer, self.has_categ = len(numer_idx) > 0, len(categ_idx) > 0

        self.numer_idx = nn.parameter.Parameter(torch.tensor(numer_idx, dtype=torch.int64), requires_grad=False)
        self.categ_idx = nn.parameter.Parameter(torch.tensor(categ_idx, dtype=torch.int64), requires_grad=False)

        if use_batchnorm_input and use_layernorm_input:
            raise ValueError("Cannot use both batchnorm and layernorm in the input layer.")

        if layers_dim is None:
            if n_layers is None or n_hidden is None or output_dim is None:
                raise ValueError("n_layers, n_hidden and output_dim must be provided if layers_dim is None.")

            layers_dim = [len(numer_idx)] + [n_hidden] * n_layers + [output_dim]
        else:
            if n_layers is not None or n_hidden is not None:
                logging.warning("Ignoring n_layers and n_hidden as layers_dim is provided.")

        self.ple: PiecewiseEncodingLayer | None = None

        if ple_config_dct is not None:
            if not self.has_numer:
                raise ValueError("PiecewiseEncodingLayer requires numerical features!")

            if ple_config_dct.get("per_feature", False):
                ple_config_dct["num_features"] = len(numer_idx)

            ple_config_dct.pop("per_feature", None)
            self.ple = PiecewiseEncodingLayer(**ple_config_dct)

        embedding_dim = layers_dim[1]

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

        layers_dim[0] = embedding_output_dim

        self.layers = nn.ModuleList()

        input_layer = FeedforwardLayer(
            n_in=layers_dim[0],
            n_out=layers_dim[1],
            act=act,
            use_batchnorm=use_batchnorm_input,
            use_layernorm=use_layernorm_input,
            dropout=input_dropout if dropout == 0.0 else dropout,
            act_kwargs=act_kwargs,
        )
        self.layers.add_module("input_layer", input_layer)

        for i in range(1, len(layers_dim) - 2):
            n_in, n_out = layers_dim[i], layers_dim[i + 1]
            layer = FeedforwardLayer(
                n_in=n_in,
                n_out=n_out,
                act=act,
                use_batchnorm=use_batchnorm,
                dropout=dropout,
                act_kwargs=act_kwargs,
            )
            self.layers.add_module(f"layer{i}", layer)

        output_layer = FeedforwardLayer(
            n_in=layers_dim[-2],
            n_out=layers_dim[-1],
            act=act_out,
            use_batchnorm=use_batchnorm,
            dropout=False,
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
