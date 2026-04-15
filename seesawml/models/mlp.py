import logging
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from f9columnar.ml.nn_scalers import NNDatasetScaler

from seesawml.models.embeddings.config import FlatPreprocessorConfig
from seesawml.models.embeddings.preprocessors import FlatPreprocessor
from seesawml.models.layers import FeedForwardLayer


class MLP(nn.Module):
    def __init__(
        self,
        numer_idx: np.ndarray,
        categ_idx: np.ndarray,
        preprocessor_config: FlatPreprocessorConfig,
        output_dim: int | None = None,
        n_layers: int | None = None,
        layers_dim: list[int] | None = None,
        act: str = "ReLU",
        act_out: str | None = None,
        use_batchnorm: bool = False,
        dropout: float = 0.0,
        categories: np.ndarray | None = None,
        nn_scaler: NNDatasetScaler | None = None,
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
            Number of hidden layers, by default None. Each hidden layer has `preprocessor_config.embedding_dim` units.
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
        preprocessor_config : FlatPreprocessorConfig
            Configuration for the flat preprocessor. `embedding_dim` sets the size of the
            MLP hidden layers when `layers_dim` is not provided.
        nn_scaler : NNDatasetScaler | None, optional
            If provided, the scaler will be applied to the input features before processing.
        act_kwargs : Any, optional
            Additional arguments to pass to the activation function. Does not apply to the output layer.
        """
        super().__init__()

        embedding_dim = preprocessor_config.embedding_dim

        if layers_dim is None:
            if n_layers is None or output_dim is None:
                raise ValueError("n_layers and output_dim must be provided if layers_dim is None.")

            layers_dim = [len(numer_idx) + len(categ_idx)] + [embedding_dim] * n_layers + [output_dim]
        else:
            if n_layers is not None:
                logging.warning("Ignoring n_layers as layers_dim is provided.")

        self.flat_preprocessor = FlatPreprocessor(
            config=preprocessor_config,
            numer_idx=numer_idx,
            categ_idx=categ_idx,
            categories=categories,
            nn_scaler=nn_scaler,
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
