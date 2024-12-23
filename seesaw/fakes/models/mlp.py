from typing import Any

import torch
import torch.nn as nn

from seesaw.fakes.models.activations import get_activation


class FeedforwardLayer(nn.Module):
    def __init__(
        self,
        n_in: int,
        n_out: int,
        act: str | None,
        use_batchnorm: bool,
        dropout: float = 0.0,
        act_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()

        if act_kwargs is None:
            act_kwargs = {}

        self.layers = nn.ModuleList()

        if use_batchnorm:
            self.layers.append(nn.BatchNorm1d(n_in))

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
        layers_dim: list[int],
        act: str = "ReLU",
        act_out: str | None = None,
        use_batchnorm: bool = False,
        use_batchnorm_input: bool = False,
        dropout: float = 0.0,
        **act_kwargs: Any,
    ) -> None:
        """Multi-layer perceptron (MLP) neural network.

        Parameters
        ----------
        layers_dim : list[int]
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
        act_kwargs : Any, optional
            Additional arguments to pass to the activation function. Does not apply to the output layer.
        """
        super().__init__()
        self.layers = nn.ModuleList()

        input_layer = FeedforwardLayer(
            n_in=layers_dim[0],
            n_out=layers_dim[1],
            act=act,
            use_batchnorm=use_batchnorm_input,
            dropout=dropout,
            act_kwargs=act_kwargs,
        )

        output_layer = FeedforwardLayer(
            n_in=layers_dim[-2],
            n_out=layers_dim[-1],
            act=act_out,
            use_batchnorm=use_batchnorm,
            dropout=False,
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

        self.layers.add_module("output_layer", output_layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x
