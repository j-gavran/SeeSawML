import torch
from torch import nn

from seesawml.models.activations import GeGLU, SwiGLU


def _hidden_dim(dim: int, mult: float) -> int:
    if mult <= 0:
        raise ValueError("mult must be non-zero and positive!")
    return int(dim * mult)


class ReLUNet(nn.Module):
    def __init__(
        self,
        dim: int,
        mult: float = 2,
        dropout: float = 0.1,
        use_layernorm: bool = True,
        dim_out: int | None = None,
        output_dropout: bool = True,
    ) -> None:
        super().__init__()
        hidden = _hidden_dim(dim, mult)

        if dim_out is None:
            dim_out = dim

        layers: list[nn.Module] = []

        if use_layernorm:
            layers += [nn.LayerNorm(dim)]

        if dropout > 0.0:
            layers += [
                nn.Linear(dim, hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, dim_out),
                nn.Dropout(dropout),
            ]
            if not output_dropout:
                layers = layers[:-1]
        else:
            layers += [
                nn.Linear(dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, dim_out),
            ]

        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class GELUNet(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        dropout: float = 0.1,
        use_layernorm: bool = True,
        dim_out: int | None = None,
        output_dropout: bool = True,
    ) -> None:
        super().__init__()
        if dim_out is None:
            dim_out = dim

        layers: list[nn.Module] = []

        if use_layernorm:
            layers += [nn.LayerNorm(dim)]

        if dropout > 0.0:
            layers += [
                nn.Linear(dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, dim_out),
                nn.Dropout(dropout),
            ]
            if not output_dropout:
                layers = layers[:-1]
        else:
            layers += [
                nn.Linear(dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, dim_out),
            ]

        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class GeGLUNet(nn.Module):
    def __init__(
        self,
        dim: int,
        mult: float = 4,
        dropout: float = 0.1,
        use_layernorm: bool = True,
        dim_out: int | None = None,
        output_dropout: bool = True,
    ) -> None:
        super().__init__()
        hidden = _hidden_dim(dim, mult)

        if dim_out is None:
            dim_out = dim

        layers: list[nn.Module] = []

        if use_layernorm:
            layers += [nn.LayerNorm(dim)]

        if dropout > 0.0:
            layers += [
                nn.Linear(dim, hidden * 2),
                GeGLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, dim_out),
                nn.Dropout(dropout),
            ]
            if not output_dropout:
                layers = layers[:-1]
        else:
            layers += [
                nn.Linear(dim, hidden * 2),
                GeGLU(),
                nn.Linear(hidden, dim_out),
            ]

        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class SwiGLUNet(nn.Module):
    def __init__(
        self,
        dim: int,
        mult: float = 2,
        dropout: float = 0.1,
        use_layernorm: bool = True,
        dim_out: int | None = None,
        output_dropout: bool = True,
    ) -> None:
        super().__init__()
        hidden = _hidden_dim(dim, mult)

        if dim_out is None:
            dim_out = dim

        layers: list[nn.Module] = []

        if use_layernorm:
            layers += [nn.LayerNorm(dim)]

        if dropout > 0.0:
            layers += [
                nn.Linear(dim, hidden * 2),
                SwiGLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, dim_out),
                nn.Dropout(dropout),
            ]
            if not output_dropout:
                layers = layers[:-1]
        else:
            layers += [
                nn.Linear(dim, hidden * 2),
                SwiGLU(),
                nn.Linear(hidden, dim_out),
            ]

        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def select_ff_block(
    activation: str,
    dim: int,
    mult: float = 4,
    dropout: float = 0.1,
    use_layernorm: bool = True,
    dim_out: int | None = None,
    output_dropout: bool = True,
) -> nn.Module:
    """Instantiate a feed-forward block by activation name.

    Parameters
    ----------
    activation : str
        Activation function to use. One of `"relu"`, `"gelu"`, `"geglu"`, `"swiglu"`.
    dim : int
        Input (and default output) dimension.
    mult : float, optional
        Hidden dimension multiplier. `mult > 1` expands (standard FFN), `mult < 1` contracts
        (hourglass). Hidden dim is computed as `int(dim * mult)`. Default is 4.
    dropout : float, optional
        Dropout probability applied after the activation. Default is 0.1.
    use_layernorm : bool, optional
        Whether to apply LayerNorm before the projection. Default is True.
    dim_out : int or None, optional
        Output dimension. Defaults to `dim` if None.
    output_dropout : bool, optional
        Whether to apply dropout after the output projection. Default is True.

    Returns
    -------
    nn.Module
        The constructed feed-forward block.

    Notes
    -----
    Activation-specific behaviour:
        - `"relu"`: Linear -> ReLU -> Linear.
        - `"gelu"`: Linear -> GELU -> Linear.
        - `"geglu"`: Gated linear unit with GELU gate. First projection doubles the hidden dim
        for the gating mechanism, so the effective parameter count is higher than non-gated variants
        at the same `mult`.
        - `"swiglu"`: Gated linear unit with SiLU (Swish) gate, same doubling behaviour as GeGLU.
        Preferred for transformer FFN layers (used in LLaMA-style models).

    """
    if activation.lower() == "relu":
        return ReLUNet(dim, mult, dropout, use_layernorm, dim_out, output_dropout)
    elif activation.lower() == "gelu":
        return GELUNet(dim, _hidden_dim(dim, mult), dropout, use_layernorm, dim_out, output_dropout)
    elif activation.lower() == "geglu":
        return GeGLUNet(dim, mult, dropout, use_layernorm, dim_out, output_dropout)
    elif activation.lower() == "swiglu":
        return SwiGLUNet(dim, mult, dropout, use_layernorm, dim_out, output_dropout)
    else:
        raise ValueError(f"Unsupported activation function: {activation}")
