import torch
from torch import nn

from seesawml.models.activations import GeGLU, SwiGLU
from seesawml.models.transformers.norms import select_norm


def _hidden_dim(dim: int, mult: float) -> int:
    if mult <= 0:
        raise ValueError("mult must be non-zero and positive!")
    return int(dim * mult)


class FFBlock(nn.Module):
    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        raise NotImplementedError

    def varlen_forward(self, x: torch.Tensor, culens: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class ReLUNet(FFBlock):
    def __init__(
        self,
        dim: int,
        mult: float = 2,
        dropout: float = 0.1,
        norm_type: str | None = None,
        dim_out: int | None = None,
        output_dropout: bool = True,
    ) -> None:
        super().__init__()
        hidden = _hidden_dim(dim, mult)

        if dim_out is None:
            dim_out = dim

        self.norm = None
        if norm_type is not None:
            self.norm, _ = select_norm(norm_type, dim, allowed={"LayerNorm", "RMSNorm", "SetNorm"})

        layers: list[nn.Module] = []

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

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.norm is not None:
            x = self.norm(x, mask=mask)

        return self.layers(x)

    def varlen_forward(self, x: torch.Tensor, culens: torch.Tensor) -> torch.Tensor:
        if self.norm is not None:
            x = self.norm.varlen_forward(x, culens)

        return self.layers(x)


class GELUNet(FFBlock):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        dropout: float = 0.1,
        norm_type: str | None = None,
        dim_out: int | None = None,
        output_dropout: bool = True,
    ) -> None:
        super().__init__()
        if dim_out is None:
            dim_out = dim

        self.norm = None
        if norm_type is not None:
            self.norm, _ = select_norm(norm_type, dim, allowed={"LayerNorm", "RMSNorm", "SetNorm"})

        layers: list[nn.Module] = []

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

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.norm is not None:
            x = self.norm(x, mask=mask)

        return self.layers(x)

    def varlen_forward(self, x: torch.Tensor, culens: torch.Tensor) -> torch.Tensor:
        if self.norm is not None:
            x = self.norm.varlen_forward(x, culens)

        return self.layers(x)


class GeGLUNet(FFBlock):
    def __init__(
        self,
        dim: int,
        mult: float = 4,
        dropout: float = 0.1,
        norm_type: str | None = None,
        dim_out: int | None = None,
        output_dropout: bool = True,
    ) -> None:
        super().__init__()
        hidden = _hidden_dim(dim, mult)

        if dim_out is None:
            dim_out = dim

        self.norm = None
        if norm_type is not None:
            self.norm, _ = select_norm(norm_type, dim, allowed={"LayerNorm", "RMSNorm", "SetNorm"})

        layers: list[nn.Module] = []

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

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.norm is not None:
            x = self.norm(x, mask=mask)

        return self.layers(x)

    def varlen_forward(self, x: torch.Tensor, culens: torch.Tensor) -> torch.Tensor:
        if self.norm is not None:
            x = self.norm.varlen_forward(x, culens)

        return self.layers(x)


class SwiGLUNet(FFBlock):
    def __init__(
        self,
        dim: int,
        mult: float = 2,
        dropout: float = 0.1,
        norm_type: str | None = None,
        dim_out: int | None = None,
        output_dropout: bool = True,
    ) -> None:
        super().__init__()
        hidden = _hidden_dim(dim, mult)

        if dim_out is None:
            dim_out = dim

        self.norm = None
        if norm_type is not None:
            self.norm, _ = select_norm(norm_type, dim, allowed={"LayerNorm", "RMSNorm", "SetNorm"})

        layers: list[nn.Module] = []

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

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.norm is not None:
            x = self.norm(x, mask=mask)

        return self.layers(x)

    def varlen_forward(self, x: torch.Tensor, culens: torch.Tensor) -> torch.Tensor:
        if self.norm is not None:
            x = self.norm.varlen_forward(x, culens)

        return self.layers(x)


def select_ff_block(
    activation: str,
    dim: int,
    mult: float = 4,
    dropout: float = 0.1,
    norm_type: str | None = None,
    dim_out: int | None = None,
    output_dropout: bool = True,
) -> FFBlock:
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
    norm_type : str or None, optional
        Normalization type to apply before the feed-forward layers. If None, no normalization is applied.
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
        return ReLUNet(dim, mult, dropout, norm_type, dim_out, output_dropout)
    elif activation.lower() == "gelu":
        return GELUNet(dim, _hidden_dim(dim, mult), dropout, norm_type, dim_out, output_dropout)
    elif activation.lower() == "geglu":
        return GeGLUNet(dim, mult, dropout, norm_type, dim_out, output_dropout)
    elif activation.lower() == "swiglu":
        return SwiGLUNet(dim, mult, dropout, norm_type, dim_out, output_dropout)
    else:
        raise ValueError(f"Unsupported activation function: {activation}")
