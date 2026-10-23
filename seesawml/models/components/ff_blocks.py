from typing import cast

import torch
from torch import nn

from seesawml.models.components.activations import GeGLU, SwiGLU
from seesawml.models.components.norms import select_norm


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
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, dim_out),
                nn.Dropout(dropout),
            ]
            if not output_dropout:
                layers = layers[:-1]
        else:
            layers += [
                nn.Linear(dim, hidden),
                nn.GELU(),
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


class DeepFFBlock(FFBlock):
    """A stack of feed-forward blocks with optional residual connections."""

    def __init__(self, blocks: list[FFBlock], residual_flags: list[bool]) -> None:
        super().__init__()
        if len(blocks) != len(residual_flags):
            raise ValueError("blocks and residual_flags must have the same length")

        self.blocks = nn.ModuleList(blocks)
        self.residual_flags = residual_flags

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        for block, residual in zip(self.blocks, self.residual_flags):
            out = block(x, mask=mask)
            x = x + out if residual else out
        return x

    def varlen_forward(self, x: torch.Tensor, culens: torch.Tensor) -> torch.Tensor:
        for block, residual in zip(self.blocks, self.residual_flags):
            out = cast(FFBlock, block).varlen_forward(x, culens)
            x = x + out if residual else out
        return x


def _make_ff_block(
    activation: str,
    dim: int,
    mult: float,
    dropout: float,
    norm_type: str | None,
    dim_out: int | None,
    output_dropout: bool,
) -> FFBlock:
    match activation.lower():
        case "relu":
            return ReLUNet(dim, mult, dropout, norm_type, dim_out, output_dropout)
        case "gelu":
            return GELUNet(dim, mult, dropout, norm_type, dim_out, output_dropout)
        case "geglu":
            return GeGLUNet(dim, mult, dropout, norm_type, dim_out, output_dropout)
        case "swiglu":
            return SwiGLUNet(dim, mult, dropout, norm_type, dim_out, output_dropout)
        case _:
            raise ValueError(f"Unsupported activation function: {activation}")


def select_ff_block(
    activation: str,
    dim: int,
    mult: float = 4,
    dropout: float = 0.1,
    norm_type: str | None = None,
    dim_out: int | None = None,
    output_dropout: bool = True,
    depth: int = 1,
    residual: bool = False,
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
    depth : int, optional
        Number of feed-forward blocks to stack. Must be at least 1. With `depth > 1` the blocks
        are stacked into a single module, where every block maps `dim -> dim` except the last one
        which maps `dim -> dim_out`. Intermediate blocks always apply output dropout, and only the
        final block honours `output_dropout`. Default is 1.
    residual : bool, optional
        Whether to add a residual connection around each block, including a single block at
        `depth == 1`. A residual is only applied to blocks whose input and output dimensions
        match, so it is skipped when `dim_out` differs from `dim`.

    Returns
    -------
    nn.Module
        The constructed feed-forward block. A bare single block when `depth == 1` and `residual`
        is off (or dimensions differ), a `DeepFFBlock` wrapping that single block when `residual`
        is on and dimensions match, otherwise a `DeepFFBlock` wrapping the stack.

    Notes
    -----
    Activation-specific behaviour:

    - `"relu"`: Linear -> ReLU -> Linear.
    - `"gelu"`: Linear -> GELU -> Linear.
    - `"geglu"`: Gated linear unit with GELU gate. First projection doubles the hidden dim for
    the gating mechanism, so the effective parameter count is higher than non-gated variants at the same `mult`.
    - `"swiglu"`: Gated linear unit with SiLU (Swish) gate, same doubling behaviour as GeGLU.
    Preferred for transformer FFN layers (used in LLaMA-style models).

    """
    if depth < 1 or type(depth) is not int:
        raise ValueError("Depth must be a positive integer!")

    if depth == 1:
        block = _make_ff_block(activation, dim, mult, dropout, norm_type, dim_out, output_dropout)
        resolved_out = dim if dim_out is None else dim_out
        if residual and resolved_out == dim:
            return DeepFFBlock([block], [True])
        return block

    if dim_out is None:
        dim_out = dim

    blocks: list[FFBlock] = []
    residual_flags: list[bool] = []
    for i in range(depth):
        is_last = i == depth - 1
        block_out = dim_out if is_last else dim
        blocks.append(
            _make_ff_block(
                activation,
                dim,
                mult,
                dropout,
                norm_type,
                block_out,
                output_dropout if is_last else True,
            )
        )
        residual_flags.append(residual and block_out == dim)

    return DeepFFBlock(blocks, residual_flags)
