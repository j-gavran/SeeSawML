from dataclasses import dataclass, field
from dataclasses import fields as dc_fields
from typing import Literal

import torch
from torch.utils import _pytree as pytree


@dataclass(frozen=True)
class FieldSpec:
    """Schema entry for one input feature.

    | Kind          | jagged dense | jagged varlen | event scalar |
    |---------------|------------------------------|--------------|
    | `continuous`  | `[B, N]`      | `[T]`        | `[B]`        |
    | `categorical` | `[B, N]` int  | `[T]` int    | `[B]` int    |
    | `vector`      | `[B, N, F]`   | `[T, F]`     | `[B, F]`     |

    """

    name: str
    kind: Literal["continuous", "categorical", "vector"]
    cardinality: int | None = None  # required for kind="categorical"
    dim: int | None = None  # required for kind="vector"
    transform: Literal["none", "log1p", "standard", "minmax", "logit", "standard_logit", "periodic"] = "none"


@dataclass
class SideTokens:
    """Per-sample tokens that bypass varlen packing.

    CLS, registers, and event-level tokens live here. Always dense
    `[B, n_side, D]` regardless of main-stream layout. `slices` is Python
    metadata used only on the eager/compile path.
    """

    tokens: torch.Tensor  # [B, n_side, D]
    modality_ids: torch.Tensor  # [B, n_side] long
    slices: dict[str, tuple[int, int]] = field(default_factory=dict)
    # (start, stop) int pairs rather than slice() objects because pytree and
    # ONNX tracing both handle tuples better than slices.


@dataclass
class DenseTokenStream:
    tokens: torch.Tensor  # [B, N, D]
    valid: torch.Tensor  # [B, N] bool, True = real token
    modality_ids: torch.Tensor  # [B, N] long
    kinematics: torch.Tensor | None = None  # [B, N, 4] (E, px, py, pz) or None
    has_kin: torch.Tensor | None = None  # [B, N] bool; None iff kinematics is None
    side: SideTokens | None = None

    layout: str = "dense"

    @property
    def batch_size(self) -> int:
        return self.tokens.shape[0]


@dataclass
class VarlenTokenStream:
    tokens: torch.Tensor  # [T_total, D]
    cu_seqlens: torch.Tensor  # [B+1] int32, cu_seqlens[0]=0, cu_seqlens[-1]=T_total
    max_seqlen: torch.Tensor  # 0-d int32 torch.tensor (never a Python int on the stream)
    modality_ids: torch.Tensor  # [T_total] long
    kinematics: torch.Tensor | None = None  # [T_total, 4] or None
    has_kin: torch.Tensor | None = None  # [T_total] bool
    side: SideTokens | None = None

    layout: str = "varlen"

    @property
    def batch_size(self) -> int:
        return self.cu_seqlens.shape[0] - 1


def _register_dataclass_pytree(cls) -> None:
    """Registers dataclasses as pytrees. This lets torch.compile, torch.func,
    and vmap treat them as structured torch.tensor containers rather than
    Python objects. Without this, Dynamo conservatively graph-breaks on
    dataclass construction.
    """

    names = [f.name for f in dc_fields(cls)]

    def _flatten(obj):
        return [getattr(obj, n) for n in names], names

    def _unflatten(values, context):
        return cls(**dict(zip(context, values)))

    pytree.register_pytree_node(cls, _flatten, _unflatten)


_register_dataclass_pytree(SideTokens)
_register_dataclass_pytree(DenseTokenStream)
_register_dataclass_pytree(VarlenTokenStream)


def is_tracing() -> bool:
    """True if we're inside torch.jit.trace or torch.onnx.export tracing.

    Used to skip Python-level shape checks that would emit spurious tracer
    warnings. The check is evaluated at module-load-cost once per forward.
    """
    return torch.jit.is_tracing()
