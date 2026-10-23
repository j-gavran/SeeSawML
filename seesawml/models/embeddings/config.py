from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from dataclasses import fields as dc_fields
from typing import Any, Literal, cast, get_args

import torch
from torch.utils import _pytree as pytree

from seesawml.models.embeddings.periodic import PeriodicSpec
from seesawml.models.embeddings.piecewise import PiecewiseSpec

VariableKind = Literal["continuous", "categorical", "vector"]
TransformKind = Literal[
    "none",
    "log",
    "log1p",
    "tanh",
    "standard",
    "minmax",
    "logit",
    "standard_logit",
    "periodic",
    "quantile_piecewise",
    "learnable_piecewise",
    "learnable_periodic",
    "onehot",
]

VARIABLE_KINDS: frozenset[str] = frozenset(get_args(VariableKind))
TRANSFORMS: frozenset[str] = frozenset(get_args(TransformKind))
NN_SCALER_TRANSFORMS: frozenset[str] = frozenset({"standard", "minmax", "logit", "standard_logit"})
PIECEWISE_TRANSFORMS: frozenset[str] = frozenset({"quantile_piecewise", "learnable_piecewise"})
PERIODIC_TRANSFORMS: frozenset[str] = frozenset({"learnable_periodic"})


@dataclass(frozen=True)
class FieldSpec:
    """Schema entry for one input feature.

    | Kind          | jagged dense  | jagged varlen | event scalar |
    |---------------|---------------|---------------|--------------|
    | `continuous`  | `[B, N]`      | `[T]`         | `[B]`        |
    | `categorical` | `[B, N]` int  | `[T]` int     | `[B]` int    |
    | `vector`      | `[B, N, F]`   | `[T, F]`      | `[B, F]`     |

    - A field is one feature (pT, b-tag, charge)
    - A modality is a collection of fields that together describe one kind
      of object (a jet is pT + eta + phi + energy + b-tag).
    - A token is one instance of a modality (a specific jet in a specific event, or the event's MET bundle).

    - Each modality has its own FieldSpec list - the fields that describe one object of that kind.
    - Each modality has its own embedder (ParticleEmbedder, EventEmbedder, etc.) - which knows how to
      turn those fields into tokens.
    - Each modality gets a unique integer ID stamped onto every token it produces - so the backbone knows
      which tokens came from where.
    - Modalities are concatenated into a single sequence by the composer, then the backbone attends across
      all of them jointly.
    - Modalities are declared by the user's config, not by physics.

    """

    name: str
    kind: VariableKind
    cardinalities_per_source: Mapping[str, int] | None = None
    dim: int | None = None  # required for kind="vector"
    transform: TransformKind = "none"
    piecewise: PiecewiseSpec | None = None
    periodic: PeriodicSpec | None = None


@dataclass
class SideTokens:
    """Per-sample tokens that bypass varlen packing.

    CLS, registers, and event-level tokens live here. Always dense
    `[B, n_side, D]` regardless of main-stream layout. `slices` is Python
    metadata used only on the eager/compile path.
    """

    tokens: torch.Tensor  # [B, n_side, D]
    modality_ids: torch.Tensor  # [B, n_side] long
    slices: dict[str, tuple[int, int]] = field(default_factory=dict)  # (start, stop) int pairs


@dataclass
class DenseTokenStream:
    tokens: torch.Tensor  # [B, N, D]
    valid: torch.Tensor  # [B, N] bool, True = real token
    modality_ids: torch.Tensor  # [B, N] long
    kinematics: torch.Tensor | None = None  # [B, N, 4] (E, px, py, pz) or None
    has_kin: torch.Tensor | None = None  # [B, N] bool or None if kinematics is None
    side: SideTokens | None = None
    known_max_seqlen: int = 0
    source_ids: torch.Tensor | None = None  # [B] long, one source_id per sample
    # [B] long, one source-name index per sample
    source_name_indices: torch.Tensor | None = None

    layout: str = "dense"

    @property
    def batch_size(self) -> int:
        return self.tokens.shape[0]


@dataclass
class VarlenTokenStream:
    tokens: torch.Tensor  # [T_total, D]
    cu_seqlens: torch.Tensor  # [B+1] int32, cu_seqlens[0]=0, cu_seqlens[-1]=T_total
    max_seqlen: int
    modality_ids: torch.Tensor  # [T_total] long
    kinematics: torch.Tensor | None = None  # [T_total, 4] or None
    has_kin: torch.Tensor | None = None  # [T_total] bool
    side: SideTokens | None = None
    source_ids: torch.Tensor | None = None  # [B] long, one source_id per sample
    # [T_total] long, one source-name index per token
    source_name_indices: torch.Tensor | None = None

    layout: str = "varlen"

    @property
    def batch_size(self) -> int:
        return self.cu_seqlens.shape[0] - 1


def register_dataclass_pytree(cls: type) -> None:
    """Registers dataclasses as pytrees. This lets torch.compile, torch.func,
    and vmap treat them as structured torch.tensor containers rather than
    Python objects. Without this, Dynamo conservatively graph-breaks on
    dataclass construction.
    """

    names = [f.name for f in dc_fields(cls)]

    def _flatten(obj: Any) -> tuple[list[Any], list[str]]:
        return [getattr(obj, n) for n in names], names

    def _unflatten(values: Iterable[Any], context: list[str]) -> Any:
        return cls(**dict(zip(context, values)))

    pytree.register_pytree_node(cls, _flatten, _unflatten)


register_dataclass_pytree(SideTokens)
register_dataclass_pytree(DenseTokenStream)
register_dataclass_pytree(VarlenTokenStream)


def is_tracing() -> bool:
    """True if we're inside torch.jit.trace or torch.onnx.export tracing.

    Used to skip Python-level shape checks that would emit spurious tracer
    warnings. The check is evaluated at module-load-cost once per forward.
    """
    return torch.jit.is_tracing()


def build_field_spec(
    spec: Mapping[str, Any],
    cardinalities_per_source: Mapping[str, Mapping[str, int]] | None = None,
    bins_per_source: Mapping[str, Any] | None = None,
) -> FieldSpec:
    """Build a single `FieldSpec` from a YAML-style dict.

    `kind="categorical"` fields are always per-source: `cardinalities_per_source`
    (`{field: {source: card}}`, populated by the composer from fitted scalers) is
    required and sizes one embedding table per source.
    """
    name, kind = str(spec["name"]), str(spec["kind"])

    if kind not in VARIABLE_KINDS:
        raise ValueError(f"Field '{name}': unsupported kind '{kind}'. Expected one of {sorted(VARIABLE_KINDS)}.")

    transform = str(spec.get("transform", "none"))
    if transform not in TRANSFORMS:
        raise ValueError(f"Field '{name}': unsupported transform '{transform}'. Expected one of {sorted(TRANSFORMS)}.")

    cards_per_source: Mapping[str, int] | None = None
    if kind == "categorical":
        field_cards = cardinalities_per_source.get(name) if cardinalities_per_source is not None else None
        if not field_cards:
            raise ValueError(
                f"Field '{name}': per-source cardinalities are required for categorical fields. "
                "Fit categorical scalers (run `seesawml scale`) so the composer can auto-derive them."
            )
        cards_per_source = dict(field_cards)

    piecewise_cfg = spec.get("piecewise", None)
    piecewise_spec: PiecewiseSpec | None = None
    if piecewise_cfg is not None:
        piecewise_spec = PiecewiseSpec(**{k: v for k, v in dict(piecewise_cfg).items()})

    if transform == "quantile_piecewise" and bins_per_source is not None:
        field_bins = bins_per_source.get(name, None) if hasattr(bins_per_source, "get") else None
        if field_bins:
            if piecewise_spec is None:
                piecewise_spec = PiecewiseSpec(bins_per_source=dict(field_bins))
            elif piecewise_spec.bins_per_source is None:
                piecewise_spec = replace(piecewise_spec, bins_per_source=dict(field_bins))

    periodic_cfg = spec.get("periodic", None)
    periodic_spec: PeriodicSpec | None = None

    if periodic_cfg is not None:
        periodic_spec = PeriodicSpec(**{k: v for k, v in dict(periodic_cfg).items()})

    return FieldSpec(
        name=name,
        kind=cast(VariableKind, kind),
        cardinalities_per_source=cards_per_source,
        dim=int(spec["dim"]) if spec.get("dim") is not None else None,
        transform=cast(TransformKind, transform),
        piecewise=piecewise_spec,
        periodic=periodic_spec,
    )
