from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import nn

from seesawml.models.attention.attend import build_adjacency_mask
from seesawml.models.attention.flex_varlen import build_flex_varlen_cross_context
from seesawml.models.attention.layers import CrossAttention, VarlenCrossAttention
from seesawml.models.components.ff_blocks import select_ff_block
from seesawml.models.components.norms import select_norm
from seesawml.models.embeddings.config import DenseTokenStream, VarlenTokenStream


@dataclass(frozen=True)
class PoolingConfig:
    """Backbone pooling spec.

    Groups the two pooling knobs into one config so the backbone exposes
    a single `pooling` argument instead of two parallel ones.

    `kind`:

      - `"class"` - read the CLS side token (one shared vector for
        every task).
      - `"cross"` - cross-attention pool (`AttentionPooling` /
        `VarlenAttentionPooling`) over the post-backbone stream.

    `mode`:

      - `"shared"` - one pooled vector feeds every task's head
        (default; matches single-task legacy behaviour).
      - `"per_task"` - only valid with `kind="cross"`. Allocates one
        learnable query per task; each head reads its own slot.
    """

    kind: str = "class"
    mode: str = "shared"

    def __post_init__(self) -> None:
        if self.kind not in ("class", "cross"):
            raise ValueError(f"PoolingConfig.kind must be 'class' or 'cross', got {self.kind!r}.")
        if self.mode not in ("shared", "per_task"):
            raise ValueError(f"PoolingConfig.mode must be 'shared' or 'per_task', got {self.mode!r}.")
        if self.mode == "per_task" and self.kind != "cross":
            raise ValueError(
                f"PoolingConfig(mode='per_task') requires kind='cross', got kind={self.kind!r}. "
                "Per-task pooling is only supported on cross-attention pooling; switch to "
                "kind='cross' or use a shared CLS."
            )

    @classmethod
    def from_yaml(cls, cfg: Mapping[str, Any] | str | None) -> "PoolingConfig":
        """Parse a YAML `pooling:` block into a `PoolingConfig`.

        Accepts either a mapping (`{kind: ..., mode: ...}`) or a bare
        string (treated as `kind` with default `mode`). `None` returns
        the default config.
        """
        if cfg is None:
            return cls()
        if isinstance(cfg, str):
            return cls(kind=str(cfg))
        return cls(
            kind=str(cfg.get("kind", "class")),
            mode=str(cfg.get("mode", "shared")),
        )


class AttentionPooling(nn.Module):
    """Dense attention pooling: `num_queries` learned tokens cross-attend to `stream.tokens`.

    Returns `(B, num_queries, D)`. For scalar pooling use `num_queries=1`
    and squeeze at the call site.
    """

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        num_queries: int = 1,
        dropout: float = 0.1,
        pre_norm: bool = True,
        norm_type: str = "RMSNorm",
        qk_norm_type: str | None = None,
        talking_heads: bool = False,
        sdp_backend: dict[str, bool] | None = None,
    ) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.queries = nn.Parameter(torch.randn(num_queries, dim) * dim**-0.5)
        self.attn = CrossAttention(
            dim,
            heads=heads,
            dim_head=dim_head,
            dropout=dropout,
            pre_norm=pre_norm,
            norm_type=norm_type,
            qk_norm_type=qk_norm_type,
            talking_heads=talking_heads,
            sdp_backend=sdp_backend,
        )

    def forward(self, stream: DenseTokenStream) -> torch.Tensor:
        B = stream.tokens.shape[0]
        q = self.queries.unsqueeze(0).expand(B, -1, -1)  # (B, num_queries, D)
        mask = build_adjacency_mask(None, stream.valid, self.num_queries)
        return self.attn(q, stream.tokens, mask=mask)


class VarlenAttentionPooling(nn.Module):
    """Varlen attention pooling: `num_queries` learned tokens per sample cross-attend to the packed stream.

    Returns `(B, num_queries, D)`. Queries are dense per-sample (fixed
    count), so the output is dense even though the input is packed.
    """

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        num_queries: int = 1,
        dropout: float = 0.1,
        pre_norm: bool = True,
        norm_type: str = "RMSNorm",
        qk_norm_type: str | None = None,
        talking_heads: bool = False,
        sdp_backend: dict[str, bool] | None = None,
    ) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.queries = nn.Parameter(torch.randn(num_queries, dim) * dim**-0.5)
        self.attn = VarlenCrossAttention(
            dim,
            heads=heads,
            dim_head=dim_head,
            dropout=dropout,
            pre_norm=pre_norm,
            norm_type=norm_type,
            qk_norm_type=qk_norm_type,
            talking_heads=talking_heads,
            sdp_backend=sdp_backend,
        )

    def forward(self, stream: VarlenTokenStream) -> torch.Tensor:
        B = stream.cu_seqlens.shape[0] - 1
        device = stream.tokens.device
        t_q = B * self.num_queries
        t_k = stream.tokens.shape[0]

        q_packed = self.queries.unsqueeze(0).expand(B, -1, -1).reshape(t_q, -1)
        cu_seqlens_q = torch.arange(B + 1, device=device, dtype=stream.cu_seqlens.dtype) * self.num_queries

        ctx = build_flex_varlen_cross_context(cu_seqlens_q, stream.cu_seqlens, t_q, t_k)
        out = self.attn(q_packed, stream.tokens, ctx)  # (t_q, D)
        return out.view(B, self.num_queries, -1)


class FieldAttentionPool(nn.Module):
    """Pool over the per-field axis with a per-modality learnable query.

    Replaces the `sum_f h_f` reduction in `FieldEmbedder.encode` with a
    cross-attention read: each modality's learned row query attends over
    its `(..., F, dim)` stack and returns `(..., dim)`. Each modality
    keeps its own row query so jet- and electron-like modalities can
    learn independent "what matters" patterns. The cross-attention QKV /
    output projections (and optional FFN) are shared across modalities
    to keep the parameter count modest.

    With `depth > 1` the pool stacks `depth` Perceiver-style cross-
    attention layers: layer 0's query is the row query, layer i+1's
    query is the residual output of layer i. KV is the same field stack
    at every layer. Each layer has its own distinct weights (per-layer,
    not weight-shared across depth), matching the SeeSawML attention
    encoder convention. A final norm of type `norm_type` is applied to
    the post-stack output, mirroring the pre-norm transformer
    convention so the residual stream does not drift in scale through
    the downstream composer projection.

    Inputs come in three layouts depending on caller context:

    - dense particle: `(B, N, F, dim)`
    - varlen particle: `(T, F, dim)`
    - event scalar: `(B, F, dim)`

    Notes
    -----
    By default no F-axis key padding mask is applied. Non-finite per-
    cell values are zeroed upstream in `FieldEmbedder._apply_transform`
    and fully-padded rows are zeroed downstream by
    `ParticleEmbedder.zero_pad_tokens`. Because `CrossAttention`'s
    `to_q`, `to_kv`, and `to_out` use `bias=False`, a zero-valued field
    produces a zero key and a zero value, so its contribution to the
    weighted sum is exactly zero.

    The subtle case is partial padding: a row with some valid and some
    zero fields. The zero fields produce zero logits, which still take a
    uniform share of the softmax denominator and depress the valid
    weights by a `1 / (F + e^L * F_invalid)` factor. The output is still
    a valid pooled vector, just slightly attenuated. Callers that have
    a true per-cell validity mask can pass it via `field_mask` to get
    exact masking with an automatic guard against the fully-padded-row
    NaN softmax case.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        modality_names: list[str],
        depth: int = 1,
        dropout: float = 0.1,
        ff_block: str | None = None,
        ff_mult: float = 4.0,
        norm_type: str = "RMSNorm",
        qk_norm_type: str | None = None,
        talking_heads: bool = False,
        sdp_backend: dict[str, bool] | None = None,
    ) -> None:
        super().__init__()
        if not modality_names:
            raise ValueError("FieldAttentionPool requires at least one modality name!")
        if depth < 1:
            raise ValueError(f"FieldAttentionPool: depth must be >= 1, got {depth}.")

        self.dim = dim
        self.depth = depth
        self.row_query = nn.ParameterDict({name: nn.Parameter(torch.randn(dim) * dim**-0.5) for name in modality_names})

        self.attns = nn.ModuleList(
            [
                CrossAttention(
                    dim,
                    heads=heads,
                    dim_head=dim_head,
                    dropout=dropout,
                    pre_norm=True,
                    norm_type=norm_type,
                    qk_norm_type=qk_norm_type,
                    talking_heads=talking_heads,
                    sdp_backend=sdp_backend,
                )
                for _ in range(depth)
            ]
        )

        self.ffs: nn.ModuleList | None
        if ff_block is None:
            self.ffs = None
        else:
            self.ffs = nn.ModuleList(
                [
                    select_ff_block(
                        ff_block,
                        dim,
                        mult=ff_mult,
                        dropout=dropout,
                        norm_type=norm_type,
                        output_dropout=False,
                    )
                    for _ in range(depth)
                ]
            )

        self.final_norm, _ = select_norm(norm_type, dim, allowed={"LayerNorm", "RMSNorm"})

    def forward(
        self,
        stacked: torch.Tensor,
        modality_name: str,
        field_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pool `(..., F, dim)` over the F axis using `modality_name`'s query.

        Parameters
        ----------
        stacked : torch.Tensor
            Per-field embeddings of shape `(..., F, dim)`.
        modality_name : str
            Name of the modality whose row query to use. Must have been
            registered at construction time.
        field_mask : torch.Tensor or None, optional
            Optional boolean mask of shape `(..., F)` where `True` marks
            valid fields and `False` marks padded / missing fields. When
            given, padded fields are excluded from the softmax denominator
            (no per-cell weight leak). Rows that would mask every field
            are silently un-masked to avoid the NaN-from-all-masked
            softmax trap — those rows produce a finite but meaningless
            pooled vector that downstream `zero_pad_tokens` is expected
            to zero out. When `None` (default), no F-axis mask is used.

        Returns
        -------
        torch.Tensor
            Pooled output of shape `(..., dim)`. All leading dims of
            `stacked` are passed through unchanged.
        """
        if modality_name not in self.row_query:
            raise KeyError(
                f"FieldAttentionPool: no row query for modality '{modality_name}'. "
                f"Known: {sorted(self.row_query.keys())}."
            )

        if stacked.shape[-1] != self.dim:
            raise ValueError(f"FieldAttentionPool: last dim {stacked.shape[-1]} != configured dim {self.dim}.")

        if field_mask is not None and field_mask.shape != stacked.shape[:-1]:
            raise ValueError(
                f"FieldAttentionPool: field_mask shape {tuple(field_mask.shape)} "
                f"does not match stacked.shape[:-1] {tuple(stacked.shape[:-1])}."
            )

        leading_shape = stacked.shape[:-2]
        F_axis, E = stacked.shape[-2], stacked.shape[-1]

        flat_n = 1
        for s in leading_shape:
            flat_n *= s

        # empty leading-dim shortcut: an empty batch should not call into the
        # attention kernel (some SDPA backends choke on B=0)
        if flat_n == 0:
            return stacked.new_zeros(*leading_shape, E)

        kv = stacked.reshape(flat_n, F_axis, E)
        q_row = self.row_query[modality_name]
        q = q_row.view(1, 1, E).expand(flat_n, 1, E).contiguous()

        # build a `(flat_n, 1, 1, F)` adjacency mask (True = masked-out)
        # if the caller supplied per-cell validity
        attn_mask: torch.Tensor | None = None
        if field_mask is not None:
            valid_k = field_mask.reshape(flat_n, F_axis).clone()
            all_invalid = ~valid_k.any(dim=-1, keepdim=True)
            valid_k = valid_k | all_invalid
            valid_q = torch.ones(flat_n, 1, dtype=torch.bool, device=valid_k.device)
            attn_mask = build_adjacency_mask(valid_q, valid_k, Nq=1)

        for i, attn in enumerate(self.attns):
            attn_out = attn(q, kv, mask=attn_mask)  # (flat_n, 1, E)
            q = q + attn_out
            if self.ffs is not None:
                q = q + self.ffs[i](q)

        q = self.final_norm(q)
        return q.squeeze(1).reshape(*leading_shape, E)
