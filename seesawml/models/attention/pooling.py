from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from seesawml.models.attention.attend import build_adjacency_mask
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

      - `"class"` - read a side-token group after the backbone (one
        shared vector for every task): by default the CLS token of the
        class-attention tail, or with `group` any group the StreamFuser
        prepended onto the main stream, which then travelled through
        every encoder layer as a global token.
      - `"cross"` - cross-attention pool (`AttentionPooling` /
        `VarlenAttentionPooling`) over the post-backbone stream.

    `group`:

      Name of the side-token group `kind="class"` reads (default
      `"cls"`). The group's tokens are averaged, so a one-token group
      such as a prepended `events` token is read as is.

    `mode`:

      - `"shared"` - one pooled vector feeds every task's head. This
        matches the single-task CLS token behaviour.
      - `"per_task"` - only valid with `kind="cross"`. Allocates one
        learnable query per task. Each head reads its own slot.
      - `"multi_query"` - only valid with `kind="cross"`. Allocates
        `n_queries` learnable pooling queries per task (so
        `n_tasks * n_queries` in total) and combines each task's
        `(B, n_queries, D)` views into its own `(B, D)` vector. With a
        single task this is one richer shared readout. With several
        tasks each head reads its own `n_queries`-query block.

    `n_queries`:

      Number of learnable pooling queries per task. Only used when
      `mode="multi_query"`.

    `combine`:

      How the `multi_query` views are reduced to a single vector. Only
      used when `mode="multi_query"`.

      - `"concat"` - flatten the views and project back to `D` with a
        learned linear layer.
      - `"mean"` - average the views (no extra parameters).

    `query_dropout`:

      Probability of zeroing each query view before the combiner during
      training (inverted-dropout scaled, off at eval). Stops one query
      from doing all the work while the others feed the combiner noise.
      `0.0` disables it. Only used when `mode="multi_query"`.
    """

    kind: str = "class"
    mode: str = "shared"
    group: str = "cls"
    n_queries: int = 4
    combine: str = "concat"
    query_dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in ("class", "cross"):
            raise ValueError(f"PoolingConfig.kind must be 'class' or 'cross', got {self.kind!r}.")

        if not self.group:
            raise ValueError("PoolingConfig.group must name a side-token group, got an empty string.")

        if self.group != "cls" and self.kind != "class":
            raise ValueError(
                f"PoolingConfig(group={self.group!r}) requires kind='class', got kind={self.kind!r}. "
                "Only the class readout picks a side-token group."
            )

        if self.mode not in ("shared", "per_task", "multi_query"):
            raise ValueError(f"PoolingConfig.mode must be 'shared', 'per_task' or 'multi_query', got {self.mode!r}.")

        if self.mode == "per_task" and self.kind != "cross":
            raise ValueError(
                f"PoolingConfig(mode='per_task') requires kind='cross', got kind={self.kind!r}. "
                "Per-task pooling is only supported on cross-attention pooling. Switch to "
                "kind='cross' or use a shared CLS."
            )

        if self.mode == "multi_query":
            if self.kind != "cross":
                raise ValueError(
                    f"PoolingConfig(mode='multi_query') requires kind='cross', got kind={self.kind!r}. "
                    "Multi-query pooling is only supported on cross-attention pooling. Switch to "
                    "kind='cross' or use a shared CLS."
                )
            if self.n_queries < 1:
                raise ValueError(f"PoolingConfig.n_queries must be >= 1, got {self.n_queries}.")

            if self.combine not in ("concat", "mean"):
                raise ValueError(f"PoolingConfig.combine must be 'concat' or 'mean', got {self.combine!r}.")

            if not 0.0 <= self.query_dropout < 1.0:
                raise ValueError(f"PoolingConfig.query_dropout must be in [0, 1), got {self.query_dropout}.")

    @classmethod
    def from_yaml(cls, cfg: Mapping[str, Any] | str | None) -> "PoolingConfig":
        """Parse a YAML `pooling:` block into a `PoolingConfig`.

        Accepts either a mapping (`{kind: ..., mode: ...}`) or a bare
        string (treated as `kind` with default `mode`). `None` returns
        the default config. The `n_queries`, `combine`, and
        `query_dropout` keys are only valid when `mode="multi_query"`.
        """
        if cfg is None:
            return cls()
        if isinstance(cfg, str):
            return cls(kind=str(cfg))

        mode = str(cfg.get("mode", "shared"))
        if mode != "multi_query":
            stray = sorted(k for k in ("n_queries", "combine", "query_dropout") if cfg.get(k) is not None)
            if stray:
                raise ValueError(f"PoolingConfig: {stray} are only valid with mode='multi_query', got mode={mode!r}.")

            return cls(kind=str(cfg.get("kind", "class")), mode=mode, group=str(cfg.get("group", "cls")))

        return cls(
            kind=str(cfg.get("kind", "class")),
            mode=mode,
            group=str(cfg.get("group", "cls")),
            n_queries=int(cfg.get("n_queries", 4)),
            combine=str(cfg.get("combine", "concat")),
            query_dropout=float(cfg.get("query_dropout", 0.0)),
        )


class AttentionPooling(nn.Module):
    """Dense attention pooling: `num_queries` learned tokens cross-attend to `stream.tokens`.

    Returns `(B, num_queries, D)`. For scalar pooling use `num_queries=1`
    and squeeze at the call site.
    """

    @staticmethod
    def _orthogonal_queries(num_queries: int, dim: int) -> torch.Tensor:
        """Orthonormal pooling queries for symmetry breaking at init."""
        q = torch.empty(num_queries, dim)
        nn.init.orthogonal_(q)
        return q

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
        varlen_backend: str = "triton",
    ) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.queries = nn.Parameter(self._orthogonal_queries(num_queries, dim))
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
        varlen_backend: str = "triton",
    ) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.queries = nn.Parameter(AttentionPooling._orthogonal_queries(num_queries, dim))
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
            varlen_backend=varlen_backend,
        )

    def forward(self, stream: VarlenTokenStream) -> torch.Tensor:
        B = stream.cu_seqlens.shape[0] - 1
        device = stream.tokens.device
        t_q = B * self.num_queries

        q_packed = self.queries.unsqueeze(0).expand(B, -1, -1).reshape(t_q, -1)
        cu_seqlens_q = torch.arange(B + 1, device=device, dtype=torch.int32) * self.num_queries

        out = self.attn(
            q_packed,
            stream.tokens,
            cu_seqlens_q,
            stream.cu_seqlens,
            self.num_queries,
            stream.max_seqlen,
        )  # (t_q, D)
        return out.view(B, self.num_queries, -1)


class MultiQueryCombiner(nn.Module):
    """Reduce `(B, N, D)` multi-query pooled views into one `(B, D)` event vector.

    Two strategies:

      - `"concat"` - flatten the views to `(B, N * D)`, then project back
        to `D` with a single learned linear layer. The projection learns
        how to weight and mix the views.
      - `"mean"` - average over the query axis (no extra parameters).

    The combined vector is returned without a norm, matching the other
    pooling modes. Task heads pre-norm their pooled input themselves.
    """

    def __init__(
        self,
        dim: int,
        n_queries: int,
        combine: str = "concat",
        query_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if combine not in ("concat", "mean"):
            raise ValueError(f"MultiQueryCombiner: combine must be 'concat' or 'mean', got {combine!r}.")
        if not 0.0 <= query_dropout < 1.0:
            raise ValueError(f"MultiQueryCombiner: query_dropout must be in [0, 1), got {query_dropout}.")

        self.dim = dim
        self.n_queries = n_queries
        self.combine = combine
        self.query_dropout = query_dropout

        self.proj: nn.Module = nn.Linear(n_queries * dim, dim) if combine == "concat" else nn.Identity()

    def _drop_queries(self, pooled: torch.Tensor) -> torch.Tensor:
        if not self.training or self.query_dropout == 0.0 or self.n_queries < 2:
            return pooled

        # dropout a (B, n_queries, 1) ones mask, then broadcast over D
        mask = pooled.new_ones(pooled.shape[0], self.n_queries, 1)
        # nn.functional.dropout applies the 1 / (1 - p) inverted scaling
        mask = nn.functional.dropout(mask, p=self.query_dropout, training=True)
        return pooled * mask

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        if pooled.dim() != 3:
            raise RuntimeError(f"MultiQueryCombiner expects a (B, N, D) input, got shape {tuple(pooled.shape)}.")

        if pooled.shape[1] != self.n_queries:
            raise RuntimeError(
                f"MultiQueryCombiner: query axis {pooled.shape[1]} does not match "
                f"configured n_queries {self.n_queries}."
            )

        if pooled.shape[-1] != self.dim:
            raise RuntimeError(
                f"MultiQueryCombiner: last dim {pooled.shape[-1]} does not match configured dim {self.dim}."
            )

        pooled = self._drop_queries(pooled)

        if self.combine == "concat":
            b = pooled.shape[0]
            return self.proj(pooled.reshape(b, self.n_queries * self.dim))  # (B, D)

        return pooled.mean(dim=1)  # (B, D)

    def combine_blocks(self, pooled: torch.Tensor) -> torch.Tensor:
        """Combine a stack of per-block query groups into one vector per block.

        `pooled` is `(B, K * n_queries, D)`, laid out as block 0's
        `n_queries` queries, then block 1's, and so on. Each block is
        reduced to a single `(B, D)` vector by `forward`, giving
        `(B, K, D)`. The `multi_query` pooling mode uses this with one
        block per task.
        """
        if pooled.dim() != 3:
            raise RuntimeError(
                f"MultiQueryCombiner.combine_blocks expects a (B, K*N, D) input, got shape {tuple(pooled.shape)}."
            )

        b, q, d = pooled.shape
        if q % self.n_queries != 0:
            raise RuntimeError(
                f"MultiQueryCombiner.combine_blocks: query axis {q} is not a multiple of n_queries {self.n_queries}."
            )

        n_blocks = q // self.n_queries
        # fold the block axis into the batch so the shared combiner runs once,
        # then unfold back to `(B, K, D)`
        blocks = pooled.reshape(b * n_blocks, self.n_queries, d)
        combined = self.forward(blocks)  # (B * K, D)
        return combined.reshape(b, n_blocks, d)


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
        varlen_backend: str = "triton",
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
            softmax trap - those rows produce a finite but meaningless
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
