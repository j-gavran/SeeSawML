from dataclasses import dataclass
from typing import Callable

import torch
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention

from seesawml.models.embeddings.config import register_dataclass_pytree

_FLEX_BLOCK_SIZE: int = 128
_CACHED_FLEX: Callable | None = None
_CACHED_CREATE_BLOCK_MASK: Callable | None = None


@dataclass
class FlexVarlenContext:
    """Per-forward metadata needed by the flex-varlen attention path.

    Built once at the top of the varlen encoder and threaded through every
    block. All tensors live on the same device as the packed stream.
    """

    cu_seqlens: torch.Tensor  # (B+1,) int32
    seq_id: torch.Tensor  # (T_total,) int32, index of the sequence that token i belongs to
    local_pos: torch.Tensor  # (T_total,) int32, index relative to the start of the sequence it belongs to
    block_mask: BlockMask  # self-attention block mask (doc-style)
    t_total: int
    n_samples: int


register_dataclass_pytree(FlexVarlenContext)


@dataclass
class FlexVarlenCrossContext:
    """Per-forward metadata for cross-attention between two packed streams.

    `q_*` fields describe the query pack (length `t_q`), `k_*` the key/value
    pack (length `t_k`). Both packs must share the same sample ordering: the
    i-th sequence on the Q side pairs with the i-th sequence on the K side.
    """

    cu_seqlens_q: torch.Tensor  # (B+1,) int32
    cu_seqlens_k: torch.Tensor  # (B+1,) int32
    seq_id_q: torch.Tensor  # (T_q,) int32
    seq_id_k: torch.Tensor  # (T_k,) int32
    local_pos_q: torch.Tensor  # (T_q,) int32
    local_pos_k: torch.Tensor  # (T_k,) int32
    block_mask: BlockMask  # cross-attention block mask (doc-style)
    t_q: int
    t_k: int
    n_samples: int


register_dataclass_pytree(FlexVarlenCrossContext)


def _compiled_flex_attention() -> Callable:
    global _CACHED_FLEX
    if _CACHED_FLEX is None:
        _CACHED_FLEX = torch.compile(flex_attention, dynamic=True)

    return _CACHED_FLEX


def _compiled_create_block_mask() -> Callable:
    global _CACHED_CREATE_BLOCK_MASK
    if _CACHED_CREATE_BLOCK_MASK is None:
        _CACHED_CREATE_BLOCK_MASK = torch.compile(create_block_mask, dynamic=True)

    return _CACHED_CREATE_BLOCK_MASK


def build_seq_index(cu_seqlens: torch.Tensor, t_total: int) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return `(seq_id, local_pos, n_samples)` derived from `cu_seqlens`."""
    device = cu_seqlens.device
    cu_long = cu_seqlens.to(torch.long)
    lens = cu_long[1:] - cu_long[:-1]
    n_samples = int(cu_long.shape[0] - 1)

    seq_id = torch.repeat_interleave(torch.arange(n_samples, device=device, dtype=torch.int32), lens)
    arange_t = torch.arange(t_total, device=device, dtype=torch.int32)
    local_pos = arange_t - cu_long[:-1].to(torch.int32).repeat_interleave(lens)

    return seq_id, local_pos, n_samples


def _analytic_kv_blocks(
    cu_kv: torch.Tensor,
    seq_id_q: torch.Tensor,
    t_q: int,
    bs: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Per-q-block contiguous span of kv-blocks, derived from `cu_seqlens`.

    The packed doc mask is block-diagonal: a query token attends only within
    its own sequence. Since sequences are packed contiguously, the documents
    touched by one q-block (tokens `[bs*i, bs*(i+1))`) form a contiguous run
    `[d_lo, d_hi]`, and their kv tokens span `[cu_kv[d_lo], cu_kv[d_hi+1])` -
    a single contiguous run of kv-blocks. So each q-block's kv-block list is a
    contiguous range, computable in O(num_blocks) instead of evaluating a mask
    predicate over O((T/bs)^2) block pairs.

    Returns `(kv_num_blocks, kv_indices, nqb)` with shapes `(1, 1, nqb)` and
    `(1, 1, nqb, max_kv)`, int32, on `seq_id_q.device`. `B=H=1` (broadcast).
    For self-attention `cu_kv` is `cu_seqlens` and `seq_id_q` is `seq_id`; for
    cross-attention `cu_kv` is `cu_seqlens_k` and `seq_id_q` indexes the q pack.
    """
    device = seq_id_q.device
    cu_long = cu_kv.to(torch.long)

    nqb = (t_q + bs - 1) // bs  # ceil, >= 1 since t_q >= 1
    qb = torch.arange(nqb, device=device, dtype=torch.long)
    first_tok = qb * bs
    last_tok = torch.clamp(first_tok + bs, max=t_q) - 1  # last valid token of the (maybe partial) tile

    sid_long = seq_id_q.to(torch.long)
    d_lo = sid_long[first_tok]
    d_hi = sid_long[last_tok]

    tok_lo = cu_long[d_lo]  # kv token span of the touched docs = [cu[d_lo], cu[d_hi+1])
    tok_hi = cu_long[d_hi + 1]

    blk_lo = tok_lo // bs
    blk_hi = torch.maximum((tok_hi + bs - 1) // bs, blk_lo)  # ceil; guard empty kv span (cross only)
    span = (blk_hi - blk_lo).to(torch.int32)  # (nqb,) kv_num_blocks per q-block

    max_kv = max(int(span.max().item()), 1)
    cols = torch.arange(max_kv, device=device, dtype=torch.int32)[None, :]
    idx = blk_lo.to(torch.int32)[:, None] + cols
    idx = torch.where(cols < span[:, None], idx, torch.zeros_like(idx))  # pad with 0 (in-range, mirrors torch)

    kv_num_blocks = span.view(1, 1, nqb)
    kv_indices = idx.view(1, 1, nqb, max_kv)
    return kv_num_blocks, kv_indices, nqb


@torch.compiler.disable
def _build_self_block_mask(
    cu_seqlens: torch.Tensor,
    seq_id: torch.Tensor,
    t_total: int,
    mask_mod: Callable,
) -> BlockMask:
    """Analytic self-attention BlockMask. Built eagerly (kept out of the
    compiled graph): the dynamic `max_kv` shape and the `BlockMask` object
    construction would otherwise force per-batch dynamo recompiles. The
    finished mask is passed into the still-compiled `flex_attention` kernel.

    The doc-mask block structure is symmetric for self-attention, so the
    backward Q-side blocks equal the forward KV-side blocks - we reuse them
    directly. This builds the `BlockMask` itself (not `from_kv_blocks`) on
    purpose: `from_kv_blocks` densifies the block grid via `_ordered_to_dense`,
    which interprets the index width as the full kv-block count and would
    out-of-bounds on our compact `(.., max_kv)` index layout.
    """
    bs = _FLEX_BLOCK_SIZE
    knb, kidx, _ = _analytic_kv_blocks(cu_seqlens, seq_id, t_total, bs)
    return BlockMask(
        seq_lengths=(t_total, t_total),
        kv_num_blocks=knb,
        kv_indices=kidx,
        full_kv_num_blocks=None,
        full_kv_indices=None,
        q_num_blocks=knb,
        q_indices=kidx,
        full_q_num_blocks=None,
        full_q_indices=None,
        BLOCK_SIZE=(bs, bs),
        mask_mod=mask_mod,
    )


@torch.compiler.disable
def _build_cross_block_mask(
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    seq_id_q: torch.Tensor,
    seq_id_k: torch.Tensor,
    t_q: int,
    t_k: int,
    mask_mod: Callable,
) -> BlockMask:
    """Analytic cross-attention BlockMask (non-symmetric).

    Both sides are contiguous block ranges, so we build them with the same
    helper, swapping the roles: the forward KV-side maps each q-block to its
    kv-block range (via `cu_seqlens_k`, `seq_id_q`), and the backward Q-side
    maps each kv-block to its q-block range (via `cu_seqlens_q`, `seq_id_k`).
    We construct the `BlockMask` directly rather than via `from_kv_blocks` -
    its `_ordered_to_dense` transpose assumes the index width equals the full
    kv-block count and would out-of-bounds on our compact index layout.
    """
    bs = _FLEX_BLOCK_SIZE
    knb, kidx, _ = _analytic_kv_blocks(cu_seqlens_k, seq_id_q, t_q, bs)  # q-block -> kv-block range
    qnb, qidx, _ = _analytic_kv_blocks(cu_seqlens_q, seq_id_k, t_k, bs)  # kv-block -> q-block range
    return BlockMask(
        seq_lengths=(t_q, t_k),
        kv_num_blocks=knb,
        kv_indices=kidx,
        full_kv_num_blocks=None,
        full_kv_indices=None,
        q_num_blocks=qnb,
        q_indices=qidx,
        full_q_num_blocks=None,
        full_q_indices=None,
        BLOCK_SIZE=(bs, bs),
        mask_mod=mask_mod,
    )


def build_flex_varlen_self_context(cu_seqlens: torch.Tensor, t_total: int) -> FlexVarlenContext:
    """Build seq_id / local_pos / self-attn block_mask from `cu_seqlens`.

    The block mask is built analytically in O(num_blocks) from the packed
    sequence offsets (see `_analytic_kv_blocks`). For the reference path that
    evaluates a doc-mask predicate over the full block grid, see
    `build_flex_varlen_self_context_reference`.
    """
    seq_id, local_pos, n_samples = build_seq_index(cu_seqlens, t_total)

    def doc_mask(b, h, q_idx, kv_idx):
        return seq_id[q_idx] == seq_id[kv_idx]

    block_mask = _build_self_block_mask(cu_seqlens, seq_id, t_total, doc_mask)

    return FlexVarlenContext(
        cu_seqlens=cu_seqlens,
        seq_id=seq_id,
        local_pos=local_pos,
        block_mask=block_mask,
        t_total=t_total,
        n_samples=n_samples,
    )


def build_flex_varlen_self_context_reference(cu_seqlens: torch.Tensor, t_total: int) -> FlexVarlenContext:
    """Reference self-context: block mask via the generic `create_block_mask`
    doc-mask sweep (O((T/bs)^2)). Kept for equivalence tests / benchmarks only.
    """
    device = cu_seqlens.device
    seq_id, local_pos, n_samples = build_seq_index(cu_seqlens, t_total)

    def doc_mask(b, h, q_idx, kv_idx):
        return seq_id[q_idx] == seq_id[kv_idx]

    block_mask = _compiled_create_block_mask()(
        doc_mask,
        B=None,
        H=None,
        Q_LEN=t_total,
        KV_LEN=t_total,
        device=device,
        BLOCK_SIZE=_FLEX_BLOCK_SIZE,
    )

    return FlexVarlenContext(
        cu_seqlens=cu_seqlens,
        seq_id=seq_id,
        local_pos=local_pos,
        block_mask=block_mask,
        t_total=t_total,
        n_samples=n_samples,
    )


def build_flex_varlen_cross_context(
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    t_q: int,
    t_k: int,
) -> FlexVarlenCrossContext:
    """Build cross-attention metadata + block_mask for two paired packs.

    The mask gates tokens to attend only within the same sample:
    `seq_id_q[q_idx] == seq_id_k[kv_idx]`.
    """
    if cu_seqlens_q.shape[0] != cu_seqlens_k.shape[0]:
        raise ValueError(
            f"cu_seqlens_q and cu_seqlens_k must describe the same number of samples, "
            f"got {cu_seqlens_q.shape[0] - 1} vs {cu_seqlens_k.shape[0] - 1}."
        )

    seq_id_q, local_pos_q, n_samples = build_seq_index(cu_seqlens_q, t_q)
    seq_id_k, local_pos_k, _ = build_seq_index(cu_seqlens_k, t_k)

    def doc_mask(b, h, q_idx, kv_idx):
        return seq_id_q[q_idx] == seq_id_k[kv_idx]

    block_mask = _build_cross_block_mask(cu_seqlens_q, cu_seqlens_k, seq_id_q, seq_id_k, t_q, t_k, doc_mask)

    return FlexVarlenCrossContext(
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        seq_id_q=seq_id_q,
        seq_id_k=seq_id_k,
        local_pos_q=local_pos_q,
        local_pos_k=local_pos_k,
        block_mask=block_mask,
        t_q=t_q,
        t_k=t_k,
        n_samples=n_samples,
    )


def build_flex_varlen_cross_context_reference(
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    t_q: int,
    t_k: int,
) -> FlexVarlenCrossContext:
    """Reference cross-context: block mask via the generic `create_block_mask`
    doc-mask sweep. Kept for equivalence tests / benchmarks only.
    """
    if cu_seqlens_q.shape[0] != cu_seqlens_k.shape[0]:
        raise ValueError(
            f"cu_seqlens_q and cu_seqlens_k must describe the same number of samples, "
            f"got {cu_seqlens_q.shape[0] - 1} vs {cu_seqlens_k.shape[0] - 1}."
        )

    device = cu_seqlens_q.device
    seq_id_q, local_pos_q, n_samples = build_seq_index(cu_seqlens_q, t_q)
    seq_id_k, local_pos_k, _ = build_seq_index(cu_seqlens_k, t_k)

    def doc_mask(b, h, q_idx, kv_idx):
        return seq_id_q[q_idx] == seq_id_k[kv_idx]

    block_mask = _compiled_create_block_mask()(
        doc_mask,
        B=None,
        H=None,
        Q_LEN=t_q,
        KV_LEN=t_k,
        device=device,
        BLOCK_SIZE=_FLEX_BLOCK_SIZE,
    )

    return FlexVarlenCrossContext(
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        seq_id_q=seq_id_q,
        seq_id_k=seq_id_k,
        local_pos_q=local_pos_q,
        local_pos_k=local_pos_k,
        block_mask=block_mask,
        t_q=t_q,
        t_k=t_k,
        n_samples=n_samples,
    )


def make_pairwise_bias_score_mod(
    bias: torch.Tensor,
    seq_id: torch.Tensor,
    local_pos: torch.Tensor,
) -> Callable:
    """Closure that adds `bias[seq_id[q], h, local_pos[q], local_pos[k]]` into score.

    `bias` is `(B, H, L_max, L_max)` in per-sample local-position coordinates,
    already zero-padded outside participating tokens.
    """
    sid = seq_id.to(torch.long)
    lp = local_pos.to(torch.long)

    def score_mod(score, b, h, q_idx, kv_idx):
        s = sid[q_idx]
        qp = lp[q_idx]
        kp = lp[kv_idx]
        return score + bias[s, h, qp, kp]

    return score_mod


def flex_cross_attention(
    q: torch.Tensor,  # (T_q, H, D)
    k: torch.Tensor,  # (T_k, H, D)
    v: torch.Tensor,  # (T_k, H, D)
    scale: float,
    ctx: FlexVarlenCrossContext,
) -> torch.Tensor:
    """Packed flex cross-attention. Returns `(T_q, H, D)`."""

    # (T, H, D) -> (1, H, T, D)
    q4 = q.transpose(0, 1).unsqueeze(0)
    k4 = k.transpose(0, 1).unsqueeze(0)
    v4 = v.transpose(0, 1).unsqueeze(0)

    out = _compiled_flex_attention()(
        q4,
        k4,
        v4,
        block_mask=ctx.block_mask,
        scale=scale,
    )
    # (1, H, T_q, D) -> (T_q, H, D)
    return out.squeeze(0).transpose(0, 1).contiguous()


def flex_self_attention(
    q: torch.Tensor,  # (T, H, D)
    k: torch.Tensor,  # (T, H, D)
    v: torch.Tensor,  # (T, H, D)
    scale: float,
    ctx: FlexVarlenContext,
    score_mod: Callable | None = None,
) -> torch.Tensor:
    """Packed flex self-attention. Returns `(T, H, D)`."""

    # (T, H, D) -> (1, H, T, D)
    q4 = q.transpose(0, 1).unsqueeze(0)
    k4 = k.transpose(0, 1).unsqueeze(0)
    v4 = v.transpose(0, 1).unsqueeze(0)

    out = _compiled_flex_attention()(
        q4,
        k4,
        v4,
        score_mod=score_mod,
        block_mask=ctx.block_mask,
        scale=scale,
    )
    # (1, H, T, D) -> (T, H, D)
    return out.squeeze(0).transpose(0, 1).contiguous()
