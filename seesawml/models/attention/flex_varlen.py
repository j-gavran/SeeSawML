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


def build_flex_varlen_self_context(cu_seqlens: torch.Tensor, t_total: int) -> FlexVarlenContext:
    """Build seq_id / local_pos / self-attn block_mask from `cu_seqlens`."""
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
