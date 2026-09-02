"""Varlen FlashAttention with a trainable additive pairwise bias, in Triton.

Implements the packed (varlen) attention used by every varlen module in
SeeSawML. Sequences are packed back-to-back into `(T_total, H, D)` tensors
with `cu_seqlens` boundary offsets - there is no padding and no cross-sample
attention by construction, so no mask tensor is ever materialized.

The physics pairwise bias is added to the pre-softmax attention logits:

    softmax(Q K^T * scale + bias) V

`bias` is `(B, H, L_q, L_k)` in **per-sample local coordinates**: the score of
query token at local position `i` of sample `b` against key token at local
position `j` of the same sample reads `bias[b, h, i, j]`. The bias is a
learned quantity (produced by the pairwise-features embedder), so the
backward pass returns a full `dbias` alongside `dq` / `dk` / `dv`.

Differences from stock FlashAttention implementations:

- Supports ragged sequence lengths for both the query and the key/value pack
  (cross-attention pooling uses a fixed query count per sample against a
  ragged key pack).
- The additive bias receives gradients. Low-rank bias factorization is not used.
  The SeeSawML bias is a learned dense per-head matrix, not a factorizable one.
- No causal masking and no dropout inside the kernel: particle sets are
  unordered, and the varlen modules apply dropout on the attention output.
- All loads/stores are masked (no EVEN_M/EVEN_N fast paths). At the tiny
  per-event token counts of this analysis the masked path costs nothing and
  avoids the historical Triton race conditions of the unmasked variants.
- The backward runs one program per (sample, head) with no atomics, so
  gradients are bit-deterministic.

Acknowledgments: kernel structure follows Tri Dao's Triton FlashAttention:
https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/flash_attn_triton.py.
"""

import math

import torch
import triton
import triton.language as tl

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


# blocks are capped at 64: per-event token counts in this analysis are tiny,
# and oversized tiles with few warps spill the fp32 score tile to CUDA local
# memory (preallocated per resident thread - can OOM the whole device)
_BLOCK_WARPS = [(16, 1), (16, 2), (32, 2), (32, 4), (64, 4), (64, 8)]


def _fwd_configs():
    return [triton.Config({"BLOCK_M": bm, "BLOCK_N": bm}, num_stages=1, num_warps=w) for bm, w in _BLOCK_WARPS]


def _bwd_configs():
    return [
        triton.Config({"BLOCK_M": bm, "BLOCK_N": bm}, num_stages=1, num_warps=w, pre_hook=_init_to_zero("DQ"))
        for bm, w in _BLOCK_WARPS
    ]


def _init_to_zero(*names):
    def hook(nargs):
        for name in names:
            buf = nargs.get(name)
            if buf is not None:
                buf.zero_()

    return hook


@triton.autotune(
    _fwd_configs(),
    key=["CACHE_KEY_SEQLEN_Q", "CACHE_KEY_SEQLEN_K", "HAS_BIAS", "BLOCK_HEADDIM", "DOT_PRECISION"],
)
@triton.jit
def _fwd_kernel(
    Q,
    K,
    V,
    Bias,
    Out,
    Lse,
    CuQ,
    CuK,
    softmax_scale,
    stride_qm,
    stride_qh,
    stride_km,
    stride_kh,
    stride_vm,
    stride_vh,
    stride_bb,
    stride_bh,
    stride_bm,
    stride_bn,
    stride_om,
    stride_oh,
    nheads,
    headdim,
    seqlen_q_rounded,
    CACHE_KEY_SEQLEN_Q,
    CACHE_KEY_SEQLEN_K,
    HAS_BIAS: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
    BLOCK_HEADDIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # (sample, head) rides grid axis 0: CUDA caps axes 1/2 at 65535, which
    # batch * nheads exceeds beyond batch ~8k at 8 heads; axis 0 allows 2^31-1
    off_bh = tl.program_id(0)
    start_m = tl.program_id(1)
    off_b = off_bh // nheads
    off_h = off_bh % nheads
    softmax_scale = softmax_scale.to(tl.float32)

    q_start = tl.load(CuQ + off_b).to(tl.int64)
    q_len = tl.load(CuQ + off_b + 1).to(tl.int64) - q_start
    if start_m * BLOCK_M >= q_len:
        return

    k_start = tl.load(CuK + off_b).to(tl.int64)
    k_len = tl.load(CuK + off_b + 1).to(tl.int64) - k_start

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_HEADDIM)

    m_mask = offs_m[:, None] < q_len
    d_mask = offs_d[None, :] < headdim

    q_ptrs = Q + (q_start + offs_m)[:, None] * stride_qm + off_h * stride_qh + offs_d[None, :]
    q = tl.load(q_ptrs, mask=m_mask & d_mask, other=0.0)

    if HAS_BIAS:
        bias_base = Bias + off_b.to(tl.int64) * stride_bb + off_h.to(tl.int64) * stride_bh

    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    lse_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    acc = tl.zeros([BLOCK_M, BLOCK_HEADDIM], dtype=tl.float32)

    for start_n in range(0, k_len, BLOCK_N):
        curr_n = start_n + offs_n
        n_mask = curr_n[:, None] < k_len

        k_ptrs = K + (k_start + curr_n)[:, None] * stride_km + off_h * stride_kh + offs_d[None, :]
        k = tl.load(k_ptrs, mask=n_mask & d_mask, other=0.0)

        qk = tl.dot(q, tl.trans(k), input_precision=DOT_PRECISION) * softmax_scale

        if HAS_BIAS:
            b_ptrs = bias_base + offs_m[:, None] * stride_bm + curr_n[None, :] * stride_bn
            b_tile = tl.load(b_ptrs, mask=m_mask & (curr_n[None, :] < k_len), other=0.0).to(tl.float32)
            qk += b_tile

        qk += tl.where(curr_n[None, :] < k_len, 0.0, float("-inf"))

        m_ij = tl.maximum(tl.max(qk, 1), m_i)
        p = tl.exp(qk - m_ij[:, None])
        l_ij = tl.sum(p, 1)

        acc_scale = tl.exp(m_i - m_ij)
        acc = acc * acc_scale[:, None]

        v_ptrs = V + (k_start + curr_n)[:, None] * stride_vm + off_h * stride_vh + offs_d[None, :]
        v = tl.load(v_ptrs, mask=n_mask & d_mask, other=0.0)
        acc += tl.dot(p.to(v.dtype), v, input_precision=DOT_PRECISION)

        lse_i = m_ij + tl.log(tl.exp(lse_i - m_ij) + l_ij)
        m_i = m_ij

    # k_len == 0 leaves lse_i at -inf; the output row is defined as zero
    o_scale = tl.where(lse_i == float("-inf"), 0.0, tl.exp(m_i - lse_i))
    acc = acc * o_scale[:, None]

    lse_ptrs = Lse + off_bh.to(tl.int64) * seqlen_q_rounded + offs_m
    tl.store(lse_ptrs, lse_i)

    out_ptrs = Out + (q_start + offs_m)[:, None] * stride_om + off_h * stride_oh + offs_d[None, :]
    tl.store(out_ptrs, acc, mask=m_mask & d_mask)


@triton.jit
def _bwd_preprocess(
    Out,
    DO,
    Delta,
    CuQ,
    stride_om,
    stride_oh,
    stride_dom,
    stride_doh,
    nheads,
    headdim,
    seqlen_q_rounded,
    BLOCK_M: tl.constexpr,
    BLOCK_HEADDIM: tl.constexpr,
):
    # (sample, head) on grid axis 0 - see _fwd_kernel
    off_bh = tl.program_id(0)
    start_m = tl.program_id(1)
    off_b = off_bh // nheads
    off_h = off_bh % nheads

    q_start = tl.load(CuQ + off_b).to(tl.int64)
    q_len = tl.load(CuQ + off_b + 1).to(tl.int64) - q_start
    if start_m * BLOCK_M >= q_len:
        return

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_HEADDIM)
    mask = (offs_m[:, None] < q_len) & (offs_d[None, :] < headdim)

    o = tl.load(
        Out + (q_start + offs_m)[:, None] * stride_om + off_h * stride_oh + offs_d[None, :], mask=mask, other=0.0
    ).to(tl.float32)
    do = tl.load(
        DO + (q_start + offs_m)[:, None] * stride_dom + off_h * stride_doh + offs_d[None, :], mask=mask, other=0.0
    ).to(tl.float32)

    delta = tl.sum(o * do, axis=1)
    tl.store(Delta + off_bh.to(tl.int64) * seqlen_q_rounded + offs_m, delta)


@triton.autotune(
    _bwd_configs(),
    key=["CACHE_KEY_SEQLEN_Q", "CACHE_KEY_SEQLEN_K", "HAS_BIAS", "BLOCK_HEADDIM", "DOT_PRECISION"],
)
@triton.jit
def _bwd_kernel(
    Q,
    K,
    V,
    Bias,
    DO,
    DQ,
    DK,
    DV,
    DBias,
    Lse,
    Delta,
    CuQ,
    CuK,
    softmax_scale,
    stride_qm,
    stride_qh,
    stride_km,
    stride_kh,
    stride_vm,
    stride_vh,
    stride_bb,
    stride_bh,
    stride_bm,
    stride_bn,
    stride_dom,
    stride_doh,
    stride_dqm,
    stride_dqh,
    stride_dkm,
    stride_dkh,
    stride_dvm,
    stride_dvh,
    stride_dbb,
    stride_dbh,
    stride_dbm,
    stride_dbn,
    nheads,
    headdim,
    seqlen_q_rounded,
    CACHE_KEY_SEQLEN_Q,
    CACHE_KEY_SEQLEN_K,
    HAS_BIAS: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
    BLOCK_HEADDIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # one program per (sample, head): all (m, n) tiles of the pair are
    # visited exactly once here, so dq accumulates via plain load/store and
    # dbias tiles are stored directly - no atomics, deterministic.
    off_bh = tl.program_id(0)
    off_b = off_bh // nheads
    off_h = off_bh % nheads
    softmax_scale = softmax_scale.to(tl.float32)

    q_start = tl.load(CuQ + off_b).to(tl.int64)
    q_len = tl.load(CuQ + off_b + 1).to(tl.int64) - q_start
    k_start = tl.load(CuK + off_b).to(tl.int64)
    k_len = tl.load(CuK + off_b + 1).to(tl.int64) - k_start
    if (q_len == 0) | (k_len == 0):
        return

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_HEADDIM)
    d_mask = offs_d[None, :] < headdim

    if HAS_BIAS:
        bias_base = Bias + off_b.to(tl.int64) * stride_bb + off_h.to(tl.int64) * stride_bh
        dbias_base = DBias + off_b.to(tl.int64) * stride_dbb + off_h.to(tl.int64) * stride_dbh

    lse_base = Lse + off_bh.to(tl.int64) * seqlen_q_rounded
    delta_base = Delta + off_bh.to(tl.int64) * seqlen_q_rounded

    for start_n in range(0, k_len, BLOCK_N):
        curr_n = start_n + offs_n
        n_mask = curr_n[:, None] < k_len

        k_ptrs = K + (k_start + curr_n)[:, None] * stride_km + off_h * stride_kh + offs_d[None, :]
        v_ptrs = V + (k_start + curr_n)[:, None] * stride_vm + off_h * stride_vh + offs_d[None, :]
        k = tl.load(k_ptrs, mask=n_mask & d_mask, other=0.0)
        v = tl.load(v_ptrs, mask=n_mask & d_mask, other=0.0)

        dk_acc = tl.zeros([BLOCK_N, BLOCK_HEADDIM], dtype=tl.float32)
        dv_acc = tl.zeros([BLOCK_N, BLOCK_HEADDIM], dtype=tl.float32)

        for start_m in range(0, q_len, BLOCK_M):
            curr_m = start_m + offs_m
            m_mask = curr_m[:, None] < q_len

            q_ptrs = Q + (q_start + curr_m)[:, None] * stride_qm + off_h * stride_qh + offs_d[None, :]
            do_ptrs = DO + (q_start + curr_m)[:, None] * stride_dom + off_h * stride_doh + offs_d[None, :]
            q = tl.load(q_ptrs, mask=m_mask & d_mask, other=0.0)
            do = tl.load(do_ptrs, mask=m_mask & d_mask, other=0.0)

            qk = tl.dot(q, tl.trans(k), input_precision=DOT_PRECISION) * softmax_scale
            if HAS_BIAS:
                b_ptrs = bias_base + curr_m[:, None] * stride_bm + curr_n[None, :] * stride_bn
                b_tile = tl.load(b_ptrs, mask=m_mask & (curr_n[None, :] < k_len), other=0.0).to(tl.float32)
                qk += b_tile

            # zero the softmax weight on padding rows/cols of the tile
            qk += tl.where(curr_n[None, :] < k_len, 0.0, float("-inf"))
            qk += tl.where(m_mask, 0.0, float("-inf"))

            lse = tl.load(lse_base + curr_m, mask=curr_m < q_len, other=0.0)
            p = tl.exp(qk - lse[:, None])

            dv_acc += tl.dot(tl.trans(p.to(do.dtype)), do, input_precision=DOT_PRECISION)

            dp = tl.dot(do, tl.trans(v), input_precision=DOT_PRECISION)
            delta = tl.load(delta_base + curr_m, mask=curr_m < q_len, other=0.0)
            ds = p * (dp - delta[:, None])

            if HAS_BIAS:
                db_ptrs = dbias_base + curr_m[:, None] * stride_dbm + curr_n[None, :] * stride_dbn
                tl.store(db_ptrs, ds, mask=m_mask & (curr_n[None, :] < k_len))

            ds_c = ds.to(q.dtype)
            dk_acc += tl.dot(tl.trans(ds_c), q, input_precision=DOT_PRECISION)

            dq_tile = tl.dot(ds_c, k, input_precision=DOT_PRECISION) * softmax_scale
            dq_ptrs = DQ + (q_start + curr_m)[:, None] * stride_dqm + off_h * stride_dqh + offs_d[None, :]
            dq_prev = tl.load(dq_ptrs, mask=m_mask & d_mask, other=0.0)
            tl.store(dq_ptrs, dq_prev + dq_tile, mask=m_mask & d_mask)

        dk_ptrs = DK + (k_start + curr_n)[:, None] * stride_dkm + off_h * stride_dkh + offs_d[None, :]
        dv_ptrs = DV + (k_start + curr_n)[:, None] * stride_dvm + off_h * stride_dvh + offs_d[None, :]
        tl.store(dk_ptrs, dk_acc * softmax_scale, mask=n_mask & d_mask)
        tl.store(dv_ptrs, dv_acc, mask=n_mask & d_mask)


def _require_last_dim_contiguous(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


def _dot_precision(dtype: torch.dtype) -> str:
    # fp16/bf16 run on tensor cores regardless; fp32 uses exact ieee dots so
    # the kernel matches an fp32 reference to numerical-noise level.
    return "ieee" if dtype == torch.float32 else "tf32"


def _validate_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
) -> None:
    if q.dim() != 3 or k.dim() != 3 or v.dim() != 3:
        raise ValueError(f"q/k/v must be packed (T, H, D) tensors, got {q.shape}, {k.shape}, {v.shape}.")
    if k.shape != v.shape:
        raise ValueError(f"k and v must have the same shape, got {k.shape} vs {v.shape}.")
    if q.shape[1:] != k.shape[1:]:
        raise ValueError(f"q and k must share (H, D), got {tuple(q.shape[1:])} vs {tuple(k.shape[1:])}.")
    if q.shape[-1] > 128:
        raise ValueError(f"head dim must be <= 128, got {q.shape[-1]}.")
    if q.dtype not in _SUPPORTED_DTYPES or q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError(f"q/k/v must share a dtype in {_SUPPORTED_DTYPES}, got {q.dtype}/{k.dtype}/{v.dtype}.")
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise ValueError("flash_bias_varlen_attention requires CUDA tensors.")

    for name, cu in (("cu_seqlens_q", cu_seqlens_q), ("cu_seqlens_k", cu_seqlens_k)):
        if cu.dtype != torch.int32 or cu.dim() != 1:
            raise ValueError(f"{name} must be a 1D int32 tensor, got {cu.dtype} with shape {tuple(cu.shape)}.")
    if cu_seqlens_q.shape[0] != cu_seqlens_k.shape[0]:
        raise ValueError(
            f"cu_seqlens_q and cu_seqlens_k must describe the same number of samples, "
            f"got {cu_seqlens_q.shape[0] - 1} vs {cu_seqlens_k.shape[0] - 1}."
        )

    if bias is not None:
        batch = cu_seqlens_q.shape[0] - 1
        nheads = q.shape[1]
        if bias.dim() != 4 or bias.shape[0] != batch or bias.shape[1] != nheads:
            raise ValueError(
                f"bias must be (B={batch}, H={nheads}, L_q, L_k) in per-sample local coordinates, "
                f"got {tuple(bias.shape)}."
            )
        if bias.shape[2] < max_seqlen_q or bias.shape[3] < max_seqlen_k:
            raise ValueError(
                f"bias local dims {tuple(bias.shape[2:])} are smaller than "
                f"(max_seqlen_q={max_seqlen_q}, max_seqlen_k={max_seqlen_k})."
            )
        if bias.dtype not in (q.dtype, torch.float32):
            raise ValueError(f"bias dtype must be {q.dtype} or float32, got {bias.dtype}.")
        if not bias.is_cuda:
            raise ValueError("bias must be a CUDA tensor.")


def _flash_attn_varlen_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch = cu_seqlens_q.shape[0] - 1
    _, nheads, headdim = q.shape

    seqlen_q_rounded = math.ceil(max(max_seqlen_q, 1) / 128) * 128
    # zeros, not empty: the kernel only writes the real query rows and a custom op must return deterministic outputs
    lse = torch.zeros((batch * nheads, seqlen_q_rounded), device=q.device, dtype=torch.float32)
    # custom-op outputs must have the layout the fake kernel predicts: always contiguous
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)

    has_bias = bias is not None
    bias_strides = (
        (bias.stride(0), bias.stride(1), bias.stride(2), bias.stride(3)) if bias is not None else (0, 0, 0, 0)
    )

    block_headdim = max(triton.next_power_of_2(headdim), 16)
    grid = lambda META: (batch * nheads, triton.cdiv(max_seqlen_q, META["BLOCK_M"]))  # noqa: E731
    _fwd_kernel[grid](
        q,
        k,
        v,
        bias,
        out,
        lse,
        cu_seqlens_q,
        cu_seqlens_k,
        softmax_scale,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        *bias_strides,
        out.stride(0),
        out.stride(1),
        nheads,
        headdim,
        seqlen_q_rounded,
        max_seqlen_q // 32,
        max_seqlen_k // 32,  # triton cache keys (limit recompiles)
        has_bias,
        _dot_precision(q.dtype),
        block_headdim,
    )
    return out, lse


def _flash_attn_varlen_backward(
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    lse: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    do = _require_last_dim_contiguous(do)

    batch = cu_seqlens_q.shape[0] - 1
    _, nheads, headdim = q.shape
    seqlen_q_rounded = math.ceil(max(max_seqlen_q, 1) / 128) * 128

    # fp32 accumulator for dq (read-modify-write across kv blocks), zeroed by
    # the autotune pre-hook before every kernel launch
    dq_accum = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    dk = torch.zeros(k.shape, dtype=k.dtype, device=k.device)  # contiguous, like every custom-op output
    dv = torch.zeros(v.shape, dtype=v.dtype, device=v.device)

    has_bias = bias is not None
    dbias = torch.zeros(bias.shape, dtype=bias.dtype, device=bias.device) if bias is not None else None

    delta = torch.empty_like(lse)
    block_headdim = max(triton.next_power_of_2(headdim), 16)

    pre_grid = lambda META: (batch * nheads, triton.cdiv(max_seqlen_q, META["BLOCK_M"]))  # noqa: E731
    _bwd_preprocess[pre_grid](
        out,
        do,
        delta,
        cu_seqlens_q,
        out.stride(0),
        out.stride(1),
        do.stride(0),
        do.stride(1),
        nheads,
        headdim,
        seqlen_q_rounded,
        BLOCK_M=128,
        BLOCK_HEADDIM=block_headdim,
    )

    bias_strides = (
        (bias.stride(0), bias.stride(1), bias.stride(2), bias.stride(3)) if bias is not None else (0, 0, 0, 0)
    )
    dbias_strides = (
        (dbias.stride(0), dbias.stride(1), dbias.stride(2), dbias.stride(3)) if dbias is not None else (0, 0, 0, 0)
    )

    grid = lambda META: (batch * nheads,)  # noqa: E731
    _bwd_kernel[grid](
        q,
        k,
        v,
        bias,
        do,
        dq_accum,
        dk,
        dv,
        dbias,
        lse,
        delta,
        cu_seqlens_q,
        cu_seqlens_k,
        softmax_scale,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        *bias_strides,
        do.stride(0),
        do.stride(1),
        dq_accum.stride(0),
        dq_accum.stride(1),
        dk.stride(0),
        dk.stride(1),
        dv.stride(0),
        dv.stride(1),
        *dbias_strides,
        nheads,
        headdim,
        seqlen_q_rounded,
        max_seqlen_q // 32,
        max_seqlen_k // 32,
        has_bias,
        _dot_precision(q.dtype),
        block_headdim,
    )

    dq = dq_accum.to(q.dtype)
    return dq, dk, dv, dbias


@torch.library.custom_op("seesawml::flash_bias_varlen_fwd", mutates_args=())
def _flash_bias_varlen_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward kernel as a custom op: `torch.compile` keeps it in the graph as one opaque node. Returns `(out, lse)`."""
    q, k, v = (_require_last_dim_contiguous(t) for t in (q, k, v))
    if bias is not None:
        bias = _require_last_dim_contiguous(bias)

    if q.shape[0] == 0 or k.shape[0] == 0:
        # degenerate packs: attention over nothing is defined as zero
        batch, nheads = cu_seqlens_q.shape[0] - 1, q.shape[1]
        seqlen_q_rounded = ((max(max_seqlen_q, 1) + 127) // 128) * 128
        lse = torch.zeros((batch * nheads, seqlen_q_rounded), device=q.device, dtype=torch.float32)
        return torch.zeros(q.shape, dtype=q.dtype, device=q.device), lse

    return _flash_attn_varlen_forward(
        q, k, v, bias, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale
    )


@_flash_bias_varlen_fwd.register_fake
def _flash_bias_varlen_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    # output shapes only, `max_seqlen_q` may be a symbolic int here
    batch, nheads = cu_seqlens_q.shape[0] - 1, q.shape[1]
    seqlen_q_rounded = ((torch.sym_max(max_seqlen_q, 1) + 127) // 128) * 128
    return q.new_empty(q.shape), q.new_empty((batch * nheads, seqlen_q_rounded), dtype=torch.float32)


@torch.library.custom_op("seesawml::flash_bias_varlen_bwd", mutates_args=())
def _flash_bias_varlen_bwd(
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    lse: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward kernel as a custom op. Returns `(dq, dk, dv, dbias)`, `dbias` is empty without a bias."""
    q, k, v = (_require_last_dim_contiguous(t) for t in (q, k, v))
    if bias is not None:
        bias = _require_last_dim_contiguous(bias)

    if q.shape[0] == 0 or k.shape[0] == 0:
        dq_zero = torch.zeros(q.shape, dtype=q.dtype, device=q.device)
        dk_zero = torch.zeros(k.shape, dtype=k.dtype, device=k.device)
        dv_zero = torch.zeros(v.shape, dtype=v.dtype, device=v.device)
        dbias_zero = (
            torch.zeros(bias.shape, dtype=bias.dtype, device=bias.device) if bias is not None else q.new_empty(0)
        )
        return dq_zero, dk_zero, dv_zero, dbias_zero

    # note: no inference_mode here - grads returned to autograd must be
    # regular tensors (they get accumulated in-place downstream). The
    # autotune pre-hook only mutates the fresh dq accumulator, never a
    # saved tensor, so there is no version-counter hazard.
    dq, dk, dv, dbias = _flash_attn_varlen_backward(
        do, q, k, v, bias, out, lse, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale
    )
    return dq, dk, dv, (dbias if dbias is not None else q.new_empty(0))


@_flash_bias_varlen_bwd.register_fake
def _flash_bias_varlen_bwd_fake(
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    lse: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dbias = bias.new_empty(bias.shape) if bias is not None else q.new_empty(0)
    return q.new_empty(q.shape), k.new_empty(k.shape), v.new_empty(v.shape), dbias


def _flash_bias_varlen_setup_context(ctx, inputs, output) -> None:
    q, k, v, bias, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, bias, out, lse, cu_seqlens_q, cu_seqlens_k)
    ctx.max_seqlen_q = max_seqlen_q
    ctx.max_seqlen_k = max_seqlen_k
    ctx.softmax_scale = softmax_scale


def _flash_bias_varlen_backward(ctx, dout: torch.Tensor, dlse: torch.Tensor) -> tuple:
    q, k, v, bias, out, lse, cu_seqlens_q, cu_seqlens_k = ctx.saved_tensors
    dq, dk, dv, dbias = _flash_bias_varlen_bwd(
        dout, q, k, v, bias, out, lse, cu_seqlens_q, cu_seqlens_k, ctx.max_seqlen_q, ctx.max_seqlen_k, ctx.softmax_scale
    )
    # one entry per forward input, `None` for the non-differentiable ones
    return dq, dk, dv, (dbias if bias is not None else None), None, None, None, None, None


_flash_bias_varlen_fwd.register_autograd(_flash_bias_varlen_backward, setup_context=_flash_bias_varlen_setup_context)


def flash_bias_varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    bias: torch.Tensor | None = None,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Packed varlen attention with an optional trainable additive bias.

    Parameters
    ----------
    q : torch.Tensor
        Packed queries `(T_q, H, D)`.
    k, v : torch.Tensor
        Packed keys / values `(T_k, H, D)`. The i-th sequence of the query
        pack attends only to the i-th sequence of the key pack.
    cu_seqlens_q, cu_seqlens_k : torch.Tensor
        `(B + 1,)` int32 cumulative sequence boundaries of the two packs.
    max_seqlen_q, max_seqlen_k : int
        Upper bounds on the per-sample sequence lengths (used for kernel
        tiling; an overestimate is valid).
    bias : torch.Tensor or None
        Optional additive `(B, H, L_q, L_k)` attention-logit bias in
        per-sample local coordinates, `L_q >= max_seqlen_q` and
        `L_k >= max_seqlen_k`. Receives gradients.
    softmax_scale : float or None
        Scale applied to `q k^T` before the bias is added. Defaults to
        `1 / sqrt(D)`.

    Returns
    -------
    torch.Tensor
        Packed attention output `(T_q, H, D)`.
    """
    max_seqlen_q = int(max_seqlen_q)
    max_seqlen_k = int(max_seqlen_k)
    _validate_inputs(q, k, v, bias, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k)

    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(q.shape[-1])

    out, _ = _flash_bias_varlen_fwd(
        q, k, v, bias, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale
    )
    return out


def flash_bias_varlen_self_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    bias: torch.Tensor | None = None,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Self-attention convenience wrapper: one pack serves as q, k and v."""
    return flash_bias_varlen_attention(
        q,
        k,
        v,
        cu_seqlens,
        cu_seqlens,
        max_seqlen,
        max_seqlen,
        bias=bias,
        softmax_scale=softmax_scale,
    )
