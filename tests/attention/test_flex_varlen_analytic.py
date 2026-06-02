"""Equivalence tests for the analytic flex-varlen block-mask construction.

The analytic builders (`build_flex_varlen_self_context` /
`build_flex_varlen_cross_context`) construct the flex `BlockMask` directly from
`cu_seqlens` in O(num_blocks), replacing the generic `create_block_mask`
doc-mask sweep (kept as `*_reference`). These tests assert the analytic mask is
mathematically identical to the reference mask and to a dense ground truth, and
that its block set is a superset of the truly non-empty blocks (the correctness
invariant). `flex_attention` has no CPU backend, so all tests are CUDA-gated.
"""

import math

import pytest
import torch
from seesawml.models.attention.flex_varlen import (
    build_flex_varlen_cross_context,
    build_flex_varlen_cross_context_reference,
    build_flex_varlen_self_context,
    build_flex_varlen_self_context_reference,
    flex_cross_attention,
    flex_self_attention,
    make_pairwise_bias_score_mod,
)
from torch.nn.attention.flex_attention import _ordered_to_dense

# This module runs the compiled flex_attention singleton across many distinct
# (nqb, max_kv, requires_grad) shapes; raise the recompile budget so the shared
# singleton can hold them all instead of churning past the default limit of 8.
torch._dynamo.config.recompile_limit = 256

HAS_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda") if HAS_CUDA else torch.device("cpu")
DTYPE = torch.float32
BS = 128  # _FLEX_BLOCK_SIZE

requires_cuda = pytest.mark.skipif(not HAS_CUDA, reason="flex_attention requires CUDA")

H, DH = 4, 16
SCALE = DH**-0.5

# length distributions: sub-block, multi-block, empty-middle, single, off-by-one
SELF_LENGTHS = [
    [6, 3, 5, 2],
    [7, 4, 6, 3],
    [200, 50, 300],
    [130, 0, 90],
    [300],
    [128],
    [129],
    [256],
    [2, 0, 3],
]
CROSS_LENGTHS = [
    ([2, 2], [200, 50]),
    ([6, 3, 5, 2], [6, 3, 5, 2]),
    ([1, 1, 1], [130, 0, 90]),
    ([5, 4], [300, 1]),
]


def _cu(lengths: list[int]) -> tuple[torch.Tensor, int]:
    cu = torch.zeros(len(lengths) + 1, dtype=torch.int32, device=DEVICE)
    cu[1:] = torch.cumsum(torch.tensor(lengths, device=DEVICE), 0)
    return cu, int(cu[-1].item())


def _qkv(t: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=DEVICE).manual_seed(t)

    def r() -> torch.Tensor:
        return torch.randn(t, H, DH, device=DEVICE, dtype=DTYPE, generator=g)

    return r(), r(), r()


def _total_occupancy(block_mask) -> torch.Tensor:
    """Dense [.., Q_blocks, KV_blocks] block occupancy (partial OR full)."""
    occ = _ordered_to_dense(block_mask.kv_num_blocks, block_mask.kv_indices) > 0
    if block_mask.full_kv_num_blocks is not None:
        occ = occ | (_ordered_to_dense(block_mask.full_kv_num_blocks, block_mask.full_kv_indices) > 0)
    return occ


def _q_occupancy(block_mask) -> torch.Tensor:
    occ = _ordered_to_dense(block_mask.q_num_blocks, block_mask.q_indices) > 0
    if block_mask.full_q_num_blocks is not None:
        occ = occ | (_ordered_to_dense(block_mask.full_q_num_blocks, block_mask.full_q_indices) > 0)
    return occ


def _dense_ref_self(q, k, v, seq_id) -> torch.Tensor:
    """Ground-truth dense block-diagonal attention. q/k/v: (T, H, DH)."""
    qd, kd, vd = (x.permute(1, 0, 2) for x in (q, k, v))  # (H, T, DH)
    scores = torch.matmul(qd, kd.transpose(-1, -2)) * SCALE  # (H, T, T)
    allow = seq_id[:, None] == seq_id[None, :]  # (T, T)
    scores = scores.masked_fill(~allow.unsqueeze(0), float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, vd)  # (H, T, DH)
    return out.permute(1, 0, 2)


# --------------------------------------------------------------------------- #
# Self-attention: analytic vs reference (same kernel, same mask_mod)
# --------------------------------------------------------------------------- #
@requires_cuda
@pytest.mark.parametrize("lengths", SELF_LENGTHS)
@pytest.mark.parametrize("with_bias", [False, True])
def test_self_analytic_matches_reference(lengths, with_bias):
    cu, t = _cu(lengths)
    ref = build_flex_varlen_self_context_reference(cu, t)
    new = build_flex_varlen_self_context(cu, t)
    q, k, v = _qkv(t)

    if with_bias:
        lmax = max(lengths)
        bias = torch.randn(len(lengths), H, lmax, lmax, device=DEVICE, dtype=DTYPE)
        sm_ref = make_pairwise_bias_score_mod(bias, ref.seq_id, ref.local_pos)
        sm_new = make_pairwise_bias_score_mod(bias, new.seq_id, new.local_pos)
    else:
        sm_ref = sm_new = None

    o_ref = flex_self_attention(q, k, v, SCALE, ref, score_mod=sm_ref)
    o_new = flex_self_attention(q, k, v, SCALE, new, score_mod=sm_new)
    # same kernel + same mask_mod -> effectively bit-identical
    torch.testing.assert_close(o_new, o_ref, atol=1e-6, rtol=1e-6)


@requires_cuda
@pytest.mark.parametrize("lengths", SELF_LENGTHS)
def test_self_analytic_matches_dense(lengths):
    cu, t = _cu(lengths)
    new = build_flex_varlen_self_context(cu, t)
    q, k, v = _qkv(t)
    o_new = flex_self_attention(q, k, v, SCALE, new)
    o_dense = _dense_ref_self(q, k, v, new.seq_id)
    torch.testing.assert_close(o_new, o_dense, atol=5e-5, rtol=5e-5)


# --------------------------------------------------------------------------- #
# Self-attention: block-structure invariants
# --------------------------------------------------------------------------- #
@requires_cuda
@pytest.mark.parametrize("lengths", SELF_LENGTHS)
def test_self_block_structure(lengths):
    cu, t = _cu(lengths)
    ref = build_flex_varlen_self_context(cu, t)  # analytic
    refc = build_flex_varlen_self_context_reference(cu, t)

    nqb = ref.block_mask.kv_num_blocks.shape[-1]
    assert nqb == math.ceil(t / BS)

    new_occ = _total_occupancy(ref.block_mask)
    ref_occ = _total_occupancy(refc.block_mask)
    # correctness invariant: analytic block set must cover every non-empty block
    assert bool((new_occ >= ref_occ).all()), "analytic kv-block set is not a superset of the true non-empty set"

    # symmetry: for self-attn the backward Q-side must cover the same blocks as
    # the forward KV-side (transpose of a symmetric occupancy equals itself)
    q_occ = _q_occupancy(ref.block_mask)
    assert bool((q_occ == new_occ.transpose(-1, -2)).all())


# --------------------------------------------------------------------------- #
# Cross-attention: analytic vs reference
# --------------------------------------------------------------------------- #
@requires_cuda
@pytest.mark.parametrize("lengths_q,lengths_k", CROSS_LENGTHS)
def test_cross_analytic_matches_reference(lengths_q, lengths_k):
    cuq, tq = _cu(lengths_q)
    cuk, tk = _cu(lengths_k)
    ref = build_flex_varlen_cross_context_reference(cuq, cuk, tq, tk)
    new = build_flex_varlen_cross_context(cuq, cuk, tq, tk)
    q, _, _ = _qkv(tq)
    _, k, v = _qkv(tk)
    o_ref = flex_cross_attention(q, k, v, SCALE, ref)
    o_new = flex_cross_attention(q, k, v, SCALE, new)
    torch.testing.assert_close(o_new, o_ref, atol=1e-6, rtol=1e-6)


@requires_cuda
@pytest.mark.parametrize("n_samples,num_queries", [(160, 1), (130, 2), (300, 1)])
def test_cross_pooling_style_matches_reference(n_samples, num_queries):
    """Regression: pooling cross-attention packs `num_queries` queries per
    sample, so t_q = n_samples * num_queries spans MANY query blocks (nqb > 1).
    With nqb > 1 the q-block kv-ranges start at large block indices, which is
    exactly what tripped the old `from_kv_blocks` densification. Covers fwd
    AND backward-gradient equivalence."""
    g = torch.Generator(device=DEVICE).manual_seed(n_samples)
    k_lengths = torch.randint(5, 30, (n_samples,), device=DEVICE, generator=g).tolist()
    q_lengths = [num_queries] * n_samples
    cuq, tq = _cu(q_lengths)
    cuk, tk = _cu(k_lengths)
    assert tq > 128  # genuinely multi-block on the query side

    ref = build_flex_varlen_cross_context_reference(cuq, cuk, tq, tk)
    new = build_flex_varlen_cross_context(cuq, cuk, tq, tk)

    def run(ctx, req):
        q = torch.randn(tq, H, DH, device=DEVICE, dtype=DTYPE, requires_grad=req)
        k = torch.randn(tk, H, DH, device=DEVICE, dtype=DTYPE, requires_grad=req)
        v = torch.randn(tk, H, DH, device=DEVICE, dtype=DTYPE, requires_grad=req)
        torch.manual_seed(0)
        for t in (q, k, v):
            with torch.no_grad():
                t.normal_()
        o = flex_cross_attention(q, k, v, SCALE, ctx)
        if req:
            o.sum().backward()
            return o, (q.grad, k.grad, v.grad)
        return o, None

    o_ref, _ = run(ref, False)
    o_new, _ = run(new, False)
    torch.testing.assert_close(o_new, o_ref, atol=1e-5, rtol=1e-5)

    _, g_ref = run(ref, True)
    _, g_new = run(new, True)
    for gn, gr in zip(g_new, g_ref):
        torch.testing.assert_close(gn, gr, atol=1e-5, rtol=1e-5)


@requires_cuda
@pytest.mark.parametrize("lengths_q,lengths_k", CROSS_LENGTHS)
def test_cross_block_structure(lengths_q, lengths_k):
    cuq, tq = _cu(lengths_q)
    cuk, tk = _cu(lengths_k)
    new = build_flex_varlen_cross_context(cuq, cuk, tq, tk)
    refc = build_flex_varlen_cross_context_reference(cuq, cuk, tq, tk)
    new_occ = _total_occupancy(new.block_mask)
    ref_occ = _total_occupancy(refc.block_mask)
    assert bool((new_occ >= ref_occ).all())


# --------------------------------------------------------------------------- #
# Backward: the analytic mask must carry valid Q-side blocks
# --------------------------------------------------------------------------- #
@requires_cuda
@pytest.mark.parametrize("lengths", [[200, 50, 300, 17], [6, 3, 5, 2], [130, 0, 90]])
def test_self_grad_matches_reference(lengths):
    """Backward gradients (not just finiteness) must match the reference mask —
    confirms the symmetric narrow Q-side is correct, not merely non-crashing."""
    cu, t = _cu(lengths)

    def run(ctx):
        q = torch.randn(t, H, DH, device=DEVICE, dtype=DTYPE, requires_grad=True)
        k = torch.randn(t, H, DH, device=DEVICE, dtype=DTYPE, requires_grad=True)
        v = torch.randn(t, H, DH, device=DEVICE, dtype=DTYPE, requires_grad=True)
        torch.manual_seed(0)
        for x in (q, k, v):
            with torch.no_grad():
                x.normal_()
        flex_self_attention(q, k, v, SCALE, ctx).sum().backward()
        return q.grad, k.grad, v.grad

    g_new = run(build_flex_varlen_self_context(cu, t))
    g_ref = run(build_flex_varlen_self_context_reference(cu, t))
    for gn, gr in zip(g_new, g_ref):
        torch.testing.assert_close(gn, gr, atol=1e-5, rtol=1e-5)


@requires_cuda
def test_self_backward_finite():
    cu, t = _cu([6, 3, 5, 2])
    ctx = build_flex_varlen_self_context(cu, t)
    q = torch.randn(t, H, DH, device=DEVICE, dtype=DTYPE, requires_grad=True)
    k = torch.randn(t, H, DH, device=DEVICE, dtype=DTYPE, requires_grad=True)
    v = torch.randn(t, H, DH, device=DEVICE, dtype=DTYPE, requires_grad=True)
    flex_self_attention(q, k, v, SCALE, ctx).sum().backward()
    for g in (q.grad, k.grad, v.grad):
        assert g is not None and torch.isfinite(g).all()


@requires_cuda
def test_cross_backward_finite():
    cuq, tq = _cu([2, 2])
    cuk, tk = _cu([200, 50])
    ctx = build_flex_varlen_cross_context(cuq, cuk, tq, tk)
    q = torch.randn(tq, H, DH, device=DEVICE, dtype=DTYPE, requires_grad=True)
    k = torch.randn(tk, H, DH, device=DEVICE, dtype=DTYPE, requires_grad=True)
    v = torch.randn(tk, H, DH, device=DEVICE, dtype=DTYPE, requires_grad=True)
    flex_cross_attention(q, k, v, SCALE, ctx).sum().backward()
    for g in (q.grad, k.grad, v.grad):
        assert g is not None and torch.isfinite(g).all()


# --------------------------------------------------------------------------- #
# Sample-boundary isolation (no cross-sequence leakage), against the new mask
# --------------------------------------------------------------------------- #
@requires_cuda
def test_self_respects_sample_boundaries():
    lengths = [3, 4]
    cu, t = _cu(lengths)
    ctx = build_flex_varlen_self_context(cu, t)
    q, k, v = _qkv(t)
    out = flex_self_attention(q, k, v, SCALE, ctx)

    # permute sample-1's keys/values; sample-0's output must not change
    perm = 3 + torch.randperm(4, device=DEVICE)
    k2, v2 = k.clone(), v.clone()
    k2[3:7] = k[perm]
    v2[3:7] = v[perm]
    out2 = flex_self_attention(q, k2, v2, SCALE, ctx)
    torch.testing.assert_close(out[:3], out2[:3], atol=1e-5, rtol=1e-5)
