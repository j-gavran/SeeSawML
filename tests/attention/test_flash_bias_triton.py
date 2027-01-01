"""Numerics tests for the varlen flash-bias Triton kernel.

Every case checks the forward output and all gradients (dq, dk, dv, dbias)
against a per-sample dense softmax-attention reference computed in fp32.
Skips on machines without CUDA (Triton is GPU-only).
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from seesawml.models.attention.attend import PairBias

from tests.pair_bias import full_table, random_pair_bias

HAS_CUDA = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not HAS_CUDA, reason="the Triton kernel requires CUDA")

if HAS_CUDA:
    from seesawml.models.attention.flash_bias_triton import (
        _flash_bias_varlen_fwd,
        flash_bias_varlen_attention,
    )

DEV = "cuda"


def _make_pack(lens: list[int], H: int, D: int, dtype: torch.dtype, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=DEV).manual_seed(seed)
    T = sum(lens)
    cu = torch.zeros(len(lens) + 1, dtype=torch.int32, device=DEV)
    cu[1:] = torch.tensor(lens, device=DEV, dtype=torch.int32).cumsum(0)
    x = torch.randn(T, H, D, device=DEV, dtype=dtype, generator=gen)
    return x, cu


def _reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    bias: torch.Tensor | None,
    scale: float,
    causal: bool = False,
) -> torch.Tensor:
    """Per-sample dense softmax attention in fp32."""
    B = cu_q.shape[0] - 1
    outs = []
    for b in range(B):
        qs, qe = int(cu_q[b]), int(cu_q[b + 1])
        ks, ke = int(cu_k[b]), int(cu_k[b + 1])
        if qe == qs:
            continue
        qb, kb, vb = q[qs:qe].float(), k[ks:ke].float(), v[ks:ke].float()
        if ke == ks:
            outs.append(torch.zeros_like(qb))
            continue
        logits = torch.einsum("qhd,khd->hqk", qb, kb) * scale
        if bias is not None:
            logits = logits + bias[b, :, : qe - qs, : ke - ks].float()
        if causal:
            logits = logits.masked_fill(torch.ones_like(logits, dtype=torch.bool).triu(diagonal=1), float("-inf"))
        attn = logits.softmax(dim=-1)
        outs.append(torch.einsum("hqk,khd->qhd", attn, vb))
    if not outs:
        return q.new_zeros(0, q.shape[1], q.shape[2], dtype=torch.float32)
    return torch.cat(outs, dim=0)


def _run_case(
    lens_q: list[int],
    lens_k: list[int] | None,
    H: int,
    D: int,
    dtype: torch.dtype,
    with_bias: bool,
    atol: float,
    rtol: float,
    bias_dtype: torch.dtype | None = None,
    n_free: int = 1,
    causal: bool = False,
) -> None:
    lens_k = lens_k if lens_k is not None else lens_q
    q, cu_q = _make_pack(lens_q, H, D, dtype, seed=0)
    k, cu_k = _make_pack(lens_k, H, D, dtype, seed=1)
    v, _ = _make_pack(lens_k, H, D, dtype, seed=2)
    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)

    mq, mk = max(lens_q), max(lens_k)
    scale = D**-0.5

    bias = random_pair_bias(lens_q, H, n_free, bias_dtype or dtype, DEV) if with_bias else None

    out = flash_bias_varlen_attention(q, k, v, cu_q, cu_k, mq, mk, bias=bias, softmax_scale=scale, causal=causal)
    do = torch.randn_like(out)
    out.backward(do)
    grads = [t.grad for t in (q, k, v)] + ([bias.rows.grad] if bias is not None else [])

    # fp32 reference on detached leaves
    q_ref = q.detach().float().requires_grad_(True)
    k_ref = k.detach().float().requires_grad_(True)
    v_ref = v.detach().float().requires_grad_(True)
    leaves = [q_ref, k_ref, v_ref]
    table = None
    if bias is not None:
        rows_ref = bias.rows.detach().float().requires_grad_(True)
        table = full_table(replace(bias, rows=rows_ref), lens_q)
        leaves.append(rows_ref)

    ref = _reference(q_ref, k_ref, v_ref, cu_q, cu_k, table, scale, causal)
    ref.backward(do.float())
    ref_grads = [t.grad for t in leaves]

    torch.testing.assert_close(out.float(), ref, atol=atol, rtol=rtol)
    for name, got, want in zip(["dq", "dk", "dv", "dbias"], grads, ref_grads):
        assert got is not None
        torch.testing.assert_close(got.float(), want, atol=atol * 4, rtol=rtol, msg=lambda m: f"{name}: {m}")  # noqa: B023 - called in this iteration


TINY = [3, 12, 1, 7, 9]  # physics-like ragged event sizes


@requires_cuda
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("with_bias", [False, True])
def test_self_attention_fp32(with_bias: bool, causal: bool) -> None:
    _run_case(TINY, None, H=8, D=16, dtype=torch.float32, with_bias=with_bias, atol=1e-4, rtol=1e-4, causal=causal)


@requires_cuda
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "dtype,atol",
    [(torch.bfloat16, 3e-2), (torch.float16, 6e-3)],
)
def test_self_attention_half_precision(dtype: torch.dtype, atol: float, causal: bool) -> None:
    _run_case(TINY, None, H=8, D=16, dtype=dtype, with_bias=True, atol=atol, rtol=atol, causal=causal)


@requires_cuda
def test_fp32_bias_with_bf16_qkv() -> None:
    """The pairwise embedder may emit an fp32 bias under bf16 autocast."""
    _run_case(
        TINY, None, H=8, D=16, dtype=torch.bfloat16, with_bias=True, atol=3e-2, rtol=3e-2, bias_dtype=torch.float32
    )


@requires_cuda
@pytest.mark.parametrize("head_dim", [24, 80, 128])
def test_non_power_of_two_and_max_head_dims(head_dim: int) -> None:
    _run_case([5, 2, 17], None, H=2, D=head_dim, dtype=torch.float32, with_bias=True, atol=1e-4, rtol=1e-4)


@requires_cuda
@pytest.mark.parametrize("causal", [False, True])
def test_sequences_crossing_block_boundaries(causal: bool) -> None:
    lens = [130, 257, 64, 100]
    _run_case(lens, None, H=4, D=32, dtype=torch.float32, with_bias=True, atol=3e-4, rtol=3e-4, causal=causal)


@requires_cuda
def test_cross_attention_pooling_shape() -> None:
    """Fixed query count per sample against a ragged key pack (attention pooling)."""
    _run_case([4, 4, 4], [9, 1, 23], H=8, D=16, dtype=torch.float32, with_bias=False, atol=1e-4, rtol=1e-4)
    _run_case([1, 1, 1, 1], [3, 30, 2, 11], H=8, D=16, dtype=torch.float32, with_bias=False, atol=1e-4, rtol=1e-4)


@requires_cuda
def test_cross_attention_with_empty_kv_sample() -> None:
    """A sample with zero keys must produce a zero output row block."""
    _run_case([2, 3, 2], [4, 0, 6], H=4, D=16, dtype=torch.float32, with_bias=False, atol=1e-4, rtol=1e-4)


@requires_cuda
@pytest.mark.parametrize("n_free", [0, 1])
def test_single_token_events(n_free: int) -> None:
    """The one token has an object, or no pair of the batch has a bias."""
    _run_case([1], None, H=8, D=16, dtype=torch.float32, with_bias=True, atol=1e-4, rtol=1e-4, n_free=n_free)


@requires_cuda
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("n_free", [0, 1, 3])
def test_events_without_tokens_or_objects(n_free: int, causal: bool) -> None:
    _run_case(
        [0, 5, 1, 0, 9, 2, 0],
        None,
        H=4,
        D=16,
        dtype=torch.float32,
        with_bias=True,
        atol=1e-4,
        rtol=1e-4,
        n_free=n_free,
        causal=causal,
    )


@requires_cuda
def test_repeated_runs_are_bit_identical() -> None:
    """No autotune/race nondeterminism: fwd and all grads are bit-stable."""
    torch.manual_seed(1)
    lens = [12, 3, 129, 64, 1, 33] * 4
    cu = torch.zeros(len(lens) + 1, dtype=torch.int32, device=DEV)
    cu[1:] = torch.tensor(lens, device=DEV, dtype=torch.int32).cumsum(0)
    T, H, D, L = int(cu[-1]), 8, 16, max(lens)

    q = torch.randn(T, H, D, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)
    bias = random_pair_bias(lens, H, dtype=torch.bfloat16, device=DEV)
    rows = bias.rows
    do = torch.randn(T, H, D, device=DEV, dtype=torch.bfloat16)

    ref: tuple[torch.Tensor, ...] | None = None
    for _ in range(5):
        for t in (q, k, v, rows):
            t.grad = None
        out = flash_bias_varlen_attention(q, k, v, cu, cu, L, L, bias=bias)
        out.backward(do)
        assert q.grad is not None and k.grad is not None and v.grad is not None and rows.grad is not None
        cur = (out.detach().clone(), q.grad.clone(), k.grad.clone(), v.grad.clone(), rows.grad.clone())
        if ref is None:
            ref = cur
            continue
        for name, a, b in zip(["out", "dq", "dk", "dv", "dbias"], ref, cur):
            assert torch.equal(a, b), f"{name} not bit-identical across runs"


@requires_cuda
def test_no_cross_sample_leakage() -> None:
    """Perturbing sample j must not change sample i's output."""
    lens = [5, 7, 4]
    q, cu = _make_pack(lens, 4, 16, torch.float32, seed=0)
    k, _ = _make_pack(lens, 4, 16, torch.float32, seed=1)
    v, _ = _make_pack(lens, 4, 16, torch.float32, seed=2)

    out = flash_bias_varlen_attention(q, k, v, cu, cu, max(lens), max(lens))

    k2 = k.clone()
    k2[int(cu[1]) : int(cu[2])] += 100.0  # blow up sample 1's keys
    out2 = flash_bias_varlen_attention(q, k2, v, cu, cu, max(lens), max(lens))

    torch.testing.assert_close(out[: int(cu[1])], out2[: int(cu[1])])
    torch.testing.assert_close(out[int(cu[2]) :], out2[int(cu[2]) :])
    assert not torch.allclose(out[int(cu[1]) : int(cu[2])], out2[int(cu[1]) : int(cu[2])])


@requires_cuda
def test_max_seqlen_overestimate_is_valid() -> None:
    """An over-large max_seqlen (static cap) must not change the result."""
    lens = [3, 9, 5]
    q, cu = _make_pack(lens, 4, 16, torch.float32, seed=0)
    k, _ = _make_pack(lens, 4, 16, torch.float32, seed=1)
    v, _ = _make_pack(lens, 4, 16, torch.float32, seed=2)
    bias = random_pair_bias(lens, 4, device=DEV)

    tight = flash_bias_varlen_attention(q, k, v, cu, cu, max(lens), max(lens), bias=bias)
    loose = flash_bias_varlen_attention(q, k, v, cu, cu, 32, 32, bias=bias)
    torch.testing.assert_close(tight, loose)


@requires_cuda
class TestValidation:
    def _qkv(self):
        q, cu = _make_pack([3, 4], 2, 16, torch.float32, seed=0)
        return q, q.clone(), q.clone(), cu

    @pytest.mark.parametrize(("lens", "heads"), [([3, 4], 3), ([3, 3, 1], 2)], ids=["heads", "events"])
    def test_rejects_wrong_bias_shape(self, lens: list[int], heads: int) -> None:
        q, k, v, cu = self._qkv()
        with pytest.raises(ValueError, match="bias needs rows"):
            flash_bias_varlen_attention(q, k, v, cu, cu, 4, 4, bias=random_pair_bias(lens, heads, device=DEV))

    def test_rejects_a_bias_in_cross_attention(self) -> None:
        q, k, v, cu = self._qkv()
        bias = random_pair_bias([3, 4], 2, device=DEV)
        cu_q = torch.tensor([0, 1, 2], dtype=torch.int32, device=DEV)
        with pytest.raises(ValueError, match="self-attention"):
            flash_bias_varlen_attention(q[:2], k, v, cu_q, cu, 1, 4, bias=bias)

    def test_rejects_non_int32_cu_seqlens(self) -> None:
        q, k, v, cu = self._qkv()
        with pytest.raises(ValueError, match="int32"):
            flash_bias_varlen_attention(q, k, v, cu.long(), cu.long(), 4, 4)

    def test_rejects_mismatched_sample_counts(self) -> None:
        q, k, v, cu = self._qkv()
        cu_k = torch.tensor([0, 3, 5, 7], dtype=torch.int32, device=DEV)
        with pytest.raises(ValueError, match="same number of samples"):
            flash_bias_varlen_attention(q, k, v, cu, cu_k, 4, 4)

    def test_rejects_head_dim_over_128(self) -> None:
        q = torch.randn(4, 2, 160, device=DEV)
        cu = torch.tensor([0, 4], dtype=torch.int32, device=DEV)
        with pytest.raises(ValueError, match="head dim"):
            flash_bias_varlen_attention(q, q, q, cu, cu, 4, 4)


# ---------------------------------------------------------------------------
# torch.compile: the kernel is a custom op that stays inside the graph
# ---------------------------------------------------------------------------


def _model_layout_inputs(
    lens: list[int], H: int, D: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """q/k/v with the strides the varlen model produces: k/v are chunks of one projection.
    Fake kernels must predict output layouts for these too."""
    q, cu = _make_pack(lens, H, D, torch.float32, seed=0)
    kv, _ = _make_pack(lens, H, 2 * D, torch.float32, seed=1)
    k, v = kv.chunk(2, dim=-1)
    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)

    return q, k, v, cu


@requires_cuda
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("with_bias", [False, True])
def test_custom_op_passes_opcheck(with_bias: bool, causal: bool) -> None:
    """Schema, fake tensor, autograd registration and AOT dispatch agree with the eager kernel."""
    lens = [3, 12, 1, 7]
    q, k, v, cu = _model_layout_inputs(lens, H=2, D=16)
    bias = random_pair_bias(lens, 2, device=DEV)
    pairs = (bias.rows, bias.starts, bias.slots) if with_bias else (None, None, None)

    torch.library.opcheck(_flash_bias_varlen_fwd, (q, k, v, *pairs, cu, cu, max(lens), max(lens), 0.25, causal))


@requires_cuda
@pytest.mark.parametrize("causal", [False, True])
def test_compiled_fullgraph_matches_eager(causal: bool) -> None:
    """`fullgraph=True` holds the kernel in one graph, reuses it across lengths, and matches eager forward and backward."""

    def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu: torch.Tensor, max_len: int, bias: PairBias):
        return flash_bias_varlen_attention(q * 1.5, k, v, cu, cu, max_len, max_len, bias=bias, causal=causal)

    torch._dynamo.reset()
    compiled = torch.compile(attend, fullgraph=True, dynamic=True)

    # all sizes distinct on the first call (B=4, H=2, D=16, L=12): dynamo gives equal sizes one shared symbol
    with torch._dynamo.config.patch(error_on_recompile=True):
        for lens in ([3, 12, 1, 7], [5, 2, 9]):
            q, k, v, cu = _model_layout_inputs(lens, H=2, D=16)
            bias = random_pair_bias(lens, 2, device=DEV)
            leaves = [q, k, v, bias.rows]

            out = attend(q, k, v, cu, max(lens), bias)
            out.square().sum().backward()
            grads = []
            for t in leaves:
                assert t.grad is not None
                grads.append(t.grad.clone())
                t.grad = None

            out_compiled = compiled(q, k, v, cu, max(lens), bias)
            out_compiled.square().sum().backward()

            torch.testing.assert_close(out_compiled, out)
            for t, want in zip(leaves, grads):
                torch.testing.assert_close(t.grad, want)

    torch._dynamo.reset()
