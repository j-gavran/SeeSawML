"""Tests for the user-pinned non-triton varlen backends.

kernels is Tri Dao's native FlashAttention-2 varlen kernel (prebuilt
from the Hub via the `kernels` package, packed layout, no nested-tensor
wrapping).
flash / mem_efficient / cudnn are the stock-SDPA kernels on nested jagged
tensors. math, the plain-torch reference, has its own tests in
`test_varlen_math_backend.py`.

On CUDA `varlen_backend` names exactly one kernel - nothing auto-switches. Each
SDPA backend must match the Triton flash-bias kernel numerically (same weights,
`bias=None`), reject an attention bias, and fail loudly (not fall back) on
inputs the pinned kernel cannot handle. Skips without CUDA.
"""

from __future__ import annotations

import pytest
import torch
from seesawml.models.attention.attend import VARLEN_BACKENDS, VarlenAttend, sdpa_varlen_attention
from seesawml.models.attention.config import AttentionBlockConfig
from seesawml.models.attention.layers import VarlenAttention, VarlenClassAttention
from seesawml.models.attention.pooling import VarlenAttentionPooling

from tests.pair_bias import random_pair_bias

HAS_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda") if HAS_CUDA else torch.device("cpu")

requires_cuda = pytest.mark.skipif(not HAS_CUDA, reason="varlen attention kernels require CUDA")

H, DIM_HEAD, DIM = 4, 32, 64


def _pack(lens: list[int], seed: int = 0, dtype: torch.dtype = torch.float32):
    torch.manual_seed(seed)
    t = sum(lens)
    cu = torch.zeros(len(lens) + 1, dtype=torch.int32, device=DEVICE)
    cu[1:] = torch.tensor(lens, dtype=torch.int32, device=DEVICE).cumsum(0)
    x = torch.randn(t, DIM, device=DEVICE, dtype=dtype)
    return x, cu, max(lens)


def test_varlen_backend_validation() -> None:
    assert VARLEN_BACKENDS == ("triton", "kernels", "flash", "mem_efficient", "cudnn", "math")

    for name in VARLEN_BACKENDS:
        VarlenAttend(H, DIM_HEAD, varlen_backend=name)

    with pytest.raises(ValueError, match="varlen_backend"):
        VarlenAttend(H, DIM_HEAD, varlen_backend="sdpa")

    with pytest.raises(ValueError, match="varlen_backend"):
        AttentionBlockConfig(embedding_dim=DIM, heads=H, dim_head=DIM_HEAD, varlen_backend="nope")


@requires_cuda
@pytest.mark.parametrize("backend", ["flash", "mem_efficient"])
def test_sdpa_backends_reject_bias(backend: str) -> None:
    layer = VarlenAttention(DIM, heads=H, dim_head=DIM_HEAD, dropout=0.0, varlen_backend=backend).to(DEVICE)
    x, cu, ms = _pack([3, 2])
    bias = random_pair_bias([3, 2], H, device=DEVICE)
    with pytest.raises(RuntimeError, match="bias"):
        layer(x, cu, ms, bias=bias)


@requires_cuda
@pytest.mark.parametrize(
    ("backend", "dtype"),
    [
        ("flash", torch.bfloat16),
        ("mem_efficient", torch.bfloat16),
        ("mem_efficient", torch.float32),
        ("math", torch.float32),
    ],
    ids=["flash-bf16", "mem_efficient-bf16", "mem_efficient-fp32", "math-fp32"],
)
def test_sdpa_backend_matches_triton_self_attention(backend: str, dtype: torch.dtype) -> None:
    lens = [5, 1, 7, 3]
    x, cu, ms = _pack(lens, seed=0, dtype=dtype)

    triton_layer = VarlenAttention(
        DIM, heads=H, dim_head=DIM_HEAD, dropout=0.0, qk_norm_type="RMSNorm", varlen_backend="triton"
    ).to(DEVICE)
    sdpa_layer = VarlenAttention(
        DIM, heads=H, dim_head=DIM_HEAD, dropout=0.0, qk_norm_type="RMSNorm", varlen_backend=backend
    ).to(DEVICE)
    sdpa_layer.load_state_dict(triton_layer.state_dict())
    triton_layer = triton_layer.to(dtype).eval()
    sdpa_layer = sdpa_layer.to(dtype).eval()

    with torch.no_grad():
        out_t = triton_layer(x, cu, ms)
        out_s = sdpa_layer(x, cu, ms)

    tol = 2e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(out_s, out_t, atol=tol, rtol=tol)


@requires_cuda
def test_no_fallback_flash_rejects_fp32_loudly() -> None:
    """The pinned kernel either runs or raises - fp32 through 'flash' must
    error, never silently switch kernels. `sdpa_kernel` enables only the
    pinned backend, so torch raises its no-viable-backend error."""
    layer = VarlenAttention(DIM, heads=H, dim_head=DIM_HEAD, dropout=0.0, varlen_backend="flash").to(DEVICE)
    x, cu, ms = _pack([3, 2], dtype=torch.float32)
    with pytest.raises(RuntimeError, match="No viable backend"):
        layer(x, cu, ms)


@requires_cuda
@pytest.mark.parametrize(
    ("backend", "should_run"),
    [("math", True), ("flash", False), ("mem_efficient", False)],
    ids=["math-accepts", "flash-rejects", "mem_efficient-rejects"],
)
def test_no_fallback_zero_length_sample(backend: str, should_run: bool) -> None:
    """Zero-length samples run on 'math' (and 'triton') and raise loudly on
    the fused kernels - no silent fallback."""
    lens = [3, 0, 4]
    dtype = torch.bfloat16 if backend == "flash" else torch.float32
    x, cu, ms = _pack(lens, seed=3, dtype=dtype)
    layer = VarlenAttention(DIM, heads=H, dim_head=DIM_HEAD, dropout=0.0, varlen_backend=backend).to(DEVICE).to(dtype)

    if not should_run:
        with pytest.raises(RuntimeError, match="No viable backend"):
            layer(x, cu, ms)
        return

    out = layer(x, cu, ms)
    assert out.shape == x.shape
    out.square().sum().backward()
    for name, p in layer.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


@requires_cuda
@pytest.mark.parametrize("backend", ["math", "mem_efficient"])
def test_class_attention_takes_an_event_without_particles(backend: str) -> None:
    """The class tokens are keys as well, so no sequence is empty for the kernels that reject empty ones."""
    main, cu, ms = _pack([6, 0, 5, 2], seed=6)
    cls = torch.randn(4, 1, DIM, device=DEVICE)
    triton_layer = VarlenClassAttention(DIM, heads=H, dim_head=DIM_HEAD, dropout=0.0).to(DEVICE)
    layer = VarlenClassAttention(DIM, heads=H, dim_head=DIM_HEAD, dropout=0.0, varlen_backend=backend).to(DEVICE)
    layer.load_state_dict(triton_layer.state_dict())

    with torch.no_grad():
        out, ref = layer(cls, main, cu, ms), triton_layer(cls, main, cu, ms)

    torch.testing.assert_close(out, ref, atol=2e-5, rtol=2e-5)


@requires_cuda
def test_sdpa_backward_reaches_layer_parameters() -> None:
    lens = [5, 1, 7, 3]
    x, cu, ms = _pack(lens, seed=3)
    layer = VarlenAttention(DIM, heads=H, dim_head=DIM_HEAD, dropout=0.0, varlen_backend="mem_efficient").to(DEVICE)

    out = layer(x, cu, ms)
    assert out.shape == x.shape
    out.square().sum().backward()
    for name, p in layer.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


@requires_cuda
def test_sdpa_cross_attention_pooling_matches_triton() -> None:
    lens = [5, 1, 7, 3]
    x, cu, ms = _pack(lens, seed=4)

    from seesawml.models.embeddings.config import VarlenTokenStream

    stream = VarlenTokenStream(
        tokens=x,
        cu_seqlens=cu,
        max_seqlen=ms,
        modality_ids=torch.zeros(x.shape[0], dtype=torch.long, device=DEVICE),
    )

    pool_t = VarlenAttentionPooling(
        DIM, heads=H, dim_head=DIM_HEAD, num_queries=3, dropout=0.0, varlen_backend="triton"
    ).to(DEVICE)
    pool_s = VarlenAttentionPooling(
        DIM, heads=H, dim_head=DIM_HEAD, num_queries=3, dropout=0.0, varlen_backend="mem_efficient"
    ).to(DEVICE)
    pool_s.load_state_dict(pool_t.state_dict())

    with torch.no_grad():
        out_t = pool_t(stream)
        out_s = pool_s(stream)

    torch.testing.assert_close(out_s, out_t, atol=2e-5, rtol=2e-5)


@requires_cuda
def test_sdpa_varlen_attention_helper_direct() -> None:
    """The raw helper matches a per-sample SDPA loop exactly on fp32."""
    lens = [4, 2, 6]
    t = sum(lens)
    cu = torch.zeros(4, dtype=torch.int32, device=DEVICE)
    cu[1:] = torch.tensor(lens, dtype=torch.int32, device=DEVICE).cumsum(0)
    torch.manual_seed(5)
    q = torch.randn(t, H, DIM_HEAD, device=DEVICE)
    k = torch.randn(t, H, DIM_HEAD, device=DEVICE)
    v = torch.randn(t, H, DIM_HEAD, device=DEVICE)

    out = sdpa_varlen_attention(q, k, v, cu, cu, max(lens), max(lens), DIM_HEAD**-0.5, "mem_efficient")

    ref = torch.zeros_like(out)
    for i in range(3):
        s, e = int(cu[i]), int(cu[i + 1])
        ref[s:e] = torch.nn.functional.scaled_dot_product_attention(
            q[s:e].transpose(0, 1)[None],
            k[s:e].transpose(0, 1)[None],
            v[s:e].transpose(0, 1)[None],
            scale=DIM_HEAD**-0.5,
        )[0].transpose(0, 1)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


def _flash_attn2_or_skip():
    from seesawml.models.attention.attend import _flash_attn_kernel

    try:
        return _flash_attn_kernel()
    except Exception as err:  # noqa: BLE001 - hub unreachable or no matching build
        pytest.skip(f"kernels-community/flash-attn2 unavailable: {err}")


@requires_cuda
def test_kernels_backend_matches_triton_self_attention() -> None:
    _flash_attn2_or_skip()
    lens = [5, 1, 7, 3]
    x, cu, ms = _pack(lens, seed=0, dtype=torch.bfloat16)

    triton_layer = VarlenAttention(
        DIM, heads=H, dim_head=DIM_HEAD, dropout=0.0, qk_norm_type="RMSNorm", varlen_backend="triton"
    ).to(DEVICE)
    fa2_layer = VarlenAttention(
        DIM, heads=H, dim_head=DIM_HEAD, dropout=0.0, qk_norm_type="RMSNorm", varlen_backend="kernels"
    ).to(DEVICE)
    fa2_layer.load_state_dict(triton_layer.state_dict())
    triton_layer = triton_layer.to(torch.bfloat16).eval()
    fa2_layer = fa2_layer.to(torch.bfloat16).eval()

    with torch.no_grad():
        out_t = triton_layer(x, cu, ms)
        out_f = fa2_layer(x, cu, ms)

    torch.testing.assert_close(out_f, out_t, atol=2e-2, rtol=2e-2)


@requires_cuda
def test_kernels_backend_backward_reaches_parameters() -> None:
    _flash_attn2_or_skip()
    lens = [5, 1, 7, 3]
    x, cu, ms = _pack(lens, seed=3, dtype=torch.bfloat16)
    layer = (
        VarlenAttention(DIM, heads=H, dim_head=DIM_HEAD, dropout=0.0, varlen_backend="kernels")
        .to(DEVICE)
        .to(torch.bfloat16)
    )

    out = layer(x, cu, ms)
    out.square().sum().backward()
    for name, p in layer.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


@requires_cuda
def test_kernels_backend_rejects_bias() -> None:
    _flash_attn2_or_skip()
    layer = (
        VarlenAttention(DIM, heads=H, dim_head=DIM_HEAD, dropout=0.0, varlen_backend="kernels")
        .to(DEVICE)
        .to(torch.bfloat16)
    )
    x, cu, ms = _pack([3, 2], dtype=torch.bfloat16)
    bias = random_pair_bias([3, 2], H, dtype=torch.bfloat16, device=DEVICE)
    with pytest.raises(RuntimeError, match="bias"):
        layer(x, cu, ms, bias=bias)


@requires_cuda
def test_kernels_backend_rejects_fp32_loudly() -> None:
    _flash_attn2_or_skip()
    layer = VarlenAttention(DIM, heads=H, dim_head=DIM_HEAD, dropout=0.0, varlen_backend="kernels").to(DEVICE)
    x, cu, ms = _pack([3, 2], dtype=torch.float32)
    with pytest.raises(RuntimeError, match="kernels"):
        layer(x, cu, ms)
