"""Numerical-parity tests between the dense SDPA path and the varlen path.

Weights are identical (same `_AttentionBase` linear layers), so a model
trained on the varlen flash-bias kernel and deployed via dense SDPA on
ONNX/CPU must produce matching outputs to FP precision on the same input.

These tests skip on machines without CUDA: the Triton kernel is GPU-only.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from seesawml.models.attention.blocks import (
    AttentionBlock,
    AttentionEncoder,
    VarlenAttentionBlock,
    VarlenAttentionEncoder,
)
from seesawml.models.attention.pooling import AttentionPooling, VarlenAttentionPooling
from seesawml.models.embeddings.config import DenseTokenStream, SideTokens, VarlenTokenStream

HAS_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda") if HAS_CUDA else torch.device("cpu")
DTYPE = torch.float32

requires_cuda = pytest.mark.skipif(not HAS_CUDA, reason="the varlen Triton kernel requires CUDA")


def _pack_dense_into_varlen(tokens: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Pack `(B, N, D)` dense + `(B, N)` valid into packed varlen tensors."""
    B, N, D = tokens.shape
    lens = valid.sum(dim=1).to(torch.int32)
    cu_seqlens = torch.zeros(B + 1, dtype=torch.int32, device=tokens.device)
    cu_seqlens[1:] = lens.cumsum(0)
    packed = tokens[valid]  # (T, D)
    return packed, cu_seqlens, int(lens.max().item())


def _make_dense_stream(B: int, N: int, D: int, n_valid_per_sample: list[int]) -> DenseTokenStream:
    tokens = torch.randn(B, N, D, device=DEVICE, dtype=DTYPE)
    valid = torch.zeros(B, N, dtype=torch.bool, device=DEVICE)
    for b, n in enumerate(n_valid_per_sample):
        valid[b, :n] = True
        tokens[b, n:] = 0.0  # invalid positions zeroed (not strictly required; helps debugging)

    cls_tokens = torch.randn(B, 1, D, device=DEVICE, dtype=DTYPE)
    side = SideTokens(
        tokens=cls_tokens,
        modality_ids=torch.full((B, 1), 255, dtype=torch.long, device=DEVICE),
        slices={"cls": (0, 1)},
    )
    modality_ids = torch.full((B, N), 0, dtype=torch.long, device=DEVICE)
    return DenseTokenStream(tokens=tokens, valid=valid, modality_ids=modality_ids, side=side)


def _dense_to_varlen(dense: DenseTokenStream) -> VarlenTokenStream:
    packed, cu, max_seqlen = _pack_dense_into_varlen(dense.tokens, dense.valid)
    mids_packed = dense.modality_ids[dense.valid]
    return VarlenTokenStream(
        tokens=packed,
        cu_seqlens=cu,
        max_seqlen=max_seqlen,
        modality_ids=mids_packed,
        kinematics=None,
        has_kin=None,
        side=dense.side,
    )


def _dense_bias_to_varlen_local(
    bias: torch.Tensor,  # (B, H, N, N) — dense, aligned with the dense stream
    dense: DenseTokenStream,
) -> torch.Tensor:
    """Convert a dense `(B, H, N, N)` bias into the `(B, H, L_max, L_max)`
    per-sample local-position layout consumed by the varlen kernel."""
    B, H, N, _ = bias.shape
    lens = dense.valid.sum(dim=1)
    l_max = int(lens.max().item())

    out = torch.zeros(B, H, l_max, l_max, device=bias.device, dtype=bias.dtype)
    for b in range(B):
        n_b = int(lens[b].item())
        if n_b == 0:
            continue
        idx = dense.valid[b].nonzero(as_tuple=True)[0]  # (n_b,)
        out[b, :, :n_b, :n_b] = bias[b][:, idx][:, :, idx]
    return out


def _copy_block_params(src: torch.nn.Module, dst: torch.nn.Module) -> None:
    """Deep-copy parameters from src into dst (both must share the state_dict layout)."""
    dst.load_state_dict(src.state_dict())


@requires_cuda
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("qk_norm", [None, "RMSNorm"])
@pytest.mark.parametrize("gated", [False, True])
def test_self_attention_parity(with_bias: bool, qk_norm: str | None, gated: bool) -> None:
    """Single VarlenAttentionBlock (self-attention) matches the dense AttentionBlock."""
    torch.manual_seed(0)

    B, N, D = 4, 6, 64
    heads, dim_head = 4, 16
    n_valid = [6, 3, 5, 2]

    dense = _make_dense_stream(B, N, D, n_valid)

    dense_block = (
        AttentionBlock(
            embedding_dim=D,
            heads=heads,
            dim_head=dim_head,
            mlp_dim=64,
            attn_dropout=0.0,
            ff_dropout=0.0,
            qk_norm_type=qk_norm,
            gated=gated,
            sdp_backend={"enable_math": True},
        )
        .to(DEVICE)
        .to(DTYPE)
        .eval()
    )

    varlen_block = (
        VarlenAttentionBlock(
            embedding_dim=D,
            heads=heads,
            dim_head=dim_head,
            mlp_dim=64,
            attn_dropout=0.0,
            ff_dropout=0.0,
            qk_norm_type=qk_norm,
            gated=gated,
        )
        .to(DEVICE)
        .to(DTYPE)
        .eval()
    )

    _copy_block_params(dense_block, varlen_block)

    dense_bias: torch.Tensor | None = None
    if with_bias:
        dense_bias = torch.randn(B, heads, N, N, device=DEVICE, dtype=DTYPE) * 0.1
        # Symmetrize for stability.
        dense_bias = 0.5 * (dense_bias + dense_bias.transpose(-1, -2))

    with torch.no_grad():
        dense_out = dense_block(dense, bias=dense_bias)

    # Build the varlen stream from the dense one and convert the bias.
    varlen = _dense_to_varlen(dense)
    varlen_bias = _dense_bias_to_varlen_local(dense_bias, dense) if dense_bias is not None else None

    with torch.no_grad():
        varlen_out = varlen_block(varlen, bias=varlen_bias)

    # Compare packed outputs by gathering the dense outputs at valid positions.
    dense_valid_tokens = dense_out.tokens[dense.valid]  # (T, D)
    assert varlen_out.tokens.shape == dense_valid_tokens.shape
    torch.testing.assert_close(varlen_out.tokens, dense_valid_tokens, atol=5e-5, rtol=5e-5)


@requires_cuda
def test_self_attention_gradient_parity() -> None:
    """Backward through the varlen block matches the dense block's gradients."""
    torch.manual_seed(0)

    B, N, D = 4, 6, 32
    heads, dim_head = 2, 16
    n_valid = [6, 3, 5, 2]

    dense = _make_dense_stream(B, N, D, n_valid)
    dense_bias = (torch.randn(B, heads, N, N, device=DEVICE, dtype=DTYPE) * 0.1).requires_grad_(True)

    dense_block = (
        AttentionBlock(
            embedding_dim=D,
            heads=heads,
            dim_head=dim_head,
            mlp_dim=32,
            attn_dropout=0.0,
            ff_dropout=0.0,
            sdp_backend={"enable_math": True},
        )
        .to(DEVICE)
        .eval()
    )
    varlen_block = (
        VarlenAttentionBlock(
            embedding_dim=D,
            heads=heads,
            dim_head=dim_head,
            mlp_dim=32,
            attn_dropout=0.0,
            ff_dropout=0.0,
        )
        .to(DEVICE)
        .eval()
    )
    _copy_block_params(dense_block, varlen_block)

    dense_out = dense_block(dense, bias=dense_bias)
    # reduce over valid tokens only - dense attention writes garbage into padding
    dense_loss = dense_out.tokens[dense.valid].square().sum()
    dense_loss.backward()
    dense_grads = {n: p.grad.clone() for n, p in dense_block.named_parameters() if p.grad is not None}
    dense_bias_grad = dense_bias.grad.clone()

    varlen = _dense_to_varlen(dense)
    varlen_bias = _dense_bias_to_varlen_local(dense_bias.detach(), dense).requires_grad_(True)

    varlen_out = varlen_block(varlen, bias=varlen_bias)
    varlen_loss = varlen_out.tokens.square().sum()
    varlen_loss.backward()

    for name, p in varlen_block.named_parameters():
        if p.grad is None:
            continue
        torch.testing.assert_close(p.grad, dense_grads[name], atol=2e-4, rtol=2e-4)

    # bias grads compare in the compacted local layout
    expected_bias_grad = _dense_bias_to_varlen_local(dense_bias_grad, dense)
    torch.testing.assert_close(varlen_bias.grad, expected_bias_grad, atol=2e-4, rtol=2e-4)


@requires_cuda
@pytest.mark.parametrize("per_layer_bias", [False, True])
def test_encoder_stack_parity(per_layer_bias: bool) -> None:
    """Multi-layer encoder on the same tokens produces matching outputs."""
    torch.manual_seed(0)
    B, N, D = 4, 7, 64
    heads, dim_head = 4, 16
    depth = 3
    n_valid = [7, 4, 6, 3]

    dense = _make_dense_stream(B, N, D, n_valid)

    dense_enc = (
        AttentionEncoder(
            embedding_dim=D,
            depth=depth,
            heads=heads,
            dim_head=dim_head,
            mlp_dim=64,
            attn_dropout=0.0,
            ff_dropout=0.0,
            class_attention=False,
            sdp_backend={"enable_math": True},
        )
        .to(DEVICE)
        .to(DTYPE)
        .eval()
    )

    varlen_enc = (
        VarlenAttentionEncoder(
            embedding_dim=D,
            depth=depth,
            heads=heads,
            dim_head=dim_head,
            mlp_dim=64,
            attn_dropout=0.0,
            ff_dropout=0.0,
            class_attention=False,
        )
        .to(DEVICE)
        .to(DTYPE)
        .eval()
    )

    varlen_enc.load_state_dict(dense_enc.state_dict())

    dense_bias: list[torch.Tensor] | None = None
    varlen_bias: list[torch.Tensor] | None = None
    if per_layer_bias:
        dense_bias = [torch.randn(B, heads, N, N, device=DEVICE, dtype=DTYPE) * 0.1 for _ in range(depth)]
        varlen_bias = [_dense_bias_to_varlen_local(b, dense) for b in dense_bias]

    with torch.no_grad():
        dense_out = dense_enc(dense, bias=dense_bias)

    varlen = _dense_to_varlen(dense)
    with torch.no_grad():
        varlen_out = varlen_enc(varlen, bias=varlen_bias)

    dense_valid = dense_out.tokens[dense.valid]
    torch.testing.assert_close(varlen_out.tokens, dense_valid, atol=5e-5, rtol=5e-5)


@requires_cuda
@pytest.mark.parametrize("num_queries", [1, 3])
def test_attention_pooling_parity(num_queries: int) -> None:
    """VarlenAttentionPooling matches dense AttentionPooling on the same weights."""
    torch.manual_seed(0)
    B, N, D = 4, 6, 32
    heads, dim_head = 2, 16
    n_valid = [6, 3, 5, 1]

    dense = _make_dense_stream(B, N, D, n_valid)

    kwargs: dict[str, Any] = dict(
        dim=D,
        heads=heads,
        dim_head=dim_head,
        num_queries=num_queries,
        dropout=0.0,
        pre_norm=True,
    )
    dense_pool = AttentionPooling(sdp_backend={"enable_math": True}, **kwargs).to(DEVICE).eval()
    varlen_pool = VarlenAttentionPooling(**kwargs).to(DEVICE).eval()
    varlen_pool.load_state_dict(dense_pool.state_dict())

    with torch.no_grad():
        dense_out = dense_pool(dense)
        varlen_out = varlen_pool(_dense_to_varlen(dense))

    torch.testing.assert_close(varlen_out, dense_out, atol=5e-5, rtol=5e-5)
