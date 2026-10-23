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
    B, _N, _D = tokens.shape
    lens = valid.sum(dim=1).to(torch.int32)
    cu_seqlens = torch.zeros(B + 1, dtype=torch.int32, device=tokens.device)
    cu_seqlens[1:] = lens.cumsum(0)
    packed = tokens[valid]  # (T, D)
    return packed, cu_seqlens, int(lens.max().item())


def _make_dense_stream(B: int, N: int, D: int, n_valid_per_sample: list[int], n_cls: int = 1) -> DenseTokenStream:
    tokens = torch.randn(B, N, D, device=DEVICE, dtype=DTYPE)
    valid = torch.zeros(B, N, dtype=torch.bool, device=DEVICE)
    for b, n in enumerate(n_valid_per_sample):
        valid[b, :n] = True
        tokens[b, n:] = 0.0  # invalid positions zeroed (not strictly required; helps debugging)

    cls_tokens = torch.randn(B, n_cls, D, device=DEVICE, dtype=DTYPE)
    side = SideTokens(
        tokens=cls_tokens,
        modality_ids=torch.full((B, n_cls), 255, dtype=torch.long, device=DEVICE),
        slices={"cls": (0, n_cls)},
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
    bias: torch.Tensor,  # (B, H, N, N) - dense, aligned with the dense stream
    dense: DenseTokenStream,
) -> torch.Tensor:
    """Convert a dense `(B, H, N, N)` bias into the `(B, H, L_max, L_max)`
    per-sample local-position layout consumed by the varlen kernel."""
    B, H, _N, _ = bias.shape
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
    assert dense_bias.grad is not None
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


def _dense_class_bias_to_varlen_local(bias: torch.Tensor, dense: DenseTokenStream) -> torch.Tensor:
    """Drop the padded keys of a dense `(B, H, n_cls, n_cls + N)` class-attention bias.

    The packed keys of every sample are `[cls | valid main]`, so the CLS columns stay in front.
    """
    B, H, n_cls, _ = bias.shape
    l_max = n_cls + int(dense.valid.sum(dim=1).max().item())
    cls_valid = torch.ones(n_cls, dtype=torch.bool, device=bias.device)

    out = torch.zeros(B, H, n_cls, l_max, device=bias.device, dtype=bias.dtype)
    for b in range(B):
        keep = torch.cat([cls_valid, dense.valid[b]])
        n_keep = int(keep.sum().item())
        out[b, :, :, :n_keep] = bias[b][:, :, keep]
    return out


def _make_class_block(D: int, heads: int, dim_head: int, **kwargs: Any) -> AttentionBlock:
    block = AttentionBlock(
        embedding_dim=D,
        heads=heads,
        dim_head=dim_head,
        mlp_dim=64,
        attn_dropout=0.0,
        ff_dropout=0.0,
        class_attention=True,
        sdp_backend={"enable_math": True},
        **kwargs,
    )
    return block.to(DEVICE).to(DTYPE).eval()


def _class_tokens(stream: DenseTokenStream | VarlenTokenStream) -> torch.Tensor:
    assert stream.side is not None
    return stream.side.tokens


@requires_cuda
@pytest.mark.parametrize("n_cls", [1, 3])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("qk_norm", [None, "RMSNorm"])
@pytest.mark.parametrize("gated", [False, True])
def test_class_attention_parity(n_cls: int, with_bias: bool, qk_norm: str | None, gated: bool) -> None:
    """One class-attention block updates the CLS tokens the same way on the dense and the packed stream."""
    torch.manual_seed(0)
    B, N, D = 4, 6, 64
    heads, dim_head = 4, 16

    dense = _make_dense_stream(B, N, D, [6, 3, 5, 2], n_cls=n_cls)
    block = _make_class_block(D, heads, dim_head, qk_norm_type=qk_norm, gated=gated)

    dense_bias: torch.Tensor | None = None
    varlen_bias: torch.Tensor | None = None
    if with_bias:
        dense_bias = torch.randn(B, heads, n_cls, n_cls + N, device=DEVICE, dtype=DTYPE) * 0.1
        varlen_bias = _dense_class_bias_to_varlen_local(dense_bias, dense)

    with torch.no_grad():
        dense_out = block(dense, bias=dense_bias)
        varlen_out = block(_dense_to_varlen(dense), bias=varlen_bias)

    assert isinstance(varlen_out, VarlenTokenStream)
    torch.testing.assert_close(_class_tokens(varlen_out), _class_tokens(dense_out), atol=5e-5, rtol=5e-5)
    # class attention leaves the main stream as it is
    assert torch.equal(varlen_out.tokens, dense.tokens[dense.valid])


@requires_cuda
@pytest.mark.parametrize(
    "n_valid",
    [[5], [6, 0, 4], [0, 0]],
    ids=["batch-of-one", "an-event-without-particles", "no-event-has-particles"],
)
def test_class_attention_parity_edges(n_valid: list[int]) -> None:
    """The CLS tokens are keys as well, so an event without particles still has something to attend to."""
    torch.manual_seed(0)
    dense = _make_dense_stream(len(n_valid), 6, 32, n_valid, n_cls=2)
    block = _make_class_block(32, 2, 16, qk_norm_type="RMSNorm")

    with torch.no_grad():
        dense_out = block(dense)
        varlen_out = block(_dense_to_varlen(dense))

    torch.testing.assert_close(_class_tokens(varlen_out), _class_tokens(dense_out), atol=5e-5, rtol=5e-5)


@requires_cuda
def test_class_attention_gradient_parity() -> None:
    """Backward through the packed class attention matches the dense one, for the weights and the inputs."""
    torch.manual_seed(0)
    dense = _make_dense_stream(4, 6, 32, [6, 3, 0, 2], n_cls=2)
    assert dense.side is not None
    dense.tokens.requires_grad_(True)
    dense.side.tokens.requires_grad_(True)
    block = _make_class_block(32, 2, 16, qk_norm_type="RMSNorm", gated=True)

    # the packed stream is cut from `dense.tokens`, so both layouts send their gradients to the same leaves
    names = ["main tokens", "cls tokens"]
    leaves = [dense.tokens, dense.side.tokens]
    for name, p in block.named_parameters():
        names.append(name)
        leaves.append(p)

    grads: list[dict[str, torch.Tensor]] = []
    for stream in (dense, _dense_to_varlen(dense)):
        loss = _class_tokens(block(stream)).square().sum()
        grads.append(dict(zip(names, torch.autograd.grad(loss, leaves), strict=True)))

    dense_grads, varlen_grads = grads
    for name, grad in varlen_grads.items():
        torch.testing.assert_close(grad, dense_grads[name], atol=2e-4, rtol=2e-4, msg=lambda m: f"{name}: {m}")  # noqa: B023 - called in this iteration


@requires_cuda
@pytest.mark.parametrize("varlen_backend", ["math", "mem_efficient"])
def test_class_attention_parity_sdpa_backends(varlen_backend: str) -> None:
    """The SDPA varlen kernels reject empty sequences, but with the CLS tokens as keys no sequence is empty."""
    torch.manual_seed(0)
    dense = _make_dense_stream(4, 6, 32, [6, 0, 5, 2])
    block = _make_class_block(32, 2, 16, qk_norm_type="RMSNorm", varlen_backend=varlen_backend)

    with torch.no_grad():
        dense_out = block(dense)
        varlen_out = block(_dense_to_varlen(dense))

    torch.testing.assert_close(_class_tokens(varlen_out), _class_tokens(dense_out), atol=5e-5, rtol=5e-5)
