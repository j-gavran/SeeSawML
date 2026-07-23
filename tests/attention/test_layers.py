"""Tests for `seesawml.models.attention.attention.layers`."""

from __future__ import annotations

import pytest
import torch
from seesawml.models.attention.attend import build_adjacency_mask
from seesawml.models.attention.layers import (
    Attention,
    ClassAttention,
    CrossAttention,
    VarlenAttention,
    VarlenCrossAttention,
    _AttentionBase,
)

HAS_CUDA = torch.cuda.is_available()


class TestAttentionBase:
    def test_has_expected_submodules(self) -> None:
        layer = Attention(dim=16, heads=2, dim_head=8, dropout=0.0)
        assert hasattr(layer, "to_q")
        assert hasattr(layer, "to_kv")
        assert hasattr(layer, "to_out")
        assert hasattr(layer, "attend")
        assert hasattr(layer, "norm")  # pre_norm=True default

    def test_no_prenorm_has_no_norm_attr(self) -> None:
        layer = Attention(dim=16, heads=2, dim_head=8, dropout=0.0, pre_norm=False)
        assert not hasattr(layer, "norm")

    def test_abstract_requires_attend_cls(self) -> None:
        """Instantiating `_AttentionBase` directly fails without `_attend_cls`."""
        with pytest.raises(AttributeError):
            _AttentionBase(dim=16, heads=2, dim_head=8, dropout=0.0)


class TestAttention:
    def test_self_attention_shape(self) -> None:
        layer = Attention(dim=16, heads=2, dim_head=8, dropout=0.0).eval()
        x = torch.randn(2, 5, 16)
        out = layer(x)
        assert out.shape == x.shape

    def test_cross_attention_shape(self) -> None:
        layer = Attention(dim=16, heads=2, dim_head=8, dropout=0.0).eval()
        x = torch.randn(2, 3, 16)
        ctx = torch.randn(2, 7, 16)
        out = layer(x, context=ctx)
        assert out.shape == x.shape

    def test_mask_respected(self) -> None:
        torch.manual_seed(0)
        layer = Attention(dim=16, heads=2, dim_head=8, dropout=0.0).eval()
        x = torch.randn(1, 4, 16)
        valid = torch.tensor([[True, True, False, False]])
        mask = build_adjacency_mask(valid, valid, Nq=4)
        out_masked = layer(x, mask=mask)
        out_plain = layer(x)
        assert not torch.allclose(out_masked, out_plain)

    def test_bias_changes_output(self) -> None:
        torch.manual_seed(0)
        layer = Attention(dim=16, heads=2, dim_head=8, dropout=0.0).eval()
        x = torch.randn(1, 4, 16)
        bias = torch.randn(1, 2, 4, 4)
        torch.testing.assert_close(layer(x), layer(x))  # determinism
        assert not torch.allclose(layer(x), layer(x, bias=bias))

    def test_qk_norm_forward(self) -> None:
        layer = Attention(dim=16, heads=2, dim_head=8, dropout=0.0, qk_norm_type="RMSNorm").eval()
        out = layer(torch.randn(1, 4, 16))
        assert out.shape == (1, 4, 16)


class TestGatedAttention:
    def test_gated_creates_gate_projection(self) -> None:
        gated = Attention(dim=16, heads=2, dim_head=8, dropout=0.0, gated=True)
        plain = Attention(dim=16, heads=2, dim_head=8, dropout=0.0)
        assert hasattr(gated, "to_gate")
        assert not hasattr(plain, "to_gate")

    def test_zero_gate_weights_halve_the_output(self) -> None:
        """With `to_gate` zeroed the gate score is sigmoid(0) = 0.5 everywhere,
        and since `to_out` has no bias the output is exactly half the ungated one."""
        torch.manual_seed(0)
        layer = Attention(dim=16, heads=2, dim_head=8, dropout=0.0, gated=True).eval()
        torch.nn.init.zeros_(layer.to_gate.weight)
        x = torch.randn(2, 5, 16)
        out_gated = layer(x)
        layer.gated = False
        out_plain = layer(x)
        torch.testing.assert_close(out_gated, 0.5 * out_plain)

    def test_gate_changes_output(self) -> None:
        torch.manual_seed(0)
        layer = Attention(dim=16, heads=2, dim_head=8, dropout=0.0, gated=True).eval()
        x = torch.randn(2, 5, 16)
        out_gated = layer(x)
        layer.gated = False
        out_plain = layer(x)
        assert not torch.allclose(out_gated, out_plain)

    def test_gated_class_attention_shape(self) -> None:
        layer = ClassAttention(dim=16, heads=2, dim_head=8, dropout=0.0, gated=True).eval()
        cls = torch.randn(2, 3, 16)
        main = torch.randn(2, 7, 16)
        assert layer(cls, context=main).shape == cls.shape

    def test_gated_cross_attention_shape(self) -> None:
        layer = CrossAttention(dim=16, heads=2, dim_head=8, dropout=0.0, gated=True).eval()
        x = torch.randn(2, 3, 16)
        ctx = torch.randn(2, 7, 16)
        assert layer(x, ctx).shape == x.shape

    @pytest.mark.skipif(not HAS_CUDA, reason="varlen requires CUDA")
    def test_gated_varlen_shape(self) -> None:
        layer = VarlenAttention(dim=32, heads=2, dim_head=16, dropout=0.0, gated=True).to("cuda").eval()
        cu = torch.tensor([0, 3, 8], dtype=torch.int32, device="cuda")
        x = torch.randn(8, 32, device="cuda")
        assert layer(x, cu, 5).shape == (8, 32)


class TestClassAttention:
    def test_output_shape_matches_cls_tokens(self) -> None:
        layer = ClassAttention(dim=16, heads=2, dim_head=8, dropout=0.0).eval()
        cls = torch.randn(2, 1, 16)
        main = torch.randn(2, 5, 16)
        out = layer(cls, context=main)
        assert out.shape == cls.shape

    def test_works_with_n_cls_greater_than_one(self) -> None:
        layer = ClassAttention(dim=16, heads=2, dim_head=8, dropout=0.0).eval()
        cls = torch.randn(2, 3, 16)
        main = torch.randn(2, 7, 16)
        out = layer(cls, context=main)
        assert out.shape == cls.shape

    def test_mask_respected(self) -> None:
        torch.manual_seed(0)
        layer = ClassAttention(dim=16, heads=2, dim_head=8, dropout=0.0).eval()
        cls = torch.randn(1, 1, 16)
        main = torch.randn(1, 4, 16)
        # n_cls=1, Nk = n_cls + N = 5
        cls_valid = torch.ones(1, 1, dtype=torch.bool)
        full_valid_k = torch.cat([cls_valid, torch.tensor([[True, True, False, False]])], dim=1)
        mask = build_adjacency_mask(cls_valid, full_valid_k, Nq=1)
        out_masked = layer(cls, context=main, mask=mask)
        out_plain = layer(cls, context=main)
        assert not torch.allclose(out_masked, out_plain)


class TestCrossAttention:
    def test_has_separate_context_norm(self) -> None:
        layer = CrossAttention(dim=16, heads=2, dim_head=8, dropout=0.0, pre_norm=True)
        assert hasattr(layer, "norm")
        assert hasattr(layer, "context_norm")
        assert layer.norm is not layer.context_norm

    def test_no_prenorm_has_no_context_norm(self) -> None:
        layer = CrossAttention(dim=16, heads=2, dim_head=8, dropout=0.0, pre_norm=False)
        assert not hasattr(layer, "context_norm")

    def test_output_shape_follows_queries(self) -> None:
        layer = CrossAttention(dim=16, heads=2, dim_head=8, dropout=0.0).eval()
        x = torch.randn(2, 3, 16)
        ctx = torch.randn(2, 7, 16)
        out = layer(x, ctx)
        assert out.shape == x.shape

    def test_mask_respected(self) -> None:
        torch.manual_seed(0)
        layer = CrossAttention(dim=16, heads=2, dim_head=8, dropout=0.0).eval()
        x = torch.randn(1, 2, 16)
        ctx = torch.randn(1, 4, 16)
        valid_k = torch.tensor([[True, True, False, False]])
        mask = build_adjacency_mask(None, valid_k, Nq=2)
        out_masked = layer(x, ctx, mask=mask)
        out_plain = layer(x, ctx)
        assert not torch.allclose(out_masked, out_plain)


@pytest.mark.skipif(not HAS_CUDA, reason="varlen requires CUDA")
class TestVarlenAttention:
    def test_output_shape(self) -> None:
        layer = VarlenAttention(dim=32, heads=2, dim_head=16, dropout=0.0).to("cuda").eval()
        cu = torch.tensor([0, 3, 8], dtype=torch.int32, device="cuda")
        x = torch.randn(8, 32, device="cuda")
        out = layer(x, cu, 5)
        assert out.shape == (8, 32)

    def test_output_shape_with_bias(self) -> None:
        layer = VarlenAttention(dim=32, heads=2, dim_head=16, dropout=0.0).to("cuda").eval()
        cu = torch.tensor([0, 3, 8], dtype=torch.int32, device="cuda")
        x = torch.randn(8, 32, device="cuda")
        bias = torch.randn(2, 2, 5, 5, device="cuda")
        out = layer(x, cu, 5, bias=bias)
        assert out.shape == (8, 32)


@pytest.mark.skipif(not HAS_CUDA, reason="varlen requires CUDA")
class TestVarlenCrossAttention:
    def test_has_separate_context_norm(self) -> None:
        layer = VarlenCrossAttention(dim=32, heads=2, dim_head=16, dropout=0.0, pre_norm=True)
        assert hasattr(layer, "context_norm")

    def test_output_shape(self) -> None:
        layer = VarlenCrossAttention(dim=32, heads=2, dim_head=16, dropout=0.0).to("cuda").eval()
        cu_q = torch.tensor([0, 2, 5], dtype=torch.int32, device="cuda")
        cu_k = torch.tensor([0, 3, 8], dtype=torch.int32, device="cuda")
        x = torch.randn(5, 32, device="cuda")
        ctx_tokens = torch.randn(8, 32, device="cuda")
        out = layer(x, ctx_tokens, cu_q, cu_k, 3, 5)
        assert out.shape == (5, 32)
