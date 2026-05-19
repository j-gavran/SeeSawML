"""Tests for `seesawml.models.attention.attention.flex_varlen`.

Builders (`build_seq_index`) work on CPU; kernel-touching tests need CUDA.
"""

from __future__ import annotations

import pytest
import torch
from seesawml.models.attention.flex_varlen import (
    FlexVarlenContext,
    FlexVarlenCrossContext,
    build_seq_index,
)

HAS_CUDA = torch.cuda.is_available()


class TestBuildSeqIndex:
    def test_two_samples(self) -> None:
        cu = torch.tensor([0, 3, 8], dtype=torch.int32)
        seq_id, local_pos, n = build_seq_index(cu, t_total=8)
        assert n == 2
        torch.testing.assert_close(seq_id, torch.tensor([0, 0, 0, 1, 1, 1, 1, 1], dtype=torch.int32))
        torch.testing.assert_close(local_pos, torch.tensor([0, 1, 2, 0, 1, 2, 3, 4], dtype=torch.int32))

    def test_single_sample(self) -> None:
        cu = torch.tensor([0, 4], dtype=torch.int32)
        seq_id, local_pos, n = build_seq_index(cu, t_total=4)
        assert n == 1
        torch.testing.assert_close(seq_id, torch.zeros(4, dtype=torch.int32))
        torch.testing.assert_close(local_pos, torch.arange(4, dtype=torch.int32))

    def test_empty_middle_sample(self) -> None:
        """Sample with zero length should contribute no tokens."""
        cu = torch.tensor([0, 2, 2, 5], dtype=torch.int32)
        seq_id, local_pos, n = build_seq_index(cu, t_total=5)
        assert n == 3
        torch.testing.assert_close(seq_id, torch.tensor([0, 0, 2, 2, 2], dtype=torch.int32))
        torch.testing.assert_close(local_pos, torch.tensor([0, 1, 0, 1, 2], dtype=torch.int32))

    def test_device_preserved(self) -> None:
        cu = torch.tensor([0, 3], dtype=torch.int32)
        seq_id, local_pos, _ = build_seq_index(cu, t_total=3)
        assert seq_id.device == cu.device
        assert local_pos.device == cu.device


@pytest.mark.skipif(not HAS_CUDA, reason="flex_attention requires CUDA")
class TestFlexVarlenSelfContext:
    def test_shape_and_field_population(self) -> None:
        from seesawml.models.attention.flex_varlen import build_flex_varlen_self_context

        cu = torch.tensor([0, 3, 7], dtype=torch.int32, device="cuda")
        ctx = build_flex_varlen_self_context(cu, t_total=7)
        assert isinstance(ctx, FlexVarlenContext)
        assert ctx.n_samples == 2
        assert ctx.t_total == 7
        assert ctx.seq_id.shape == (7,)
        assert ctx.local_pos.shape == (7,)
        assert ctx.block_mask is not None


@pytest.mark.skipif(not HAS_CUDA, reason="flex_attention requires CUDA")
class TestFlexVarlenCrossContext:
    def test_shape_and_field_population(self) -> None:
        from seesawml.models.attention.flex_varlen import build_flex_varlen_cross_context

        cu_q = torch.tensor([0, 2, 5], dtype=torch.int32, device="cuda")
        cu_k = torch.tensor([0, 3, 8], dtype=torch.int32, device="cuda")
        ctx = build_flex_varlen_cross_context(cu_q, cu_k, t_q=5, t_k=8)
        assert isinstance(ctx, FlexVarlenCrossContext)
        assert ctx.n_samples == 2
        assert ctx.t_q == 5
        assert ctx.t_k == 8
        assert ctx.seq_id_q.shape == (5,)
        assert ctx.seq_id_k.shape == (8,)
        assert ctx.block_mask is not None

    def test_mismatched_batch_sizes_raises(self) -> None:
        from seesawml.models.attention.flex_varlen import build_flex_varlen_cross_context

        cu_q = torch.tensor([0, 2, 5], dtype=torch.int32, device="cuda")  # 2 samples
        cu_k = torch.tensor([0, 3, 5, 8], dtype=torch.int32, device="cuda")  # 3 samples
        with pytest.raises(ValueError, match="same number of samples"):
            build_flex_varlen_cross_context(cu_q, cu_k, t_q=5, t_k=8)


@pytest.mark.skipif(not HAS_CUDA, reason="flex_attention requires CUDA")
class TestFlexAttentionFunctions:
    def test_self_output_shape(self) -> None:
        from seesawml.models.attention.flex_varlen import (
            build_flex_varlen_self_context,
            flex_self_attention,
        )

        H, Dh = 4, 16
        cu = torch.tensor([0, 3, 8], dtype=torch.int32, device="cuda")
        ctx = build_flex_varlen_self_context(cu, t_total=8)
        q = torch.randn(8, H, Dh, device="cuda")
        k = torch.randn(8, H, Dh, device="cuda")
        v = torch.randn(8, H, Dh, device="cuda")
        out = flex_self_attention(q, k, v, scale=Dh**-0.5, ctx=ctx)
        assert out.shape == (8, H, Dh)

    def test_cross_output_shape(self) -> None:
        from seesawml.models.attention.flex_varlen import (
            build_flex_varlen_cross_context,
            flex_cross_attention,
        )

        H, Dh = 4, 16
        cu_q = torch.tensor([0, 2, 5], dtype=torch.int32, device="cuda")
        cu_k = torch.tensor([0, 3, 8], dtype=torch.int32, device="cuda")
        ctx = build_flex_varlen_cross_context(cu_q, cu_k, t_q=5, t_k=8)
        q = torch.randn(5, H, Dh, device="cuda")
        k = torch.randn(8, H, Dh, device="cuda")
        v = torch.randn(8, H, Dh, device="cuda")
        out = flex_cross_attention(q, k, v, scale=Dh**-0.5, ctx=ctx)
        assert out.shape == (5, H, Dh)

    def test_self_attention_respects_sample_boundaries(self) -> None:
        """Tokens from one sample must not attend to another sample's tokens."""
        from seesawml.models.attention.flex_varlen import (
            build_flex_varlen_self_context,
            flex_self_attention,
        )

        torch.manual_seed(0)
        H, Dh = 2, 16
        # Two samples, lengths 3 and 4.
        cu = torch.tensor([0, 3, 7], dtype=torch.int32, device="cuda")
        q = torch.randn(7, H, Dh, device="cuda")
        k = torch.randn(7, H, Dh, device="cuda")
        v = torch.randn(7, H, Dh, device="cuda")
        ctx = build_flex_varlen_self_context(cu, t_total=7)
        out = flex_self_attention(q, k, v, scale=Dh**-0.5, ctx=ctx)

        # Permute sample 1's keys/values -> sample 0's output must not change.
        perm = torch.tensor([3, 4, 5, 6], device="cuda")[torch.randperm(4, device="cuda")]
        k2 = k.clone()
        v2 = v.clone()
        k2[3:7] = k[perm]
        v2[3:7] = v[perm]
        out2 = flex_self_attention(q, k2, v2, scale=Dh**-0.5, ctx=ctx)
        torch.testing.assert_close(out[:3], out2[:3], atol=1e-5, rtol=1e-5)
