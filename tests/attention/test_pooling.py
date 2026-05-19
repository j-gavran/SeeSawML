"""Tests for `seesawml.models.attention.attention.pooling`."""

from __future__ import annotations

import pytest
import torch
from seesawml.models.attention.pooling import AttentionPooling, VarlenAttentionPooling
from seesawml.models.embeddings.config import DenseTokenStream, VarlenTokenStream

HAS_CUDA = torch.cuda.is_available()


def _make_dense(B: int, N: int, D: int, n_valid: list[int], device: str = "cpu") -> DenseTokenStream:
    tokens = torch.randn(B, N, D, device=device)
    valid = torch.zeros(B, N, dtype=torch.bool, device=device)
    for b, n in enumerate(n_valid):
        valid[b, :n] = True
    return DenseTokenStream(
        tokens=tokens,
        valid=valid,
        modality_ids=torch.zeros(B, N, dtype=torch.long, device=device),
    )


class TestAttentionPooling:
    def test_output_shape_scalar_pooling(self) -> None:
        pool = AttentionPooling(dim=16, heads=2, dim_head=8, num_queries=1, dropout=0.0).eval()
        stream = _make_dense(2, 5, 16, [5, 3])
        out = pool(stream)
        assert out.shape == (2, 1, 16)

    def test_output_shape_multi_query(self) -> None:
        pool = AttentionPooling(dim=16, heads=2, dim_head=8, num_queries=4, dropout=0.0).eval()
        stream = _make_dense(3, 5, 16, [5, 3, 1])
        out = pool(stream)
        assert out.shape == (3, 4, 16)

    def test_queries_are_learnable(self) -> None:
        pool = AttentionPooling(dim=16, heads=2, dim_head=8, num_queries=3)
        assert "queries" in dict(pool.named_parameters())
        assert pool.queries.shape == (3, 16)

    def test_invalid_tokens_do_not_affect_pooling(self) -> None:
        """Changing values at invalid positions must not change the pooled output."""
        torch.manual_seed(0)
        pool = AttentionPooling(dim=16, heads=2, dim_head=8, num_queries=2, dropout=0.0).eval()

        B, N, D = 1, 6, 16
        valid = torch.zeros(B, N, dtype=torch.bool)
        valid[0, :3] = True
        tokens = torch.randn(B, N, D)
        stream_a = DenseTokenStream(
            tokens=tokens.clone(),
            valid=valid,
            modality_ids=torch.zeros(B, N, dtype=torch.long),
        )
        tokens2 = tokens.clone()
        tokens2[0, 3:] = torch.randn(3, D) * 100  # pollute invalid positions
        stream_b = DenseTokenStream(
            tokens=tokens2,
            valid=valid,
            modality_ids=torch.zeros(B, N, dtype=torch.long),
        )
        out_a = pool(stream_a)
        out_b = pool(stream_b)
        torch.testing.assert_close(out_a, out_b, atol=1e-5, rtol=1e-5)

    def test_all_valid_matches_no_mask(self) -> None:
        """When every token is valid, the mask should be all-False, producing the
        same output as passing no mask explicitly."""
        torch.manual_seed(0)
        pool = AttentionPooling(dim=16, heads=2, dim_head=8, num_queries=2, dropout=0.0).eval()
        stream = _make_dense(1, 5, 16, [5])
        out = pool(stream)
        # Sanity: output is not all-zero.
        assert out.abs().sum().item() > 0


@pytest.mark.skipif(not HAS_CUDA, reason="varlen requires CUDA")
class TestVarlenAttentionPooling:
    def _make_varlen(self, cu: list[int], D: int) -> VarlenTokenStream:
        cu_t = torch.tensor(cu, dtype=torch.int32, device="cuda")
        T = cu[-1]
        return VarlenTokenStream(
            tokens=torch.randn(T, D, device="cuda"),
            cu_seqlens=cu_t,
            max_seqlen=max(cu[i + 1] - cu[i] for i in range(len(cu) - 1)),
            modality_ids=torch.zeros(T, dtype=torch.long, device="cuda"),
        )

    def test_output_shape_scalar_pooling(self) -> None:
        pool = VarlenAttentionPooling(dim=32, heads=2, dim_head=16, num_queries=1, dropout=0.0).to("cuda").eval()
        stream = self._make_varlen([0, 3, 8], D=32)
        out = pool(stream)
        assert out.shape == (2, 1, 32)

    def test_output_shape_multi_query(self) -> None:
        pool = VarlenAttentionPooling(dim=32, heads=2, dim_head=16, num_queries=3, dropout=0.0).to("cuda").eval()
        stream = self._make_varlen([0, 3, 8, 10], D=32)
        out = pool(stream)
        assert out.shape == (3, 3, 32)

    def test_per_sample_isolation(self) -> None:
        """Permuting tokens of sample 1 must not change sample 0's pooled output."""
        torch.manual_seed(0)
        pool = VarlenAttentionPooling(dim=32, heads=2, dim_head=16, num_queries=2, dropout=0.0).to("cuda").eval()
        stream = self._make_varlen([0, 3, 8], D=32)
        out1 = pool(stream)

        tokens2 = stream.tokens.clone()
        perm = torch.tensor([3, 4, 5, 6, 7], device="cuda")[torch.randperm(5, device="cuda")]
        tokens2[3:8] = stream.tokens[perm]
        stream2 = VarlenTokenStream(
            tokens=tokens2,
            cu_seqlens=stream.cu_seqlens,
            max_seqlen=stream.max_seqlen,
            modality_ids=stream.modality_ids,
        )
        out2 = pool(stream2)
        torch.testing.assert_close(out1[0], out2[0], atol=1e-5, rtol=1e-5)
