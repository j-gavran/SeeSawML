"""Tests for `seesawml.models.attention.blocks.attend`."""

from __future__ import annotations

import pytest
import torch
from seesawml.models.attention.attend import (
    Attend,
    VarlenAttend,
    build_adjacency_mask,
    scatter_pairwise_bias,
)

HAS_CUDA = torch.cuda.is_available()


class TestBuildAdjacencyMask:
    def test_returns_none_when_both_valid_arrays_absent(self) -> None:
        assert build_adjacency_mask(None, None, Nq=5) is None

    def test_symmetric_self_attention(self) -> None:
        valid = torch.tensor([[True, True, False, False]])
        mask = build_adjacency_mask(valid, valid, Nq=4)
        assert mask is not None
        assert mask.shape == (1, 1, 4, 4)
        # True = masked. Columns 2,3 are invalid -> entire cols masked for all rows.
        assert mask[0, 0, :, 2].all()
        assert mask[0, 0, :, 3].all()
        # Rows 2,3 are invalid queries -> entire rows masked.
        assert mask[0, 0, 2, :].all()
        assert mask[0, 0, 3, :].all()
        # Row 0, cols 0-1 are valid -> not masked.
        assert not mask[0, 0, 0, 0]
        assert not mask[0, 0, 0, 1]

    def test_asymmetric_cross_attention(self) -> None:
        valid_q = torch.tensor([[True, True, True]])  # Nq=3
        valid_k = torch.tensor([[True, False, True, True]])  # Nk=4
        mask = build_adjacency_mask(valid_q, valid_k, Nq=3)
        assert mask is not None
        assert mask.shape == (1, 1, 3, 4)
        assert mask[0, 0, :, 1].all()  # invalid key col masked
        assert not mask[0, 0, :, 0].any()

    def test_valid_k_given_q_none_synthesizes_all_valid_q(self) -> None:
        valid_k = torch.tensor([[True, False, True]])
        mask = build_adjacency_mask(None, valid_k, Nq=2)
        assert mask is not None
        assert mask.shape == (1, 1, 2, 3)
        # Column 1 is invalid -> masked for all Q rows
        assert mask[0, 0, :, 1].all()
        # Valid keys -> not masked
        assert not mask[0, 0, :, 0].any()

    def test_valid_q_given_k_none_defaults_k_to_q(self) -> None:
        valid = torch.tensor([[True, False, True]])
        mask_q_only = build_adjacency_mask(valid, None, Nq=3)
        mask_both = build_adjacency_mask(valid, valid, Nq=3)
        assert mask_q_only is not None
        torch.testing.assert_close(mask_q_only.int(), mask_both.int())  # type: ignore[union-attr]

    def test_batch_dimension_preserved(self) -> None:
        valid = torch.tensor([[True, True, False], [True, False, False]])
        mask = build_adjacency_mask(valid, valid, Nq=3)
        assert mask is not None
        assert mask.shape == (2, 1, 3, 3)


class TestScatterPairwiseBias:
    def test_output_shape_and_zero_fill(self) -> None:
        B, H, K, N = 2, 3, 4, 7
        bias = torch.randn(B, H, K, K)
        idx = torch.tensor([0, 2, 4, 6], dtype=torch.long)
        out = scatter_pairwise_bias(bias, idx, n_total=N)
        assert out.shape == (B, H, N, N)
        # Off-scatter positions (rows/cols not in idx) are zero.
        assert out[:, :, 1, :].abs().sum().item() == 0
        assert out[:, :, :, 1].abs().sum().item() == 0
        assert out[:, :, 3, :].abs().sum().item() == 0

    def test_values_scattered_to_correct_positions(self) -> None:
        B, H, K, N = 1, 1, 3, 5
        bias = torch.arange(K * K, dtype=torch.float32).view(B, H, K, K)
        idx = torch.tensor([0, 2, 4], dtype=torch.long)
        out = scatter_pairwise_bias(bias, idx, n_total=N)
        # bias[0, 0, 0, 0] should end up at out[0, 0, idx[0], idx[0]]
        assert out[0, 0, 0, 0].item() == bias[0, 0, 0, 0].item()
        assert out[0, 0, 2, 4].item() == bias[0, 0, 1, 2].item()
        assert out[0, 0, 4, 4].item() == bias[0, 0, 2, 2].item()

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
    def test_export_branch_matches_training_branch(self, monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype) -> None:
        """The ONNX branch scatters exactly what training scatters.

        Training uses an index-put, the export uses a one-hot matmul because the
        exporter cannot lower a two-index `index_put`. A trained checkpoint and its
        exported graph must produce the same bias, so the two have to agree bit for
        bit, in every dtype the bias can carry.
        """
        B, H, K, N = 2, 3, 4, 9
        bias = torch.randn(B, H, K, K, dtype=dtype)
        idx = torch.tensor([0, 3, 4, 8], dtype=torch.long)  # non-contiguous, so gaps stay zero

        from_training = scatter_pairwise_bias(bias, idx, n_total=N)

        monkeypatch.setattr(torch.onnx, "is_in_onnx_export", lambda: True)
        from_export = scatter_pairwise_bias(bias, idx, n_total=N)

        assert from_export.dtype == from_training.dtype
        torch.testing.assert_close(from_export, from_training, atol=0.0, rtol=0.0)


def _make_qkv(B: int, H: int, Nq: int, Nk: int, Dh: int, device: str = "cpu") -> tuple[torch.Tensor, ...]:
    q = torch.randn(B, H, Nq, Dh, device=device)
    k = torch.randn(B, H, Nk, Dh, device=device)
    v = torch.randn(B, H, Nk, Dh, device=device)
    return q, k, v


class TestAttend:
    def test_output_shape_no_mask(self) -> None:
        B, H, Nq, Nk, Dh = 2, 4, 5, 5, 16
        att = Attend(heads=H, dim_head=Dh, dropout_p=0.0).eval()
        q, k, v = _make_qkv(B, H, Nq, Nk, Dh)
        out = att(q, k, v, scale=Dh**-0.5)
        assert out.shape == (B, H, Nq, Dh)

    def test_fully_masked_query_row_produces_zero(self) -> None:
        B, H, Nq, Nk, Dh = 1, 2, 3, 4, 8
        att = Attend(heads=H, dim_head=Dh, dropout_p=0.0).eval()
        q, k, v = _make_qkv(B, H, Nq, Nk, Dh)
        mask = torch.zeros(B, 1, Nq, Nk, dtype=torch.bool)
        mask[0, 0, 1, :] = True  # Q row 1 is fully masked
        out = att(q, k, v, scale=Dh**-0.5, mask=mask)
        assert out[0, :, 1, :].abs().sum().item() == 0

    def test_mask_changes_output_vs_no_mask(self) -> None:
        B, H, Nq, Nk, Dh = 1, 2, 4, 4, 8
        att = Attend(heads=H, dim_head=Dh, dropout_p=0.0).eval()
        q, k, v = _make_qkv(B, H, Nq, Nk, Dh)
        mask = torch.zeros(B, 1, Nq, Nk, dtype=torch.bool)
        mask[0, 0, :, -1] = True  # mask last key
        out_masked = att(q, k, v, scale=Dh**-0.5, mask=mask)
        out_plain = att(q, k, v, scale=Dh**-0.5)
        assert not torch.allclose(out_masked, out_plain)

    def test_bias_addition_changes_output(self) -> None:
        B, H, Nq, Nk, Dh = 1, 2, 3, 3, 8
        att = Attend(heads=H, dim_head=Dh, dropout_p=0.0).eval()
        q, k, v = _make_qkv(B, H, Nq, Nk, Dh)
        bias = torch.randn(B, H, Nq, Nk)
        out_plain = att(q, k, v, scale=Dh**-0.5)
        out_biased = att(q, k, v, scale=Dh**-0.5, bias=bias)
        assert not torch.allclose(out_plain, out_biased)

    def test_sdp_and_manual_agree_on_plain_inputs(self) -> None:
        torch.manual_seed(0)
        B, H, Nq, Nk, Dh = 1, 2, 4, 4, 16
        q, k, v = _make_qkv(B, H, Nq, Nk, Dh)

        manual = Attend(heads=H, dim_head=Dh, dropout_p=0.0).eval()
        sdp = Attend(
            heads=H,
            dim_head=Dh,
            dropout_p=0.0,
            sdp_backend={"enable_math": True},
        ).eval()
        out_manual = manual(q, k, v, scale=Dh**-0.5)
        out_sdp = sdp(q, k, v, scale=Dh**-0.5)
        torch.testing.assert_close(out_manual, out_sdp, atol=1e-5, rtol=1e-5)

    def test_talking_heads_forward_shape(self) -> None:
        B, H, Nq, Nk, Dh = 1, 4, 3, 3, 8
        att = Attend(heads=H, dim_head=Dh, dropout_p=0.0, talking_heads=True).eval()
        q, k, v = _make_qkv(B, H, Nq, Nk, Dh)
        out = att(q, k, v, scale=Dh**-0.5)
        assert out.shape == (B, H, Nq, Dh)

    def test_talking_heads_with_sdp_backend_raises(self) -> None:
        with pytest.raises(ValueError, match="talking_heads"):
            Attend(heads=2, dim_head=8, talking_heads=True, sdp_backend={"enable_math": True})

    def test_qk_norm_forward(self) -> None:
        att = Attend(heads=2, dim_head=8, dropout_p=0.0, qk_norm_type="RMSNorm").eval()
        q, k, v = _make_qkv(1, 2, 3, 3, 8)
        out = att(q, k, v, scale=8**-0.5)
        assert out.shape == (1, 2, 3, 8)

    def test_invalid_sdp_backend_key_raises(self) -> None:
        with pytest.raises(ValueError, match="invalid key"):
            Attend(heads=2, dim_head=8, sdp_backend={"not_a_real_backend": True})

    def test_invalid_varlen_backend_raises(self) -> None:
        with pytest.raises(ValueError, match="varlen_backend"):
            Attend(heads=2, dim_head=8, varlen_backend="sdpa")

    def test_forward_varlen_matches_forward(self) -> None:
        """The packed path uses the qk-norm weights of the dense path, here through the CPU `math` kernel."""
        torch.manual_seed(0)
        H, Nq, Nk, Dh = 2, 3, 5, 8
        att = Attend(heads=H, dim_head=Dh, dropout_p=0.0, qk_norm_type="RMSNorm", varlen_backend="math").eval()
        q, k, v = _make_qkv(1, H, Nq, Nk, Dh)

        dense_out = att(q, k, v, scale=Dh**-0.5)

        # one sample, `(1, H, N, Dh)` -> packed `(N, H, Dh)`
        q_packed, k_packed, v_packed = q[0].transpose(0, 1), k[0].transpose(0, 1), v[0].transpose(0, 1)
        cu_q = torch.tensor([0, Nq], dtype=torch.int32)
        cu_k = torch.tensor([0, Nk], dtype=torch.int32)
        packed_out = att.forward_varlen(q_packed, k_packed, v_packed, Dh**-0.5, cu_q, cu_k, Nq, Nk)

        torch.testing.assert_close(packed_out, dense_out[0].transpose(0, 1), atol=1e-5, rtol=1e-5)

    def test_forward_varlen_rejects_talking_heads(self) -> None:
        att = Attend(heads=2, dim_head=8, talking_heads=True)
        x = torch.randn(3, 2, 8)
        cu = torch.tensor([0, 3], dtype=torch.int32)
        with pytest.raises(RuntimeError, match="talking_heads"):
            att.forward_varlen(x, x, x, 8**-0.5, cu, cu, 3, 3)

    @pytest.mark.parametrize("sdp_backend", [None, {"enable_math": True}], ids=["manual", "sdp-math"])
    def test_all_masked_row_bias_grad_is_finite(self, sdp_backend: dict[str, bool] | None) -> None:
        """Padded (all-masked) query rows softmax to NaN internally. The
        forward is guarded, but the bias gradient must also stay finite -
        adding the bias after `masked_fill` used to leak the NaN backward
        into the pairwise embedder."""
        torch.manual_seed(0)
        B, H, N, D = 2, 2, 5, 8
        att = Attend(heads=H, dim_head=D, dropout_p=0.0, sdp_backend=sdp_backend)
        q, k, v = _make_qkv(B, H, N, N, D)

        valid = torch.tensor([[True, True, True, False, False], [True] * 5])
        mask = (~valid)[:, None, :, None] | (~valid)[:, None, None, :]  # (B, 1, N, N)
        bias = torch.randn(B, H, N, N, requires_grad=True)

        out = att(q, k, v, scale=D**-0.5, mask=mask, bias=bias)
        assert torch.isfinite(out).all()

        out.square().sum().backward()
        assert bias.grad is not None and torch.isfinite(bias.grad).all()


@pytest.mark.skipif(not HAS_CUDA, reason="varlen path requires the Triton kernel + CUDA")
class TestVarlenAttend:
    def _make_packed(self, T: int, H: int, Dh: int) -> tuple[torch.Tensor, ...]:
        q = torch.randn(T, H, Dh, device="cuda")
        k = torch.randn(T, H, Dh, device="cuda")
        v = torch.randn(T, H, Dh, device="cuda")
        return q, k, v

    def test_forward_self_shape(self) -> None:
        H, Dh = 4, 16
        cu = torch.tensor([0, 3, 8], dtype=torch.int32, device="cuda")
        att = VarlenAttend(heads=H, dim_head=Dh, dropout_p=0.0).to("cuda").eval()
        q, k, v = self._make_packed(8, H, Dh)
        out = att.forward_self(q, k, v, scale=Dh**-0.5, cu_seqlens=cu, max_seqlen=5)
        assert out.shape == (8, H, Dh)

    def test_forward_self_with_bias_shape(self) -> None:
        H, Dh = 4, 16
        cu = torch.tensor([0, 3, 8], dtype=torch.int32, device="cuda")
        bias = torch.randn(2, H, 5, 5, device="cuda")
        att = VarlenAttend(heads=H, dim_head=Dh, dropout_p=0.0).to("cuda").eval()
        q, k, v = self._make_packed(8, H, Dh)
        out = att.forward_self(q, k, v, scale=Dh**-0.5, cu_seqlens=cu, max_seqlen=5, bias=bias)
        assert out.shape == (8, H, Dh)

    def test_forward_cross_shape(self) -> None:
        H, Dh = 4, 16
        cu_q = torch.tensor([0, 2, 5], dtype=torch.int32, device="cuda")
        cu_k = torch.tensor([0, 3, 8], dtype=torch.int32, device="cuda")
        att = VarlenAttend(heads=H, dim_head=Dh, dropout_p=0.0).to("cuda").eval()
        q = torch.randn(5, H, Dh, device="cuda")
        k = torch.randn(8, H, Dh, device="cuda")
        v = torch.randn(8, H, Dh, device="cuda")
        out = att.forward_cross(q, k, v, Dh**-0.5, cu_q, cu_k, 3, 5)
        assert out.shape == (5, H, Dh)

    def test_talking_heads_unsupported(self) -> None:
        with pytest.raises(ValueError, match="talking_heads is not supported"):
            VarlenAttend(heads=2, dim_head=16, talking_heads=True)
