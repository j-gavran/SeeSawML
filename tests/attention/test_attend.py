"""Tests for `seesawml.models.attention.attend`."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from seesawml.models.attention.attend import Attend, VarlenAttend

from tests.pair_bias import random_pair_bias

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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

    def test_qk_norm_forward(self) -> None:
        att = Attend(heads=2, dim_head=8, dropout_p=0.0, qk_norm_type="RMSNorm").eval()
        q, k, v = _make_qkv(1, 2, 3, 3, 8)
        out = att(q, k, v, scale=8**-0.5)
        assert out.shape == (1, 2, 3, 8)

    def test_invalid_sdp_backend_key_raises(self) -> None:
        with pytest.raises(ValueError, match="invalid key"):
            Attend(heads=2, dim_head=8, sdp_backend={"not_a_real_backend": True})

    def test_talking_heads_mix_the_logits_and_the_weights(self) -> None:
        """Against a sum over the heads for each output head, with two keys of the first event masked."""
        torch.manual_seed(0)
        B, H, Nq, Nk, Dh = 2, 3, 4, 5, 8
        att = Attend(heads=H, dim_head=Dh, dropout_p=0.0, talking_heads=True)
        q, k, v = _make_qkv(B, H, Nq, Nk, Dh)
        mask = torch.zeros(B, 1, 1, Nk, dtype=torch.bool)
        mask[0, ..., 3:] = True

        logits = q @ k.transpose(-2, -1) * Dh**-0.5
        logits = torch.stack([(row.view(H, 1, 1) * logits).sum(dim=1) for row in att.talking_pre.weight], dim=1)
        weights = logits.masked_fill(mask, float("-inf")).softmax(dim=-1)
        weights = torch.stack([(row.view(H, 1, 1) * weights).sum(dim=1) for row in att.talking_post.weight], dim=1)

        torch.testing.assert_close(att(q, k, v, scale=Dh**-0.5, mask=mask), weights @ v)

    def test_talking_heads_on_an_sdpa_kernel_raise(self) -> None:
        with pytest.raises(ValueError, match="No SDPA kernel runs talking_heads"):
            Attend(heads=2, dim_head=8, talking_heads=True, sdp_backend={"enable_math": True})

    @pytest.mark.parametrize(
        "options",
        [{}, {"sdp_backend": {"enable_math": True}}, {"talking_heads": True}],
        ids=["manual", "sdp-math", "talking-heads"],
    )
    def test_all_masked_row_grad_is_finite(self, options: dict[str, Any]) -> None:
        """An event without tokens masks every key, which softmaxes to NaN internally. The
        output is guarded, and the gradients must stay finite as well."""
        torch.manual_seed(0)
        B, H, N, D = 2, 2, 5, 8
        att = Attend(heads=H, dim_head=D, dropout_p=0.0, **options)
        q, k, v = _make_qkv(B, H, N, N, D)
        for t in (q, k, v):
            t.requires_grad_(True)

        valid = torch.tensor([[True, True, True, False, False], [False] * 5])
        out = att(q, k, v, scale=D**-0.5, mask=~valid[:, None, None, :])
        assert torch.isfinite(out).all()

        out.square().sum().backward()
        for t in (q, k, v):
            assert t.grad is not None and torch.isfinite(t.grad).all()


class TestVarlenAttend:
    """On CUDA the default triton kernel, elsewhere the math kernel."""

    @pytest.mark.parametrize("qk_norm_type", [None, "RMSNorm"])
    def test_each_sequence_matches_the_dense_attention(self, qk_norm_type: str | None) -> None:
        """Every query sequence attends to the key sequence of its own sample, one of them without keys."""
        torch.manual_seed(0)
        H, Dh = 4, 16
        cu_q = [0, 2, 5, 6]
        cu_k = [0, 3, 8, 8]
        varlen = VarlenAttend(heads=H, dim_head=Dh, qk_norm_type=qk_norm_type).to(DEVICE).eval()
        dense = Attend(heads=H, dim_head=Dh, dropout_p=0.0, qk_norm_type=qk_norm_type).to(DEVICE).eval()
        dense.load_state_dict(varlen.state_dict())

        q = torch.randn(6, H, Dh, device=DEVICE)
        k = torch.randn(8, H, Dh, device=DEVICE)
        v = torch.randn(8, H, Dh, device=DEVICE)
        cu_seqlens_q = torch.tensor(cu_q, dtype=torch.int32, device=DEVICE)
        cu_seqlens_k = torch.tensor(cu_k, dtype=torch.int32, device=DEVICE)
        out = varlen(q, k, v, Dh**-0.5, cu_seqlens_q, cu_seqlens_k, 3, 5)

        for b in range(3):
            q_b = q[cu_q[b] : cu_q[b + 1]].transpose(0, 1).unsqueeze(0)  # (1, H, Nq, Dh)
            k_b = k[cu_k[b] : cu_k[b + 1]].transpose(0, 1).unsqueeze(0)
            v_b = v[cu_k[b] : cu_k[b + 1]].transpose(0, 1).unsqueeze(0)
            ref = dense(q_b, k_b, v_b, Dh**-0.5)[0].transpose(0, 1)
            torch.testing.assert_close(out[cu_q[b] : cu_q[b + 1]], ref, atol=1e-5, rtol=1e-5)

    def test_bias_changes_output(self) -> None:
        torch.manual_seed(0)
        H, Dh = 4, 16
        cu = torch.tensor([0, 3, 8], dtype=torch.int32, device=DEVICE)
        att = VarlenAttend(heads=H, dim_head=Dh).to(DEVICE).eval()
        q, k, v = torch.randn(3, 8, H, Dh, device=DEVICE)
        bias = random_pair_bias([3, 5], H, device=DEVICE)

        out_plain = att(q, k, v, Dh**-0.5, cu, cu, 5, 5)
        out_biased = att(q, k, v, Dh**-0.5, cu, cu, 5, 5, bias=bias)
        assert out_biased.shape == (8, H, Dh)
        assert not torch.allclose(out_plain, out_biased)
