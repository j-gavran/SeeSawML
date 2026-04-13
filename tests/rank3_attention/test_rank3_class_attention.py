"""Comprehensive tests for Rank-3 Class Attention modules (tests 16-28).

Tests cover:
- Rank3ClassAttend: pair mask, forward, scoring variants, value modes, mask/bias
- Rank3ClassAttentionBlock: forward shape, gradient flow
- HigherOrderAttention: gated_residual, product_of_experts, rank-2 dispatch, gradients

Run:
    python -m pytest tests/rank3_attention/test_rank3_class_attention.py -x -v
"""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

from seesawml.models.transformers.rank3_attention.attention import (
    HigherOrderAttention,
    Rank3ClassAttend,
    Rank3ClassAttentionBlock,
)
from seesawml.models.transformers.rank3_attention.rank3_config import Rank3Config

# ---- default dimensions ----
B, N, D, H, d_h = 2, 5, 16, 2, 8


# ---- helpers ----


def _make_cls_qkv(
    B: int = B,
    H: int = H,
    N: int = N,
    d: int = d_h,
    *,
    requires_grad: bool = False,
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor, Tensor]:
    """Create q (B,H,1,d), k (B,H,N,d), v (B,H,N,d) for class attention."""
    torch.manual_seed(42)
    q = torch.randn(B, H, 1, d, dtype=dtype, requires_grad=requires_grad)
    k = torch.randn(B, H, N, d, dtype=dtype, requires_grad=requires_grad)
    v = torch.randn(B, H, N, d, dtype=dtype, requires_grad=requires_grad)
    return q, k, v


def _make_rank3_class_attend(
    scoring: str = "esp",
    value_mode: str = "minimal",
    dropout_p: float = 0.0,
    learnable_temperature: bool = False,
    score_clamp: float = 15.0,
    d: int = d_h,
    heads: int = H,
) -> Rank3ClassAttend:
    return Rank3ClassAttend(
        dim_head=d,
        heads=heads,
        scoring=scoring,
        value_mode=value_mode,
        dropout_p=dropout_p,
        learnable_temperature=learnable_temperature,
        score_clamp=score_clamp,
    )


def _make_rank3_config(
    scoring: str = "esp",
    mixing: str = "gated_residual",
    score_clamp: float = 15.0,
    separate_rank3_keys: bool = False,
    triplet_bias: bool = False,
    learnable_temperature: bool = False,
    class_attention: bool = False,
    class_value_mode: str = "minimal",
    value_mode: str = "minimal",
) -> Rank3Config:
    return Rank3Config(
        enabled=True,
        scoring=scoring,
        mixing=mixing,
        score_clamp=score_clamp,
        separate_rank3_keys=separate_rank3_keys,
        triplet_bias=triplet_bias,
        learnable_temperature=learnable_temperature,
        class_attention=class_attention,
        class_value_mode=class_value_mode,
        value_mode=value_mode,
    )


# =========================================================================
# Rank3ClassAttend._get_pair_mask
# =========================================================================


class TestPairMask:
    """Tests for Rank3ClassAttend._get_pair_mask."""

    def test_pair_mask_shape(self) -> None:
        """Mask shape should be (N, N)."""
        torch.manual_seed(42)
        attend = _make_rank3_class_attend(scoring="hadamard")
        for n in [4, 5, 7, 10]:
            mask = attend._get_pair_mask(n, torch.device("cpu"))
            assert mask.shape == (n, n), f"Expected ({n},{n}), got {mask.shape}"

    def test_pair_mask_diagonal_true(self) -> None:
        """Diagonal entries (j == k) must be True (masked)."""
        torch.manual_seed(42)
        attend = _make_rank3_class_attend(scoring="hadamard")
        n = 6
        mask = attend._get_pair_mask(n, torch.device("cpu"))
        for i in range(n):
            assert mask[i, i].item() is True, f"Diagonal at ({i},{i}) should be True"

    def test_pair_mask_upper_lower_triangle(self) -> None:
        """True where j >= k: diagonal + lower triangle True, strict upper False."""
        torch.manual_seed(42)
        attend = _make_rank3_class_attend(scoring="hadamard")
        n = 6
        mask = attend._get_pair_mask(n, torch.device("cpu"))
        for j in range(n):
            for k in range(n):
                expected = j >= k
                assert mask[j, k].item() == expected, f"mask[{j},{k}]={mask[j, k].item()}, expected {expected}"

    def test_pair_mask_valid_count(self) -> None:
        """Number of valid (False) entries should be N*(N-1)/2."""
        torch.manual_seed(42)
        attend = _make_rank3_class_attend(scoring="hadamard")
        for n in [4, 5, 6, 8, 10]:
            mask = attend._get_pair_mask(n, torch.device("cpu"))
            valid_count = (~mask).sum().item()
            expected = n * (n - 1) // 2
            assert valid_count == expected, f"N={n}: got {valid_count}, expected {expected}"

    def test_pair_mask_caching(self) -> None:
        """Mask should be cached and reused for same N."""
        torch.manual_seed(42)
        attend = _make_rank3_class_attend(scoring="hadamard")
        mask1 = attend._get_pair_mask(5, torch.device("cpu"))
        mask2 = attend._get_pair_mask(5, torch.device("cpu"))
        assert mask1 is mask2, "Mask should be cached for same N"

    def test_pair_mask_dtype(self) -> None:
        """Mask dtype should be bool."""
        torch.manual_seed(42)
        attend = _make_rank3_class_attend(scoring="hadamard")
        mask = attend._get_pair_mask(5, torch.device("cpu"))
        assert mask.dtype == torch.bool


# =========================================================================
# Rank3ClassAttend.forward — shape and no NaN
# =========================================================================


class TestRank3ClassAttendForward:
    """Basic forward pass tests for Rank3ClassAttend."""

    def test_forward_shape(self) -> None:
        """Output should be (B, H, 1, d_h)."""
        torch.manual_seed(42)
        attend = _make_rank3_class_attend()
        attend.eval()
        q, k, v = _make_cls_qkv()
        out = attend(q, k, v)
        assert out.shape == (B, H, 1, d_h), f"Expected (B,H,1,d), got {out.shape}"

    def test_forward_no_nan(self) -> None:
        """Output should contain no NaN values."""
        torch.manual_seed(42)
        attend = _make_rank3_class_attend()
        attend.eval()
        q, k, v = _make_cls_qkv()
        out = attend(q, k, v)
        assert not torch.isnan(out).any(), "Output contains NaN"

    def test_forward_no_inf(self) -> None:
        """Output should contain no Inf values."""
        torch.manual_seed(42)
        attend = _make_rank3_class_attend()
        attend.eval()
        q, k, v = _make_cls_qkv()
        out = attend(q, k, v)
        assert not torch.isinf(out).any(), "Output contains Inf"

    def test_forward_different_N(self) -> None:
        """Forward should work for different sequence lengths."""
        torch.manual_seed(42)
        attend = _make_rank3_class_attend()
        attend.eval()
        for n in [3, 5, 8]:
            q, k, v = _make_cls_qkv(N=n)
            out = attend(q, k, v)
            assert out.shape == (B, H, 1, d_h)
            assert not torch.isnan(out).any()

    def test_forward_deterministic_eval(self) -> None:
        """Same inputs should give same outputs in eval mode."""
        torch.manual_seed(42)
        attend = _make_rank3_class_attend()
        attend.eval()
        q, k, v = _make_cls_qkv()
        out1 = attend(q, k, v)
        out2 = attend(q, k, v)
        torch.testing.assert_close(out1, out2)


# =========================================================================
# All 4 scoring methods parametrized
# =========================================================================


class TestRank3ClassAttendScoring:
    """Parametrized tests for all scoring methods in Rank3ClassAttend."""

    @pytest.mark.parametrize("scoring", ["hadamard", "esp", "strassen", "sum_of_dets"])
    def test_scoring_output_shape(self, scoring: str) -> None:
        """Each scoring method should produce output of shape (B, H, 1, d_h)."""
        torch.manual_seed(42)
        # sum_of_dets requires even dim_head
        attend = _make_rank3_class_attend(scoring=scoring, d=d_h)
        attend.eval()
        q, k, v = _make_cls_qkv(d=d_h)
        out = attend(q, k, v)
        assert out.shape == (B, H, 1, d_h), f"scoring={scoring}: got {out.shape}"

    @pytest.mark.parametrize("scoring", ["hadamard", "esp", "strassen", "sum_of_dets"])
    def test_scoring_no_nan(self, scoring: str) -> None:
        """No scoring method should produce NaN."""
        torch.manual_seed(42)
        attend = _make_rank3_class_attend(scoring=scoring, d=d_h)
        attend.eval()
        q, k, v = _make_cls_qkv(d=d_h)
        out = attend(q, k, v)
        assert not torch.isnan(out).any(), f"scoring={scoring}: NaN in output"

    @pytest.mark.parametrize("scoring", ["hadamard", "esp", "strassen", "sum_of_dets"])
    def test_scoring_float64_no_nan(self, scoring: str) -> None:
        """Float64 forward also NaN-free."""
        torch.manual_seed(42)
        attend = _make_rank3_class_attend(scoring=scoring, d=d_h)
        attend.double().eval()
        q, k, v = _make_cls_qkv(d=d_h, dtype=torch.float64)
        out = attend(q, k, v)
        assert not torch.isnan(out).any(), f"scoring={scoring}: NaN in f64 output"
        assert out.shape == (B, H, 1, d_h)

    def test_sum_of_dets_requires_even_dim_head(self) -> None:
        """sum_of_dets should raise ValueError for odd dim_head."""
        torch.manual_seed(42)
        with pytest.raises(ValueError, match="even dim_head"):
            _make_rank3_class_attend(scoring="sum_of_dets", d=7)


# =========================================================================
# _aggregate_rich output shape
# =========================================================================


class TestRank3ClassAttendRichValue:
    """Test value_mode='rich' aggregation."""

    def test_rich_output_shape(self) -> None:
        """With value_mode='rich', output should still be (B, H, 1, d_h)."""
        torch.manual_seed(42)
        attend = _make_rank3_class_attend(value_mode="rich")
        attend.eval()
        q, k, v = _make_cls_qkv()
        out = attend(q, k, v)
        assert out.shape == (B, H, 1, d_h), f"Expected (B,H,1,d), got {out.shape}"

    def test_rich_no_nan(self) -> None:
        """Rich aggregation should not produce NaN."""
        torch.manual_seed(42)
        attend = _make_rank3_class_attend(value_mode="rich")
        attend.eval()
        q, k, v = _make_cls_qkv()
        out = attend(q, k, v)
        assert not torch.isnan(out).any()

    @pytest.mark.parametrize("scoring", ["hadamard", "esp", "strassen", "sum_of_dets"])
    def test_rich_with_all_scoring(self, scoring: str) -> None:
        """Rich value mode should work with all scoring methods."""
        torch.manual_seed(42)
        attend = _make_rank3_class_attend(scoring=scoring, value_mode="rich")
        attend.eval()
        q, k, v = _make_cls_qkv()
        out = attend(q, k, v)
        assert out.shape == (B, H, 1, d_h)
        assert not torch.isnan(out).any()


# =========================================================================
# With/without mask
# =========================================================================


class TestRank3ClassAttendMask:
    """Tests for forward with and without mask."""

    def test_forward_without_mask(self) -> None:
        """Forward should work without mask."""
        torch.manual_seed(42)
        attend = _make_rank3_class_attend()
        attend.eval()
        q, k, v = _make_cls_qkv()
        out = attend(q, k, v, mask=None)
        assert out.shape == (B, H, 1, d_h)
        assert not torch.isnan(out).any()

    def test_forward_with_mask(self) -> None:
        """Forward should work with a mask applied."""
        torch.manual_seed(42)
        attend = _make_rank3_class_attend()
        attend.eval()
        q, k, v = _make_cls_qkv()
        # Mask shape: (B, 1, N, N), True = masked
        mask = torch.zeros(B, 1, N, N, dtype=torch.bool)
        # Mask out last particle pair
        mask[:, :, :, -1] = True
        mask[:, :, -1, :] = True
        out = attend(q, k, v, mask=mask)
        assert out.shape == (B, H, 1, d_h)
        assert not torch.isnan(out).any()

    def test_mask_affects_output(self) -> None:
        """Applying a mask should change the output."""
        torch.manual_seed(42)
        attend = _make_rank3_class_attend()
        attend.eval()
        q, k, v = _make_cls_qkv()

        out_nomask = attend(q, k, v, mask=None)

        mask = torch.zeros(B, 1, N, N, dtype=torch.bool)
        mask[:, :, :, -1] = True
        mask[:, :, -1, :] = True
        out_masked = attend(q, k, v, mask=mask)

        assert not torch.allclose(out_nomask, out_masked, atol=1e-6), "Mask should change output"

    def test_fully_masked_no_nan(self) -> None:
        """A fully masked input should produce zeros, not NaN."""
        torch.manual_seed(42)
        attend = _make_rank3_class_attend()
        attend.eval()
        q, k, v = _make_cls_qkv()
        mask = torch.ones(B, 1, N, N, dtype=torch.bool)
        out = attend(q, k, v, mask=mask)
        assert not torch.isnan(out).any(), "Full mask should not produce NaN"


# =========================================================================
# With/without bias
# =========================================================================


class TestRank3ClassAttendBias:
    """Tests for forward with and without pairwise_bias."""

    def test_forward_without_bias(self) -> None:
        """Forward should work without pairwise_bias."""
        torch.manual_seed(42)
        attend = _make_rank3_class_attend()
        attend.eval()
        q, k, v = _make_cls_qkv()
        out = attend(q, k, v, pairwise_bias=None)
        assert out.shape == (B, H, 1, d_h)
        assert not torch.isnan(out).any()

    def test_forward_with_bias(self) -> None:
        """Forward should work with pairwise_bias."""
        torch.manual_seed(42)
        attend = _make_rank3_class_attend()
        attend.eval()
        q, k, v = _make_cls_qkv()
        bias = torch.randn(B, H, N, N)
        out = attend(q, k, v, pairwise_bias=bias)
        assert out.shape == (B, H, 1, d_h)
        assert not torch.isnan(out).any()

    def test_bias_affects_output(self) -> None:
        """Adding bias should change the output."""
        torch.manual_seed(42)
        attend = _make_rank3_class_attend()
        attend.eval()
        q, k, v = _make_cls_qkv()

        out_nobias = attend(q, k, v, pairwise_bias=None)
        # Use a large bias to ensure visible effect even through clamping
        bias = 5.0 * torch.randn(B, H, N, N)
        out_biased = attend(q, k, v, pairwise_bias=bias)

        assert not torch.allclose(out_nobias, out_biased, atol=1e-6), "Bias should affect output"

    def test_zero_bias_matches_no_bias(self) -> None:
        """Zero bias should match no-bias output exactly."""
        torch.manual_seed(42)
        attend = _make_rank3_class_attend()
        attend.eval()
        q, k, v = _make_cls_qkv()

        out_nobias = attend(q, k, v, pairwise_bias=None)
        bias = torch.zeros(B, H, N, N)
        out_zerobias = attend(q, k, v, pairwise_bias=bias)
        torch.testing.assert_close(out_nobias, out_zerobias)


# =========================================================================
# Rank3ClassAttentionBlock.forward — shape
# =========================================================================


class TestRank3ClassAttentionBlock:
    """Tests for Rank3ClassAttentionBlock.forward."""

    def _make_block(
        self,
        scoring: str = "esp",
        class_value_mode: str = "minimal",
    ) -> Rank3ClassAttentionBlock:
        torch.manual_seed(42)
        cfg = _make_rank3_config(
            scoring=scoring,
            class_attention=True,
            class_value_mode=class_value_mode,
        )
        return Rank3ClassAttentionBlock(
            dim=D,
            heads=H,
            dim_head=d_h,
            mlp_dim=D * 4,
            rank3_config=cfg,
            attn_dropout=0.0,
            ff_dropout=0.0,
        )

    def test_output_shape(self) -> None:
        """Output should be (B, 1, D)."""
        torch.manual_seed(42)
        block = self._make_block()
        block.eval()
        cls_token = torch.randn(B, 1, D)
        particles = torch.randn(B, N, D)
        out = block(cls_token, particles)
        assert out.shape == (B, 1, D), f"Expected (B,1,D)={B, 1, D}, got {out.shape}"

    def test_output_no_nan(self) -> None:
        """Output should be NaN-free."""
        torch.manual_seed(42)
        block = self._make_block()
        block.eval()
        cls_token = torch.randn(B, 1, D)
        particles = torch.randn(B, N, D)
        out = block(cls_token, particles)
        assert not torch.isnan(out).any()

    def test_with_pairwise_bias(self) -> None:
        """Forward should work with pairwise_bias."""
        torch.manual_seed(42)
        block = self._make_block()
        block.eval()
        cls_token = torch.randn(B, 1, D)
        particles = torch.randn(B, N, D)
        pw_bias = torch.randn(B, H, N, N)
        out = block(cls_token, particles, pairwise_bias=pw_bias)
        assert out.shape == (B, 1, D)
        assert not torch.isnan(out).any()

    def test_with_particle_pair_mask(self) -> None:
        """Forward should work with particle_pair_mask."""
        torch.manual_seed(42)
        block = self._make_block()
        block.eval()
        cls_token = torch.randn(B, 1, D)
        particles = torch.randn(B, N, D)
        pair_mask = torch.zeros(B, 1, N, N, dtype=torch.bool)
        pair_mask[:, :, :, -1] = True
        pair_mask[:, :, -1, :] = True
        out = block(cls_token, particles, particle_pair_mask=pair_mask)
        assert out.shape == (B, 1, D)
        assert not torch.isnan(out).any()

    def test_with_all_inputs(self) -> None:
        """Forward should work with mask, pairwise_bias, and pair_mask all provided."""
        torch.manual_seed(42)
        block = self._make_block()
        block.eval()
        cls_token = torch.randn(B, 1, D)
        particles = torch.randn(B, N, D)
        # Standard class attention mask: (B, 1, 1, N+1)
        mask = torch.zeros(B, 1, 1, N + 1, dtype=torch.bool)
        mask[:, :, :, -1] = True
        pw_bias = torch.randn(B, H, N, N)
        pair_mask = torch.zeros(B, 1, N, N, dtype=torch.bool)
        out = block(cls_token, particles, mask=mask, pairwise_bias=pw_bias, particle_pair_mask=pair_mask)
        assert out.shape == (B, 1, D)
        assert not torch.isnan(out).any()

    @pytest.mark.parametrize("scoring", ["hadamard", "esp", "strassen", "sum_of_dets"])
    def test_all_scoring_methods(self, scoring: str) -> None:
        """Block should work with all scoring methods."""
        torch.manual_seed(42)
        block = self._make_block(scoring=scoring)
        block.eval()
        cls_token = torch.randn(B, 1, D)
        particles = torch.randn(B, N, D)
        out = block(cls_token, particles)
        assert out.shape == (B, 1, D)
        assert not torch.isnan(out).any()


# =========================================================================
# Gradient flow through Rank3ClassAttentionBlock
# =========================================================================


class TestRank3ClassAttentionBlockGradient:
    """Gradient flow tests for Rank3ClassAttentionBlock."""

    def test_gradient_flow(self) -> None:
        """All parameters should receive gradients after backward."""
        torch.manual_seed(42)
        cfg = _make_rank3_config(class_attention=True)
        block = Rank3ClassAttentionBlock(
            dim=D,
            heads=H,
            dim_head=d_h,
            mlp_dim=D * 4,
            rank3_config=cfg,
            attn_dropout=0.0,
            ff_dropout=0.0,
        )
        block.train()

        cls_token = torch.randn(B, 1, D, requires_grad=True)
        particles = torch.randn(B, N, D, requires_grad=True)
        pairwise_bias = torch.randn(B, H, N, N, requires_grad=True)
        pair_mask = torch.zeros(B, 1, N, N, dtype=torch.bool)
        pair_mask[:, :, :, -1] = True
        out = block(cls_token, particles, pairwise_bias=pairwise_bias, particle_pair_mask=pair_mask)
        loss = out.sum()
        loss.backward()

        # Check all named parameters have gradients
        no_grad_params = []
        for name, p in block.named_parameters():
            if p.grad is None:
                no_grad_params.append(name)
        assert len(no_grad_params) == 0, f"Parameters without gradients: {no_grad_params}"

        # Check inputs have gradients
        assert cls_token.grad is not None, "cls_token should have gradient"
        assert particles.grad is not None, "particles should have gradient"

    def test_gradient_nonzero(self) -> None:
        """Gradients should be nonzero for at least some parameters."""
        torch.manual_seed(42)
        cfg = _make_rank3_config(class_attention=True)
        block = Rank3ClassAttentionBlock(
            dim=D,
            heads=H,
            dim_head=d_h,
            mlp_dim=D * 4,
            rank3_config=cfg,
            attn_dropout=0.0,
            ff_dropout=0.0,
        )
        block.train()

        cls_token = torch.randn(B, 1, D, requires_grad=True)
        particles = torch.randn(B, N, D, requires_grad=True)
        pairwise_bias = torch.randn(B, H, N, N, requires_grad=True)
        particle_pair_mask = torch.zeros(B, 1, N, N, dtype=torch.bool)
        out = block(cls_token, particles, pairwise_bias=pairwise_bias, particle_pair_mask=particle_pair_mask)
        out.sum().backward()

        nonzero_count = sum(1 for _, p in block.named_parameters() if p.grad is not None and p.grad.abs().max() > 0)
        total = sum(1 for _ in block.parameters())
        assert nonzero_count > 0, "At least some parameters should have nonzero gradients"
        assert nonzero_count == total, f"Only {nonzero_count}/{total} params have nonzero gradients"


# =========================================================================
# HigherOrderAttention with mixing='gated_residual'
# =========================================================================


class TestHigherOrderAttentionGatedResidual:
    """Tests for HigherOrderAttention with gated_residual mixing."""

    def _make_hoa(self, **kwargs) -> HigherOrderAttention:
        torch.manual_seed(42)
        cfg = _make_rank3_config(
            mixing="gated_residual",
            triplet_bias=False,
            score_clamp=15.0,
            separate_rank3_keys=False,
        )
        return HigherOrderAttention(
            dim=D,
            heads=H,
            dim_head=d_h,
            rank3_config=cfg,
            attn_dropout=0.0,
            **kwargs,
        )

    def test_output_shape(self) -> None:
        """Output should be (B, N, D)."""
        torch.manual_seed(42)
        hoa = self._make_hoa()
        hoa.eval()
        x = torch.randn(B, N, D)
        out = hoa(x)
        assert out.shape == (B, N, D), f"Expected (B,N,D), got {out.shape}"

    def test_output_no_nan(self) -> None:
        """Output should be NaN-free."""
        torch.manual_seed(42)
        hoa = self._make_hoa()
        hoa.eval()
        x = torch.randn(B, N, D)
        out = hoa(x)
        assert not torch.isnan(out).any(), "Gated residual output has NaN"

    def test_output_no_inf(self) -> None:
        """Output should be Inf-free."""
        torch.manual_seed(42)
        hoa = self._make_hoa()
        hoa.eval()
        x = torch.randn(B, N, D)
        out = hoa(x)
        assert not torch.isinf(out).any(), "Gated residual output has Inf"

    def test_different_N(self) -> None:
        """Should work for different sequence lengths."""
        torch.manual_seed(42)
        hoa = self._make_hoa()
        hoa.eval()
        for n in [3, 5, 8]:
            x = torch.randn(B, n, D)
            out = hoa(x)
            assert out.shape == (B, n, D)
            assert not torch.isnan(out).any()


# =========================================================================
# HigherOrderAttention with mixing='product_of_experts'
# =========================================================================


class TestHigherOrderAttentionPoE:
    """Tests for HigherOrderAttention with product_of_experts mixing."""

    def _make_hoa_poe(self, **kwargs) -> HigherOrderAttention:
        torch.manual_seed(42)
        cfg = _make_rank3_config(
            mixing="product_of_experts",
            triplet_bias=False,
            score_clamp=15.0,
            separate_rank3_keys=False,
        )
        return HigherOrderAttention(
            dim=D,
            heads=H,
            dim_head=d_h,
            rank3_config=cfg,
            attn_dropout=0.0,
            **kwargs,
        )

    def test_output_shape(self) -> None:
        """Output should be (B, N, D)."""
        torch.manual_seed(42)
        hoa = self._make_hoa_poe()
        hoa.eval()
        x = torch.randn(B, N, D)
        out = hoa(x)
        assert out.shape == (B, N, D), f"Expected (B,N,D), got {out.shape}"

    def test_output_no_nan(self) -> None:
        """Output should be NaN-free."""
        torch.manual_seed(42)
        hoa = self._make_hoa_poe()
        hoa.eval()
        x = torch.randn(B, N, D)
        out = hoa(x)
        assert not torch.isnan(out).any(), "PoE output has NaN"

    def test_output_no_inf(self) -> None:
        """Output should be Inf-free."""
        torch.manual_seed(42)
        hoa = self._make_hoa_poe()
        hoa.eval()
        x = torch.randn(B, N, D)
        out = hoa(x)
        assert not torch.isinf(out).any(), "PoE output has Inf"


# =========================================================================
# _product_of_experts produces valid output
# =========================================================================


class TestProductOfExpertsValidity:
    """Test that PoE produces valid (non-zero, correct shape) output."""

    def test_poe_output_nonzero(self) -> None:
        """PoE output should not be identically zero."""
        torch.manual_seed(42)
        cfg = _make_rank3_config(
            mixing="product_of_experts",
            triplet_bias=False,
            score_clamp=15.0,
            separate_rank3_keys=False,
        )
        hoa = HigherOrderAttention(
            dim=D,
            heads=H,
            dim_head=d_h,
            rank3_config=cfg,
            attn_dropout=0.0,
        )
        hoa.eval()
        x = torch.randn(B, N, D)
        out = hoa(x)
        assert out.abs().max() > 0, "PoE output should not be identically zero"

    def test_poe_output_correct_shape(self) -> None:
        """PoE output shape should be (B, N, D)."""
        torch.manual_seed(42)
        cfg = _make_rank3_config(
            mixing="product_of_experts",
            triplet_bias=False,
            score_clamp=15.0,
            separate_rank3_keys=False,
        )
        hoa = HigherOrderAttention(
            dim=D,
            heads=H,
            dim_head=d_h,
            rank3_config=cfg,
            attn_dropout=0.0,
        )
        hoa.eval()
        x = torch.randn(B, N, D)
        out = hoa(x)
        assert out.shape == (B, N, D)

    def test_poe_differs_from_gated_residual(self) -> None:
        """PoE output should generally differ from gated_residual output."""
        torch.manual_seed(42)
        cfg_poe = _make_rank3_config(
            mixing="product_of_experts",
            triplet_bias=False,
            score_clamp=15.0,
        )
        cfg_gr = _make_rank3_config(
            mixing="gated_residual",
            triplet_bias=False,
            score_clamp=15.0,
        )
        hoa_poe = HigherOrderAttention(
            dim=D,
            heads=H,
            dim_head=d_h,
            rank3_config=cfg_poe,
            attn_dropout=0.0,
        )
        torch.manual_seed(42)
        hoa_gr = HigherOrderAttention(
            dim=D,
            heads=H,
            dim_head=d_h,
            rank3_config=cfg_gr,
            attn_dropout=0.0,
        )
        hoa_poe.eval()
        hoa_gr.eval()
        x = torch.randn(B, N, D)
        out_poe = hoa_poe(x)
        out_gr = hoa_gr(x)
        # They may share initialisation but mixing differs => outputs differ
        # (unless gating kills everything, which is unlikely with these dims)
        assert not torch.allclose(out_poe, out_gr, atol=1e-5), "PoE and gated_residual should produce different outputs"


# =========================================================================
# _dispatch_rank2 — rank-2 only path
# =========================================================================


class TestDispatchRank2:
    """Test that standard rank-2 attention still works within HigherOrderAttention."""

    def test_rank2_only_valid(self) -> None:
        """Forward with no triplet inputs should still produce valid output."""
        torch.manual_seed(42)
        cfg = _make_rank3_config(
            mixing="gated_residual",
            triplet_bias=False,
            score_clamp=15.0,
        )
        hoa = HigherOrderAttention(
            dim=D,
            heads=H,
            dim_head=d_h,
            rank3_config=cfg,
            attn_dropout=0.0,
        )
        hoa.eval()
        x = torch.randn(B, N, D)
        out = hoa(x, mask_2d=None, pairwise_bias=None, triplet_bias=None, triplet_mask=None)
        assert out.shape == (B, N, D)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_rank2_with_mask(self) -> None:
        """Rank-2 path should respect mask_2d."""
        torch.manual_seed(42)
        cfg = _make_rank3_config(
            mixing="gated_residual",
            triplet_bias=False,
            score_clamp=15.0,
        )
        hoa = HigherOrderAttention(
            dim=D,
            heads=H,
            dim_head=d_h,
            rank3_config=cfg,
            attn_dropout=0.0,
        )
        hoa.eval()
        x = torch.randn(B, N, D)
        out_nomask = hoa(x, mask_2d=None)

        mask_2d = torch.zeros(B, 1, N, N, dtype=torch.bool)
        mask_2d[:, :, :, -1] = True
        mask_2d[:, :, -1, :] = True
        out_masked = hoa(x, mask_2d=mask_2d)

        assert out_masked.shape == (B, N, D)
        assert not torch.isnan(out_masked).any()
        # Masking should change the output
        assert not torch.allclose(out_nomask, out_masked, atol=1e-6)

    def test_rank2_with_pairwise_bias(self) -> None:
        """Rank-2 path should use pairwise_bias."""
        torch.manual_seed(42)
        cfg = _make_rank3_config(
            mixing="gated_residual",
            triplet_bias=False,
            score_clamp=15.0,
        )
        hoa = HigherOrderAttention(
            dim=D,
            heads=H,
            dim_head=d_h,
            rank3_config=cfg,
            attn_dropout=0.0,
        )
        hoa.eval()
        x = torch.randn(B, N, D)
        out_nobias = hoa(x, pairwise_bias=None)

        pw_bias = 5.0 * torch.randn(B, H, N, N)
        out_biased = hoa(x, pairwise_bias=pw_bias)
        assert not torch.allclose(out_nobias, out_biased, atol=1e-6)


# =========================================================================
# Gradient flow through combined HigherOrderAttention
# =========================================================================


class TestHigherOrderAttentionGradient:
    """Gradient flow tests for HigherOrderAttention."""

    @pytest.mark.parametrize("mixing", ["gated_residual", "product_of_experts"])
    def test_all_params_have_grad(self, mixing: str) -> None:
        """All parameters should receive gradients."""
        torch.manual_seed(42)
        cfg = _make_rank3_config(
            mixing=mixing,
            triplet_bias=False,
            score_clamp=15.0,
            separate_rank3_keys=False,
        )
        hoa = HigherOrderAttention(
            dim=D,
            heads=H,
            dim_head=d_h,
            rank3_config=cfg,
            attn_dropout=0.0,
        )
        hoa.train()
        x = torch.randn(B, N, D, requires_grad=True)
        out = hoa(x)
        out.sum().backward()

        # lambda_2 is dead when pairwise_bias=None; lambda_3 is dead when triplet_bias=False
        dead_by_design = {"lambda_2", "lambda_3"}
        no_grad = []
        for name, p in hoa.named_parameters():
            if p.grad is None and name not in dead_by_design:
                no_grad.append(name)
        assert len(no_grad) == 0, f"mixing={mixing}: parameters without gradients: {no_grad}"

    @pytest.mark.parametrize("mixing", ["gated_residual", "product_of_experts"])
    def test_input_has_grad(self, mixing: str) -> None:
        """Input tensor should receive gradients."""
        torch.manual_seed(42)
        cfg = _make_rank3_config(
            mixing=mixing,
            triplet_bias=False,
            score_clamp=15.0,
        )
        hoa = HigherOrderAttention(
            dim=D,
            heads=H,
            dim_head=d_h,
            rank3_config=cfg,
            attn_dropout=0.0,
        )
        hoa.train()
        x = torch.randn(B, N, D, requires_grad=True)
        out = hoa(x)
        out.sum().backward()
        assert x.grad is not None, f"mixing={mixing}: input should have gradient"
        assert x.grad.abs().max() > 0, f"mixing={mixing}: input gradient should be nonzero"

    @pytest.mark.parametrize("mixing", ["gated_residual", "product_of_experts"])
    def test_gradients_nonzero(self, mixing: str) -> None:
        """All parameter gradients should be nonzero."""
        torch.manual_seed(42)
        cfg = _make_rank3_config(
            mixing=mixing,
            triplet_bias=False,
            score_clamp=15.0,
            separate_rank3_keys=False,
        )
        hoa = HigherOrderAttention(
            dim=D,
            heads=H,
            dim_head=d_h,
            rank3_config=cfg,
            attn_dropout=0.0,
        )
        hoa.train()
        x = torch.randn(B, N, D, requires_grad=True)
        out = hoa(x)
        out.sum().backward()

        zero_grad = []
        for name, p in hoa.named_parameters():
            if p.grad is not None and p.grad.abs().max() == 0:
                zero_grad.append(name)
        assert len(zero_grad) == 0, f"mixing={mixing}: parameters with zero gradients: {zero_grad}"

    def test_gradient_with_separate_keys(self) -> None:
        """Separate rank-3 keys should also receive gradients."""
        torch.manual_seed(42)
        cfg = _make_rank3_config(
            mixing="gated_residual",
            triplet_bias=False,
            score_clamp=15.0,
            separate_rank3_keys=True,
        )
        hoa = HigherOrderAttention(
            dim=D,
            heads=H,
            dim_head=d_h,
            rank3_config=cfg,
            attn_dropout=0.0,
        )
        hoa.train()
        x = torch.randn(B, N, D, requires_grad=True)
        out = hoa(x)
        out.sum().backward()

        assert hasattr(hoa, "to_k_r3"), "Should have separate key projection"
        assert hoa.to_k_r3.weight.grad is not None, "to_k_r3 should have gradient"
        assert hoa.to_k_r3.weight.grad.abs().max() > 0, "to_k_r3 gradient should be nonzero"
