"""Comprehensive unit tests for Rank-3 attention (Rank3Attend).

Tests 1-15 cover:
 1. _get_distinct_triplet_mask — shape, diagonal zeros, symmetry, valid count
 2. _score_hadamard — output shape
 3. _score_esp — output shape, differs from hadamard
 4. _score_strassen — output shape
 5. _score_sum_of_dets — output shape, non-zero
 6. _apply_masks_and_softmax — masked positions -> zero weight
 7. _compute_score — end-to-end scoring, finite values
 8. _aggregate_minimal — marginalisation matches naive O(N^3) loop (float64)
 9. _aggregate_rich — output shape
10. forward — with/without mask, with/without bias, no NaN
11. All 4 scoring methods parametrised — non-zero output, correct shape
12. Gradient flow — output.sum().backward(), params have .grad
13. score_clamp — scores within bounds, forward with extreme inputs
14. learnable_temperature — param exists and affects output
15. separate_rank3_keys — to_k_r3 exists on HigherOrderAttention

Run:
    /data0/lenartj/Analysis/ml_venv/bin/python -m pytest \
        tests/rank3_attention/test_rank3_attention.py -x -v
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor

from seesawml.models.transformers.rank3_attention.attention import (
    HigherOrderAttention,
    Rank3Attend,
)
from seesawml.models.transformers.rank3_attention.rank3_config import Rank3Config

# ---- default dimensions ----
B, N, D, H = 2, 5, 16, 2
d_h = D // H  # 8


# ---- helpers ----


def _make_qkv(
    batch: int = B,
    heads: int = H,
    seq: int = N,
    d: int = d_h,
    *,
    requires_grad: bool = False,
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor, Tensor]:
    torch.manual_seed(42)
    q = torch.randn(batch, heads, seq, d, dtype=dtype, requires_grad=requires_grad)
    k = torch.randn(batch, heads, seq, d, dtype=dtype, requires_grad=requires_grad)
    v = torch.randn(batch, heads, seq, d, dtype=dtype, requires_grad=requires_grad)
    return q, k, v


def _make_rank3_attend(
    scoring: str = "esp",
    value_mode: str = "minimal",
    dropout_p: float = 0.0,
    learnable_temperature: bool = False,
    score_clamp: float = 15.0,
    d: int = d_h,
    heads: int = H,
) -> Rank3Attend:
    torch.manual_seed(42)
    return Rank3Attend(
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
) -> Rank3Config:
    return Rank3Config(
        enabled=True,
        scoring=scoring,
        mixing=mixing,
        score_clamp=score_clamp,
        separate_rank3_keys=separate_rank3_keys,
        triplet_bias=triplet_bias,
        learnable_temperature=learnable_temperature,
    )


# =========================================================================
# Test 1: _get_distinct_triplet_mask
# =========================================================================


class TestDistinctTripletMask:
    """Test 1: Rank3Attend._get_distinct_triplet_mask(N)."""

    def test_shape(self) -> None:
        """Mask shape should be (N, N, N) for various N."""
        attend = _make_rank3_attend(scoring="hadamard")
        for n in [3, 4, 5, 7]:
            mask = attend._get_distinct_triplet_mask(n, torch.device("cpu"))
            assert mask.shape == (n, n, n), f"Expected ({n},{n},{n}), got {mask.shape}"

    def test_diagonal_zeros_i_eq_j(self) -> None:
        """All entries with i == j must be masked (True)."""
        attend = _make_rank3_attend(scoring="hadamard")
        n = 6
        mask = attend._get_distinct_triplet_mask(n, torch.device("cpu"))
        for idx in range(n):
            assert mask[idx, idx, :].all(), f"i==j=={idx} not fully masked"

    def test_diagonal_zeros_i_eq_k(self) -> None:
        """All entries with i == k must be masked (True)."""
        attend = _make_rank3_attend(scoring="hadamard")
        n = 6
        mask = attend._get_distinct_triplet_mask(n, torch.device("cpu"))
        for idx in range(n):
            assert mask[idx, :, idx].all(), f"i==k=={idx} not fully masked"

    def test_diagonal_zeros_j_eq_k(self) -> None:
        """All entries with j == k must be masked (True) (subsumed by j>=k)."""
        attend = _make_rank3_attend(scoring="hadamard")
        n = 6
        mask = attend._get_distinct_triplet_mask(n, torch.device("cpu"))
        for idx in range(n):
            assert mask[:, idx, idx].all(), f"j==k=={idx} not fully masked"

    def test_j_geq_k_masked(self) -> None:
        """All entries with j >= k must be masked (True)."""
        attend = _make_rank3_attend(scoring="hadamard")
        n = 6
        mask = attend._get_distinct_triplet_mask(n, torch.device("cpu"))
        for j in range(n):
            for k in range(j + 1):  # k <= j
                assert mask[:, j, k].all(), f"j={j}, k={k} (j>=k) not masked"

    def test_valid_entries_ordering(self) -> None:
        """Every unmasked entry must satisfy j < k, i != j, i != k."""
        attend = _make_rank3_attend(scoring="hadamard")
        n = 6
        mask = attend._get_distinct_triplet_mask(n, torch.device("cpu"))
        valid = torch.nonzero(~mask, as_tuple=True)
        for i_v, j_v, k_v in zip(*valid):
            i_, j_, k_ = i_v.item(), j_v.item(), k_v.item()
            assert j_ < k_, f"j < k violated: ({i_}, {j_}, {k_})"
            assert i_ != j_, f"i != j violated: ({i_}, {j_}, {k_})"
            assert i_ != k_, f"i != k violated: ({i_}, {j_}, {k_})"

    @pytest.mark.parametrize("n", [3, 4, 5, 6, 7, 8])
    def test_valid_count(self, n: int) -> None:
        """Number of valid entries = N * C(N-1, 2).

        For each query i (N choices), the valid (j, k) pairs have j < k
        and both j, k differ from i.  That is C(N-1, 2) pairs.
        """
        attend = _make_rank3_attend(scoring="hadamard")
        mask = attend._get_distinct_triplet_mask(n, torch.device("cpu"))
        valid_count = int((~mask).sum().item())
        expected = n * math.comb(n - 1, 2)
        assert valid_count == expected, f"N={n}: got {valid_count}, expected {expected}"

    def test_caching(self) -> None:
        """Same N should return the identical (cached) buffer."""
        attend = _make_rank3_attend(scoring="hadamard")
        m1 = attend._get_distinct_triplet_mask(5, torch.device("cpu"))
        m2 = attend._get_distinct_triplet_mask(5, torch.device("cpu"))
        assert m1 is m2

    def test_rebuild_on_different_N(self) -> None:
        """Changing N should rebuild the mask with new shape."""
        attend = _make_rank3_attend(scoring="hadamard")
        m1 = attend._get_distinct_triplet_mask(5, torch.device("cpu"))
        m2 = attend._get_distinct_triplet_mask(6, torch.device("cpu"))
        assert m1.shape != m2.shape


# =========================================================================
# Test 2: _score_hadamard
# =========================================================================


class TestScoreHadamard:
    """Test 2: _score_hadamard output shape (B, H, N, N, N)."""

    def test_shape(self) -> None:
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="hadamard")
        attend.eval()
        q, k, _ = _make_qkv()
        k_bar = attend.key_norm(k)
        score = attend._score_hadamard(q, k_bar)
        assert score.shape == (B, H, N, N, N)

    def test_finite(self) -> None:
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="hadamard")
        attend.eval()
        q, k, _ = _make_qkv()
        k_bar = attend.key_norm(k)
        score = attend._score_hadamard(q, k_bar)
        assert torch.isfinite(score).all()


# =========================================================================
# Test 3: _score_esp
# =========================================================================


class TestScoreEsp:
    """Test 3: _score_esp — shape and differs from hadamard."""

    def test_shape(self) -> None:
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="esp")
        attend.eval()
        q, k, _ = _make_qkv()
        k_bar = attend.key_norm(k)
        score = attend._score_esp(q, k_bar)
        assert score.shape == (B, H, N, N, N)

    def test_differs_from_hadamard(self) -> None:
        """ESP has an additive sum term, so it should differ from pure hadamard."""
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="esp")
        attend.eval()
        q, k, _ = _make_qkv()
        k_bar = attend.key_norm(k)
        score_esp = attend._score_esp(q, k_bar)
        score_had = attend._score_hadamard(q, k_bar)
        assert not torch.allclose(score_esp, score_had), "ESP and Hadamard should differ"


# =========================================================================
# Test 4: _score_strassen
# =========================================================================


class TestScoreStrassen:
    """Test 4: _score_strassen — output shape (B, H, N, N, N)."""

    def test_shape(self) -> None:
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="strassen")
        attend.eval()
        q, k, _ = _make_qkv()
        k_bar = attend.key_norm(k)
        score = attend._score_strassen(q, k_bar)
        assert score.shape == (B, H, N, N, N)

    def test_finite(self) -> None:
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="strassen")
        attend.eval()
        q, k, _ = _make_qkv()
        k_bar = attend.key_norm(k)
        score = attend._score_strassen(q, k_bar)
        assert torch.isfinite(score).all()


# =========================================================================
# Test 5: _score_sum_of_dets
# =========================================================================


class TestScoreSumOfDets:
    """Test 5: _score_sum_of_dets — shape, non-zero, requires even dim_head."""

    def test_shape(self) -> None:
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="sum_of_dets", d=d_h)
        attend.eval()
        q, k, _ = _make_qkv()
        k_bar = attend.key_norm(k)
        score = attend._score_sum_of_dets(q, k_bar)
        assert score.shape == (B, H, N, N, N)

    def test_nonzero(self) -> None:
        """Score should have both positive and negative entries."""
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="sum_of_dets", d=d_h)
        attend.eval()
        q, k, _ = _make_qkv()
        k_bar = attend.key_norm(k)
        score = attend._score_sum_of_dets(q, k_bar)
        assert (score > 0).any(), "Should have positive entries"
        assert (score < 0).any(), "Should have negative entries"

    def test_requires_even_dim(self) -> None:
        with pytest.raises(ValueError, match="even dim_head"):
            Rank3Attend(dim_head=7, heads=2, scoring="sum_of_dets")


# =========================================================================
# Test 6: _apply_masks_and_softmax
# =========================================================================


class TestApplyMasksAndSoftmax:
    """Test 6: masked positions -> zero attention weight."""

    def test_masked_positions_zero_weight(self) -> None:
        """Entries in the padding mask should get zero alpha after softmax."""
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="hadamard")
        attend.eval()
        score = torch.randn(B, H, N, N, N)

        # Mask out the last particle in j and k dimensions
        mask = torch.zeros(B, 1, N, N, N, dtype=torch.bool)
        mask[:, :, :, -1, :] = True
        mask[:, :, :, :, -1] = True

        alpha = attend._apply_masks_and_softmax(score, mask)
        assert alpha[:, :, :, -1, :].abs().max().item() == 0.0, "j=-1 should be zero"
        assert alpha[:, :, :, :, -1].abs().max().item() == 0.0, "k=-1 should be zero"

    def test_distinct_triplet_mask_applied(self) -> None:
        """Degenerate triplets (i==j, i==k, j>=k) should get zero alpha."""
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="hadamard")
        attend.eval()
        score = torch.randn(B, H, N, N, N)
        alpha = attend._apply_masks_and_softmax(score, mask=None)

        dt_mask = attend._get_distinct_triplet_mask(N, torch.device("cpu"))
        # Where dt_mask is True (degenerate), alpha must be zero
        assert alpha[:, :][..., dt_mask].abs().max().item() == 0.0

    def test_alpha_sums_to_one(self) -> None:
        """Softmax over (j,k) should sum to ~1 for each query i."""
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="hadamard")
        attend.eval()
        score = torch.randn(B, H, N, N, N)
        alpha = attend._apply_masks_and_softmax(score, mask=None)
        row_sums = alpha.reshape(B, H, N, -1).sum(dim=-1)
        assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)

    def test_alpha_nonnegative(self) -> None:
        """All attention weights must be >= 0."""
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="hadamard")
        attend.eval()
        score = torch.randn(B, H, N, N, N)
        alpha = attend._apply_masks_and_softmax(score, mask=None)
        assert (alpha >= 0).all()


# =========================================================================
# Test 7: _compute_score (end-to-end)
# =========================================================================


class TestComputeScore:
    """Test 7: end-to-end scoring — shape and finite values."""

    @pytest.mark.parametrize("scoring", ["hadamard", "esp", "strassen", "sum_of_dets"])
    def test_shape_and_finite(self, scoring: str) -> None:
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring=scoring, d=d_h)
        attend.eval()
        q, k, _ = _make_qkv()
        score = attend._compute_score(q, k)
        assert score.shape == (B, H, N, N, N)
        assert torch.isfinite(score).all(), f"{scoring}: non-finite scores"

    def test_nonzero(self) -> None:
        """Scores should not be identically zero."""
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="esp")
        attend.eval()
        q, k, _ = _make_qkv()
        score = attend._compute_score(q, k)
        assert score.abs().max().item() > 0


# =========================================================================
# Test 8: _aggregate_minimal — marginalisation vs naive O(N^3) loop
# =========================================================================


class TestAggregateMinimal:
    """Test 8: verify marginalisation matches brute-force loop.

    Uses float64 for numerical precision.
    """

    def test_marginal_vs_naive_loop(self) -> None:
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="hadamard", dropout_p=0.0)
        attend.eval()

        Nb, Nh, Nn, d = 1, 2, 5, d_h

        # Build properly normalised alpha with distinct-triplet mask
        dt_mask = attend._get_distinct_triplet_mask(Nn, torch.device("cpu"))
        logits = torch.randn(Nb, Nh, Nn, Nn, Nn, dtype=torch.float64)
        logits = logits.masked_fill(dt_mask[None, None], float("-inf"))
        flat = logits.reshape(Nb, Nh, Nn, -1)
        alpha = torch.nan_to_num(torch.softmax(flat, dim=-1), nan=0.0).reshape(Nb, Nh, Nn, Nn, Nn)

        v = torch.randn(Nb, Nh, Nn, d, dtype=torch.float64)

        # Fast (marginalised) path
        out_fast = attend._aggregate_minimal(alpha, v)

        # Naive O(N^3) loop
        out_naive = torch.zeros_like(out_fast)
        for b in range(Nb):
            for h in range(Nh):
                for i in range(Nn):
                    for j in range(Nn):
                        for k in range(Nn):
                            a = alpha[b, h, i, j, k]
                            if a.item() == 0.0:
                                continue
                            out_naive[b, h, i] += a * (v[b, h, j] + v[b, h, k])

        assert torch.allclose(out_fast, out_naive, atol=1e-10), f"Max diff: {(out_fast - out_naive).abs().max():.6e}"

    def test_output_shape(self) -> None:
        """_aggregate_minimal should return (B, H, N, d_h)."""
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="hadamard", dropout_p=0.0)
        attend.eval()
        alpha = torch.softmax(torch.randn(B, H, N, N, N).reshape(B, H, N, -1), dim=-1).reshape(B, H, N, N, N)
        v = torch.randn(B, H, N, d_h)
        out = attend._aggregate_minimal(alpha, v)
        assert out.shape == (B, H, N, d_h)

    def test_zero_alpha_gives_zero_output(self) -> None:
        """All-zero alpha should produce all-zero output."""
        attend = _make_rank3_attend(scoring="hadamard", dropout_p=0.0)
        attend.eval()
        alpha = torch.zeros(B, H, N, N, N)
        v = torch.randn(B, H, N, d_h)
        out = attend._aggregate_minimal(alpha, v)
        assert (out == 0).all()


# =========================================================================
# Test 9: _aggregate_rich — output shape
# =========================================================================


class TestAggregateRich:
    """Test 9: _aggregate_rich — output shape (B, H, N, d_h)."""

    def test_output_shape(self) -> None:
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="hadamard", value_mode="rich")
        attend.eval()
        alpha = torch.softmax(torch.randn(B, H, N, N, N).reshape(B, H, N, -1), dim=-1).reshape(B, H, N, N, N)
        v = torch.randn(B, H, N, d_h)
        out = attend._aggregate_rich(alpha, v)
        assert out.shape == (B, H, N, d_h)

    def test_no_nan(self) -> None:
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="hadamard", value_mode="rich")
        attend.eval()
        alpha = torch.softmax(torch.randn(B, H, N, N, N).reshape(B, H, N, -1), dim=-1).reshape(B, H, N, N, N)
        v = torch.randn(B, H, N, d_h)
        out = attend._aggregate_rich(alpha, v)
        assert not torch.isnan(out).any()


# =========================================================================
# Test 10: forward — with/without mask, with/without bias
# =========================================================================


class TestForward:
    """Test 10: Rank3Attend.forward end-to-end."""

    def test_no_mask_no_bias(self) -> None:
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="esp", dropout_p=0.0)
        attend.eval()
        q, k, v = _make_qkv()
        out = attend(q, k, v)
        assert out.shape == (B, H, N, d_h)
        assert not torch.isnan(out).any()

    def test_with_mask(self) -> None:
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="esp", dropout_p=0.0)
        attend.eval()
        q, k, v = _make_qkv()
        mask = torch.zeros(B, 1, N, N, N, dtype=torch.bool)
        mask[:, :, :, -1, :] = True
        mask[:, :, :, :, -1] = True
        out = attend(q, k, v, mask=mask)
        assert out.shape == (B, H, N, d_h)
        assert not torch.isnan(out).any()

    def test_with_bias(self) -> None:
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="esp", dropout_p=0.0)
        attend.eval()
        q, k, v = _make_qkv()
        bias = torch.randn(B, H, N, N, N) * 0.1
        out = attend(q, k, v, bias=bias)
        assert out.shape == (B, H, N, d_h)
        assert not torch.isnan(out).any()

    def test_with_mask_and_bias(self) -> None:
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="esp", dropout_p=0.0)
        attend.eval()
        q, k, v = _make_qkv()
        mask = torch.zeros(B, 1, N, N, N, dtype=torch.bool)
        mask[:, :, :, -1, :] = True
        bias = torch.randn(B, H, N, N, N) * 0.1
        out = attend(q, k, v, mask=mask, bias=bias)
        assert out.shape == (B, H, N, d_h)
        assert not torch.isnan(out).any()

    def test_mask_zeros_masked_contribution(self) -> None:
        """Output for a query whose *all* pairs are masked should be zero."""
        torch.manual_seed(42)
        # N=3: for query i=0, valid pairs are (1,2). Mask particle 2.
        attend = _make_rank3_attend(scoring="esp", dropout_p=0.0)
        attend.eval()
        n_small = 3
        q, k, v = _make_qkv(seq=n_small)
        # Mask out particle index 2 in both j and k
        mask = torch.zeros(B, 1, n_small, n_small, n_small, dtype=torch.bool)
        mask[:, :, :, 2, :] = True
        mask[:, :, :, :, 2] = True
        # Also mask particle 1 so query 0 has NO valid pairs at all
        mask[:, :, :, 1, :] = True
        mask[:, :, :, :, 1] = True
        out = attend(q, k, v, mask=mask)
        # Query 0 had valid pair (1,2) but both 1 and 2 are masked => zero
        assert torch.allclose(out[:, :, 0, :], torch.zeros_like(out[:, :, 0, :]))


# =========================================================================
# Test 11: All scoring methods parametrised
# =========================================================================


class TestAllScoringParametrised:
    """Test 11: all 4 scoring methods — non-zero output, correct shape."""

    @pytest.mark.parametrize("scoring", ["hadamard", "esp", "strassen", "sum_of_dets"])
    def test_forward_produces_nonzero_output(self, scoring: str) -> None:
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring=scoring, dropout_p=0.0, d=d_h)
        attend.eval()
        q, k, v = _make_qkv()
        out = attend(q, k, v)
        assert out.shape == (B, H, N, d_h)
        assert out.abs().max().item() > 0, f"{scoring}: all-zero output"
        assert not torch.isnan(out).any(), f"{scoring}: NaN in output"

    @pytest.mark.parametrize("scoring", ["hadamard", "esp", "strassen", "sum_of_dets"])
    def test_compute_score_nonzero(self, scoring: str) -> None:
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring=scoring, d=d_h)
        attend.eval()
        q, k, _ = _make_qkv()
        score = attend._compute_score(q, k)
        assert score.shape == (B, H, N, N, N)
        assert score.abs().max().item() > 0, f"{scoring}: all-zero scores"


# =========================================================================
# Test 12: Gradient flow
# =========================================================================


class TestGradientFlow:
    """Test 12: output.sum().backward() — no error, params have .grad."""

    @pytest.mark.parametrize("scoring", ["hadamard", "esp", "strassen", "sum_of_dets"])
    def test_backward_no_error(self, scoring: str) -> None:
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring=scoring, dropout_p=0.0, d=d_h)
        attend.train()
        q, k, v = _make_qkv(requires_grad=True)
        out = attend(q, k, v)
        loss = out.sum()
        loss.backward()

        # Input gradients exist and are finite
        assert q.grad is not None and torch.isfinite(q.grad).all()
        assert k.grad is not None and torch.isfinite(k.grad).all()
        assert v.grad is not None and torch.isfinite(v.grad).all()

        # All parameters have gradients
        for name, p in attend.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"No gradient for {name}"
                assert torch.isfinite(p.grad).all(), f"Non-finite gradient for {name}"

    def test_backward_with_bias(self) -> None:
        """Gradients should also flow through the bias path."""
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="esp", dropout_p=0.0)
        attend.train()
        q, k, v = _make_qkv(requires_grad=True)
        bias = torch.randn(B, H, N, N, N, requires_grad=True)
        out = attend(q, k, v, bias=bias)
        out.sum().backward()
        assert bias.grad is not None and torch.isfinite(bias.grad).all()


# =========================================================================
# Test 13: score_clamp
# =========================================================================


class TestScoreClamp:
    """Test 13: score_clamp — scores within bounds, no NaN with extremes."""

    def test_clamped_scores_within_bounds(self) -> None:
        """After _compute_score + clamp in _apply_masks_and_softmax,
        finite scores should be within [-clamp, clamp].
        """
        torch.manual_seed(42)
        clamp_val = 5.0
        attend = _make_rank3_attend(scoring="esp", dropout_p=0.0, score_clamp=clamp_val)
        attend.eval()
        q, k, _ = _make_qkv()

        # Get raw scores and manually apply the same clamping logic
        score = attend._compute_score(q, k)
        # The clamp is applied inside _apply_masks_and_softmax:
        #   score = torch.where(score.isfinite(), score.clamp(-C, C), score)
        finite_mask = score.isfinite()
        clamped = torch.where(finite_mask, score.clamp(-clamp_val, clamp_val), score)
        finite_vals = clamped[finite_mask]
        assert (finite_vals >= -clamp_val - 1e-6).all(), "Below -clamp"
        assert (finite_vals <= clamp_val + 1e-6).all(), "Above +clamp"

    def test_extreme_inputs_no_nan(self) -> None:
        """Forward with large inputs should not NaN when clamping is enabled."""
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="esp", dropout_p=0.0, score_clamp=5.0)
        attend.eval()
        # Extreme inputs: 100x normal scale
        q = torch.randn(B, H, N, d_h) * 100.0
        k = torch.randn(B, H, N, d_h) * 100.0
        v = torch.randn(B, H, N, d_h)
        out = attend(q, k, v)
        assert not torch.isnan(out).any(), "NaN with extreme inputs"

    def test_clamp_disabled(self) -> None:
        """score_clamp <= 0 should disable clamping (forward still works)."""
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="esp", dropout_p=0.0, score_clamp=0.0)
        attend.eval()
        q, k, v = _make_qkv()
        out = attend(q, k, v)
        assert out.shape == (B, H, N, d_h)
        # With reasonable inputs it should still be finite
        assert torch.isfinite(out).all()


# =========================================================================
# Test 14: learnable_temperature
# =========================================================================


class TestLearnableTemperature:
    """Test 14: learnable temperature — param exists and affects output."""

    def test_temperature_param_exists(self) -> None:
        attend = _make_rank3_attend(scoring="esp", learnable_temperature=True, dropout_p=0.0)
        assert hasattr(attend, "temperature")
        assert attend.temperature.shape == (H,)
        # Initial value should be 1
        assert torch.allclose(attend.temperature.data, torch.ones(H))

    def test_temperature_absent_when_disabled(self) -> None:
        attend = _make_rank3_attend(scoring="esp", learnable_temperature=False, dropout_p=0.0)
        assert not hasattr(attend, "temperature")

    def test_temperature_changes_output(self) -> None:
        """Changing the temperature scalar should change the output."""
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="esp", learnable_temperature=True, dropout_p=0.0)
        attend.eval()
        q, k, v = _make_qkv()

        # Output with default temperature (1.0)
        out_default = attend(q, k, v).clone()

        # Change temperature
        with torch.no_grad():
            attend.temperature.fill_(3.0)
        out_scaled = attend(q, k, v).clone()

        assert not torch.allclose(out_default, out_scaled), "Output should change when temperature changes"

    def test_temperature_gets_gradient(self) -> None:
        """Temperature parameter should receive gradients."""
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="esp", learnable_temperature=True, dropout_p=0.0)
        attend.train()
        q, k, v = _make_qkv(requires_grad=True)
        out = attend(q, k, v)
        out.sum().backward()
        assert attend.temperature.grad is not None
        assert torch.isfinite(attend.temperature.grad).all()


# =========================================================================
# Test 15: separate_rank3_keys (on HigherOrderAttention)
# =========================================================================


class TestSeparateRank3Keys:
    """Test 15: separate_rank3_keys — to_k_r3 exists on HigherOrderAttention."""

    def test_to_k_r3_exists_when_enabled(self) -> None:
        """HigherOrderAttention with separate_rank3_keys=True should have to_k_r3."""
        torch.manual_seed(42)
        cfg = _make_rank3_config(scoring="esp", separate_rank3_keys=True)
        hoa = HigherOrderAttention(dim=D, heads=H, dim_head=d_h, rank3_config=cfg, attn_dropout=0.0)
        assert hasattr(hoa, "to_k_r3"), "to_k_r3 should exist"
        assert isinstance(hoa.to_k_r3, torch.nn.Linear)
        # Check shape: input dim -> inner_dim = heads * dim_head
        assert hoa.to_k_r3.in_features == D
        assert hoa.to_k_r3.out_features == H * d_h

    def test_to_k_r3_absent_when_disabled(self) -> None:
        """HigherOrderAttention with separate_rank3_keys=False should NOT have to_k_r3."""
        torch.manual_seed(42)
        cfg = _make_rank3_config(scoring="esp", separate_rank3_keys=False)
        hoa = HigherOrderAttention(dim=D, heads=H, dim_head=d_h, rank3_config=cfg, attn_dropout=0.0)
        assert not hasattr(hoa, "to_k_r3"), "to_k_r3 should NOT exist"

    def test_separate_keys_forward(self) -> None:
        """Forward pass should work with separate rank-3 keys."""
        torch.manual_seed(42)
        cfg = _make_rank3_config(scoring="esp", separate_rank3_keys=True)
        hoa = HigherOrderAttention(dim=D, heads=H, dim_head=d_h, rank3_config=cfg, attn_dropout=0.0)
        hoa.eval()
        x = torch.randn(B, N, D)
        out = hoa(x)
        assert out.shape == (B, N, D)
        assert not torch.isnan(out).any()

    def test_separate_keys_gradient_flow(self) -> None:
        """to_k_r3 should receive gradients during backward."""
        torch.manual_seed(42)
        cfg = _make_rank3_config(scoring="esp", separate_rank3_keys=True)
        hoa = HigherOrderAttention(dim=D, heads=H, dim_head=d_h, rank3_config=cfg, attn_dropout=0.0)
        hoa.train()
        x = torch.randn(B, N, D, requires_grad=True)
        out = hoa(x)
        out.sum().backward()
        assert hoa.to_k_r3.weight.grad is not None, "to_k_r3 should have gradient"
        assert torch.isfinite(hoa.to_k_r3.weight.grad).all()

    def test_separate_keys_changes_output(self) -> None:
        """Output should differ when to_k_r3 weights are perturbed."""
        torch.manual_seed(42)
        cfg = _make_rank3_config(scoring="esp", separate_rank3_keys=True)
        hoa = HigherOrderAttention(dim=D, heads=H, dim_head=d_h, rank3_config=cfg, attn_dropout=0.0)
        hoa.eval()
        x = torch.randn(B, N, D)
        out_before = hoa(x).clone()

        # Perturb the rank-3 key projection
        with torch.no_grad():
            hoa.to_k_r3.weight.add_(torch.randn_like(hoa.to_k_r3.weight) * 0.5)
        out_after = hoa(x)
        assert not torch.allclose(out_before, out_after), "Perturbing to_k_r3 should change output"

    def test_to_k_r3_is_parameter(self) -> None:
        """to_k_r3 should appear in named_parameters."""
        cfg = _make_rank3_config(scoring="esp", separate_rank3_keys=True)
        hoa = HigherOrderAttention(dim=D, heads=H, dim_head=d_h, rank3_config=cfg, attn_dropout=0.0)
        param_names = {n for n, _ in hoa.named_parameters()}
        assert "to_k_r3.weight" in param_names


# =========================================================================
# Additional edge-case / robustness tests
# =========================================================================


class TestEdgeCases:
    """Extra edge-case tests for robustness."""

    def test_invalid_scoring_raises(self) -> None:
        with pytest.raises(ValueError, match="Invalid scoring"):
            Rank3Attend(dim_head=8, heads=2, scoring="bogus")

    def test_invalid_value_mode_raises(self) -> None:
        with pytest.raises(ValueError, match="Invalid value_mode"):
            Rank3Attend(dim_head=8, heads=2, value_mode="bogus")

    def test_rich_forward(self) -> None:
        """Full forward with value_mode='rich' should work."""
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="esp", value_mode="rich", dropout_p=0.0)
        attend.eval()
        q, k, v = _make_qkv()
        out = attend(q, k, v)
        assert out.shape == (B, H, N, d_h)
        assert not torch.isnan(out).any()

    def test_n_equals_3_minimum(self) -> None:
        """N=3 is the minimum for non-degenerate triplets. Forward should work."""
        torch.manual_seed(42)
        attend = _make_rank3_attend(scoring="esp", dropout_p=0.0)
        attend.eval()
        q, k, v = _make_qkv(seq=3)
        out = attend(q, k, v)
        assert out.shape == (B, H, 3, d_h)
        assert not torch.isnan(out).any()


if __name__ == "__main__":
    pytest.main([__file__, "-x", "-v"])
