"""Tests 29-50: Triplet features numerical correctness.

Covers TripletFeaturesCalculator, TripletFeaturesEmbedder,
LinearTripletFeaturesEmbedder, _get_activation, Rank3Config,
validate_rank3_config, and _build_rank3_config.
"""

from __future__ import annotations

import dataclasses
import math

import pytest
import torch
from torch import nn

from seesawml.models.transformers.rank3_attention.kinematic_utils import (
    compute_4momenta,
    compute_pairwise_invariant_mass_sq,
)
from seesawml.models.transformers.rank3_attention.rank3_config import (
    Rank3Config,
    _build_rank3_config,
    validate_rank3_config,
)
from seesawml.models.transformers.rank3_attention.triplet_features import (
    LinearTripletFeaturesEmbedder,
    TripletFeaturesCalculator,
    TripletFeaturesEmbedder,
    _get_activation,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

B, N = 2, 5


def _random_kinematics(
    batch: int = B,
    npart: int = N,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate random but physically reasonable kinematics.

    Returns (pt, eta, phi, energy, mask) all on CPU.
    pt in [5, 200] GeV, eta in [-2.5, 2.5], phi in [-pi, pi].
    Energy derived so that E >= |p| (massive particles).
    mask: last particle in second event is padded.
    """
    torch.manual_seed(42)
    pt = 5.0 + 195.0 * torch.rand(batch, npart, dtype=dtype)
    eta = 5.0 * torch.rand(batch, npart, dtype=dtype) - 2.5
    phi = 2.0 * math.pi * torch.rand(batch, npart, dtype=dtype) - math.pi
    # Derive px, py, pz for energy computation
    px = pt * torch.cos(phi)
    py = pt * torch.sin(phi)
    sinh_eta = (torch.exp(eta) - torch.exp(-eta)) * 0.5
    pz = pt * sinh_eta
    mass = 0.5 + 4.5 * torch.rand(batch, npart, dtype=dtype)  # [0.5, 5] GeV
    energy = torch.sqrt(px**2 + py**2 + pz**2 + mass**2)

    mask = torch.zeros(batch, npart, dtype=torch.bool)
    if npart > 1 and batch > 1:
        mask[1, -1] = True  # pad last particle in second event
    return pt, eta, phi, energy, mask


# ===================================================================
# Test 29: TripletFeaturesCalculator.__init__ — feature_dim
# ===================================================================


class Test29FeatureDim:
    """feature_dim matches len(quantities)."""

    def test_default_all_available(self) -> None:
        torch.manual_seed(42)
        calc = TripletFeaturesCalculator()
        assert calc.feature_dim == len(TripletFeaturesCalculator.AVAILABLE)
        assert calc.feature_dim == 5

    @pytest.mark.parametrize(
        "subset",
        [
            ("ln_m_ijk",),
            ("dalitz_1", "dalitz_2"),
            ("stp", "helicity_angle", "ln_m_ijk"),
        ],
    )
    def test_custom_subset(self, subset: tuple[str, ...]) -> None:
        torch.manual_seed(42)
        calc = TripletFeaturesCalculator(quantities=subset)
        assert calc.feature_dim == len(subset)

    def test_invalid_quantity_raises(self) -> None:
        torch.manual_seed(42)
        with pytest.raises(ValueError, match="Unknown triplet quantity"):
            TripletFeaturesCalculator(quantities=("nonexistent",))


# ===================================================================
# Test 30: forward — output shapes
# ===================================================================


class Test30ForwardShapes:
    """forward(pt,eta,phi,energy,mask) produces correct output shapes."""

    def test_shapes_default(self) -> None:
        torch.manual_seed(42)
        calc = TripletFeaturesCalculator()
        pt, eta, phi, energy, mask = _random_kinematics()
        features, triplet_mask = calc(pt, eta, phi, energy, mask)

        C = calc.feature_dim  # 5
        assert features.shape == (B, N, N, N, C)
        assert triplet_mask.shape == (B, N, N, N)
        assert triplet_mask.dtype == torch.bool

    def test_shapes_custom_subset(self) -> None:
        torch.manual_seed(42)
        calc = TripletFeaturesCalculator(quantities=("stp", "ln_m_ijk"))
        pt, eta, phi, energy, mask = _random_kinematics()
        features, triplet_mask = calc(pt, eta, phi, energy, mask)

        assert features.shape == (B, N, N, N, 2)
        assert triplet_mask.shape == (B, N, N, N)


# ===================================================================
# Test 31: _compute_dalitz — known physics values
# ===================================================================


class Test31DalitzPhysics:
    """Dalitz variables are ratios m^2_ij / m^2_ijk in [0, 1]."""

    def test_known_three_particle_system(self) -> None:
        """Build 3 particles with known 4-momenta, verify Dalitz in [0,1]."""
        torch.manual_seed(42)
        dtype = torch.float64

        # Three particles: p1 along +x, p2 along +y, p3 along -x
        # Each with E=10 GeV, |p|=9 GeV (mass ~ 4.36 GeV)
        p4 = torch.zeros(1, 3, 4, dtype=dtype)
        p4[0, 0] = torch.tensor([10.0, 9.0, 0.0, 0.0], dtype=dtype)  # particle 0
        p4[0, 1] = torch.tensor([10.0, 0.0, 9.0, 0.0], dtype=dtype)  # particle 1
        p4[0, 2] = torch.tensor([10.0, -9.0, 0.0, 0.0], dtype=dtype)  # particle 2

        m2_ij = compute_pairwise_invariant_mass_sq(p4)  # (1, 3, 3)

        # Manually compute m2_ijk for triplet (0,1,2)
        p_sum = p4[0, 0] + p4[0, 1] + p4[0, 2]
        m2_ijk_manual = p_sum[0] ** 2 - p_sum[1] ** 2 - p_sum[2] ** 2 - p_sum[3] ** 2

        # Use the decomposition from the source
        m2_i = p4[..., 0] ** 2 - p4[..., 1] ** 2 - p4[..., 2] ** 2 - p4[..., 3] ** 2
        m2_ijk = (
            m2_ij[:, :, :, None]
            + m2_ij[:, :, None, :]
            + m2_ij[:, None, :, :]
            - m2_i[:, :, None, None]
            - m2_i[:, None, :, None]
            - m2_i[:, None, None, :]
        )

        # Check the (0,1,2) entry matches manual computation
        torch.testing.assert_close(m2_ijk[0, 0, 1, 2], m2_ijk_manual, atol=1e-10, rtol=1e-10)

        dalitz_1, dalitz_2 = TripletFeaturesCalculator._compute_dalitz(m2_ij, m2_ijk)

        # Dalitz variables for the valid triplet (0,1,2)
        d1_val = dalitz_1[0, 0, 1, 2].item()
        d2_val = dalitz_2[0, 0, 1, 2].item()

        # Must be in [0, 1]
        assert 0.0 <= d1_val <= 1.0, f"dalitz_1 = {d1_val} out of [0,1]"
        assert 0.0 <= d2_val <= 1.0, f"dalitz_2 = {d2_val} out of [0,1]"
        # dalitz_1 <= dalitz_2 (sorted: min <= mid)
        assert d1_val <= d2_val + 1e-12, f"dalitz_1 ({d1_val}) > dalitz_2 ({d2_val})"

    def test_dalitz_sum_bounded(self) -> None:
        """For valid physical triplets, sum of all three ratios <= 1 (energy conservation)
        is NOT required in general -- but each ratio individually is clamped to [0,1].
        """
        torch.manual_seed(42)
        dtype = torch.float64
        calc = TripletFeaturesCalculator(quantities=("dalitz_1", "dalitz_2"))
        pt, eta, phi, energy, mask = _random_kinematics(dtype=dtype)

        features, triplet_mask = calc(pt, eta, phi, energy, mask)
        valid = ~triplet_mask  # (B, N, N, N)
        d1 = features[..., 0][valid]
        d2 = features[..., 1][valid]

        assert (d1 >= 0.0).all(), "dalitz_1 has negative values"
        assert (d1 <= 1.0).all(), "dalitz_1 exceeds 1"
        assert (d2 >= 0.0).all(), "dalitz_2 has negative values"
        assert (d2 <= 1.0).all(), "dalitz_2 exceeds 1"
        # min <= mid ordering
        assert (d1 <= d2 + 1e-6).all(), "dalitz_1 > dalitz_2 in some entries"


# ===================================================================
# Test 32: _compute_stp — antisymmetry under j <-> k swap
# ===================================================================


class Test32STPAntisymmetry:
    """STP is antisymmetric under j <-> k swap."""

    def test_jk_swap_sign_flip(self) -> None:
        torch.manual_seed(42)
        dtype = torch.float64

        # 4 particles with non-degenerate momenta
        p4 = torch.zeros(1, 4, 4, dtype=dtype)
        p4[0, 0] = torch.tensor([10.0, 3.0, 4.0, 0.0], dtype=dtype)
        p4[0, 1] = torch.tensor([15.0, -2.0, 5.0, 1.0], dtype=dtype)
        p4[0, 2] = torch.tensor([12.0, 1.0, -3.0, 2.0], dtype=dtype)
        p4[0, 3] = torch.tensor([8.0, 2.0, 1.0, -1.0], dtype=dtype)

        stp = TripletFeaturesCalculator._compute_stp(p4)  # (1, 4, 4, 4)

        # For triplet (i=0, j=1, k=2): STP[0,0,1,2]
        # For triplet (i=0, j=2, k=1): STP[0,0,2,1]
        # These should have opposite sign (after signed_log1p, sign is preserved)
        val_jk = stp[0, 0, 1, 2].item()
        val_kj = stp[0, 0, 2, 1].item()

        assert val_jk != 0.0, "STP should be non-zero for non-degenerate momenta"
        # signed_log1p preserves sign, so the values should be negatives of each other
        torch.testing.assert_close(
            stp[0, 0, 1, 2],
            -stp[0, 0, 2, 1],
            atol=1e-10,
            rtol=1e-10,
        )

    def test_full_antisymmetry_jk(self) -> None:
        """Check antisymmetry across all j,k pairs."""
        torch.manual_seed(42)
        dtype = torch.float64
        pt, eta, phi, energy, _ = _random_kinematics(batch=1, npart=4, dtype=dtype)
        p4 = compute_4momenta(pt, eta, phi, energy)
        stp = TripletFeaturesCalculator._compute_stp(p4)

        # stp[:, i, j, k] = -stp[:, i, k, j] for all i, j, k
        for i in range(4):
            for j in range(4):
                for k in range(4):
                    if i != j and i != k and j != k:
                        torch.testing.assert_close(
                            stp[0, i, j, k],
                            -stp[0, i, k, j],
                            atol=1e-10,
                            rtol=1e-10,
                            msg=f"Antisymmetry broken at (i={i},j={j},k={k})",
                        )


# ===================================================================
# Test 33: _compute_stp — linearly dependent (E, px, py) gives STP=0
# ===================================================================


class Test33STPLinearlyDependent:
    """When (E, px, py) vectors of 3 particles are linearly dependent, STP=0."""

    def test_linearly_dependent_epxpy(self) -> None:
        torch.manual_seed(42)
        dtype = torch.float64

        # Construct 3 particles where particle 2's (E,px,py) = a*p0 + b*p1
        # This makes the 3x3 determinant zero regardless of pz
        p4 = torch.zeros(1, 3, 4, dtype=dtype)
        # particle 0: (E=10, px=3, py=4, pz=5)
        p4[0, 0] = torch.tensor([10.0, 3.0, 4.0, 5.0], dtype=dtype)
        # particle 1: (E=8, px=-1, py=6, pz=-2)
        p4[0, 1] = torch.tensor([8.0, -1.0, 6.0, -2.0], dtype=dtype)
        # particle 2: (E,px,py) = 2*p0 + (-1)*p1 = (12, 7, 2), pz = anything
        p4[0, 2] = torch.tensor([12.0, 7.0, 2.0, 99.0], dtype=dtype)

        stp = TripletFeaturesCalculator._compute_stp(p4)

        # The raw determinant should be zero, so signed_log1p(0) = 0
        val = stp[0, 0, 1, 2].item()
        assert abs(val) < 1e-8, f"STP should be ~0 for linearly dependent (E,px,py), got {val}"


# ===================================================================
# Test 34: _compute_helicity_angle — back-to-back in rest frame
# ===================================================================


class Test34HelicityBackToBack:
    """Back-to-back pair in rest frame gives |cos theta_h| ~ 1."""

    def test_back_to_back_pair(self) -> None:
        torch.manual_seed(42)
        dtype = torch.float64

        # Create 3 particles: j and k are back-to-back in their rest frame
        # j: moving along +x, k: moving along -x, same mass
        # In the (j,k) rest frame, they are exactly back-to-back
        p4 = torch.zeros(1, 3, 4, dtype=dtype)

        # particle i (spectator): at rest with some mass
        p4[0, 0] = torch.tensor([5.0, 0.0, 0.0, 0.0], dtype=dtype)

        # particle j: moving along +x
        E_j, px_j = 10.0, 8.0  # mass ~ sqrt(100-64) ~ 6
        p4[0, 1] = torch.tensor([E_j, px_j, 0.0, 0.0], dtype=dtype)

        # particle k: moving along -x (same energy so rest frame is lab frame)
        E_k, px_k = 10.0, -8.0
        p4[0, 2] = torch.tensor([E_k, px_k, 0.0, 0.0], dtype=dtype)

        cos_h = TripletFeaturesCalculator._compute_helicity_angle(p4, eps=1e-12)

        # For triplet (i=0, j=1, k=2): P_jk rest frame = lab frame (since p_j + p_k has zero spatial momentum)
        # In this frame, p'_j is along +x and p'_i = (5, 0, 0, 0) has zero spatial momentum
        # So the angle is undefined (|p'_i| = 0) -- the spectator is at rest
        # Let's use a moving spectator instead
        p4[0, 0] = torch.tensor([10.0, 3.0, 4.0, 0.0], dtype=dtype)

        cos_h = TripletFeaturesCalculator._compute_helicity_angle(p4, eps=1e-12)
        val = cos_h[0, 0, 1, 2].item()

        # The spectator only moves in x-y plane, j moves along +x in rest frame
        # cos_theta_h = p'_j . p'_i / (|p'_j| |p'_i|) should be well-defined
        assert abs(val) <= 1.0 + 1e-10, f"|cos_theta_h| = {abs(val)} > 1"
        assert torch.isfinite(cos_h[0, 0, 1, 2]), "cos_theta_h is not finite"

    def test_high_boost_back_to_back(self) -> None:
        """Highly boosted back-to-back pair: in rest frame j and k are
        back-to-back, the spectator direction determines cos_theta_h.
        """
        torch.manual_seed(42)
        dtype = torch.float64

        # j and k are back-to-back in their rest frame.
        # Construct: in the rest frame of (j,k), j goes along +z, k along -z.
        # Then boost the whole system along x.
        # In the rest frame, spectator i also along +z -> cos_theta_h = +1
        m_j = 1.0
        p_star = 5.0  # momentum in rest frame

        E_star_j = math.sqrt(p_star**2 + m_j**2)
        E_star_k = math.sqrt(p_star**2 + m_j**2)  # same mass

        # In the (j,k) rest frame:
        # j: (E*, 0, 0, +p*), k: (E*, 0, 0, -p*)
        # spectator i along +z: (E_i, 0, 0, p_i_z)

        # Now boost everything along x with beta=0.5
        beta = 0.5
        gamma = 1.0 / math.sqrt(1.0 - beta**2)

        # Boost j: px'=gamma*(px+beta*E), E'=gamma*(E+beta*px), py,pz unchanged
        # j in rest frame: (E_star_j, 0, 0, p_star)
        E_j_lab = gamma * (E_star_j + beta * 0.0)
        px_j_lab = gamma * (0.0 + beta * E_star_j)
        py_j_lab = 0.0
        pz_j_lab = p_star

        # k in rest frame: (E_star_k, 0, 0, -p_star)
        E_k_lab = gamma * (E_star_k + beta * 0.0)
        px_k_lab = gamma * (0.0 + beta * E_star_k)
        py_k_lab = 0.0
        pz_k_lab = -p_star

        # spectator in rest frame: (3, 0, 0, 2)
        E_i_rf, px_i_rf, py_i_rf, pz_i_rf = 3.0, 0.0, 0.0, 2.0
        E_i_lab = gamma * (E_i_rf + beta * px_i_rf)
        px_i_lab = gamma * (px_i_rf + beta * E_i_rf)
        py_i_lab = py_i_rf
        pz_i_lab = pz_i_rf

        p4 = torch.zeros(1, 3, 4, dtype=dtype)
        p4[0, 0] = torch.tensor([E_i_lab, px_i_lab, py_i_lab, pz_i_lab], dtype=dtype)
        p4[0, 1] = torch.tensor([E_j_lab, px_j_lab, py_j_lab, pz_j_lab], dtype=dtype)
        p4[0, 2] = torch.tensor([E_k_lab, px_k_lab, py_k_lab, pz_k_lab], dtype=dtype)

        cos_h = TripletFeaturesCalculator._compute_helicity_angle(p4, eps=1e-12)
        val = cos_h[0, 0, 1, 2].item()

        # In the (j,k) rest frame, j goes along z and spectator also along z
        # so |cos_theta_h| should be very close to 1
        assert abs(val) > 0.9, f"|cos_theta_h| = {abs(val)}, expected close to 1"


# ===================================================================
# Test 35: All-masked particles produce zeroed features
# ===================================================================


class Test35AllMasked:
    """With all particles masked, output features are all zero."""

    def test_all_masked(self) -> None:
        torch.manual_seed(42)
        calc = TripletFeaturesCalculator()
        pt, eta, phi, energy, _ = _random_kinematics()
        mask = torch.ones(B, N, dtype=torch.bool)  # all masked

        features, triplet_mask = calc(pt, eta, phi, energy, mask)

        assert triplet_mask.all(), "All entries should be masked"
        assert (features == 0.0).all(), "All features should be zero when fully masked"


# ===================================================================
# Test 36: Single valid triplet (N=3, no masking)
# ===================================================================


class Test36SingleTriplet:
    """N=3 with no masking produces finite non-zero features for the valid triplet."""

    def test_n3_no_mask(self) -> None:
        torch.manual_seed(42)
        dtype = torch.float64
        calc = TripletFeaturesCalculator()
        pt, eta, phi, energy, _ = _random_kinematics(batch=1, npart=3, dtype=dtype)
        mask = torch.zeros(1, 3, dtype=torch.bool)

        features, triplet_mask = calc(pt, eta, phi, energy, mask)

        # Only 6 valid triplets for N=3: permutations of (0,1,2) with distinct indices
        # The diagonal mask kills i==j, i==k, j==k
        valid = ~triplet_mask
        assert valid.sum().item() == 6, f"Expected 6 valid triplets, got {valid.sum().item()}"

        valid_features = features[valid]
        assert valid_features.shape == (6, 5)
        assert torch.isfinite(valid_features).all(), "Some valid features are not finite"

        # At least some should be non-zero (ln_m_ijk, dalitz, stp can all be nonzero)
        assert (valid_features != 0.0).any(), "All features zero -- unexpected for random kinematics"


# ===================================================================
# Test 37: Each quantity computes without error
# ===================================================================


class Test37IndividualQuantities:
    """Each quantity in AVAILABLE runs without error."""

    @pytest.mark.parametrize("quantity", TripletFeaturesCalculator.AVAILABLE)
    def test_single_quantity(self, quantity: str) -> None:
        torch.manual_seed(42)
        calc = TripletFeaturesCalculator(quantities=(quantity,))
        pt, eta, phi, energy, mask = _random_kinematics()
        features, triplet_mask = calc(pt, eta, phi, energy, mask)

        assert features.shape == (B, N, N, N, 1)
        assert torch.isfinite(features).all(), f"Non-finite in quantity '{quantity}'"


# ===================================================================
# Test 38: Negative m^2 handling (spacelike pairs)
# ===================================================================


class Test38NegativeMassSquared:
    """Spacelike pairs (m^2 < 0) produce no NaN."""

    def test_spacelike_pairs_no_nan(self) -> None:
        """Create particles where pairwise m^2 can be negative (high |p|, low E)."""
        torch.manual_seed(42)
        dtype = torch.float64

        # Massless-like particles moving in opposite directions:
        # When E ~ |p|, m^2 ~ 0 but numerical errors can push it negative
        # More importantly, near-collinear very high energy pairs can have
        # m^2_ij << E_i * E_j
        # We create particles where E is artificially smaller than |p| to force m^2 < 0
        pt = torch.tensor([[100.0, 100.0, 100.0, 50.0, 50.0]], dtype=dtype)
        eta = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0]], dtype=dtype)
        phi = torch.tensor([[0.0, 0.1, 0.2, 3.0, 3.1]], dtype=dtype)
        # Set energy smaller than |p| to make individual m^2 negative
        energy = torch.tensor([[90.0, 90.0, 90.0, 40.0, 40.0]], dtype=dtype)
        mask = torch.zeros(1, 5, dtype=torch.bool)

        calc = TripletFeaturesCalculator()
        features, triplet_mask = calc(pt, eta, phi, energy, mask)

        assert torch.isfinite(features).all(), "NaN or Inf in features with spacelike pairs"


# ===================================================================
# Test 39: TripletFeaturesEmbedder.forward — output shape
# ===================================================================


class Test39EmbedderShape:
    """TripletFeaturesEmbedder output shape is (B, H, N, N, N)."""

    def test_output_shape(self) -> None:
        torch.manual_seed(42)
        input_dim = 5
        embed_dims = (32, 8)
        embedder = TripletFeaturesEmbedder(input_dim=input_dim, embed_dims=embed_dims)
        embedder.train()

        features = torch.randn(B, N, N, N, input_dim)
        triplet_mask = torch.zeros(B, N, N, N, dtype=torch.bool)
        # Mask diagonals
        idx = torch.arange(N)
        diag = (
            (idx[:, None, None] == idx[None, :, None])
            | (idx[:, None, None] == idx[None, None, :])
            | (idx[None, :, None] == idx[None, None, :])
        )
        triplet_mask = triplet_mask | diag.unsqueeze(0)

        bias = embedder(features, triplet_mask, chunk_size=0)

        H = embed_dims[-1]
        assert bias.shape == (B, H, N, N, N)
        # Masked positions should be zero
        assert (bias[:, :, triplet_mask[0]] == 0.0).all()


# ===================================================================
# Test 40: TripletFeaturesEmbedder with chunk_size
# ===================================================================


class Test40EmbedderChunking:
    """Chunked output matches non-chunked (within tolerance)."""

    def test_chunked_vs_unchunked(self) -> None:
        torch.manual_seed(42)
        input_dim = 3
        embed_dims = (16, 4)
        embedder = TripletFeaturesEmbedder(input_dim=input_dim, embed_dims=embed_dims)
        embedder.eval()  # use running stats for deterministic BN

        # Need B > chunk_size
        B_large = 4
        features = torch.randn(B_large, 3, 3, 3, input_dim)
        triplet_mask = torch.zeros(B_large, 3, 3, 3, dtype=torch.bool)

        # Warm up running stats
        with torch.no_grad():
            for _ in range(5):
                embedder.train()
                dummy = torch.randn(B_large, 3, 3, 3, input_dim)
                embedder(dummy, triplet_mask, chunk_size=0)
        embedder.eval()

        with torch.no_grad():
            out_full = embedder(features, triplet_mask, chunk_size=0)
            out_chunked = embedder(features, triplet_mask, chunk_size=2)

        torch.testing.assert_close(out_full, out_chunked, atol=1e-5, rtol=1e-5)


# ===================================================================
# Test 41: LinearTripletFeaturesEmbedder.forward — output shape
# ===================================================================


class Test41LinearEmbedderShape:
    """LinearTripletFeaturesEmbedder output shape is (B, H, N, N, N)."""

    def test_output_shape(self) -> None:
        torch.manual_seed(42)
        input_dim = 5
        num_heads = 4
        embedder = LinearTripletFeaturesEmbedder(input_dim=input_dim, num_heads=num_heads, hidden_dim=16)
        embedder.train()

        features = torch.randn(B, N, N, N, input_dim)
        triplet_mask = torch.zeros(B, N, N, N, dtype=torch.bool)

        bias = embedder(features, triplet_mask, chunk_size=0)

        assert bias.shape == (B, num_heads, N, N, N)


# ===================================================================
# Test 42: LinearTripletFeaturesEmbedder with chunk_size
# ===================================================================


class Test42LinearEmbedderChunking:
    """Chunked output matches non-chunked for LinearTripletFeaturesEmbedder."""

    def test_chunked_vs_unchunked(self) -> None:
        torch.manual_seed(42)
        input_dim = 3
        num_heads = 2
        embedder = LinearTripletFeaturesEmbedder(input_dim=input_dim, num_heads=num_heads, hidden_dim=8)
        embedder.eval()

        B_large = 4
        N_small = 3
        features = torch.randn(B_large, N_small, N_small, N_small, input_dim)
        triplet_mask = torch.zeros(B_large, N_small, N_small, N_small, dtype=torch.bool)

        # Warm up running stats
        with torch.no_grad():
            for _ in range(5):
                embedder.train()
                dummy = torch.randn(B_large, N_small, N_small, N_small, input_dim)
                embedder(dummy, triplet_mask, chunk_size=0)
        embedder.eval()

        with torch.no_grad():
            out_full = embedder(features, triplet_mask, chunk_size=0)
            out_chunked = embedder(features, triplet_mask, chunk_size=2)

        torch.testing.assert_close(out_full, out_chunked, atol=1e-5, rtol=1e-5)


# ===================================================================
# Test 43: LinearTripletFeaturesEmbedder._apply_net — masked zeroing
# ===================================================================


class Test43LinearEmbedderMasking:
    """Masked positions produce zero bias after forward."""

    def test_masked_positions_zeroed(self) -> None:
        torch.manual_seed(42)
        input_dim = 3
        num_heads = 2
        embedder = LinearTripletFeaturesEmbedder(input_dim=input_dim, num_heads=num_heads, hidden_dim=8)
        embedder.eval()

        # Warm up running stats
        with torch.no_grad():
            for _ in range(5):
                embedder.train()
                dummy_feat = torch.randn(B, N, N, N, input_dim)
                dummy_mask = torch.zeros(B, N, N, N, dtype=torch.bool)
                embedder(dummy_feat, dummy_mask, chunk_size=0)
        embedder.eval()

        features = torch.randn(B, N, N, N, input_dim)
        # Create a mask where some triplets are masked
        triplet_mask = torch.zeros(B, N, N, N, dtype=torch.bool)
        triplet_mask[0, 0, 1, 2] = True
        triplet_mask[0, 2, 3, 4] = True
        triplet_mask[1, 1, 2, 3] = True

        with torch.no_grad():
            bias = embedder(features, triplet_mask, chunk_size=0)

        # All heads at masked positions should be zero
        assert (bias[0, :, 0, 1, 2] == 0.0).all()
        assert (bias[0, :, 2, 3, 4] == 0.0).all()
        assert (bias[1, :, 1, 2, 3] == 0.0).all()

        # At least some unmasked positions should be non-zero
        unmasked_vals = bias[:, :, ~triplet_mask[0]]  # approximate: use mask from batch 0
        assert (unmasked_vals != 0.0).any(), "All unmasked positions are zero -- unexpected"


# ===================================================================
# Test 44: LinearTripletFeaturesEmbedder with/without input_bn
# ===================================================================


class Test44LinearEmbedderInputBN:
    """Both input_bn=True and input_bn=False work; may produce different outputs."""

    def test_both_variants_run(self) -> None:
        torch.manual_seed(42)
        input_dim = 3
        num_heads = 2

        embedder_bn = LinearTripletFeaturesEmbedder(
            input_dim=input_dim,
            num_heads=num_heads,
            hidden_dim=8,
            input_bn=True,
        )
        embedder_no_bn = LinearTripletFeaturesEmbedder(
            input_dim=input_dim,
            num_heads=num_heads,
            hidden_dim=8,
            input_bn=False,
        )

        features = torch.randn(B, N, N, N, input_dim)
        triplet_mask = torch.zeros(B, N, N, N, dtype=torch.bool)

        # Both should produce valid output in train mode
        embedder_bn.train()
        embedder_no_bn.train()
        out_bn = embedder_bn(features, triplet_mask, chunk_size=0)
        out_no_bn = embedder_no_bn(features, triplet_mask, chunk_size=0)

        assert out_bn.shape == (B, num_heads, N, N, N)
        assert out_no_bn.shape == (B, num_heads, N, N, N)
        assert torch.isfinite(out_bn).all()
        assert torch.isfinite(out_no_bn).all()

    def test_input_bn_attribute(self) -> None:
        torch.manual_seed(42)
        emb_with = LinearTripletFeaturesEmbedder(input_dim=3, num_heads=2, input_bn=True)
        emb_without = LinearTripletFeaturesEmbedder(input_dim=3, num_heads=2, input_bn=False)

        assert emb_with.input_bn is not None
        assert emb_without.input_bn is None


# ===================================================================
# Test 45: _get_activation — valid and invalid names
# ===================================================================


class Test45GetActivation:
    """_get_activation returns correct modules; invalid name raises error."""

    @pytest.mark.parametrize("name", ["GELU", "ReLU", "SiLU", "Tanh"])
    def test_valid_activations(self, name: str) -> None:
        torch.manual_seed(42)
        act = _get_activation(name)
        assert isinstance(act, nn.Module)
        # Verify it is the correct type
        expected_cls = getattr(nn, name)
        assert isinstance(act, expected_cls)

        # Smoke test: apply to a tensor
        x = torch.randn(4)
        y = act(x)
        assert y.shape == x.shape

    def test_invalid_activation_raises(self) -> None:
        torch.manual_seed(42)
        with pytest.raises(AttributeError):
            _get_activation("NonExistentActivation")


# ===================================================================
# Test 46: Rank3Config — default field values
# ===================================================================


class Test46Rank3ConfigDefaults:
    """Default field values match expected defaults."""

    def test_defaults(self) -> None:
        torch.manual_seed(42)
        cfg = Rank3Config()

        assert cfg.enabled is False
        assert cfg.num_blocks == 1
        assert cfg.scoring == "esp"
        assert cfg.value_mode == "minimal"
        assert cfg.mixing == "gated_residual"
        assert cfg.gate_init_bias == -1.5
        assert cfg.learnable_temperature is False
        assert cfg.triplet_bias is True
        assert cfg.triplet_bias_dim == 64
        assert cfg.triplet_bias_quantities == ("ln_m_ijk", "dalitz_1", "dalitz_2")
        assert cfg.use_linear_embedder is False
        assert cfg.lazy_init_scale == 0.0
        assert cfg.score_clamp == 15.0
        assert cfg.separate_rank3_keys is False
        assert cfg.class_attention is False
        assert cfg.class_value_mode == "minimal"
        assert cfg.gradient_checkpointing is False


# ===================================================================
# Test 47: Rank3Config — frozen dataclass
# ===================================================================


class Test47Rank3ConfigFrozen:
    """Assignment to frozen dataclass raises FrozenInstanceError."""

    def test_frozen_assignment(self) -> None:
        torch.manual_seed(42)
        cfg = Rank3Config()

        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.enabled = True  # type: ignore[misc]

        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.scoring = "hadamard"  # type: ignore[misc]

        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.num_blocks = 5  # type: ignore[misc]


# ===================================================================
# Test 48: validate_rank3_config — valid config passes
# ===================================================================


class Test48ValidateConfigValid:
    """Valid configurations pass without error."""

    def test_default_config(self) -> None:
        torch.manual_seed(42)
        cfg = Rank3Config()
        validate_rank3_config(cfg)  # should not raise

    @pytest.mark.parametrize("scoring", ["hadamard", "esp", "strassen", "sum_of_dets"])
    def test_all_valid_scoring(self, scoring: str) -> None:
        torch.manual_seed(42)
        cfg = Rank3Config(scoring=scoring, score_clamp=25.0)  # high clamp to avoid warning
        validate_rank3_config(cfg)

    @pytest.mark.parametrize("value_mode", ["minimal", "rich"])
    def test_all_valid_value_modes(self, value_mode: str) -> None:
        torch.manual_seed(42)
        cfg = Rank3Config(value_mode=value_mode)
        validate_rank3_config(cfg)

    @pytest.mark.parametrize("mixing", ["gated_residual", "product_of_experts"])
    def test_all_valid_mixing(self, mixing: str) -> None:
        torch.manual_seed(42)
        cfg = Rank3Config(mixing=mixing)
        validate_rank3_config(cfg)


# ===================================================================
# Test 49: validate_rank3_config — invalid values raise ValueError
# ===================================================================


class Test49ValidateConfigInvalid:
    """Invalid field values raise ValueError."""

    def test_invalid_scoring(self) -> None:
        torch.manual_seed(42)
        cfg = Rank3Config(scoring="banana")
        with pytest.raises(ValueError, match="Invalid scoring"):
            validate_rank3_config(cfg)

    def test_invalid_value_mode(self) -> None:
        torch.manual_seed(42)
        cfg = Rank3Config(value_mode="extreme")
        with pytest.raises(ValueError, match="Invalid value_mode"):
            validate_rank3_config(cfg)

    def test_invalid_class_value_mode(self) -> None:
        torch.manual_seed(42)
        cfg = Rank3Config(class_value_mode="ultra")
        with pytest.raises(ValueError, match="Invalid class_value_mode"):
            validate_rank3_config(cfg)

    def test_invalid_mixing(self) -> None:
        torch.manual_seed(42)
        cfg = Rank3Config(mixing="add")
        with pytest.raises(ValueError, match="Invalid mixing"):
            validate_rank3_config(cfg)

    def test_invalid_quantity(self) -> None:
        torch.manual_seed(42)
        cfg = Rank3Config(triplet_bias_quantities=("ln_m_ijk", "fake_feature"))
        with pytest.raises(ValueError, match="Unknown triplet quantity"):
            validate_rank3_config(cfg)

    def test_negative_num_blocks(self) -> None:
        torch.manual_seed(42)
        cfg = Rank3Config(num_blocks=-1)
        with pytest.raises(ValueError, match="num_blocks must be >= 0"):
            validate_rank3_config(cfg)

    def test_zero_triplet_bias_dim(self) -> None:
        torch.manual_seed(42)
        cfg = Rank3Config(triplet_bias_dim=0)
        with pytest.raises(ValueError, match="triplet_bias_dim must be >= 1"):
            validate_rank3_config(cfg)

    def test_negative_lazy_init_scale(self) -> None:
        torch.manual_seed(42)
        cfg = Rank3Config(lazy_init_scale=-0.1)
        with pytest.raises(ValueError, match="lazy_init_scale must be >= 0"):
            validate_rank3_config(cfg)


# ===================================================================
# Test 50: _build_rank3_config — disabled vs valid
# ===================================================================


class Test50BuildRank3Config:
    """_build_rank3_config returns None when disabled, Rank3Config when valid."""

    def test_no_rank3_block(self) -> None:
        """Missing rank3 block -> None."""
        torch.manual_seed(42)
        from omegaconf import OmegaConf

        pa_cfg = OmegaConf.create({"num_heads": 4})
        result = _build_rank3_config(pa_cfg)
        assert result is None

    def test_disabled_explicit(self) -> None:
        """enabled: false -> None."""
        torch.manual_seed(42)
        from omegaconf import OmegaConf

        pa_cfg = OmegaConf.create({"rank3": {"enabled": False}})
        result = _build_rank3_config(pa_cfg)
        assert result is None

    def test_enabled_defaults(self) -> None:
        """enabled: true with defaults -> Rank3Config with expected fields."""
        torch.manual_seed(42)
        from omegaconf import OmegaConf

        pa_cfg = OmegaConf.create({"rank3": {"enabled": True}})
        result = _build_rank3_config(pa_cfg)

        assert result is not None
        assert isinstance(result, Rank3Config)
        assert result.enabled is True
        assert result.num_blocks == 1
        assert result.scoring == "esp"
        assert result.value_mode == "minimal"
        assert result.mixing == "gated_residual"
        assert result.triplet_bias_quantities == ("ln_m_ijk", "dalitz_1", "dalitz_2")

    def test_enabled_custom_fields(self) -> None:
        """Custom overrides are respected."""
        torch.manual_seed(42)
        from omegaconf import OmegaConf

        pa_cfg = OmegaConf.create(
            {
                "rank3": {
                    "enabled": True,
                    "num_blocks": 3,
                    "scoring": "hadamard",
                    "value_mode": "rich",
                    "mixing": "product_of_experts",
                    "triplet_bias_quantities": ["stp", "helicity_angle"],
                    "score_clamp": 20.0,
                    "separate_rank3_keys": True,
                    "class_attention": True,
                    "class_value_mode": "rich",
                    "gradient_checkpointing": True,
                },
            },
        )
        result = _build_rank3_config(pa_cfg)

        assert result is not None
        assert result.num_blocks == 3
        assert result.scoring == "hadamard"
        assert result.value_mode == "rich"
        assert result.mixing == "product_of_experts"
        assert result.triplet_bias_quantities == ("stp", "helicity_angle")
        assert result.score_clamp == 20.0
        assert result.separate_rank3_keys is True
        assert result.class_attention is True
        assert result.class_value_mode == "rich"
        assert result.gradient_checkpointing is True

    def test_invalid_config_raises(self) -> None:
        """Invalid scoring in YAML raises ValueError via validate_rank3_config."""
        torch.manual_seed(42)
        from omegaconf import OmegaConf

        pa_cfg = OmegaConf.create({"rank3": {"enabled": True, "scoring": "invalid_scorer"}})
        with pytest.raises(ValueError, match="Invalid scoring"):
            _build_rank3_config(pa_cfg)
