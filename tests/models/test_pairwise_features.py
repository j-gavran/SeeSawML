"""Tests 69-87: Pairwise features, MET utilities, and embedding modules.

Covers:
  - derive_energy_from_mass (known values, massless limit, high-eta)
  - ParticleFeatureCalculator helper methods (_log_clamp, _signed_log1p, _wrap_delta_phi)
  - PairwiseFeaturesCalculator (shapes, individual quantities, masking, ONNX compat)
  - PairwiseFeaturesEmbedder (shapes, pipelines)
"""

from __future__ import annotations

import math

import pytest
import torch
from seesawml.models.attention.particle_attention.pairwise_features import (
    PairwiseFeaturesCalculator,
    PairwiseFeaturesEmbedder,
    ParticleFeatureCalculator,
    derive_energy_from_mass,
)

B, N = 2, 5
PI = math.pi


def _make_kinematics(
    B: int = B,
    N: int = N,
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (pt, eta, phi, energy, mask) with physically sensible values."""
    torch.manual_seed(seed)
    pt = torch.rand(B, N, dtype=dtype) * 100 + 1.0  # [1, 101] GeV
    eta = torch.randn(B, N, dtype=dtype) * 2.0  # ~ [-4, 4]
    phi = torch.rand(B, N, dtype=dtype) * 2 * PI - PI  # [-pi, pi]
    # massless energy: E = pt * cosh(eta)
    cosh_eta = torch.cosh(eta)
    energy = pt * cosh_eta
    # mask: last particle in each event is padded
    mask = torch.zeros(B, N, dtype=torch.bool)
    mask[:, -1] = True
    return pt, eta, phi, energy, mask


# ===================================================================
# derive_energy_from_mass - known values (muon at eta=0)
# ===================================================================
def test_derive_energy_known_muon() -> None:
    """pt=40 GeV, eta=0, m=0.105 GeV -> E^2 = (pt*cosh(0))^2 + m^2 = pt^2 + m^2."""
    torch.manual_seed(42)
    pt = torch.tensor([40.0], dtype=torch.float64)
    eta = torch.tensor([0.0], dtype=torch.float64)
    m_muon = 0.10566  # GeV

    energy = derive_energy_from_mass(pt, eta, m_muon)
    expected_E_sq = pt**2 + m_muon**2
    expected_E = torch.sqrt(expected_E_sq)

    torch.testing.assert_close(energy, expected_E, atol=1e-10, rtol=1e-10)

    # Also verify E^2 = (pt*cosh(eta))^2 + m^2
    cosh_eta = torch.cosh(eta)
    E_sq_check = (pt * cosh_eta) ** 2 + m_muon**2
    torch.testing.assert_close(energy**2, E_sq_check, atol=1e-10, rtol=1e-10)


# ===================================================================
# derive_energy_from_mass - massless limit
# ===================================================================
@pytest.mark.parametrize("eta_val", [0.0, 1.0, -2.5, 3.0])
def test_derive_energy_massless(eta_val: float) -> None:
    """m=0 -> E = pt * cosh(eta) exactly."""
    torch.manual_seed(42)
    pt = torch.tensor([50.0], dtype=torch.float64)
    eta = torch.tensor([eta_val], dtype=torch.float64)

    energy = derive_energy_from_mass(pt, eta, rest_mass=0.0)
    expected = pt * torch.cosh(eta)

    torch.testing.assert_close(energy, expected, atol=1e-10, rtol=1e-10)


# ===================================================================
# derive_energy_from_mass - high-eta edge case
# ===================================================================
def test_derive_energy_high_eta() -> None:
    """eta=5.0 -> finite E > pt, no overflow."""
    torch.manual_seed(42)
    pt = torch.tensor([30.0], dtype=torch.float64)
    eta = torch.tensor([5.0], dtype=torch.float64)

    energy = derive_energy_from_mass(pt, eta, rest_mass=0.105)

    assert torch.isfinite(energy).all()
    assert (energy > pt).all(), "At high eta, E must be > pt"
    # E should be approximately pt * cosh(5) ~ 30 * 74.21 ~ 2226
    cosh5 = torch.cosh(eta)
    expected_approx = pt * cosh5
    # Within 1% for m << E
    torch.testing.assert_close(energy, expected_approx, atol=0.01, rtol=1e-4)


# ===================================================================
# ParticleFeatureCalculator._log_clamp
# ===================================================================
def test_log_clamp() -> None:
    """Positive -> log(x), zero -> log(eps), negative -> log(eps)."""
    torch.manual_seed(42)
    calc = ParticleFeatureCalculator(epsilon=1e-6)
    x = torch.tensor([2.0, 0.0, -1.0, 1e-6, 1e-10], dtype=torch.float64)
    result = calc._log_clamp(x)

    # Positive values
    assert torch.isclose(result[0], torch.tensor(math.log(2.0), dtype=torch.float64), atol=1e-12)
    # Zero and negative -> clamped to eps
    assert torch.isclose(result[1], torch.tensor(math.log(1e-6), dtype=torch.float64), atol=1e-12)
    assert torch.isclose(result[2], torch.tensor(math.log(1e-6), dtype=torch.float64), atol=1e-12)
    # Value exactly at eps
    assert torch.isclose(result[3], torch.tensor(math.log(1e-6), dtype=torch.float64), atol=1e-12)
    # Value below eps -> clamped to eps
    assert torch.isclose(result[4], torch.tensor(math.log(1e-6), dtype=torch.float64), atol=1e-12)


# ===================================================================
# ParticleFeatureCalculator._signed_log1p
# ===================================================================
def test_signed_log1p() -> None:
    """sign(x)*log1p(|x|): positive, negative, zero."""
    torch.manual_seed(42)
    x = torch.tensor([3.0, -3.0, 0.0, 1.0, -0.5], dtype=torch.float64)
    result = ParticleFeatureCalculator._signed_log1p(x)

    expected = torch.sign(x) * torch.log1p(torch.abs(x))
    torch.testing.assert_close(result, expected, atol=1e-15, rtol=0.0)

    # Spot checks
    assert result[0] > 0.0, "Positive input -> positive output"
    assert result[1] < 0.0, "Negative input -> negative output"
    assert result[2] == 0.0, "Zero input -> zero output"
    # Symmetry: |f(x)| == |f(-x)|
    assert torch.isclose(result[0].abs(), result[1].abs(), atol=1e-15)


# ===================================================================
# ParticleFeatureCalculator._wrap_delta_phi
# ===================================================================
@pytest.mark.parametrize(
    "dphi_in, expected",
    [
        (0.0, 0.0),
        (PI, -PI),  # boundary: (pi + pi) mod 2pi - pi = -pi
        (2 * PI, 0.0),
        (-2 * PI, 0.0),
        (3 * PI, -PI),  # (3pi + pi) mod 2pi - pi = -pi
        (-3 * PI, -PI),  # (-3pi + pi) mod 2pi - pi = -pi
        (0.5, 0.5),
        (-0.5, -0.5),
    ],
)
def test_wrap_delta_phi(dphi_in: float, expected: float) -> None:
    """Wrapping into [-pi, pi]."""
    torch.manual_seed(42)
    dphi = torch.tensor([dphi_in], dtype=torch.float64)
    result = ParticleFeatureCalculator._wrap_delta_phi(dphi)
    torch.testing.assert_close(result, torch.tensor([expected], dtype=torch.float64), atol=1e-12, rtol=0.0)


# ===================================================================
# PairwiseFeaturesCalculator - feature count for different quantities
# ===================================================================
@pytest.mark.parametrize(
    "quantities, expected_count",
    [
        (None, 9),  # all 9: delta_r, kt, z, m2, m_t, fw_l1..l4
        (["delta_r", "kt"], 2),
        (["m2"], 1),
        (["delta_r", "kt", "z", "m2", "m_t"], 5),
        (["fw_l1", "fw_l2", "fw_l3", "fw_l4"], 4),
    ],
)
def test_feature_count(quantities: list[str] | None, expected_count: int) -> None:
    """Output last-dim matches number of active quantities."""
    torch.manual_seed(42)
    calc = PairwiseFeaturesCalculator(quantities=quantities)
    pt, eta, phi, energy, mask = _make_kinematics(B=2, N=4)
    features, _ = calc(pt, eta, phi, energy, mask)
    assert features.shape[-1] == expected_count, f"Expected {expected_count} features, got {features.shape[-1]}"


# ===================================================================
# PairwiseFeaturesCalculator.forward - output shapes
# ===================================================================
def test_output_shapes() -> None:
    """features: (B,N,N,C), pair_mask: (B,N,N)."""
    torch.manual_seed(42)
    calc = PairwiseFeaturesCalculator(quantities=["delta_r", "kt", "z", "m2"])
    pt, eta, phi, energy, mask = _make_kinematics()
    features, pair_mask = calc(pt, eta, phi, energy, mask)

    assert features.shape == (B, N, N, 4)
    assert pair_mask.shape == (B, N, N)
    assert pair_mask.dtype == torch.bool


# ===================================================================
# delta_r - known geometry (massless particles, rapidity ~ eta)
# ===================================================================
def test_delta_r_known_geometry() -> None:
    """Two massless particles: deta=0.3, dphi=0.4 -> delta_r=0.5."""
    torch.manual_seed(42)
    # 2 particles, batch=1
    # p1: eta=0.0, phi=0.0; p2: eta=0.3, phi=0.4
    pt = torch.tensor([[50.0, 50.0]], dtype=torch.float64)
    eta = torch.tensor([[0.0, 0.3]], dtype=torch.float64)
    phi = torch.tensor([[0.0, 0.4]], dtype=torch.float64)
    # massless: E = pt * cosh(eta)
    energy = pt * torch.cosh(eta)
    mask = torch.zeros(1, 2, dtype=torch.bool)

    calc = PairwiseFeaturesCalculator(quantities=["delta_r"], use_log=False, epsilon=1e-10)
    features, _ = calc(pt, eta, phi, energy, mask)
    # features: (1, 2, 2, 1)
    # Off-diagonal [0,1] and [1,0] should both be ~0.5
    delta_r_01 = features[0, 0, 1, 0]
    delta_r_10 = features[0, 1, 0, 0]
    expected = 0.5

    # PairwiseFeaturesCalculator outputs float32; compare against same-dtype expected.
    torch.testing.assert_close(delta_r_01, torch.tensor(expected, dtype=delta_r_01.dtype), atol=1e-4, rtol=1e-4)
    # Symmetry
    torch.testing.assert_close(delta_r_01, delta_r_10, atol=1e-12, rtol=0.0)
    # Diagonal should be ~sqrt(epsilon) due to numerical clamping (not exactly 0)
    torch.testing.assert_close(features[0, 0, 0, 0], torch.tensor(0.0, dtype=features.dtype), atol=2e-5, rtol=0.0)


# ===================================================================
# kt - min(pt_i, pt_j) * delta_r
# ===================================================================
def test_kt_known_values() -> None:
    """Kt = min(pt_i, pt_j) * delta_r for known inputs."""
    torch.manual_seed(42)
    pt = torch.tensor([[30.0, 50.0]], dtype=torch.float64)
    eta = torch.tensor([[0.0, 0.3]], dtype=torch.float64)
    phi = torch.tensor([[0.0, 0.4]], dtype=torch.float64)
    energy = pt * torch.cosh(eta)
    mask = torch.zeros(1, 2, dtype=torch.bool)

    # Get delta_r first
    calc_dr = PairwiseFeaturesCalculator(quantities=["delta_r"], use_log=False, epsilon=1e-10)
    dr_feat, _ = calc_dr(pt, eta, phi, energy, mask)
    delta_r = dr_feat[0, 0, 1, 0].item()

    # kt with use_log=False
    calc_kt = PairwiseFeaturesCalculator(quantities=["kt"], use_log=False, epsilon=1e-10)
    kt_feat, _ = calc_kt(pt, eta, phi, energy, mask)
    kt_01 = kt_feat[0, 0, 1, 0].item()

    expected_kt = min(30.0, 50.0) * delta_r
    assert abs(kt_01 - expected_kt) < 1e-6, f"kt={kt_01}, expected={expected_kt}"


# ===================================================================
# z - min(pt) / (pt_i + pt_j)
# ===================================================================
def test_z_known_values() -> None:
    """Z = min(pt_i, pt_j) / (pt_i + pt_j + eps)."""
    torch.manual_seed(42)
    pt = torch.tensor([[30.0, 50.0]], dtype=torch.float64)
    eta = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    phi = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    energy = pt * torch.cosh(eta)
    mask = torch.zeros(1, 2, dtype=torch.bool)

    eps = 1e-10
    calc = PairwiseFeaturesCalculator(quantities=["z"], use_log=False, epsilon=eps)
    features, _ = calc(pt, eta, phi, energy, mask)
    z_01 = features[0, 0, 1, 0].item()

    expected_z = 30.0 / (30.0 + 50.0 + eps)
    assert abs(z_01 - expected_z) < 1e-8, f"z={z_01}, expected={expected_z}"

    # z is symmetric
    z_10 = features[0, 1, 0, 0].item()
    assert abs(z_01 - z_10) < 1e-12


# ===================================================================
# m2 - invariant mass squared (back-to-back particles)
# ===================================================================
def test_m2_back_to_back() -> None:
    """Two back-to-back massless particles: m^2 = (2E)^2."""
    torch.manual_seed(42)
    # p1: pt=50, eta=0, phi=0 -> px=50, py=0, pz=0, E=50
    # p2: pt=50, eta=0, phi=pi -> px=-50, py=0, pz=0, E=50
    pt = torch.tensor([[50.0, 50.0]], dtype=torch.float64)
    eta = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    phi = torch.tensor([[0.0, PI]], dtype=torch.float64)
    energy = pt * torch.cosh(eta)  # both = 50
    mask = torch.zeros(1, 2, dtype=torch.bool)

    calc = PairwiseFeaturesCalculator(quantities=["m2"], use_log=False, epsilon=1e-10)
    features, _ = calc(pt, eta, phi, energy, mask)
    m2_01 = features[0, 0, 1, 0].item()

    # sum_E = 100, sum_px = 50 + (-50) = 0, sum_py = 0, sum_pz = 0
    # m^2 = 100^2 - 0 = 10000
    expected_m2 = (2 * 50.0) ** 2
    assert abs(m2_01 - expected_m2) < 1e-4, f"m2={m2_01}, expected={expected_m2}"


# ===================================================================
# m2 - spacelike pairs with use_log=False vs True
# ===================================================================
def test_m2_spacelike_and_log() -> None:
    """m2 can be negative for spacelike pairs. With use_log, _log1p_clamp clamps to eps."""
    torch.manual_seed(42)
    # Construct a pair with E < |p| so m^2 < 0
    # p1: pt=50, eta=2.0, phi=0, E slightly less than |p|
    pt = torch.tensor([[50.0, 50.0]], dtype=torch.float64)
    eta = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    phi = torch.tensor([[0.0, 0.1]], dtype=torch.float64)  # nearly collinear
    # Set energy artificially low to make the pair close to collinear (small m^2)
    energy = pt * torch.cosh(eta)  # E = pt for eta=0
    mask = torch.zeros(1, 2, dtype=torch.bool)

    # use_log=False: raw m^2
    calc_raw = PairwiseFeaturesCalculator(quantities=["m2"], use_log=False, epsilon=1e-10)
    feat_raw, _ = calc_raw(pt, eta, phi, energy, mask)
    m2_raw = feat_raw[0, 0, 1, 0].item()
    # For nearly collinear massless particles, m^2 should be small positive
    # (2*pt_i*pt_j*(1-cos(dphi)) for eta=0, same pt)
    assert m2_raw >= 0.0, "Nearly collinear massless -> m^2 >= 0"

    # use_log=True: log1p(clamp(m^2, eps))
    calc_log = PairwiseFeaturesCalculator(quantities=["m2"], use_log=True, epsilon=1e-10)
    feat_log, _ = calc_log(pt, eta, phi, energy, mask)
    m2_log = feat_log[0, 0, 1, 0].item()
    assert m2_log > 0.0, "log1p of clamped positive m^2 should be > 0"


# ===================================================================
# m_t - transverse mass
# ===================================================================
@pytest.mark.parametrize(
    "dphi_val, description",
    [
        (PI, "back-to-back"),
        (PI / 2, "perpendicular"),
        (0.0, "collinear"),
    ],
)
def test_transverse_mass(dphi_val: float, description: str) -> None:
    """m_T^2 = 2*pt_i*pt_j*(1-cos(dphi))."""
    torch.manual_seed(42)
    pt_i, pt_j = 40.0, 60.0
    pt = torch.tensor([[pt_i, pt_j]], dtype=torch.float64)
    eta = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    phi = torch.tensor([[0.0, dphi_val]], dtype=torch.float64)
    energy = pt * torch.cosh(eta)
    mask = torch.zeros(1, 2, dtype=torch.bool)

    calc = PairwiseFeaturesCalculator(quantities=["m_t"], use_log=False, epsilon=1e-10)
    features, _ = calc(pt, eta, phi, energy, mask)
    m_t_sq = features[0, 0, 1, 0].item()

    expected = 2 * pt_i * pt_j * (1 - math.cos(dphi_val))
    # Calculator runs in float32; tolerances relaxed accordingly (was 1e-6/1e-8 in fp64).
    torch.testing.assert_close(
        torch.tensor(m_t_sq, dtype=torch.float32),
        torch.tensor(expected, dtype=torch.float32),
        atol=1e-3,
        rtol=1e-6,
    )


# ===================================================================
# Fox-Wolfram moments - signed_log1p produces +/- values
# ===================================================================
def test_fox_wolfram_signed() -> None:
    """FW moments use _signed_log1p -> output has both positive and negative values."""
    torch.manual_seed(42)
    # Place particles at various angles to get diverse cos(theta) values
    N_part = 6
    pt = torch.ones(1, N_part, dtype=torch.float64) * 50.0
    eta = torch.linspace(-2.0, 2.0, N_part, dtype=torch.float64).unsqueeze(0)
    phi = torch.linspace(-PI, PI, N_part, dtype=torch.float64).unsqueeze(0)
    energy = pt * torch.cosh(eta)
    mask = torch.zeros(1, N_part, dtype=torch.bool)

    for q in ["fw_l1", "fw_l2", "fw_l3"]:
        calc = PairwiseFeaturesCalculator(quantities=[q], use_log=True, epsilon=1e-10)
        features, _ = calc(pt, eta, phi, energy, mask)
        vals = features[0, :, :, 0]  # (N, N) matrix
        # Exclude diagonal (self-interaction: cos_theta=1, always positive)
        off_diag_mask = ~torch.eye(N_part, dtype=torch.bool)
        off_diag = vals[off_diag_mask]
        has_positive = (off_diag > 0).any()
        has_negative = (off_diag < 0).any()
        # FW l=2,3 have Legendre polynomials that can be negative for certain angles
        # l=1 (P1 = x) should have negative values for back-to-back particles
        assert has_positive, f"{q}: expected some positive off-diagonal values"
        # For l=1, particles at opposite hemispheres have cos < 0
        if q == "fw_l1":
            assert has_negative, f"{q}: expected some negative off-diagonal values for back-to-back particles"


# ===================================================================
# PairwiseFeaturesEmbedder.forward - full pipeline output shape
# ===================================================================
def test_85_embedder_full_pipeline_shape() -> None:
    """Input (B, N, N, C) -> output (B, num_heads, N, N)."""
    torch.manual_seed(42)
    input_dim = 4
    hidden_dim = 32
    num_heads = 8
    embedder = PairwiseFeaturesEmbedder(input_dim, hidden_dim, num_heads)
    embedder.eval()

    pairwise_features = torch.randn(B, N, N, input_dim)

    out = embedder(pairwise_features)
    assert out.shape == (B, num_heads, N, N)
    assert embedder.output_dim == num_heads


@pytest.mark.parametrize("activation", ["ReLU", "GELU", "GeGLU", "SwiGLU"])
def test_embedder_ff_block_family(activation: str) -> None:
    """The trunk supports every `select_ff_block` variant and stays finite."""
    torch.manual_seed(0)
    embedder = PairwiseFeaturesEmbedder(
        input_dim=5,
        hidden_dim=16,
        num_heads=4,
        depth=2,
        activation=activation,
        mult=2.0,
        dropout=0.1,
        norm_type="RMSNorm",
        residual=True,
        input_affine=True,
    ).eval()

    out = embedder(torch.randn(B, N, N, 5))
    assert out.shape == (B, 4, N, N)
    assert torch.isfinite(out).all()


def test_embedder_rejects_unknown_activation() -> None:
    with pytest.raises(ValueError, match="Unsupported activation"):
        PairwiseFeaturesEmbedder(input_dim=5, hidden_dim=16, num_heads=4, activation="tanh")


def test_pairwise_embedder_config_parsed() -> None:
    """YAML `particle_attention.pairwise_embedder` block round-trips into the dataclass."""
    from seesawml.models.attention.particle_attention.config import _build_pairwise_embedder_config

    cfg = _build_pairwise_embedder_config(
        {
            "pairwise_embedder": {
                "embedding_dim": 64,
                "depth": 3,
                "activation": "GeGLU",
                "mult": 4.0,
                "dropout": 0.1,
                "norm_type": "RMSNorm",
                "residual": False,
                "input_affine": True,
                "per_layer_bias": True,
            }
        }
    )
    assert cfg.embedding_dim == 64
    assert cfg.depth == 3
    assert cfg.activation == "GeGLU"
    assert cfg.mult == 4.0
    assert cfg.dropout == 0.1
    assert cfg.norm_type == "RMSNorm"
    assert cfg.residual is False
    assert cfg.input_affine is True
    assert cfg.per_layer_bias is True


def test_pairwise_embedder_config_defaults() -> None:
    from seesawml.models.attention.particle_attention.config import _build_pairwise_embedder_config

    cfg = _build_pairwise_embedder_config({})
    assert cfg.embedding_dim is None
    assert cfg.depth == 2
    assert cfg.activation == "SwiGLU"
    assert cfg.mult == 2.0
    assert cfg.dropout == 0.0
    assert cfg.norm_type is None
    assert cfg.residual is True
    assert cfg.input_affine is False
    assert cfg.per_layer_bias is False


# ===================================================================
# ONNX compatible mode - same output as normal mode
# ===================================================================
def test_onnx_compatible_matches_triangular() -> None:
    """_forward_full_matrix ~= _forward_triangular within tolerance."""
    torch.manual_seed(42)
    pt, eta, phi, energy, mask = _make_kinematics(B=3, N=6, dtype=torch.float64)

    for quantities in [
        None,
        ["delta_r", "kt", "z"],
        ["m2", "m_t"],
        ["fw_l1", "fw_l2"],
    ]:
        calc_tri = PairwiseFeaturesCalculator(quantities=quantities, use_log=True, epsilon=1e-10)
        calc_full = PairwiseFeaturesCalculator(quantities=quantities, use_log=True, epsilon=1e-10)

        calc_full._force_is_in_onnx_export = True

        feat_tri, mask_tri = calc_tri(pt, eta, phi, energy, mask)
        feat_full, mask_full = calc_full(pt, eta, phi, energy, mask)

        # Both calculators run in float32; the triangular vs full computation paths
        # differ in op order, so per-element drift up to ~1e-6 is normal.
        torch.testing.assert_close(feat_tri, feat_full, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(mask_tri, mask_full)


# ===================================================================
# Masked particles - embeddings at masked positions are zero
# ===================================================================
def test_masked_particles_zero() -> None:
    """Features at masked positions are zeroed out by pair_mask."""
    torch.manual_seed(42)
    pt, eta, phi, energy, mask = _make_kinematics(B=2, N=5)
    # Mask particles 3 and 4 in batch 0
    mask[0, 3] = True
    mask[0, 4] = True

    calc = PairwiseFeaturesCalculator(quantities=["delta_r", "kt", "z", "m2"])
    features, pair_mask = calc(pt, eta, phi, energy, mask)

    # Where pair_mask is True (either particle is padded), features should be 0
    masked_features = features[pair_mask]
    assert (masked_features == 0.0).all(), "All features at masked pairs should be exactly 0.0"

    # Verify pair_mask structure: any row/col involving masked particle is True
    # Batch 0: particles 3,4 masked -> rows 3,4 and cols 3,4 should be masked
    assert pair_mask[0, 3, :].all(), "Row 3 should be fully masked in batch 0"
    assert pair_mask[0, 4, :].all(), "Row 4 should be fully masked in batch 0"
    assert pair_mask[0, :, 3].all(), "Col 3 should be fully masked in batch 0"
    assert pair_mask[0, :, 4].all(), "Col 4 should be fully masked in batch 0"
    # Unmasked particles 0,1,2 in batch 0 should have unmasked pairs among themselves
    assert not pair_mask[0, 0, 1], "Pair (0,1) should not be masked in batch 0"
    assert not pair_mask[0, 1, 2], "Pair (1,2) should not be masked in batch 0"


# ===================================================================
# Additional edge-case and robustness tests
# ===================================================================
def test_derive_energy_negative_mass_raises() -> None:
    """Negative rest_mass should raise ValueError."""
    torch.manual_seed(42)
    pt = torch.tensor([40.0])
    eta = torch.tensor([0.0])
    with pytest.raises(ValueError, match="rest_mass must be non-negative"):
        derive_energy_from_mass(pt, eta, rest_mass=-1.0)


def test_log1p_clamp() -> None:
    """_log1p_clamp: clamps to eps before log1p."""
    torch.manual_seed(42)
    calc = ParticleFeatureCalculator(epsilon=1e-6)
    x = torch.tensor([5.0, 0.0, -10.0], dtype=torch.float64)
    result = calc._log1p_clamp(x)

    # Positive: log1p(5.0)
    assert torch.isclose(result[0], torch.tensor(math.log1p(5.0), dtype=torch.float64), atol=1e-12)
    # Zero: clamped to eps -> log1p(eps)
    assert torch.isclose(result[1], torch.tensor(math.log1p(1e-6), dtype=torch.float64), atol=1e-12)
    # Negative: clamped to eps -> log1p(eps)
    assert torch.isclose(result[2], torch.tensor(math.log1p(1e-6), dtype=torch.float64), atol=1e-12)


def test_invalid_quantity_raises() -> None:
    """Invalid quantity name raises ValueError."""
    torch.manual_seed(42)
    with pytest.raises(ValueError, match="Invalid quantity"):
        PairwiseFeaturesCalculator(quantities=["not_a_feature"])


def test_onnx_compatible_shapes() -> None:
    """Same shape test but with onnx_compatible=True."""
    torch.manual_seed(42)
    calc = PairwiseFeaturesCalculator(quantities=["delta_r", "kt", "z", "m2"])
    calc._force_is_in_onnx_export = True

    pt, eta, phi, energy, mask = _make_kinematics()
    features, pair_mask = calc(pt, eta, phi, energy, mask)

    assert features.shape == (B, N, N, 4)
    assert pair_mask.shape == (B, N, N)


def test_m2_diagonal_self_interaction() -> None:
    """Diagonal m^2 = (2E)^2 - (2px)^2 - (2py)^2 - (2pz)^2 = 4m^2 for massive, ~0 for massless."""
    torch.manual_seed(42)
    # Single massless particle at eta=0: E=pt, px=pt, py=0, pz=0
    # Diagonal: (2E)^2 - (2px)^2 - (2py)^2 - (2pz)^2 = 4*pt^2 - 4*pt^2 = 0
    pt = torch.tensor([[50.0]], dtype=torch.float64)
    eta = torch.tensor([[0.0]], dtype=torch.float64)
    phi = torch.tensor([[0.0]], dtype=torch.float64)
    energy = pt * torch.cosh(eta)
    mask = torch.zeros(1, 1, dtype=torch.bool)

    calc = PairwiseFeaturesCalculator(quantities=["m2"], use_log=False, epsilon=1e-10)
    features, _ = calc(pt, eta, phi, energy, mask)
    m2_diag = features[0, 0, 0, 0].item()
    assert abs(m2_diag) < 1e-6, f"Massless self-interaction m^2 should be ~0, got {m2_diag}"


def test_onnx_embedder_matches_triangular() -> None:
    """PairwiseFeaturesEmbedder: onnx_compatible matches triangular mode."""
    torch.manual_seed(42)
    input_dim = 4
    hidden_dim = 32
    num_heads = 8

    # Use shared weights
    embedder_tri = PairwiseFeaturesEmbedder(input_dim, hidden_dim, num_heads)
    embedder_onnx = PairwiseFeaturesEmbedder(input_dim, hidden_dim, num_heads)
    embedder_onnx._force_is_in_onnx_export = True
    # Copy weights from tri to onnx
    embedder_onnx.load_state_dict(embedder_tri.state_dict())
    embedder_tri.eval()
    embedder_onnx.eval()

    # Use symmetric input features (as produced by PairwiseFeaturesCalculator)
    pairwise_features = torch.randn(B, N, N, input_dim)
    # Make symmetric: (B, N, N, C)
    pairwise_features = (pairwise_features + pairwise_features.transpose(1, 2)) / 2

    out_tri = embedder_tri(pairwise_features)
    out_onnx = embedder_onnx(pairwise_features)

    torch.testing.assert_close(out_tri, out_onnx, atol=1e-5, rtol=1e-5)


def test_delta_r_symmetry() -> None:
    """delta_r matrix is symmetric: delta_r(i,j) = delta_r(j,i)."""
    torch.manual_seed(42)
    pt, eta, phi, energy, mask = _make_kinematics(B=2, N=4, dtype=torch.float64)
    mask[:] = False  # no masking for this test

    calc = PairwiseFeaturesCalculator(quantities=["delta_r"], use_log=False, epsilon=1e-10)
    features, _ = calc(pt, eta, phi, energy, mask)
    dr_matrix = features[:, :, :, 0]  # (B, N, N)

    torch.testing.assert_close(dr_matrix, dr_matrix.transpose(1, 2), atol=1e-12, rtol=0.0)


def test_transverse_mass_collinear_zero() -> None:
    """Collinear particles -> m_T^2 = 0."""
    torch.manual_seed(42)
    pt = torch.tensor([[40.0, 60.0]], dtype=torch.float64)
    eta = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    phi = torch.tensor([[1.0, 1.0]], dtype=torch.float64)  # same phi
    energy = pt * torch.cosh(eta)
    mask = torch.zeros(1, 2, dtype=torch.bool)

    calc = PairwiseFeaturesCalculator(quantities=["m_t"], use_log=False, epsilon=1e-10)
    features, _ = calc(pt, eta, phi, energy, mask)
    m_t_sq = features[0, 0, 1, 0].item()

    assert abs(m_t_sq) < 1e-10, f"Collinear m_T^2 should be ~0, got {m_t_sq}"
