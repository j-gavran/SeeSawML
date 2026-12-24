"""Tests 69-87: Pairwise features, MET utilities, and embedding modules.

Covers:
  - derive_energy_from_mass (known values, massless limit, high-eta)
  - ParticleFeatureCalculator helper methods (_log_clamp, _signed_log1p, _wrap_delta_phi)
  - PairwiseFeaturesCalculator (shapes, individual quantities, masking)
  - PairwiseFeaturesEmbedder (shapes, pipelines)
"""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from seesawml.models.attention.attend import VarlenAttend
from seesawml.models.attention.particle_attention.ftag import FTagPairwiseFeatures
from seesawml.models.attention.particle_attention.met import METPairwiseFeatures
from seesawml.models.attention.particle_attention.pairwise_features import (
    PairwiseFeaturesCalculator,
    PairwiseFeaturesEmbedder,
    ParticleFeatureCalculator,
    _tril_row_col,
    derive_energy_from_mass,
    enumerate_pairs,
)
from seesawml.models.components.masked_batchnorm import MaskedBatchNorm1d
from torch import nn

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


def all_pairs(
    batch_size: int, num_tokens: int, device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the batch, row and column index of every lower-triangle pair of `num_tokens` tokens, diagonal included."""
    row, col = torch.tril_indices(num_tokens, num_tokens, device=device)
    batch_idx = torch.arange(batch_size, device=device).repeat_interleave(len(row))
    return batch_idx, row.repeat(batch_size), col.repeat(batch_size)


def pair_matrix(
    calc: PairwiseFeaturesCalculator,
    pt: torch.Tensor,
    eta: torch.Tensor,
    phi: torch.Tensor,
    energy: torch.Tensor,
    mask: torch.Tensor,
    **inputs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the `(B, N, N, C)` features of every pair and the `(B, N, N)` mask of the pairs with a masked token.

    The calculator gives the rows of the lower triangle, mirrored here into the upper one.
    """
    b, n = mask.shape
    batch_idx, row_idx, col_idx = all_pairs(b, n, mask.device)
    rows, row_mask = calc(pt, eta, phi, energy, mask, batch_idx, row_idx, col_idx, **inputs)

    features = rows.new_zeros(b, n, n, rows.shape[-1])
    pair_mask = row_mask.new_zeros(b, n, n)
    for i, j in ((row_idx, col_idx), (col_idx, row_idx)):
        features[batch_idx, i, j] = rows
        pair_mask[batch_idx, i, j] = row_mask

    return features, pair_mask


def matrix_bias(
    embedder: PairwiseFeaturesEmbedder, features: torch.Tensor, channel_gate: torch.Tensor | None = None
) -> list[torch.Tensor]:
    """Return the `(B, H, N, N)` bias of each layer with every entry of the `(B, N, N, C)` matrix embedded alone.

    A reference for `PairwiseFeaturesEmbedder.forward`, which embeds the lower triangle of the real pairs and
    mirrors it. Here no pair is masked. The embedder must be in eval mode, where its input norm applies the
    running statistics to each entry, and `channel_gate` keeps the gated entries at zero.
    """
    b, n, _, c = features.shape
    rows = features.reshape(-1, c)
    if embedder.input_norm is not None:
        keep = torch.ones_like(rows, dtype=torch.bool) if channel_gate is None else channel_gate.reshape(-1, c)
        rows = embedder.input_norm(rows, keep)

    h = embedder.shared_lin(rows)
    return [projected.reshape(b, n, n, -1).permute(0, 3, 1, 2) for projected in embedder._layer_projections(h)]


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
    features, _ = pair_matrix(calc, pt, eta, phi, energy, mask)
    assert features.shape[-1] == expected_count, f"Expected {expected_count} features, got {features.shape[-1]}"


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
    features, _ = pair_matrix(calc, pt, eta, phi, energy, mask)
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
    dr_feat, _ = pair_matrix(calc_dr, pt, eta, phi, energy, mask)
    delta_r = dr_feat[0, 0, 1, 0].item()

    # kt with use_log=False
    calc_kt = PairwiseFeaturesCalculator(quantities=["kt"], use_log=False, epsilon=1e-10)
    kt_feat, _ = pair_matrix(calc_kt, pt, eta, phi, energy, mask)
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
    features, _ = pair_matrix(calc, pt, eta, phi, energy, mask)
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
    features, _ = pair_matrix(calc, pt, eta, phi, energy, mask)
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
    feat_raw, _ = pair_matrix(calc_raw, pt, eta, phi, energy, mask)
    m2_raw = feat_raw[0, 0, 1, 0].item()
    # For nearly collinear massless particles, m^2 should be small positive
    # (2*pt_i*pt_j*(1-cos(dphi)) for eta=0, same pt)
    assert m2_raw >= 0.0, "Nearly collinear massless -> m^2 >= 0"

    # use_log=True: log1p(clamp(m^2, eps))
    calc_log = PairwiseFeaturesCalculator(quantities=["m2"], use_log=True, epsilon=1e-10)
    feat_log, _ = pair_matrix(calc_log, pt, eta, phi, energy, mask)
    m2_log = feat_log[0, 0, 1, 0].item()
    assert m2_log > 0.0, "log1p of clamped positive m^2 should be > 0"


def test_m2_of_a_light_particle_with_itself_in_float64() -> None:
    """An electron of tens of GeV in MeV: its pair with itself has m^2 = 4 m_e^2 ~ 1 MeV^2.

    That is far below the float32 rounding of E^2 ~ 1e10 MeV^2, so in float32 the channel is rounding noise. In
    float64, with the energy derived from the rest mass in float64, the pair gives 4 m^2.
    """
    mass = 0.51099895
    pt = torch.tensor([[50000.0, 80000.0]])  # float32, as a batch holds them
    eta = torch.tensor([[1.3, -0.4]])
    phi = torch.tensor([[0.2, 2.5]])
    mask = torch.zeros(1, 2, dtype=torch.bool)
    energy = derive_energy_from_mass(pt.double(), eta.double(), mass)

    calc = PairwiseFeaturesCalculator(quantities=["m2"], use_log=False, kinematics_dtype=torch.float64)
    features, _ = pair_matrix(calc, pt, eta, phi, energy, mask)

    assert features.dtype == torch.float32
    for index in range(2):
        assert features[0, index, index, 0].item() == pytest.approx(4 * mass**2, rel=1e-4)

    # a pair of two particles is the invariant mass of their sum, up to float32
    e = energy[0]
    px = pt[0].double() * torch.cos(phi[0].double())
    py = pt[0].double() * torch.sin(phi[0].double())
    pz = pt[0].double() * torch.sinh(eta[0].double())
    expected = (e.sum() ** 2 - px.sum() ** 2 - py.sum() ** 2 - pz.sum() ** 2).item()
    assert features[0, 0, 1, 0].item() == pytest.approx(expected, rel=1e-5)


def test_m_t_of_a_pair_aligned_in_phi_in_float64() -> None:
    """Two jets 0.001 apart in phi: 1 - cos(dphi) in float32 is a few roundings of cos near 1, 2 sin^2(dphi/2) is not."""
    pt = torch.tensor([[70000.0, 24000.0]])
    eta = torch.tensor([[-1.08, -1.70]])
    phi = torch.tensor([[-1.297, -1.296]])
    energy = pt * torch.cosh(eta) * 1.1
    mask = torch.zeros(1, 2, dtype=torch.bool)

    calc = PairwiseFeaturesCalculator(quantities=["m_t"], use_log=False, kinematics_dtype=torch.float64)
    m_t_sq = pair_matrix(calc, pt, eta, phi, energy, mask)[0][0, 0, 1, 0].item()

    # the phi of the batch is float32, so the exact value is of the float32 angles
    dphi = phi[0, 0].item() - phi[0, 1].item()
    exact = 2 * 70000.0 * 24000.0 * (1 - math.cos(dphi))
    assert m_t_sq == pytest.approx(exact, rel=1e-4)


def test_m2_of_a_light_pair_aligned_in_phi_in_float64() -> None:
    """Two electrons 0.001 apart in phi: a float32 cos(dphi) is a few roundings of cos near 1, 2 sin^2(dphi/2) is not."""
    mass = 0.51099895
    pt = torch.tensor([[50000.0, 40000.0]])
    eta = torch.tensor([[0.7, 0.7]])
    phi = torch.tensor([[1.0, 1.001]])
    mask = torch.zeros(1, 2, dtype=torch.bool)
    energy = derive_energy_from_mass(pt.double(), eta.double(), mass)

    calc = PairwiseFeaturesCalculator(quantities=["m2"], use_log=False, kinematics_dtype=torch.float64)
    m2 = pair_matrix(calc, pt, eta, phi, energy, mask)[0][0, 1, 0, 0].item()

    # the invariant mass of the sum in float64, of the float32 angles of the batch
    e = energy[0]
    px = pt[0].double() * torch.cos(phi[0].double())
    py = pt[0].double() * torch.sin(phi[0].double())
    pz = pt[0].double() * torch.sinh(eta[0].double())
    expected = (e.sum() ** 2 - px.sum() ** 2 - py.sum() ** 2 - pz.sum() ** 2).item()
    assert m2 == pytest.approx(expected, rel=1e-5)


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
    features, _ = pair_matrix(calc, pt, eta, phi, energy, mask)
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
# Fox-Wolfram kernels
# ===================================================================
@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_fox_wolfram_values(order: int) -> None:
    """`fw_l<order>` is `f = |p_i| |p_j| P_l(cos theta_ij)` of the momenta, stored as `sign(f) log(1 + |f|)`."""
    pt, eta, phi, energy, _ = _make_kinematics(B=2, N=5, dtype=torch.float64)
    calc = PairwiseFeaturesCalculator(quantities=[f"fw_l{order}"])
    features, _ = pair_matrix(calc, pt, eta, phi, energy, torch.zeros(2, 5, dtype=torch.bool))
    stored = features[..., 0].double()

    p = torch.stack([pt * torch.cos(phi), pt * torch.sin(phi), pt * torch.sinh(eta)], dim=-1)  # (B, N, 3)
    norm = p.norm(dim=-1)
    scale = norm.unsqueeze(2) * norm.unsqueeze(1)  # (B, N, N)
    legendre = torch.special.legendre_polynomial_p(p @ p.transpose(1, 2) / scale, order)

    torch.testing.assert_close(stored.sign() * torch.expm1(stored.abs()) / scale, legendre, atol=1e-5, rtol=0.0)


# ===================================================================
# PairwiseFeaturesEmbedder.forward - full pipeline output shape
# ===================================================================
def _random_bias(embedder: PairwiseFeaturesEmbedder, input_dim: int, b: int, n: int) -> torch.Tensor:
    """Return a one-layer embedder's bias for random `input_dim` features on every pair of `b` events of `n` tokens."""
    pairs = all_pairs(b, n)
    rows = torch.randn(len(pairs[0]), input_dim)
    bias = embedder(rows, torch.zeros(len(rows), dtype=torch.bool), *pairs, b, n)
    assert isinstance(bias, torch.Tensor)
    return bias


def test_85_embedder_full_pipeline_shape() -> None:
    """`(T, C)` rows of the pairs of `B` events of `N` tokens -> `(B, num_heads, N, N)`."""
    torch.manual_seed(42)
    input_dim = 4
    hidden_dim = 32
    num_heads = 8
    embedder = PairwiseFeaturesEmbedder(input_dim, hidden_dim, num_heads)
    embedder.eval()

    out = _random_bias(embedder, input_dim, B, N)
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
        input_norm=True,
    ).eval()

    out = _random_bias(embedder, 5, B, N)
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
                "input_norm": True,
                "per_layer_bias": True,
            }
        }
    )
    assert cfg is not None
    assert cfg.embedding_dim == 64
    assert cfg.depth == 3
    assert cfg.activation == "GeGLU"
    assert cfg.mult == 4.0
    assert cfg.dropout == 0.1
    assert cfg.norm_type == "RMSNorm"
    assert cfg.residual is False
    assert cfg.input_norm is True
    assert cfg.per_layer_bias is True


def test_pairwise_embedder_config_defaults() -> None:
    from seesawml.models.attention.particle_attention.config import _build_pairwise_embedder_config

    cfg = _build_pairwise_embedder_config({})
    assert cfg is not None
    assert cfg.embedding_dim is None
    assert cfg.depth == 2
    assert cfg.activation == "SwiGLU"
    assert cfg.mult == 2.0
    assert cfg.dropout == 0.0
    assert cfg.norm_type is None
    assert cfg.residual is True
    assert cfg.input_norm is True
    assert cfg.per_layer_bias is False
    assert cfg.per_layer_affine is False


def test_pairwise_embedder_config_per_layer_affine() -> None:
    """`per_layer_affine` parses, and combining it with `per_layer_bias` is rejected."""
    from seesawml.models.attention.particle_attention.config import _build_pairwise_embedder_config

    cfg = _build_pairwise_embedder_config({"pairwise_embedder": {"per_layer_affine": True}})
    assert cfg.per_layer_affine is True
    assert cfg.per_layer_bias is False

    with pytest.raises(ValueError, match="per_layer_affine"):
        _build_pairwise_embedder_config({"pairwise_embedder": {"per_layer_affine": True, "per_layer_bias": True}})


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
    features, pair_mask = pair_matrix(calc, pt, eta, phi, energy, mask)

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
    features, _ = pair_matrix(calc, pt, eta, phi, energy, mask)
    m2_diag = features[0, 0, 0, 0].item()
    assert abs(m2_diag) < 1e-6, f"Massless self-interaction m^2 should be ~0, got {m2_diag}"


def test_delta_r_symmetry() -> None:
    """delta_r matrix is symmetric: delta_r(i,j) = delta_r(j,i)."""
    torch.manual_seed(42)
    pt, eta, phi, energy, mask = _make_kinematics(B=2, N=4, dtype=torch.float64)
    mask[:] = False  # no masking for this test

    calc = PairwiseFeaturesCalculator(quantities=["delta_r"], use_log=False, epsilon=1e-10)
    features, _ = pair_matrix(calc, pt, eta, phi, energy, mask)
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
    features, _ = pair_matrix(calc, pt, eta, phi, energy, mask)
    m_t_sq = features[0, 0, 1, 0].item()

    assert abs(m_t_sq) < 1e-10, f"Collinear m_T^2 should be ~0, got {m_t_sq}"


# ===================================================================
# Pair rows: calculator
# ===================================================================
def _pair_calculator(quantities: list[str] | None = None) -> PairwiseFeaturesCalculator:
    return PairwiseFeaturesCalculator(quantities=quantities or ["delta_r", "kt", "z", "m2", "m_t"])


def _pairs(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Enumerate the real pairs of a `(B, N)` mask that pads each event at its end."""
    lens = (~mask).sum(dim=1)
    return enumerate_pairs(lens, int((lens * (lens + 1) // 2).sum()))


def test_pair_rows_shapes() -> None:
    """The calculator returns (T, C) rows and a (T,) mask, T = sum n_b (n_b + 1) / 2 over the real tokens."""
    torch.manual_seed(42)
    pt, eta, phi, energy, mask = _make_kinematics(B=3, N=6)  # the last of 6 tokens is padded: 5 real per event
    calc = _pair_calculator()

    pair_features, pair_mask = calc(pt, eta, phi, energy, mask, *_pairs(mask))

    num_pairs = 3 * (5 * 6 // 2)
    assert pair_features.shape == (num_pairs, 5)
    assert pair_mask.shape == (num_pairs,)
    assert pair_mask.dtype == torch.bool
    assert not pair_mask.any()


def test_pair_rows_require_met_and_ftag_inputs() -> None:
    """The MET and the ftag channels need their per-token inputs."""
    torch.manual_seed(42)
    pt, eta, phi, energy, mask = _make_kinematics(B=2, N=4)

    pairs = _pairs(mask)

    calc_met = PairwiseFeaturesCalculator(quantities=["delta_r"], met=METPairwiseFeatures(quantities=["cos_dphi"]))
    with pytest.raises(RuntimeError, match="met_features"):
        calc_met(pt, eta, phi, energy, mask, *pairs)

    calc_ftag = PairwiseFeaturesCalculator(quantities=["delta_r"], ftag=FTagPairwiseFeatures(quantities=["ftag_prod"]))
    with pytest.raises(RuntimeError, match="flavor"):
        calc_ftag(pt, eta, phi, energy, mask, *pairs)


# ===================================================================
# Pair rows: embedder
# ===================================================================
def _pair_embedder(
    input_dim: int, num_heads: int = 4, num_layers: int = 1, per_layer_affine: bool = False
) -> PairwiseFeaturesEmbedder:
    embedder = PairwiseFeaturesEmbedder(
        input_dim=input_dim,
        hidden_dim=16,
        num_heads=num_heads,
        num_layers=num_layers,
        dropout=0.0,
        input_norm=True,
        per_layer_affine=per_layer_affine,
    )
    # Random non-zero parameters, so a dropped channel cannot pass by accident.
    for parameter in embedder.parameters():
        nn.init.normal_(parameter, std=0.3)

    return embedder.eval()


def _biases(out: torch.Tensor | list[torch.Tensor]) -> list[torch.Tensor]:
    return out if isinstance(out, list) else [out]


def _pair_bias(
    embedder: PairwiseFeaturesEmbedder,
    calc: PairwiseFeaturesCalculator,
    pt: torch.Tensor,
    eta: torch.Tensor,
    phi: torch.Tensor,
    energy: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor | list[torch.Tensor]:
    """Build the pair bias as the model does: enumerate the real pairs, featurize them, embed them."""
    pairs = _pairs(mask)
    pair_features, pair_mask = calc(pt, eta, phi, energy, mask, *pairs)
    return embedder(pair_features, pair_mask, *pairs, mask.shape[0], mask.shape[1])


@pytest.mark.parametrize(("num_layers", "per_layer_affine"), [(1, False), (3, False), (3, True)])
def test_embedder_matches_the_matrix_on_real_pairs(num_layers: int, per_layer_affine: bool) -> None:
    """The bias of each pair of two real particles is that of its features embedded on their own (`matrix_bias`)."""
    torch.manual_seed(42)
    n = 6
    pt, eta, phi, energy, mask = _make_kinematics(B=3, N=n)
    mask[0, 3:] = True
    mask[1, 5] = True

    calc = _pair_calculator()
    embedder = _pair_embedder(len(calc.active_quantities), num_layers=num_layers, per_layer_affine=per_layer_affine)

    dense, dense_mask = pair_matrix(calc, pt, eta, phi, energy, mask)

    with torch.no_grad():
        expected = matrix_bias(embedder, dense)
        got = _biases(_pair_bias(embedder, calc, pt, eta, phi, energy, mask))

    assert len(got) == num_layers
    valid = (~dense_mask).unsqueeze(1)  # (B, 1, N, N)

    for reference, bias in zip(expected, got):
        assert bias.shape == (3, embedder.output_dim, n, n)
        # Both push identical rows through the same feed-forward stack, but a
        # different number of them, so the GEMM reduction order can move the
        # last bit. Agreement is to float32 precision, not bit-exact.
        torch.testing.assert_close(bias * valid, reference * valid, atol=1e-6, rtol=1e-5)
        # Padded pairs are never embedded, so they stay at zero. Embedded, they
        # would carry the stack's bias applied to zeroed features.
        assert torch.all(bias.masked_select(~valid.expand_as(bias)) == 0.0)
        assert reference.masked_select(~valid.expand_as(reference)).abs().max() > 0.0


def test_embedder_bias_is_symmetric() -> None:
    """The bias built from the lower triangle is mirrored, diagonal included."""
    torch.manual_seed(42)
    n = 7
    pt, eta, phi, energy, mask = _make_kinematics(B=2, N=n)
    mask[1, 4:] = True

    calc = _pair_calculator()
    embedder = _pair_embedder(len(calc.active_quantities))

    with torch.no_grad():
        bias = _pair_bias(embedder, calc, pt, eta, phi, energy, mask)

    assert isinstance(bias, torch.Tensor)
    torch.testing.assert_close(bias, bias.transpose(-1, -2), atol=0.0, rtol=0.0)
    # The diagonal carries the self-interaction features and must not be zero.
    assert bias.diagonal(dim1=-2, dim2=-1)[0].abs().max() > 0.0


@pytest.mark.parametrize("per_layer_affine", [False, True])
def test_embedder_gradients_match_the_matrix(per_layer_affine: bool) -> None:
    """Parameter gradients agree with `matrix_bias` under a valid-pair-only loss.

    Guards the diagonal in particular: the self-interaction rows are written
    into both triangles, and folding those two writes into one scatter would
    send their gradient back twice.
    """
    torch.manual_seed(42)
    n = 6
    pt, eta, phi, energy, mask = _make_kinematics(B=3, N=n)
    mask[0, 4:] = True

    calc = _pair_calculator()
    dense, dense_mask = pair_matrix(calc, pt, eta, phi, energy, mask)
    weight = (~dense_mask).unsqueeze(1).float()

    embedder = _pair_embedder(len(calc.active_quantities), num_layers=2, per_layer_affine=per_layer_affine)
    reference = _pair_embedder(len(calc.active_quantities), num_layers=2, per_layer_affine=per_layer_affine)
    reference.load_state_dict(embedder.state_dict())

    # One backward each: the per-layer biases share the feed-forward stack,
    # so their graph can only be walked once.
    for biases in (matrix_bias(reference, dense), _biases(_pair_bias(embedder, calc, pt, eta, phi, energy, mask))):
        torch.stack([(bias * weight).square().sum() for bias in biases]).sum().backward()

    for (name, expected), (_, got) in zip(reference.named_parameters(), embedder.named_parameters()):
        assert expected.grad is not None and got.grad is not None
        torch.testing.assert_close(got.grad, expected.grad, atol=1e-5, rtol=1e-4, msg=f"gradient mismatch for {name}")
        assert expected.grad.abs().max() > 0.0, f"{name} received no gradient, the test proves nothing"


def test_per_layer_affine_rescales_one_shared_head() -> None:
    """Layer `l` gets `scale[l] * U + shift[l]` of the shared head's bias `U`, on real pairs only."""
    torch.manual_seed(42)
    n = 6
    pt, eta, phi, energy, mask = _make_kinematics(B=3, N=n)
    mask[0, 3:] = True

    calc = _pair_calculator()
    affine = _pair_embedder(len(calc.active_quantities), num_layers=3, per_layer_affine=True)
    shared = _pair_embedder(len(calc.active_quantities))
    # same trunk and head, without the per-layer scalars
    shared.load_state_dict(affine.state_dict(), strict=False)

    with torch.no_grad():
        head_bias = _pair_bias(shared, calc, pt, eta, phi, energy, mask)
        biases = _biases(_pair_bias(affine, calc, pt, eta, phi, energy, mask))

    assert isinstance(head_bias, torch.Tensor)
    assert len(affine.head_projs) == 1
    assert len(biases) == 3
    real_pairs = ~(mask.unsqueeze(2) | mask.unsqueeze(1)).unsqueeze(1)  # (B, 1, N, N)

    for bias, scale, shift in zip(biases, affine.layer_scales, affine.layer_shifts, strict=True):
        expected = (head_bias * scale.view(1, -1, 1, 1) + shift.view(1, -1, 1, 1)) * real_pairs
        torch.testing.assert_close(bias, expected, atol=1e-6, rtol=1e-5)


def test_per_layer_affine_starts_as_the_shared_bias() -> None:
    """At initialisation every layer reproduces the shared bias, for two extra scalars per head and layer."""
    torch.manual_seed(42)
    pt, eta, phi, energy, mask = _make_kinematics(B=2, N=5)
    calc = _pair_calculator()
    input_dim = len(calc.active_quantities)

    shared = PairwiseFeaturesEmbedder(input_dim, hidden_dim=16, num_heads=8).eval()
    affine = PairwiseFeaturesEmbedder(input_dim, hidden_dim=16, num_heads=8, num_layers=8, per_layer_affine=True)
    affine.load_state_dict(shared.state_dict(), strict=False)
    affine.eval()

    shared_count = sum(p.numel() for p in shared.parameters())
    affine_count = sum(p.numel() for p in affine.parameters())
    assert affine_count - shared_count == 128

    with torch.no_grad():
        expected = _pair_bias(shared, calc, pt, eta, phi, energy, mask)
        biases = _biases(_pair_bias(affine, calc, pt, eta, phi, energy, mask))

    assert len(biases) == 8
    for bias in biases:
        torch.testing.assert_close(bias, expected, atol=0.0, rtol=0.0)


def test_per_layer_affine_keeps_the_autocast_dtype() -> None:
    """Under bf16 autocast the biases stay bf16. The fp32 scalars must not promote them, which doubles their memory."""
    torch.manual_seed(42)
    pt, eta, phi, energy, mask = _make_kinematics(B=2, N=5)
    calc = _pair_calculator()
    affine = _pair_embedder(len(calc.active_quantities), num_layers=3, per_layer_affine=True)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        biases = _biases(_pair_bias(affine, calc, pt, eta, phi, energy, mask))

    for bias in biases:
        assert bias.dtype == torch.bfloat16


def test_per_layer_affine_scalars_skip_weight_decay() -> None:
    """Weight decay would pull the scales to zero instead of one, so they must land in the no-decay group."""
    from seesawml.training.optimizers import split_no_decay_param_groups

    embedder = PairwiseFeaturesEmbedder(input_dim=5, hidden_dim=16, num_heads=4, num_layers=3, per_layer_affine=True)
    groups = split_no_decay_param_groups(embedder, weight_decay=0.01)

    no_decay_ids: set[int] = set()
    for group in groups:
        if group["weight_decay"] == 0.0:
            for parameter in group["params"]:
                no_decay_ids.add(id(parameter))

    affine_parameters = [*embedder.layer_scales, *embedder.layer_shifts]
    assert len(affine_parameters) == 6
    for parameter in affine_parameters:
        assert id(parameter) in no_decay_ids


@pytest.mark.parametrize(
    ("b", "n", "describe"),
    [
        (1, 1, "single particle"),
        (2, 4, "one event fully padded"),
        (3, 5, "one real particle per event"),
    ],
)
def test_embedder_edge_cases(b: int, n: int, describe: str) -> None:
    """Degenerate multiplicities still produce a finite, symmetric, masked bias."""
    torch.manual_seed(42)
    pt, eta, phi, energy, mask = _make_kinematics(B=b, N=n)

    mask[:] = False
    if describe == "one event fully padded":
        mask[0, :] = True
    elif describe == "one real particle per event":
        mask[:, 1:] = True

    calc = _pair_calculator()
    embedder = _pair_embedder(len(calc.active_quantities))

    with torch.no_grad():
        bias = _pair_bias(embedder, calc, pt, eta, phi, energy, mask)

    assert isinstance(bias, torch.Tensor)
    assert bias.shape == (b, embedder.output_dim, n, n)
    assert torch.isfinite(bias).all()
    torch.testing.assert_close(bias, bias.transpose(-1, -2), atol=0.0, rtol=0.0)

    if describe == "one event fully padded":
        assert torch.all(bias[0] == 0.0)


def test_embedder_of_an_event_without_tokens() -> None:
    """An event without tokens, as the one-event export sees it, gives an empty `(1, H, 0, 0)` bias."""
    calc = _pair_calculator()
    embedder = _pair_embedder(len(calc.active_quantities)).eval()
    empty = torch.zeros(1, 0)

    with torch.no_grad():
        bias = _pair_bias(embedder, calc, empty, empty, empty, empty, torch.zeros(1, 0, dtype=torch.bool))

    assert isinstance(bias, torch.Tensor)
    assert bias.shape == (1, embedder.output_dim, 0, 0)


@pytest.mark.parametrize("lens", [[3, 1, 5], [0, 2, 0, 4], [0, 0]], ids=["full", "empty-events", "nothing"])
def test_enumerate_pairs_matches_nonzero(lens: list[int]) -> None:
    """The enumeration yields exactly the lower-triangle pairs of each event's tokens, in `nonzero` order."""
    lens_t = torch.tensor(lens)
    n = max(lens)
    valid = torch.arange(n) < lens_t.unsqueeze(1)  # (B, n), each event's tokens first

    pair_valid = valid.unsqueeze(2) & valid.unsqueeze(1) & torch.ones(n, n, dtype=torch.bool).tril()
    expected = torch.nonzero(pair_valid)  # (T, 3) rows of (batch, row, col), row-major

    batch_idx, row_idx, col_idx = enumerate_pairs(lens_t, len(expected))

    assert torch.equal(torch.stack([batch_idx, row_idx, col_idx], dim=1), expected)


def test_enumerate_pairs_compiles_once_for_any_batch() -> None:
    """Under `dynamic=True` the batch size and the pair count stay symbolic: no recompile."""

    def pairs(lens: torch.Tensor, num_pairs: int) -> torch.Tensor:
        return torch.stack(enumerate_pairs(lens, num_pairs), dim=1)

    torch._dynamo.reset()
    compiled = torch.compile(pairs, dynamic=True, fullgraph=True, backend="eager")
    # all sizes distinct on the first call: dynamo gives equal sizes one shared symbol
    with torch._dynamo.config.patch(error_on_recompile=True):
        for b, n in ((3, 7), (4, 5), (2, 9)):
            lens = torch.randint(1, n + 1, (b,))
            num_pairs = int((lens * (lens + 1) // 2).sum())
            assert torch.equal(compiled(lens, num_pairs), pairs(lens, num_pairs))

    torch._dynamo.reset()


def test_embedder_under_torch_compile() -> None:
    """The compiled embedder matches eager across changing token and pair counts."""
    torch.manual_seed(42)
    calc = _pair_calculator()
    embedder = _pair_embedder(len(calc.active_quantities))
    compiled = torch.compile(embedder.forward, dynamic=True)

    for n in (5, 7):
        pt, eta, phi, energy, mask = _make_kinematics(B=2, N=n)
        mask[0, n - 1] = True
        pairs = _pairs(mask)
        pair_features, pair_mask = calc(pt, eta, phi, energy, mask, *pairs)

        with torch.no_grad():
            expected = embedder(pair_features, pair_mask, *pairs, 2, n)
            got = compiled(pair_features, pair_mask, *pairs, 2, n)

        torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-6)


def test_padded_pair_bias_does_not_reach_attention() -> None:
    """Zeroing padded pairs is inert: the kernels read only the pairs of each event.

    This is what makes skipping them safe, so it is pinned rather than assumed.
    """
    torch.manual_seed(42)
    b, n, heads, dim_head = 2, 6, 4, 8
    pt, eta, phi, energy, mask = _make_kinematics(B=b, N=n)
    mask[0, 4:] = True
    mask[1, 5] = True

    calc = _pair_calculator()
    embedder = _pair_embedder(len(calc.active_quantities), num_heads=heads)

    dense, dense_mask = pair_matrix(calc, pt, eta, phi, energy, mask)

    with torch.no_grad():
        dense_bias = matrix_bias(embedder, dense)[0]

    # Zero the padded pairs the way `forward` leaves them, changing nothing
    # else, so the comparison isolates those entries.
    padded = dense_mask.unsqueeze(1).expand_as(dense_bias)
    pair_bias = dense_bias.masked_fill(padded, 0.0)
    assert not torch.equal(dense_bias, pair_bias), "the two biases must differ at padded pairs"

    # the packed tokens of the two events, off CUDA the kernel is `math`
    attend = VarlenAttend(heads=heads, dim_head=dim_head).eval()
    q, k, v = torch.randn(3, 9, heads, dim_head)
    cu_seqlens = torch.tensor([0, 4, 9], dtype=torch.int32)

    with torch.no_grad():
        from_dense = attend(q, k, v, dim_head**-0.5, cu_seqlens, cu_seqlens, 5, 5, bias=dense_bias)
        from_pairs = attend(q, k, v, dim_head**-0.5, cu_seqlens, cu_seqlens, 5, 5, bias=pair_bias)

    torch.testing.assert_close(from_pairs, from_dense, atol=0.0, rtol=0.0)


def test_embedder_does_not_recompile_per_token_count() -> None:
    """The compiled graph count stays flat as the batch-max token count varies.

    The pair index comes from `arange` and integer math, so the token and pair
    counts stay symbolic. Were they specialized, every new batch-max sequence
    length would compile a fresh graph, and a varlen run would burn through
    `backbone.recompile_limit` and fall back to eager.
    """
    import torch._dynamo

    calc = _pair_calculator()
    embedder = _pair_embedder(len(calc.active_quantities))

    graphs = 0

    def counting_backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> object:
        nonlocal graphs
        graphs += 1
        return gm.forward

    torch._dynamo.reset()
    compiled = torch.compile(embedder.forward, dynamic=True, backend=counting_backend)

    token_counts = [6, 9, 5, 11, 7, 12, 8, 10]
    warmed_up = 0
    for seen, n in enumerate(token_counts, 1):
        pt, eta, phi, energy, mask = _make_kinematics(B=2, N=n)
        pairs = _pairs(mask)
        pair_features, pair_mask = calc(pt, eta, phi, energy, mask, *pairs)
        with torch.no_grad():
            compiled(pair_features, pair_mask, *pairs, 2, n)

        # dynamic shapes settle after the first couple of calls
        if seen == 3:
            warmed_up = graphs

    assert graphs == warmed_up, (
        f"compiled {graphs} graphs across {len(token_counts)} token counts ({warmed_up} after "
        "warmup): the token count is being specialized, so varlen batches will recompile forever"
    )


# ===================================================================
# log_kind: log (the ParT-paper transform) vs the default log1p
# ===================================================================
@pytest.mark.parametrize("kinematics", [["delta_r", "kt", "z", "m2", "m_t"]])
def test_log_kind_log_is_log_clamp_of_raw(kinematics: list[str]) -> None:
    """`log` channels equal `log(clamp(raw, eps))` of the untransformed features."""
    torch.manual_seed(42)
    pt, eta, phi, energy, mask = _make_kinematics(B=3, N=6)
    eps = 1e-6

    raw_calc = PairwiseFeaturesCalculator(quantities=kinematics, use_log=False, epsilon=eps)
    ln_calc = PairwiseFeaturesCalculator(quantities=kinematics, log_kind="log", epsilon=eps)

    pairs = _pairs(mask)
    raw, _ = raw_calc(pt, eta, phi, energy, mask, *pairs)
    ln_features, pair_mask = ln_calc(pt, eta, phi, energy, mask, *pairs)

    expected = torch.log(torch.clamp(raw, min=eps)).masked_fill(pair_mask.unsqueeze(-1), 0.0)
    torch.testing.assert_close(ln_features, expected, atol=0.0, rtol=0.0)


def test_log_kind_log_stretches_collinear_pairs() -> None:
    """A collinear pair gets a large negative `log(delta_r)` where `log1p` gives ~0."""
    pt = torch.tensor([[40.0, 60.0]])
    eta = torch.tensor([[1.0, 1.001]])
    phi = torch.tensor([[0.5, 0.5]])
    energy = pt * torch.cosh(eta)
    mask = torch.zeros(1, 2, dtype=torch.bool)

    ln_calc = PairwiseFeaturesCalculator(quantities=["delta_r"], log_kind="log")
    log1p_calc = PairwiseFeaturesCalculator(quantities=["delta_r"])

    ln_dr = pair_matrix(ln_calc, pt, eta, phi, energy, mask)[0][0, 0, 1, 0].item()
    log1p_dr = pair_matrix(log1p_calc, pt, eta, phi, energy, mask)[0][0, 0, 1, 0].item()

    assert ln_dr < -6.0, f"log(delta_r ~ 1e-3) should be ~ -6.9, got {ln_dr}"
    assert 0.0 < log1p_dr < 0.01, f"log1p leaves the collinear region ~linear, got {log1p_dr}"


def test_log_kind_does_not_touch_fox_wolfram() -> None:
    """The signed Fox-Wolfram kernels keep the signed `log1p` under `log`."""
    torch.manual_seed(42)
    pt, eta, phi, energy, mask = _make_kinematics(B=2, N=5)

    ln_calc = PairwiseFeaturesCalculator(quantities=["fw_l1", "fw_l2"], log_kind="log")
    log1p_calc = PairwiseFeaturesCalculator(quantities=["fw_l1", "fw_l2"])

    ln_fw, _ = pair_matrix(ln_calc, pt, eta, phi, energy, mask)
    log1p_fw, _ = pair_matrix(log1p_calc, pt, eta, phi, energy, mask)

    torch.testing.assert_close(ln_fw, log1p_fw, atol=0.0, rtol=0.0)


def test_log_kind_rejects_unknown_value() -> None:
    with pytest.raises(ValueError, match="log1p"):
        PairwiseFeaturesCalculator(quantities=["delta_r"], log_kind="log10")


def test_log_kind_parsed_from_yaml() -> None:
    """`particle_attention.log_kind` reaches the parsed config, defaulting to log1p."""
    from seesawml.models.attention.particle_attention.config import build_particle_attention

    entry = {
        "modality": "jet",
        "pt": "jet_pt",
        "eta": "jet_eta",
        "phi": "jet_phi",
        "energy": "jet_e",
        "quantities": ["delta_r"],
    }

    parsed = build_particle_attention({"particle_attention": {"modalities": [entry], "log_kind": "log"}}, {"jet": {}})
    assert parsed is not None and parsed.log_kind == "log"

    parsed = build_particle_attention({"particle_attention": {"modalities": [entry]}}, {"jet": {}})
    assert parsed is not None and parsed.log_kind == "log1p"


MASS_ENTRIES = [
    {"modality": "el", "pt": "el_pt", "eta": "el_eta", "phi": "el_phi", "rest_mass": "default", "quantities": ["m2"]},
    {"modality": "mu", "pt": "mu_pt", "eta": "mu_eta", "phi": "mu_phi", "rest_mass": 0.105658, "quantities": ["m2"]},
]


@pytest.mark.parametrize(("unit", "scale"), [("GeV", 1.0), ("gev", 1.0), ("MeV", 1.0e3), ("mev", 1.0e3)])
def test_momentum_unit_converts_the_rest_masses_into_the_units_of_the_fields(unit: str, scale: float) -> None:
    """The rest masses, `default` or a number, are in GeV and are computed with the momenta in `momentum_unit`."""
    from seesawml.models.attention.particle_attention.config import build_particle_attention

    parsed = build_particle_attention(
        {"particle_attention": {"modalities": MASS_ENTRIES, "momentum_unit": unit}}, {"el": {}, "mu": {}}
    )
    assert parsed is not None and parsed.momentum_unit == unit.lower()
    specs = parsed.as_dict()
    assert specs["el"].rest_mass == pytest.approx(0.000511 * scale)
    assert specs["mu"].rest_mass == pytest.approx(0.105658 * scale)


def test_momentum_unit_is_gev_by_default_and_warns_where_masses_are_used(caplog: pytest.LogCaptureFixture) -> None:
    """A config without `momentum_unit`, as every checkpoint before it, keeps its masses in GeV and is warned."""
    from seesawml.models.attention.particle_attention.config import build_particle_attention

    parsed = build_particle_attention({"particle_attention": {"modalities": MASS_ENTRIES}}, {"el": {}, "mu": {}})
    assert parsed is not None and parsed.momentum_unit == "gev"
    assert parsed.as_dict()["el"].rest_mass == pytest.approx(0.000511)
    assert "momentum_unit is not set" in caplog.text

    caplog.clear()
    jets = {
        "modality": "jet",
        "pt": "jet_pt",
        "eta": "jet_eta",
        "phi": "jet_phi",
        "energy": "jet_e",
        "quantities": ["m2"],
    }
    build_particle_attention({"particle_attention": {"modalities": [jets]}}, {"jet": {}})
    assert "momentum_unit" not in caplog.text  # no mass, nothing to warn about

    with pytest.raises(ValueError, match="momentum_unit must be one of"):
        build_particle_attention(
            {"particle_attention": {"modalities": MASS_ENTRIES, "momentum_unit": "keV"}}, {"el": {}, "mu": {}}
        )


@pytest.mark.parametrize(
    ("momentum_unit", "met_unit", "scale"),
    [("MeV", None, 1.0), ("MeV", "MeV", 1.0), ("MeV", "GeV", 1.0e3), ("mev", "gev", 1.0e3), ("GeV", "MeV", 1.0e-3)],
)
def test_met_unit_converts_the_met_column_into_the_momentum_unit(
    momentum_unit: str, met_unit: str | None, scale: float
) -> None:
    """`met_unit` is `momentum_unit` when not set, a GeV MET next to MeV momenta is scaled by 1000."""
    from seesawml.models.attention.particle_attention.config import build_particle_attention

    block: dict = {"modalities": MASS_ENTRIES, "momentum_unit": momentum_unit}
    if met_unit is not None:
        block["met_unit"] = met_unit

    parsed = build_particle_attention({"particle_attention": block}, {"el": {}, "mu": {}})
    assert parsed is not None and parsed.met_unit == (met_unit or momentum_unit).lower()
    assert parsed.met_scale == pytest.approx(scale)


def test_met_unit_is_validated() -> None:
    """A unit outside `MOMENTUM_UNITS` stops the parse, and a config built without `met_unit` keeps the MET as is."""
    from seesawml.models.attention.particle_attention.config import ParticleAttentionConfig, build_particle_attention

    with pytest.raises(ValueError, match="met_unit must be one of"):
        build_particle_attention(
            {"particle_attention": {"modalities": MASS_ENTRIES, "momentum_unit": "MeV", "met_unit": "keV"}},
            {"el": {}, "mu": {}},
        )

    with pytest.raises(ValueError, match="met_unit must be one of"):
        ParticleAttentionConfig(specs=[], met_unit="keV")

    assert ParticleAttentionConfig(specs=[], momentum_unit="mev").met_scale == 1.0


def _met_ln_m_t(
    phi: float, met_phi: float = 0.0, pt: float = 5.0e4, met: float = 8.0e4, **calculator: Any
) -> torch.Tensor:
    """`ln_m_t` of one particle at `phi` with the MET at `met_phi`."""
    from seesawml.models.attention.particle_attention.met import METParticleFeatureCalculator

    calc = METParticleFeatureCalculator(quantities=("ln_m_t",), **calculator)
    return calc(torch.tensor([[pt]]), torch.tensor([[phi]]), torch.tensor([met]), torch.tensor([met_phi]))


def test_met_ln_m_t_of_a_particle_close_to_the_met_in_phi_in_float64() -> None:
    """The float32 `1 - cos(dphi)` is zero at `dphi = 1e-4`, float64 kinematics keep the m_T as `2 sin^2(dphi / 2)`."""
    dphi = float(torch.tensor(1.0e-4))  # the float32 angle the calculator sees
    expected = 0.5 * math.log1p(4 * 5.0e4 * 8.0e4 * math.sin(0.5 * dphi) ** 2)  # m_T^2 = 40

    in_float32 = _met_ln_m_t(1.0e-4)
    in_float64 = _met_ln_m_t(1.0e-4, kinematics_dtype=torch.float64)

    assert in_float32.dtype == in_float64.dtype == torch.float32
    assert in_float32.item() == pytest.approx(0.0, abs=1.0e-6)  # clamped
    assert in_float64.item() == pytest.approx(expected, rel=1.0e-6)

    # away from the MET both agree
    assert _met_ln_m_t(1.0, kinematics_dtype=torch.float64).item() == pytest.approx(_met_ln_m_t(1.0).item(), rel=1e-6)


def test_met_ln_m_t_of_a_particle_across_the_phi_seam_in_float64() -> None:
    """The precise m_T takes the unwrapped `dphi`: a particle at `phi = 3` is 0.28 from a MET at `phi = -3`."""
    expected = 0.5 * math.log1p(4 * 5.0e4 * 8.0e4 * math.sin(3.0) ** 2)

    in_float64 = _met_ln_m_t(3.0, met_phi=-3.0, kinematics_dtype=torch.float64)
    assert in_float64.item() == pytest.approx(expected, rel=1e-6)
    assert in_float64.item() == pytest.approx(_met_ln_m_t(3.0, met_phi=-3.0).item(), rel=1e-6)


@pytest.mark.parametrize("kinematics_dtype", [torch.float32, torch.float64])
def test_met_ln_m_t_follows_log_kind(kinematics_dtype: torch.dtype) -> None:
    """`ln_m_t` is `0.5 log1p(m_T^2)` by default and `0.5 log(m_T^2)` with `log_kind: log`, clamped at `epsilon`."""
    # m_T^2 = 2 pt met (1 - cos(pi / 2)) = 2
    ln_m_t = _met_ln_m_t(0.5 * math.pi, pt=1.0, met=1.0, kinematics_dtype=kinematics_dtype)
    assert ln_m_t.item() == pytest.approx(0.5 * math.log(3.0), rel=1e-6)

    ln_m_t = _met_ln_m_t(0.5 * math.pi, pt=1.0, met=1.0, log_kind="log", kinematics_dtype=kinematics_dtype)
    assert ln_m_t.item() == pytest.approx(0.5 * math.log(2.0), rel=1e-6)

    # a particle along the MET has m_T = 0, `log` clamps it at 0.5 log(1e-6)
    ln_m_t = _met_ln_m_t(0.0, log_kind="log", kinematics_dtype=kinematics_dtype)
    assert ln_m_t.item() == pytest.approx(0.5 * math.log(1.0e-6), rel=1e-6)


def test_met_calculator_rejects_an_unknown_log_kind() -> None:
    from seesawml.models.attention.particle_attention.met import METParticleFeatureCalculator

    with pytest.raises(ValueError, match="log_kind must be 'log1p' or 'log'"):
        METParticleFeatureCalculator(log_kind="log10")


# ===================================================================
# _tril_row_col - the closed form of the lower-triangle pairs
# ===================================================================
@pytest.mark.parametrize("n", [0, 1, 2, 3, 7, 64, 129])
def test_tril_row_col_matches_torch(n: int) -> None:
    """The closed form behind `enumerate_pairs` reproduces `torch.tril_indices` exactly."""
    i, j = _tril_row_col(torch.arange(n * (n + 1) // 2))
    expected = torch.tril_indices(n, n, offset=0)

    assert i.dtype == expected.dtype
    assert torch.equal(i, expected[0])
    assert torch.equal(j, expected[1])


# ===================================================================
# Input norm: masked batch norm over the valid pairs
# ===================================================================
def _mev_pair_rows(n_pairs: int, seed: int) -> torch.Tensor:
    """`(T, 5)` rows shaped like JetClass `log` channels in MeV: offsets up to 15, spreads 1 to 5."""
    g = torch.Generator().manual_seed(seed)
    offsets = torch.tensor([-2.4, 6.3, -2.2, 15.3, 14.7])
    spreads = torch.tensor([1.7, 2.6, 1.0, 4.4, 5.3])
    return offsets + spreads * torch.randn(n_pairs, 5, generator=g)


def test_input_norm_standardises_the_valid_pairs_per_channel() -> None:
    """The first training batch sets the running statistics, so the trunk sees each channel
    z-scored over the valid pairs, and only over the pairs whose modalities enable the channel:
    masked rows and gated entries stay at zero and never enter the statistics."""
    n = 4096
    rows = _mev_pair_rows(n, seed=0)
    pair_mask = torch.zeros(n, dtype=torch.bool)
    pair_mask[:256] = True  # pairs with a padded token: zeroed rows
    rows[pair_mask] = 0.0
    gate = torch.ones(n, 5, dtype=torch.bool)
    gate[1024:2048, 4] = False  # a channel one modality pair does not enable
    rows[~gate] = 0.0

    embedder = PairwiseFeaturesEmbedder(input_dim=5, hidden_dim=16, num_heads=2, input_norm=True).train()
    norm = embedder.input_norm
    assert norm is not None
    keep = ~pair_mask.unsqueeze(-1) & gate
    out = norm(rows, keep)

    for c in range(5):
        live = out[keep[:, c], c]
        torch.testing.assert_close(live.mean(), torch.tensor(0.0), atol=1e-4, rtol=0)
        torch.testing.assert_close(live.std(unbiased=False), torch.tensor(1.0), atol=1e-3, rtol=0)
        expected = (rows[keep[:, c], c] - rows[keep[:, c], c].mean()) / rows[keep[:, c], c].std(unbiased=False)
        torch.testing.assert_close(live, expected, atol=1e-3, rtol=1e-3)
    assert torch.equal(out[~keep], torch.zeros(int((~keep).sum())))
    assert int(norm.num_batches_tracked) == 1

    # the bias at init is O(1) instead of O(3) with the raw MeV logs
    plain = PairwiseFeaturesEmbedder(input_dim=5, hidden_dim=16, num_heads=2, input_norm=False).eval()
    plain.load_state_dict(embedder.state_dict(), strict=False)
    with torch.no_grad():
        raw = plain.shared_lin(rows[~pair_mask])
        normed = embedder.shared_lin(out[~pair_mask])
    assert normed.pow(2).mean().sqrt() < raw.pow(2).mean().sqrt() / 2


def test_input_norm_evaluates_as_a_batch_norm() -> None:
    """In evaluation the kept entries get the batch norm of PyTorch, and the dropped ones give 0."""
    torch.manual_seed(0)
    norm = MaskedBatchNorm1d(3).eval()
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([0.5, 2.0, 3.0]))
        norm.bias.copy_(torch.tensor([-1.0, 0.5, 2.0]))
        norm.running_mean.copy_(torch.tensor([0.3, -0.2, 1.0]))
        norm.running_var.copy_(torch.tensor([1e-5, 0.5, 4.0]))  # the first is as small as `eps`

    rows = torch.randn(50, 3)
    keep = torch.rand(50, 3) > 0.3
    plain = F.batch_norm(rows, norm.running_mean, norm.running_var, norm.weight, norm.bias, eps=norm.eps)
    torch.testing.assert_close(norm(rows, keep), plain.masked_fill(~keep, 0.0))


def test_input_norm_trains_with_the_running_statistics() -> None:
    """Every training batch moves the running statistics (a cumulative average) and is then normalised
    with them, so a training and an evaluation forward of the same batch give the same output."""
    n = 2048
    first = _mev_pair_rows(n, seed=1)
    second = 5.0 + 2.0 * _mev_pair_rows(n, seed=2)
    keep = torch.ones(n, 5, dtype=torch.bool)

    norm = MaskedBatchNorm1d(5).train()
    norm(first, keep)
    trained = norm(second, keep)

    assert int(norm.num_batches_tracked) == 2
    torch.testing.assert_close(norm.running_mean, (first.mean(0) + second.mean(0)) / 2, atol=1e-4, rtol=1e-4)
    expected_var = (first.var(0, unbiased=False) + second.var(0, unbiased=False)) / 2
    torch.testing.assert_close(norm.running_var, expected_var, atol=1e-3, rtol=1e-4)

    # the second batch is not z-scored by its own statistics
    assert trained.mean(0).abs().min() > 0.3

    torch.testing.assert_close(trained, norm.eval()(second, keep))


def test_input_norm_keeps_the_statistics_of_a_channel_without_entries() -> None:
    """A batch in which every entry of a channel is masked has no statistics for it. The channel keeps its
    running statistics instead of moving them towards a mean and a variance of 0."""
    torch.manual_seed(1)
    keep = torch.ones(200, 2, dtype=torch.bool)
    norm = MaskedBatchNorm1d(2).train()
    norm(torch.randn(200, 2) * 3.0 + 5.0, keep)
    running_mean, running_var = norm.running_mean.clone(), norm.running_var.clone()

    # channel 1 has no entry in the second batch
    keep[:, 1] = False
    norm(torch.randn(200, 2) * 3.0 + 5.0, keep)

    assert torch.equal(norm.running_mean[1], running_mean[1])
    assert torch.equal(norm.running_var[1], running_var[1])
    assert not torch.equal(norm.running_mean[0], running_mean[0])


def test_input_norm_evaluates_with_the_running_statistics() -> None:
    """After training forwards the eval norm applies the running statistics: the bias of every
    real pair is that of its features embedded on their own (`matrix_bias`), gated channels included."""
    torch.manual_seed(7)
    n = 6
    pt, eta, phi, energy, mask = _make_kinematics(B=3, N=n)
    mask[0, 4:] = True
    mask[2, 5] = True
    calc = _pair_calculator()
    embedder = _pair_embedder(len(calc.active_quantities)).train()

    # a per-token modality gate: tokens 0 and 1 of every event do not enable the last channel
    per_token = torch.ones(3, n, 5, dtype=torch.bool)
    per_token[:, :2, 4] = False
    gate_dense = per_token.unsqueeze(2) | per_token.unsqueeze(1)

    pairs = _pairs(mask)
    gate_rows = per_token[pairs[0], pairs[1]] | per_token[pairs[0], pairs[2]]
    for _ in range(20):
        pair_features, pair_mask = calc(pt, eta, phi, energy, mask, *pairs)
        embedder(pair_features * gate_rows, pair_mask, *pairs, 3, n, channel_gate=gate_rows)
    norm = embedder.input_norm
    assert norm is not None
    assert int(norm.num_batches_tracked) == 20
    assert norm.running_mean.abs().max() > 0.5  # the statistics moved off their init

    embedder.eval()
    dense, dense_mask = pair_matrix(calc, pt, eta, phi, energy, mask)
    dense = dense * gate_dense
    with torch.no_grad():
        pair_features, pair_mask = calc(pt, eta, phi, energy, mask, *pairs)
        rows = embedder(pair_features * gate_rows, pair_mask, *pairs, 3, n, channel_gate=gate_rows)
        (expected,) = matrix_bias(embedder, dense, channel_gate=gate_dense)
    assert int(norm.num_batches_tracked) == 20  # eval does not touch the statistics

    valid = (~dense_mask).unsqueeze(1)
    torch.testing.assert_close(rows * valid, expected * valid, atol=1e-6, rtol=1e-5)


def test_input_norm_stays_with_sync_batchnorm() -> None:
    """`experiment_config.sync_batchnorm` replaces every batch norm of PyTorch by one that takes no mask."""
    model = torch.nn.Sequential(MaskedBatchNorm1d(3), torch.nn.BatchNorm1d(3))
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)

    assert isinstance(model[0], MaskedBatchNorm1d)
    assert isinstance(model[1], torch.nn.SyncBatchNorm)
