"""Triplet (rank-3) physics feature computation and embedding.

Provides:
- ``TripletFeaturesCalculator``: rank-3 physics features for particle triplets.
- ``TripletFeaturesEmbedder``: MLP embedding → per-head rank-3 bias (Conv1d).
- ``LinearTripletFeaturesEmbedder``: Fast Linear-based alternative.

Performance notes (vs. original implementation):
- m²_ijk computed from pairwise decomposition — avoids (B, N, N, N, 4) tensor
- Dalitz uses ``torch.minimum``/``torch.maximum`` — avoids ``torch.sort``
- ``LinearTripletFeaturesEmbedder`` uses ``nn.Linear`` (cuBLAS) instead of
  ``nn.Conv1d`` (cuDNN), ~5× faster for pointwise (kernel_size=1) operations
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from seesawml.models.transformers.rank3_attention.kinematic_utils import (
    compute_4momenta,
    compute_pairwise_invariant_mass_sq,
    log1p_clamp,
    signed_log1p,
)
from seesawml.models.masked_batchnorm import MaskedBatchNorm1d
from seesawml.models.transformers.part.pairwise_features import PairwiseFeaturesEmbeddingModule


class TripletFeaturesCalculator(nn.Module):
    """Compute rank-3 physics features for all particle triplets.

    Available quantities:

    - ``ln_m_ijk``: log triplet invariant mass ``0.5 * ln(1 + max(m²_ijk, ε))``
    - ``dalitz_1``, ``dalitz_2``: sorted Dalitz variables ``m²_ij / m²_ijk``
    - ``stp``: scalar triple product ``ε_{μνρσ} p^μ_i p^ν_j p^ρ_k n^σ``
      (parity-odd, beam axis n = ẑ)
    - ``helicity_angle``: ``cos θ_h`` of particle *j* in the (j,k) rest frame
      relative to the P_ijk direction

    Input: ``pt, eta, phi, energy`` each ``(B, N)``; ``mask (B, N)`` True=padded.
    Output: ``(B, N, N, N, C)`` features, ``(B, N, N, N)`` mask.
    """

    AVAILABLE = (
        "ln_m_ijk",
        "dalitz_1",
        "dalitz_2",
        "stp",
        "helicity_angle",
    )

    def __init__(
        self,
        quantities: tuple[str, ...] | list[str] | None = None,
        epsilon: float = 1e-6,
    ) -> None:
        super().__init__()
        if quantities is None:
            quantities = self.AVAILABLE
        for q in quantities:
            if q not in self.AVAILABLE:
                raise ValueError(f"Unknown triplet quantity '{q}'. Available: {self.AVAILABLE}")
        self.quantities = tuple(quantities)
        self.epsilon = epsilon

    @property
    def feature_dim(self) -> int:
        return len(self.quantities)

    @torch.no_grad()
    def forward(
        self,
        pt: Tensor,
        eta: Tensor,
        phi: Tensor,
        energy: Tensor,
        mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Compute triplet features.

        Parameters
        ----------
        pt, eta, phi, energy : Tensor
            Shape ``(B, N)``.
        mask : Tensor
            Shape ``(B, N)`` bool, ``True`` = padded.

        Returns
        -------
        features : Tensor
            Shape ``(B, N, N, N, C)``.
        triplet_mask : Tensor
            Shape ``(B, N, N, N)`` bool, ``True`` = any index padded.

        """
        B, N = pt.shape
        eps = self.epsilon

        # --- Pairwise quantities ---
        p4 = compute_4momenta(pt, eta, phi, energy)  # (B, N, 4)
        m2_ij = compute_pairwise_invariant_mass_sq(p4)  # (B, N, N)
        # Individual particle mass²: m²_i = E² - |p|²
        m2_i = p4[..., 0].square() - p4[..., 1].square() - p4[..., 2].square() - p4[..., 3].square()  # (B, N)
        # Triplet mass² from pairwise decomposition:
        #   m²_ijk = m²_ij + m²_ik + m²_jk - m²_i - m²_j - m²_k
        # All O(N²) or O(N) terms broadcast to (B, N, N, N).
        # NO (B, N, N, N, 4) intermediate!
        m2_ijk = (
            m2_ij[:, :, :, None]  # m²(i,j) broadcast over k
            + m2_ij[:, :, None, :]  # m²(i,k) broadcast over j
            + m2_ij[:, None, :, :]  # m²(j,k) broadcast over i
            - m2_i[:, :, None, None]  # m²_i
            - m2_i[:, None, :, None]  # m²_j
            - m2_i[:, None, None, :]  # m²_k
        )  # (B, N, N, N)

        # --- Triplet mask ---
        # True if any index is padded OR any two indices match.
        triplet_mask = mask[:, :, None, None] | mask[:, None, :, None] | mask[:, None, None, :]
        idx = torch.arange(N, device=pt.device)
        diag_mask = (
            (idx[:, None, None] == idx[None, :, None])  # i == j
            | (idx[:, None, None] == idx[None, None, :])  # i == k
            | (idx[None, :, None] == idx[None, None, :])  # j == k
        )
        triplet_mask = triplet_mask | diag_mask[None]  # broadcast over B

        # --- Compute requested features ---
        computed: list[Tensor] = []
        _dalitz: tuple[Tensor, Tensor] | None = None
        _stp: Tensor | None = None
        _helicity: Tensor | None = None

        for q in self.quantities:
            if q == "ln_m_ijk":
                computed.append(0.5 * log1p_clamp(m2_ijk, eps))

            elif q in ("dalitz_1", "dalitz_2"):
                if _dalitz is None:
                    _dalitz = self._compute_dalitz(m2_ij, m2_ijk)
                computed.append(_dalitz[0] if q == "dalitz_1" else _dalitz[1])

            elif q == "stp":
                if _stp is None:
                    _stp = self._compute_stp(p4)
                computed.append(_stp)

            elif q == "helicity_angle":
                if _helicity is None:
                    _helicity = self._compute_helicity_angle(p4, eps)
                computed.append(_helicity)

        features = torch.stack(computed, dim=-1)  # (B, N, N, N, C)
        features = features.masked_fill(triplet_mask.unsqueeze(-1), 0.0)

        return features, triplet_mask

    @staticmethod
    def _compute_dalitz(m2_ij: Tensor, m2_ijk: Tensor) -> tuple[Tensor, Tensor]:
        """Sorted Dalitz variables via min/max (no ``torch.sort``, no ``torch.stack``).

        For 3 values, sorting via elementwise min/max/sum is ~3× faster
        than ``torch.sort`` which invokes a full radix sort kernel.
        """
        m2_safe = m2_ijk.clamp(min=1.0)  # at least 1 GeV²

        # Three ratios via broadcast — no .expand_as(), no torch.stack
        r_ij = (m2_ij[:, :, :, None] / m2_safe).clamp(0.0, 1.0)
        r_ik = (m2_ij[:, :, None, :] / m2_safe).clamp(0.0, 1.0)
        r_jk = (m2_ij[:, None, :, :] / m2_safe).clamp(0.0, 1.0)

        # Sort 3 values: min, mid, max via elementwise ops
        min_r = torch.minimum(r_ij, torch.minimum(r_ik, r_jk))
        max_r = torch.maximum(r_ij, torch.maximum(r_ik, r_jk))
        mid_r = r_ij + r_ik + r_jk - min_r - max_r

        return min_r, mid_r  # dalitz_1 = smallest, dalitz_2 = middle

    @staticmethod
    def _compute_stp(p4: Tensor) -> Tensor:
        """Scalar triple product: ε_{μνρσ} p^μ_i p^ν_j p^ρ_k n^σ.

        With beam axis n = (0, 0, 0, 1) in (E, px, py, pz) convention,
        this is the 3×3 determinant of the (E, px, py) components:

        .. math::

            \\det \\begin{pmatrix} E_i & px_i & py_i \\\\
            E_j & px_j & py_j \\\\ E_k & px_k & py_k \\end{pmatrix}

        Antisymmetric under j ↔ k (parity-odd).  Transformed via
        ``signed_log1p`` to compress GeV³ dynamic range.
        """
        E = p4[..., 0]  # (B, N)
        px = p4[..., 1]
        py = p4[..., 2]

        # Broadcast to (B, N_i, N_j, N_k)
        E_i, px_i, py_i = E[:, :, None, None], px[:, :, None, None], py[:, :, None, None]
        E_j, px_j, py_j = E[:, None, :, None], px[:, None, :, None], py[:, None, :, None]
        E_k, px_k, py_k = E[:, None, None, :], px[:, None, None, :], py[:, None, None, :]

        # Cofactor expansion along first row
        det = E_i * (px_j * py_k - py_j * px_k) - px_i * (E_j * py_k - py_j * E_k) + py_i * (E_j * px_k - px_j * E_k)
        return signed_log1p(det)

    @staticmethod
    def _compute_helicity_angle(p4: Tensor, eps: float) -> Tensor:
        """Lorentz-invariant helicity angle of particle j in the (j,k) rest frame.

        For triplet (i, j, k):

        1. Compute P_jk = p_j + p_k
        2. Boost p_j into the P_jk rest frame → p'_j
        3. Boost p_i into the P_jk rest frame → p'_i
        4. cos θ_h = angle between p'_j and p'_i

        In the P_jk rest frame, p'_j + p'_k = 0, so the spatial part of
        P_ijk = p_i + p_j + p_k equals p'_i. Using p'_i as the reference
        direction (instead of lab-frame P_ijk) makes the result Lorentz-
        invariant.

        This encodes spin correlations of the (j,k) pair — the pair that
        rank-3 attention weights over.
        """
        E = p4[..., 0]  # (B, N)
        px = p4[..., 1]
        py = p4[..., 2]
        pz = p4[..., 3]

        # --- P_jk 4-momenta: (B, N_j, N_k) ---
        E_jk = E[:, :, None] + E[:, None, :]
        px_jk = px[:, :, None] + px[:, None, :]
        py_jk = py[:, :, None] + py[:, None, :]
        pz_jk = pz[:, :, None] + pz[:, None, :]

        # Boost velocity β = p⃗_jk / E_jk  (boost INTO P_jk rest frame)
        E_jk_safe = E_jk.clamp(min=eps)
        beta_x = px_jk / E_jk_safe
        beta_y = py_jk / E_jk_safe
        beta_z = pz_jk / E_jk_safe
        beta_sq = (beta_x.square() + beta_y.square() + beta_z.square()).clamp(min=eps * eps)

        # γ = 1 / √(1 - β²)
        gamma = (1.0 - beta_sq).clamp(min=eps * eps).rsqrt()

        # --- Boost p_j into (j,k) rest frame → p'_j ---
        # p_j: (B, N_j) → (B, N_j, 1) for broadcasting with k-dim
        pj_x = px[:, :, None]
        pj_y = py[:, :, None]
        pj_z = pz[:, :, None]
        Ej = E[:, :, None]

        pj_dot_beta = pj_x * beta_x + pj_y * beta_y + pj_z * beta_z
        coeff_j = (gamma - 1.0) / beta_sq * pj_dot_beta - gamma * Ej

        pj_bx = pj_x + beta_x * coeff_j  # (B, N_j, N_k)
        pj_by = pj_y + beta_y * coeff_j
        pj_bz = pj_z + beta_z * coeff_j

        # |p'_j| in rest frame
        p_boosted_mag = (pj_bx.square() + pj_by.square() + pj_bz.square()).clamp(min=eps * eps).sqrt()

        # --- cos θ_h via scalar-product decomposition ---
        # We need p'_j · p'_i and |p'_i|, where p'_i is p_i boosted into
        # the P_jk rest frame.  Instead of materialising the full (B,N,N,N,3)
        # boosted vectors, we decompose the dot products:
        #
        #   p'_a = p_a + β·[(γ-1)/β²·(p_a·β) - γ·E_a]
        #
        #   p'_j · p'_i = (p_j + β·c_j) · (p_i + β·c_i)
        #               = p_j·p_i + c_j·(β·p_i) + c_i·(β·p_j) + c_j·c_i·β²
        #
        # where c_a = (γ-1)/β²·(p_a·β) - γ·E_a is a scalar per (a, j, k).

        # Boost coefficient for particle i: c_i = (γ-1)/β²·(p_i·β) - γ·E_i
        # Output shape: (B, Ni, Nj, Nk) — β is (B, Nj, Nk) from the (j,k) pair.
        pi_dot_beta = (
            px[:, :, None, None] * beta_x[:, None, :, :]
            + py[:, :, None, None] * beta_y[:, None, :, :]
            + pz[:, :, None, None] * beta_z[:, None, :, :]
        )  # (B, Ni, Nj, Nk)
        gm1_over_b2 = (gamma[:, None, :, :] - 1.0) / beta_sq[:, None, :, :]
        coeff_i = gm1_over_b2 * pi_dot_beta - gamma[:, None, :, :] * E[:, :, None, None]

        # Broadcast boost coefficient for particle j: (B, Nj, Nk) → (B, 1, Nj, Nk)
        cj = coeff_j[:, None, :, :]
        ci = coeff_i

        # p'_j · p'_i via expansion of the boost formula:
        #   p'_a = p_a + β·c_a, so p'_j·p'_i = p_j·p_i + c_j(β·p_i) + c_i(β·p_j) + c_j·c_i·β²
        #
        # Lab-frame p_j · p_i:  j-index → dim 2, i-index → dim 1
        lab_dot_ji = (
            px[:, None, :, None] * px[:, :, None, None]
            + py[:, None, :, None] * py[:, :, None, None]
            + pz[:, None, :, None] * pz[:, :, None, None]
        )  # (B, Ni, Nj, Nk)

        # β · p_j = pj_dot_beta: (B, Nj, Nk) → (B, 1, Nj, Nk)
        pj_dot_beta_broad = pj_dot_beta[:, None, :, :]

        dot = lab_dot_ji + cj * pi_dot_beta + ci * pj_dot_beta_broad + cj * ci * beta_sq[:, None, :, :]

        # |p'_i|² = |p_i|² + 2·c_i·(β·p_i) + c_i²·β²
        pi_sq = (px.square() + py.square() + pz.square())[:, :, None, None]
        pi_boosted_mag = (
            (pi_sq + 2.0 * ci * pi_dot_beta + ci.square() * beta_sq[:, None, :, :]).clamp(min=eps * eps).sqrt()
        )  # (B, Ni, Nj, Nk)

        cos_theta_h = dot / (p_boosted_mag[:, None, :, :] * pi_boosted_mag + eps)
        return cos_theta_h.clamp(-1.0, 1.0)


class TripletFeaturesEmbedder(nn.Module):
    """Embed triplet features into per-head rank-3 attention biases.

    Flattens ``(B, N, N, N, C)`` → ``(B, C, N³)`` for Conv1d processing,
    then reshapes back to ``(B, H, N, N, N)``.

    .. note::

        Prefer :class:`LinearTripletFeaturesEmbedder` for new models — it
        uses ``nn.Linear`` (cuBLAS) instead of ``nn.Conv1d`` (cuDNN) and is
        ~20% faster for the same architecture.
    """

    def __init__(
        self,
        input_dim: int,
        embed_dims: tuple[int, ...],
        activation: str = "GELU",
    ) -> None:
        super().__init__()
        self.embed = PairwiseFeaturesEmbeddingModule(
            input_dim=input_dim,
            embed_dims=embed_dims,
            activation=activation,
            input_bn=True,
        )
        self.output_dim = embed_dims[-1]

    def forward(self, features: Tensor, triplet_mask: Tensor, chunk_size: int = 256) -> Tensor:
        """Embed triplet features.

        Parameters
        ----------
        features : Tensor
            Shape ``(B, N, N, N, C)``.
        triplet_mask : Tensor
            Shape ``(B, N, N, N)`` bool, ``True`` = padded.
        chunk_size : int
            Max batch size per chunk to avoid OOM on the ``(B, hidden, N³)``
            intermediates.  Set to 0 to disable chunking.

        Returns
        -------
        Tensor
            Shape ``(B, H, N, N, N)`` per-head bias.

        """
        B, N = features.shape[0], features.shape[1]
        C = features.shape[-1]

        # Flatten spatial dims: (B, N³, C) → (B, C, N³)
        x = features.reshape(B, N * N * N, C).permute(0, 2, 1)
        flat_mask = triplet_mask.reshape(B, N * N * N)

        if chunk_size <= 0 or chunk_size >= B:
            x = self.embed(x, flat_mask)  # (B, H, N³)
        else:
            # Process in chunks to keep memory bounded
            chunks = []
            for start in range(0, B, chunk_size):
                end = min(start + chunk_size, B)
                chunks.append(self.embed(x[start:end], flat_mask[start:end]))
            x = torch.cat(chunks, dim=0)

        bias = x.reshape(B, self.output_dim, N, N, N)
        bias = bias.masked_fill(triplet_mask.unsqueeze(1), 0.0)

        return bias


def _get_activation(name: str) -> nn.Module:
    """Return activation module by name."""
    return getattr(nn, name)()


class LinearTripletFeaturesEmbedder(nn.Module):
    """Fast Linear-based embedder for triplet features.

    Uses ``nn.Linear`` (cuBLAS, ~20% faster than Conv1d for pointwise ops)
    with ``nn.BatchNorm1d`` for input normalisation.  Operates in
    channels-last ``(B*N³, C)`` format throughout, avoiding the permute
    needed by the Conv1d path.

    Parameters
    ----------
    input_dim : int
        Number of input feature channels.
    hidden_dim : int
        Hidden layer width.  For 6 input features → 4 heads, ``16``–``32``
        is sufficient (original used 64 which is overkill).
    num_heads : int
        Output dimension = number of attention heads.
    activation : str
        Activation function name (``nn`` module attribute).
    input_bn : bool
        Apply MaskedBatchNorm1d to raw features before the MLP.

    """

    def __init__(
        self,
        input_dim: int,
        num_heads: int,
        hidden_dim: int = 32,
        activation: str = "GELU",
        input_bn: bool = True,
    ) -> None:
        super().__init__()
        self.output_dim = num_heads

        self.input_bn = MaskedBatchNorm1d(input_dim) if input_bn else None
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.hidden_bn = MaskedBatchNorm1d(hidden_dim)
        self.activation = _get_activation(activation)
        self.linear2 = nn.Linear(hidden_dim, num_heads)

    def _apply_net(self, x: Tensor, valid_mask: Tensor) -> Tensor:
        """Run through MLP with masked batch norms."""
        if self.input_bn is not None:
            x = self.input_bn(x, valid_mask)
        x = self.linear1(x)
        x = self.hidden_bn(x, valid_mask)
        x = self.activation(x)
        return self.linear2(x)

    def forward(self, features: Tensor, triplet_mask: Tensor, chunk_size: int = 256) -> Tensor:
        """Embed triplet features.

        Parameters
        ----------
        features : Tensor
            Shape ``(B, N, N, N, C)``.
        triplet_mask : Tensor
            Shape ``(B, N, N, N)`` bool, ``True`` = padded.
        chunk_size : int
            Max batch size per chunk for memory control.

        Returns
        -------
        Tensor
            Shape ``(B, H, N, N, N)`` per-head bias.

        """
        B, N = features.shape[0], features.shape[1]
        H = self.output_dim

        # Flatten: (B, N, N, N, C) → (B*N³, C)
        x = features.reshape(B * N * N * N, features.shape[-1])
        flat_mask = triplet_mask.reshape(B * N * N * N)

        # Validity mask for MaskedBatchNorm1d: (B*N³, 1), 1.0 = valid, 0.0 = padded
        valid_mask = (~flat_mask).unsqueeze(-1).float()

        if chunk_size <= 0 or chunk_size >= B:
            x = self._apply_net(x, valid_mask)
        else:
            # Chunk over batch dim to bound memory
            L = N * N * N
            chunks = []
            for start in range(0, B, chunk_size):
                end = min(start + chunk_size, B)
                sl = slice(start * L, end * L)
                chunks.append(self._apply_net(x[sl], valid_mask[sl]))
            x = torch.cat(chunks, dim=0)

        # Reshape: (B*N³, H) → (B, H, N, N, N)
        bias = x.reshape(B, N, N, N, H).permute(0, 4, 1, 2, 3)
        bias = bias.masked_fill(triplet_mask.unsqueeze(1), 0.0)

        return bias
