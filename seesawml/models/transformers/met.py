from __future__ import annotations

import torch
from torch import nn

from seesawml.models.transformers.config import METConfig, METFeatureSpec  # noqa: F401
from seesawml.models.transformers.pairwise_features import (
    ParticleFeatureCalculator,
    PairwiseFeaturesEmbeddingModule,
)


class METParticleFeatureCalculator(ParticleFeatureCalculator):
    """Compute MET-particle features for each particle.

    For each particle i with (pT_i, phi_i) and MET with (pT_miss, phi_miss),
    computes a configurable set of features capturing the angular and momentum
    relationship between each particle and the missing transverse energy.

    Available quantities:
        - cos_dphi:  cos(dphi) -- even component, bounded [-1, 1]
        - sin_dphi:  sin(dphi) -- odd component, preserves sign, bounded [-1, 1]
        - ln_m_t:    ln(m_T) = 0.5 * ln(m_T^2) -- transverse mass (log-clamped)
    """

    AVAILABLE_QUANTITIES = ("cos_dphi", "sin_dphi", "ln_m_t")
    DEFAULT_QUANTITIES = ("cos_dphi", "sin_dphi", "ln_m_t")

    def __init__(
        self,
        quantities: tuple[str, ...] | list[str] | None = None,
        epsilon: float = 1e-6,
    ) -> None:
        super().__init__(epsilon=epsilon)

        if quantities is None:
            quantities = self.DEFAULT_QUANTITIES

        for q in quantities:
            if q not in self.AVAILABLE_QUANTITIES:
                raise ValueError(f"Unknown MET quantity '{q}'. Available: {self.AVAILABLE_QUANTITIES}")
        self.quantities = tuple(quantities)

    @property
    def feature_dim(self) -> int:
        return len(self.quantities)

    @torch.no_grad()
    def forward(
        self,
        particle_pt: torch.Tensor,
        particle_phi: torch.Tensor,
        met_pt: torch.Tensor,
        met_phi: torch.Tensor,
    ) -> torch.Tensor:
        """Compute MET-particle features.

        Parameters
        ----------
        particle_pt : torch.Tensor
            Particle transverse momentum, shape (B, N).
        particle_phi : torch.Tensor
            Particle azimuthal angle, shape (B, N).
        met_pt : torch.Tensor
            MET magnitude, shape (B,) or (B, 1).
        met_phi : torch.Tensor
            MET azimuthal angle, shape (B,) or (B, 1).

        Returns
        -------
        torch.Tensor
            MET-particle features, shape (B, N, len(quantities)).
        """
        if met_pt.dim() == 1:
            met_pt = met_pt.unsqueeze(1)
        if met_phi.dim() == 1:
            met_phi = met_phi.unsqueeze(1)

        # dphi wrapped to [-pi, pi] (sign preserved)
        delta_phi = self._wrap_delta_phi(particle_phi - met_phi)

        # Pre-compute intermediates only when needed
        needs_cos = "cos_dphi" in self.quantities or "ln_m_t" in self.quantities
        cos_dphi = torch.cos(delta_phi) if needs_cos else None

        computed: list[torch.Tensor] = []
        for q in self.quantities:
            if q == "cos_dphi":
                computed.append(cos_dphi)  # type: ignore[arg-type]
            elif q == "sin_dphi":
                computed.append(torch.sin(delta_phi))
            elif q == "ln_m_t":
                m_t_sq = 2 * particle_pt * met_pt * (1 - cos_dphi)  # type: ignore[operator]
                computed.append(0.5 * self._log1p_clamp(m_t_sq))

        return torch.stack(computed, dim=-1)


class METFeatureEmbedder(nn.Module):
    """Embed MET-particle features into per-particle representations.

    Takes MET-particle features v_i of shape (B, N, C) and produces embeddings
    of shape (B, N, D) that can be added to particle embeddings.

    Delegates to PairwiseFeaturesEmbeddingModule (Conv1d-based) for consistent
    architecture with the particle-particle pairwise path, avoiding repeated
    permutations between (B, N, C) and (B, C, N) layouts.
    """

    def __init__(
        self,
        input_dim: int = 5,
        embed_dims: tuple[int, ...] = (64, 64),
        output_dim: int | None = None,
        activation: str = "GELU",
        input_bn: bool = True,
    ) -> None:
        """Initialize MET feature embedder.

        Parameters
        ----------
        input_dim : int
            Number of MET-particle features.
        embed_dims : tuple[int, ...]
            Hidden layer dimensions for the Conv1d embedding network.
        output_dim : int | None
            Output dimension. If None, uses last embed_dim.
        activation : str
            Activation function between layers.
        input_bn : bool
            Whether to apply batch normalization to input.
        """
        super().__init__()

        if len(embed_dims) == 0:
            raise ValueError("embed_dims must contain at least one dimension.")

        self.output_dim = output_dim if output_dim is not None else embed_dims[-1]

        self.embed = PairwiseFeaturesEmbeddingModule(
            input_dim=input_dim,
            embed_dims=embed_dims,
            activation=activation,
            input_bn=input_bn,
        )

        # Final projection to output_dim if different from last hidden (no BN/Act)
        self.final_proj: nn.Conv1d | None = None
        if embed_dims[-1] != self.output_dim:
            self.final_proj = nn.Conv1d(embed_dims[-1], self.output_dim, kernel_size=1)

    def forward(self, features: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Embed MET-particle features.

        MET is always valid, but padded particles are excluded from
        batch normalization statistics via the mask.

        Parameters
        ----------
        features : torch.Tensor
            MET-particle features, shape (B, N, C).
        mask : torch.Tensor | None
            Boolean mask where True indicates padded particles, shape (B, N).
            If provided, padded particles are excluded from BN statistics.

        Returns
        -------
        torch.Tensor
            Embedded features, shape (B, N, output_dim).
        """
        # (B, N, C) -> (B, C, N) for Conv1d path
        x = features.permute(0, 2, 1)

        # PairwiseFeaturesEmbeddingModule handles mask inversion (True=padded -> True=valid)
        x = self.embed(x, mask)

        if self.final_proj is not None:
            x = self.final_proj(x)

        # (B, C_out, N) -> (B, N, C_out)
        return x.permute(0, 2, 1)


class METPairwiseBias(nn.Module):
    """Compute MET-based pairwise attention bias from raw MET-particle features.

    For each pair of particles (i, j), forms pair features from their raw
    MET-particle quantities (cos_dphi, sin_dphi, ln_m_t) and embeds them
    into per-head attention biases via Conv1d -- matching the ParT pattern
    used for particle-particle pairwise features.

    Modes:
        asymmetric: b_ij = Embed([f_i; f_j])  -- b_ij != b_ji in general
        symmetric:  b_ij = Embed(f_i + f_j, |f_i - f_j|)  -- b_ij = b_ji exactly

    Uses the same BN + Conv1d embedding pattern as the particle-particle
    pairwise path (PairwiseFeaturesEmbeddingModule) for consistent scale
    control: InputBN -> [Conv1d -> BN -> GELU] x layers.
    """

    def __init__(
        self,
        input_dim: int,
        num_heads: int,
        hidden_dim: int = 32,
        symmetric: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_heads = num_heads
        self.symmetric = symmetric
        self.onnx_compatible = False

        self.embed = PairwiseFeaturesEmbeddingModule(
            input_dim=2 * input_dim,
            embed_dims=(hidden_dim, num_heads),
            activation="GELU",
            input_bn=True,
        )

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Compute MET pairwise attention bias.

        Parameters
        ----------
        features : torch.Tensor
            Raw MET-particle features, shape (B, N, C).
        mask : torch.Tensor
            Boolean mask where True indicates padded particles, shape (B, N).

        Returns
        -------
        torch.Tensor
            Pairwise bias, shape (B, H, N, N).
        """
        if self.symmetric and not self.onnx_compatible:
            return self._forward_triangular(features, mask)
        else:
            return self._forward_full_matrix(features, mask)

    def _forward_full_matrix(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Full NxN computation (asymmetric mode or ONNX export)."""
        b, n, c = features.shape

        f_i = features.unsqueeze(2).expand(b, n, n, c)
        f_j = features.unsqueeze(1).expand(b, n, n, c)

        if self.symmetric:
            pair_features = torch.cat([f_i + f_j, (f_i - f_j).abs()], dim=-1)
        else:
            pair_features = torch.cat([f_i, f_j], dim=-1)

        pair_features = pair_features.reshape(b, n * n, 2 * c).permute(0, 2, 1)

        pair_mask = (mask.unsqueeze(1) | mask.unsqueeze(2)).reshape(b, n * n)

        bias = self.embed(pair_features, pair_mask)  # (B, H, N*N)

        bias = bias.reshape(b, self.num_heads, n, n)
        # Use 0.0 (not -inf) for padded pairs: the attention adjacency mask
        # already applies -inf to invalid positions.
        bias = bias.masked_fill(pair_mask.reshape(b, 1, n, n), 0.0)

        return bias

    def _forward_triangular(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Lower triangle + mirror for symmetric mode (faster, not ONNX-compatible)."""
        b, n, c = features.shape

        i, j = torch.tril_indices(n, n, offset=0, device=features.device)

        f_i = features[:, i, :]  # (B, num_pairs, C)
        f_j = features[:, j, :]  # (B, num_pairs, C)

        pair_features = torch.cat([f_i + f_j, (f_i - f_j).abs()], dim=-1)

        x = pair_features.permute(0, 2, 1)  # (B, 2*C, num_pairs)

        pair_mask = mask[:, i] | mask[:, j]  # (B, num_pairs)

        x = self.embed(x, pair_mask)  # (B, H, num_pairs)

        output = x.new_zeros(b, self.num_heads, n, n)
        output[:, :, i, j] = x
        output[:, :, j, i] = x

        full_pair_mask = mask.unsqueeze(1) | mask.unsqueeze(2)  # (B, N, N)
        output = output.masked_fill(full_pair_mask.unsqueeze(1), 0.0)

        return output


class METInjector(nn.Module):
    r"""Inject MET embeddings into particle embeddings.

    Modes:
        add:  :math:`\tilde{x}_i = x_i + v_i`
        gate: :math:`\tilde{x}_i = x_i + \alpha_i \odot v_i`, where :math:`\alpha_i = \sigma(\mathrm{MLP}([x_i; v_i]))`

    The gate mode allows the model to learn per-dimension, per-particle
    relevance weighting -- suppressing MET info for jets far from MET and
    amplifying it for leptons near the m_W edge.
    """

    def __init__(self, mode: str, embed_dim: int, gate_init_bias: float = 0.0) -> None:
        r"""Initialize MET injector.

        Parameters
        ----------
        mode : str
            Injection mode: "add" or "gate".
        embed_dim : int
            Dimension of particle embeddings (and MET embeddings).
        gate_init_bias : float
            Initial bias for the gate's final linear layer.
            :math:`\sigma(0) = 0.5` gives symmetric starting point;
            :math:`\sigma(2) \approx 0.88` biases toward open gates
            but creates asymmetric weight decay cost for suppression.
        """
        super().__init__()
        if mode not in ("add", "gate"):
            raise ValueError(f"Unknown MET injection mode: {mode}. Expected 'add' or 'gate'.")

        self.mode = mode
        self.embed_dim = embed_dim

        if mode == "gate":
            self.gate_mlp = nn.Sequential(
                nn.Linear(2 * embed_dim, embed_dim),
                nn.GELU(),
                nn.Linear(embed_dim, embed_dim),
                nn.Sigmoid(),
            )
            if gate_init_bias != 0.0:
                nn.init.constant_(self.gate_mlp[2].bias, gate_init_bias)

    def forward(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Inject MET embeddings into particle embeddings.

        MET is always valid. Padded particles are handled upstream by
        zeroing their MET embeddings before injection.

        Parameters
        ----------
        x : torch.Tensor
            Particle embeddings, shape (B, N, D).
        v : torch.Tensor
            MET embeddings, shape (B, N, D). Should be zero for padded particles.

        Returns
        -------
        torch.Tensor
            Enriched particle embeddings, shape (B, N, D).
        """
        if self.mode == "add":
            return x + v
        else:  # gate
            gate = self.gate_mlp(torch.cat([x, v], dim=-1))  # (B, N, D)
            return x + gate * v
