import torch
from torch import nn

from seesawml.models.attention.particle_attention.pairwise_features import ParticleFeatureCalculator
from seesawml.models.components.activations import get_activation


class METParticleFeatureCalculator(ParticleFeatureCalculator):
    """Compute MET-particle features for each particle.

    For each particle i with (pT_i, phi_i) and MET with (pT_miss, phi_miss),
    computes a configurable set of features capturing the angular and momentum
    relationship between each particle and the missing transverse energy.

    Available quantities:

    - cos_dphi:  cos(dphi) - even component, bounded [-1, 1]
    - sin_dphi:  sin(dphi) - odd component, preserves sign, bounded [-1, 1]
    - ln_m_t:    ln(m_T) = 0.5 * ln(m_T^2) - transverse mass (log-clamped)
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
        with torch.amp.autocast(device_type=particle_pt.device.type, enabled=False):
            particle_pt = particle_pt.float()
            particle_phi = particle_phi.float()
            met_pt = met_pt.float()
            met_phi = met_phi.float()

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


class PairwiseMETEmbedder(nn.Module):
    """Compute MET-based pairwise attention bias from raw MET-particle features.

    For each pair of particles (i, j), forms pair features from their raw
    MET-particle quantities (cos_dphi, sin_dphi, ln_m_t) and embeds them
    into per-head attention biases.

    Modes:
        asymmetric: b_ij = Embed([f_i; f_j])  -- b_ij != b_ji in general
        symmetric:  b_ij = Embed(f_i + f_j, |f_i - f_j|)  -- b_ij = b_ji exactly
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_heads: int,
        symmetric: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_heads = num_heads
        self.symmetric = symmetric

        self.embed = nn.Sequential(
            nn.Linear(2 * input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_heads),
        )

        self._force_is_in_onnx_export = False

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
        if self.symmetric and not (torch.onnx.is_in_onnx_export() or self._force_is_in_onnx_export):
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

        # (B, N, N, 2C) -> Linear -> (B, N, N, H) -> (B, H, N, N)
        bias = self.embed(pair_features).permute(0, 3, 1, 2)

        # Use 0.0 (not -inf) for padded pairs: the attention adjacency mask
        # already applies -inf to invalid positions.
        pair_mask = mask.unsqueeze(1) | mask.unsqueeze(2)  # (B, N, N)
        bias = bias.masked_fill(pair_mask.unsqueeze(1), 0.0)

        return bias

    def _forward_triangular(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Lower triangle + mirror for symmetric mode (faster, not ONNX-compatible)."""
        b, n, _ = features.shape

        i, j = torch.tril_indices(n, n, offset=0, device=features.device)

        f_i = features[:, i, :]  # (B, num_pairs, C)
        f_j = features[:, j, :]  # (B, num_pairs, C)

        pair_features = torch.cat([f_i + f_j, (f_i - f_j).abs()], dim=-1)  # (B, num_pairs, 2C)

        # (B, num_pairs, 2C) -> Linear -> (B, num_pairs, H) -> (B, H, num_pairs)
        x = self.embed(pair_features).permute(0, 2, 1)

        output = x.new_zeros(b, self.num_heads, n, n)
        output[:, :, i, j] = x
        output[:, :, j, i] = x

        full_pair_mask = mask.unsqueeze(1) | mask.unsqueeze(2)  # (B, N, N)
        output = output.masked_fill(full_pair_mask.unsqueeze(1), 0.0)

        return output


class METFeatureEmbedder(nn.Module):
    """Embed MET-particle features into per-particle representations.

    Takes MET-particle features `v_i` of shape `(B, N, C)` and produces
    embeddings of shape `(B, N, D)` that can be combined with particle
    tokens via [`METInjector`][seesawml.models.attention.particle_attention.met.METInjector].
    The operation is per-token (an MLP applied independently at each particle position),
    so no batch-norm running statistics are tracked and no token-level masking is needed -
    padded slots simply produce a deterministic embedding that the
    injector then zeroes out via the kinematics `invalid` mask
    (`ParticleTransformer._inject_met`).

    The legacy port used `MaskedBatchNorm1d` to exclude padded slots
    from running stats. That module is no longer used elsewhere in the
    rewrite, and the BN coupling between batches isn't worth the extra
    dependency for a per-token MLP - dropping it removes a stateful
    invariant the rest of the codebase no longer needs to maintain.
    """

    def __init__(
        self,
        input_dim: int = 3,
        embed_dims: tuple[int, ...] = (64, 64),
        output_dim: int | None = None,
        activation: str = "GELU",
    ) -> None:
        super().__init__()

        if len(embed_dims) == 0:
            raise ValueError("embed_dims must contain at least one dimension.")

        self.output_dim = output_dim if output_dim is not None else embed_dims[-1]

        layers: list[nn.Module] = []
        in_dim = input_dim
        for out_dim in embed_dims:
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(get_activation(activation))
            in_dim = out_dim

        # Final projection only when the requested output_dim differs from
        # the trunk's last hidden dim (mirrors the legacy `final_proj` slot).
        self.final_proj: nn.Linear | None = None
        if in_dim != self.output_dim:
            self.final_proj = nn.Linear(in_dim, self.output_dim)

        self.embed = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Embed MET-particle features.

        Parameters
        ----------
        features : torch.Tensor
            MET-particle features, shape (B, N, C).
        mask : torch.Tensor | None
            Boolean mask where True indicates padded particles, shape (B, N).
            Kept for backward-compatible API; ignored - the per-token MLP
            is mask-invariant and padded slots are zeroed downstream by
            [`ParticleTransformer._inject_met`][] before the injector
            sees them.

        Returns
        -------
        torch.Tensor
            Embedded features, shape (B, N, output_dim).
        """
        del mask  # see docstring - kept only for API stability
        x = self.embed(features)
        if self.final_proj is not None:
            x = self.final_proj(x)
        return x


class METInjector(nn.Module):
    """Inject MET embeddings into particle embeddings.

    **add** mode:

    $$\\tilde{x}_i = x_i + v_i$$

    **gate** mode:

    $$\\tilde{x}_i = x_i + \\alpha_i \\odot v_i, \\quad \\alpha_i = \\sigma(\\mathrm{MLP}([x_i;\\ v_i]))$$

    The gate mode lets the model learn per-dimension, per-particle relevance
    weighting - suppressing MET info for jets far from MET, amplifying it for
    leptons near the W transverse-mass edge.
    """

    def __init__(self, mode: str, embed_dim: int, gate_init_bias: float = 0.0) -> None:
        super().__init__()
        if mode not in ("add", "gate"):
            raise ValueError(f"Unknown MET injection mode: {mode!r}. Expected 'add' or 'gate'.")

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
                # `sigmoid(0) = 0.5` is the symmetric starting point; positive bias
                # biases toward open gates at init but creates an asymmetric weight-decay
                # cost for suppression - keep at 0.0 unless you have a reason.
                nn.init.constant_(self.gate_mlp[2].bias, gate_init_bias)  # type: ignore[arg-type]

    def forward(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Inject MET embeddings `v` into particle embeddings `x`.

        Padded slots must have their `v` zeroed upstream - the injector itself
        doesn't gate on a validity mask.
        """
        if self.mode == "add":
            return x + v
        gate = self.gate_mlp(torch.cat([x, v], dim=-1))  # (B, N, D)
        return x + gate * v
