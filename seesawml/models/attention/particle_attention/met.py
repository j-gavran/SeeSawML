import torch
from torch import nn

from seesawml.models.attention.particle_attention.calculator_base import ParticleFeatureCalculator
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

    def __init__(
        self,
        quantities: tuple[str, ...] | list[str] | None = None,
        epsilon: float = 1e-6,
        log_kind: str = "log1p",
        kinematics_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__(epsilon=epsilon)

        if quantities is None:
            quantities = self.AVAILABLE_QUANTITIES

        for q in quantities:
            if q not in self.AVAILABLE_QUANTITIES:
                raise ValueError(f"Unknown MET quantity '{q}'. Available: {self.AVAILABLE_QUANTITIES}")
        self.quantities = tuple(quantities)

        self.log_kind = str(log_kind)
        if self.log_kind not in ("log1p", "log"):
            raise ValueError(f"log_kind must be 'log1p' or 'log', got {self.log_kind!r}.")

        self.kinematics_dtype = kinematics_dtype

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
            precise = self.kinematics_dtype == torch.float64
            needs_cos = "cos_dphi" in self.quantities or ("ln_m_t" in self.quantities and not precise)
            cos_dphi = torch.cos(delta_phi) if needs_cos else None

            computed: list[torch.Tensor] = []
            for q in self.quantities:
                if q == "cos_dphi":
                    computed.append(cos_dphi)  # type: ignore[arg-type]
                elif q == "sin_dphi":
                    computed.append(torch.sin(delta_phi))
                elif q == "ln_m_t":
                    if precise:
                        # 1 - cos(dphi) as 2 sin^2(dphi / 2)
                        m_t_sq = 4 * particle_pt * met_pt * torch.sin(0.5 * (particle_phi - met_phi)).square()
                    else:
                        m_t_sq = 2 * particle_pt * met_pt * (1 - cos_dphi)  # type: ignore[operator]

                    if self.log_kind == "log":
                        computed.append(0.5 * self._log_clamp(m_t_sq))
                    else:
                        computed.append(0.5 * self._log1p_clamp(m_t_sq))

            return torch.stack(computed, dim=-1)


def met_pairwise_channel_names(quantities: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Channel names emitted by `METPairwiseFeatures`, two per MET quantity."""
    names: list[str] = []
    for q in quantities:
        names.append(f"met_{q}_sum")
        names.append(f"met_{q}_absdiff")
    return tuple(names)


class METPairwiseFeatures:
    """Static symmetric per-pair MET channels for the shared pairwise embedder.

    For each pair of particles (i, j) with raw MET-particle features
    `f_i` / `f_j` (cos_dphi, sin_dphi, ln_m_t), emits the symmetric pair
    `(f_i + f_j, |f_i - f_j|)` per quantity.
    """

    def __init__(self, quantities: tuple[str, ...] | list[str]) -> None:
        quantities = tuple(quantities)
        if not quantities:
            raise ValueError("METPairwiseFeatures: `quantities` must be non-empty.")

        for q in quantities:
            if q not in METParticleFeatureCalculator.AVAILABLE_QUANTITIES:
                raise ValueError(
                    f"Unknown MET quantity {q!r}. Available: {METParticleFeatureCalculator.AVAILABLE_QUANTITIES}"
                )

        self.quantities = quantities

    @property
    def channel_names(self) -> tuple[str, ...]:
        """Channel names in the order `pair_channels` emits them."""
        return met_pairwise_channel_names(self.quantities)

    def pair_channels(self, f_i: torch.Tensor, f_j: torch.Tensor) -> list[torch.Tensor]:
        """Symmetric pair channels `(f_i + f_j, |f_i - f_j|)` per quantity.

        `f_i` / `f_j` are the per-particle MET features broadcast over pairs -
        either `(T, C)` (pair path) or `(B, N, 1, C)` / `(B, 1, N, C)`
        (full-matrix path). Returns `2 * C` tensors with the feature dim
        consumed.
        """
        f_sum = f_i + f_j
        f_absdiff = (f_i - f_j).abs()

        feats: list[torch.Tensor] = []
        for k in range(len(self.quantities)):
            feats.append(f_sum[..., k])
            feats.append(f_absdiff[..., k])

        return feats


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
    """

    def __init__(
        self,
        input_dim: int = 3,
        embed_dims: tuple[int, ...] = (64, 64),
        output_dim: int | None = None,
        activation: str = "SiLU",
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

        layers.append(nn.Linear(in_dim, self.output_dim))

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
        return self.embed(features)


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
                nn.SiLU(),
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
