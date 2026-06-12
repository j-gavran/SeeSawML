import torch
from torch import nn

from seesawml.models.attention.particle_attention.calculator_base import ParticleFeatureCalculator
from seesawml.models.attention.particle_attention.ftag import FTagPairwiseFeatures
from seesawml.models.attention.particle_attention.met import METPairwiseFeatures
from seesawml.models.components.ff_blocks import select_ff_block


class PerChannelAffine(nn.Module):
    """Learnable per-channel affine `y = x * weight + bias` over the last (feature) dim."""

    def __init__(self, num_channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight + self.bias


def derive_energy_from_mass(
    pt: torch.Tensor,
    eta: torch.Tensor,
    rest_mass: float,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Compute energy from transverse momentum, pseudorapidity and rest mass."""
    if rest_mass < 0.0:
        raise ValueError("rest_mass must be non-negative when deriving energy.")

    mass = pt.new_tensor(rest_mass)
    # Use exp-based cosh for ONNX compatibility: cosh(x) = (e^x + e^(-x)) / 2
    cosh_eta = (torch.exp(eta) + torch.exp(-eta)) * 0.5
    energy_sq = (pt * cosh_eta) ** 2 + mass**2
    return torch.sqrt(torch.clamp(energy_sq, min=epsilon))


class PairwiseFeaturesCalculator(ParticleFeatureCalculator):
    def __init__(
        self,
        epsilon: float = 1e-6,
        use_log: bool = True,
        quantities: list[str] | None = None,
        met: METPairwiseFeatures | None = None,
        ftag: FTagPairwiseFeatures | None = None,
    ) -> None:
        """Pairwise features calculator.

        Computes kinematic pair channels plus the optional static MET and
        flavor-tag pair channels, all under `no_grad`. The full channel
        stack feeds one shared `PairwiseFeaturesEmbedder`.

        Parameters
        ----------
        epsilon : float, optional
            Small value for numerical stability, by default 1e-6.
        use_log : bool, optional
            Whether to apply log(1 + x) transformation to the kinematic
            features, by default True. MET and ftag channels are never
            log-transformed (they are bounded or already logged).
        quantities : list[str] | None, optional
            List of kinematic quantities to compute. Available quantities:
            "delta_r", "kt", "z", "m2", "m_t", "fw_l1".."fw_l4". If None,
            all are computed.
        met : METPairwiseFeatures | None, optional
            Static symmetric MET pair-channel builder. When set, `forward`
            requires `met_features` and appends the MET channels after the
            kinematic ones.
        ftag : FTagPairwiseFeatures | None, optional
            Static flavor-tag pair-channel builder. When set, `forward`
            requires `flavor` and appends the ftag channels last.

        """
        super().__init__(epsilon=epsilon)
        self.use_log = use_log

        self.met = met
        self.ftag = ftag

        available_quantities = {
            "delta_r": False,
            "kt": False,
            "z": False,
            "m2": False,
            "m_t": False,
            "fw_l1": False,
            "fw_l2": False,
            "fw_l3": False,
            "fw_l4": False,
        }

        if quantities is None:
            for key in available_quantities:
                available_quantities[key] = True
        else:
            for key in quantities:
                if key not in available_quantities:
                    raise ValueError(f"Invalid quantity for pairwise features: {key}")
                available_quantities[key] = True

        for q, v in available_quantities.items():
            setattr(self, f"use_{q}", v)

        self._canonical_order: tuple[str, ...] = tuple(available_quantities.keys())

        self._need_fw = any(getattr(self, f"use_fw_l{l}") for l in range(1, 5))

        self._force_is_in_onnx_export = False  # for testing ONNX export path without actually exporting

    @property
    def active_quantities(self) -> tuple[str, ...]:
        """Enabled quantities in the order `forward` emits them as feature channels.

        Kinematic channels come first, then the MET channels, then the ftag channels.
        """
        names = tuple(q for q in self._canonical_order if getattr(self, f"use_{q}"))
        if self.met is not None:
            names = names + self.met.channel_names

        if self.ftag is not None:
            names = names + self.ftag.channel_names

        return names

    def _calculate_pz(self, pt: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
        # Use exp-based sinh for ONNX compatibility: sinh(x) = (e^x - e^(-x)) / 2
        sinh_eta = (torch.exp(eta) - torch.exp(-eta)) * 0.5
        return pt * sinh_eta

    def _calculate_rapidity(self, pz: torch.Tensor, energy: torch.Tensor) -> torch.Tensor:
        e_plus_pz = torch.clamp(energy + pz, min=self.epsilon)
        e_minus_pz = torch.clamp(energy - pz, min=self.epsilon)

        rapidity = 0.5 * self._log_clamp(e_plus_pz / e_minus_pz)
        return rapidity

    def _calculate_delta_r_ij(
        self,
        phi: torch.Tensor,
        rapidity: torch.Tensor,
        i: torch.Tensor,
        j: torch.Tensor,
    ) -> torch.Tensor:
        """Compute raw delta_r for particle pairs. Log transform is NOT applied here.

        Returns raw delta_r so callers can decide whether to apply log (for delta_r feature)
        or use raw value (for kt = min_pt * delta_r before logging).
        """
        phi_i, phi_j = phi[:, i], phi[:, j]
        rap_i, rap_j = rapidity[:, i], rapidity[:, j]

        delta_rap = rap_i - rap_j
        delta_phi = self._wrap_delta_phi(phi_i - phi_j)

        delta_r = (delta_rap.square() + delta_phi.square()).clamp(min=self.epsilon).sqrt()

        return delta_r

    def _calculate_kt_ij(
        self,
        pt: torch.Tensor,
        delta_r_ij: torch.Tensor,
        i: torch.Tensor,
        j: torch.Tensor,
    ) -> torch.Tensor:
        pt_i, pt_j = pt[:, i], pt[:, j]

        min_pt = torch.minimum(pt_i, pt_j)

        kt = min_pt * delta_r_ij

        if self.use_log:
            kt = self._log1p_clamp(kt)

        return kt

    def _calculate_z_ij(
        self,
        pt: torch.Tensor,
        i: torch.Tensor,
        j: torch.Tensor,
    ) -> torch.Tensor:
        pt_i, pt_j = pt[:, i], pt[:, j]

        min_pt = torch.minimum(pt_i, pt_j)

        z = min_pt / (pt_i + pt_j + self.epsilon)

        if self.use_log:
            z = self._log1p_clamp(z)

        return z

    def _calculate_invariant_mass_sq_raw_ij(
        self,
        pt: torch.Tensor,
        phi: torch.Tensor,
        pz: torch.Tensor,
        energy: torch.Tensor,
        i: torch.Tensor,
        j: torch.Tensor,
    ) -> torch.Tensor:
        """Raw (un-logged) pair invariant mass squared. Callers apply log or sqrt."""
        px = pt * torch.cos(phi)
        py = pt * torch.sin(phi)

        px_i, px_j = px[:, i], px[:, j]
        py_i, py_j = py[:, i], py[:, j]
        pz_i, pz_j = pz[:, i], pz[:, j]
        energy_i, energy_j = energy[:, i], energy[:, j]

        sum_px = px_i + px_j
        sum_py = py_i + py_j
        sum_pz = pz_i + pz_j
        sum_energy = energy_i + energy_j

        return sum_energy.square() - sum_px.square() - sum_py.square() - sum_pz.square()

    def _calculate_transverse_mass_sq_ij(
        self,
        pt: torch.Tensor,
        phi: torch.Tensor,
        i: torch.Tensor,
        j: torch.Tensor,
    ) -> torch.Tensor:
        """Compute transverse mass squared for particle pairs (i, j).

        m_T^2 = 2 * pt_i * pt_j * (1 - cos(delta_phi))

        Returns log1p(m_T^2) when use_log=True, consistent with invariant mass transform.
        Using m_T^2 directly (no sqrt) avoids unnecessary computation.
        """
        pt_i, pt_j = pt[:, i], pt[:, j]
        phi_i, phi_j = phi[:, i], phi[:, j]

        delta_phi = self._wrap_delta_phi(phi_i - phi_j)
        cos_dphi = torch.cos(delta_phi)

        m_t_sq = 2 * pt_i * pt_j * (1 - cos_dphi)

        if self.use_log:
            m_t_sq = self._log1p_clamp(m_t_sq)

        return m_t_sq

    def _calculate_fox_wolfram_ij(
        self,
        pt: torch.Tensor,
        phi: torch.Tensor,
        pz: torch.Tensor,
        i: torch.Tensor,
        j: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Energy-weighted Legendre kernels |p_i||p_j| P_l(cos theta_ij) for l=1..4.

        Returns a list of tensors (one per enabled fw_l*), in order l=1,2,3,4.
        """
        px = pt * torch.cos(phi)
        py = pt * torch.sin(phi)

        px_i, px_j = px[:, i], px[:, j]
        py_i, py_j = py[:, i], py[:, j]
        pz_i, pz_j = pz[:, i], pz[:, j]

        p_mag_i = (px_i.square() + py_i.square() + pz_i.square()).clamp(min=self.epsilon).sqrt()
        p_mag_j = (px_j.square() + py_j.square() + pz_j.square()).clamp(min=self.epsilon).sqrt()

        dot = px_i * px_j + py_i * py_j + pz_i * pz_j
        x = (dot / (p_mag_i * p_mag_j + self.epsilon)).clamp(-1.0, 1.0)
        weight = p_mag_i * p_mag_j

        x2 = x * x
        results: list[torch.Tensor] = []

        if self.use_fw_l1:
            val = weight * x
            results.append(self._signed_log1p(val) if self.use_log else val)
        if self.use_fw_l2:
            val = weight * (1.5 * x2 - 0.5)
            results.append(self._signed_log1p(val) if self.use_log else val)
        if self.use_fw_l3:
            val = weight * (2.5 * x2 * x - 1.5 * x)
            results.append(self._signed_log1p(val) if self.use_log else val)
        if self.use_fw_l4:
            val = weight * (4.375 * x2 * x2 - 3.75 * x2 + 0.375)
            results.append(self._signed_log1p(val) if self.use_log else val)

        return results

    @torch.no_grad()
    def forward(
        self,
        pt: torch.Tensor,
        eta: torch.Tensor,
        phi: torch.Tensor,
        energy: torch.Tensor,
        mask: torch.Tensor,
        flavor: torch.Tensor | None = None,
        met_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ParT-style pairwise features with shape (B, N, N, C).

        Uses rapidity (computed from E and pz) instead of pseudorapidity for angular features.
        If torch.onnx.is_in_onnx_export() is True, computes full NxN matrix using broadcasting.
        Otherwise, computes only lower triangle + diagonal and mirrors to upper triangle (faster).
        Diagonal contains self-interaction features (e.g., z~0.5, m^2=4m^2).

        The computation is forced to fp32 by disabling autocast and
        upcasting the inputs — catastrophic cancellation in
        ``energy - pz`` (high-|η| particles) and ``1 - cos(Δφ)`` (collinear
        pairs) produces qualitatively wrong features in bf16 / fp16.
        Output features are fp32; the downstream embedder's autocast
        handles the bf16 downcast at the first Conv1d.

        `flavor` is the per-particle ftag quantile `(B, N)` (required when the
        `ftag` channel builder is configured). `met_features` are the
        per-particle MET features `(B, N, C_met)` from
        `METParticleFeatureCalculator` (required when the `met` channel
        builder is configured).

        """
        if self.met is not None and met_features is None:
            raise RuntimeError("PairwiseFeaturesCalculator has MET channels but `met_features` was not passed.")
        if self.ftag is not None and flavor is None:
            raise RuntimeError("PairwiseFeaturesCalculator has ftag channels but `flavor` was not passed.")

        with torch.amp.autocast(device_type=pt.device.type, enabled=False):
            pt = pt.float()
            eta = eta.float()
            phi = phi.float()
            energy = energy.float()
            flavor = flavor.float() if flavor is not None else None
            met_features = met_features.float() if met_features is not None else None

            if torch.onnx.is_in_onnx_export() or self._force_is_in_onnx_export:
                return self._forward_full_matrix(pt, eta, phi, energy, mask, flavor, met_features)

            return self._forward_triangular(pt, eta, phi, energy, mask, flavor, met_features)

    def _forward_full_matrix(
        self,
        pt: torch.Tensor,
        eta: torch.Tensor,
        phi: torch.Tensor,
        energy: torch.Tensor,
        mask: torch.Tensor,
        flavor: torch.Tensor | None = None,
        met_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Full NxN matrix computation using broadcasting (ONNX-compatible)."""
        b, n = pt.shape
        need_m2_raw = self.use_m2 or (self.ftag is not None and self.ftag.needs_mass)

        # Build pairwise mask: True if either particle is padded (B, N, N)
        pair_mask = mask.unsqueeze(2) | mask.unsqueeze(1)

        # Pre-compute pz for rapidity and m2
        pz = self._calculate_pz(pt, eta)

        calculated: list[torch.Tensor] = []
        delta_r: torch.Tensor | None = None
        delta_phi: torch.Tensor | None = None

        if self.use_delta_r or self.use_kt:
            rapidity = self._calculate_rapidity(pz, energy)

            # Delta rapidity: (B, N, N)
            delta_rap = rapidity.unsqueeze(2) - rapidity.unsqueeze(1)

            # Delta phi with wrapping: (B, N, N)
            delta_phi = self._wrap_delta_phi(phi.unsqueeze(2) - phi.unsqueeze(1))

            # Delta R: (B, N, N)
            delta_r = (delta_rap.square() + delta_phi.square()).clamp(min=self.epsilon).sqrt()

            if self.use_delta_r:
                delta_r_out = self._log1p_clamp(delta_r) if self.use_log else delta_r
                calculated.append(delta_r_out)

        if self.use_kt:
            # min(pt_i, pt_j) * delta_r
            pt_i = pt.unsqueeze(2)  # (B, N, 1)
            pt_j = pt.unsqueeze(1)  # (B, 1, N)
            min_pt = torch.minimum(pt_i, pt_j)

            kt = min_pt * delta_r  # type: ignore[operator]

            if self.use_log:
                kt = self._log1p_clamp(kt)

            calculated.append(kt)

        if self.use_z:
            pt_i = pt.unsqueeze(2)
            pt_j = pt.unsqueeze(1)
            min_pt = torch.minimum(pt_i, pt_j)

            z = min_pt / (pt_i + pt_j + self.epsilon)

            if self.use_log:
                z = self._log1p_clamp(z)

            calculated.append(z)

        m2_raw: torch.Tensor | None = None
        if need_m2_raw:
            # Compute 4-momentum components
            px = pt * torch.cos(phi)
            py = pt * torch.sin(phi)

            # Sum of 4-momenta for pairs: (B, N, N)
            sum_px = px.unsqueeze(2) + px.unsqueeze(1)
            sum_py = py.unsqueeze(2) + py.unsqueeze(1)
            sum_pz = pz.unsqueeze(2) + pz.unsqueeze(1)
            sum_energy = energy.unsqueeze(2) + energy.unsqueeze(1)

            # Invariant mass squared
            m2_raw = sum_energy.square() - sum_px.square() - sum_py.square() - sum_pz.square()

        if self.use_m2:
            m2 = self._log1p_clamp(m2_raw) if self.use_log else m2_raw
            calculated.append(m2)  # type: ignore[arg-type]

        if self.use_m_t:
            # Transverse mass squared: m_T^2 = 2 * pt_i * pt_j * (1 - cos(delta_phi))
            if delta_phi is None:
                delta_phi = self._wrap_delta_phi(phi.unsqueeze(2) - phi.unsqueeze(1))

            cos_dphi = torch.cos(delta_phi)

            pt_i = pt.unsqueeze(2)  # (B, N, 1)
            pt_j = pt.unsqueeze(1)  # (B, 1, N)

            m_t_sq = 2 * pt_i * pt_j * (1 - cos_dphi)

            if self.use_log:
                m_t_sq = self._log1p_clamp(m_t_sq)

            calculated.append(m_t_sq)

        if self._need_fw:
            # Compute 3-momentum components (reuse px/py if already computed for m2)
            if not need_m2_raw:
                px = pt * torch.cos(phi)
                py = pt * torch.sin(phi)

            # 3-momentum magnitudes: (B, N)
            p_mag = (px.square() + py.square() + pz.square()).clamp(min=self.epsilon).sqrt()  # type: ignore[possibly-undefined]

            # cos(theta_ij) via broadcasting: (B, N, N)
            dot = (
                px.unsqueeze(2) * px.unsqueeze(1)  # type: ignore[possibly-undefined]
                + py.unsqueeze(2) * py.unsqueeze(1)  # type: ignore[possibly-undefined]
                + pz.unsqueeze(2) * pz.unsqueeze(1)
            )
            x = (dot / (p_mag.unsqueeze(2) * p_mag.unsqueeze(1) + self.epsilon)).clamp(-1.0, 1.0)
            weight = p_mag.unsqueeze(2) * p_mag.unsqueeze(1)

            x2 = x * x
            for use_flag, poly_val in [
                (self.use_fw_l1, x),
                (self.use_fw_l2, 1.5 * x2 - 0.5),
                (self.use_fw_l3, 2.5 * x2 * x - 1.5 * x),
                (self.use_fw_l4, 4.375 * x2 * x2 - 3.75 * x2 + 0.375),
            ]:
                if use_flag:
                    val = weight * poly_val
                    if self.use_log:
                        val = self._signed_log1p(val)
                    calculated.append(val)

        if self.met is not None:
            f_i = met_features.unsqueeze(2)  # type: ignore[union-attr]  # (B, N, 1, C)
            f_j = met_features.unsqueeze(1)  # type: ignore[union-attr]  # (B, 1, N, C)
            calculated.extend(self.met.pair_channels(f_i, f_j))

        if self.ftag is not None:
            w = self.ftag.quantile_weight(flavor).masked_fill(mask, 0.0)  # (B, N)
            w_i = w.unsqueeze(2)  # (B, N, 1)
            w_j = w.unsqueeze(1)  # (B, 1, N)

            m: torch.Tensor | None = None
            if self.ftag.needs_mass:
                m = m2_raw.clamp(min=self.epsilon).sqrt()  # type: ignore[union-attr]  # (B, N, N)

            for channel in self.ftag.pair_channels(w_i, w_j, m):
                calculated.append(channel.expand(b, n, n))

        # Stack features: (B, N, N, C)
        features = torch.stack(calculated, dim=-1)

        # Apply pair mask (zero out padded pairs)
        features = features.masked_fill(pair_mask.unsqueeze(-1), 0.0)

        return features, pair_mask

    def _forward_triangular(
        self,
        pt: torch.Tensor,
        eta: torch.Tensor,
        phi: torch.Tensor,
        energy: torch.Tensor,
        mask: torch.Tensor,
        flavor: torch.Tensor | None = None,
        met_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Lower triangle + diagonal computation with mirroring (faster, not ONNX-compatible)."""
        b, n = pt.shape

        # Get lower triangular indices including diagonal (self-interaction features)
        i, j = torch.tril_indices(n, n, offset=0, device=pt.device)

        mask_i, mask_j = mask[:, i], mask[:, j]

        calculated: list[torch.Tensor] = []
        pz: torch.Tensor | None = None
        delta_r_ij: torch.Tensor | None = None

        if self.use_delta_r or self.use_kt:
            pz = self._calculate_pz(pt, eta)
            rapidity = self._calculate_rapidity(pz, energy)
            delta_r_ij = self._calculate_delta_r_ij(phi, rapidity, i, j)

            if self.use_delta_r:
                delta_r_out = self._log1p_clamp(delta_r_ij) if self.use_log else delta_r_ij
                calculated.append(delta_r_out)

        if self.use_kt:
            kt_ij = self._calculate_kt_ij(pt, delta_r_ij, i, j)  # type: ignore[arg-type]
            calculated.append(kt_ij)

        if self.use_z:
            z_ij = self._calculate_z_ij(pt, i, j)
            calculated.append(z_ij)

        m2_raw_ij: torch.Tensor | None = None
        if self.use_m2 or (self.ftag is not None and self.ftag.needs_mass):
            if pz is None:
                pz = self._calculate_pz(pt, eta)
            m2_raw_ij = self._calculate_invariant_mass_sq_raw_ij(pt, phi, pz, energy, i, j)

        if self.use_m2:
            m2_ij = self._log1p_clamp(m2_raw_ij) if self.use_log else m2_raw_ij
            calculated.append(m2_ij)  # type: ignore[arg-type]

        if self.use_m_t:
            m_t_sq_ij = self._calculate_transverse_mass_sq_ij(pt, phi, i, j)
            calculated.append(m_t_sq_ij)

        if self._need_fw:
            if pz is None:
                pz = self._calculate_pz(pt, eta)
            calculated.extend(self._calculate_fox_wolfram_ij(pt, phi, pz, i, j))

        if self.met is not None:
            f_i = met_features[:, i, :]  # type: ignore[index]  # (B, num_pairs, C)
            f_j = met_features[:, j, :]  # type: ignore[index]  # (B, num_pairs, C)
            calculated.extend(self.met.pair_channels(f_i, f_j))

        if self.ftag is not None:
            w = self.ftag.quantile_weight(flavor).masked_fill(mask, 0.0)  # (B, N)
            w_i, w_j = w[:, i], w[:, j]  # (B, num_pairs)

            m: torch.Tensor | None = None
            if self.ftag.needs_mass:
                m = m2_raw_ij.clamp(min=self.epsilon).sqrt()  # type: ignore[union-attr]

            calculated.extend(self.ftag.pair_channels(w_i, w_j, m))

        pair_features = torch.stack(calculated, dim=-1)  # (B, num_pairs, C)

        pair_mask = mask_i | mask_j  # True if padded and should be masked
        pair_features = pair_features.masked_fill(pair_mask.unsqueeze(-1), 0.0)

        # Build symmetric output matrix (B, N, N, C) with self-interaction diagonal
        features = pt.new_zeros(b, n, n, len(calculated))
        features[:, i, j, :] = pair_features
        features[:, j, i, :] = pair_features  # Mirror to upper triangle

        # Return full pairwise mask (B, N, N) for consistency with _forward_full_matrix
        full_pair_mask = mask.unsqueeze(2) | mask.unsqueeze(1)

        return features, full_pair_mask


class PairwiseFeaturesEmbedder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_heads: int,
        num_layers: int = 1,
        depth: int = 2,
        activation: str = "SwiGLU",
        mult: float = 2.0,
        dropout: float = 0.0,
        norm_type: str | None = None,
        residual: bool = True,
        input_affine: bool = False,
    ) -> None:
        """Feed-forward shared linear -> per-layer Linear embedding for pairwise features.

        Parameters
        ----------
        input_dim : int
            Input feature dimension.
        hidden_dim : int
            Shared linear width (the dim of the feed-forward stack).
        num_heads : int
            Output width — must match the encoder's number of attention heads
            so the result is consumable as a per-head additive bias.
        num_layers : int, optional
            Number of distinct head projections (one per encoder layer when
            `> 1`). Default `1` (a single shared bias).
        depth : int, optional
            Number of stacked feed-forward blocks in the shared shared linear. Default `2`.
        activation : str, optional
            Feed-forward block variant, one of `"ReLU"`, `"GELU"`, `"GeGLU"`,
            `"SwiGLU"` (case-insensitive). Default `"SwiGLU"`.
        mult : float, optional
            Hidden multiplier inside each feed-forward block. Default `2.0`.
        dropout : float, optional
            Dropout inside the feed-forward blocks. Default `0.0`.
        norm_type : str | None, optional
            Pre-normalization applied inside each feed-forward block.
            `None` (default) adds no norm.
        residual : bool, optional
            Residual connection around each stacked feed-forward block.
            Default `True`.
        input_affine : bool, optional
            Prepend a mask-safe learnable per-channel affine over the raw features.
            Default `False`.

        Note
        ----
        Forward returns:
        - a tensor of shape `(B, num_heads, N, N)` when `num_layers == 1`;
        - a list of `num_layers` such tensors when `num_layers > 1`.
        Diagonal contains embedded self-interaction features.

        """
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")

        self.output_dim = num_heads
        self.num_layers = num_layers

        shared_lin: list[nn.Module] = []
        if input_affine:
            shared_lin.append(PerChannelAffine(input_dim))

        shared_lin.append(nn.Linear(input_dim, hidden_dim))
        shared_lin.append(
            select_ff_block(
                activation,
                dim=hidden_dim,
                mult=mult,
                dropout=dropout,
                norm_type=norm_type,
                depth=depth,
                residual=residual,
            )
        )
        self.shared_lin = nn.Sequential(*shared_lin)

        self.head_projs = nn.ModuleList([nn.Linear(hidden_dim, num_heads) for _ in range(num_layers)])

        self._force_is_in_onnx_export = False

    def forward(self, pairwise_features: torch.Tensor) -> torch.Tensor | list[torch.Tensor]:
        """Embed pairwise features.

        Parameters
        ----------
        pairwise_features : torch.Tensor
            Pairwise features of shape (B, N, N, C).

        Returns
        -------
        torch.Tensor | list[torch.Tensor]
            Either a single bias tensor `(B, output_dim, N, N)` (when
            `num_layers == 1`) or a list of `num_layers` such tensors.

        """
        if torch.onnx.is_in_onnx_export() or self._force_is_in_onnx_export:
            biases = self._forward_full_matrix(pairwise_features)
        else:
            biases = self._forward_triangular(pairwise_features)

        return biases[0] if self.num_layers == 1 else biases

    def _forward_full_matrix(self, pairwise_features: torch.Tensor) -> list[torch.Tensor]:
        """Full NxN matrix processing (ONNX-compatible)."""
        b, n, _, _ = pairwise_features.shape

        # Shared shared linear: (B, N, N, C) -> (B, N, N, hidden_dim)
        h = self.shared_lin(pairwise_features)

        # Per-head projections: each (B, N, N, output_dim) -> (B, output_dim, N, N)
        outputs: list[torch.Tensor] = []
        for head in self.head_projs:
            out = head(h).permute(0, 3, 1, 2).reshape(b, self.output_dim, n, n)
            outputs.append(out)

        return outputs

    def _forward_triangular(self, pairwise_features: torch.Tensor) -> list[torch.Tensor]:
        """Lower triangle + diagonal processing with mirroring (faster, not ONNX-compatible)."""
        b, n, _, _ = pairwise_features.shape

        # Get lower triangular indices including diagonal (self-interaction)
        i, j = torch.tril_indices(n, n, offset=0, device=pairwise_features.device)

        # Shared shared linear on lower triangle: (B, num_pairs, C) -> (B, num_pairs, hidden_dim)
        h = self.shared_lin(pairwise_features[:, i, j, :])

        outputs: list[torch.Tensor] = []
        for head in self.head_projs:
            # (B, num_pairs, output_dim) -> (B, output_dim, num_pairs)
            embedded = head(h).permute(0, 2, 1)
            output = embedded.new_zeros(b, self.output_dim, n, n)
            output[:, :, i, j] = embedded
            output[:, :, j, i] = embedded
            outputs.append(output)

        return outputs
