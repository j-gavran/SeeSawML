from __future__ import annotations

import torch
from torch import nn

from seesawml.models.activations import get_activation
from seesawml.models.masked_batchnorm import MaskedBatchNorm1d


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


class ParticleFeatureCalculator(nn.Module):
    """Base class for particle feature calculators.

    Provides shared numerical utilities (log-clamping, delta-phi wrapping)
    used by both pairwise and MET-particle feature calculators.
    """

    def __init__(self, epsilon: float = 1e-6) -> None:
        super().__init__()
        self.epsilon = epsilon

    def _log_clamp(self, x: torch.Tensor) -> torch.Tensor:
        return torch.log(torch.clamp(x, min=self.epsilon))

    def _log1p_clamp(self, x: torch.Tensor) -> torch.Tensor:
        return torch.log1p(torch.clamp(x, min=self.epsilon))

    @staticmethod
    def _wrap_delta_phi(delta_phi: torch.Tensor) -> torch.Tensor:
        """Wrap phi into [-pi, pi]."""
        return (delta_phi + torch.pi) % (2 * torch.pi) - torch.pi

    @staticmethod
    def _signed_log1p(x: torch.Tensor) -> torch.Tensor:
        """Signed log: ``sign(x) * ln(1 + |x|)``.  Handles negative values."""
        return torch.sign(x) * torch.log1p(torch.abs(x))


class PairwiseFeaturesCalculator(ParticleFeatureCalculator):
    def __init__(self, epsilon: float = 1e-6, use_log: bool = True, quantities: list[str] | None = None) -> None:
        """Pairwise features calculator.

        Parameters
        ----------
        epsilon : float, optional
            Small value for numerical stability, by default 1e-6.
        use_log : bool, optional
            Whether to apply log(1 + x) transformation to features, by default True.
        quantities : list[str] | None, optional
            List of quantities to compute. If None, computes all available quantities. Available quantities: "delta_r",
            "kt", "z", "m2". If specified, must be a subset of these, by default None. If None, all quantities are computed.

        """
        super().__init__(epsilon=epsilon)
        self.use_log = use_log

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

        self._need_fw = any(getattr(self, f"use_fw_l{l}") for l in range(1, 5))

        self._force_is_in_onnx_export = False  # for testing ONNX export path without actually exporting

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

    def _calculate_invariant_mass_sq_ij(
        self,
        pt: torch.Tensor,
        phi: torch.Tensor,
        pz: torch.Tensor,
        energy: torch.Tensor,
        i: torch.Tensor,
        j: torch.Tensor,
    ) -> torch.Tensor:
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

        invariant_mass_sq = sum_energy.square() - sum_px.square() - sum_py.square() - sum_pz.square()

        if self.use_log:
            invariant_mass_sq = self._log1p_clamp(invariant_mass_sq)

        return invariant_mass_sq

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ParT-style pairwise features with shape (B, N, N, C).

        Uses rapidity (computed from E and pz) instead of pseudorapidity for angular features.
        If torch.onnx.is_in_onnx_export() is True, computes full NxN matrix using broadcasting.
        Otherwise, computes only lower triangle + diagonal and mirrors to upper triangle (faster).
        Diagonal contains self-interaction features (e.g., z~0.5, m^2=4m^2).

        Note: MET-particle features are computed separately via METParticleFeatureCalculator.
        This calculator only handles particle-particle pairs.

        """
        if torch.onnx.is_in_onnx_export() or self._force_is_in_onnx_export:
            return self._forward_full_matrix(pt, eta, phi, energy, mask)
        return self._forward_triangular(pt, eta, phi, energy, mask)

    def _forward_full_matrix(
        self,
        pt: torch.Tensor,
        eta: torch.Tensor,
        phi: torch.Tensor,
        energy: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Full NxN matrix computation using broadcasting (ONNX-compatible)."""
        b, n = pt.shape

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

        if self.use_m2:
            # Compute 4-momentum components
            px = pt * torch.cos(phi)
            py = pt * torch.sin(phi)

            # Sum of 4-momenta for pairs: (B, N, N)
            sum_px = px.unsqueeze(2) + px.unsqueeze(1)
            sum_py = py.unsqueeze(2) + py.unsqueeze(1)
            sum_pz = pz.unsqueeze(2) + pz.unsqueeze(1)
            sum_energy = energy.unsqueeze(2) + energy.unsqueeze(1)

            # Invariant mass squared
            m2 = sum_energy.square() - sum_px.square() - sum_py.square() - sum_pz.square()

            if self.use_log:
                m2 = self._log1p_clamp(m2)

            calculated.append(m2)

        if self.use_m_t:
            # Transverse mass squared: m_T^2 = 2 * pt_i * pt_j * (1 - cos(delta_phi))
            # Using m_T^2 directly (no sqrt) matches METParticleFeatureCalculator convention
            # Reuse delta_phi if already computed for delta_r, otherwise compute it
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
            if not self.use_m2:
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

        if self.use_m2:
            if pz is None:
                pz = self._calculate_pz(pt, eta)

            invariant_mass_sq_ij = self._calculate_invariant_mass_sq_ij(pt, phi, pz, energy, i, j)
            calculated.append(invariant_mass_sq_ij)

        if self.use_m_t:
            m_t_sq_ij = self._calculate_transverse_mass_sq_ij(pt, phi, i, j)
            calculated.append(m_t_sq_ij)

        if self._need_fw:
            if pz is None:
                pz = self._calculate_pz(pt, eta)
            calculated.extend(self._calculate_fox_wolfram_ij(pt, phi, pz, i, j))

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


class PairwiseFeaturesEmbeddingModule(nn.Module):
    def __init__(
        self,
        input_dim: int,
        embed_dims: tuple[int, ...],
        activation: str = "GELU",
        input_bn: bool = True,
    ) -> None:
        super().__init__()

        batch_norms: list[nn.Module] = [MaskedBatchNorm1d(input_dim) if input_bn else nn.Identity()]
        convs: list[nn.Module] = []
        acts: list[nn.Module] = []

        in_dim = input_dim
        for out_dim in embed_dims:
            convs.append(nn.Conv1d(in_dim, out_dim, kernel_size=1))
            batch_norms.append(MaskedBatchNorm1d(out_dim))
            acts.append(get_activation(activation))

            in_dim = out_dim

        self.batch_norms = nn.ModuleList(batch_norms)
        self.convs = nn.ModuleList(convs)
        self.acts = nn.ModuleList(acts)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is not None:
            mask = ~mask
            mask = mask.unsqueeze(1)  # (B, L) -> (B, 1, L) for MaskedBatchNorm1d
            mask = mask.to(dtype=x.dtype)

        x = self.batch_norms[0](x, mask)

        for i in range(len(self.convs)):
            x = self.convs[i](x)
            x = self.batch_norms[i + 1](x, mask)
            x = self.acts[i](x)

        return x


class PairwiseFeaturesEmbedder(nn.Module):
    def __init__(
        self, input_dim: int, embed_dims: tuple[int, ...], activation: str = "GELU", post_ln: bool = False
    ) -> None:
        """CNN-based embedding for pairwise features.

        Parameters
        ----------
        input_dim : int
            Input feature dimension.
        embed_dims : tuple[int]
            Sequence of output dimensions for each embedding layer.
        activation : str, optional
            Activation function to use between layers, by default "GELU".
        post_ln : bool, optional
            Whether to apply LayerNorm after the final embedding layer, by default False.

        Note
        ----
        Forward embeds pairwise features and returns tensor shaped (B, output_dim, N, N).
        Diagonal contains embedded self-interaction features.

        """
        super().__init__()
        if len(embed_dims) == 0:
            raise ValueError("embed_dims must contain at least one dimension.")

        self.embed = PairwiseFeaturesEmbeddingModule(input_dim, embed_dims, activation)

        self.output_dim = embed_dims[-1]
        self.post_ln: nn.LayerNorm | None

        if post_ln:
            self.post_ln = nn.LayerNorm(self.output_dim)
        else:
            self.post_ln = None

        self._force_is_in_onnx_export = False

    def forward(self, pairwise_features: torch.Tensor, pairwise_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Embed pairwise features using Conv1d layers.

        Parameters
        ----------
        pairwise_features : torch.Tensor
            Pairwise features of shape (B, N, N, C).
        pairwise_mask : torch.Tensor | None
            Mask of shape (B, N, N) or (B, 1, N, N) where True indicates padded pairs.

        Returns
        -------
        torch.Tensor
            Embedded features of shape (B, output_dim, N, N).

        """
        if torch.onnx.is_in_onnx_export() or self._force_is_in_onnx_export:
            return self._forward_full_matrix(pairwise_features, pairwise_mask)
        return self._forward_triangular(pairwise_features, pairwise_mask)

    def _forward_full_matrix(
        self,
        pairwise_features: torch.Tensor,
        pairwise_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Full NxN matrix processing (ONNX-compatible)."""
        b, n, _, c = pairwise_features.shape

        # Flatten N x N to single dimension: (B, N, N, C) -> (B, N*N, C) -> (B, C, N*N)
        x = pairwise_features.reshape(b, n * n, c).permute(0, 2, 1)

        # Flatten mask if provided: (B, N, N) or (B, 1, N, N) -> (B, N*N)
        # Keep True=padded convention (embed() inverts internally)
        flat_mask: torch.Tensor | None = None
        if pairwise_mask is not None:
            if pairwise_mask.dim() == 4:
                pairwise_mask = pairwise_mask.squeeze(1)
            flat_mask = pairwise_mask.reshape(b, n * n)

        # Apply embedding network (Conv1d expects (B, C, L))
        x = self.embed(x, flat_mask)

        # Reshape back to (B, output_dim, N, N)
        output = x.reshape(b, self.output_dim, n, n)

        # Optional post LayerNorm (over the embedding dimension)
        if self.post_ln is not None:
            # (B, output_dim, N, N) -> (B, N, N, output_dim) for LayerNorm
            output = output.permute(0, 2, 3, 1)
            output = self.post_ln(output)
            output = output.permute(0, 3, 1, 2)

        return output

    def _forward_triangular(
        self,
        pairwise_features: torch.Tensor,
        pairwise_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Lower triangle + diagonal processing with mirroring (faster, not ONNX-compatible)."""
        b, n, _, _ = pairwise_features.shape

        # Get lower triangular indices including diagonal (self-interaction)
        i, j = torch.tril_indices(n, n, offset=0, device=pairwise_features.device)

        # Extract lower triangle features: (B, num_pairs, C)
        lower_tri_features = pairwise_features[:, i, j, :]

        # Reshape for Conv1d: (B, C, num_pairs)
        x = lower_tri_features.permute(0, 2, 1)

        # Extract lower triangle mask if provided
        flat_mask: torch.Tensor | None = None
        if pairwise_mask is not None:
            if pairwise_mask.dim() == 4:
                pairwise_mask = pairwise_mask.squeeze(1)
            flat_mask = pairwise_mask[:, i, j]

        # Apply embedding network
        x = self.embed(x, flat_mask)

        # x shape: (B, output_dim, num_pairs) -> need (B, num_pairs, output_dim) for assignment
        embedded = x.permute(0, 2, 1)  # (B, num_pairs, output_dim)

        # Optional post LayerNorm
        if self.post_ln is not None:
            embedded = self.post_ln(embedded)

        # Build symmetric output matrix (B, output_dim, N, N) with self-interaction diagonal
        output = embedded.new_zeros(b, self.output_dim, n, n)

        # Assign to lower and upper triangle (mirror)
        output[:, :, i, j] = embedded.permute(0, 2, 1)
        output[:, :, j, i] = embedded.permute(0, 2, 1)

        return output
