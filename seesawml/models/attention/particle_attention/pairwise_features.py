import functools
from collections.abc import Callable

import torch
from torch import nn

from seesawml.models.attention.particle_attention.calculator_base import ParticleFeatureCalculator
from seesawml.models.attention.particle_attention.ftag import FTagPairwiseFeatures
from seesawml.models.attention.particle_attention.met import METPairwiseFeatures
from seesawml.models.components.ff_blocks import select_ff_block


@torch.compiler.disable
@functools.lru_cache(maxsize=64)
def tril_pair_indices(num_tokens: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Row and column indices of the lower triangle, diagonal included.

    The pair matrix is symmetric and its diagonal carries the self-interaction
    features, so these `N (N + 1) / 2` positions describe it fully.
    """
    i, j = torch.tril_indices(num_tokens, num_tokens, offset=0, device=device)
    return i, j


@torch.compiler.disable
def valid_pair_index(pair_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Batch and pair indices of the `(B, P)` pairs whose two particles are both real."""
    valid = torch.nonzero(~pair_mask)  # (T, 2)
    return valid[:, 0], valid[:, 1]


def derive_energy_from_mass(
    pt: torch.Tensor,
    eta: torch.Tensor,
    rest_mass: float,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Compute energy from transverse momentum, pseudorapidity and rest mass."""
    if rest_mass < 0.0:
        raise ValueError("rest_mass must be non-negative when deriving energy.")

    # use exp-based cosh for ONNX compatibility: cosh(x) = (e^x + e^(-x)) / 2
    cosh_eta = (torch.exp(eta) + torch.exp(-eta)) * 0.5
    energy_sq = (pt * cosh_eta) ** 2 + rest_mass * rest_mass
    return torch.sqrt(torch.clamp(energy_sq, min=epsilon))


class PairwiseFeaturesCalculator(ParticleFeatureCalculator):
    def __init__(
        self,
        epsilon: float = 1e-6,
        use_log: bool = True,
        log_kind: str = "log1p",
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
            Whether to apply a log transformation to the kinematic
            features, by default True. MET and ftag channels are never
            log-transformed (they are bounded or already logged).
        log_kind : str, optional
            Which log the kinematic features use, `"log1p"` (default) or
            `"log"`. `"log"` is `log(clamp(x, epsilon))`.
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

        self.log_kind = str(log_kind)
        if self.log_kind not in ("log1p", "log"):
            raise ValueError(f"log_kind must be 'log1p' or 'log', got {self.log_kind!r}.")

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

    def _log_kinematic(self, x: torch.Tensor) -> torch.Tensor:
        """The configured log transform of the kinematic pair channels."""
        if self.log_kind == "log":
            return self._log_clamp(x)

        return self._log1p_clamp(x)

    def is_in_onnx_export(self) -> bool:
        """True when the full `(B, N, N, C)` matrix must be built instead of pair rows."""
        return torch.onnx.is_in_onnx_export() or self._force_is_in_onnx_export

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
        # use exp-based sinh for ONNX compatibility: sinh(x) = (e^x - e^(-x)) / 2
        sinh_eta = (torch.exp(eta) - torch.exp(-eta)) * 0.5
        return pt * sinh_eta

    def _calculate_rapidity(self, pz: torch.Tensor, energy: torch.Tensor) -> torch.Tensor:
        e_plus_pz = torch.clamp(energy + pz, min=self.epsilon)
        e_minus_pz = torch.clamp(energy - pz, min=self.epsilon)

        rapidity = 0.5 * self._log_clamp(e_plus_pz / e_minus_pz)
        return rapidity

    @staticmethod
    def _scatter_pair_rows(pair_features: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Mirror `(B, P, C)` pair rows into the symmetric `(B, N, N, C)` matrix."""
        b, n = mask.shape
        i, j = tril_pair_indices(n, pair_features.device)

        features = pair_features.new_zeros(b, n, n, pair_features.shape[-1])
        features[:, i, j, :] = pair_features
        features[:, j, i, :] = pair_features  # mirror to upper triangle

        return features, mask.unsqueeze(2) | mask.unsqueeze(1)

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
        """Return ParT-style pairwise features with shape (B, N, N, C)."""
        if self.is_in_onnx_export():
            with torch.amp.autocast(device_type=pt.device.type, enabled=False):
                return self._forward_full_matrix(
                    pt.float(),
                    eta.float(),
                    phi.float(),
                    energy.float(),
                    mask,
                    flavor.float() if flavor is not None else None,
                    met_features.float() if met_features is not None else None,
                )

        pair_features, _ = self.pair_forward(pt, eta, phi, energy, mask, flavor, met_features)
        return self._scatter_pair_rows(pair_features, mask)

    @torch.no_grad()
    def pair_forward(
        self,
        pt: torch.Tensor,
        eta: torch.Tensor,
        phi: torch.Tensor,
        energy: torch.Tensor,
        mask: torch.Tensor,
        flavor: torch.Tensor | None = None,
        met_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the `(B, P, C)` lower-triangle pair rows and their `(B, P)` mask."""
        with torch.amp.autocast(device_type=pt.device.type, enabled=False):
            return self._forward_triangular(
                pt.float(),
                eta.float(),
                phi.float(),
                energy.float(),
                mask,
                flavor.float() if flavor is not None else None,
                met_features.float() if met_features is not None else None,
            )

    def _pair_channels(
        self,
        pt: torch.Tensor,
        eta: torch.Tensor,
        phi: torch.Tensor,
        energy: torch.Tensor,
        mask: torch.Tensor,
        flavor: torch.Tensor | None,
        met_features: torch.Tensor | None,
        pair: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    ) -> list[torch.Tensor]:
        """Enabled pair channels in order, one tensor per channel.

        `pair(t)` makes the two per-pair views of a per-particle tensor `t`.
        `t_i` holds the value of the first particle of each pair. `t_j` holds
        the value of the second particle. On the full-matrix path the views
        are `(B, N, 1)` and `(B, 1, N)`, and each formula expands them to the
        `(B, N, N)` matrix through broadcasting. On the triangular path the
        views are `(B, P)` rows, with one entry for each lower-triangle pair.
        """
        need_m2_raw = self.use_m2 or (self.ftag is not None and self.ftag.needs_mass)
        need_momenta = need_m2_raw or self._need_fw

        # per-particle intermediates, each passed through `pair` at most once
        if self.use_delta_r or self.use_kt or need_momenta:
            pz = self._calculate_pz(pt, eta)

        if self.use_kt or self.use_z or self.use_m_t:
            pt_i, pt_j = pair(pt)

        if self.use_delta_r or self.use_kt or self.use_m_t:
            phi_i, phi_j = pair(phi)
            delta_phi = self._wrap_delta_phi(phi_i - phi_j)

        if need_momenta:
            px = pt * torch.cos(phi)
            py = pt * torch.sin(phi)
            px_i, px_j = pair(px)
            py_i, py_j = pair(py)
            pz_i, pz_j = pair(pz)

        calculated: list[torch.Tensor] = []

        if self.use_delta_r or self.use_kt:
            rapidity = self._calculate_rapidity(pz, energy)
            rap_i, rap_j = pair(rapidity)

            delta_r = ((rap_i - rap_j).square() + delta_phi.square()).clamp(min=self.epsilon).sqrt()

            if self.use_delta_r:
                calculated.append(self._log_kinematic(delta_r) if self.use_log else delta_r)

        if self.use_kt:
            kt = torch.minimum(pt_i, pt_j) * delta_r

            if self.use_log:
                kt = self._log_kinematic(kt)

            calculated.append(kt)

        if self.use_z:
            z = torch.minimum(pt_i, pt_j) / (pt_i + pt_j + self.epsilon)

            if self.use_log:
                z = self._log_kinematic(z)

            calculated.append(z)

        if need_m2_raw:
            energy_i, energy_j = pair(energy)

            sum_px = px_i + px_j
            sum_py = py_i + py_j
            sum_pz = pz_i + pz_j
            sum_energy = energy_i + energy_j

            # invariant mass squared
            m2_raw = sum_energy.square() - sum_px.square() - sum_py.square() - sum_pz.square()

            if self.use_m2:
                calculated.append(self._log_kinematic(m2_raw) if self.use_log else m2_raw)

        if self.use_m_t:
            # transverse mass squared: m_T^2 = 2 * pt_i * pt_j * (1 - cos(delta_phi))
            m_t_sq = 2 * pt_i * pt_j * (1 - torch.cos(delta_phi))

            if self.use_log:
                m_t_sq = self._log_kinematic(m_t_sq)

            calculated.append(m_t_sq)

        if self._need_fw:
            # energy-weighted Legendre kernels |p_i||p_j| P_l(cos theta_ij) for l=1..4,
            # 3-momentum magnitudes per particle (B, N), then paired
            p_mag = (px.square() + py.square() + pz.square()).clamp(min=self.epsilon).sqrt()
            p_mag_i, p_mag_j = pair(p_mag)
            weight = p_mag_i * p_mag_j

            dot = px_i * px_j + py_i * py_j + pz_i * pz_j
            x = (dot / (weight + self.epsilon)).clamp(-1.0, 1.0)

            x2 = x * x

            if self.use_fw_l1:
                val = weight * x
                calculated.append(self._signed_log1p(val) if self.use_log else val)

            if self.use_fw_l2:
                val = weight * (1.5 * x2 - 0.5)
                calculated.append(self._signed_log1p(val) if self.use_log else val)

            if self.use_fw_l3:
                val = weight * (2.5 * x2 * x - 1.5 * x)
                calculated.append(self._signed_log1p(val) if self.use_log else val)

            if self.use_fw_l4:
                val = weight * (4.375 * x2 * x2 - 3.75 * x2 + 0.375)
                calculated.append(self._signed_log1p(val) if self.use_log else val)

        if self.met is not None:
            if met_features is None:
                raise RuntimeError("PairwiseFeaturesCalculator has MET channels but `met_features` was not passed.")

            f_i, f_j = pair(met_features)
            calculated.extend(self.met.pair_channels(f_i, f_j))

        if self.ftag is not None:
            if flavor is None:
                raise RuntimeError("PairwiseFeaturesCalculator has ftag channels but `flavor` was not passed.")

            w = self.ftag.quantile_weight(flavor).masked_fill(mask, 0.0)  # (B, N)
            w_i, w_j = pair(w)

            m: torch.Tensor | None = None
            if self.ftag.needs_mass:
                m = m2_raw.clamp(min=self.epsilon).sqrt()

            calculated.extend(self.ftag.pair_channels(w_i, w_j, m))

        return calculated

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
        """Full `(B, N, N, C)` matrix via broadcast pair views (ONNX-compatible)."""

        def pair(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return t.unsqueeze(2), t.unsqueeze(1)

        # True if either particle is padded (B, N, N)
        pair_mask = mask.unsqueeze(2) | mask.unsqueeze(1)

        calculated = self._pair_channels(pt, eta, phi, energy, mask, flavor, met_features, pair)

        features = torch.stack(calculated, dim=-1)  # (B, N, N, C)
        features.masked_fill_(pair_mask.unsqueeze(-1), 0.0)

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
        """Lower triangle + diagonal pair rows `(B, P, C)` and their mask (not ONNX-compatible)."""
        n = pt.shape[1]

        # lower triangular indices including diagonal (self-interaction features)
        i, j = tril_pair_indices(n, pt.device)

        def pair(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return t[:, i], t[:, j]

        # True if either particle is padded (B, num_pairs)
        pair_mask = mask[:, i] | mask[:, j]

        calculated = self._pair_channels(pt, eta, phi, energy, mask, flavor, met_features, pair)

        pair_features = torch.stack(calculated, dim=-1)  # (B, num_pairs, C)
        pair_features.masked_fill_(pair_mask.unsqueeze(-1), 0.0)

        return pair_features, pair_mask


class PerChannelAffine(nn.Module):
    """Learnable per-channel affine `y = x * weight + bias` over the last (feature) dim."""

    def __init__(self, num_channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight + self.bias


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

    def is_in_onnx_export(self) -> bool:
        """True when the bias must be built from the full matrix instead of pair rows."""
        return torch.onnx.is_in_onnx_export() or self._force_is_in_onnx_export

    def forward(self, pairwise_features: torch.Tensor) -> torch.Tensor | list[torch.Tensor]:
        """Embed pairwise features.

        Training goes through `pair_forward` instead, which takes the compact
        pair rows and skips the padded ones.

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
        if self.is_in_onnx_export():
            biases = self._forward_full_matrix(pairwise_features)
        else:
            biases = self._forward_triangular(pairwise_features)

        return biases[0] if self.num_layers == 1 else biases

    def pair_forward(
        self,
        pair_features: torch.Tensor,
        pair_mask: torch.Tensor,
        num_tokens: int,
    ) -> torch.Tensor | list[torch.Tensor]:
        """Embed compact `(B, P, C)` pair rows into the `(B, output_dim, N, N)` bias.

        Only pairs whose two particles are both real reach the feed-forward stack.

        Parameters
        ----------
        pair_features : torch.Tensor
            `(B, P, C)` pair rows from `PairwiseFeaturesCalculator.pair_forward`.
        pair_mask : torch.Tensor
            `(B, P)`, True where either particle of the pair is padded.
        num_tokens : int
            `N`, the token-axis length of the bias to build.

        Returns
        -------
        torch.Tensor | list[torch.Tensor]
            Same as `forward`: one bias tensor when `num_layers == 1`,
            otherwise a list of `num_layers` of them.

        """
        b = pair_features.shape[0]
        n = num_tokens
        i, j = tril_pair_indices(n, pair_features.device)

        batch_idx, pair_idx = valid_pair_index(pair_mask)
        h = self.shared_lin(pair_features[batch_idx, pair_idx])  # (T, hidden_dim)

        # flat NxN positions of each kept row and of its mirror image
        lower = i[pair_idx] * n + j[pair_idx]
        upper = j[pair_idx] * n + i[pair_idx]

        biases: list[torch.Tensor] = []
        for head in self.head_projs:
            embedded = head(h)  # (T, output_dim)

            output = embedded.new_zeros(b, n * n, self.output_dim)
            output[batch_idx, lower] = embedded
            output[batch_idx, upper] = embedded

            biases.append(output.permute(0, 2, 1).reshape(b, self.output_dim, n, n))

        return biases[0] if self.num_layers == 1 else biases

    def _forward_full_matrix(self, pairwise_features: torch.Tensor) -> list[torch.Tensor]:
        """Full NxN matrix processing (ONNX-compatible)."""
        b, n, _, _ = pairwise_features.shape

        # shared shared linear: (B, N, N, C) -> (B, N, N, hidden_dim)
        h = self.shared_lin(pairwise_features)

        # per-head projections: each (B, N, N, output_dim) -> (B, output_dim, N, N)
        outputs: list[torch.Tensor] = []
        for head in self.head_projs:
            out = head(h).permute(0, 3, 1, 2).reshape(b, self.output_dim, n, n)
            outputs.append(out)

        return outputs

    def _forward_triangular(self, pairwise_features: torch.Tensor) -> list[torch.Tensor]:
        """Lower triangle + diagonal processing with mirroring (faster, not ONNX-compatible)."""
        b, n, _, _ = pairwise_features.shape

        # get lower triangular indices including diagonal (self-interaction)
        i, j = tril_pair_indices(n, pairwise_features.device)

        # shared shared linear on lower triangle: (B, num_pairs, C) -> (B, num_pairs, hidden_dim)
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
