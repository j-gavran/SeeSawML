import functools
from collections.abc import Callable

import torch
from torch import nn

from seesawml.models.attention.particle_attention.calculator_base import ParticleFeatureCalculator
from seesawml.models.attention.particle_attention.ftag import FTagPairwiseFeatures
from seesawml.models.attention.particle_attention.met import METPairwiseFeatures
from seesawml.models.components.ff_blocks import select_ff_block
from seesawml.models.components.masked_batchnorm import MaskedBatchNorm1d


@functools.lru_cache(maxsize=64)
def _tril_pair_indices_eager(num_tokens: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Eager-mode cache behind `tril_pair_indices`, one entry per `(N, device)`."""
    i, j = torch.tril_indices(num_tokens, num_tokens, offset=0, device=device)
    return i, j


def _tril_row_col(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Row and column of lower-triangle pair `p`, in `torch.tril_indices` order (row-major, diagonal included)."""
    # pair `p` sits in row `i`, the largest `i` with `i (i + 1) / 2 <= p`: float root, then an exact integer fix-up
    i = ((torch.sqrt(8.0 * p.to(torch.float32) + 1.0) - 1.0) * 0.5).floor().to(torch.long)
    i = i - (i * (i + 1) // 2 > p).to(torch.long) + ((i + 1) * (i + 2) // 2 <= p).to(torch.long)
    j = p - i * (i + 1) // 2
    return i, j


def _tril_pair_indices_traced(num_tokens: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Same indices as `torch.tril_indices`, in closed form so `num_tokens` stays symbolic under `torch.compile`."""
    # `torch.tril_indices` takes plain `int` sizes and would specialise the graph on `N`
    # (one recompile per token count). `arange` and integer arithmetic keep it symbolic.
    num_pairs = num_tokens * (num_tokens + 1) // 2
    return _tril_row_col(torch.arange(num_pairs, device=device))


def tril_pair_indices(num_tokens: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Row and column indices of the lower triangle, diagonal included.

    The pair matrix is symmetric and its diagonal carries the self-interaction
    features, so these `N (N + 1) / 2` positions describe it fully.
    """
    if torch.compiler.is_compiling():
        return _tril_pair_indices_traced(num_tokens, device)

    return _tril_pair_indices_eager(num_tokens, device)


def count_valid_pairs(valid: torch.Tensor) -> int:
    """Lower-triangle pairs of real tokens over the batch, `sum_b n_b (n_b + 1) / 2`. Syncs with the device."""
    lens = valid.sum(dim=1)
    return int((lens * (lens + 1) // 2).sum().item())


def enumerate_valid_pairs(valid: torch.Tensor, num_pairs: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batch, row and column index of every lower-triangle pair of two real tokens, three `(T,)` tensors."""
    batch_size, num_tokens = valid.shape
    device = valid.device

    lens = valid.sum(dim=1)
    pairs_per_sample = lens * (lens + 1) // 2
    starts = torch.cumsum(pairs_per_sample, dim=0) - pairs_per_sample  # first pair of each sample

    # rank of each real token among its sample's real tokens, and the inverse map rank -> position
    # (padding is parked in a spare column, so the scatter never collides with a real rank)
    rank = torch.cumsum(valid.to(torch.long), dim=1) - 1
    positions = torch.arange(num_tokens, device=device).expand(batch_size, num_tokens)
    rank_to_position = torch.zeros(batch_size, num_tokens + 1, dtype=torch.long, device=device)
    rank_to_position.scatter_(1, torch.where(valid, rank, num_tokens), positions)

    pair = torch.arange(num_pairs, device=device)
    batch_idx = torch.bucketize(pair, starts, right=True) - 1
    row_rank, col_rank = _tril_row_col(pair - starts[batch_idx])

    return batch_idx, rank_to_position[batch_idx, row_rank], rank_to_position[batch_idx, col_rank]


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
        kinematics_dtype: torch.dtype = torch.float32,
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
        kinematics_dtype : torch.dtype, optional
            The dtype the kinematic channels are computed in, float32 by
            default. The channels come out in float32 either way.

        """
        super().__init__(epsilon=epsilon)
        self.kinematics_dtype = kinematics_dtype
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
    def _scatter_pair_rows(
        pair_features: torch.Tensor,
        mask: torch.Tensor,
        batch_idx: torch.Tensor,
        row_idx: torch.Tensor,
        col_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Mirror `(T, C)` pair rows into the symmetric `(B, N, N, C)` matrix."""
        b, n = mask.shape

        features = pair_features.new_zeros(b, n, n, pair_features.shape[-1])
        features[batch_idx, row_idx, col_idx] = pair_features
        features[batch_idx, col_idx, row_idx] = pair_features  # mirror to upper triangle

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
                    pt.to(self.kinematics_dtype),
                    eta.to(self.kinematics_dtype),
                    phi.to(self.kinematics_dtype),
                    energy.to(self.kinematics_dtype),
                    mask,
                    flavor.float() if flavor is not None else None,
                    met_features.float() if met_features is not None else None,
                )

        # eager convenience path: counting the pairs syncs once
        valid = ~mask
        batch_idx, row_idx, col_idx = enumerate_valid_pairs(valid, count_valid_pairs(valid))
        pair_features, _ = self.pair_forward(
            pt, eta, phi, energy, mask, batch_idx, row_idx, col_idx, flavor, met_features
        )
        return self._scatter_pair_rows(pair_features, mask, batch_idx, row_idx, col_idx)

    @torch.no_grad()
    def pair_forward(
        self,
        pt: torch.Tensor,
        eta: torch.Tensor,
        phi: torch.Tensor,
        energy: torch.Tensor,
        mask: torch.Tensor,
        batch_idx: torch.Tensor,
        row_idx: torch.Tensor,
        col_idx: torch.Tensor,
        flavor: torch.Tensor | None = None,
        met_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the `(T, C)` feature rows of the pairs `(batch_idx, row_idx, col_idx)` and their `(T,)` mask.

        `mask` is `(B, N)`, True for padded or otherwise excluded tokens. A pair with
        such a token is masked and its row zeroed, so the enumeration may cover
        every real token of a sample (see `enumerate_valid_pairs`).
        """
        with torch.amp.autocast(device_type=pt.device.type, enabled=False):
            return self._forward_pairs(
                pt.to(self.kinematics_dtype),
                eta.to(self.kinematics_dtype),
                phi.to(self.kinematics_dtype),
                energy.to(self.kinematics_dtype),
                mask,
                batch_idx,
                row_idx,
                col_idx,
                flavor.float() if flavor is not None else None,
                met_features.float() if met_features is not None else None,
            )

    @staticmethod
    def _pair_mass_squared(
        pt: torch.Tensor,
        eta: torch.Tensor,
        phi: torch.Tensor,
        energy: torch.Tensor,
        pair: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        """The squared invariant mass of each pair from float64 kinematics, exact for a light particle with itself."""
        exp_eta, exp_minus_eta = torch.exp(eta), torch.exp(-eta)
        sinh_eta = (exp_eta - exp_minus_eta) * 0.5
        cosh_eta = (exp_eta + exp_minus_eta) * 0.5
        mass_sq = energy.square() - (pt * cosh_eta).square()

        pt_i, pt_j = pair(pt)
        energy_i, energy_j = pair(energy)
        sinh_i, sinh_j = pair(sinh_eta)
        mass_i, mass_j = pair(mass_sq)
        phi_i, phi_j = pair(phi)
        # cos(dphi) as 1 - 2 sin^2(dphi / 2), whose float32 sin keeps the precision of a pair close in phi
        sin_half_dphi = torch.sin((0.5 * (phi_i - phi_j)).float()).to(pt.dtype)
        cos_dphi = 1 - 2 * sin_half_dphi.square()

        return mass_i + mass_j + 2 * (energy_i * energy_j - pt_i * pt_j * (cos_dphi + sinh_i * sinh_j))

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
        `(B, N, N)` matrix through broadcasting. On the pair path the views
        are `(T,)` rows, one entry for each enumerated pair.
        """
        precise = (pt, eta, phi, energy)
        pt, eta, phi, energy = (t.float() for t in precise)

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
            if self.kinematics_dtype == torch.float64:
                m2_raw = self._pair_mass_squared(*precise, pair).float()
            else:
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
            if self.kinematics_dtype == torch.float64:
                # 1 - cos(delta_phi) as 2 sin^2(delta_phi / 2): precise even in float32, so m_t stays float32
                m_t_sq = 4 * pt_i * pt_j * torch.sin(0.5 * (phi_i - phi_j)).square()
            else:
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

    def _forward_pairs(
        self,
        pt: torch.Tensor,
        eta: torch.Tensor,
        phi: torch.Tensor,
        energy: torch.Tensor,
        mask: torch.Tensor,
        batch_idx: torch.Tensor,
        row_idx: torch.Tensor,
        col_idx: torch.Tensor,
        flavor: torch.Tensor | None = None,
        met_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`(T, C)` rows of the given pairs and their `(T,)` mask, masked rows zeroed (not ONNX-compatible)."""

        def pair(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return t[batch_idx, row_idx], t[batch_idx, col_idx]

        # True if either particle is excluded (T,)
        pair_mask = mask[batch_idx, row_idx] | mask[batch_idx, col_idx]

        calculated = self._pair_channels(pt, eta, phi, energy, mask, flavor, met_features, pair)

        pair_features = torch.stack(calculated, dim=-1)  # (T, C)
        pair_features.masked_fill_(pair_mask.unsqueeze(-1), 0.0)

        return pair_features, pair_mask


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
        input_norm: bool = True,
        zero_init_head: bool = False,
        per_layer_affine: bool = False,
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
            Number of biases returned (one per encoder layer when `> 1`). Each
            has its own head projection unless `per_layer_affine`. Default `1`
            (a single shared bias).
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
            Residual connection around each stacked feed-forward block. Default `True`.
        input_norm : bool, optional
            Standardise the raw pair channels with a masked batch norm. Training
            also normalises with its cumulative running statistics.
        zero_init_head : bool, optional
            Zero the head projections, so the bias is exactly zero until the
            embedder has learned one. A pretrained encoder then starts without
            a pair bias it was not trained with. Default `False`.
        per_layer_affine : bool, optional
            Build every layer's bias from one shared head `U` as
            `scale[layer, head] * U + shift[layer, head]`, starting at the shared
            bias. Adds `2 * num_layers * num_heads` parameters. Default `False`.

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

        self.input_norm = (
            MaskedBatchNorm1d(input_dim, momentum=None, train_with_running_stats=True) if input_norm else None
        )

        self.shared_lin = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            select_ff_block(
                activation,
                dim=hidden_dim,
                mult=mult,
                dropout=dropout,
                norm_type=norm_type,
                depth=depth,
                residual=residual,
            ),
        )

        heads = [nn.Linear(hidden_dim, num_heads) for _ in range(1 if per_layer_affine else num_layers)]
        if zero_init_head:
            for head in heads:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

        self.head_projs = nn.ModuleList(heads)

        # one 1-D (num_heads,) vector per layer, so the optimizer keeps them out of weight decay
        self.per_layer_affine = per_layer_affine
        self.layer_scales = nn.ParameterList()
        self.layer_shifts = nn.ParameterList()
        if per_layer_affine:
            for _ in range(num_layers):
                self.layer_scales.append(nn.Parameter(torch.ones(num_heads)))
                self.layer_shifts.append(nn.Parameter(torch.zeros(num_heads)))

        self._force_is_in_onnx_export = False

    def _layer_projections(self, h: torch.Tensor) -> list[torch.Tensor]:
        """Project the trunk output `(..., hidden_dim)` to one `(..., output_dim)` tensor per layer."""
        if not self.per_layer_affine:
            return [head(h) for head in self.head_projs]

        shared = self.head_projs[0](h)

        projections: list[torch.Tensor] = []
        for scale, shift in zip(self.layer_scales, self.layer_shifts, strict=True):
            projections.append(shared * scale.to(shared.dtype) + shift.to(shared.dtype))

        return projections

    def is_in_onnx_export(self) -> bool:
        """True when the bias must be built from the full matrix instead of pair rows."""
        return torch.onnx.is_in_onnx_export() or self._force_is_in_onnx_export

    def _normalise(self, x: torch.Tensor, keep: torch.Tensor | None) -> torch.Tensor:
        """Masked batch norm of the `(..., C)` channels over the entries with `keep: (..., C)` set, same shape back."""
        if self.input_norm is None:
            return x

        channels = x.shape[-1]
        # the norm wants (N, C, L) with the mask (N, C, L): one "sample" holding every pair
        flat = x.reshape(-1, channels).transpose(0, 1).unsqueeze(0)
        flat_keep = keep.reshape(-1, channels).transpose(0, 1).unsqueeze(0).to(x.dtype) if keep is not None else None
        out = self.input_norm(flat, flat_keep)
        return out.squeeze(0).transpose(0, 1).reshape(x.shape)

    def forward(
        self, pairwise_features: torch.Tensor, channel_gate: torch.Tensor | None = None
    ) -> torch.Tensor | list[torch.Tensor]:
        """Embed pairwise features.

        Training goes through `pair_forward` instead, which embeds only the
        enumerated pairs of real particles.

        Parameters
        ----------
        pairwise_features : torch.Tensor
            Pairwise features of shape (B, N, N, C).
        channel_gate : torch.Tensor or None
            `(B, N, N, C)` bool, True where a pair's modalities enable the
            channel. Only the input norm reads it, to keep gated zeros out of
            its statistics and at zero.

        Returns
        -------
        torch.Tensor | list[torch.Tensor]
            Either a single bias tensor `(B, output_dim, N, N)` (when
            `num_layers == 1`) or a list of `num_layers` such tensors.

        """
        if self.is_in_onnx_export():
            biases = self._forward_full_matrix(pairwise_features, channel_gate)
        else:
            biases = self._forward_triangular(pairwise_features, channel_gate)

        return biases[0] if self.num_layers == 1 else biases

    def pair_forward(
        self,
        pair_features: torch.Tensor,
        pair_mask: torch.Tensor,
        batch_idx: torch.Tensor,
        row_idx: torch.Tensor,
        col_idx: torch.Tensor,
        batch_size: int,
        num_tokens: int,
        channel_gate: torch.Tensor | None = None,
    ) -> torch.Tensor | list[torch.Tensor]:
        """Embed `(T, C)` pair rows into the `(B, output_dim, N, N)` bias.

        Parameters
        ----------
        pair_features : torch.Tensor
            `(T, C)` rows from `PairwiseFeaturesCalculator.pair_forward`.
        pair_mask : torch.Tensor
            `(T,)`, True for pairs with an excluded token. Their bias entries stay zero.
        batch_idx : torch.Tensor
            `(T,)` sample of each row, from `enumerate_valid_pairs`.
        row_idx : torch.Tensor
            `(T,)` first token of each pair, the lower-triangle row.
        col_idx : torch.Tensor
            `(T,)` second token of each pair, the lower-triangle column (`col_idx <= row_idx`).
        batch_size : int
            `B`, the batch axis of the bias to build.
        num_tokens : int
            `N`, the token axis of the bias to build.
        channel_gate : torch.Tensor or None
            `(T, C)` bool, True where the pair's modalities enable the channel.

        Returns
        -------
        torch.Tensor | list[torch.Tensor]
            Same as `forward`: one bias tensor when `num_layers == 1`,
            otherwise a list of `num_layers` of them.

        """
        n = num_tokens
        if self.input_norm is not None:
            live = (~pair_mask).unsqueeze(-1).expand_as(pair_features)  # (T, C)
            pair_features = self._normalise(pair_features, live if channel_gate is None else live & channel_gate)

        h = self.shared_lin(pair_features)  # (T, hidden_dim)
        keep = (~pair_mask).unsqueeze(-1).to(h.dtype)

        # flat NxN positions of each row and of its mirror image
        lower = row_idx * n + col_idx
        upper = col_idx * n + row_idx

        biases: list[torch.Tensor] = []
        for projected in self._layer_projections(h):
            embedded = projected * keep  # (T, output_dim)

            output = embedded.new_zeros(batch_size, n * n, self.output_dim)
            output[batch_idx, lower] = embedded
            output[batch_idx, upper] = embedded

            biases.append(output.permute(0, 2, 1).reshape(batch_size, self.output_dim, n, n))

        return biases[0] if self.num_layers == 1 else biases

    def _forward_full_matrix(
        self, pairwise_features: torch.Tensor, channel_gate: torch.Tensor | None
    ) -> list[torch.Tensor]:
        """Full NxN matrix processing (ONNX-compatible)."""
        b, n, _, _ = pairwise_features.shape

        # shared shared linear: (B, N, N, C) -> (B, N, N, hidden_dim)
        h = self.shared_lin(self._normalise(pairwise_features, channel_gate))

        # per-head projections: each (B, N, N, output_dim) -> (B, output_dim, N, N)
        outputs: list[torch.Tensor] = []
        for projected in self._layer_projections(h):
            out = projected.permute(0, 3, 1, 2).reshape(b, self.output_dim, n, n)
            outputs.append(out)

        return outputs

    def _forward_triangular(
        self, pairwise_features: torch.Tensor, channel_gate: torch.Tensor | None
    ) -> list[torch.Tensor]:
        """Lower triangle + diagonal processing with mirroring (faster, not ONNX-compatible)."""
        b, n, _, _ = pairwise_features.shape

        # get lower triangular indices including diagonal (self-interaction)
        i, j = tril_pair_indices(n, pairwise_features.device)

        # shared shared linear on lower triangle: (B, num_pairs, C) -> (B, num_pairs, hidden_dim)
        gate = channel_gate[:, i, j, :] if channel_gate is not None else None
        h = self.shared_lin(self._normalise(pairwise_features[:, i, j, :], gate))

        outputs: list[torch.Tensor] = []
        for projected in self._layer_projections(h):
            # (B, num_pairs, output_dim) -> (B, output_dim, num_pairs)
            embedded = projected.permute(0, 2, 1)
            output = embedded.new_zeros(b, self.output_dim, n, n)
            output[:, :, i, j] = embedded
            output[:, :, j, i] = embedded
            outputs.append(output)

        return outputs
