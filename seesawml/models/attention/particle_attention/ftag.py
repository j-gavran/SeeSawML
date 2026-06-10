import math

import torch
from torch import nn

from seesawml.models.attention.particle_attention.pairwise_features import (
    ParticleFeatureCalculator,
    build_pairwise_mlp,
)

FTAG_QUANTITIES: tuple[str, ...] = ("ftag_min", "ftag_prod", "ftag_mass_window")


class FTagFeatureCalculator(ParticleFeatureCalculator):
    """Per-pair invariant mass for the ftag bias (the only non-differentiable ingredient)."""

    def __init__(self) -> None:
        super().__init__()

    @torch.no_grad()
    def forward(
        self,
        pt: torch.Tensor,
        eta: torch.Tensor,
        phi: torch.Tensor,
        energy: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(m, pair_mask)`.

        Parameters
        ----------
        pt, eta, phi, energy : torch.Tensor
            Per-particle kinematics, shape (B, N).
        mask : torch.Tensor
            Boolean mask where True indicates a padded particle, shape (B, N).

        Returns
        -------
        m : torch.Tensor
            Linear pair invariant mass (B, N, N), GeV.
        pair_mask : torch.Tensor
            True where either particle in the pair is padded (B, N, N).
        """
        with torch.amp.autocast(device_type=pt.device.type, enabled=False):
            pt = pt.float()
            eta = eta.float()
            phi = phi.float()
            energy = energy.float()

            # 4-momentum components (exp-based sinh for ONNX compatibility)
            px = pt * torch.cos(phi)
            py = pt * torch.sin(phi)
            pz = pt * ((torch.exp(eta) - torch.exp(-eta)) * 0.5)

            # sum of 4-momenta over pairs: (B, N, N)
            sum_px = px.unsqueeze(2) + px.unsqueeze(1)
            sum_py = py.unsqueeze(2) + py.unsqueeze(1)
            sum_pz = pz.unsqueeze(2) + pz.unsqueeze(1)
            sum_e = energy.unsqueeze(2) + energy.unsqueeze(1)

            m2_raw = sum_e.square() - sum_px.square() - sum_py.square() - sum_pz.square()
            m = m2_raw.clamp(min=self.epsilon).sqrt()  # (B, N, N)

            pair_mask = mask.unsqueeze(2) | mask.unsqueeze(1)  # (B, N, N)

            return m, pair_mask


class PairwiseFTagEmbedder(nn.Module):
    """Learnable flavor-tag per-head attention bias.

    Computes a selectable set of symmetric per-pair flavor quantities and embeds
    them into a `(B, H, N, N)` additive attention bias. All quantities are
    built from one shared, learnable per-bin charm weight `w[bin] = sigmoid(bin_logit)[bin]`.

    Supported quantities:

    - `ftag_min`         : `min(w_i, w_j)`
    - `ftag_prod`        : `w_i * w_j`
    - `ftag_mass_window` : `(w_i * w_j) * exp(-((m - mu)^2) / (2 sigma^2))` -
      the gated Gaussian resonance window with learnable `mu` / `sigma`
    """

    def __init__(
        self,
        quantities: tuple[str, ...] | list[str],
        num_heads: int,
        bin_weights_learnable: bool = True,
        ftag_mass_mu: float = 110.0,
        ftag_mass_sigma: float = 25.0,
        hidden_dim: int = 128,
        num_ftag_bins: int = 8,
        prior_weights: dict[int, float] | None = None,
        zero_bins: list[int] | None = None,
        depth: int = 2,
        input_affine: bool = False,
        norm_type: str | None = None,
    ) -> None:
        super().__init__()

        quantities = tuple(quantities)
        if not quantities:
            raise ValueError("PairwiseFTagEmbedder: `quantities` must be non-empty.")

        for q in quantities:
            if q not in FTAG_QUANTITIES:
                raise ValueError(f"Unknown ftag quantity {q!r}. Available: {FTAG_QUANTITIES}")

        self.quantities = quantities
        self.num_heads = num_heads
        self.num_ftag_bins = num_ftag_bins
        self._needs_mass = "ftag_mass_window" in quantities

        self.bin_logit = nn.Parameter(
            self._init_bin_logit(prior_weights, num_ftag_bins),
            requires_grad=bin_weights_learnable,
        )
        self.register_buffer("bin_active", self._init_bin_active(zero_bins, num_ftag_bins), persistent=False)

        if self._needs_mass:
            self.mu = nn.Parameter(torch.tensor(float(ftag_mass_mu)))
            self.log_sigma = nn.Parameter(torch.tensor(math.log(float(ftag_mass_sigma))))

        self.embed = build_pairwise_mlp(
            len(quantities),
            hidden_dim,
            depth,
            head_dim=num_heads,
            input_affine=input_affine,
            norm_type=norm_type,
        )

        self._force_is_in_onnx_export = False  # API parity with the other pairwise modules

    @staticmethod
    def _init_bin_logit(prior_weights: dict[int, float] | None, num_ftag_bins: int) -> torch.Tensor:
        """Per-bin logit init.

        Defaults to neutral `w = sigmoid(0) = 0.5` for every bin. `prior_weights` is a
        `{quantile_bin: weight}` map (index = `bin + 1`, so `-1` "untagged" sets `bin_logit[0]`)
        that overrides individual bins via the inverse sigmoid. Bins absent from the map keep the
        neutral `0.5`. Weights are clamped to `(eps, 1 - eps)` so `0`/`1` map to a finite logit.
        """
        bin_logit = torch.zeros(num_ftag_bins)
        if prior_weights is None:
            return bin_logit

        eps = 1e-4
        for q_bin, weight in prior_weights.items():
            idx = int(q_bin) + 1
            if not 0 <= idx < num_ftag_bins:
                raise ValueError(
                    f"PairwiseFTagEmbedder: prior_weights bin {q_bin} out of range [-1, {num_ftag_bins - 2}]."
                )
            w = min(max(float(weight), eps), 1.0 - eps)
            bin_logit[idx] = math.log(w) - math.log1p(-w)

        return bin_logit

    @staticmethod
    def _init_bin_active(zero_bins: list[int] | None, num_ftag_bins: int) -> torch.Tensor:
        """Per-bin hard mask, ones everywhere except `0` at each bin in `zero_bins`.

        `zero_bins` lists quantile bins (index = `bin + 1`) whose weight is forced to exactly `0`,
        excluding their jets from the bias and freezing them (the `0` multiply blocks the gradient).
        """
        bin_active = torch.ones(num_ftag_bins)
        if zero_bins is None:
            return bin_active

        for q_bin in zero_bins:
            idx = int(q_bin) + 1
            if not 0 <= idx < num_ftag_bins:
                raise ValueError(f"PairwiseFTagEmbedder: zero_bins bin {q_bin} out of range [-1, {num_ftag_bins - 2}].")
            bin_active[idx] = 0.0

        return bin_active

    def _quantile_weight(self, q: torch.Tensor) -> torch.Tensor:
        """Per-jet weight `w` in [0, 1) from the quantile `q` (B, N).

        `q` is the raw bin in {-1, ..., `self.num_ftag_bins` - 2} (float), index = `bin + 1`
        routes the `-1` "untagged" to `w[0]`. `round`/`clamp` guard float drift and out-of-range values.
        `bin_active` forces zeroed bins to exactly `0`.
        """
        idx = (q + 1.0).round().long().clamp(0, self.num_ftag_bins - 1)  # (B, N)
        w = torch.sigmoid(self.bin_logit) * self.bin_active  # (self.num_ftag_bins,)
        return w[idx]  # (B, N)

    def _pair_quantities(self, q: torch.Tensor, m: torch.Tensor | None, mask: torch.Tensor) -> torch.Tensor:
        """Stack the selected symmetric per-pair quantities, shape (B, N, N, K).

        Each quantity is built from the shared per-bin weight `w = _quantile_weight(q)`
        (padded slots zeroed). `ftag_mass_window` additionally needs the pair mass `m`.
        """
        b, n = mask.shape
        w = self._quantile_weight(q).masked_fill(mask, 0.0)  # (B, N)
        w_i = w.unsqueeze(2)  # (B, N, 1)
        w_j = w.unsqueeze(1)  # (B, 1, N)
        prod = w_i * w_j  # (B, N, N)

        feats: list[torch.Tensor] = []
        for quantity in self.quantities:
            if quantity == "ftag_min":
                feats.append(torch.minimum(w_i, w_j).expand(b, n, n))
            elif quantity == "ftag_prod":
                feats.append(prod.expand(b, n, n))
            elif quantity == "ftag_mass_window":
                sigma = torch.exp(self.log_sigma)
                window = torch.exp(-((m - self.mu) ** 2) / (2.0 * sigma * sigma))
                feats.append(prod * window)

        return torch.stack(feats, dim=-1)  # (B, N, N, K)

    def forward(
        self,
        q: torch.Tensor | None,
        m: torch.Tensor | None,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the ftag pairwise bias.

        Parameters
        ----------
        q : torch.Tensor | None
            Per-jet quantile (B, N). If None the bias is identically zero.
        m : torch.Tensor | None
            Linear pair invariant mass (B, N, N), required by `ftag_mass_window`.
        mask : torch.Tensor
            Boolean mask where True indicates a padded particle, shape (B, N).

        Returns
        -------
        torch.Tensor
            Pairwise bias, shape (B, H, N, N).
        """
        b, n = mask.shape
        if q is None:
            return mask.new_zeros((b, self.num_heads, n, n), dtype=self.embed[-1].weight.dtype)

        x = self._pair_quantities(q, m, mask)  # (B, N, N, K)
        h = self.embed(x)  # (B, N, N, hidden_dim)
        bias = h.permute(0, 3, 1, 2)  # (B, H, N, N)

        pair_mask = mask.unsqueeze(1) | mask.unsqueeze(2)  # (B, N, N)
        bias = bias.masked_fill(pair_mask.unsqueeze(1), 0.0)

        return bias
