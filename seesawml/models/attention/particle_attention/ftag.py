import torch
from torch import nn

FTAG_QUANTITIES: tuple[str, ...] = ("ftag_min", "ftag_prod", "ftag_mass_window")


def build_ftag_bin_weights(
    num_bins: int,
    prior_weights: dict[int, float] | None = None,
    zero_bins: list[int] | tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Static per-bin charm weight table `w[bin]` in `[0, 1]`.

    `prior_weights` is a `{quantile_bin: weight}` map (index = `bin + 1`, so `-1`
    "untagged" sets `w[0]`). Bins absent from the map keep the neutral `0.5`.
    `zero_bins` lists quantile bins whose weight is forced to exactly `0`,
    excluding their jets from every ftag channel.
    """
    weights = torch.full((num_bins,), 0.5)

    if prior_weights is not None:
        for q_bin, weight in prior_weights.items():
            idx = int(q_bin) + 1
            if not 0 <= idx < num_bins:
                raise ValueError(f"ftag prior_weights bin {q_bin} out of range [-1, {num_bins - 2}].")
            w = float(weight)
            if not 0.0 <= w <= 1.0:
                raise ValueError(f"ftag prior_weights[{q_bin}] = {w} must be in [0, 1].")
            weights[idx] = w

    if zero_bins is not None:
        for q_bin in zero_bins:
            idx = int(q_bin) + 1
            if not 0 <= idx < num_bins:
                raise ValueError(f"ftag zero_bins bin {q_bin} out of range [-1, {num_bins - 2}].")
            weights[idx] = 0.0

    return weights


class FTagPairwiseFeatures(nn.Module):
    """Static per-pair flavor-tag channels for the shared pairwise embedder.

    Supported quantities:

    - `ftag_min`         : `min(w_i, w_j)`
    - `ftag_prod`        : `w_i * w_j`
    - `ftag_mass_window` : `(w_i * w_j) * exp(-((m - mu)^2) / (2 sigma^2))` -
      the gated Gaussian resonance window with fixed `mu` / `sigma`
    """

    bin_weights: torch.Tensor

    def __init__(
        self,
        quantities: tuple[str, ...] | list[str],
        num_bins: int = 8,
        prior_weights: dict[int, float] | None = None,
        zero_bins: list[int] | tuple[int, ...] | None = None,
        mass_mu: float = 110.0,
        mass_sigma: float = 25.0,
    ) -> None:
        super().__init__()

        quantities = tuple(quantities)
        if not quantities:
            raise ValueError("FTagPairwiseFeatures: `quantities` must be non-empty.")

        for q in quantities:
            if q not in FTAG_QUANTITIES:
                raise ValueError(f"Unknown ftag quantity {q!r}. Available: {FTAG_QUANTITIES}")

        if mass_sigma <= 0.0:
            raise ValueError(f"FTagPairwiseFeatures: `mass_sigma` must be positive, got {mass_sigma}.")

        self.quantities = quantities
        self.num_bins = int(num_bins)
        self.mass_mu = float(mass_mu)
        self.mass_sigma = float(mass_sigma)

        self.register_buffer(
            "bin_weights",
            build_ftag_bin_weights(self.num_bins, prior_weights, zero_bins),
            persistent=False,
        )

    @property
    def channel_names(self) -> tuple[str, ...]:
        """Channel names in the order `pair_channels` emits them."""
        return self.quantities

    @property
    def needs_mass(self) -> bool:
        """Whether `pair_channels` requires the linear pair mass `m`."""
        return "ftag_mass_window" in self.quantities

    def quantile_weight(self, q: torch.Tensor) -> torch.Tensor:
        """Per-jet weight `w` in [0, 1] from the quantile `q` (B, N).

        `q` is the raw bin in {-1, ..., `num_bins` - 2} (float), index = `bin + 1`
        routes the `-1` "untagged" to `w[0]`. `round`/`clamp` guard float drift
        and out-of-range values.
        """
        idx = (q + 1.0).round().long().clamp(0, self.num_bins - 1)
        return self.bin_weights[idx]

    def pair_channels(
        self,
        w_i: torch.Tensor,
        w_j: torch.Tensor,
        m: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """Selected symmetric per-pair quantities, one tensor per channel.

        `w_i` / `w_j` are the per-jet weights broadcast over pairs - either
        `(B, num_pairs)` (triangular path) or `(B, N, 1)` / `(B, 1, N)`
        (full-matrix path). `ftag_mass_window` additionally needs the linear
        pair mass `m` with the matching pair shape.
        """
        prod = w_i * w_j

        feats: list[torch.Tensor] = []
        for quantity in self.quantities:
            if quantity == "ftag_min":
                feats.append(torch.minimum(w_i, w_j))
            elif quantity == "ftag_prod":
                feats.append(prod)
            elif quantity == "ftag_mass_window":
                if m is None:
                    raise RuntimeError("ftag_mass_window requires the linear pair mass `m`.")
                window = torch.exp(-((m - self.mass_mu) ** 2) / (2.0 * self.mass_sigma**2))
                feats.append(prod * window)

        return feats
