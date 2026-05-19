from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from seesawml.models.components.activations import get_activation


@dataclass(frozen=True)
class PiecewiseSpec:
    n_bins: int | None = None
    learn_bins: bool = True
    bins_per_source: dict[str, Sequence[float]] | None = None
    act: str | None = None


def _compute_bin_fractions(
    x: torch.Tensor,
    bin_lower: torch.Tensor,
    bin_upper: torch.Tensor,
) -> torch.Tensor:
    """Fractional bin occupancy.

    Ramp `i` = `clamp((x - bin_lower_i) / (bin_upper_i - bin_lower_i), 0, 1)`
    - zero at or below `bin_lower_i`, linear in between, one at or above
    `bin_upper_i`.

    `x` has any leading shape `(...,)` - output is `(..., n_ramps)`.
    `bin_lower` / `bin_upper` are each `(n_ramps,)`.

    **Reference:** Gorishniy et al. (2203.05556).
    """
    widths = bin_upper - bin_lower
    # floor avoids division-by-zero when two adjacent boundaries collapse
    safe_widths = torch.clamp(widths, min=1e-8)
    return torch.clamp((x.unsqueeze(-1) - bin_lower) / safe_widths, 0.0, 1.0)


def _append_garbage_slot(ramps: torch.Tensor, invalid: torch.Tensor) -> torch.Tensor:
    """Append a per-token garbage bit to the ramp vector.

    `ramps` has shape `(..., n_ramps)`; returns `(..., n_ramps + 1)` with
    the last slot = 1 where `invalid` is True and 0 otherwise. Positions
    flagged invalid additionally have all ramp entries zeroed so the
    encoding is unambiguously `[0, ..., 0, 1]` there.
    """
    invalid_f = invalid.unsqueeze(-1).to(ramps.dtype)
    ramps = ramps * (1.0 - invalid_f)  # zero ramps at invalid positions
    return torch.cat([ramps, invalid_f], dim=-1)


class QuantilePiecewiseEncodingLayer(nn.Module):
    """Quantile-based PLE with pre-fitted bin boundaries.

    Single-source layer: takes one `quantile_bins` sequence and stores
    it in a buffer. ONNX/torch.compile traceable - the bins are constant
    at trace time. Use `PerSourceQuantilePiecewiseEncodingLayer`
    for the multi-source case.
    """

    _finite_bins: torch.Tensor

    def __init__(
        self,
        field_name: str,
        embedding_dim: int | None = None,
        quantile_bins: Sequence[float] | np.ndarray | None = None,
        act: str | None = None,
    ) -> None:
        super().__init__()
        self.field_name = field_name

        if quantile_bins is None:
            raise ValueError(f"Field '{field_name}': `quantile_bins` is required.")

        bins_tensor = torch.tensor(quantile_bins, dtype=torch.float32)
        if len(bins_tensor) < 2:
            raise ValueError(f"Requires at least 2 finite bin boundaries, got {len(bins_tensor)}!")

        self.register_buffer("_finite_bins", bins_tensor)

        self.n_ramps = len(bins_tensor) - 1
        self.n_bins = self.n_ramps + 1

        self.projection = nn.Linear(self.n_bins, embedding_dim, bias=False) if embedding_dim is not None else None
        self.act = get_activation(act) if act is not None else None

    def forward(
        self,
        x: torch.Tensor,
        invalid: torch.Tensor | None = None,
        source_name: str | None = None,  # accepted for API symmetry - ignored
    ) -> torch.Tensor:
        """Shape-agnostic forward: `(...)` -> `(..., n_bins)` (or `(..., embedding_dim)`).

        Invalid inputs (NaN, +-inf, or flagged via `invalid`) get the
        garbage encoding `[0, ..., 0, 1]`; valid inputs get the ramp
        encoding with the garbage slot = 0.
        """
        bad = ~torch.isfinite(x)
        if invalid is not None:
            bad = bad | invalid

        x_safe = torch.where(bad, torch.zeros_like(x), x)

        bin_lower = self._finite_bins[:-1]
        bin_upper = self._finite_bins[1:]

        ramps = _compute_bin_fractions(x_safe, bin_lower, bin_upper)

        z = _append_garbage_slot(ramps, bad)

        if self.projection is not None:
            z = self.projection(z)
            if self.act is not None:
                z = self.act(z)

        return z


class PerSourceQuantilePiecewiseEncodingLayer(nn.Module):
    """Per-source PLE wrapper - per-source bins, shared learnable projection.

    All sources must agree on ramp count (i.e. `len(bin_edges) - 1`)
    so the shared projection's input dim is well-defined.
    """

    def __init__(
        self,
        field_name: str,
        embedding_dim: int | None = None,
        bins_per_source: dict[str, Sequence[float] | np.ndarray] | None = None,
        act: str | None = None,
    ) -> None:
        super().__init__()
        self.field_name = field_name

        if not bins_per_source:
            raise ValueError(f"Field '{field_name}': `bins_per_source` is required and non-empty.")

        layers = {}
        ramp_set: set[int] = set()
        for src, edges in bins_per_source.items():
            layer = QuantilePiecewiseEncodingLayer(
                field_name=field_name,
                embedding_dim=None,
                quantile_bins=edges,
                act=None,
            )
            layers[src] = layer
            ramp_set.add(layer.n_ramps)

        if len(ramp_set) > 1:
            raise ValueError(
                f"Field '{field_name}': sources have inconsistent ramp counts {sorted(ramp_set)}. "
                "All sources must declare the same `feature_scaling.quantile_bins` count."
            )

        self.layers = nn.ModuleDict(layers)
        self.n_ramps = ramp_set.pop()
        self.n_bins = self.n_ramps + 1

        # shared projection + activation
        self.projection = nn.Linear(self.n_bins, embedding_dim, bias=False) if embedding_dim is not None else None
        self.act = get_activation(act) if act is not None else None

        self._source_keys: list[str] = sorted(bins_per_source.keys())

    def forward(
        self,
        x: torch.Tensor,
        invalid: torch.Tensor | None = None,
        source_name: str | None = None,
    ) -> torch.Tensor:
        if source_name is None:
            raise RuntimeError(
                f"Field '{self.field_name}': PLE was built per source ({self._source_keys}), "
                "forward() requires `source_name=...`."
            )

        if source_name not in self.layers:
            raise KeyError(
                f"Field '{self.field_name}': no PLE bins for source {source_name!r} (known: {self._source_keys})."
            )

        z = self.layers[source_name](x, invalid=invalid)  # (..., n_bins)

        if self.projection is not None:
            z = self.projection(z)
            if self.act is not None:
                z = self.act(z)

        return z


class LearnablePiecewiseEncodingLayer(nn.Module):
    """PLE with `n_bins + 1` boundaries on `[0, 1]`, optionally learned.

    Expects inputs normalized to `[0, 1]`. Boundaries initialize as
    `linspace(0, 1, n_bins + 1)`. When `learn_bins=True` they become a
    learnable `nn.Parameter` that's sorted at forward time so ramp widths
    stay non-negative even if gradients push boundaries past each other.

    Output feature count: `n_bins + 1` - `n_bins` data ramps plus one
    dedicated garbage slot.

    Source: https://github.com/OpenTabular/DeepTab
    """

    bin_boundaries: torch.Tensor  # nn.Parameter when `learn_bins=True`, else a buffer

    def __init__(
        self,
        n_bins: int,
        embedding_dim: int | None = None,
        learn_bins: bool = True,
        act: str | None = None,
    ) -> None:
        super().__init__()
        if n_bins < 1:
            raise ValueError(f"Required n_bins >= 1, got {n_bins}!")

        self.n_ramps = n_bins
        self.n_bins = n_bins + 1  # total output features (incl. garbage slot)
        self.learn_bins = learn_bins

        init_bins = torch.linspace(0, 1, n_bins + 1)
        if learn_bins:
            self.bin_boundaries = nn.Parameter(init_bins)
        else:
            self.register_buffer("bin_boundaries", init_bins)

        self.projection = nn.Linear(self.n_bins, embedding_dim, bias=False) if embedding_dim is not None else None
        self.act = get_activation(act) if act is not None else None

    def forward(self, x: torch.Tensor, invalid: torch.Tensor | None = None) -> torch.Tensor:
        """Shape-agnostic forward: `(...,)` -> `(..., n_bins)` (or `(..., embedding_dim)`).

        Invalid inputs (NaN, +-inf, or flagged via the optional `invalid`
        mask) get the garbage encoding `[0, ..., 0, 1]`; valid inputs get
        the ramp encoding with the garbage slot = 0.
        """
        sorted_bins = torch.sort(self.bin_boundaries)[0] if self.learn_bins else self.bin_boundaries

        bad = ~torch.isfinite(x)
        if invalid is not None:
            bad = bad | invalid

        x_safe = torch.where(bad, torch.zeros_like(x), x)

        ramps = _compute_bin_fractions(x_safe, sorted_bins[:-1], sorted_bins[1:])
        z = _append_garbage_slot(ramps, bad)

        if self.projection is not None:
            z = self.projection(z)
            if self.act is not None:
                z = self.act(z)

        return z


def build_piecewise_encoder(
    transform: str,
    ple_spec: PiecewiseSpec | None,
    dim: int,
    field_name: str,
) -> nn.Module:
    """Instantiate a PLE encoder backing a `continuous` field whose
    `transform` is a piecewise variant.

    Both variants project their `(ramps + garbage)` vector to the shared
    embedding `dim` via a bias-free `nn.Linear`, so the caller receives a
    `(..., dim)` tensor it can sum with other field encodings just like
    the default `LinearEncodingLayer` output.
    """
    cfg: PiecewiseSpec = ple_spec if ple_spec is not None else PiecewiseSpec()

    if transform == "quantile_piecewise":
        if cfg.bins_per_source is None:
            raise ValueError(
                f"Field '{field_name}': transform=quantile_piecewise requires `ple.bins_per_source` "
                "(`{source_name: bin_edges}`). Run `seesawml quantiles` first so the "
                "composer can populate it from each source's pickle."
            )
        return PerSourceQuantilePiecewiseEncodingLayer(
            field_name=field_name,
            embedding_dim=dim,
            bins_per_source=cfg.bins_per_source,  # type: ignore[arg-type]
            act=cfg.act,
        )

    if transform == "learnable_piecewise":
        n_bins = cfg.n_bins if cfg.n_bins is not None else 16
        return LearnablePiecewiseEncodingLayer(
            n_bins=n_bins,
            embedding_dim=dim,
            learn_bins=cfg.learn_bins,
            act=cfg.act,
        )

    raise ValueError(f"Field '{field_name}': unsupported piecewise transform '{transform}'.")
