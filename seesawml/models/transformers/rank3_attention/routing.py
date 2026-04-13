"""pT-hard token routing for CANDY rank-3 attention.

Selects the top-k particles by pT so that rank-3 (triplet) attention
blocks operate on O(k³) instead of O(N³).

Provides
--------
- ``RoutingConfig`` : frozen dataclass for routing configuration
- ``GatedScatterCombination`` : self-gating for scatter-back
- ``gather_by_index``, ``gather_pairwise_by_index``, ``scatter_back``
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from omegaconf import DictConfig


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RoutingConfig:
    """Configuration for pT-hard token routing.

    Parameters
    ----------
    rank3_k : int
        Number of particles selected for rank-3 blocks.
    gate_init_bias : float
        Initial bias for scatter-back gate sigmoid.  ``-3.0`` → σ ≈ 0.05.

    """

    rank3_k: int = 16
    gate_init_bias: float = -3.0


def validate_routing_config(cfg: RoutingConfig) -> None:
    """Validate a ``RoutingConfig``, raising ``ValueError`` on invalid fields."""
    if cfg.rank3_k < 2:
        raise ValueError(f"rank3_k must be >= 2, got {cfg.rank3_k}")


def _build_routing_config(particle_attention_cfg: DictConfig) -> RoutingConfig | None:
    """Build ``RoutingConfig`` from the ``routing:`` block inside ``particle_attention:``.

    Returns ``None`` when the block is absent or ``enabled: false``.

    Config format::

        particle_attention:
          routing:
            enabled: true
            rank3_k: 16
            ...
    """
    routing_block = particle_attention_cfg.get("routing", None)
    if routing_block is None:
        return None
    if not routing_block.get("enabled", False):
        return None

    cfg = RoutingConfig(
        rank3_k=int(routing_block.get("rank3_k", 16)),
        gate_init_bias=float(routing_block.get("gate_init_bias", -3.0)),
    )
    validate_routing_config(cfg)
    return cfg


# ---------------------------------------------------------------------------
# Gather / scatter utilities
# ---------------------------------------------------------------------------


def gather_by_index(embeddings: Tensor, indices: Tensor) -> Tensor:
    """Gather particles by routing indices.

    Parameters
    ----------
    embeddings : Tensor
        ``(B, N, D)``
    indices : Tensor
        ``(B, k)`` int64

    Returns
    -------
    Tensor
        ``(B, k, D)``

    """
    assert embeddings.ndim == 3 and indices.ndim == 2, (
        f"Expected embeddings (B,N,D) and indices (B,k), got {embeddings.shape} and {indices.shape}"
    )
    return embeddings.gather(
        1,
        indices.unsqueeze(-1).expand(-1, -1, embeddings.size(-1)),
    )


def gather_pairwise_by_index(pairwise: Tensor, indices: Tensor) -> Tensor:
    """Gather a k×k spatial submatrix from a 4-D tensor.

    This codebase stores pairwise bias as ``(B, H, N, N)`` and adjacency
    masks as ``(B, 1, N, N)`` — the channel/head dimension is axis 1 and
    the spatial dimensions to subset are axes 2 and 3.

    Parameters
    ----------
    pairwise : Tensor
        ``(B, C, N, N)`` where ``C`` is heads or 1.
    indices : Tensor
        ``(B, k)`` int64.

    Returns
    -------
    Tensor
        ``(B, C, k, k)``

    """
    B, C, N, _ = pairwise.shape
    k = indices.size(1)
    # Gather rows (dim 2): (B, C, N, N) → (B, C, k, N)
    idx_row = indices[:, None, :, None].expand(B, C, k, N)
    gathered_rows = pairwise.gather(2, idx_row)
    # Gather cols (dim 3): (B, C, k, N) → (B, C, k, k)
    idx_col = indices[:, None, None, :].expand(B, C, k, k)
    return gathered_rows.gather(3, idx_col)


def scatter_back(
    particle_seq: Tensor,
    rank3_out: Tensor,
    indices: Tensor,
    gate_values: Tensor,
) -> Tensor:
    """Write gated rank-3 outputs back to their original positions.

    ``result[b, i, :] = particle_seq[b, i, :] + gate[b, j, :] * rank3_out[b, j, :]``
    for each ``j`` where ``indices[b, j] == i``.  Non-selected positions are
    unchanged.  Does **not** modify ``particle_seq`` in-place.

    Parameters
    ----------
    particle_seq : Tensor
        ``(B, N, D)`` — full particle sequence.
    rank3_out : Tensor
        ``(B, k, D)`` — rank-3 block output for selected particles.
    indices : Tensor
        ``(B, k)`` — positions of selected particles in the full sequence.
    gate_values : Tensor
        ``(B, k, D)`` — per-particle, per-dimension gate from
        ``GatedScatterCombination``.

    Returns
    -------
    Tensor
        ``(B, N, D)`` — enriched particle sequence.

    """
    assert indices.size(1) <= particle_seq.size(1), f"k={indices.size(1)} > N={particle_seq.size(1)}"
    gated = gate_values * rank3_out  # (B, k, D)
    result = particle_seq.clone()
    idx = indices.unsqueeze(-1).expand_as(gated)  # (B, k, D)
    result.scatter_add_(1, idx, gated)
    return result


# ---------------------------------------------------------------------------
# Gated scatter combination
# ---------------------------------------------------------------------------


class GatedScatterCombination(nn.Module):
    """Self-gating for scatter-back.

    ``gate = sigmoid(W @ rank3_out + b)`` per particle.  The rank-3 output
    gates its own contribution to the residual stream.

    Parameters
    ----------
    embed_dim : int
        Particle embedding dimension.
    gate_init_bias : float
        Initial bias for the gate linear layer.  ``-3.0`` → σ ≈ 0.05.

    """

    def __init__(self, embed_dim: int, gate_init_bias: float = -3.0) -> None:
        super().__init__()
        self.gate = nn.Linear(embed_dim, embed_dim)
        # Small weight init so bias dominates at start (sigmoid(bias) ≈ 0.05)
        nn.init.normal_(self.gate.weight, std=0.01)
        nn.init.constant_(self.gate.bias, gate_init_bias)

    def forward(self, rank3_out: Tensor) -> Tensor:
        """Compute per-particle, per-dimension gate values.

        Parameters
        ----------
        rank3_out : Tensor
            ``(B, k, D)`` — output of rank-3 blocks for selected particles.

        Returns
        -------
        Tensor
            ``(B, k, D)`` — gate values in [0, 1].

        """
        return torch.sigmoid(self.gate(rank3_out))
