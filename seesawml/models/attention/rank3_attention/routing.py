"""pT-hard token routing for CANDY rank-3 attention.

Selects the top-k particles by pT so that rank-3 (triplet) attention
blocks operate on O(k^3) instead of O(N^3).

Provides
--------
- ``RoutingConfig`` : frozen dataclass for routing configuration
- ``GatedScatterCombination`` : self-gating for scatter-back
- ``gather_by_index``, ``gather_pairwise_by_index``, ``scatter_back``
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, no_type_check

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from omegaconf import DictConfig

    from seesawml.models.embeddings.config import DenseTokenStream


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
        Initial bias for scatter-back gate sigmoid.  ``-3.0`` -> sigma ~ 0.05.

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
    if embeddings.ndim != 3 or indices.ndim != 2:
        raise ValueError(f"Expected embeddings (B,N,D) and indices (B,k), got {embeddings.shape} and {indices.shape}.")
    return embeddings.gather(
        1,
        indices.unsqueeze(-1).expand(-1, -1, embeddings.size(-1)),
    )


def gather_pairwise_by_index(pairwise: Tensor, indices: Tensor) -> Tensor:
    """Gather a kxk spatial submatrix from a 4-D tensor.

    This codebase stores pairwise bias as ``(B, H, N, N)`` and adjacency
    masks as ``(B, 1, N, N)`` - the channel/head dimension is axis 1 and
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
    # Gather rows (dim 2): (B, C, N, N) -> (B, C, k, N)
    idx_row = indices[:, None, :, None].expand(B, C, k, N)
    gathered_rows = pairwise.gather(2, idx_row)
    # Gather cols (dim 3): (B, C, k, N) -> (B, C, k, k)
    idx_col = indices[:, None, None, :].expand(B, C, k, k)
    return gathered_rows.gather(3, idx_col)


def scatter_back(
    particle_seq: Tensor,
    rank3_delta: Tensor,
    indices: Tensor,
    gate_values: Tensor,
) -> Tensor:
    """Write a gated rank-3 *delta* back to selected positions.

    ``result[b, i, :] = particle_seq[b, i, :] + gate[b, j, :] * rank3_delta[b, j, :]``
    for each ``j`` where ``indices[b, j] == i``.  Non-selected positions are
    unchanged.  Does **not** modify ``particle_seq`` in-place.

    **Important:** ``rank3_delta`` is the *residual update* produced by the
    rank-3 block (i.e. ``rank3_block_out - gathered_input``), not the full
    block output. Passing the full output would scatter ``(1+gate)*input +
    gate*Delta`` instead of the intended ``input + gate*Delta``.

    Parameters
    ----------
    particle_seq : Tensor
        ``(B, N, D)`` - full particle sequence.
    rank3_delta : Tensor
        ``(B, k, D)`` - residual update from the rank-3 block for selected
        particles (``= block_out - gathered_input``).
    indices : Tensor
        ``(B, k)`` - positions of selected particles in the full sequence.
    gate_values : Tensor
        ``(B, k, D)`` - per-particle, per-dimension gate from
        ``GatedScatterCombination``.

    Returns
    -------
    Tensor
        ``(B, N, D)`` - enriched particle sequence.

    """
    if indices.size(1) > particle_seq.size(1):
        raise ValueError(
            f"Routing picked k={indices.size(1)} particles, more than the N={particle_seq.size(1)} in the sequence."
        )
    gated = gate_values * rank3_delta  # (B, k, D)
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
        Initial bias for the gate linear layer.  ``-3.0`` -> sigma ~ 0.05.

    """

    def __init__(self, embed_dim: int, gate_init_bias: float = -3.0) -> None:
        super().__init__()
        self.gate = nn.Linear(embed_dim, embed_dim)
        # Small weight init so bias dominates at start (sigmoid(bias) ~ 0.05)
        nn.init.normal_(self.gate.weight, std=0.01)
        nn.init.constant_(self.gate.bias, gate_init_bias)

    def forward(self, rank3_out: Tensor) -> Tensor:
        """Compute per-particle, per-dimension gate values.

        Parameters
        ----------
        rank3_out : Tensor
            ``(B, k, D)`` - output of rank-3 blocks for selected particles.

        Returns
        -------
        Tensor
            ``(B, k, D)`` - gate values in [0, 1].

        """
        return torch.sigmoid(self.gate(rank3_out))


# ---------------------------------------------------------------------------
# Triplet-payload gather along all 3 spatial axes
# ---------------------------------------------------------------------------


def _gather_3d_spatial(t: Tensor, idx: Tensor) -> Tensor:
    """Gather a ``(B, C, N, N, N)`` tensor at ``(B, k)`` indices on every spatial axis.

    Used by ``RoutedRank3AttentionBlock`` to reduce the full triplet bias
    or mask ``(B, H, N, N, N)`` to the k-particle subset ``(B, H, k, k, k)``.
    ``C`` is the head/channel axis (``1`` for masks, ``H`` for biases).
    """
    if t.dim() != 5:
        raise ValueError(f"expected (B, C, N, N, N), got shape {tuple(t.shape)}")
    b, c, _, _, _ = t.shape
    k = idx.size(1)
    n2, n3 = t.shape[3], t.shape[4]
    # Gather axis 2
    t = t.gather(2, idx[:, None, :, None, None].expand(b, c, k, n2, n3))
    # Gather axis 3
    t = t.gather(3, idx[:, None, None, :, None].expand(b, c, k, k, n3))
    # Gather axis 4
    t = t.gather(4, idx[:, None, None, None, :].expand(b, c, k, k, k))
    return t


# ---------------------------------------------------------------------------
# Block-as-layer adapter - pT-hard routing for Rank3AttentionBlock
# ---------------------------------------------------------------------------


class RoutedRank3AttentionBlock(nn.Module):
    """Wraps a ``Rank3AttentionBlock`` with pT-hard top-k routing.

    On forward:

    1. Read per-particle pT from the backbone's stashed kinematics.
    2. Mask invalid particles' pT to ``-inf`` and take the top-k by pT.
    3. Translate main-slice indices to full-stream indices via
       ``backbone._scatter_index`` so we gather from the same layout
       the encoder sees.
    4. Gather tokens, pairwise bias, and the triplet payload to the
       k-particle subset; build a mini-stream.
    5. Run the inner block on the mini-stream, passing the gathered
       triplet payload as an *override* (so the inner block does not
       read the full-stream payload from the backbone backref).
    6. Apply ``GatedScatterCombination`` to the block's delta and
       ``scatter_add_`` it back into the full stream at the routed
       positions. Non-routed positions are unchanged.

    When the backbone has no current kinematics (e.g. shape-only tests
    that don't go through ``ParticleTransformer.forward``) the wrapper
    falls through to the inner block on the full stream - install
    behaviour stays identical to non-routed CANDY.
    """

    def __init__(
        self,
        inner: nn.Module,
        routing_config: RoutingConfig,
        backbone_ref: nn.Module,
        embed_dim: int,
    ) -> None:
        super().__init__()
        if routing_config.rank3_k < 2:
            raise ValueError(f"routing.rank3_k must be >= 2, got {routing_config.rank3_k}")
        self.inner = inner
        self.routing_k = routing_config.rank3_k
        self.scatter_combiner = GatedScatterCombination(
            embed_dim=embed_dim,
            gate_init_bias=routing_config.gate_init_bias,
        )
        # Backref via object.__setattr__ to dodge state_dict recursion (same
        # trick as Rank3AttentionBlock._backbone).
        object.__setattr__(self, "_backbone", backbone_ref)
        # Encoder iterates layers expecting AttentionBlock semantics; expose the
        # class-attention flag so the encoder's class-attn path is skipped.
        self.is_class_attention = False

    def __deepcopy__(self, memo: dict) -> RoutedRank3AttentionBlock:
        import copy as _copy

        cls = self.__class__
        new = cls.__new__(cls)
        memo[id(self)] = new
        for k, v in self.__dict__.items():
            if k == "_backbone":
                new.__dict__[k] = memo.get(id(v), v)
            else:
                new.__dict__[k] = _copy.deepcopy(v, memo)
        return new

    @no_type_check
    def forward(
        self, stream: DenseTokenStream, mask: Tensor | None = None, bias: Tensor | None = None
    ) -> DenseTokenStream:
        """Run the inner rank-3 block on the top-k particles by pT and scatter back."""
        from seesawml.models.embeddings.config import DenseTokenStream

        backbone = self._backbone
        kin = getattr(backbone, "_current_kin", None)
        scatter_index = getattr(backbone, "_scatter_index", None)

        if kin is None or scatter_index is None or scatter_index.numel() == 0:
            return self.inner(stream, mask, bias)

        pt = kin[0]  # (B, N_main)
        invalid = kin[4]  # (B, N_main) bool, True where invalid
        B = pt.shape[0]
        n_main = pt.shape[1]
        masked_pt = pt.masked_fill(invalid, float("-inf")) if invalid is not None else pt
        k = int(min(self.routing_k, n_main))
        topk_main = torch.topk(masked_pt, k=k, dim=1).indices  # (B, k), main-slice indices

        # main-slice indices -> full-stream indices via the backbone's scatter_index
        scatter_b = scatter_index.unsqueeze(0).expand(B, -1).to(topk_main.device)  # (B, N_main)
        full_idx = torch.gather(scatter_b, 1, topk_main)  # (B, k)

        gathered_tokens = gather_by_index(stream.tokens, full_idx)  # (B, k, D)

        gathered_bias: Tensor | list[Tensor] | None = None
        if isinstance(bias, Tensor) and bias.dim() == 4:
            gathered_bias = gather_pairwise_by_index(bias, full_idx)
        elif isinstance(bias, list):
            gathered_bias = [gather_pairwise_by_index(b, full_idx) for b in bias]

        gathered_mask: Tensor | None = None
        if isinstance(mask, Tensor) and mask.dim() == 4:
            gathered_mask = gather_pairwise_by_index(mask.to(torch.int8), full_idx).bool()

        triplet_bias_g: Tensor | None = None
        triplet_mask_g: Tensor | None = None
        payload = getattr(backbone, "_current_triplet_payload", None)
        if payload is not None:
            tb, tm = payload
            if tb is not None:
                triplet_bias_g = _gather_3d_spatial(tb, full_idx)
            if tm is not None:
                triplet_mask_g = _gather_3d_spatial(tm.to(torch.int8), full_idx).bool()

        mod_full = stream.modality_ids
        mod_g = (
            torch.gather(mod_full, 1, full_idx)
            if mod_full is not None
            else torch.zeros(B, k, dtype=torch.long, device=stream.tokens.device)
        )
        valid_k = torch.ones(B, k, dtype=torch.bool, device=stream.tokens.device)
        mini = DenseTokenStream(
            tokens=gathered_tokens,
            valid=valid_k,
            modality_ids=mod_g,
            kinematics=None,
            has_kin=None,
            side=None,
            known_max_seqlen=k,
        )

        bias_for_inner: Tensor | None = (
            gathered_bias[0] if isinstance(gathered_bias, list) and len(gathered_bias) > 0 else gathered_bias
        )

        out_stream = self.inner(
            mini,
            mask=gathered_mask,
            bias=bias_for_inner,
            triplet_bias_override=triplet_bias_g,
            triplet_mask_override=triplet_mask_g,
        )

        # The inner block returns `gathered + Delta` (input + residual update).
        # Gating must apply to the residual Delta alone, otherwise we scatter
        # (1 + gate)*input + gate*Delta instead of the intended input + gate*Delta.
        delta_pure = out_stream.tokens - gathered_tokens  # (B, k, D)
        gate = self.scatter_combiner(delta_pure)  # (B, k, D)
        new_tokens = scatter_back(stream.tokens, delta_pure, full_idx, gate)

        return DenseTokenStream(
            tokens=new_tokens,
            valid=stream.valid,
            modality_ids=stream.modality_ids,
            kinematics=stream.kinematics,
            has_kin=stream.has_kin,
            side=stream.side,
            known_max_seqlen=stream.known_max_seqlen,
        )
