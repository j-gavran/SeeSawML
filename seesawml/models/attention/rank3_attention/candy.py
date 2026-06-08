"""CANDY - `ParticleTransformer` extended with rank-3 (triplet) attention.

A subclass of [`ParticleTransformer`][] that installs rank-3 blocks
inside the main encoder via the block-as-layer pattern. Everything
rank-3-specific lives here so that `ParticleTransformer` stays free
of triplet imports, triplet state, and the install machinery.

Block-as-layer install
----------------------

Users list encoder layer indices in `particle_attention.rank3.layers`;
the install router replaces each slot with either:

* [`Rank3AttentionBlock`][seesawml.models.attention.rank3_attention.attention.Rank3AttentionBlock]
  for a particle-attention slot (`is_class_attention=False`), optionally wrapped in
  [`RoutedRank3AttentionBlock`][seesawml.models.attention.rank3_attention.routing.RoutedRank3AttentionBlock]
  when `rank3.routing` is set;
* [`Rank3ClassAttentionBlock`][seesawml.models.attention.rank3_attention.attention.Rank3ClassAttentionBlock]
  for a class-attention slot (`is_class_attention=True`).

Triplet payload routing
-----------------------

Each `Rank3AttentionBlock` reads the per-forward `(triplet_bias,
triplet_mask)` payload from `self._current_triplet_payload` via a
backbone backref (same pattern as MoE's `_current_modality_ids`).
The payload is built once per forward by
[`_pre_main_encoder_hook`][], which is the hook
`ParticleTransformer` calls between pairwise-bias build and main
encoder. Class-attention rank-3 blocks don't need the payload.
"""

from typing import Any, cast

import torch
from torch import nn

from seesawml.models.attention.config import AttentionEncoderConfig
from seesawml.models.attention.particle_attention.particle_transformer import (
    Kinematics,
    ParticleTransformer,
)
from seesawml.models.attention.rank3_attention.attention import (
    Rank3AttentionBlock,
    Rank3ClassAttentionBlock,
)
from seesawml.models.attention.rank3_attention.rank3_config import Rank3Config
from seesawml.models.attention.rank3_attention.routing import RoutedRank3AttentionBlock
from seesawml.models.attention.rank3_attention.triplet_features import (
    LinearTripletFeaturesEmbedder,
    TripletFeaturesCalculator,
    TripletFeaturesEmbedder,
)
from seesawml.models.backbone import register_backbone
from seesawml.models.components.moe import LearnedMoEFFNAdapter, ModalityMoEFFNAdapter
from seesawml.models.components.source_film import SourceFiLMBlockAdapter
from seesawml.models.embeddings.config import DenseTokenStream


@register_backbone
class CANDY(ParticleTransformer):
    """`ParticleTransformer` with rank-3 (triplet) attention block-as-layer install.

    All rank-3 wiring is owned here. The base `ParticleTransformer` has
    no triplet awareness. To use rank-3 attention, set
    `model: CANDY` and configure `particle_attention.rank3`:

    ``yaml
        backbone:
          model: CANDY
          depth: 4
          particle_attention:
            ...
            rank3:
              enabled: true
              layers: [2, 3]
              scoring: esp
              value_mode: rich
              mixing: gated_residual
              gate_init_bias: -3.0
              triplet_bias: false
              routing:
                enabled: false
    ``
    """

    def __init__(self, **kwargs: Any) -> None:
        # Match the kwargs-only call site in model_builder.build_backbone so we
        # can defer signature definition to ParticleTransformer (CANDY adds no
        # constructor args of its own beyond what `rank3_config` enables).
        attn_config: AttentionEncoderConfig = kwargs["attn_config"]
        super().__init__(**kwargs)

        rank3_cfg = self.particle_attention.rank3_config if self.particle_attention is not None else None
        self._rank3_config: Rank3Config | None = rank3_cfg
        self._current_triplet_payload: tuple[torch.Tensor | None, torch.Tensor | None] | None = None
        if rank3_cfg is not None:
            self._setup_rank3(rank3_cfg, attn_config, attn_config.block.heads)

    # ------------------------------------------------------------------
    # Pre-encoder hook - set the per-forward triplet payload
    # ------------------------------------------------------------------

    def _pre_main_encoder_hook(
        self,
        kin: Kinematics | None,  # type: ignore[override]
        dense_stream: DenseTokenStream,
    ) -> None:
        """Compute (triplet_bias, triplet_mask) and stash for rank-3 blocks."""
        if self._rank3_config is None or kin is None:
            self._current_triplet_payload = None
            return
        self._current_triplet_payload = self._build_triplet_payload(kin, dense_stream)

    # ------------------------------------------------------------------
    # Setup helpers (called from __init__)
    # ------------------------------------------------------------------

    def _setup_rank3(
        self,
        rank3_config: Rank3Config,
        attn_config: AttentionEncoderConfig,
        num_heads: int,
    ) -> None:
        """Build the triplet-feature path and install `Rank3AttentionBlock` layers."""
        if self.use_varlen:
            raise ValueError("rank-3 attention does not support `use_varlen=True` yet.")

        if self.particle_attention is None:
            raise ValueError(
                "rank-3 attention requires `particle_attention` to be configured "
                "(needed for kinematics extraction and triplet feature computation).",
            )

        self._setup_rank3_triplet_path(rank3_config, num_heads)
        if rank3_config.layers is not None and len(rank3_config.layers) > 0:
            self._install_rank3_blocks_into_encoder(rank3_config, attn_config)

    def _setup_rank3_triplet_path(
        self,
        rank3_config: Rank3Config,
        num_heads: int,
    ) -> None:
        """Build the shared `TripletFeaturesCalculator` and embedder.

        These produce the `(B, H, N, N, N)` triplet bias used by every
        rank-3 block in this forward.
        """
        if not rank3_config.triplet_bias:
            return

        self.triplet_calculator = TripletFeaturesCalculator(
            quantities=rank3_config.triplet_bias_quantities,
        )
        if rank3_config.use_linear_embedder:
            self.triplet_embedder: nn.Module = LinearTripletFeaturesEmbedder(
                input_dim=self.triplet_calculator.feature_dim,
                num_heads=num_heads,
                hidden_dim=rank3_config.triplet_bias_dim,
            )
        else:
            self.triplet_embedder = TripletFeaturesEmbedder(
                input_dim=self.triplet_calculator.feature_dim,
                embed_dim=num_heads,
            )

    def _install_rank3_blocks_into_encoder(
        self,
        rank3_config: Rank3Config,
        attn_config: AttentionEncoderConfig,
    ) -> None:
        """Replace selected encoder layers with rank-3 blocks (block-as-layer)."""
        if rank3_config.layers is None or len(rank3_config.layers) == 0:
            raise ValueError("`_install_rank3_blocks_into_encoder` requires `layers: [<idx>, ...]`.")

        encoder_layers: nn.ModuleList = cast(nn.ModuleList, self.main_encoder.layers)
        depth = len(encoder_layers)
        layers = sorted({int(i) for i in rank3_config.layers})
        # is_class_attention flag per target index, captured BEFORE replacement so
        # the install loop below picks the right rank-3 block class per slot.
        is_class_at: dict[int, bool] = {}
        for idx in layers:
            if idx < 0 or idx >= depth:
                raise ValueError(f"rank3.layers index {idx} out of range [0, {depth}).")
            existing = encoder_layers[idx]
            is_class_at[idx] = bool(getattr(existing, "is_class_attention", False))
            # Detect collisions with MoE / FiLM block adapters installed earlier in __init__.
            # Rank-3 replaces the WHOLE block, so a silent overwrite would discard those
            # adapters. Refuse loudly and tell the user which configs collide.
            if isinstance(existing, SourceFiLMBlockAdapter):
                raise ValueError(
                    f"rank3.layers index {idx} targets a block already wrapped by "
                    "SourceFiLMBlockAdapter (configured via source_film). "
                    "Rank-3 cannot coexist with per-block source-FiLM adaptation - "
                    "remove the index from `rank3.layers` or from the FiLM target set.",
                )
            existing_ff = getattr(existing, "ff", None)
            if isinstance(existing_ff, (LearnedMoEFFNAdapter, ModalityMoEFFNAdapter)):
                raise ValueError(
                    f"rank3.layers index {idx} targets a block whose feed-forward was "
                    f"already replaced by {type(existing_ff).__name__} (configured via "
                    "moe). Rank-3 replaces the whole block, which would discard the "
                    "MoE adapter - remove the index from `rank3.layers` or from "
                    "`moe.blocks.*.layers`.",
                )

        block_config = attn_config.block
        drop_path_rates = list(attn_config.drop_path_rates) if attn_config.drop_path_rates is not None else None
        for idx in layers:
            existing = encoder_layers[idx]
            drop_path_rate = drop_path_rates[idx] if drop_path_rates is not None else 0.0
            if is_class_at[idx]:
                # Class-attention slot - rank-3 block that lets CLS read particle PAIRS.
                # No `backbone_ref` (this block doesn't read the triplet payload), no
                # `layer_scale_init` (the class block has its own per-residual drop paths).
                encoder_layers[idx] = Rank3ClassAttentionBlock(
                    dim=block_config.embedding_dim,
                    heads=block_config.heads,
                    dim_head=block_config.dim_head,
                    mlp_dim=block_config.mlp_dim,
                    rank3_config=rank3_config,
                    attn_dropout=block_config.attn_dropout,
                    ff_dropout=block_config.ff_dropout,
                    ff_block_variant=block_config.ff_block_variant,
                    norm_type=block_config.norm_type,
                    qk_norm_type=block_config.qk_norm_type,
                    sdp_backend=block_config.sdp_backend,
                    talking_heads=block_config.talking_heads,
                    drop_path_rate=drop_path_rate,
                )
            else:
                rank3_block: nn.Module = Rank3AttentionBlock(
                    embedding_dim=block_config.embedding_dim,
                    heads=block_config.heads,
                    dim_head=block_config.dim_head,
                    mlp_dim=block_config.mlp_dim,
                    rank3_config=rank3_config,
                    backbone_ref=self,
                    attn_dropout=block_config.attn_dropout,
                    ff_dropout=block_config.ff_dropout,
                    ff_block_variant=block_config.ff_block_variant,
                    norm_type=block_config.norm_type,
                    qk_norm_type=block_config.qk_norm_type,
                    sdp_backend=block_config.sdp_backend,
                    talking_heads=block_config.talking_heads,
                    drop_path_rate=drop_path_rate,
                    layer_scale_init=attn_config.layer_scale_init,
                )
                if rank3_config.routing is not None:
                    rank3_block = RoutedRank3AttentionBlock(
                        inner=rank3_block,
                        routing_config=rank3_config.routing,
                        backbone_ref=self,
                        embed_dim=block_config.embedding_dim,
                    )
                encoder_layers[idx] = rank3_block
            del existing  # release the replaced block

        self._rank3_layers = layers

    # ------------------------------------------------------------------
    # Triplet payload + scatter helpers
    # ------------------------------------------------------------------

    def _build_triplet_payload(
        self,
        kin: Kinematics,
        stream: DenseTokenStream,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Compute the (triplet_bias, triplet_mask) payload for rank-3 blocks.

        Returns
        -------
        triplet_bias : Tensor | None
            `(B, H, N_total, N_total, N_total)` per-head additive bias, or
            `None` when triplet physics features are disabled.
        triplet_mask : Tensor
            `(B, 1, N_total, N_total, N_total)` bool, `True` = masked
            triplet (any of the three indices points at a non-participating
            or padded token).

        `N_total` is the post-prepend dense stream length seen by the
        encoder. Triplet features are computed in the compact participating
        subspace and scattered into the full layout, mirroring the rank-2
        pairwise-bias path.
        """
        cfg = self._rank3_config
        if cfg is None:
            raise RuntimeError("_compute_triplet_payload requires a rank3_config (the caller must guard this).")

        pt, eta, phi, energy, invalid, _, _ = kin
        n_total = stream.tokens.shape[1]

        triplet_bias: torch.Tensor | None = None
        triplet_mask_sub: torch.Tensor | None = None
        if cfg.triplet_bias:
            features, triplet_mask_sub = self.triplet_calculator(pt, eta, phi, energy, invalid)
            triplet_bias = self.triplet_embedder(features, triplet_mask_sub)
            if self._partial_participation or n_total != pt.shape[1]:
                triplet_bias = self._scatter_triplet_bias(triplet_bias, n_total)  # type: ignore[arg-type]

        # Build the full-stream (B, 1, N_total³) padding mask
        valid_full = stream.valid  # (B, N_total)
        triplet_adj_mask = self._build_triplet_adjacency_mask(~valid_full)

        # Mask out non-participating positions: any token outside the
        # scatter index is forbidden in any triplet slot
        if self._partial_participation or n_total != pt.shape[1]:
            participating = torch.zeros(n_total, dtype=torch.bool, device=valid_full.device)
            participating[self._scatter_index] = True  # type: ignore[index]
            non_part = ~participating  # (N_total,)
            non_part_b = non_part.unsqueeze(0).expand(valid_full.shape[0], -1)
            non_part_3d = non_part_b[:, :, None, None] | non_part_b[:, None, :, None] | non_part_b[:, None, None, :]
            triplet_adj_mask = triplet_adj_mask | non_part_3d.unsqueeze(1)

        # Fold the triplet calculator's physics-padded mask back in too
        if triplet_mask_sub is not None and (self._partial_participation or n_total != pt.shape[1]):
            triplet_adj_mask = triplet_adj_mask | self._scatter_triplet_mask(triplet_mask_sub, n_total)
        elif triplet_mask_sub is not None:
            triplet_adj_mask = triplet_adj_mask | triplet_mask_sub.unsqueeze(1)

        return triplet_bias, triplet_adj_mask

    def _scatter_triplet_bias(self, bias: torch.Tensor, n_total: int) -> torch.Tensor:
        """Scatter `(B, H, N_sub, N_sub, N_sub)` triplet bias into `(B, H, N_total, N_total, N_total)`."""
        b, h = bias.shape[:2]
        idx = self._scatter_index  # (N_sub,)
        full = bias.new_zeros(b, h, n_total, n_total, n_total)
        ii = idx[:, None, None]
        jj = idx[None, :, None]
        kk = idx[None, None, :]
        full[:, :, ii, jj, kk] = bias
        return full

    def _scatter_triplet_mask(self, mask: torch.Tensor, n_total: int) -> torch.Tensor:
        """Scatter `(B, N_sub, N_sub, N_sub)` bool mask into `(B, 1, N_total, N_total, N_total)`.

        Non-scatter positions are filled with `True` (masked).
        """
        b = mask.shape[0]
        idx = self._scatter_index
        full = mask.new_ones(b, 1, n_total, n_total, n_total)
        ii = idx[:, None, None]
        jj = idx[None, :, None]
        kk = idx[None, None, :]
        full[:, :, ii, jj, kk] = mask.unsqueeze(1)
        return full

    @staticmethod
    def _build_triplet_adjacency_mask(invalid: torch.Tensor) -> torch.Tensor:
        """Build `(B, 1, N, N, N)` mask where `True` = any of the three indices is padded."""
        m = invalid  # (B, N) - True = padded
        mask = m[:, :, None, None] | m[:, None, :, None] | m[:, None, None, :]
        return mask.unsqueeze(1)
