"""CANDY — Cross-order Attention for N-body DYnamics.

Extends ``ParticleTransformer`` with rank-3 (triplet) attention blocks that
capture genuine 3-body interactions between particles.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from seesawml.models.transformers.attention_config import AttentionBlockConfig, AttentionEncoderConfig
from seesawml.models.transformers.part.particle_transformer import EncoderOutput, ParticleTransformer
from seesawml.models.transformers.rank3_attention.attention import (
    HigherOrderAttentionBlock,
    Rank3ClassAttentionBlock,
)
from seesawml.models.transformers.rank3_attention.rank3_config import Rank3Config
from seesawml.models.transformers.rank3_attention.routing import (
    GatedScatterCombination,
    RoutingConfig,
    gather_by_index,
    gather_pairwise_by_index,
    scatter_back,
)
from seesawml.models.transformers.rank3_attention.triplet_features import (
    LinearTripletFeaturesEmbedder,
    TripletFeaturesCalculator,
    TripletFeaturesEmbedder,
)


class CANDY(ParticleTransformer):
    """Cross-order Attention for N-body DYnamics (CANDY).

    Extends ParticleTransformer with rank-3 (triplet) and rank-4 (quartet)
    attention.  Inherits all rank-2 functionality (pairwise + MET) from
    ParticleTransformer.  Adds higher-order attention blocks between particle
    and class attention.

    Parameters
    ----------
    *args, **kwargs
        All ``ParticleTransformer`` constructor arguments.
    rank3_config : Rank3Config | None
        Configuration for rank-3 attention. ``None`` or ``enabled=False``
        disables rank-3 entirely (model behaves as base ParticleTransformer).
    routing_config : RoutingConfig | None
        Configuration for pT-hard token routing.  When enabled, rank-3
        blocks operate on the top-k particles by pT, reducing complexity
        from O(N³) to O(k³).

    """

    def __init__(
        self,
        *args: Any,
        rank3_config: Rank3Config | None = None,
        routing_config: RoutingConfig | None = None,
        **kwargs: Any,
    ) -> None:
        attn_config = kwargs.get("attn_config")
        if attn_config is None and args:
            attn_config = args[0]
        if attn_config is None:
            particle_blocks = kwargs.get("particle_blocks", 3)
            qk_norm_type = kwargs.pop("qk_norm_type", None)
            if qk_norm_type is None and bool(kwargs.pop("qk_norm", False)):
                qk_norm_type = "RMSNorm"
            attn_config = AttentionEncoderConfig(
                block=AttentionBlockConfig(
                    embedding_dim=kwargs.pop("embedding_dim", 64),
                    heads=kwargs.pop("heads", 8),
                    dim_head=kwargs.pop("dim_head", 8),
                    attn_dropout=kwargs.pop("attn_dropout", 0.0),
                    ff_hidden_mult=kwargs.pop("ff_hidden_mult", 4),
                    ff_dropout=kwargs.pop("ff_dropout", 0.1),
                    ff_block_variant=kwargs.pop("ff_block_variant", "SwiGLU"),
                    norm_type=kwargs.pop("norm_type", "RMSNorm"),
                    qk_norm_type=qk_norm_type,
                    talking_heads=kwargs.pop("talking_heads", False),
                    sdp_backend=kwargs.pop("sdp_backend", None),
                ),
                depth=particle_blocks,
                first_attn_no_residual=kwargs.pop("first_attn_no_residual", False),
                first_attn_no_layernorm=kwargs.pop("first_attn_no_layernorm", False),
                drop_path_rate=kwargs.pop("drop_path_rate", 0.0),
                drop_path_rates=kwargs.pop("drop_path_rates", None),
            )
            kwargs["attn_config"] = attn_config
        if attn_config is None:
            raise ValueError("CANDY requires an attn_config.")

        block_config = attn_config.block
        embedding_dim = block_config.embedding_dim
        r3_blocks = rank3_config.num_blocks if rank3_config is not None and rank3_config.enabled else 0

        super().__init__(*args, **kwargs)

        if self.use_varlen:
            raise ValueError("CANDY does not support use_varlen inputs.")

        final_drop_path_rate = 0.0
        if attn_config.drop_path_rates is not None and len(attn_config.drop_path_rates) > 0:
            final_drop_path_rate = float(attn_config.drop_path_rates[-1])

        def _make_drop_path_rates(num_blocks: int) -> list[float]:
            if num_blocks == 0:
                return []
            if num_blocks == 1:
                return [final_drop_path_rate]
            return torch.linspace(0.0, final_drop_path_rate, num_blocks).tolist()

        self._embedding_dim = embedding_dim
        self._heads = block_config.heads
        self._dim_head = block_config.dim_head
        self._ff_hidden_mult = block_config.mlp_dim // embedding_dim
        self._attn_dropout = block_config.attn_dropout
        self._ff_dropout = block_config.ff_dropout
        self._ff_block_variant = block_config.ff_block_variant
        self._norm_type = block_config.norm_type
        self._sdp_backend = block_config.sdp_backend
        self._qk_norm_type = block_config.qk_norm_type
        self._qk_norm = block_config.qk_norm_type is not None
        self._talking_heads = block_config.talking_heads
        self._class_drop_path_rates = [0.0] * len(self.class_blocks)
        self.final_particle_ln = self.final_particle_norm

        self._rank3_config: Rank3Config | None = None

        r3_rates = _make_drop_path_rates(r3_blocks)

        # ---- Rank-3 setup ----
        if rank3_config is not None and rank3_config.enabled:
            self._rank3_config = rank3_config
            r3 = rank3_config

            if r3.num_blocks > 0:
                if self.particle_attention is None:
                    raise ValueError(
                        "CANDY rank-3 particle attention requires particle_attention "
                        "to be configured (needed for kinematics extraction and "
                        "pairwise bias).",
                    )

                if r3.triplet_bias:
                    self.triplet_calculator = TripletFeaturesCalculator(
                        quantities=r3.triplet_bias_quantities,
                    )
                    if r3.use_linear_embedder:
                        self.triplet_embedder: nn.Module = LinearTripletFeaturesEmbedder(
                            input_dim=self.triplet_calculator.feature_dim,
                            num_heads=self._heads,
                            hidden_dim=r3.triplet_bias_dim,
                        )
                    else:
                        self.triplet_embedder = TripletFeaturesEmbedder(
                            input_dim=self.triplet_calculator.feature_dim,
                            embed_dims=(r3.triplet_bias_dim, r3.triplet_bias_dim, self._heads),
                        )

                self.rank3_blocks = nn.ModuleList(
                    [
                        HigherOrderAttentionBlock(
                            dim=self._embedding_dim,
                            heads=self._heads,
                            dim_head=self._dim_head,
                            mlp_dim=self._ff_hidden_mult * self._embedding_dim,
                            rank3_config=r3,
                            attn_dropout=self._attn_dropout,
                            ff_dropout=self._ff_dropout,
                            ff_block_variant=self._ff_block_variant,
                            norm_type=self._norm_type,
                            qk_norm_type=self._qk_norm_type,
                            sdp_backend=self._sdp_backend,
                            qk_norm=self._qk_norm,
                            talking_heads=self._talking_heads,
                            drop_path_rate=r3_rates[i],
                        )
                        for i in range(r3.num_blocks)
                    ],
                )

            if r3.class_attention:
                self.rank3_class_blocks = nn.ModuleList(
                    [
                        Rank3ClassAttentionBlock(
                            dim=self._embedding_dim,
                            heads=self._heads,
                            dim_head=self._dim_head,
                            mlp_dim=self._ff_hidden_mult * self._embedding_dim,
                            rank3_config=r3,
                            attn_dropout=self._attn_dropout,
                            ff_dropout=self._ff_dropout,
                            ff_block_variant=self._ff_block_variant,
                            norm_type=self._norm_type,
                            qk_norm_type=self._qk_norm_type,
                            sdp_backend=self._sdp_backend,
                            qk_norm=self._qk_norm,
                            talking_heads=self._talking_heads,
                            drop_path_rate=self._class_drop_path_rates[i],
                        )
                        for i in range(len(self.class_blocks))
                    ],
                )

        # ---- Routing setup (pT-hard only) ----
        self._routing_config: RoutingConfig | None = None

        if routing_config is not None:
            if self._rank3_config is None or not self._rank3_config.enabled or self._rank3_config.num_blocks == 0:
                raise ValueError(
                    "Routing requires rank-3 attention with num_blocks > 0.",
                )
            self._routing_config = routing_config
            self.scatter_combiner = GatedScatterCombination(
                embed_dim=self._embedding_dim,
                gate_init_bias=routing_config.gate_init_bias,
            )

    def forward(
        self,
        X_events: torch.Tensor,
        Xs: list[torch.Tensor],
        type_tensors: list[torch.Tensor | None] | None = None,
        culens: torch.Tensor | None = None,
        culens_perm: torch.Tensor | None = None,
        max_len: int | None = None,
    ) -> torch.Tensor:
        if culens is not None or culens_perm is not None or max_len is not None:
            raise RuntimeError("CANDY does not support variable-length input (culens).")

        enc = self._encode(X_events, Xs, type_tensors=type_tensors)

        if self._rank3_config is not None and self._rank3_config.num_blocks > 0:
            enc = self._run_rank3(enc)

        return self._classify(enc, X_events)

    def _classify(
        self,
        enc: EncoderOutput,
        X_events: torch.Tensor,
        culens: torch.Tensor | None = None,
        max_len: int | None = None,
    ) -> torch.Tensor:
        if culens is not None or max_len is not None:
            raise RuntimeError("CANDY does not support variable-length input (culens).")

        # Rank-3 class attention if configured
        if self._rank3_config is not None and self._rank3_config.class_attention:
            return self._classify_rank3(enc, X_events)
        return super()._classify(enc, X_events, culens=culens)

    def _classify_rank3(
        self,
        enc: EncoderOutput,
        X_events: torch.Tensor,
    ) -> torch.Tensor:
        """Class attention with rank-3 pair readout."""
        from einops import rearrange

        if enc.x_jagged_valid is None:
            raise RuntimeError("CANDY rank-3 classification requires padded validity masks.")

        norm_mask = ~enc.x_jagged_valid if self.is_masked_norm else None
        x_jagged = self.final_particle_norm(enc.x_jagged, mask=norm_mask)
        cls_token = self.cls_token.expand(x_jagged.shape[0], -1, -1)

        # Standard class attention mask (for rank-2 path inside each block)
        cls_mask = torch.zeros(
            x_jagged.shape[0],
            1,
            dtype=torch.bool,
            device=x_jagged.device,
        )
        cls_mask = torch.cat([cls_mask, enc.x_jagged_valid], dim=1)
        cls_mask = rearrange(cls_mask, "b n -> b 1 1 n")

        use_ckpt = self._rank3_config is not None and self._rank3_config.gradient_checkpointing and self.training
        for block in self.rank3_class_blocks:
            if use_ckpt:
                cls_token = torch_checkpoint(
                    block,
                    cls_token,
                    x_jagged,
                    mask=cls_mask,
                    pairwise_bias=enc.pairwise_bias,
                    particle_pair_mask=enc.particle_adjacency_mask,
                    use_reentrant=False,
                )
            else:
                cls_token = block(
                    cls_token,
                    x_jagged,
                    mask=cls_mask,
                    pairwise_bias=enc.pairwise_bias,
                    particle_pair_mask=enc.particle_adjacency_mask,
                )

        logits = self.to_logits(cls_token.squeeze(1))

        if self.flat_model is not None:
            flat_out = self.flat_model(X_events)
            return self.model_fuser(flat_out, logits)

        return logits

    # ------------------------------------------------------------------
    # Rank-3 attention
    # ------------------------------------------------------------------

    def _run_rank3(self, enc: EncoderOutput) -> EncoderOutput:
        """Execute rank-3 attention blocks after particle blocks.

        When routing is configured, selects top-k particles by pT, runs
        rank-3 blocks on the subset, and scatters results back with learned
        gating.  Otherwise runs on the full sequence.
        """
        assert self._rank3_config is not None

        if self._routing_config is not None:
            return self._run_rank3_pt_hard(enc)

        # --- Original unrouted path (unchanged) ---
        triplet_bias: Tensor | None = None
        triplet_mask_3d: Tensor | None = None

        if self._rank3_config.triplet_bias and enc.kinematics is not None:
            pt, eta, phi, energy, sub_mask = enc.kinematics
            triplet_raw, triplet_mask_raw = self.triplet_calculator(pt, eta, phi, energy, sub_mask)
            triplet_bias = self.triplet_embedder(triplet_raw, triplet_mask_raw)

            # Build 5-D triplet mask for attention: (B, 1, N_sub, N_sub, N_sub)
            triplet_mask_3d = triplet_mask_raw.unsqueeze(1)

            if self._partial_participation:
                triplet_bias = self._scatter_triplet_bias(triplet_bias, enc.x_jagged.shape[1])
                triplet_mask_3d = self._scatter_triplet_mask(triplet_mask_raw, enc.x_jagged.shape[1])

        # Build 3D padding mask from full sequence
        triplet_adj_mask = self._build_triplet_adjacency_mask(enc.x_jagged_valid)

        # Combine physics triplet mask with adjacency mask
        if triplet_mask_3d is not None:
            triplet_adj_mask = triplet_adj_mask | triplet_mask_3d

        x_jagged = enc.x_jagged
        use_ckpt = self._rank3_config.gradient_checkpointing and self.training
        for block in self.rank3_blocks:
            if use_ckpt:
                x_jagged = torch_checkpoint(
                    block,
                    x_jagged,
                    mask=enc.particle_adjacency_mask,
                    pairwise_bias=enc.pairwise_bias,
                    triplet_bias=triplet_bias,
                    triplet_mask=triplet_adj_mask,
                    use_reentrant=False,
                )
            else:
                x_jagged = block(
                    x_jagged,
                    mask=enc.particle_adjacency_mask,
                    pairwise_bias=enc.pairwise_bias,
                    triplet_bias=triplet_bias,
                    triplet_mask=triplet_adj_mask,
                )

        return EncoderOutput(
            x_jagged=x_jagged,
            x_jagged_valid=enc.x_jagged_valid,
            particle_adjacency_mask=enc.particle_adjacency_mask,
            pairwise_bias=enc.pairwise_bias,
            kinematics=enc.kinematics,
        )

    def _run_rank3_pt_hard(self, enc: EncoderOutput) -> EncoderOutput:
        """Execute rank-3 blocks on the top-k particles by pT (no learned router).

        Physics-informed hard routing: selects the highest-pT particles for
        rank-3 processing.  Useful as a diagnostic baseline to determine
        whether the routing problem is solvable and whether pT is a good proxy
        for particle importance.  No STE, no auxiliary loss, no noise.
        """
        from seesawml.models.transformers.attention import build_adjacency_attention_mask

        assert self._rank3_config is not None
        assert self._routing_config is not None
        assert enc.kinematics is not None, "pT-hard routing requires kinematics (particle_attention must be configured)"

        pt, eta, phi, energy, sub_mask = enc.kinematics  # each (B, N_sub)

        # Use pT as routing score.  Mask padded positions to -inf.
        pt_scores = pt.clone()
        pt_scores = pt_scores.masked_fill(sub_mask, -1e9)

        # Handle partial participation: if N_sub < N_total, map sub-indices
        # back to full-sequence space.
        if self._partial_participation:
            N_total = enc.x_jagged.shape[1]
            # Scatter pT scores into full-sequence space
            full_pt = pt_scores.new_full((pt_scores.size(0), N_total), -1e9)
            full_pt[:, self._participating_idx] = pt_scores
            pt_scores = full_pt

        valid_mask = enc.x_jagged_valid
        if valid_mask is None:
            raise RuntimeError("CANDY routing requires padded validity masks.")

        available_k = int((~valid_mask).sum(dim=-1).min().item())
        if available_k < 2:
            raise ValueError("CANDY routing requires at least 2 valid particles per batch item.")

        k = min(self._routing_config.rank3_k, available_k)

        # Also mask padding in full-sequence space
        pt_scores = pt_scores.masked_fill(valid_mask, -1e9)

        _, idx = pt_scores.topk(k, dim=-1)  # (B, k)
        selected = gather_by_index(enc.x_jagged, idx)  # (B, k, D)

        # --- Derive routed padding mask ---
        routed_valid = valid_mask.gather(1, idx)  # (B, k)

        # --- Pairwise bias and adjacency mask ---
        routed_adj_mask = build_adjacency_attention_mask(routed_valid)

        routed_pw_bias: Tensor | None = None
        if enc.pairwise_bias is not None:
            routed_pw_bias = gather_pairwise_by_index(enc.pairwise_bias, idx)

        # --- Triplet bias ---
        triplet_bias, triplet_adj_mask = self._compute_routed_triplet_bias(
            enc,
            idx,
            routed_valid,
        )

        # --- Run rank-3 blocks ---
        x_routed = selected
        use_ckpt = self._rank3_config.gradient_checkpointing and self.training
        for block in self.rank3_blocks:
            if use_ckpt:
                x_routed = torch_checkpoint(
                    block,
                    x_routed,
                    mask=routed_adj_mask,
                    pairwise_bias=routed_pw_bias,
                    triplet_bias=triplet_bias,
                    triplet_mask=triplet_adj_mask,
                    use_reentrant=False,
                )
            else:
                x_routed = block(
                    x_routed,
                    mask=routed_adj_mask,
                    pairwise_bias=routed_pw_bias,
                    triplet_bias=triplet_bias,
                    triplet_mask=triplet_adj_mask,
                )

        # --- Scatter back with gating ---
        gate_values = self.scatter_combiner(x_routed)  # (B, k, D)
        x_enriched = scatter_back(enc.x_jagged, x_routed, idx, gate_values)

        return EncoderOutput(
            x_jagged=x_enriched,
            x_jagged_valid=enc.x_jagged_valid,
            particle_adjacency_mask=enc.particle_adjacency_mask,
            pairwise_bias=enc.pairwise_bias,
            kinematics=enc.kinematics,
        )

    def _compute_routed_triplet_bias(
        self,
        enc: EncoderOutput,
        idx: Tensor,
        routed_valid: Tensor,
    ) -> tuple[Tensor | None, Tensor]:
        """Compute triplet bias and mask for the routed particle subset.

        Handles the N_sub ↔ N_total index space mismatch when
        ``_partial_participation`` is active.

        Parameters
        ----------
        enc : EncoderOutput
            Full encoder output (kinematics in N_sub space).
        idx : Tensor
            ``(B, k)`` — router-selected indices in N_total space.
        routed_valid : Tensor
            ``(B, k)`` bool — ``True`` = padded among selected particles.

        Returns
        -------
        triplet_bias : Tensor | None
            ``(B, H, k, k, k)`` or ``None``.
        triplet_adj_mask : Tensor
            ``(B, 1, k, k, k)`` — combined adjacency + physics mask.

        """
        assert self._rank3_config is not None
        triplet_bias: Tensor | None = None
        triplet_mask_3d: Tensor | None = None

        if self._rank3_config.triplet_bias and enc.kinematics is not None:
            pt, eta, phi, energy, sub_mask = enc.kinematics
            # pt, eta, phi, energy, sub_mask are each (B, N_sub)

            if self._partial_participation:
                # Kinematics are in sub-sequence space [0, N_sub).
                # Router indices are in full-sequence space [0, N_total).
                # Build inverse map: full_idx → sub_idx.
                N_total = enc.x_jagged.shape[1]
                N_sub = pt.shape[1]
                inv_map = torch.full(
                    (N_total,),
                    -1,
                    dtype=torch.long,
                    device=idx.device,
                )
                inv_map[self._participating_idx] = torch.arange(
                    N_sub,
                    device=idx.device,
                )
                sub_idx = inv_map[idx]  # (B, k), -1 if not participating

                # Non-participating routed particles have no kinematics —
                # mark them as padded so triplet features are masked out.
                not_participating = sub_idx < 0
                sub_idx_safe = sub_idx.clamp(min=0)

                routed_pt = pt.gather(1, sub_idx_safe)
                routed_eta = eta.gather(1, sub_idx_safe)
                routed_phi = phi.gather(1, sub_idx_safe)
                routed_energy = energy.gather(1, sub_idx_safe)
                routed_sub_mask = sub_mask.gather(1, sub_idx_safe) | not_participating
            else:
                # N_sub == N_total — indices map directly
                routed_pt = pt.gather(1, idx)
                routed_eta = eta.gather(1, idx)
                routed_phi = phi.gather(1, idx)
                routed_energy = energy.gather(1, idx)
                routed_sub_mask = sub_mask.gather(1, idx)

            triplet_raw, triplet_mask_raw = self.triplet_calculator(
                routed_pt,
                routed_eta,
                routed_phi,
                routed_energy,
                routed_sub_mask,
            )
            # triplet_raw: (B, k, k, k, C), triplet_mask_raw: (B, k, k, k)
            triplet_bias = self.triplet_embedder(triplet_raw, triplet_mask_raw)
            # triplet_bias: (B, H, k, k, k)
            triplet_mask_3d = triplet_mask_raw.unsqueeze(1)  # (B, 1, k, k, k)

        # Triplet adjacency mask for routed subset
        triplet_adj_mask = self._build_triplet_adjacency_mask(routed_valid)  # (B, 1, k, k, k)

        if triplet_mask_3d is not None:
            triplet_adj_mask = triplet_adj_mask | triplet_mask_3d

        return triplet_bias, triplet_adj_mask

    # ------------------------------------------------------------------
    # Triplet scatter / mask helpers
    # ------------------------------------------------------------------

    def _scatter_triplet_bias(self, bias: Tensor, n_total: int) -> Tensor:
        """Scatter (B, H, N_sub, N_sub, N_sub) triplet bias into (B, H, N_total, N_total, N_total)."""
        b, h = bias.shape[:2]
        idx = self._participating_idx  # (N_sub,)
        full = bias.new_zeros(b, h, n_total, n_total, n_total)
        # Use advanced indexing: scatter sub-cube into full tensor
        ii = idx[:, None, None]  # (N_sub, 1, 1)
        jj = idx[None, :, None]  # (1, N_sub, 1)
        kk = idx[None, None, :]  # (1, 1, N_sub)
        full[:, :, ii, jj, kk] = bias
        return full

    def _scatter_triplet_mask(self, mask: Tensor, n_total: int) -> Tensor:
        """Scatter (B, N_sub, N_sub, N_sub) triplet mask into (B, 1, N_total, N_total, N_total).

        Non-participating positions are marked as masked (True).
        """
        b = mask.shape[0]
        idx = self._participating_idx
        # Start with all masked
        full = mask.new_ones(b, 1, n_total, n_total, n_total)
        ii = idx[:, None, None]
        jj = idx[None, :, None]
        kk = idx[None, None, :]
        full[:, :, ii, jj, kk] = mask.unsqueeze(1)
        return full

    @staticmethod
    def _build_triplet_adjacency_mask(invalid: Tensor) -> Tensor:
        """Build (B, 1, N, N, N) mask where True = any index padded.

        Parameters
        ----------
        invalid : Tensor
            Shape (B, N), True = padded.

        """
        m = invalid  # (B, N)
        mask = m[:, :, None, None] | m[:, None, :, None] | m[:, None, None, :]
        return mask.unsqueeze(1)  # (B, 1, N, N, N)
