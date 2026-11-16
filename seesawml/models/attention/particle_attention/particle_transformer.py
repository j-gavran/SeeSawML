from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, TypeAlias, cast

import torch
from torch import nn

from seesawml.models.attention.attend import scatter_pairwise_bias
from seesawml.models.attention.blocks import AttentionEncoder, VarlenAttentionEncoder
from seesawml.models.attention.config import AttentionBlockConfig, AttentionEncoderConfig
from seesawml.models.attention.particle_attention.config import (
    METConfig,
    METInjectionConfig,
    ParticleFeatureSpec,
    ParticleTransformerConfig,
)
from seesawml.models.attention.particle_attention.ftag import FTagPairwiseFeatures
from seesawml.models.attention.particle_attention.met import (
    METFeatureEmbedder,
    METInjector,
    METPairwiseFeatures,
    METParticleFeatureCalculator,
)
from seesawml.models.attention.particle_attention.pairwise_features import (
    PairwiseFeaturesCalculator,
    PairwiseFeaturesEmbedder,
    count_valid_pairs,
    derive_energy_from_mass,
    enumerate_valid_pairs,
)
from seesawml.models.attention.pooling import (
    AttentionPooling,
    MultiQueryCombiner,
    PoolingConfig,
    VarlenAttentionPooling,
)
from seesawml.models.backbone import Backbone
from seesawml.models.components.moe import (
    LearnedMoEFFNAdapter,
    ModalityMoEFFN,
    ModalityMoEFFNAdapter,
    MoEBlockConfig,
    MoEConfig,
    MoEFFN,
)
from seesawml.models.components.stream_fuser import FusionContext, StreamFuser
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.config import DenseTokenStream, VarlenTokenStream
from seesawml.models.embeddings.embedders import SourceConditioningConfig
from seesawml.models.model_config import ModelConfig
from seesawml.registry import register_backbone
from seesawml.utils.logging import logger
from seesawml.utils.varlen_ops import varlen_seq_index

if TYPE_CHECKING:
    from seesawml.models.tasks.base import Task


# (pt, eta, phi, energy, invalid, modality_ids, flavor)
Kinematics: TypeAlias = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]


@register_backbone
class ParticleTransformer(Backbone):
    _scatter_index: torch.Tensor
    _quantity_modality_mask: torch.Tensor

    # model builder hook
    model_config_cls = ParticleTransformerConfig

    def __init__(
        self,
        attn_config: AttentionEncoderConfig,
        tasks: Task | list[Task],
        model_config: ModelConfig,
        composer: Composer | None = None,
        stream_fuser: StreamFuser | None = None,
        use_varlen: bool = False,
        source_conditioning_config: SourceConditioningConfig | None = None,
        moe_config: MoEConfig | None = None,
        pooling_config: PoolingConfig | None = None,
    ) -> None:
        block_config = attn_config.block
        embedding_dim = block_config.embedding_dim

        if not isinstance(model_config, ParticleTransformerConfig):
            raise TypeError(
                f"ParticleTransformer expected a ParticleTransformerConfig, got {type(model_config).__name__}."
            )

        super().__init__(
            attn_config=attn_config,
            tasks=tasks,
            model_config=model_config,
            composer=composer,
            stream_fuser=stream_fuser,
            use_varlen=use_varlen,
            source_conditioning_config=source_conditioning_config,
            moe_config=moe_config,
            pooling_config=pooling_config,
        )

        # particle attention (pairwise-bias + optional MET)
        self.particle_attention = model_config.particle_attention

        self._kinematics_dtype = torch.float32
        if self.particle_attention is not None and self.particle_attention.kinematics_dtype == "float64":
            self._kinematics_dtype = torch.float64
        elif self.particle_attention is not None:
            logger.warning("kinematics_dtype is set to float32: use float64 for new models!")

        # factor taking the MET pt column into the unit of the particle momenta (`met_unit`)
        self._met_scale = self.particle_attention.met_scale if self.particle_attention is not None else 1.0

        self._setup_particle_attention(
            embedding_dim=embedding_dim,
            num_heads=block_config.heads,
            depth=attn_config.depth,
        )

        # main self-attention encoder
        encoder_cls: type[nn.Module] = VarlenAttentionEncoder if use_varlen else AttentionEncoder
        self.main_encoder = encoder_cls(
            embedding_dim=embedding_dim,
            depth=attn_config.depth,
            heads=block_config.heads,
            dim_head=block_config.dim_head,
            mlp_dim=block_config.mlp_dim,
            attn_dropout=block_config.attn_dropout,
            ff_dropout=block_config.ff_dropout,
            ff_block_variant=block_config.ff_block_variant,
            class_attention=False,
            first_attn_no_residual=attn_config.first_attn_no_residual,
            first_attn_no_layernorm=attn_config.first_attn_no_layernorm,
            norm_type=block_config.norm_type,
            qk_norm_type=block_config.qk_norm_type,
            talking_heads=block_config.talking_heads,
            gated=block_config.gated,
            drop_path_rates=attn_config.drop_path_rates,
            layer_scale_init=attn_config.layer_scale_init,
            sdp_backend=block_config.sdp_backend,
            varlen_backend=block_config.varlen_backend,
            gradient_checkpointing=attn_config.gradient_checkpointing,
        )

        self.pool: AttentionPooling | VarlenAttentionPooling | None = None
        self.query_combiner: MultiQueryCombiner | None = None
        self._setup_pooling(block_config)

        # per block MoE adapters
        self._current_modality_ids: torch.Tensor | None = None
        self._moe_aux_buffer: torch.Tensor | None = None

        self._current_source_name_indices: torch.Tensor | None = None
        self._current_source_ids: torch.Tensor | None = None

        if moe_config is not None:
            self._setup_moe(moe_config, embedding_dim)

    def _compute_fuser_prepend_count(self) -> int:
        """Number of tokens the StreamFuser prepends into main before the backbone."""
        if self.stream_fuser is None or self.composer is None:
            return 0

        total = 0
        for name in self.stream_fuser.pre_backbone_groups:
            if name == "cls":
                total += self.composer._n_cls
            elif name == "registers":
                total += self.composer._n_registers
            elif name in self.composer._n_side_per_embedder:
                total += self.composer._n_side_per_embedder[name]

        return total

    def _setup_particle_attention(self, embedding_dim: int, num_heads: int, depth: int) -> None:
        if self.particle_attention is None:
            return None

        if self.composer is None:
            raise ValueError("Particle attention requires a composer to resolve modality order!")

        spec_by_name = self.particle_attention.as_dict()

        met_cfg = self.particle_attention.met_config
        ftag_cfg = self.particle_attention.ftag_config
        self._has_met = met_cfg is not None
        self._has_ftag = ftag_cfg is not None

        # MET config
        met_pairwise: METPairwiseFeatures | None = None
        if met_cfg is not None:
            self.met_calculator = METParticleFeatureCalculator(
                quantities=met_cfg.quantities,
                log_kind=self.particle_attention.log_kind,
                kinematics_dtype=self._kinematics_dtype,
            )
            met_pairwise = METPairwiseFeatures(quantities=met_cfg.quantities)

        # Ftag config
        ftag_pairwise: FTagPairwiseFeatures | None = None
        if ftag_cfg is not None:
            ftag_pairwise = FTagPairwiseFeatures(
                quantities=ftag_cfg.quantities,
                num_bins=ftag_cfg.ftag_num_bins,
                prior_weights=ftag_cfg.prior_weights,
                zero_bins=ftag_cfg.zero_bins,
                mass_mu=ftag_cfg.ftag_mass_mu,
                mass_sigma=ftag_cfg.ftag_mass_sigma,
            )

        self.pairwise_calculator = PairwiseFeaturesCalculator(
            quantities=list(self.particle_attention.kinematic_quantities),
            log_kind=self.particle_attention.log_kind,
            met=met_pairwise,
            ftag=ftag_pairwise,
            kinematics_dtype=self._kinematics_dtype,
        )

        # guard ordering agreement of the full channel stack
        all_quantities = self.particle_attention.all_quantities
        if all_quantities != self.pairwise_calculator.active_quantities:
            raise ValueError(
                f"particle_attention channel order {all_quantities} does not match the "
                f"pairwise calculator's channel order {self.pairwise_calculator.active_quantities}. "
            )

        ordered_mains: list[str] = list(self.composer.main_names)

        unknown_specs: list[str] = []
        for name in spec_by_name:
            if name not in ordered_mains:
                unknown_specs.append(name)

        if unknown_specs:
            raise ValueError(
                f"particle_attention.modalities references {unknown_specs} but those are not "
                f"composer main modalities. Composer mains: {ordered_mains}."
            )

        self._particle_attention_specs: list[ParticleFeatureSpec] = []
        for name in ordered_mains:
            if name in spec_by_name:
                self._particle_attention_specs.append(spec_by_name[name])

        self._partial_participation = len(self._particle_attention_specs) < len(ordered_mains)

        # map each participating modality to a contiguous index (0, 1, ...)
        self._modality_index: dict[str, int] = {}
        for i, spec in enumerate(self._particle_attention_specs):
            self._modality_index[spec.object_name] = i

        # `_quantity_modality_mask[m, c]` is True when modality `m`
        # enables quantity `c` (in the union channel order)
        mask_rows = self.particle_attention.quantity_modality_mask(self._particle_attention_specs)
        if mask_rows:
            mask_buf = torch.tensor(mask_rows, dtype=torch.bool)
        else:
            mask_buf = torch.zeros((0, len(all_quantities)), dtype=torch.bool)

        self.register_buffer("_quantity_modality_mask", mask_buf, persistent=False)

        # the gate is a no-op when every participating modality enables every channel
        self._needs_quantity_gate = not bool(mask_buf.all())

        emb_cfg = self.particle_attention.pairwise_embedder
        pair_hidden_dim = emb_cfg.embedding_dim if emb_cfg.embedding_dim is not None else embedding_dim
        pair_num_layers = depth if emb_cfg.per_layer_bias or emb_cfg.per_layer_affine else 1

        # one shared embedder over the full channel stack (kinematic + MET + ftag)
        self.pairwise_embedder = PairwiseFeaturesEmbedder(
            input_dim=self.particle_attention.feature_dim,
            hidden_dim=pair_hidden_dim,
            num_heads=num_heads,
            num_layers=pair_num_layers,
            depth=emb_cfg.depth,
            activation=emb_cfg.activation,
            mult=emb_cfg.mult,
            dropout=emb_cfg.dropout,
            norm_type=emb_cfg.norm_type,
            residual=emb_cfg.residual,
            input_norm=emb_cfg.input_norm,
            zero_init_head=emb_cfg.zero_init_head,
            per_layer_affine=emb_cfg.per_layer_affine,
        )

        # MET token-injection path (opt-in via `particle_attention.met_injection`)
        inj_cfg = self.particle_attention.met_injection
        self._inject_met_enabled = inj_cfg is not None

        if inj_cfg is not None:
            self.met_injection_calculator = METParticleFeatureCalculator(
                quantities=inj_cfg.quantities,
                log_kind=self.particle_attention.log_kind,
                kinematics_dtype=self._kinematics_dtype,
            )
            inj_embed_dim = inj_cfg.embedding_dim if inj_cfg.embedding_dim is not None else embedding_dim
            self.met_embedder = METFeatureEmbedder(
                input_dim=self.met_injection_calculator.feature_dim,
                embed_dims=(inj_cfg.hidden_dim,),
                output_dim=inj_embed_dim,
            )
            self.met_injector = METInjector(
                mode=inj_cfg.mode,
                embed_dim=inj_embed_dim,
                gate_init_bias=inj_cfg.gate_init_bias,
            )
            if inj_embed_dim != embedding_dim:
                raise ValueError(f"MET injection embedding_dim ({inj_embed_dim}) must match backbone embedding_dim!")

        n_pre = self._compute_fuser_prepend_count()
        self._n_pre = n_pre

        if not self.use_varlen:
            self._setup_scatter_idx(n_pre=n_pre)

    def _setup_scatter_idx(self, n_pre: int) -> None:
        """Register the static dense-path scatter index `_scatter_index`.

        Maps each participating main-token's position within the
        compact pairwise tensor onto its position in the full
        post-prepend stream. Non-participating main modalities (no
        `particle_attention.modalities` entry) keep their token slots
        in the encoder stream but are skipped here, which means the
        downstream scatter places zeros at those positions.
        """
        if self.composer is None:
            raise RuntimeError("_setup_scatter_idx requires a composer!")

        participating = {spec.object_name for spec in self._particle_attention_specs}

        idx: list[int] = []
        pos = n_pre
        for name in self.composer.main_names:
            cap = self.composer.expected_max_tokens.get(name)
            if cap is None:
                raise RuntimeError(
                    f"particle_attention scatter requires `composer.expected_max_tokens[{name!r}]` to be set!"
                )
            if name in participating:
                idx.extend(range(pos, pos + cap))
            pos += cap

        self.register_buffer("_scatter_index", torch.tensor(idx, dtype=torch.long), persistent=False)

    def _setup_moe(self, moe_config: MoEConfig, embedding_dim: int) -> None:
        """Replace the FFN inside selected encoder layers with an MoE variant.

        Two MoE kinds, picked per layer block:
          - `"learned"` - `MoEFFN` with a learned router and a load-balancing aux loss
          - `"modality"` - `ModalityMoEFFN` with one FFN per modality id. Routes by
            exact `modality_ids` match. No router, no aux loss. Best for early layers.

        Schema (list of per-block configs)::

            backbone.moe:
              blocks:
                - kind: modality
                  layers: [0, 1]
                  modality_ids: [0, 1, 2, 3, 4]
                  expert_hidden_dim: 128
                - kind: learned
                  layers: [2, 3]
                  n_experts: 8
                  top_k: 2
                  expert_hidden_dim: 128
                  routing_mode: token_choice
                  capacity_factor: 1.25
                  aux_loss_coef: 0.01
              aux_coef: 1.0   # outer trainer-side scale on the learned-MoE aux loss
        """

        depth = len(self.main_encoder.layers)  # type: ignore[arg-type]
        all_moe_layers: list[int] = []

        for block in moe_config.blocks:
            layers_list = self._resolve_moe_layers(block.layers, depth)
            if not layers_list:
                continue

            if block.kind == "learned":
                self._install_learned_moe(layers_list, block, embedding_dim)
            elif block.kind == "modality":
                self._install_modality_moe(layers_list, block, embedding_dim)
            else:
                raise ValueError(f"Kind must be 'learned' or 'modality', got {block.kind!r}.")

            all_moe_layers.extend(layers_list)

        self._moe_layers = sorted(set(all_moe_layers))
        self._moe_aux_coef = float(moe_config.aux_coef)

    @staticmethod
    def _resolve_moe_layers(layers_cfg: list[int] | None, depth: int) -> list[int]:
        """Resolve `layers` from a per-block config to a sorted list of indices."""
        if layers_cfg is None:
            raise ValueError(f"Layers must be set explicitly (a list of layer indices in [0, {depth})).")

        out = sorted({int(i) for i in layers_cfg})
        for i in out:
            if i < 0 or i >= depth:
                raise ValueError(f"backbone.moe layer index {i} out of range [0, {depth}).")

        return out

    def _install_learned_moe(self, layers: list[int], block: MoEBlockConfig, embedding_dim: int) -> None:
        if block.n_experts is None:
            raise ValueError("learned-MoE block must specify `n_experts`.")

        encoder_layers: nn.ModuleList = cast(nn.ModuleList, self.main_encoder.layers)

        for idx in layers:
            layer = encoder_layers[idx]
            n_modalities = len(self.composer.modality_registry) if self.composer is not None else 0
            moe = MoEFFN(
                dim=embedding_dim,
                n_experts=int(block.n_experts),
                top_k=int(block.top_k),
                expert_hidden_dim=block.expert_hidden_dim,
                routing_mode=block.routing_mode,
                capacity_factor=float(block.capacity_factor),
                aux_loss_coef=float(block.aux_loss_coef),
                router_jitter_eps=float(block.router_jitter_eps),
                z_loss_coef=float(block.z_loss_coef),
                norm_type=self.attn_config.block.norm_type,  # type: ignore[union-attr]
                dropout=float(block.dropout),
                n_source_names=len(self.source_names),
                n_modalities=n_modalities,
            )
            layer.ff = LearnedMoEFFNAdapter(moe, self)

            if block.disable_drop_path:
                layer.drop_path_attn, layer.drop_path_ff = None, None  # type: ignore[assignment]

            if block.disable_layer_dropout:
                attend = getattr(layer.attn, "attend", None)
                if attend is not None and hasattr(attend, "dropout_p"):
                    attend.dropout_p = 0.0

    def _install_modality_moe(self, layers: list[int], block: MoEBlockConfig, embedding_dim: int) -> None:
        if block.modality_ids is not None:
            modality_ids = [int(m) for m in block.modality_ids]
        elif self.composer is not None:
            modality_ids = list(self.composer.modality_registry.values())
            if not modality_ids:
                raise ValueError(
                    "modality-MoE block has no `modality_ids` and the composer has no modalities registered."
                )
        else:
            raise ValueError("modality-MoE block requires `modality_ids` (no composer to derive them from).")

        encoder_layers: nn.ModuleList = cast(nn.ModuleList, self.main_encoder.layers)

        for idx in layers:
            layer = encoder_layers[idx]
            mod_moe = ModalityMoEFFN(
                dim=embedding_dim,
                modality_ids=modality_ids,
                expert_hidden_dim=block.expert_hidden_dim,
                norm_type=self.attn_config.block.norm_type,  # type: ignore[union-attr]
                dropout=float(block.dropout),
            )
            layer.ff = ModalityMoEFFNAdapter(mod_moe, self)

            if block.disable_drop_path:
                layer.drop_path_attn, layer.drop_path_ff = None, None  # type: ignore[assignment]

            if block.disable_layer_dropout:
                attend = getattr(layer.attn, "attend", None)
                if attend is not None and hasattr(attend, "dropout_p"):
                    attend.dropout_p = 0.0

    @property
    def last_moe_aux_loss(self) -> torch.Tensor | None:
        """Aux load-balancing loss accumulated across all MoE-replaced FFNs in the most recent forward."""
        if self._moe_aux_buffer is None:
            return None
        return self._moe_aux_coef * self._moe_aux_buffer

    def _setup_pooling(self, block_config: AttentionBlockConfig) -> None:
        """Build the pre-logits pooling module."""
        if self.pooling_config.kind == "class":
            return None

        if self.composer is not None and self.composer.cls is not None:
            raise ValueError(
                "pooling.kind='cross' is incompatible with composer `add_cls=True`! "
                "cross-attention pooling replaces the CLS token - disable CLS on the composer."
            )

        if self.pooling_config.mode == "per_task":
            num_queries = len(self.tasks)
        elif self.pooling_config.mode == "multi_query":
            num_queries = len(self.tasks) * self.pooling_config.n_queries
        else:
            num_queries = 1

        pool_cls: type[AttentionPooling] | type[VarlenAttentionPooling] = (
            VarlenAttentionPooling if self.use_varlen else AttentionPooling
        )
        self.pool = pool_cls(
            dim=block_config.embedding_dim,
            heads=block_config.heads,
            dim_head=block_config.dim_head,
            num_queries=num_queries,
            dropout=0.0,
            pre_norm=True,
            norm_type=block_config.norm_type,
            qk_norm_type=block_config.qk_norm_type,
            talking_heads=block_config.talking_heads,
            sdp_backend=block_config.sdp_backend,
            varlen_backend=block_config.varlen_backend,
        )

        if self.pooling_config.mode == "multi_query":
            self.query_combiner = MultiQueryCombiner(
                dim=block_config.embedding_dim,
                n_queries=self.pooling_config.n_queries,
                combine=self.pooling_config.combine,
                query_dropout=self.pooling_config.query_dropout,
            )
        return None

    def forward(
        self,
        batch: dict[str, dict[str, torch.Tensor]],
        source_ids: torch.Tensor | None = None,
        source_name: str | None = None,
    ) -> dict[str, torch.Tensor]:
        stream = self.encode(batch, source_ids=source_ids, source_name=source_name)

        # 9. Per-task heads: pool once, then route the pooled features through each task's head
        if self.pooling_config.kind == "cross":
            pooled_full = self._pool_cross(stream)  # (B, Q, D)
            if self.pooling_config.mode == "per_task":  # `(B, n_tasks, D)` each task reads its own query slot
                per_task_logits: dict[str, torch.Tensor] = {}
                for i, (name, head) in enumerate(self.heads.items()):
                    per_task_logits[name] = self._apply_head(name, head, pooled_full[:, i])

                return per_task_logits

            if self.pooling_config.mode == "multi_query":
                if self.query_combiner is None:
                    raise RuntimeError("pooling.mode='multi_query' but no query combiner was built!")

                # `(B, n_tasks * n_queries, D)` -> combine each task's `n_queries` block into its own `(B, D)` vector
                combined = self.query_combiner.combine_blocks(pooled_full)  # (B, n_tasks, D)
                per_task_logits = {}
                for i, (name, head) in enumerate(self.heads.items()):
                    per_task_logits[name] = self._apply_head(name, head, combined[:, i])

                return per_task_logits

            pooled = pooled_full[:, 0]  # shared: returns a single `(B, D)`, feeds every task's head
        else:
            # CLS lives in `side` (always dense), so class pooling reads it the same way from dense and varlen streams
            pooled = self._pool_cls(stream)

        per_task_logits = {}
        for name, head in self.heads.items():
            per_task_logits[name] = self._apply_head(name, head, pooled)

        return per_task_logits

    def encode(
        self,
        batch: dict[str, dict[str, torch.Tensor]],
        source_ids: torch.Tensor | None = None,
        source_name: str | None = None,
    ) -> DenseTokenStream | VarlenTokenStream:
        """Run the model up to the pooling: the token stream out of the main encoder and its hooks.

        `forward` pools this stream and applies the task heads.
        """
        if self.composer is None:
            raise RuntimeError("ParticleTransformer.forward(batch) requires a composer!")

        # 0. Reset the per-forward state
        self._moe_aux_buffer = None
        self._current_modality_ids = None
        self._current_source_ids = source_ids
        self._current_kin = None

        # 0a. Per-sample source-name index, only for the name-keyed MoE diagnostics
        if source_ids is not None and self.source_names:
            name_idx = int(self.source_name_to_index.get(source_name or "", 0))
            self._current_source_name_indices = source_ids.new_full(source_ids.shape, name_idx)
        else:
            self._current_source_name_indices = None

        # 1. Extract raw (pre-scaling) kinematics before the composer runs
        kin = self._extract_kinematics(batch) if self.particle_attention is not None else None
        self._current_kin = kin

        # 2. Composer -> DenseTokenStream | VarlenTokenStream
        stream = self.composer(batch, source_name=source_name)

        # 2b. Attach per-sample source_ids so TokenConditioning can broadcast them
        if source_ids is not None:
            stream.source_ids = source_ids
            stream.source_name_indices = self._current_source_name_indices

        # 3. Project composer output up/down to the backbone's embedding_dim
        if self._project_to_backbone:
            stream.tokens = self.composer_projection(stream.tokens)
            if stream.side is not None:
                stream.side.tokens = self.composer_projection(stream.side.tokens)

        # 4. Add per-token modality (+ optional source) conditioning
        stream = self.token_conditioning(stream)

        # 5. StreamFuser pre-backbone: prepend side groups (e.g. `event`) to the main tokens
        fusion_ctx: FusionContext | None = None
        if self.stream_fuser is not None:
            stream, fusion_ctx = self.stream_fuser.pre_backbone(stream)

        # 5b. Modality ids for the MoE, taken after the fuser has grown the token count
        self._current_modality_ids = stream.modality_ids

        # 5c. Save the masked-mean embedding pool for heads.
        self._save_embedding_pool(stream)

        is_varlen_stream = isinstance(stream, VarlenTokenStream)

        # 6. Optional pairwise bias from the kinematic, MET and ftag pair channels
        bias: torch.Tensor | list[torch.Tensor] | None = None
        if kin is not None and self.particle_attention is not None:
            met_features = None
            met_cfg = self.particle_attention.met_config
            if met_cfg is not None:
                met_features = self._compute_met_features(batch, kin, met_cfg, self.met_calculator)

            real_tokens: torch.Tensor | None = None
            num_pairs: int | None = None
            if is_varlen_stream:
                scatter_index = self._varlen_scatter_index(kin)
                n_total = self._n_pre + kin[0].shape[1]
                real_tokens, num_pairs = self._varlen_pair_layout(batch, kin)
            else:
                scatter_index = None
                n_total = stream.tokens.shape[1]

            bias = self._build_pairwise_bias(
                kin,
                n_total,
                met_features=met_features,
                scatter_index=scatter_index,
                real_tokens=real_tokens,
                num_pairs=num_pairs,
            )

            # 6a. MET token-injection (opt-in via `particle_attention.met_injection`)
            inj_cfg = self.particle_attention.met_injection
            if inj_cfg is not None:
                inj_features = self._compute_met_features(batch, kin, inj_cfg, self.met_injection_calculator)
                if is_varlen_stream:
                    stream = self._inject_met_varlen(stream, kin, inj_features)
                else:
                    stream = self._inject_met(stream, kin, inj_features, scatter_index)

        # 6b. Hook for subclasses (CANDY) to stash per-forward state for their encoder blocks
        self._pre_main_encoder_hook(kin, stream)

        # 7. Main self-attention encoder with the pairwise bias
        stream = self.main_encoder(stream, bias=bias)

        # 8. StreamFuser post-backbone (split prepended groups, run class-attn tail)
        if self.stream_fuser is not None and self.pooling_config.kind == "class":
            stream = self.stream_fuser.post_backbone(stream, fusion_ctx)  # type: ignore[arg-type]

        # 8b. Hook for subclasses between the post-backbone fuser and the pooling
        stream = self._post_main_encoder_hook(stream, bias=bias)

        return stream

    def _pool_cls(self, stream: DenseTokenStream | VarlenTokenStream) -> torch.Tensor:
        """Return per-event pooled features from the `pooling.group` side tokens, averaged over the group."""
        group = self.pooling_config.group
        if stream.side is None or group not in stream.side.slices:
            have = sorted(stream.side.slices) if stream.side is not None else []
            raise RuntimeError(f"pooling.group={group!r} is not a side-token group. Have {have}.")

        start, stop = stream.side.slices[group]
        return stream.side.tokens[:, start:stop].mean(dim=1)  # [B, D]

    def _pool_cross(self, stream: DenseTokenStream | VarlenTokenStream) -> torch.Tensor:
        """Return the full `(B, num_queries, D)` cross-attention output.

        With `pooling_config.mode == 'shared'` the caller takes
        `pooled[:, 0]`. With `'per_task'` each task reads its own query slot.
        With `'multi_query'` each task owns a block of `n_queries` queries.
        """
        if self.pool is None:
            raise RuntimeError("pooling.kind='cross' but no attention-pool module was built!")

        return self.pool(stream)  # [B, num_queries, D]

    def _extract_kinematics(self, batch: dict[str, dict[str, torch.Tensor]]) -> Kinematics:
        """Extract `(pt, eta, phi, energy, invalid_mask, modality_ids)` for participating modalities."""
        if self.use_varlen:
            return self._extract_kinematics_varlen(batch)

        return self._extract_kinematics_dense(batch)

    def _extract_kinematics_dense(self, batch: dict[str, dict[str, torch.Tensor]]) -> Kinematics:
        pts: list[torch.Tensor] = []
        etas: list[torch.Tensor] = []
        phis: list[torch.Tensor] = []
        energies: list[torch.Tensor] = []
        invalids: list[torch.Tensor] = []
        mod_ids_list: list[torch.Tensor] = []
        flavors: list[torch.Tensor] = []

        for spec in self._particle_attention_specs:
            mod_name = spec.object_name
            mod = batch[mod_name]

            pt = mod[spec.pt]
            eta = mod[spec.eta]
            phi = mod[spec.phi]

            if spec.energy is not None:
                energy = mod[spec.energy].to(self._kinematics_dtype)
            elif spec.rest_mass is not None:
                energy = derive_energy_from_mass(
                    pt.to(self._kinematics_dtype),
                    eta.to(self._kinematics_dtype),
                    spec.rest_mass,
                )
            else:
                raise RuntimeError(f"Modality {mod_name!r} has no `energy` column and no `rest_mass` in its spec!")

            # per-particle ftag quantile scalar (-1 "untagged" for modalities without an ftag block)
            if self._has_ftag:
                if spec.ftag is not None:
                    flavor = mod[spec.ftag.flavor].to(pt.dtype)
                else:
                    flavor = -torch.ones_like(pt)

            valid = mod.get("valid", None)
            if valid is None:
                invalid = torch.zeros_like(pt, dtype=torch.bool)
            else:
                invalid = ~valid

            pt = pt.masked_fill(invalid, 0.0)
            eta = eta.masked_fill(invalid, 0.0)
            phi = phi.masked_fill(invalid, 0.0)
            energy = energy.masked_fill(invalid, 0.0)

            pts.append(pt)
            etas.append(eta)
            phis.append(phi)
            energies.append(energy)
            invalids.append(invalid)

            if self._has_ftag:
                flavors.append(flavor.masked_fill(invalid, -1.0))

            m_idx = self._modality_index[mod_name]
            mod_ids_list.append(torch.full_like(pt, m_idx, dtype=torch.long))

        return (
            torch.cat(pts, dim=1),
            torch.cat(etas, dim=1),
            torch.cat(phis, dim=1),
            torch.cat(energies, dim=1),
            torch.cat(invalids, dim=1),
            torch.cat(mod_ids_list, dim=1),
            torch.cat(flavors, dim=1) if self._has_ftag else None,
        )

    def _extract_kinematics_varlen(self, batch: dict[str, dict[str, torch.Tensor]]) -> Kinematics:
        """Per-modality varlen kinematics to a (B, max_combined) layout."""
        meta = batch.get("metadata", None)
        if meta is None:
            raise RuntimeError(
                "Varlen particle_attention requires `metadata` with combined reorder info! "
                "Enable `combine_varlen_objects=True` in the dataloader."
            )

        perm = meta.get("combined_perm")
        cu_seqlens = meta.get("combined_cu_seqlens")
        max_seqlen: int = meta["combined_max_seqlen"]  # type: ignore[assignment]

        if perm is None or cu_seqlens is None:
            raise RuntimeError(
                "Varlen particle_attention requires `combined_perm`, `combined_cu_seqlens`, "
                "`combined_max_seqlen` in `batch['metadata']`."
            )

        spec_by_name = {s.object_name: s for s in self._particle_attention_specs}

        combined_modality_names: list[str] = meta["combined_modality_names"]  # type: ignore[assignment]
        iter_names = list(combined_modality_names)

        pts_packed: list[torch.Tensor] = []
        etas_packed: list[torch.Tensor] = []
        phis_packed: list[torch.Tensor] = []
        energies_packed: list[torch.Tensor] = []
        mod_ids_packed: list[torch.Tensor] = []
        is_part_packed: list[torch.Tensor] = []
        flavors_packed: list[torch.Tensor] = []

        for name in iter_names:
            mod = batch[name]
            is_participating = name in spec_by_name

            if is_participating:
                spec = spec_by_name[name]
                pt = mod[spec.pt]
                eta = mod[spec.eta]
                phi = mod[spec.phi]

                if spec.energy is not None:
                    energy = mod[spec.energy].to(self._kinematics_dtype)
                elif spec.rest_mass is not None:
                    energy = derive_energy_from_mass(
                        pt.to(self._kinematics_dtype),
                        eta.to(self._kinematics_dtype),
                        spec.rest_mass,
                    )
                else:
                    raise RuntimeError(f"Modality {name!r} has no `energy` column and no `rest_mass` in its spec!")

                if self._has_ftag:
                    # -1 "untagged" for modalities without an ftag block
                    flavor = mod[spec.ftag.flavor].to(pt.dtype) if spec.ftag is not None else -torch.ones_like(pt)

                m_idx = self._modality_index[name]
            else:
                # non-participating modality: don't read kinematics
                T_mod = int(mod["cu_seqlens"][-1].item())
                ref = mod["cu_seqlens"]
                pt = torch.zeros(T_mod, device=ref.device, dtype=torch.float32)
                eta = torch.zeros_like(pt)
                phi = torch.zeros_like(pt)
                energy = torch.zeros_like(pt)
                if self._has_ftag:
                    flavor = -torch.ones_like(pt)
                m_idx = 0

            pts_packed.append(pt)
            etas_packed.append(eta)
            phis_packed.append(phi)
            energies_packed.append(energy)

            if self._has_ftag:
                flavors_packed.append(flavor)

            mod_ids_packed.append(torch.full((pt.shape[0],), m_idx, dtype=torch.long, device=pt.device))
            is_part_packed.append(torch.full((pt.shape[0],), is_participating, dtype=torch.bool, device=pt.device))

        pt_cat = torch.cat(pts_packed, dim=0)
        eta_cat = torch.cat(etas_packed, dim=0)
        phi_cat = torch.cat(phis_packed, dim=0)
        energy_cat = torch.cat(energies_packed, dim=0)

        mod_ids_cat = torch.cat(mod_ids_packed, dim=0)
        is_part_cat = torch.cat(is_part_packed, dim=0)
        flavor_cat = torch.cat(flavors_packed, dim=0) if self._has_ftag else None

        perm = perm.to(pt_cat.device, dtype=torch.long)

        pt_r = pt_cat[perm]
        eta_r = eta_cat[perm]
        phi_r = phi_cat[perm]
        energy_r = energy_cat[perm]

        mod_ids_r = mod_ids_cat[perm]
        is_part_r = is_part_cat[perm]
        flavor_r = flavor_cat[perm] if flavor_cat is not None else None

        cu_long = cu_seqlens.to(device=pt_r.device, dtype=torch.long)
        lens = cu_long[1:] - cu_long[:-1]
        B = int(lens.shape[0])
        T = int(pt_r.shape[0])
        N = max_seqlen
        device = pt_r.device

        seq_id = torch.repeat_interleave(torch.arange(B, device=device), lens, output_size=T)  # [T]
        local_pos = torch.arange(T, device=device) - cu_long[:-1].repeat_interleave(lens, output_size=T)  # [T]

        pt_d = pt_r.new_zeros(B, N)
        eta_d = torch.zeros_like(pt_d)
        phi_d = torch.zeros_like(pt_d)
        energy_d = energy_r.new_zeros(B, N)  # float64 with `kinematics_dtype: float64`

        mod_ids_d = torch.zeros(B, N, dtype=torch.long, device=device)
        is_part_d = torch.zeros(B, N, dtype=torch.bool, device=device)
        invalid = torch.ones(B, N, dtype=torch.bool, device=device)

        pt_d[seq_id, local_pos] = pt_r
        eta_d[seq_id, local_pos] = eta_r
        phi_d[seq_id, local_pos] = phi_r
        energy_d[seq_id, local_pos] = energy_r

        mod_ids_d[seq_id, local_pos] = mod_ids_r
        is_part_d[seq_id, local_pos] = is_part_r
        invalid[seq_id, local_pos] = False

        invalid = invalid | (~is_part_d)

        flavor_d: torch.Tensor | None = None
        if flavor_r is not None:
            flavor_d = pt_r.new_full((B, N), -1.0)
            flavor_d[seq_id, local_pos] = flavor_r
            flavor_d = flavor_d.masked_fill(invalid, -1.0)

        return pt_d, eta_d, phi_d, energy_d, invalid, mod_ids_d, flavor_d

    def _compute_met_features(
        self,
        batch: dict[str, dict[str, torch.Tensor]],
        kin: Kinematics,
        met_cfg: METConfig | METInjectionConfig,
        calculator: METParticleFeatureCalculator,
    ) -> torch.Tensor:
        """Compute per-particle MET-relationship features for the given MET block."""
        met_events = batch.get(met_cfg.event_modality, None)
        if met_events is None:
            raise RuntimeError(
                f"MET requires `batch[{met_cfg.event_modality!r}]` (configured via the MET block's `event_modality`)."
            )

        if met_cfg.pt not in met_events or met_cfg.phi not in met_events:
            raise RuntimeError(
                f"MET requires {met_cfg.pt!r} and {met_cfg.phi!r} columns in "
                f"`batch[{met_cfg.event_modality!r}]`. Add them to the "
                f"`embedders.{met_cfg.event_modality}` config."
            )

        pt, phi = kin[0], kin[2]
        met_pt = met_events[met_cfg.pt]
        if self._met_scale != 1.0:
            met_pt = met_pt * self._met_scale
        met_phi = met_events[met_cfg.phi]

        return calculator(pt, phi, met_pt, met_phi)

    def _inject_met(
        self,
        stream: DenseTokenStream,
        kin: Kinematics,
        met_features: torch.Tensor,
        scatter_index: torch.Tensor | None = None,
    ) -> DenseTokenStream:
        """Embed MET features per participating particle and inject into the
        main stream at those positions.

        Padded slots within participating modalities have their MET embedding
        zeroed before scatter (MET is always physically valid but a padded
        particle slot should not receive enrichment).
        """
        invalid = kin[4]  # (B, N_part) - True = padded

        met_emb = self.met_embedder(met_features, mask=invalid)  # (B, N_part, D)

        valid = (~invalid).unsqueeze(-1).to(met_emb.dtype)
        met_emb = met_emb * valid

        idx = scatter_index if scatter_index is not None else self._scatter_index
        b, t_full, d = stream.tokens.shape
        met_full = stream.tokens.new_zeros(b, t_full, d)
        met_full[:, idx, :] = met_emb

        new_tokens = self.met_injector(stream.tokens, met_full)
        return replace(stream, tokens=new_tokens)

    def _inject_met_varlen(
        self,
        stream: VarlenTokenStream,
        kin: Kinematics,
        met_features: torch.Tensor,
    ) -> VarlenTokenStream:
        """Varlen counterpart of `_inject_met`: gather each packed particle
        token's MET embedding from the `(B, N_part)` local layout.

        Particle `k` of a sample sits at local position `n_pre + k` in the
        packed stream, so the gather is a direct local-coordinate lookup.
        Prepended side tokens (local position < `n_pre`) receive nothing.
        """
        invalid = kin[4]  # (B, N_part) - True = padded

        met_emb = self.met_embedder(met_features, mask=invalid)  # (B, N_part, D)
        met_emb = met_emb * (~invalid).unsqueeze(-1).to(met_emb.dtype)

        seq_id, local_pos = varlen_seq_index(stream.cu_seqlens, stream.tokens.shape[0])
        lp = local_pos - self._n_pre
        take = (lp >= 0) & (lp < met_emb.shape[1])

        # compile friendly clamped gather + mask multiply instead of `met_pack[take] = ...`
        lp_safe = lp.clamp(min=0, max=met_emb.shape[1] - 1)
        met_pack = met_emb[seq_id, lp_safe].to(stream.tokens.dtype) * take.unsqueeze(-1)

        new_tokens = self.met_injector(stream.tokens, met_pack)
        return replace(stream, tokens=new_tokens)

    def _varlen_scatter_index(
        self,
        kin: Kinematics,
    ) -> torch.Tensor:
        """Dynamic scatter index matching the varlen->dense compact layout.

        Kinematics shape is `(B, max_combined)`. The varlen->dense main stream
        places particle `k` at position `n_pre + k` within each event (with
        zeros past each event's own length). Return `[n_pre, n_pre+max_combined)`.
        """
        n = kin[0].shape[1]
        return torch.arange(self._n_pre, self._n_pre + n, device=kin[0].device, dtype=torch.long)

    def _varlen_pair_layout(
        self,
        batch: dict[str, dict[str, torch.Tensor]],
        kin: Kinematics,
    ) -> tuple[torch.Tensor, int]:
        """`(B, N)` mask of every real token and the collate's pair count, so the pair enumeration needs no sync."""
        meta = batch["metadata"]
        num_pairs: int | None = meta.get("combined_num_pairs")  # type: ignore[assignment]
        if num_pairs is None:
            raise RuntimeError("Varlen particle_attention requires `combined_num_pairs` in `batch['metadata']`.")

        cu_seqlens = meta["combined_cu_seqlens"].to(device=kin[0].device, dtype=torch.long)
        lens = cu_seqlens[1:] - cu_seqlens[:-1]
        real_tokens = torch.arange(kin[0].shape[1], device=kin[0].device).unsqueeze(0) < lens.unsqueeze(1)

        return real_tokens, num_pairs

    def _quantity_modality_gate(
        self,
        modality_ids: torch.Tensor,
        pair_index: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Bool gate of the per-pair channels that either token's modality enables.

        `(T, C)` for pair rows given their `(batch_idx, row_idx, col_idx)`, else the `(B, N, N, C)` matrix.
        """
        # `_quantity_modality_mask` is a (n_modalities, C) bool buffer
        per_token = self._quantity_modality_mask[modality_ids]  # (B, N, C)

        if pair_index is not None:
            batch_idx, row_idx, col_idx = pair_index
            return per_token[batch_idx, row_idx] | per_token[batch_idx, col_idx]  # (T, C)

        return per_token.unsqueeze(2) | per_token.unsqueeze(1)  # (B, N, N, C)

    def _build_pairwise_bias(
        self,
        kin: Kinematics,
        n_total: int,
        met_features: torch.Tensor | None = None,
        scatter_index: torch.Tensor | None = None,
        real_tokens: torch.Tensor | None = None,
        num_pairs: int | None = None,
    ) -> torch.Tensor | list[torch.Tensor]:
        """Build the pairwise bias and scatter it to `(B, H, n_total, n_total)`.

        `n_total` is the per-sample local width of the full token stream
        (prepended side tokens + particle slots): the padded token-axis
        length on the dense path, `n_pre + max_combined` on the varlen path.
        `real_tokens` `(B, N)` and `num_pairs` come from the varlen collate and
        keep the pair enumeration static. Without them (dense layout) the pairs
        of unpadded tokens are counted on the device, one sync per step.
        """
        pt, eta, phi, energy, invalid, modality_ids, flavor = kin

        gate: torch.Tensor | None = None

        if self.pairwise_calculator.is_in_onnx_export():
            pair_raw, _ = self.pairwise_calculator(
                pt,
                eta,
                phi,
                energy,
                invalid,
                flavor=flavor,
                met_features=met_features,
            )
            if self._needs_quantity_gate:
                gate = self._quantity_modality_gate(modality_ids)
                pair_raw = pair_raw * gate.to(pair_raw.dtype)

            bias = self.pairwise_embedder(pair_raw, channel_gate=gate)
        else:
            if real_tokens is None:
                real_tokens = ~invalid
            if num_pairs is None:
                num_pairs = count_valid_pairs(real_tokens)

            batch_idx, row_idx, col_idx = enumerate_valid_pairs(real_tokens, num_pairs)
            pair_raw, pair_mask = self.pairwise_calculator.pair_forward(
                pt,
                eta,
                phi,
                energy,
                invalid,
                batch_idx,
                row_idx,
                col_idx,
                flavor=flavor,
                met_features=met_features,
            )

            if self._needs_quantity_gate:
                gate = self._quantity_modality_gate(modality_ids, (batch_idx, row_idx, col_idx))
                pair_raw = pair_raw * gate.to(pair_raw.dtype)

            bias = self.pairwise_embedder.pair_forward(
                pair_raw,
                pair_mask,
                batch_idx,
                row_idx,
                col_idx,
                pt.shape[0],
                pt.shape[1],
                channel_gate=gate,
            )

        if scatter_index is not None:
            idx = scatter_index
        else:
            idx = self._scatter_index

        return self._finalize_bias(bias, idx, n_total)

    def _finalize_bias(
        self,
        bias: torch.Tensor | list[torch.Tensor],
        idx: torch.Tensor,
        n_total: int,
    ) -> torch.Tensor | list[torch.Tensor]:
        """Scatter the bias to the full stream layout. Handles single or per-layer pairwise biases."""
        if isinstance(bias, list):
            out: list[torch.Tensor] = []
            for b in bias:
                out.append(self._finalize_one(b, idx, n_total))
            return out

        return self._finalize_one(bias, idx, n_total)

    def _finalize_one(
        self,
        bias: torch.Tensor,
        idx: torch.Tensor,
        n_total: int,
    ) -> torch.Tensor:
        if bias.shape[-1] == n_total and not self._partial_participation:
            return bias

        return scatter_pairwise_bias(bias, idx, n_total)
