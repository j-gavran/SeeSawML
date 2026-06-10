from dataclasses import replace
from typing import TYPE_CHECKING, TypeAlias, cast

import torch
from torch import nn

from seesawml.models.attention.attend import scatter_pairwise_bias
from seesawml.models.attention.blocks import AttentionEncoder, VarlenAttentionEncoder
from seesawml.models.attention.config import AttentionEncoderConfig
from seesawml.models.attention.particle_attention.config import (
    FTagConfig,
    METConfig,
    ParticleFeatureSpec,
    ParticleTransformerConfig,
)
from seesawml.models.attention.particle_attention.ftag import FTagFeatureCalculator, PairwiseFTagEmbedder
from seesawml.models.attention.particle_attention.met import (
    METFeatureEmbedder,
    METInjector,
    METParticleFeatureCalculator,
    PairwiseMETEmbedder,
)
from seesawml.models.attention.particle_attention.pairwise_features import (
    PairwiseFeaturesCalculator,
    PairwiseFeaturesEmbedder,
    derive_energy_from_mass,
)
from seesawml.models.attention.pooling import (
    AttentionPooling,
    MultiQueryCombiner,
    PoolingConfig,
    VarlenAttentionPooling,
)
from seesawml.models.backbone import Backbone, register_backbone
from seesawml.models.components.moe import (
    LearnedMoEFFNAdapter,
    ModalityMoEFFN,
    ModalityMoEFFNAdapter,
    MoEBlockConfig,
    MoEConfig,
    MoEFFN,
)
from seesawml.models.components.source_film import SourceFiLMBlockAdapter, SourceFiLMConfig
from seesawml.models.components.stream_fuser import FusionContext, StreamFuser
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.config import DenseTokenStream, VarlenTokenStream
from seesawml.models.embeddings.embedders import SourceConditioningConfig
from seesawml.models.embeddings.layout import LayoutConverter
from seesawml.models.model_config import ModelConfig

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
    _met_modality_mask: torch.Tensor
    _ftag_modality_mask: torch.Tensor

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
        modality_dropout_p: float = 0.0,
        source_conditioning_config: SourceConditioningConfig | None = None,
        moe_config: MoEConfig | None = None,
        source_film_config: SourceFiLMConfig | None = None,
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
            modality_dropout_p=modality_dropout_p,
            source_conditioning_config=source_conditioning_config,
            moe_config=moe_config,
            source_film_config=source_film_config,
            pooling_config=pooling_config,
        )

        self.layout_converter = LayoutConverter()

        # particle attention (pairwise-bias + optional MET)
        self.particle_attention = model_config.particle_attention
        self._setup_particle_attention(
            embedding_dim=embedding_dim,
            num_heads=block_config.heads,
            depth=attn_config.depth,
            norm_type=block_config.norm_type,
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
            drop_path_rates=attn_config.drop_path_rates,
            layer_scale_init=attn_config.layer_scale_init,
            sdp_backend=block_config.sdp_backend,
            gradient_checkpointing=attn_config.gradient_checkpointing,
        )

        self.pool: AttentionPooling | VarlenAttentionPooling | None = None
        self.query_combiner: MultiQueryCombiner | None = None
        self._setup_pooling(block_config)

        # per block MoE adapters
        self._current_modality_ids: torch.Tensor | None = None
        self._moe_aux_buffer: torch.Tensor | None = None

        self._current_source_name_indices: torch.Tensor | None = None

        if moe_config is not None:
            self._setup_moe(moe_config, embedding_dim)

        # per block source FiLM adapters
        self._current_source_ids: torch.Tensor | None = None
        if source_film_config is not None:
            self._install_source_film(source_film_config, embedding_dim)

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

    def _setup_particle_attention(self, embedding_dim: int, num_heads: int, depth: int, norm_type: str) -> None:
        if self.particle_attention is None:
            return None

        if self.composer is None:
            raise ValueError("Particle attention requires a composer to resolve modality order!")

        spec_by_name = self.particle_attention.as_dict()

        all_quantities = list(self.particle_attention.all_quantities)
        self.pairwise_calculator = PairwiseFeaturesCalculator(quantities=all_quantities)

        # gaurd ordering agreement
        if tuple(all_quantities) != self.pairwise_calculator.active_quantities:
            raise ValueError(
                f"particle_attention quantity order {tuple(all_quantities)} does not match the "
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

        bias_mlp_depth = self.particle_attention.depth
        bias_input_affine = self.particle_attention.input_affine
        bias_norm_type = norm_type if self.particle_attention.bias_norm else None
        pair_num_layers = depth if self.particle_attention.per_layer_bias else 1

        self.pairwise_embedder = PairwiseFeaturesEmbedder(
            input_dim=self.particle_attention.feature_dim,
            hidden_dim=embedding_dim,
            num_heads=num_heads,
            num_layers=pair_num_layers,
            depth=bias_mlp_depth,
            input_affine=bias_input_affine,
            norm_type=bias_norm_type,
        )

        # MET pairwise bias
        met_cfg = self.particle_attention.met_config
        self._has_met = met_cfg is not None
        self._inject_met_enabled = met_cfg is not None and met_cfg.injection_mode is not None

        if met_cfg is not None:
            self.met_calculator = METParticleFeatureCalculator(quantities=met_cfg.quantities)
            self.met_pairwise_bias = PairwiseMETEmbedder(
                input_dim=self.met_calculator.feature_dim,
                hidden_dim=embedding_dim,
                num_heads=num_heads,
                symmetric=met_cfg.pairwise_symmetric,
                depth=bias_mlp_depth,
                input_affine=bias_input_affine,
                norm_type=bias_norm_type,
            )

            # `True` for modalities that contribute MET pairwise bias.
            n_modalities = len(self._particle_attention_specs)
            if met_cfg.modalities is None:
                met_modality_mask = torch.ones(n_modalities, dtype=torch.bool)
            else:
                allowed = set(met_cfg.modalities)
                met_modality_mask = torch.zeros(n_modalities, dtype=torch.bool)
                for i, spec in enumerate(self._particle_attention_specs):
                    if spec.object_name in allowed:
                        met_modality_mask[i] = True

            self.register_buffer("_met_modality_mask", met_modality_mask, persistent=False)

            # token-injection path (opt-in via `met_cfg.injection_mode`)
            if met_cfg.injection_mode is not None:
                inj_embed_dim = met_cfg.embedding_dim if met_cfg.embedding_dim is not None else embedding_dim
                self.met_embedder = METFeatureEmbedder(
                    input_dim=self.met_calculator.feature_dim,
                    embed_dims=(met_cfg.pairwise_dim, met_cfg.pairwise_dim),
                    output_dim=inj_embed_dim,
                )
                self.met_injector = METInjector(
                    mode=met_cfg.injection_mode,
                    embed_dim=inj_embed_dim,
                    gate_init_bias=met_cfg.gate_init_bias,
                )
                if inj_embed_dim != embedding_dim:
                    raise ValueError(
                        f"MET injection embedding_dim ({inj_embed_dim}) must match backbone "
                        f"embedding_dim ({embedding_dim}), set `met_config.embedding_dim=None` "
                        "or align them explicitly."
                    )

        ftag_cfg: FTagConfig | None = self.particle_attention.ftag_config
        self._has_ftag = ftag_cfg is not None
        self._ftag_flavor_col = None
        self._ftag_flavor_modalities = None

        if ftag_cfg is not None:
            if ftag_cfg.flavor is None:
                raise ValueError("particle_attention.ftag requires a `flavor` column (e.g. `jet_ftag_quantile`).")

            self._ftag_flavor_col = ftag_cfg.flavor
            if ftag_cfg.modalities is not None:
                self._ftag_flavor_modalities = set(ftag_cfg.modalities)

            self._ftag_needs_mass = "ftag_mass_window" in ftag_cfg.quantities
            if self._ftag_needs_mass:
                self.ftag_calculator = FTagFeatureCalculator()

            self.ftag_pairwise_bias = PairwiseFTagEmbedder(
                quantities=ftag_cfg.quantities,
                num_heads=num_heads,
                bin_weights_learnable=ftag_cfg.bin_weights_learnable,
                ftag_mass_mu=ftag_cfg.ftag_mass_mu,
                ftag_mass_sigma=ftag_cfg.ftag_mass_sigma,
                hidden_dim=embedding_dim,
                num_ftag_bins=ftag_cfg.ftag_num_bins,
                prior_weights=ftag_cfg.prior_weights,
                zero_bins=list(ftag_cfg.zero_bins) if ftag_cfg.zero_bins is not None else None,
                depth=bias_mlp_depth,
                input_affine=bias_input_affine,
                norm_type=bias_norm_type,
            )

            # `True` for modalities that contribute ftag pairwise bias
            n_modalities = len(self._particle_attention_specs)
            if self._ftag_flavor_modalities is None:
                ftag_modality_mask = torch.ones(n_modalities, dtype=torch.bool)
            else:
                ftag_modality_mask = torch.zeros(n_modalities, dtype=torch.bool)
                for i, spec in enumerate(self._particle_attention_specs):
                    if spec.object_name in self._ftag_flavor_modalities:
                        ftag_modality_mask[i] = True

            self.register_buffer("_ftag_modality_mask", ftag_modality_mask, persistent=False)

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

    def _setup_moe(self, moe_config: "MoEConfig", embedding_dim: int) -> None:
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
    def _resolve_moe_layers(layers_cfg, depth: int) -> list[int]:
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

    def _install_source_film(self, cfg: SourceFiLMConfig, embedding_dim: int) -> None:
        """Wrap selected `main_encoder.layers` blocks in `SourceFiLMBlockAdapter`."""
        encoder_layers: nn.ModuleList = cast(nn.ModuleList, self.main_encoder.layers)
        depth = len(encoder_layers)

        if cfg.layers is None:
            layer_indices: list[int] = list(range(depth))
        else:
            layer_indices = sorted({int(i) for i in cfg.layers})
            for i in layer_indices:
                if i < 0 or i >= depth:
                    raise ValueError(f"backbone.source_film layer index {i} out of range [0, {depth}).")

        for idx in layer_indices:
            block: nn.Module = encoder_layers[idx]
            if getattr(block, "is_class_attention", False):
                continue

            encoder_layers[idx] = SourceFiLMBlockAdapter(
                block=block,
                dim=embedding_dim,
                n_sources=cfg.n_sources,
                backbone=self,
            )

    def _setup_pooling(self, block_config) -> None:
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
        if self.composer is None:
            raise RuntimeError("ParticleTransformer.forward(batch) requires a composer!")

        # 0. Reset the per-forward MoE aux-loss accumulator
        self._moe_aux_buffer = None
        self._current_modality_ids = None
        self._current_source_ids = source_ids
        self._current_kin = None

        # 0a. Per-sample source-name index (used only by name-keyed MoE diagnostics),
        # sized as [B] like `source_ids` - defaults to all-zero when
        if source_ids is not None and self.source_names:
            name_idx = int(self.source_name_to_index.get(source_name or "", 0))
            self._current_source_name_indices = source_ids.new_full(source_ids.shape, name_idx)
        else:
            self._current_source_name_indices = None

        # 1. Extract raw (pre-scaling) kinematics before the composer runs
        kin = self._extract_kinematics(batch) if self.particle_attention is not None else None
        self._current_kin = kin

        # 2. Composer -> DenseTokenStream | VarlenTokenStream
        any_stream = self.composer(batch, source_name=source_name)

        # 2b. Attach per-sample source_ids so TokenConditioning can broadcast them.
        if source_ids is not None:
            any_stream.source_ids = source_ids
            any_stream.source_name_indices = self._current_source_name_indices

        # 3. Project composer output up/down to the backbone's embedding_dim
        if self._project_to_backbone:
            any_stream.tokens = self.composer_projection(any_stream.tokens)
            if any_stream.side is not None:
                any_stream.side.tokens = self.composer_projection(any_stream.side.tokens)

        # 4. Add per-token modality (+ optional source) conditioning.
        any_stream = self.token_conditioning(any_stream)

        # 4b. varlen -> dense boundary
        if isinstance(any_stream, VarlenTokenStream):
            dense_stream = self.layout_converter(any_stream)
        else:
            dense_stream = any_stream

        # 5. StreamFuser pre-backbone (e.g. prepend `event` into main)
        fusion_ctx: FusionContext | None = None
        if self.stream_fuser is not None:
            dense_stream, fusion_ctx = self.stream_fuser.pre_backbone(dense_stream)

        # 5b. Save post-conditioning, post-fusion modality_ids for modality MoE
        # and the per-(source, modality) MoE diagnostics. This must run AFTER
        # the fuser since pre_backbone prepends side groups (e.g. `event`)
        # into the main stream and grows N.
        self._current_modality_ids = dense_stream.modality_ids

        # 6. Modality dropout
        if self.modality_dropout_p > 0.0 and self.training:
            dense_stream = self._apply_modality_dropout(dense_stream)

        # 7. Optional pairwise bias + MET pairwise bias (runs in dense layout)
        bias: torch.Tensor | list[torch.Tensor] | None = None
        if kin is not None:
            met_features = self._compute_met_features(batch, kin) if self._has_met else None
            scatter_index = self._varlen_scatter_index(kin) if self.use_varlen else None
            bias = self._build_pairwise_bias(
                kin,
                dense_stream,
                met_features=met_features,
                scatter_index=scatter_index,
            )

            # 7a. MET token-injection (opt-in via `met_config.injection_mode`).
            # Runs in dense layout - varlen path injects on the dense stream
            # before the varlen kernel sees it. Must happen before
            # `_pre_main_encoder_hook` so CANDY's triplet payload is built on
            # the MET-enriched stream.
            if self._inject_met_enabled and met_features is not None:
                dense_stream = self._inject_met(dense_stream, kin, met_features, scatter_index)

        # 7b. Pre-main-encoder hook - subclasses (CANDY) override to stash
        # per-forward state on `self` for blocks installed in the encoder to
        # consume via backbone backref. Default: pass-through.
        self._pre_main_encoder_hook(kin, dense_stream)

        # 8. Main self-attention encoder
        varlen_stream: VarlenTokenStream | None = None
        skip_layout_convert = self.pooling_config.kind == "cross" and self.use_varlen
        if self.use_varlen:
            valid = dense_stream.valid
            varlen_stream = self.layout_converter(dense_stream)

            varlen_bias: torch.Tensor | list[torch.Tensor] | None
            if bias is None:
                varlen_bias = None
            elif isinstance(bias, list):
                varlen_bias_list: list[torch.Tensor] = []
                for b in bias:
                    varlen_bias_list.append(
                        self.layout_converter.dense_bias_to_varlen(b, valid, varlen_stream.max_seqlen)  # type: ignore[union-attr]
                    )
                varlen_bias = varlen_bias_list
            else:
                varlen_bias = self.layout_converter.dense_bias_to_varlen(bias, valid, varlen_stream.max_seqlen)  # type: ignore[union-attr]

            varlen_stream = self.main_encoder(varlen_stream, bias=varlen_bias)
            if not skip_layout_convert:
                dense_stream = self.layout_converter(varlen_stream)
        else:
            dense_stream = self.main_encoder(dense_stream, bias=bias)

        if varlen_stream is not None and skip_layout_convert:
            any_stream = varlen_stream
        else:
            any_stream = dense_stream

        # 9. StreamFuser post-backbone (split prepended groups, run class-attn tail)
        if self.stream_fuser is not None and self.pooling_config.kind == "class":
            any_stream = self.stream_fuser.post_backbone(any_stream, fusion_ctx)  # type: ignore[arg-type]

        # 9b. Subclass hook between StreamFuser post_backbone and the pooling tail.
        # At this point CLS lives in `any_stream.side["cls"]` (for class pooling)
        # and main particles are in `any_stream.tokens`. CANDY uses this to run its
        # class-attention rank-3 readout (CLS reads particle pairs in O(N²)) before
        # the final CLS pool.
        any_stream = self._post_main_encoder_hook(any_stream, bias=bias)

        # 10. Per-task heads: pool once, then route the pooled features
        # through each task's head (heads live in self.heads, keyed by
        # task name). Returns dict[task_name -> logits]
        if self.pooling_config.kind == "cross":
            pooled_full = self._pool_cross(any_stream)  # (B, Q, D)
            if self.pooling_config.mode == "per_task":  # `(B, n_tasks, D)` each task reads its own query slot
                per_task_logits: dict[str, torch.Tensor] = {}
                for i, (name, head) in enumerate(self.heads.items()):
                    per_task_logits[name] = head(pooled_full[:, i])

                return per_task_logits

            if self.pooling_config.mode == "multi_query":
                if self.query_combiner is None:
                    raise RuntimeError("pooling.mode='multi_query' but no query combiner was built!")
                # `(B, n_tasks * n_queries, D)` -> combine each task's
                # `n_queries`-query block into its own `(B, D)` vector
                combined = self.query_combiner.combine_blocks(pooled_full)  # (B, n_tasks, D)
                per_task_logits = {}
                for i, (name, head) in enumerate(self.heads.items()):
                    per_task_logits[name] = head(combined[:, i])

                return per_task_logits

            pooled = pooled_full[:, 0]  # shared: returns a single `(B, D)`, feeds every task's head
        else:
            # Class pooling never reads from varlen - StreamFuser post_backbone has
            # already converted back to dense. Verify and narrow the union type
            # widened by `_post_main_encoder_hook`'s signature.
            if not isinstance(any_stream, DenseTokenStream):
                raise RuntimeError(
                    f"Class pooling requires a DenseTokenStream after the post-encoder hook, "
                    f"got {type(any_stream).__name__}. The StreamFuser tail must convert varlen "
                    "back to dense before pooling."
                )
            pooled = self._pool_cls(any_stream)

        per_task_logits = {}
        for name, head in self.heads.items():
            per_task_logits[name] = head(pooled)

        return per_task_logits

    def _pool_cls(self, stream: DenseTokenStream) -> torch.Tensor:
        """Return per-event pooled features from the CLS side token."""
        if stream.side is None or "cls" not in stream.side.slices:
            raise RuntimeError("ParticleTransformer expects the composer to have a CLS side token!")

        start, stop = stream.side.slices["cls"]
        cls_tokens = stream.side.tokens[:, start:stop]  # [B, n_cls, D]

        return cls_tokens[:, 0]  # [B, D]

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
                energy = mod[spec.energy]
            elif spec.rest_mass is not None:
                energy = derive_energy_from_mass(pt, eta, spec.rest_mass)
            else:
                raise RuntimeError(f"Modality {mod_name!r} has no `energy` column and no `rest_mass` in its spec!")

            # per-particle ftag quantile scalar (-1 for modalities the ftag bias doesn't gate)
            if self._has_ftag:
                flavor_col = self._ftag_flavor_col
                if flavor_col is None:
                    raise RuntimeError("ftag is enabled but no flavor column is configured!")

                if self._ftag_flavor_modalities is None or mod_name in self._ftag_flavor_modalities:
                    flavor = mod[flavor_col].to(pt.dtype)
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
                flavors.append(flavor.masked_fill(invalid, 0.0))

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

    @torch.compiler.disable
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
                    energy = mod[spec.energy]
                elif spec.rest_mass is not None:
                    energy = derive_energy_from_mass(pt, eta, spec.rest_mass)
                else:
                    raise RuntimeError(f"Modality {name!r} has no `energy` column and no `rest_mass` in its spec!")

                if self._has_ftag:
                    flavor_col = self._ftag_flavor_col
                    if flavor_col is None:
                        raise RuntimeError("ftag is enabled but no flavor column is configured")

                    use_flavor = self._ftag_flavor_modalities is None or name in self._ftag_flavor_modalities
                    flavor = mod[flavor_col].to(pt.dtype) if use_flavor else torch.zeros_like(pt)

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
                    flavor = torch.zeros_like(pt)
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

        seq_id = torch.repeat_interleave(torch.arange(B, device=device), lens)  # [T]
        local_pos = torch.arange(T, device=device) - cu_long[:-1].repeat_interleave(lens)  # [T]

        pt_d = pt_r.new_zeros(B, N)
        eta_d = torch.zeros_like(pt_d)
        phi_d = torch.zeros_like(pt_d)
        energy_d = torch.zeros_like(pt_d)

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
            flavor_d = pt_r.new_zeros(B, N)
            flavor_d[seq_id, local_pos] = flavor_r
            flavor_d = flavor_d.masked_fill(invalid, 0.0)

        return pt_d, eta_d, phi_d, energy_d, invalid, mod_ids_d, flavor_d

    def _compute_met_features(
        self,
        batch: dict[str, dict[str, torch.Tensor]],
        kin: Kinematics,
    ) -> torch.Tensor:
        """Compute per-particle MET-relationship features."""
        met_cfg: METConfig = self.particle_attention.met_config  # type: ignore[assignment, union-attr]

        met_events = batch.get(met_cfg.event_modality, None)
        if met_events is None:
            raise RuntimeError(
                f"MET requires `batch[{met_cfg.event_modality!r}]` (configured via "
                "`particle_attention.met.event_modality`)."
            )

        if met_cfg.pt not in met_events or met_cfg.phi not in met_events:
            raise RuntimeError(
                f"MET requires {met_cfg.pt!r} and {met_cfg.phi!r} columns in "
                f"`batch[{met_cfg.event_modality!r}]`. Add them to the "
                f"`embedders.{met_cfg.event_modality}` config."
            )

        pt, phi = kin[0], kin[2]
        met_pt = met_events[met_cfg.pt]
        met_phi = met_events[met_cfg.phi]

        return self.met_calculator(pt, phi, met_pt, met_phi)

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

    def _build_pairwise_bias(
        self,
        kin: Kinematics,
        stream: DenseTokenStream,
        met_features: torch.Tensor | None = None,
        scatter_index: torch.Tensor | None = None,
    ) -> torch.Tensor | list[torch.Tensor]:
        pt, eta, phi, energy, invalid, modality_ids, flavor = kin
        pair_raw, _ = self.pairwise_calculator(pt, eta, phi, energy, invalid)

        pair_raw = self._apply_quantity_modality_gate(pair_raw, modality_ids)

        bias = self.pairwise_embedder(pair_raw)

        # shared additive per-head biases (MET + ftag), each gated to its modalities
        extra_bias: torch.Tensor | None = None
        if met_features is not None:
            extra_bias = self._apply_pair_gate(
                self.met_pairwise_bias(met_features, invalid),
                self._met_modality_mask,
                modality_ids,
            )

        if self._has_ftag:
            m = self.ftag_calculator(pt, eta, phi, energy, invalid)[0] if self._ftag_needs_mass else None
            ftag_bias = self._apply_pair_gate(
                self.ftag_pairwise_bias(flavor, m, invalid),
                self._ftag_modality_mask,
                modality_ids,
            )
            extra_bias = ftag_bias if extra_bias is None else extra_bias + ftag_bias

        if scatter_index is not None:
            idx = scatter_index
        else:
            idx = self._scatter_index

        return self._finalize_bias(bias, extra_bias, idx, stream.tokens.shape[1])

    def _apply_quantity_modality_gate(self, pair_features: torch.Tensor, modality_ids: torch.Tensor) -> torch.Tensor:
        """Zero out per-pair channels that neither token's modality enables."""
        # `_quantity_modality_mask` is a (n_modalities, C) bool buffer.
        per_token = self._quantity_modality_mask[modality_ids]  # (B, N, C)
        gate = per_token.unsqueeze(2) | per_token.unsqueeze(1)  # (B, N, N, C)
        return pair_features * gate.to(pair_features.dtype)

    def _met_per_token_gate(self, modality_ids: torch.Tensor) -> torch.Tensor:
        """Per-particle bool gate from `_met_modality_mask`.

        Returns `(B, N)` boolean tensor: `True` for tokens whose
        modality is listed under `METConfig.modalities` (or for every
        token when no restriction was given).
        """
        return self._met_modality_mask[modality_ids]

    def _apply_pair_gate(
        self, bias: torch.Tensor, modality_mask: torch.Tensor, modality_ids: torch.Tensor
    ) -> torch.Tensor:
        """OR-gate a `(B, H, N, N)` pairwise bias by per-pair modality membership.

        `modality_mask` is a `(n_modalities,)` bool buffer (e.g. `_met_modality_mask`
        or `_ftag_modality_mask`), a pair (i, j) keeps the bias if either
        token's modality is enabled.
        """
        per_token = modality_mask[modality_ids]  # (B, N)
        pair_gate = per_token.unsqueeze(2) | per_token.unsqueeze(1)  # (B, N, N)
        return bias * pair_gate.unsqueeze(1).to(bias.dtype)

    def _finalize_bias(
        self,
        bias: torch.Tensor | list[torch.Tensor],
        extra_bias: torch.Tensor | None,
        idx: torch.Tensor,
        n_total: int,
    ) -> torch.Tensor | list[torch.Tensor]:
        """Add the shared extra bias and scatter to the full stream layout.

        `extra_bias` is the pre-summed MET + ftag per-head bias (or None).
        Handles single or per-layer pairwise biases.
        """
        if isinstance(bias, list):
            out: list[torch.Tensor] = []
            for b in bias:
                out.append(self._finalize_one(b, extra_bias, idx, n_total))
            return out

        return self._finalize_one(bias, extra_bias, idx, n_total)

    def _finalize_one(
        self,
        bias: torch.Tensor,
        extra_bias: torch.Tensor | None,
        idx: torch.Tensor,
        n_total: int,
    ) -> torch.Tensor:
        if extra_bias is not None:
            bias = bias + extra_bias.to(bias.dtype)

        if bias.shape[-1] == n_total and not self._partial_participation:
            return bias

        return scatter_pairwise_bias(bias, idx, n_total, is_varlen=self.use_varlen)
