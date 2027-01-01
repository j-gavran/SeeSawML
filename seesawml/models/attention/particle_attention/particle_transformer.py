from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple, cast

import torch
import torch.nn.functional as F

from seesawml.models.attention.attend import PairBias, VarlenAttend
from seesawml.models.attention.blocks import VarlenAttentionBlock, VarlenAttentionEncoder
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
    derive_energy_from_mass,
    enumerate_pairs,
)
from seesawml.models.attention.pooling import MultiQueryCombiner, PoolingConfig, VarlenAttentionPooling
from seesawml.models.backbone import Backbone
from seesawml.models.components.moe import ModalityMoEFFN, ModalityMoEFFNAdapter, MoEConfig
from seesawml.models.components.stream_fuser import FusionContext, StreamFuser
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.config import VarlenTokenStream
from seesawml.models.embeddings.embedders import FieldEmbedder, SourceConditioningConfig
from seesawml.models.model_config import ModelConfig
from seesawml.models.tasks.hidden_objects import HiddenObjects, HiddenObjectsTask
from seesawml.registry import register_backbone
from seesawml.training.batch import CombinedLayout, ModelInputs, SourceBatchView
from seesawml.utils.logging import logger
from seesawml.utils.varlen_ops import join_streams, pad_sequences, varlen_seq_index

if TYPE_CHECKING:
    from seesawml.models.tasks.base import Task


class Kinematics(NamedTuple):
    """The particles of each event in a `(B, N)` layout, in the order of the packed stream."""

    pt: torch.Tensor
    eta: torch.Tensor
    phi: torch.Tensor
    energy: torch.Tensor
    invalid: torch.Tensor  # (B, N) bool
    modality_ids: torch.Tensor  # (B, N) long, the row of `_quantity_modality_mask`
    flavor: torch.Tensor | None  # the ftag quantile of a valid token or -1 untagged, `None` without an ftag block
    lens: torch.Tensor  # (B,) long, the tokens of each event
    pairs: tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # (P,) each, the pairs of those tokens (`enumerate_pairs`)
    guessed: torch.Tensor | None = None  # (B, N, F) the `columns` of `HiddenObjects`, NaN where they do not exist


class EncoderInputs(NamedTuple):
    """What the main encoder reads. `bias` and `kin` are `None` without `particle_attention`."""

    stream: VarlenTokenStream
    bias: PairBias | list[PairBias] | None  # one for all layers, or one per layer
    kin: Kinematics | None
    fusion_ctx: FusionContext


@register_backbone
class ParticleTransformer(Backbone):
    composer: Composer
    _quantity_modality_mask: torch.Tensor

    # model builder hook
    model_config_cls = ParticleTransformerConfig

    def __init__(
        self,
        attn_config: AttentionEncoderConfig,
        tasks: Task | list[Task],
        model_config: ModelConfig,
        composer: Composer,
        stream_fuser: StreamFuser | None = None,
        source_conditioning_config: SourceConditioningConfig | None = None,
        moe_config: MoEConfig | None = None,
        pooling_config: PoolingConfig | None = None,
    ) -> None:
        block_config = attn_config.block
        embedding_dim = block_config.embedding_dim

        if not isinstance(model_config, ParticleTransformerConfig):
            raise TypeError(f"Expected a ParticleTransformerConfig, got {type(model_config).__name__}.")

        # this task has a pass of its own, so it gets no pooled features and no head
        task_list = tasks if isinstance(tasks, list) else [tasks]
        hidden_tasks = [task for task in task_list if isinstance(task, HiddenObjectsTask)]

        super().__init__(
            attn_config=attn_config,
            tasks=[task for task in task_list if not isinstance(task, HiddenObjectsTask)],
            model_config=model_config,
            composer=composer,
            stream_fuser=stream_fuser,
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
            logger.warning("It is recommended to use float64 for kinematics in particle attention!")

        # factor taking the MET pt column into the unit of the particle momenta (`met_unit`)
        self._met_scale = self.particle_attention.met_scale if self.particle_attention is not None else 1.0

        self._setup_particle_attention(
            embedding_dim=embedding_dim,
            num_heads=block_config.heads,
            depth=attn_config.depth,
        )

        # main self-attention encoder
        self.main_encoder = VarlenAttentionEncoder(
            embedding_dim=embedding_dim,
            depth=attn_config.depth,
            heads=block_config.heads,
            dim_head=block_config.dim_head,
            mlp_dim=block_config.mlp_dim,
            attn_dropout=block_config.attn_dropout,
            ff_dropout=block_config.ff_dropout,
            ff_block_variant=block_config.ff_block_variant,
            first_attn_no_residual=attn_config.first_attn_no_residual,
            norm_type=block_config.norm_type,
            qk_norm_type=block_config.qk_norm_type,
            gated=block_config.gated,
            drop_path_rates=attn_config.drop_path_rates,
            layer_scale_init=attn_config.layer_scale_init,
            varlen_backend=block_config.varlen_backend,
            gradient_checkpointing=attn_config.gradient_checkpointing,
        )

        self.pool: VarlenAttentionPooling | None = None
        self.query_combiner: MultiQueryCombiner | None = None
        self._setup_pooling(block_config)

        # the modality ids of the stream that the encoder runs on, which the per-modality FFNs read
        self._current_modality_ids: torch.Tensor | None = None
        if moe_config is not None:
            self._setup_moe(moe_config, embedding_dim)

        self.hidden_objects: HiddenObjects | None = None
        if hidden_tasks:
            if self.particle_attention is None or len(hidden_tasks) > 1:
                raise ValueError("The backbone takes one hidden_objects task, and only with `particle_attention`.")

            self.hidden_objects = HiddenObjects(
                hidden_tasks[0],
                self.particle_attention,
                self._particle_attention_specs,
                dim=embedding_dim,
                heads=block_config.heads,
                depth=attn_config.depth,
            )

            features: set[str] = set()
            for spec in self._particle_attention_specs:
                for module in self.composer.embedders[spec.object_name].modules():
                    if isinstance(module, FieldEmbedder):
                        features.update(field.name for field in module.fields)

            unknown = sorted(set(self.hidden_objects.columns) - features)
            if unknown:
                raise ValueError(f"hidden_objects.bins: {unknown} are no input features of the objects.")

    def _setup_particle_attention(self, embedding_dim: int, num_heads: int, depth: int) -> None:
        if self.particle_attention is None:
            return None

        self._spec_by_name = self.particle_attention.as_dict()

        met_cfg = self.particle_attention.met_config
        ftag_cfg = self.particle_attention.ftag_config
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
        for name in self._spec_by_name:
            if name not in ordered_mains:
                unknown_specs.append(name)

        if unknown_specs:
            raise ValueError(
                f"particle_attention.modalities references {unknown_specs} but those are not "
                f"composer main modalities. Composer mains: {ordered_mains}."
            )

        self._particle_attention_specs: list[ParticleFeatureSpec] = []
        for name in ordered_mains:
            if name in self._spec_by_name:
                self._particle_attention_specs.append(self._spec_by_name[name])

        # map each participating modality to a contiguous index (0, 1, ...)
        self._modality_index: dict[str, int] = {}
        for i, spec in enumerate(self._particle_attention_specs):
            self._modality_index[spec.object_name] = i

        # `_quantity_modality_mask[m, c]` is True when modality `m` enables quantity `c`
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
        pair_num_layers = depth if emb_cfg.per_layer_bias else 1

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
        )

        # MET token-injection path (opt-in via `particle_attention.met_injection`)
        inj_cfg = self.particle_attention.met_injection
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

    def _setup_moe(self, moe_config: MoEConfig, embedding_dim: int) -> None:
        """Replace the FFN of the encoder layers in `moe_config.layers` by one FFN per modality."""
        depth = len(self.main_encoder.layers)
        modality_ids = moe_config.modality_ids
        if modality_ids is None:
            modality_ids = list(self.composer.modality_registry.values())

        for idx in moe_config.layers:
            if idx < 0 or idx >= depth:
                raise ValueError(f"backbone.moe layer index {idx} out of range [0, {depth}).")

            moe = ModalityMoEFFN(
                dim=embedding_dim,
                modality_ids=modality_ids,
                expert_hidden_dim=moe_config.expert_hidden_dim,
                norm_type=self.attn_config.block.norm_type,  # type: ignore[union-attr]
                dropout=moe_config.dropout,
            )
            layer = cast(VarlenAttentionBlock, self.main_encoder.layers[idx])
            layer.ff = ModalityMoEFFNAdapter(moe, self)
            if moe_config.disable_drop_path:
                layer.drop_path_attn, layer.drop_path_ff = None, None

            if moe_config.disable_layer_dropout:
                cast(VarlenAttend, layer.attn.attend).dropout_p = 0.0

    def _setup_pooling(self, block_config: AttentionBlockConfig) -> None:
        """Build the pre-logits pooling module."""
        if self.pooling_config.kind == "class":
            group = self.pooling_config.group
            fuser = self.stream_fuser
            if fuser is None or group not in [*fuser.pre_backbone_groups, *fuser.class_attn_groups]:
                raise ValueError(
                    f"pooling.kind='class' needs {group!r} in `stream_fuser.pre_backbone_groups` or "
                    "`stream_fuser.class_attn_groups`, else its tokens never see the particles."
                )

            return None

        if self.composer.cls is not None:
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

        self.pool = VarlenAttentionPooling(
            dim=block_config.embedding_dim,
            heads=block_config.heads,
            dim_head=block_config.dim_head,
            num_queries=num_queries,
            dropout=0.0,
            pre_norm=True,
            norm_type=block_config.norm_type,
            qk_norm_type=block_config.qk_norm_type,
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

    def forward(self, batch: ModelInputs) -> dict[str, torch.Tensor]:
        return self._forward([batch])

    def forward_sources(self, views: Sequence[SourceBatchView]) -> list[dict[str, torch.Tensor]]:
        """Return what `forward` gives for the batch of every source, from one pass over all their events."""
        # the pass knows nothing about the `forward` of a subclass
        if type(self).forward is not ParticleTransformer.forward:
            return super().forward_sources(views)

        # side tokens fit together only when every source has the same side modalities
        for name in self.composer.side_names:
            present = [name in view.inputs.modalities for view in views]
            if any(present) and not all(present):
                return super().forward_sources(views)

        task_logits = self._forward([view.inputs for view in views])  # run the model once

        # split the logits of every task back into those of each source
        n_events = [view.y.shape[0] for view in views]
        source_logits: list[dict[str, torch.Tensor]] = [{} for _ in views]
        for task_name, logits in task_logits.items():
            for i, part in enumerate(logits.split(n_events)):
                source_logits[i][task_name] = part

        return source_logits

    def _forward(self, batches: Sequence[ModelInputs]) -> dict[str, torch.Tensor]:
        """Run the model on the events of all `batches`, one batch after the other."""
        inputs = self._encoder_inputs(batches)
        stream = self._encode(inputs)

        # 8. Pool once: one `(B, D)` slot every task reads, or one slot per task
        if self.pooling_config.kind == "class":
            pooled = self._pool_cls(stream).unsqueeze(1)  # (B, 1, D)
        else:
            pooled = self._pool_cross(stream)  # (B, Q, D)
            if self.pooling_config.mode == "multi_query":
                if self.query_combiner is None:
                    raise RuntimeError("pooling.mode='multi_query' but no query combiner was built!")

                # each task's block of `n_queries` queries combined into its own `(B, D)` vector
                pooled = self.query_combiner.combine_blocks(pooled)  # (B, n_tasks, D)

        per_task_logits: dict[str, torch.Tensor] = {}
        for i, (name, head) in enumerate(self.heads.items()):
            slot = 0 if self.pooling_config.mode == "shared" else i
            per_task_logits[name] = self._apply_head(name, head, pooled[:, slot])

        # 9. In training, run the encoder again with some objects hidden, and guess them from the others
        kin, bias = inputs.kin, inputs.bias
        if self.training and self.hidden_objects is not None and kin is not None and bias is not None:
            n_pre = inputs.fusion_ctx.n_pre
            types = self.token_conditioning.modality_table(inputs.stream.modality_ids)  # (T, D)
            hidden, stream, bias = self.hidden_objects.hide(inputs.stream, bias, types, kin, n_pre)
            stream = self.main_encoder(stream, bias=bias)
            per_task_logits[self.hidden_objects.name] = self.hidden_objects(stream, hidden, kin, n_pre)

        return per_task_logits

    def _embed(self, batch: ModelInputs) -> VarlenTokenStream:
        """Embed the batch of one source, whose scalers, bins and conditioning differ from those of other sources."""
        # 1. Composer -> VarlenTokenStream, which checks the combined layout of the batch
        stream = self.composer(batch)

        # 2. Project composer output up/down to the backbone's embedding_dim
        if self._project_to_backbone:
            stream.tokens = self.composer_projection(stream.tokens)
            if stream.side is not None:
                stream.side.tokens = self.composer_projection(stream.side.tokens)

        # 3. Add per-token modality (+ optional source) conditioning
        return self.token_conditioning(stream, batch.source_name)

    def encode(self, batch: ModelInputs) -> VarlenTokenStream:
        """Run the model up to the pooling: the token stream out of the main encoder and its hooks.

        `forward` pools this stream and applies the task heads.
        """
        return self._encode(self._encoder_inputs([batch]))

    def _encoder_inputs(self, batches: Sequence[ModelInputs]) -> EncoderInputs:
        """Prepare the events of all `batches`, one batch after the other, for the main encoder."""
        stream = join_streams([self._embed(batch) for batch in batches])

        # 4. StreamFuser pre-backbone: prepend side groups (e.g. `event`) to the main tokens
        fusion_ctx = FusionContext()
        if self.stream_fuser is not None:
            stream, fusion_ctx = self.stream_fuser.pre_backbone(stream)

        # the particles of an event follow its `n_pre` prepended tokens
        _, position = varlen_seq_index(stream.cu_seqlens, stream.tokens.shape[0])
        return self._with_pair_bias(batches, stream, position - fusion_ctx.n_pre, fusion_ctx)

    def _with_pair_bias(
        self,
        batches: Sequence[ModelInputs],
        stream: VarlenTokenStream,
        slots: torch.Tensor,
        fusion_ctx: FusionContext,
    ) -> EncoderInputs:
        """Return the inputs of the main encoder for a `stream` with the events of all `batches`.

        `slots`, `(T,)` long, says which particle of its event every token is, in the order of `Kinematics`. It is
        negative for a token that is none.
        """
        # 4b. Modality ids for the per-modality FFNs, taken after the fuser has grown the token count
        self._current_modality_ids = stream.modality_ids

        # 4c. Save the masked-mean embedding pool for heads
        self._save_embedding_pool(stream)

        # 5. Optional pairwise bias from the kinematic, MET and ftag pair channels
        bias: PairBias | list[PairBias] | None = None
        kin: Kinematics | None = None
        if self.particle_attention is not None:
            kin = self._extract_kinematics(batches)

            met_features = None
            met_cfg = self.particle_attention.met_config
            if met_cfg is not None:
                met_features = self._compute_met_features(batches, kin, met_cfg, self.met_calculator)

            bias = self._build_pairwise_bias(kin, met_features, slots)

            # 5a. MET token-injection (opt-in via `particle_attention.met_injection`)
            inj_cfg = self.particle_attention.met_injection
            if inj_cfg is not None:
                inj_features = self._compute_met_features(batches, kin, inj_cfg, self.met_injection_calculator)
                stream = self._inject_met(stream, kin, inj_features, slots)

        return EncoderInputs(stream, bias, kin, fusion_ctx)

    def _encode(self, inputs: EncoderInputs) -> VarlenTokenStream:
        """Run the main encoder and the hooks after it."""
        # 6. Main self-attention encoder with the pairwise bias
        stream = self.main_encoder(inputs.stream, bias=inputs.bias)

        # 7. StreamFuser post-backbone (split prepended groups, run class-attn tail)
        if self.stream_fuser is not None and self.pooling_config.kind == "class":
            stream = self.stream_fuser.post_backbone(stream, inputs.fusion_ctx)

        return stream

    def _pool_cls(self, stream: VarlenTokenStream) -> torch.Tensor:
        """Return per-event pooled features from the `pooling.group` side tokens, averaged over the group."""
        group = self.pooling_config.group
        if stream.side is None or group not in stream.side.slices:
            have = sorted(stream.side.slices) if stream.side is not None else []
            raise RuntimeError(f"pooling.group={group!r} is not a side-token group. Have {have}.")

        start, stop = stream.side.slices[group]
        return stream.side.tokens[:, start:stop].mean(dim=1)  # [B, D]

    def _pool_cross(self, stream: VarlenTokenStream) -> torch.Tensor:
        """Return the full `(B, num_queries, D)` cross-attention output."""
        if self.pool is None:
            raise RuntimeError("pooling.kind='cross' but no attention-pool module was built!")

        return self.pool(stream)  # [B, num_queries, D]

    def _extract_kinematics(self, batches: Sequence[ModelInputs]) -> Kinematics:
        """Return the kinematics of all `batches` in one `(B, N)` layout, in the order of the packed stream."""
        orders: list[CombinedLayout] = []
        for batch in batches:
            if batch.combined is None:
                raise RuntimeError("The pair features need the combined layout of the batch!")

            orders.append(batch.combined)

        # one width for all batches, padding each to its own first would take many more operations
        n_max = max(order.max_seqlen for order in orders)

        layouts: list[torch.Tensor] = []
        source_lens: list[torch.Tensor] = []
        for batch, order in zip(batches, orders, strict=True):
            packed = self._kinematic_columns(batch)[order.perm]  # (T_i, C)
            padded, _ = pad_sequences(packed, order.cu_seqlens, n_max)  # (B_i, N, C)
            layouts.append(padded)

            starts = order.cu_seqlens.long()
            source_lens.append(starts[1:] - starts[:-1])

        layout = torch.cat(layouts)  # (B, N, C)
        # an object with NaN or Inf is left out like one without kinematics, or its whole event becomes NaN
        layout = layout.masked_fill(~torch.isfinite(layout[..., :4]).all(dim=-1, keepdim=True), 0.0)

        lens = torch.cat(source_lens)  # (B,)
        n_own = 7 if self._has_ftag else 6

        return Kinematics(
            pt=layout[..., 0],
            eta=layout[..., 1],
            phi=layout[..., 2],
            energy=layout[..., 3],
            invalid=layout[..., 4] == 0,
            modality_ids=layout[..., 5].long(),
            flavor=layout[..., 6] if self._has_ftag else None,
            lens=lens,
            pairs=enumerate_pairs(lens, sum(order.num_pairs for order in orders)),
            guessed=layout[..., n_own:] if layout.shape[-1] > n_own else None,
        )

    def _kinematic_columns(self, batch: ModelInputs) -> torch.Tensor:
        """Return the columns of `Kinematics` for the particles of one batch, `(T, C)`, one modality after the other."""
        dtype = self._kinematics_dtype
        guessed = self.hidden_objects.columns if self.training and self.hidden_objects is not None else []
        n_columns = (7 if self._has_ftag else 6) + len(guessed)

        rows: list[torch.Tensor] = []
        for name, modality in batch.modalities.items():
            if modality.cu_seqlens is None:
                continue

            mod = modality.columns
            spec = self._spec_by_name.get(name)
            if spec is None:
                column = list(mod.values())[0]
                rows.append(column.new_zeros(column.shape[0], n_columns, dtype=dtype))
                continue

            pt = mod[spec.pt]
            eta = mod[spec.eta]
            if spec.energy is not None:
                energy = mod[spec.energy].to(dtype)
            elif spec.rest_mass is not None:
                energy = derive_energy_from_mass(pt.to(dtype), eta.to(dtype), spec.rest_mass)
            else:
                raise RuntimeError(f"Modality {name!r} has no `energy` column and no `rest_mass` in its spec!")

            index = torch.full_like(pt, self._modality_index[name])
            columns = [pt, eta, mod[spec.phi], energy, torch.ones_like(pt), index]
            if self._has_ftag:
                # -1 "untagged" for modalities without an ftag block
                columns.append(mod[spec.ftag.flavor] if spec.ftag is not None else torch.full_like(pt, -1.0))

            columns += [mod[column] if column in mod else torch.full_like(pt, torch.nan) for column in guessed]
            rows.append(torch.stack([column.to(dtype) for column in columns], dim=-1))  # (T_m, C)

        return torch.cat(rows)  # (T, C)

    def _compute_met_features(
        self,
        batches: Sequence[ModelInputs],
        kin: Kinematics,
        met_cfg: METConfig | METInjectionConfig,
        calculator: METParticleFeatureCalculator,
    ) -> torch.Tensor:
        """Compute the MET features of every particle, `(B, N, C)`, where `kin` has the events of all `batches`."""
        met_pts: list[torch.Tensor] = []
        met_phis: list[torch.Tensor] = []

        for batch in batches:
            if met_cfg.event_modality not in batch.modalities:
                raise RuntimeError(f"MET requires the modality {met_cfg.event_modality!r} in the batch.")

            met_events = batch.modalities[met_cfg.event_modality].columns
            if met_cfg.pt not in met_events or met_cfg.phi not in met_events:
                raise RuntimeError(f"MET requires {met_cfg.pt!r} and {met_cfg.phi!r} in {met_cfg.event_modality!r}.")

            met_pts.append(met_events[met_cfg.pt])
            met_phis.append(met_events[met_cfg.phi])

        met_pt = torch.cat(met_pts)  # (B,)
        if self._met_scale != 1.0:
            met_pt = met_pt * self._met_scale

        return calculator(kin.pt, kin.phi, met_pt, torch.cat(met_phis))  # (B, N, C)

    def _inject_met(
        self, stream: VarlenTokenStream, kin: Kinematics, met_features: torch.Tensor, slots: torch.Tensor
    ) -> VarlenTokenStream:
        """Add the MET embedding of each particle to its token of the packed stream."""
        met_emb = self.met_embedder(met_features)  # (B, N, D)
        met_emb = met_emb * (~kin.invalid).unsqueeze(-1).to(met_emb.dtype)

        # a zero slot in front, which the other tokens read, also in a batch without particles
        met_emb = F.pad(met_emb, (0, 0, 1, 0))  # (B, 1 + N, D)
        seq_id, _ = varlen_seq_index(stream.cu_seqlens, stream.tokens.shape[0])
        slot = (slots + 1).clamp(min=0, max=met_emb.shape[1] - 1)  # the filler counts on past N

        met_pack = met_emb[seq_id, slot].to(stream.tokens.dtype)  # (T, D)
        return replace(stream, tokens=self.met_injector(stream.tokens, met_pack))

    def _build_pairwise_bias(
        self, kin: Kinematics, met_features: torch.Tensor | None, slots: torch.Tensor
    ) -> PairBias | list[PairBias]:
        """Return the pair bias of the particles, or one per layer, for the tokens whose particles are `slots`."""
        batch_idx, row_idx, col_idx = kin.pairs

        pair_raw, pair_mask = self.pairwise_calculator(
            kin.pt,
            kin.eta,
            kin.phi,
            kin.energy,
            kin.invalid,
            batch_idx,
            row_idx,
            col_idx,
            flavor=kin.flavor,
            met_features=met_features,
        )

        n_pairs = kin.lens * (kin.lens + 1) // 2  # (B,)
        if not torch.jit.is_tracing():
            # the entries past the last pair are filler, an exported event has none
            pair_mask = pair_mask | (torch.arange(pair_mask.shape[0], device=pair_mask.device) >= n_pairs.sum())

        # zero the channels that neither modality of a pair enables
        gate: torch.Tensor | None = None
        if self._needs_quantity_gate:
            per_token = self._quantity_modality_mask[kin.modality_ids]  # (B, N, C)
            gate = per_token[batch_idx, row_idx] | per_token[batch_idx, col_idx]  # (P, C)
            pair_raw = pair_raw * gate.to(pair_raw.dtype)

        rows = self.pairwise_embedder(pair_raw, pair_mask, channel_gate=gate)
        starts = n_pairs.cumsum(0) - n_pairs

        if isinstance(rows, list):
            return [PairBias(r, starts, slots) for r in rows]

        return PairBias(rows, starts, slots)
