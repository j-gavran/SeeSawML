from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from omegaconf import OmegaConf

from seesawml.models.attention.config import AttentionEncoderConfig
from seesawml.models.attention.particle_attention.config import ParticleTransformerConfig, build_particle_attention
from seesawml.models.attention.particle_attention.particle_transformer import EncoderInputs, ParticleTransformer
from seesawml.models.attention.pooling import PoolingConfig
from seesawml.models.autoregressive.embedder import TokenEmbedder
from seesawml.models.autoregressive.generation.features import TokenSpec, combined_layouts
from seesawml.models.autoregressive.generation.tokenizer import Codebook, EventTokenizer
from seesawml.models.components.moe import MoEConfig
from seesawml.models.components.stream_fuser import FusionContext, StreamFuser
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.embedders import SourceConditioningConfig
from seesawml.models.model_config import ModelConfig
from seesawml.registry import register_backbone
from seesawml.training.batch import ModelInputs

if TYPE_CHECKING:
    from seesawml.models.tasks.base import Task


@dataclass(kw_only=True)
class ARTConfig(ParticleTransformerConfig):
    """The `backbone` keys of `ART`. `add_codebook` writes `codebook` and `n_processes`."""

    tokens: TokenSpec
    codebook: Codebook
    n_processes: int
    object_blocks: int = 0

    @classmethod
    def from_yaml(
        cls,
        backbone_cfg: Mapping[str, Any],
        embedders_cfg: Mapping[str, Any],
        attn_config: AttentionEncoderConfig,
    ) -> ARTConfig:
        """Parse a `model_conf.backbone` block. The `tokens` block takes the place of the embedders."""
        cfg: Any = OmegaConf.to_container(backbone_cfg, resolve=True)
        if cfg.get("codebook", None) is None:
            raise ValueError("ART needs `backbone.codebook`, which `add_codebook` writes.")

        tokens = TokenSpec.from_config(cfg["tokens"])
        return cls(
            tokens=tokens,
            codebook=Codebook.from_dict(cfg["codebook"]),
            n_processes=int(cfg["n_processes"]),
            object_blocks=int(cfg.get("object_blocks", 0)),
            particle_attention=build_particle_attention(cfg, {name: {} for name in tokens.modalities}),
        )


@register_backbone
class ART(ParticleTransformer):
    """A `ParticleTransformer` that reads the events as tokens of a codebook.

    Only the embedding differs: `EventTokenizer` turns every object into tokens, and `TokenEmbedder` embeds them in
    place of the composer. The pair bias, the encoder, the pooling and the heads are those of `ParticleTransformer`.
    """

    composer: TokenEmbedder
    model_config_cls = ARTConfig  # type: ignore[assignment]

    def __init__(
        self,
        attn_config: AttentionEncoderConfig,
        tasks: Task | list[Task],
        model_config: ModelConfig,
        composer: Composer | None = None,
        stream_fuser: StreamFuser | None = None,
        source_conditioning_config: SourceConditioningConfig | None = None,
        moe_config: MoEConfig | None = None,
        pooling_config: PoolingConfig | None = None,
    ) -> None:
        if not isinstance(model_config, ARTConfig):
            raise TypeError(f"Expected an ARTConfig, got {type(model_config).__name__}.")
        if composer is not None:
            raise ValueError("ART embeds its own tokens: `embedders` and `composer` must be null.")
        if stream_fuser is not None and stream_fuser.pre_backbone_groups:
            raise ValueError("ART has no side tokens to prepend: `stream_fuser.pre_backbone_groups` must be empty.")

        pooling_config = pooling_config or PoolingConfig()
        embedder = TokenEmbedder(
            EventTokenizer(model_config.tokens, model_config.codebook, model_config.n_processes),
            attn_config.block.embedding_dim,
            add_cls=pooling_config.kind == "class",
            object_blocks=model_config.object_blocks,
            dropout=attn_config.block.ff_dropout,
        )
        super().__init__(
            attn_config=attn_config,
            tasks=tasks,
            model_config=model_config,
            composer=embedder,
            stream_fuser=stream_fuser,
            source_conditioning_config=source_conditioning_config,
            moe_config=moe_config,
            pooling_config=pooling_config,
        )
        if self.hidden_objects is not None:
            raise ValueError("ART does not support the hidden_objects task.")

    def _encoder_inputs(self, batches: Sequence[ModelInputs]) -> EncoderInputs:
        """Embed the events of all `batches` at once, and give every object the pair bias of its particle."""
        stream, numbers = self.composer(batches)

        sources: torch.Tensor | None = None
        if self.token_conditioning.source_table is not None:
            ids: list[torch.Tensor] = []
            for batch, order in zip(batches, combined_layouts(batches), strict=True):
                source_id = self.source_name_to_source_id[str(batch.source_name)]
                ids.append(torch.full_like(order.cu_seqlens[1:], source_id))

            sources = torch.cat(ids)  # (B,)

        stream = self.token_conditioning(stream, sources)
        return self._with_pair_bias(batches, stream, numbers, FusionContext())
