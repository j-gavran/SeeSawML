from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping

import torch
from torch import nn

from seesawml.models.attention.config import AttentionEncoderConfig
from seesawml.models.attention.pooling import AttentionPooling, MultiQueryCombiner, PoolingConfig
from seesawml.models.backbone import Backbone
from seesawml.registry import register_backbone
from seesawml.models.components.ff_blocks import select_ff_block
from seesawml.models.components.moe import MoEConfig
from seesawml.models.components.norms import select_norm
from seesawml.models.components.source_film import SourceFiLMConfig
from seesawml.models.components.stream_fuser import StreamFuser
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.config import DenseTokenStream, VarlenTokenStream
from seesawml.models.embeddings.embedders import SourceConditioningConfig, TokenConditioning
from seesawml.models.embeddings.layout import LayoutConverter
from seesawml.models.model_config import ModelConfig

if TYPE_CHECKING:
    from seesawml.models.tasks.base import Task


_VALID_POOLINGS: frozenset[str] = frozenset({"mean", "sum", "max", "attention"})


@dataclass
class DeepSetsConfig(ModelConfig):
    """Per-backbone config for `DeepSets`.

    Parameters
    ----------
    embedding_dim : int
        Per-token width through the phi encoder.
    encoder_layers, decoder_layers : int
        Number of layers in the per-token phi encoder / post-pool rho decoder.
        `decoder_layers=0` makes the decoder identity (heads consume pooled
        features directly).
    encoder_hidden_dim, decoder_hidden_dim : int | None
        Hidden widths of the phi encoder / rho decoder FFN layers. `None` falls
        back to the token width / encoder out width respectively.
    encoder_dropout, decoder_dropout : float
        FFN dropout inside the phi encoder / rho decoder layers.
    encoder_out_dim, decoder_out_dim : int | None
        Output widths of the phi encoder / rho decoder. `encoder_out_dim` defaults
        to `embedding_dim` and drives the pooled-vector width fed to the
        decoder. `decoder_out_dim` defaults to `encoder_out_dim` and drives
        the per-task head input.
    ff_block_variant : str
        Activation used inside phi and rho FFN blocks. One of `"SwiGLU"`, `"GeGLU"`,
        `"GELU"`, `"ReLU"`.
    norm_type : str
        Normalization used inside the phi blocks and as the final pre-pool norm.
        One of `"LayerNorm"`, `"RMSNorm"`, `"SetNorm"`.
    use_residual : bool
        If True (default), each `DeepSetsBlock` adds a residual around its FFN.
        Disable for a strict classical Deep Sets stack.
    layer_scale_init : float | None
        CaiT-style LayerScale initial value applied to each phi block's FFN
        output. `None` disables.
    set_pooling : str
        How to collapse per-token features into one per-event vector.
        - `"mean"` (default) - masked mean over valid tokens. Classical Deep Sets.
        - `"sum"` - masked sum.
        - `"max"` - masked max (invalid positions filled with `-inf`).
        - `"attention"` - `AttentionPooling`. Reads `pooling_config.mode`
          to decide between one shared query (`"shared"`), one query per
          task (`"per_task"`), or a per-task block of `n_queries` queries
          combined into one vector per task (`"multi_query"`).
    """

    embedding_dim: int = 64

    encoder_layers: int = 3
    encoder_hidden_dim: int | None = None
    encoder_dropout: float = 0.0
    encoder_out_dim: int | None = None

    decoder_layers: int = 2
    decoder_hidden_dim: int | None = None
    decoder_dropout: float = 0.0
    decoder_out_dim: int | None = None

    ff_block_variant: str = "SwiGLU"
    norm_type: str = "LayerNorm"
    use_residual: bool = True
    layer_scale_init: float | None = None

    set_pooling: str = "mean"

    @classmethod
    def from_yaml(
        cls,
        backbone_cfg: Mapping[str, Any],
        embedders_cfg: Mapping[str, Any],
        attn_config: AttentionEncoderConfig,
    ) -> "DeepSetsConfig":
        sp = str(backbone_cfg.get("set_pooling", "mean")).lower()
        if sp not in _VALID_POOLINGS:
            raise ValueError(f"DeepSets.set_pooling must be one of {sorted(_VALID_POOLINGS)}, got {sp!r}.")

        if "embedding_dim" not in backbone_cfg:
            raise ValueError("DeepSets requires `backbone.embedding_dim` (the per-token width).")

        encoder_cfg = backbone_cfg.get("encoder", None) or {}
        decoder_cfg = backbone_cfg.get("decoder", None) or {}

        return cls(
            embedding_dim=int(backbone_cfg["embedding_dim"]),
            encoder_layers=int(encoder_cfg.get("layers", 3)),
            encoder_hidden_dim=(int(encoder_cfg["hidden_dim"]) if encoder_cfg.get("hidden_dim") is not None else None),
            encoder_dropout=float(encoder_cfg.get("dropout", 0.0)),
            encoder_out_dim=(int(encoder_cfg["out_dim"]) if encoder_cfg.get("out_dim") is not None else None),
            decoder_layers=int(decoder_cfg.get("layers", 2)),
            decoder_hidden_dim=(int(decoder_cfg["hidden_dim"]) if decoder_cfg.get("hidden_dim") is not None else None),
            decoder_dropout=float(decoder_cfg.get("dropout", 0.0)),
            decoder_out_dim=(int(decoder_cfg["out_dim"]) if decoder_cfg.get("out_dim") is not None else None),
            ff_block_variant=str(backbone_cfg.get("ff_block_variant", "SwiGLU")),
            norm_type=str(backbone_cfg.get("norm_type", "LayerNorm")),
            use_residual=bool(backbone_cfg.get("use_residual", True)),
            layer_scale_init=backbone_cfg.get("layer_scale_init", None),
            set_pooling=sp,
        )


class DeepSetsBlock(nn.Module):
    """Pre-norm residual MLP block applied per token (no cross-token mixing).

    Permutation-equivariance is preserved as long as the norm operates
    per-token (LayerNorm, RMSNorm) or set-equivariantly (SetNorm).

    Implements the transformer-FFN-without-attention pattern:
    `x + gamma * FFN(Norm(x))` and optional CaiT-style LayerScale gating.
    """

    gamma: nn.Parameter | None

    def __init__(
        self,
        dim: int,
        hidden_mult: float,
        ff_block_variant: str,
        ff_dropout: float,
        norm_type: str,
        use_residual: bool = True,
        layer_scale_init: float | None = None,
    ) -> None:
        super().__init__()
        self.use_residual = use_residual

        self.ff = select_ff_block(
            ff_block_variant,
            dim=dim,
            mult=hidden_mult,
            dropout=ff_dropout,
            norm_type=norm_type,
        )

        if layer_scale_init is not None:
            self.gamma = nn.Parameter(torch.full((dim,), float(layer_scale_init)))
        else:
            self.gamma = None

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        out = self.ff(x, mask=mask)

        if self.gamma is not None:
            out = out * self.gamma

        if self.use_residual:
            out = out + x

        return out


class DeepSetsEncoder(nn.Module):
    """Per-token phi encoder: stack of `DeepSetsBlock` applied independently to each set element."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        n_layers: int = 3,
        hidden_dim: int | None = None,
        dropout: float = 0.0,
        norm_type: str = "LayerNorm",
        ff_block_variant: str = "SwiGLU",
        use_residual: bool = True,
        layer_scale_init: float | None = None,
    ) -> None:
        super().__init__()
        if n_layers < 0:
            raise ValueError(f"encoder_layers must be >= 0, got {n_layers}.")

        hidden_dim = hidden_dim if hidden_dim is not None else in_dim
        body_mult = hidden_dim / in_dim

        self.blocks = nn.ModuleList(
            [
                DeepSetsBlock(
                    dim=in_dim,
                    hidden_mult=body_mult,
                    ff_block_variant=ff_block_variant,
                    ff_dropout=dropout,
                    norm_type=norm_type,
                    use_residual=use_residual,
                    layer_scale_init=layer_scale_init,
                )
                for _ in range(n_layers)
            ]
        )

        self.proj_out: nn.Module = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, mask=mask)
        return self.proj_out(x)


class DeepSetsDecoder(nn.Module):
    """Post-pool rho MLP that maps pooled per-event features to a shared
    representation consumed by every per-task head.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        n_layers: int = 2,
        hidden_dim: int | None = None,
        dropout: float = 0.0,
        ff_block_variant: str = "SwiGLU",
    ) -> None:
        super().__init__()
        if n_layers < 0:
            raise ValueError(f"decoder_layers must be >= 0, got {n_layers}.")

        if n_layers == 0:
            self.layers: nn.Module = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim)
            return

        hidden_dim = hidden_dim if hidden_dim is not None else in_dim

        layers: list[nn.Module] = []
        cur = in_dim
        for _ in range(n_layers):
            layers.append(
                select_ff_block(
                    ff_block_variant,
                    dim=cur,
                    mult=hidden_dim / cur,
                    dropout=dropout,
                    norm_type=None,
                    dim_out=hidden_dim,
                    output_dropout=dropout > 0.0,
                )
            )
            cur = hidden_dim

        layers.append(nn.Linear(cur, out_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


@register_backbone
class DeepSets(Backbone):
    """Permutation-invariant Deep Sets backbone.

    Pipeline:

    1. `Composer` -> token stream (dense or varlen).
    2. `TokenConditioning` adds modality + optional per-source embeddings.
    3. Varlen -> dense conversion: `DeepSets` runs internally in dense layout
       so it can interoperate with `StreamFuser.pre_backbone` (prepending
       event/register side tokens) and modality dropout.
    4. Phi encoder: stack of `DeepSetsBlock` (pre-norm SwiGLU/GeGLU/GELU
       residual MLPs) applied per token. No cross-token mixing - set
       equivariance preserved.
    5. Pool to `(B, D)` (mean / sum / max with valid mask, or shared
       attention) or to `(B, n_tasks, D)` (per_task and multi_query
       attention). multi_query combines each task's `n_queries` views
       into that task's vector before the rho decoder.
    6. rho decoder MLP (the classical Deep Sets post-pool block).
    7. Per-task heads project decoder output to logits.

    **References**

    - Zaheer et al., "Deep Sets" (arXiv:1703.06114)
    - Zhang et al., "Set Norm and Equivariant Skip Connections" (arXiv:2206.11925)
    """

    model_config_cls = DeepSetsConfig

    def __init__(
        self,
        tasks: Task | list[Task],
        model_config: ModelConfig,
        attn_config: AttentionEncoderConfig | None = None,
        composer: Composer | None = None,
        stream_fuser: StreamFuser | None = None,
        use_varlen: bool = False,
        modality_dropout_p: float = 0.0,
        source_conditioning_config: SourceConditioningConfig | None = None,
        moe_config: MoEConfig | None = None,
        source_film_config: SourceFiLMConfig | None = None,
        pooling_config: PoolingConfig | None = None,
    ) -> None:
        if not isinstance(model_config, DeepSetsConfig):
            raise TypeError(f"DeepSets expected a DeepSetsConfig, got {type(model_config).__name__}.")

        ds_config: DeepSetsConfig = model_config

        token_dim = ds_config.embedding_dim
        encoder_out_dim = ds_config.encoder_out_dim if ds_config.encoder_out_dim is not None else token_dim
        decoder_out_dim = ds_config.decoder_out_dim if ds_config.decoder_out_dim is not None else encoder_out_dim

        if ds_config.set_pooling == "attention" and attn_config is None:
            raise ValueError("DeepSets(set_pooling='attention') requires an `attn_config` for AttentionPooling.")

        super().__init__(
            tasks=tasks,
            attn_config=None,
            embedding_dim=decoder_out_dim,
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

        self.token_dim = token_dim
        self.encoder_out_dim = encoder_out_dim
        self.decoder_out_dim = decoder_out_dim

        # re-do the composer projection to target the token dim (not the head dim)
        if composer is None or composer.dim == token_dim:
            self._project_to_backbone = False
            self.composer_projection = nn.Identity()
        else:
            self._project_to_backbone = True
            self.composer_projection = nn.Linear(composer.dim, token_dim, bias=False)

        self.token_conditioning = TokenConditioning(
            dim=token_dim,
            n_sources=self.source_conditioning_config.n_sources,
            mode=self.source_conditioning_config.mode,
        )

        self.set_pooling: str = ds_config.set_pooling
        self.layout_converter = LayoutConverter()

        # phi encoder (per-token MLP stack)
        self.phi = DeepSetsEncoder(
            in_dim=token_dim,
            out_dim=encoder_out_dim,
            n_layers=ds_config.encoder_layers,
            hidden_dim=ds_config.encoder_hidden_dim,
            dropout=ds_config.encoder_dropout,
            norm_type=ds_config.norm_type,
            ff_block_variant=ds_config.ff_block_variant,
            use_residual=ds_config.use_residual,
            layer_scale_init=ds_config.layer_scale_init,
        )

        self.final_norm, self.final_norm_needs_mask = select_norm(
            ds_config.norm_type, encoder_out_dim, allowed={"LayerNorm", "RMSNorm", "SetNorm"}
        )

        self.pool: AttentionPooling | None = None
        self.query_combiner: MultiQueryCombiner | None = None
        if attn_config is not None and ds_config.set_pooling == "attention":
            self._setup_attention_pool(attn_config, encoder_out_dim)

        # rho decoder (classical Deep Sets post-pool block)
        self.rho = DeepSetsDecoder(
            in_dim=encoder_out_dim,
            out_dim=decoder_out_dim,
            n_layers=ds_config.decoder_layers,
            hidden_dim=ds_config.decoder_hidden_dim,
            dropout=ds_config.decoder_dropout,
            ff_block_variant=ds_config.ff_block_variant,
        )

    def _setup_attention_pool(self, attn_config: AttentionEncoderConfig, encoder_dim: int) -> None:
        block = attn_config.block
        if self.pooling_config.mode == "per_task":
            num_queries = len(self.tasks)
        elif self.pooling_config.mode == "multi_query":
            num_queries = len(self.tasks) * self.pooling_config.n_queries
        else:
            num_queries = 1

        self.pool = AttentionPooling(
            dim=encoder_dim,
            heads=block.heads,
            dim_head=block.dim_head,
            num_queries=num_queries,
            dropout=0.0,
            pre_norm=True,
            norm_type=block.norm_type,
            qk_norm_type=block.qk_norm_type,
            talking_heads=block.talking_heads,
            sdp_backend=block.sdp_backend,
        )

        if self.pooling_config.mode == "multi_query":
            self.query_combiner = MultiQueryCombiner(
                dim=encoder_dim,
                n_queries=self.pooling_config.n_queries,
                combine=self.pooling_config.combine,
                query_dropout=self.pooling_config.query_dropout,
            )

    def forward(
        self,
        batch: dict[str, dict[str, torch.Tensor]],
        source_ids: torch.Tensor | None = None,
        source_name: str | None = None,
    ) -> dict[str, torch.Tensor]:
        if self.composer is None:
            raise RuntimeError("DeepSets.forward(batch) requires a composer!")

        # 1. Composer
        any_stream = self.composer(batch, source_name=source_name)

        # 2. Attach source ids so TokenConditioning can broadcast them
        if source_ids is not None:
            any_stream.source_ids = source_ids

        # 3. Project composer output up/down to encoder dim
        if self._project_to_backbone:
            any_stream.tokens = self.composer_projection(any_stream.tokens)
            if any_stream.side is not None:
                any_stream.side.tokens = self.composer_projection(any_stream.side.tokens)

        # 4. Token conditioning (modality + optional per-source embeddings)
        any_stream = self.token_conditioning(any_stream)

        # 5. Varlen -> dense, DeepSets runs the encoder + pool in dense layout
        if isinstance(any_stream, VarlenTokenStream):
            dense_stream = self.layout_converter(any_stream)
        else:
            dense_stream = any_stream

        # 6. StreamFuser pre_backbone (e.g. prepend `event` into main so the
        # encoder + pool see event context alongside particle tokens)
        if self.stream_fuser is not None:
            dense_stream, _ = self.stream_fuser.pre_backbone(dense_stream)

        # 7. Modality dropout
        if self.modality_dropout_p > 0.0 and self.training:
            dense_stream = self._apply_modality_dropout(dense_stream)

        # 8. phi encoder
        tokens = dense_stream.tokens
        valid = dense_stream.valid

        tokens = self.phi(tokens, mask=valid)

        # 9. Final pre-pool norm
        norm_mask = valid if self.final_norm_needs_mask else None
        tokens = self.final_norm(tokens, mask=norm_mask)

        dense_stream.tokens = tokens

        # 10. Pool
        pooled = self._pool(dense_stream)

        # 11. rho decoder. Per-task and multi_query attention pooling produce a
        # `(B, n_tasks, D)` stack (one vector per task) and rho broadcasts over
        # the task axis. Every other pooling produces a single `(B, D)` vector.
        decoded = self.rho(pooled)

        # 12. Per-task heads
        per_task_logits: dict[str, torch.Tensor] = {}

        per_task_pool = self.set_pooling == "attention" and self.pooling_config.mode in ("per_task", "multi_query")
        if per_task_pool:
            for i, (name, head) in enumerate(self.heads.items()):
                per_task_logits[name] = head(decoded[:, i])

            return per_task_logits

        for name, head in self.heads.items():
            per_task_logits[name] = head(decoded)

        return per_task_logits

    def _pool(self, stream: DenseTokenStream) -> torch.Tensor:
        if self.set_pooling == "mean":
            return self._mean_pool(stream)

        if self.set_pooling == "sum":
            return self._sum_pool(stream)

        if self.set_pooling == "max":
            return self._max_pool(stream)

        if self.set_pooling == "attention":
            if self.pool is None:
                raise RuntimeError("set_pooling='attention' but no AttentionPooling was built!")

            pooled = self.pool(stream)  # (B, num_queries, D)
            if self.pooling_config.mode == "per_task":
                return pooled

            if self.pooling_config.mode == "multi_query":
                if self.query_combiner is None:
                    raise RuntimeError("set_pooling='attention', mode='multi_query' but no query combiner was built!")

                # (B, n_tasks * n_queries, D) -> per-task block combine -> (B, n_tasks, D)
                return self.query_combiner.combine_blocks(pooled)

            return pooled[:, 0]

        raise ValueError(f"DeepSets: unknown set_pooling {self.set_pooling!r}.")

    @staticmethod
    def _mean_pool(stream: DenseTokenStream) -> torch.Tensor:
        valid = stream.valid.unsqueeze(-1).to(stream.tokens.dtype)
        s = (stream.tokens * valid).sum(dim=1)
        n = valid.sum(dim=1).clamp(min=1.0)
        return s / n

    @staticmethod
    def _sum_pool(stream: DenseTokenStream) -> torch.Tensor:
        valid = stream.valid.unsqueeze(-1).to(stream.tokens.dtype)
        return (stream.tokens * valid).sum(dim=1)

    @staticmethod
    def _max_pool(stream: DenseTokenStream) -> torch.Tensor:
        invalid = ~stream.valid
        x = stream.tokens.masked_fill(invalid.unsqueeze(-1), float("-inf"))
        out = x.amax(dim=1)
        # samples with all-invalid tokens become -inf - replace with 0
        return out.masked_fill(out == float("-inf"), 0.0)
