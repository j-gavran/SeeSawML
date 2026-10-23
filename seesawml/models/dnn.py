from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import torch
from torch import nn

from seesawml.models.attention.config import AttentionEncoderConfig
from seesawml.models.attention.pooling import FieldAttentionPool, PoolingConfig
from seesawml.models.backbone import Backbone
from seesawml.models.components.ff_blocks import select_ff_block
from seesawml.models.components.moe import MoEConfig
from seesawml.models.components.stream_fuser import StreamFuser
from seesawml.models.embeddings.categorical import PerSourceCategoricalOneHot
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.embedders import EventEmbedder, FieldEmbedder, SourceConditioningConfig
from seesawml.models.model_config import ModelConfig
from seesawml.models.tasks.base import Task
from seesawml.registry import register_backbone


@dataclass
class DNNConfig(ModelConfig):
    """Per-backbone config for `DNN`.

    Parameters
    ----------
    depth : int
        Number of feed-forward blocks, at least `1`.
    ff_block_variant : str
        Activation of each block. One of `"GELU"`, `"ReLU"`, `"GeGLU"`, `"SwiGLU"`.
    ff_hidden_mult : float
        Hidden width of each block, as a multiple of `composer.dim`.
    dropout : float
        Dropout inside each block.
    norm_type : str or None
        Pre-norm of each block. One of `"LayerNorm"`, `"RMSNorm"`, `None`.
    residual : bool
        Add a skip connection around each block.
    standardize_continuous : bool
        Standardize the continuous fields with a running z-score before the embedder projects them.
        Needs `skip_embedder: true` on the embedder.
    """

    depth: int = 4
    ff_block_variant: str = "GELU"
    ff_hidden_mult: float = 1.0
    dropout: float = 0.0
    norm_type: str | None = "LayerNorm"
    residual: bool = True
    standardize_continuous: bool = False

    @classmethod
    def from_yaml(
        cls,
        backbone_cfg: Mapping[str, Any],
        embedders_cfg: Mapping[str, Any],
        attn_config: AttentionEncoderConfig | None,
    ) -> "DNNConfig":
        norm_type = backbone_cfg.get("norm_type", "LayerNorm")

        return cls(
            depth=int(backbone_cfg.get("depth", 4)),
            ff_block_variant=str(backbone_cfg.get("ff_block_variant", "GELU")),
            ff_hidden_mult=float(backbone_cfg.get("ff_hidden_mult", 1.0)),
            dropout=float(backbone_cfg.get("dropout", 0.0)),
            norm_type=None if norm_type is None else str(norm_type),
            residual=bool(backbone_cfg.get("residual", True)),
            standardize_continuous=bool(backbone_cfg.get("standardize_continuous", False)),
        )


class InputStandardizer(nn.Module):
    """Running z-score of the continuous columns of side-by-side fields.

    A `BatchNorm1d` without affine centres and scales each continuous column, so no field reaches the
    projection in its own units. The one-hot columns stay as they are.
    """

    columns: torch.Tensor

    def __init__(self, embedder: FieldEmbedder) -> None:
        super().__init__()

        columns: list[int] = []
        width = 0
        for field in embedder.fields:
            if field.kind == "continuous":
                # periodic is a sin and a cos column
                n_columns = 2 if field.transform == "periodic" else 1
                columns.extend(range(width, width + n_columns))
            else:
                # a skipped categorical field is always a one-hot
                n_columns = cast(PerSourceCategoricalOneHot, embedder.encoders[field.name]).n_slots

            width += n_columns

        self.register_buffer("columns", torch.tensor(columns), persistent=False)

        # no affine, the projection that follows learns the gain and the bias
        self.norm = nn.BatchNorm1d(len(columns), affine=False, momentum=0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return `(B, width)` with the continuous columns standardized."""
        return x.index_copy(1, self.columns, self.norm(x[:, self.columns]))


@register_backbone
class DNN(Backbone):
    """Feed-forward backbone for flat features.

    The model reads the fields of one `event` embedder as one vector for each event. It makes no
    token stream, so it has no attention between objects, no token pooling and no source conditioning.

    1. The per-source scalers of the composer scale the fields.
    2. The event embedder transforms each field, for example with `log` or `periodic`.
    3. The event embedder encodes the fields into one `(B, dim)` vector:
        - `skip_embedder: false` gives each field its own encoder and combines the encoded fields, with a
          sum, the `field_fuser`, or the `field_attention_pool` of the composer.
        - `skip_embedder: true` puts the transformed values side by side. With `standardize_continuous`, a
          `BatchNorm1d` standardizes the continuous columns. Then one linear layer projects all the columns.
    4. `depth` feed-forward blocks from `select_ff_block`, each `Norm -> Linear -> activation -> Linear`.
       With `residual`, a skip connection adds the input of each block to its output.
    5. Each task head reads the `(B, dim)` output.
    """

    model_config_cls = DNNConfig

    def __init__(
        self,
        tasks: Task | list[Task],
        model_config: ModelConfig,
        attn_config: AttentionEncoderConfig | None = None,
        composer: Composer | None = None,
        stream_fuser: StreamFuser | None = None,
        use_varlen: bool = False,
        source_conditioning_config: SourceConditioningConfig | None = None,
        moe_config: MoEConfig | None = None,
        pooling_config: PoolingConfig | None = None,
    ) -> None:
        if not isinstance(model_config, DNNConfig):
            raise TypeError(f"DNN expected a DNNConfig, got {type(model_config).__name__}.")

        if composer is None:
            raise ValueError("DNN embeds its fields with the composer. Declare an `embedders:` block.")

        names = list(composer.embedders.keys())
        if len(names) != 1:
            raise ValueError(f"DNN reads one event embedder, but `embedders` declares {names}. Keep only one.")

        modality = names[0]
        embedder = composer.embedders[modality]
        if not isinstance(embedder, EventEmbedder):
            raise ValueError(f"embedders.{modality} is a {type(embedder).__name__}. DNN reads flat fields only.")

        if embedder.n_tokens != 1:
            raise ValueError(f"embedders.{modality}.n_tokens is {embedder.n_tokens}.")

        # `build_backbone` passes every option, a flat model uses only the tasks and the source names
        super().__init__(
            tasks=tasks,
            embedding_dim=composer.dim,
            model_config=model_config,
            source_conditioning_config=source_conditioning_config,
        )

        # no token stream to condition
        del self.token_conditioning

        self.modality = modality
        self.nn_scalers = composer.nn_scalers
        self.embedder = embedder.field_embed

        # the composer routes an embedder with two or more fields through its attention pool, if it has one
        self.field_pool: FieldAttentionPool | None = None
        if modality in Composer.pool_routed({modality: embedder}, composer.field_attention_pool):
            self.field_pool = composer.field_attention_pool

        if model_config.standardize_continuous:
            projection = self.embedder.cat_proj
            if not self.embedder.skip_embedder or projection is None:
                raise ValueError(
                    "backbone.standardize_continuous needs the fields side by side. "
                    f"Set embedders.{modality}.skip_embedder: true."
                )

            # standardize the side-by-side columns before the embedder projects them to `dim`
            self.embedder.cat_proj = nn.Sequential(InputStandardizer(self.embedder), projection)

        self.body = select_ff_block(
            model_config.ff_block_variant,
            composer.dim,
            mult=model_config.ff_hidden_mult,
            dropout=model_config.dropout,
            norm_type=model_config.norm_type,
            depth=model_config.depth,
            residual=model_config.residual,
        )

    def forward(
        self,
        batch: dict[str, dict[str, torch.Tensor]],
        source_ids: torch.Tensor | None = None,
        source_name: str | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return `per_task_logits` keyed by `task.name`."""
        if self.nn_scalers is not None:
            if source_name is None:
                raise RuntimeError("DNN was built with per-source nn_scalers, pass `source_name=...` to forward().")

            if source_name not in self.nn_scalers:
                raise RuntimeError(f"No nn_scaler for source_name={source_name!r}.")

            batch = self.nn_scalers[source_name](batch)

        fields = batch[self.modality]

        if self.field_pool is None:
            x = self.embedder.encode(fields, source_name=source_name)
        else:
            x = self.field_pool(self.embedder.encode_stacked(fields, source_name=source_name), self.modality)

        x = self.body(x)

        per_task_logits: dict[str, torch.Tensor] = {}
        for name, head in self.heads.items():
            per_task_logits[name] = self._apply_head(name, head, x)

        return per_task_logits
