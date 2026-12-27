from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from seesawml.models.attention.config import AttentionEncoderConfig
from seesawml.models.attention.pooling import PoolingConfig
from seesawml.models.components.moe import MoEConfig
from seesawml.models.components.stream_fuser import StreamFuser
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.config import VarlenTokenStream
from seesawml.models.embeddings.embedders import SourceConditioningConfig, TokenConditioning
from seesawml.models.model_config import ModelConfig
from seesawml.models.tasks.base import Task
from seesawml.training.batch import ModelInputs, SourceBatchView
from seesawml.utils.varlen_ops import real_rows, varlen_seq_index


class Backbone(ABC, nn.Module):
    """Common base class for all source-config-aware backbones.

    A backbone takes the `ModelInputs` of one source (the model-facing form of
    `f9columnar.ml.collate.AwkwardCollate`'s output) and returns per-task logits.

    1. Run a `Composer` to embed per-modality columns into a single
    packed token stream.
    2. Apply `TokenConditioning` to inject modality-type and per-source
    conditioning into the stream.
    3. Run a model-specific encoder over the stream.
    4. Pool to per-event features and project them through each task's head

    Multi-task
    ----------
    A backbone can hold many tasks at once. Each task carries its own head
    and its own loss. The user weights each loss with a per-task `lambda`
    (set via `model_conf.tasks[i].lambda`, defaults to `1.0`). The
    backbone returns `logits` as a `dict[task_name, Tensor]` so the
    training loop can route per-task tensors into per-task losses.

    Subclasses implement `forward` and decide their own encoder
    layout. The base wires up the composer, the projection from composer
    output to backbone dim, the token-conditioning module, and asks each
    supplied `Task` to build its own head.

    Subclasses with model-specific options declare a `ModelConfig`
    subclass and point `model_config_cls` at it. The generic builder
    in `seesawml.models.model_builder` calls `model_config_cls.from_yaml(...)`,
    so the builder stays specific backbone free.

    Parameters
    ----------
    embedding_dim : int or None
        Width of the backbone's token features. `None` takes it from
        `attn_config.block.embedding_dim` instead, and one of the two must
        be given.
    composer : Composer or None
        Builds the input token stream from per-modality columns. May be
        `None` for backbones that operate on pre-tokenized inputs.
    stream_fuser : StreamFuser or None
        Optional pre/post-backbone routing of side-token groups.
    tasks : Task or list[Task]
        One or more `Task` instances. Each task carries its own
        head (built via `task.build_head(...)`) and its own loss. The
        backbone hosts the heads under [`heads`][]. An empty name raises.
        Repeated names are made unique by suffixing the later ones
        (`classification`, `classification__1`, ...), which is what happens
        by default when two tasks of the same kind carry no `task_name`.
    source_conditioning_config : SourceConditioningConfig or None
        Controls how the source is injected into the token stream
        (`"additive"` table). `None` disables source conditioning.

    Notes
    -----
    Three source-name lookups are built once from `source_conditioning_config`,
    whose `source_names` / `source_ids` `seesawml.models.model_builder` fills in
    from `sources_conf`:

    `source_names` holds the unique source names in yaml declaration order. It
    defines the slot index for every name-keyed axis in the model: per-name
    tracker labels (AUROC/CM/significance bars), and per-name composer components
    (`nn_scalers`, `PerSourceCategoricalEmbedding`, PLE bins).

    `source_name_to_index` is the inverse of `source_names`, mapping a name to its
    slot index. Training and inference use it to turn the `source_name` of a batch
    into its `source_index`, which the per-source weights, the weight heads and the
    trackers read.

    `source_name_to_source_id` maps each name to its id-keyed `source_id`, the index
    used by the additive `source_table`.
    Multiple names may map to the same id, so those sources share id-keyed
    parameters. `InferenceWrapper` reads this so users can specify just `source_name`
    in the export YAML and have the (shared) id resolved automatically.
    """

    composer_projection: nn.Module
    token_conditioning: TokenConditioning
    heads: nn.ModuleDict

    # Subclasses override this with their own `ModelConfig` subclass
    model_config_cls: type[ModelConfig] | None = None

    def __init__(
        self,
        tasks: Task | list[Task],
        attn_config: AttentionEncoderConfig | None = None,
        embedding_dim: int | None = None,
        model_config: ModelConfig | None = None,
        composer: Composer | None = None,
        stream_fuser: StreamFuser | None = None,
        source_conditioning_config: SourceConditioningConfig | None = None,
        moe_config: MoEConfig | None = None,
        pooling_config: PoolingConfig | None = None,
    ) -> None:
        super().__init__()

        if embedding_dim is None:
            if attn_config is None:
                raise ValueError("Backbone requires either `embedding_dim` or `attn_config` for per-token width.")

            embedding_dim = attn_config.block.embedding_dim

        self.attn_config = attn_config
        self.embedding_dim = embedding_dim
        self.source_conditioning_config = source_conditioning_config or SourceConditioningConfig()
        self.model_config = model_config
        self.moe_config = moe_config

        self._compile_kwargs: dict[str, Any] | None = None

        task_list: list[Task] = [tasks] if isinstance(tasks, Task) else list(tasks)
        if not task_list:
            raise ValueError("Backbone requires at least one Task.")

        seen: dict[str, int] = {}
        for t in task_list:
            if not t.name:
                raise ValueError(f"Task {type(t).__name__}: must set a non-empty `name` to host a head.")

            count = seen.get(t.name, 0)
            if count > 0:
                t.name = f"{t.name}__{count}"

            seen[t.name.split("__")[0]] = count + 1

        self.tasks: list[Task] = task_list

        self.composer = composer
        self.stream_fuser = stream_fuser

        self._validate_flat_only(composer, stream_fuser)

        self._setup_composer_projection(composer, embedding_dim)

        # source-name lookups
        self.source_names: tuple[str, ...] = tuple(self.source_conditioning_config.source_names)
        self.source_name_to_index: dict[str, int] = {n: i for i, n in enumerate(self.source_names)}
        self.source_name_to_source_id: dict[str, int] = {}
        for n, sid in zip(self.source_names, self.source_conditioning_config.source_ids):
            self.source_name_to_source_id[n] = int(sid)

        self.token_conditioning = TokenConditioning(
            dim=embedding_dim,
            n_sources=self.source_conditioning_config.n_sources,
            mode=self.source_conditioning_config.mode,
            source_ids=self.source_name_to_source_id,
        )

        # per-task heads
        self.heads = nn.ModuleDict({t.name: t.build_head(embedding_dim) for t in task_list})

        # tasks whose head additionally reads a normed mean residual of the
        # post-composer embedding tokens (see `_save_embedding_pool` and `_apply_head`)
        self._embedding_residual_tasks: set[str] = set()
        for t in task_list:
            if getattr(t, "embedding_residual", False):
                self._embedding_residual_tasks.add(t.name)

        self._current_embedding_pool: torch.Tensor | None = None

        # pooling
        self.pooling_config: PoolingConfig = pooling_config if pooling_config is not None else PoolingConfig()

    @property
    def compile_kwargs(self) -> dict[str, Any] | None:
        """The arguments of `torch.compile`, `None` for a model that is not compiled."""
        return self._compile_kwargs

    def set_compile_kwargs(self, compile_kwargs: dict[str, Any]) -> None:
        """Save the arguments that `compile_backbone` compiled the model with."""
        self._compile_kwargs = compile_kwargs

    def _setup_composer_projection(self, composer: Composer | None, embedding_dim: int) -> None:
        if composer is None or composer.dim == embedding_dim:
            self._project_to_backbone = False
            self.composer_projection = nn.Identity()
            return None

        self._project_to_backbone = True
        self.composer_projection = nn.Linear(composer.dim, embedding_dim, bias=False)

    @staticmethod
    def _validate_flat_only(
        composer: Composer | None,
        stream_fuser: StreamFuser | None,
    ) -> None:
        """Refuse a flat-only composer without a StreamFuser to prepend side tokens."""
        if composer is None or not getattr(composer, "is_flat_only", False):
            return None

        side_names = list(composer.side_names)
        if not side_names:
            raise ValueError("Composer is flat-only (no main embedders) but has no side embedders.")

        if stream_fuser is None:
            raise ValueError(f"Composer is flat-only: needs a StreamFuser with pre_backbone_groups=[{side_names[0]}].")

        prepended = set(getattr(stream_fuser, "pre_backbone_groups", []) or [])
        if not (prepended & set(side_names)):
            raise ValueError(
                f"pre_backbone_groups={sorted(prepended)} prepends none of the side modalities {side_names}."
            )

    @abstractmethod
    def forward(self, batch: ModelInputs) -> dict[str, torch.Tensor]:
        """Return `per_task_logits` keyed by `task.name`."""

    def forward_sources(self, views: Sequence[SourceBatchView]) -> list[dict[str, torch.Tensor]]:
        """Compute the logits of every source of a training step.

        This runs `forward` one time for each source. A subclass can override it to run the events of all sources in
        one pass, which takes the GPU less time. The output must stay the same.

        Parameters
        ----------
        views : Sequence[SourceBatchView]
            The batch of every source. The model reads only `view.inputs`.

        Returns
        -------
        list[dict[str, torch.Tensor]]
            One dict per source, in the order of `views`. Each dict is what `forward` returns for the batch of that
            source: it maps `task.name` to the logits of the task, `(B, task.output_dim)`, with `B` the number of
            events of that source.
        """
        return [self(view.inputs) for view in views]

    @staticmethod
    def _pool_embedding_stream(stream: VarlenTokenStream) -> torch.Tensor:
        """Mean of the embedding tokens of each event: shape `(B, D)`, zero for an event without tokens."""
        real = real_rows(stream.cu_seqlens, stream.tokens.shape[0])
        tokens = stream.tokens.masked_fill(~real.unsqueeze(-1), 0.0)
        seq_id, _ = varlen_seq_index(stream.cu_seqlens, tokens.shape[0])
        # `scatter_add_`, not `index_add_`: the ONNX exporter writes `index_add_` as an overwrite
        index = seq_id.unsqueeze(-1).expand_as(tokens)
        total = tokens.new_zeros(stream.batch_size, tokens.shape[-1]).scatter_add_(0, index, tokens)
        lengths = stream.cu_seqlens[1:] - stream.cu_seqlens[:-1]
        return total / lengths.to(tokens.dtype).clamp_min(1).unsqueeze(-1)

    def _save_embedding_pool(self, stream: VarlenTokenStream) -> None:
        """Save the embedding pool for `embedding_residual` heads, a no-op when none declare it."""
        if not self._embedding_residual_tasks:
            return None

        self._current_embedding_pool = self._pool_embedding_stream(stream)
        return None

    def _apply_head(self, name: str, head: nn.Module, pooled: torch.Tensor) -> torch.Tensor:
        """Run one task's head, dispatching the embedding-pool residual when declared."""
        if name in self._embedding_residual_tasks:
            if self._current_embedding_pool is None:
                raise RuntimeError("This backbone has no embedding pool.")

            return head(pooled, self._current_embedding_pool)

        return head(pooled)
