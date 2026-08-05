from abc import ABC, abstractmethod

import torch
from torch import nn

from seesawml.models.attention.config import AttentionEncoderConfig
from seesawml.models.attention.pooling import PoolingConfig
from seesawml.models.components.moe import MoEConfig
from seesawml.models.components.source_film import SourceFiLMConfig
from seesawml.models.components.stream_fuser import StreamFuser
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.config import DenseTokenStream, VarlenTokenStream
from seesawml.models.embeddings.embedders import SourceConditioningConfig, TokenConditioning
from seesawml.models.model_config import ModelConfig
from seesawml.models.tasks.base import Task


class Backbone(ABC, nn.Module):
    """Common base class for all source-config-aware backbones.

    A *backbone* takes a per-source modality dict (the model-facing form of
    `f9columnar.ak_collate_fn.AwkwardCollate`'s output) and returns per-task logits.

    1. Run a `Composer` to embed per-modality columns into a single
    token stream (dense or varlen).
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
    in `seesawml.models.model_builder` calls `cls.from_yaml(...)`,
    so the builder stays backbone-agnostic.

    Parameters
    ----------
    embedding_dim : int
        Width of the backbone's token features.
    composer : Composer or `Non
        Builds the input token stream from per-modality columns. May be
        `None` for backbones that operate on pre-tokenized inputs.
    stream_fuser : StreamFuser or None
        Optional pre/post-backbone routing of side-token groups.
    tasks : Task or list[Task]
        One or more `Task` instances. Each task carries its own
        head (built via `task.build_head(...)`) and its own loss; the
        backbone hosts the heads under [`heads`][]. Task names must be
        unique. The first entry is treated as the **primary** task and
        drives auxiliary-head sizing.
    use_varlen : bool
        Whether the backbone runs the varlen kernel path.
    source_conditioning_config : SourceConditioningConfig or None
        Controls how `source_id` is injected into the token stream
        (`"additive"` table or `"film"` scale/shift). `None` disables
        source conditioning.

    Notes
    -----
    Three source-name lookups are built once from `sources_conf`:

    `source_names` holds the unique source names in yaml declaration order. It
    defines the slot index for every name-keyed axis in the model: MoEFFN's
    `[n_source_names, n_modalities, n_experts]` diagnostic counter, per-name
    tracker labels (AUROC/CM/significance bars), and per-name composer components
    (`nn_scalers`, `PerSourceCategoricalEmbedding`, PLE bins).

    `source_name_to_index` is the inverse of `source_names`, mapping a name to its
    slot index. Forward time uses it to convert the per-batch `source_name` string
    into the per-event `source_name_indices` tensor that the MoE adapter passes to
    MoEFFN for diagnostic binning.

    `source_name_to_source_id` maps each name to its id-keyed `source_id`, the index
    used by FiLM, additive `source_table`, SourceFiLM, and the per-source loss-weight
    buffer. Multiple names may map to the same id, so those sources share id-keyed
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
        use_varlen: bool = False,
        source_conditioning_config: SourceConditioningConfig | None = None,
        moe_config: MoEConfig | None = None,
        source_film_config: SourceFiLMConfig | None = None,
        pooling_config: PoolingConfig | None = None,
    ) -> None:
        super().__init__()

        if embedding_dim is None:
            if attn_config is None:
                raise ValueError(
                    "Backbone requires either `embedding_dim` or `attn_config` to size the per-token width."
                )
            embedding_dim = attn_config.block.embedding_dim

        self.attn_config = attn_config
        self.embedding_dim = embedding_dim
        self.use_varlen = use_varlen
        self.source_conditioning_config = source_conditioning_config or SourceConditioningConfig()
        self.model_config = model_config
        self.moe_config = moe_config
        self.source_film_config = source_film_config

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

        self.token_conditioning = TokenConditioning(
            dim=embedding_dim,
            n_sources=self.source_conditioning_config.n_sources,
            mode=self.source_conditioning_config.mode,
        )

        # source-name lookups
        self.source_names: tuple[str, ...] = tuple(self.source_conditioning_config.source_names)
        self.source_name_to_index: dict[str, int] = {n: i for i, n in enumerate(self.source_names)}
        self.source_name_to_source_id: dict[str, int] = {}
        for n, sid in zip(self.source_names, self.source_conditioning_config.source_ids):
            self.source_name_to_source_id[n] = int(sid)

        # per-task heads
        self.heads = nn.ModuleDict({t.name: t.build_head(embedding_dim) for t in task_list})

        # tasks whose head additionally reads a normed masked-mean residual of the
        # post-composer embedding tokens (see the class Notes)
        self._embedding_residual_tasks: set[str] = set()
        for t in task_list:
            if getattr(t, "embedding_residual", False):
                self._embedding_residual_tasks.add(t.name)

        self._current_embedding_pool: torch.Tensor | None = None

        # pooling
        self.pooling_config: PoolingConfig = pooling_config if pooling_config is not None else PoolingConfig()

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
            raise ValueError(
                "Composer is flat-only (no main embedders); the backbone needs a `StreamFuser` "
                f"with `pre_backbone_groups=[<side modality>]` to prepend side tokens "
                f"(known side modalities: {side_names})."
            )

        prepended = set(getattr(stream_fuser, "pre_backbone_groups", []) or [])
        if not (prepended & set(side_names)):
            raise ValueError(
                "Composer is flat-only but the StreamFuser does not prepend any of the side "
                f"modalities ({side_names}) onto the main stream."
            )

    def _pre_main_encoder_hook(
        self,
        kin: tuple[torch.Tensor, ...] | None,
        dense_stream: DenseTokenStream,
    ) -> None:
        """Hook called between pairwise-bias build and the main encoder.

        Subclasses override to stash per-forward state on ``self`` so
        blocks installed inside the encoder can read it via a backbone
        backref (e.g. CANDY computes the rank-3 triplet bias + mask
        payload here and sets ``self._current_triplet_payload``, which
        every ``Rank3AttentionBlock`` then reads). Default: pass-through.

        ``kin`` is the optional kinematics tuple as produced by the
        concrete backbone (or ``None`` if it does not compute kinematics).
        Subclasses refine the annotation in their override.
        """
        return None

    def _post_main_encoder_hook(
        self,
        any_stream: DenseTokenStream | VarlenTokenStream,
        bias: torch.Tensor | list[torch.Tensor] | None = None,
    ) -> DenseTokenStream | VarlenTokenStream:
        """Hook called between main encoder output and the pooling tail.

        Subclasses override to insert post-main-encoder steps. Default:
        pass-through.

        ``bias`` is the rank-2 pairwise bias as seen by the main encoder
        (or ``None``). Subclasses that need it for sub-stream attention
        read it from here so we don't recompute.
        """
        return any_stream

    @abstractmethod
    def forward(
        self,
        batch: dict[str, dict[str, torch.Tensor]],
        source_ids: torch.Tensor | None = None,
        source_name: str | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return `per_task_logits` keyed by `task.name`."""
        pass

    @staticmethod
    def _pool_embedding_stream(stream: DenseTokenStream | VarlenTokenStream) -> torch.Tensor:
        """Masked-mean pool of the embedding tokens: shape `(B, D)`."""
        tokens = stream.tokens

        if isinstance(stream, VarlenTokenStream):
            lengths = (stream.cu_seqlens[1:] - stream.cu_seqlens[:-1]).long()
            B = lengths.shape[0]
            seg = torch.repeat_interleave(torch.arange(B, device=tokens.device), lengths)
            pool = tokens.new_zeros(B, tokens.shape[-1]).index_add_(0, seg, tokens)
            return pool / lengths.to(tokens.dtype).clamp_min(1).unsqueeze(-1)

        valid = stream.valid.to(tokens.dtype).unsqueeze(-1)
        return (tokens * valid).sum(1) / valid.sum(1).clamp_min(1.0)

    def _save_embedding_pool(self, stream: DenseTokenStream | VarlenTokenStream) -> None:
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
