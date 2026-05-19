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
from seesawml.models.tasks.base import Head, Task  # noqa: F401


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
        modality_dropout_p: float = 0.0,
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
        self.modality_dropout_p = float(modality_dropout_p)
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

        # Source-name lookups built once from `sources_conf`:
        #
        # `source_names` - unique source names in yaml declaration order. Defines
        #   the slot index for every name-keyed axis in the model: MoEFFN's
        #   `[n_source_names, n_modalities, n_experts]` diagnostic counter,
        #   per-name tracker labels (AUROC/CM/significance bars), per-name composer
        #   components (`nn_scalers`, `PerSourceCategoricalEmbedding`, PLE bins).
        #
        # `source_name_to_index` - inverse of `source_names`, maps a name to its slot
        #   index. Used at forward time to convert the per-batch `source_name` string
        #   into the per-event `source_name_indices` tensor that the MoE adapter
        #   passes to MoEFFN for diagnostic binning.
        #
        # `source_name_to_source_id` - maps each name to its id-keyed `source_id`,
        #   the index used by FiLM, additive `source_table`, SourceFiLM, and the
        #   per-source loss-weight buffer. Multiple names may map to the same id
        #   (so those sources share id-keyed parameters), `InferenceWrapper` reads
        #   this so users can specify just `source_name` in the export YAML and
        #   have the (shared) id resolved automatically.
        self.source_names: tuple[str, ...] = tuple(self.source_conditioning_config.source_names)
        self.source_name_to_index: dict[str, int] = {n: i for i, n in enumerate(self.source_names)}
        self.source_name_to_source_id: dict[str, int] = {
            n: int(sid) for n, sid in zip(self.source_names, self.source_conditioning_config.source_ids)
        }

        # per-task heads
        self.heads = nn.ModuleDict({t.name: t.build_head(embedding_dim) for t in task_list})

        # pooling
        self.pooling_config: PoolingConfig = pooling_config if pooling_config is not None else PoolingConfig()

        # per-modality token ranges in the post-prepend dense stream - used by `_apply_modality_dropout`
        self._modality_token_ranges: dict[str, tuple[int, int]] = (
            self._build_modality_token_ranges() if self.composer is not None else {}
        )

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

    def _build_modality_token_ranges(self) -> dict[str, tuple[int, int]]:
        """`name -> (start, stop)` layout of every named modality in the
        post-prepend dense stream: each prepended event-kind side embedder and
        each main particle modality. CLS and registers are excluded.
        """
        if self.composer is None:
            return {}

        ranges: dict[str, tuple[int, int]] = {}
        offset = 0

        if self.stream_fuser is not None:
            for name in self.stream_fuser.pre_backbone_groups:
                if name == "cls":
                    offset += self.composer._n_cls
                    continue

                if name == "registers":
                    offset += self.composer._n_registers
                    continue

                n_side = self.composer._n_side_per_embedder.get(name, 0)
                if n_side > 0 and name in self.composer.side_names:
                    ranges[name] = (offset, offset + n_side)

                offset += n_side

        for name in self.composer.main_names:
            cap = self.composer.expected_max_tokens.get(name)
            if cap is None:
                raise RuntimeError(
                    f"modality token layout requires `composer.expected_max_tokens[{name!r}]` to be set!"
                )

            ranges[name] = (offset, offset + cap)
            offset += cap

        return ranges

    def _apply_modality_dropout(self, stream: DenseTokenStream) -> DenseTokenStream:
        """Per-event, per-modality Bernoulli dropout with inverted-keep rescaling.

        Surviving modalities are scaled by `1 / (1 - p)` so the
        train-time expected per-modality activation magnitude matches
        the eval-time magnitude (where every modality is kept). Mirrors
        standard `nn.Dropout`'s inverted-keep convention.

        The "rescue" step guarantees every event keeps at least one
        modality (otherwise an unlucky Bernoulli sample at high `p`
        would feed an empty sequence to attention).
        """
        ranges = list(self._modality_token_ranges.values())

        if not ranges:
            return stream

        B, N, _ = stream.tokens.shape
        device = stream.tokens.device
        n_mods = len(ranges)

        keep = (torch.rand(B, n_mods, device=device) > self.modality_dropout_p).to(stream.tokens.dtype)

        row_has_any = keep.sum(dim=1, keepdim=True) > 0.0
        rescue_idx = torch.randint(0, n_mods, (B,), device=device)
        rescue = torch.zeros_like(keep)
        rescue.scatter_(1, rescue_idx.unsqueeze(1), 1.0)
        keep = torch.where(row_has_any, keep, rescue)

        keep_p = float(self.modality_dropout_p)
        if keep_p > 0.0:
            keep = keep / (1.0 - keep_p)

        token_keep = stream.tokens.new_ones(B, N, 1)
        for i, (start, stop) in enumerate(ranges):
            token_keep[:, start:stop, :] = keep[:, i : i + 1].unsqueeze(-1)

        new_tokens = stream.tokens * token_keep
        new_valid = stream.valid & (token_keep.squeeze(-1) > 0)

        return DenseTokenStream(
            tokens=new_tokens,
            valid=new_valid,
            modality_ids=stream.modality_ids,
            kinematics=stream.kinematics,
            has_kin=stream.has_kin,
            side=stream.side,
            known_max_seqlen=stream.known_max_seqlen,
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


BACKBONE_REGISTRY: dict[str, type[Backbone]] = {}


def register_backbone(
    backbone_cls: type[Backbone] | None = None,
    *,
    name: str | None = None,
) -> type[Backbone]:
    """Add a `Backbone` subclass to `BACKBONE_REGISTRY`.

    Use as a class decorator (with or without an explicit name kwarg)
    or imperatively:

    ```python
    @register_backbone
    class MyBackbone(Backbone):
        ...

    @register_backbone(name="MyAlias")
    class MyBackbone(Backbone):
        ...

    register_backbone(MyBackbone)
    ```

    The registry key defaults to `backbone_cls.__name__`.
    """

    def _do_register(cls: type[Backbone]) -> type[Backbone]:
        if not isinstance(cls, type) or not issubclass(cls, Backbone):
            raise TypeError(f"register_backbone expected a Backbone subclass, got {cls!r}.")

        key = name or cls.__name__
        existing = BACKBONE_REGISTRY.get(key)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Backbone name {key!r} is already registered to {existing.__name__!r}; "
                f"refusing to overwrite with {cls.__name__!r}."
            )
        BACKBONE_REGISTRY[key] = cls
        return cls

    # bare `@register_backbone` (no parens) - `backbone_cls` is the class.
    if backbone_cls is not None:
        return _do_register(backbone_cls)

    # `@register_backbone(name=...)` - return the decorator.
    return _do_register  # type: ignore[return-value]


def register_backbones(*backbone_classes: type[Backbone]) -> None:
    """Bulk-register Backbone subclasses under their class names."""
    for cls in backbone_classes:
        register_backbone(cls)
