from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping

import torch
from omegaconf import DictConfig
from torch import nn

from seesawml.models.components.activations import get_activation
from seesawml.models.components.norms import select_norm


@dataclass(frozen=True)
class HeadConfig:
    n_layers: int = 1
    hidden_dim: int | None = None  # None -> `embedding_dim` at build time
    dropout: float = 0.0
    norm_type: str = "RMSNorm"
    act_out: str | None = None  # None (raw logits) for CE / BCE-with-logits
    init_std: float = 0.02


def build_head_config(head_cfg: DictConfig | Mapping[str, Any] | None) -> HeadConfig:
    """Parse a YAML `head:` block into a `HeadConfig`."""
    if head_cfg is None:
        return HeadConfig()

    allowed = {
        "n_layers",
        "hidden_dim",
        "dropout",
        "norm_type",
        "act_out",
        "init_std",
    }
    unknown = set(head_cfg.keys()) - allowed
    if unknown:
        raise ValueError(f"Unknown keys in `head:` config: {unknown}. Allowed: {allowed}.")

    return HeadConfig(
        n_layers=int(head_cfg.get("n_layers", 1)),
        hidden_dim=(int(head_cfg["hidden_dim"]) if head_cfg.get("hidden_dim") is not None else None),
        dropout=float(head_cfg.get("dropout", 0.0)),
        norm_type=str(head_cfg.get("norm_type", "RMSNorm")),
        act_out=head_cfg.get("act_out", None),
        init_std=float(head_cfg.get("init_std", 0.02)),
    )


class Head(nn.Module):
    """Per-event projection head: norm -> optional MLP -> linear -> optional act.

    The standard projection from a backbone's pooled per-event features
    `(B, embedding_dim)` to logits `(B, dim_out)`.
    """

    def __init__(
        self,
        embedding_dim: int,
        dim_out: int,
        n_layers: int = 1,
        hidden_dim: int | None = None,
        dropout: float = 0.0,
        norm_type: str = "RMSNorm",
        act_out: str | None = None,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        if n_layers < 0:
            raise ValueError(f"n_layers must be >= 0, got {n_layers}.")

        hidden_dim = hidden_dim if hidden_dim is not None else embedding_dim
        self.norm, _ = select_norm(norm_type, embedding_dim, allowed={"LayerNorm", "RMSNorm"})

        hidden_layers: list[nn.Module] = []
        in_dim = embedding_dim
        for i in range(n_layers):
            if i > 0:
                inner_norm, _ = select_norm(norm_type, in_dim, allowed={"LayerNorm", "RMSNorm"})
                hidden_layers.append(inner_norm)

            hidden_layers.append(nn.Linear(in_dim, hidden_dim))
            hidden_layers.append(nn.GELU())
            if dropout > 0.0:
                hidden_layers.append(nn.Dropout(dropout))

            in_dim = hidden_dim

        self.hidden = nn.Sequential(*hidden_layers)

        self.fc_out = nn.Linear(in_dim, dim_out)
        nn.init.trunc_normal_(self.fc_out.weight, std=init_std)
        nn.init.zeros_(self.fc_out.bias)

        self.act_out = get_activation(act_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        x = self.hidden(x)
        x = self.fc_out(x)
        return self.act_out(x)


class WeightedLossBuffer(nn.Module):
    """Per-name weights buffer.

    Holds a `[n_source_names]` weight vector. The trainer reads it in
    `_multitask_loss` and multiplies the per-source scalar loss `term` by
    `weights[source_name_indices[0]]` AFTER the task's per-event weighted mean.
    """

    weights: torch.Tensor

    def __init__(self, source_weights: Mapping[int, float]) -> None:
        super().__init__()
        if not source_weights:
            raise ValueError("WeightedLossBuffer: source_weights cannot be empty.")

        n_sources = max(source_weights.keys()) + 1
        weights = torch.ones(n_sources, dtype=torch.float32)
        for sid, w in source_weights.items():
            weights[int(sid)] = float(w)

        self.register_buffer("weights", weights)


class Task(ABC, nn.Module):
    """Task: declares output_dim, owns its head, computes loss + metrics.

    A Task is the contract between the backbone's pooled per-event features
    and the training loop. Every task **must** provide:

    * its **output_dim** - how many logits the head emits;
    * its **head** - [`build_head`][] *must* be implemented; it returns
      an `nn.Module` mapping `(B, embedding_dim) → (B, output_dim)`.
      The backbone calls this once at construction time and hosts the
      returned module under `backbone.to_logits`;
    * its **loss** and optional **metrics**.

    Concrete subclasses register themselves in `TASK_REGISTRY`
    under a unique `name` string so YAML configs can summon them.
    """

    name: str = ""  # registry key - overridden by subclasses

    def __init__(
        self,
        loss_lambda: float = 1.0,
        head_config: HeadConfig | None = None,
        learnable_weight: bool = False,
        task_name: str | None = None,
    ) -> None:
        super().__init__()
        # optional per-instance name override
        if task_name is not None:
            self.name = str(task_name)

        # user-specified per-task loss weight applied by the training
        # loop when summing multi-task losses (default 1.0).
        self.loss_lambda: float = float(loss_lambda)
        self.head_config: HeadConfig | None = head_config

        # uncertainty weighting
        self.learnable_weight: bool = bool(learnable_weight)
        if self.learnable_weight:
            # init s=0 -> exp(-s)=1, +0.5*s=0, identical to plain L
            self.log_sigma_sq: nn.Parameter | None = nn.Parameter(torch.zeros(()))
        else:
            self.log_sigma_sq = None

    @property
    @abstractmethod
    def output_dim(self) -> int:
        pass

    @abstractmethod
    def loss(self, logits: torch.Tensor, view: Any, stage: str | None = None) -> torch.Tensor:
        pass

    @abstractmethod
    def build_head(self, embedding_dim: int, head_config: HeadConfig | None = None) -> nn.Module:
        """Return the task's main projection head."""
        pass

    def _resolve_head_config(self, head_config: HeadConfig | None) -> HeadConfig | None:
        """Pick the head config to use: explicit kwarg wins; falls back to `self.head_config`."""
        return head_config if head_config is not None else self.head_config

    def metrics(self, logits: torch.Tensor, view: Any) -> dict[str, torch.Tensor]:
        return {}

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], **shared: Any) -> "Task":
        """Build an instance of this Task from a YAML-style config block.

        The default implementation merges `shared` (builder-level
        fallback kwargs) under the task's own `cfg` and forwards
        the result straight to `cls.__init__`. Subclasses with
        non-trivial YAML parsing.
        """
        kwargs = {**shared, **dict(cfg)}
        # `kind` / `name` are routing-only and aren't constructor args
        kwargs.pop("kind", None)
        kwargs.pop("name", None)
        return cls(**kwargs)


def make_head(embedding_dim: int, dim_out: int, head_config: HeadConfig | None) -> Head:
    """Build `Head` from a `HeadConfig`. `None` falls back to defaults."""
    cfg = head_config if head_config is not None else HeadConfig()
    return Head(
        embedding_dim=embedding_dim,
        dim_out=dim_out,
        n_layers=cfg.n_layers,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
        norm_type=cfg.norm_type,
        act_out=cfg.act_out,
        init_std=cfg.init_std,
    )


TASK_REGISTRY: dict[str, type[Task]] = {}


def register_task(cls: type[Task]) -> type[Task]:
    """Decorator that adds a Task subclass to `TASK_REGISTRY`.

    The registry key is `cls.name`. Re-registering the same class is
    idempotent. Collisions with a *different* class raise `ValueError`.
    """
    if not cls.name:
        raise ValueError(f"{cls.__name__}: must set `name` class attribute to register.")

    existing = TASK_REGISTRY.get(cls.name)
    if existing is not None and existing is not cls:
        raise ValueError(
            f"Task name {cls.name!r} already registered to {existing.__name__!r}; "
            f"refusing to overwrite with {cls.__name__!r}."
        )
    TASK_REGISTRY[cls.name] = cls
    return cls


class TasksBuilder:
    """Build `Task` instances from YAML.

    ```python
    builder = TasksBuilder([
        {"kind": "classification", "classes": [...], "lambda": 1.0},
        {"kind": "regression",     "target": "mass",  "lambda": 0.3},
    ])
    tasks = builder.build()
    ```
    """

    def __init__(self, configs: list[Mapping[str, Any]] | None = None) -> None:
        self._configs: list[dict[str, Any]] = [dict(c) for c in (configs or [])]
        self._registry: dict[str, type[Task]] = dict(TASK_REGISTRY)

    @classmethod
    def from_model_conf(cls, model_conf: Any) -> "TasksBuilder":
        """Pick up `model_conf.tasks` (list) or `model_conf.task` (single).

        Falls back to one empty config (relying on builder-level kwargs
        like `classes`) when neither is set - preserves the legacy
        single-task shorthand.
        """
        multi = model_conf.get("tasks", None) if hasattr(model_conf, "get") else None
        if multi is not None:
            return cls(list(multi))

        single = model_conf.get("task", None) if hasattr(model_conf, "get") else None
        if single is not None:
            return cls([single])

        return cls([{}])

    @property
    def registry(self) -> dict[str, type[Task]]:
        return dict(self._registry)

    def add_task(self, task_cls: type[Task]) -> "TasksBuilder":
        if not task_cls.name:
            raise ValueError(f"{task_cls.__name__}: must set `name` to add to a builder.")
        self._registry[task_cls.name] = task_cls
        return self

    def add_tasks(self, *task_classes: type[Task]) -> "TasksBuilder":
        for cls in task_classes:
            self.add_task(cls)
        return self

    def build(self, **shared: Any) -> list[Task]:
        """Resolve every config block via the registry.

        `shared` carries builder-level fallbacks (e.g. a default
        `classes` list or a global `loss` block) - each Task's
        [`Task.from_config`][] decides which fallbacks it consumes.
        """
        out: list[Task] = []
        for raw in self._configs:
            kind = str(raw.get("kind") or raw.get("name") or "classification")
            if kind not in self._registry:
                raise ValueError(f"Unknown task kind {kind!r}! registered: {sorted(self._registry)}.")

            task = self._registry[kind].from_config(raw, **shared)

            if bool(raw.get("compile", False)):
                compile_kwargs: dict[str, Any] = dict(raw.get("compile_kwargs") or {})
                task.loss = torch.compile(task.loss, **compile_kwargs)  # type: ignore[method-assign]

            out.append(task)
        return out


def build_task(cfg: Mapping[str, Any] | None) -> Task:
    """Instantiate a `Task` from a config block `{name, **kwargs}`."""
    if cfg is None:
        raise ValueError("build_task: config is None - provide a `task` block.")

    task_name = str(cfg.get("name", "")) or "classification"
    if task_name not in TASK_REGISTRY:
        raise ValueError(f"Unknown task {task_name!r}; registered: {sorted(TASK_REGISTRY)}.")

    kwargs = {k: v for k, v in cfg.items() if k != "name"}
    return TASK_REGISTRY[task_name](**kwargs)


def build_tasks(cfgs: list[Mapping[str, Any]] | Mapping[str, Any] | None) -> list[Task]:
    """Build a list of tasks from one config block or a list of blocks."""
    if cfgs is None:
        return []

    if isinstance(cfgs, Mapping):
        return [build_task(cfgs)]

    return [build_task(c) for c in cfgs]
