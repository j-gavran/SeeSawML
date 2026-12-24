from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from seesawml.inference.topk_model_average import CheckpointEnsemble
from seesawml.models.tasks.weight_head import WeightRegressionManager
from seesawml.training.batch import CombinedLayout, ModalityInputs, ModelInputs


@dataclass
class InferenceModality:
    """The columns of one modality, in the order of its graph input."""

    modality: str
    columns: list[str]


def infer_modalities_from_embedders(
    embedders_cfg: Mapping[str, Mapping[str, Any]],
) -> tuple[list[InferenceModality], list[InferenceModality]]:
    """Derive the `(flat, jagged)` modality lists from a `model_conf.embedders` block.

    `kind: "event"` embedders are flat and `kind: "particle"` embedders are jagged. The columns are the names of the
    `fields` of each embedder.
    """
    flat: list[InferenceModality] = []
    jagged: list[InferenceModality] = []

    for name, emb_cfg in embedders_cfg.items():
        kind = emb_cfg.get("kind")
        if kind is None:
            raise ValueError(f"embedder {name!r}: missing `kind` (expected 'event' or 'particle').")

        fields = emb_cfg.get("fields") or []
        columns = [str(f["name"]) for f in fields]
        if not columns:
            raise ValueError(f"embedder {name!r}: `fields` must declare at least one column.")

        if kind == "event":
            flat.append(InferenceModality(modality=name, columns=columns))
        elif kind == "particle":
            jagged.append(InferenceModality(modality=name, columns=columns))
        else:
            raise ValueError(f"embedder {name!r}: unsupported kind {kind!r} (expected 'event' or 'particle').")

    return flat, jagged


@dataclass
class InferenceConfig:
    """User-configurable single-source / single-task wrapping spec.

    Parameters
    ----------
    source_name : str
        The source name to set for all inference events. Drives composer
        per-name dispatch (scalers, categorical embeddings, PLE bins).
    source_id : int | None
        The id of the source, for the metadata of the graph. `None` reads
        it from the model, and any other value must agree with the model.
    task : str
        Which key of the model's per-task logits dict to expose at the
        wrapper's output.
    num_classes : int | None
        If `None`, the wrapper returns the raw logits, otherwise their softmax.
        The one logit `z` of a binary head reads as the two logits `[0, z]`.
    ml_mass : float | None
        For parametric (mass-conditional) models: set the `mlmass` column
        of the flat input to this constant. The exporter wires up a
        `FixedMlMassInferenceWrapper` that overwrites the column inside
        the ONNX graph so downstream C++ doesn't need to fill it. When
        `None`, no mass wrapping happens.
    flat : list[InferenceModality]
        The flat modalities, whose columns share the event input. May be empty.
    jagged : list[InferenceModality]
        The jagged modalities, one object input each. May be empty.
    weight_task : str | None
        Composed-posterior mode: name of a `mean_weight_regression` task whose
        conditional means w_bar_k(x) multiply the classifier posterior in-graph,
        `pi(k|x) ~ w_bar_k(x) * q(k|x)`. The wrapper
        removes the classifier's per-source class-weight tilt (log c_ks, source
        pinned) and floors w_bar at `composition_eps * f_sk`, where f_sk is the
        head's own floor scale. `None` gives a plain single-task output.
    composition_eps : float
        Floor factor for w_bar in composed-posterior mode, applied as
        `composition_eps * f_sk` so the log stays defined where the predicted mean
        is negative.
    """

    source_name: str
    task: str
    source_id: int | None = None
    num_classes: int | None = None
    ml_mass: float | None = None
    flat: list[InferenceModality] = field(default_factory=list)
    jagged: list[InferenceModality] = field(default_factory=list)
    weight_task: str | None = None
    composition_eps: float = 1.0e-4

    @classmethod
    def from_embedders(
        cls,
        embedders_cfg: Mapping[str, Mapping[str, Any]],
        inference_raw: Mapping[str, Any],
    ) -> InferenceConfig:
        """Build from an `inference` block, with the modalities of a `model_conf.embedders` block.

        A key that is not a field, such as a mistyped `composition_eps`, raises a `TypeError`.
        """
        flat, jagged = infer_modalities_from_embedders(embedders_cfg)
        return cls(**inference_raw, flat=flat, jagged=jagged)


class InferenceWrapper(nn.Module):
    """Adapt a multi-source / multi-task `Backbone` to the ONNX graph of one source, one task and one event.

    `forward(X, *Xs)` reads the `(1, F)` columns of all flat modalities, one modality after the other, and the
    `(n, F)` objects of each jagged modality, with `n >= 0`. There is no `X` without a flat modality.

    It returns one 0-d tensor per class: the softmax of the logits of `cfg.task`, or the logits when `cfg.num_classes`
    is `None`. With `cfg.weight_task`, `WeightRegressionManager` first turns the logits into those of the physical
    posterior `pi(k|x) ~ E[W|x,k] q(k|x)`.
    """

    def __init__(self, backbone: nn.Module, cfg: InferenceConfig) -> None:
        super().__init__()
        self.backbone = backbone
        self.cfg = cfg

        composer = getattr(backbone, "composer", None)
        nn_scalers = getattr(composer, "nn_scalers", None) if composer is not None else None
        if nn_scalers is not None and cfg.source_name not in nn_scalers:
            raise KeyError(f"source_name={cfg.source_name!r} not in composer.nn_scalers {sorted(nn_scalers.keys())}.")

        name_to_sid: dict[str, int] = getattr(backbone, "source_name_to_source_id", None) or {}
        source_id = name_to_sid.get(cfg.source_name, cfg.source_id)
        if source_id is None:
            raise ValueError(f"no source_id for source_name={cfg.source_name!r} (known: {sorted(name_to_sid)}).")

        if cfg.source_id is not None and cfg.source_id != source_id:
            raise ValueError(f"source_name={cfg.source_name!r} maps to source_id={source_id}, got {cfg.source_id}.")

        self.source_id = source_id

        # composed posterior: the manager owns the classifier, the weight head and the composition
        self.wbar_manager: WeightRegressionManager | None = None
        self._source_index = 0
        if cfg.weight_task is not None:
            if isinstance(backbone, CheckpointEnsemble):
                raise ValueError("Composed posterior is not supported for CheckpointEnsemble.")

            tasks = getattr(backbone, "tasks")
            self.wbar_manager = WeightRegressionManager(tasks, cfg.task, cfg.weight_task, cfg.composition_eps)
            self._source_index = int(getattr(backbone, "source_name_to_index")[cfg.source_name])

    def make_batch(self, *tensors: torch.Tensor) -> ModelInputs:
        """Return the batch of the one event in `tensors`, as the varlen collate of the training writes it."""
        n_inputs = len(self.cfg.jagged) + (1 if self.cfg.flat else 0)
        if len(tensors) != n_inputs:
            raise ValueError(f"The graph has {n_inputs} inputs, got {len(tensors)}.")

        inputs = ModelInputs(modalities={}, source_name=self.cfg.source_name)
        objects = list(tensors)

        if self.cfg.flat:
            X = objects.pop(0)
            n_columns = sum(len(m.columns) for m in self.cfg.flat)
            if tuple(X.shape) != (1, n_columns):
                raise ValueError(f"The event input must be (1, {n_columns}), got {tuple(X.shape)}.")

            start = 0
            for m in self.cfg.flat:
                columns: dict[str, torch.Tensor] = {}
                for i, col in enumerate(m.columns):
                    columns[col] = X[:, start + i]

                inputs.modalities[m.modality] = ModalityInputs(columns)
                start += len(m.columns)

        if not self.cfg.jagged:
            return inputs

        # the object counts stay traced sizes, never `int()`, so the graph reads any number of objects
        n_objects = 0
        for m, X_j in zip(self.cfg.jagged, objects):
            if X_j.shape[1] != len(m.columns):
                raise ValueError(f"The input of {m.modality!r} must have {len(m.columns)} columns, got {X_j.shape[1]}.")

            n = X_j.shape[0]
            columns = {}
            for i, col in enumerate(m.columns):
                columns[col] = X_j[:, i]

            cu_seqlens = torch.arange(2, dtype=torch.int32, device=X_j.device) * n  # [0, n]
            inputs.modalities[m.modality] = ModalityInputs(columns, cu_seqlens)
            n_objects = n_objects + n

        # one event: the combined order of its objects is the order of the modalities
        inputs.combined = CombinedLayout(
            perm=torch.arange(n_objects, device=objects[0].device),
            cu_seqlens=torch.arange(2, dtype=torch.int32, device=objects[0].device) * n_objects,
            max_seqlen=n_objects,
            num_pairs=n_objects * (n_objects + 1) // 2,
        )

        return inputs

    def scores(self, *tensors: torch.Tensor) -> torch.Tensor:
        """Return the `(1, K)` output of the event in `tensors`, see the class docstring."""
        per_task_logits = self.backbone(self.make_batch(*tensors))
        if not isinstance(per_task_logits, dict):
            raise TypeError(f"The backbone must return a dict of task outputs, got {type(per_task_logits).__name__}.")

        if self.wbar_manager is not None:
            logits = self.wbar_manager(per_task_logits, self._source_index)
        elif self.cfg.task in per_task_logits:
            logits = per_task_logits[self.cfg.task]
            if logits.shape[-1] == 1:
                # one BCE logit with `sigmoid(z) = p(class 1)` is the softmax form `[0, z]`
                logits = torch.cat([torch.zeros_like(logits), logits], dim=-1)
        else:
            raise KeyError(f"Task {self.cfg.task!r} not in model output (available: {sorted(per_task_logits)}).")

        if self.cfg.num_classes is None:
            return logits

        return torch.softmax(logits, dim=-1)

    def forward(self, *tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return tuple(self.scores(*tensors)[0].unbind(0))
