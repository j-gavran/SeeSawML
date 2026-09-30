from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

import torch
from torch import nn

from seesawml.models.tasks.weight_head import (
    compose_posterior_logits,
    detect_weighted_classifier,
    resolve_floor_for,
    resolve_label_shift_for,
    resolve_weight_head,
)
from seesawml.utils.logging import logger


@dataclass
class InferenceFlatModality:
    """Layout of one flat-style modality inside the single concatenated `X` tensor.

    The wrapper expects `X` to be the row-wise concatenation of all flat
    modalities listed under `InferenceConfig.flat`, in declaration
    order. Each modality occupies `len(columns)` consecutive columns and
    is rebuilt into `batch[modality][col]` slices during forward.
    """

    modality: str
    columns: list[str]


@dataclass
class InferenceJaggedModality:
    """Per-jagged-modality column ordering and valid-mask spec.

    The wrapper expects one input tensor per declared jagged modality with
    shape `(B, N, len(columns) + 1)`. The trailing column is either:

    * a pre-computed boolean valid mask (`valid_type_field` and
      `valid_type_values` both `None`)
    * the raw type-field value (e.g. `jet_type`) which is converted to
      a boolean mask inside the graph via
      `valid = (type_value == keep[0]) | ... | (type_value == keep[-1])`.

    `onnx_input` overrides the ONNX input tensor name for this modality.
    Defaults to `f"X_{modality}"`. C++ JaggedMLManager hard-codes the
    legacy plural names (`X_jets`, `X_electrons`, `X_muons`), so YAML
    typically sets it explicitly when the model-side modality name is
    singular (`jet`, `el`, `mu`).
    """

    modality: str
    columns: list[str]
    valid_type_field: str | None = None
    valid_type_values: list[int] | None = None
    onnx_input: str | None = None


def infer_modalities_from_embedders(
    embedders_cfg: Mapping[str, Mapping[str, Any]],
    modality_overrides: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[list[InferenceFlatModality], list[InferenceJaggedModality]]:
    """Derive `(flat, jagged)` modality lists from a `model_conf.embedders` block.

    `kind: "event"` embedders become `InferenceFlatModality`;
    `kind: "particle"` embedders become `InferenceJaggedModality`.
    Columns are taken from each embedder's `fields[*].name`.
    """
    overrides = dict(modality_overrides or {})

    flat: list[InferenceFlatModality] = []
    jagged: list[InferenceJaggedModality] = []

    for name, emb_cfg in embedders_cfg.items():
        kind = emb_cfg.get("kind")
        if kind is None:
            raise ValueError(f"embedder {name!r}: missing `kind` (expected 'event' or 'particle').")

        fields = emb_cfg.get("fields") or []
        columns = [str(f["name"]) for f in fields]
        if not columns:
            raise ValueError(f"embedder {name!r}: `fields` must declare at least one column.")

        if kind == "event":
            if name in overrides:
                raise ValueError(f"embedder {name!r}: `modality_overrides` only applies to particle embedders.")

            flat.append(InferenceFlatModality(modality=name, columns=columns))
            continue

        if kind == "particle":
            override = overrides.pop(name, {}) or {}
            valid_type_field = override.get("valid_type_field")
            valid_type_values = override.get("valid_type_values")
            onnx_input = override.get("onnx_input")

            if (valid_type_field is None) != (valid_type_values is None):
                raise ValueError(
                    f"modality_overrides[{name!r}]: `valid_type_field` and `valid_type_values` "
                    "must be set together (or both omitted, in which case the trailing column "
                    "is treated as a pre-computed boolean valid mask)."
                )

            jagged.append(
                InferenceJaggedModality(
                    modality=name,
                    columns=columns,
                    valid_type_field=str(valid_type_field) if valid_type_field is not None else None,
                    valid_type_values=[int(v) for v in valid_type_values] if valid_type_values is not None else None,
                    onnx_input=str(onnx_input) if onnx_input is not None else None,
                )
            )
            continue

        raise ValueError(f"embedder {name!r}: unsupported kind {kind!r} (expected 'event' or 'particle').")

    if overrides:
        raise ValueError(
            f"modality_overrides has entries for unknown embedders: {sorted(overrides)} "
            f"(known particle embedders: {[m.modality for m in jagged]})."
        )

    return flat, jagged


_INFERENCE_KEYS = frozenset(
    {
        "source_name",
        "source_id",
        "task",
        "num_classes",
        "ml_mass",
        "flat",
        "jagged",
        "modality_overrides",
        "weight_task",
        "composition_eps",
        "constant_wbar",
    }
)
_INFERENCE_FROM_DICT_KEYS = _INFERENCE_KEYS - {"modality_overrides"}
_INFERENCE_FROM_EMBEDDERS_KEYS = _INFERENCE_KEYS - {"flat", "jagged"}

# The scalar wrapper keys a consumer (the closure runner) may override per job --
# everything except the modality layout, which is derived from the embedders block.
# Deriving this here keeps the closure's override loop from drifting when a key is
# added to the schema.
WRAPPER_OVERRIDE_KEYS = frozenset(_INFERENCE_KEYS - {"flat", "jagged", "modality_overrides"})

# Removed pre-composition schema keys. Silently ignoring a stale `weight_correction:`
# block would skip the composition, so these must fail loudly on every path.
_REMOVED_INFERENCE_KEYS = frozenset({"weight_correction", "focal_gamma", "focal_calibration"})


def _reject_unknown_inference_keys(
    raw: Mapping[str, Any],
    where: str,
    allowed: frozenset[str] = _INFERENCE_KEYS,
) -> None:
    """Raise on unrecognized inference keys."""
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown} (allowed: {sorted(allowed)}).")


def reject_removed_inference_keys(raw: Mapping[str, Any], where: str) -> None:
    """Raise on removed schema keys in a mapping that also carries consumer-specific keys."""
    removed = sorted(set(raw) & _REMOVED_INFERENCE_KEYS)
    if removed:
        raise ValueError(
            f"{where}: keys {removed} were removed with the composed posterior (see docs/config/inference.md)."
        )


@dataclass
class InferenceConfig:
    """User-configurable single-source / single-task wrapping spec.

    Parameters
    ----------
    source_name : str
        The source name to set for all inference events. Drives composer
        per-name dispatch (scalers, categorical embeddings, PLE bins).
    source_id : int | None
        The (id-keyed) source id for the additive `source_table`. If
        omitted, the `InferenceWrapper` looks it up via
        `backbone.source_name_to_source_id[source_name]` so users only
        need to specify the name. Provide explicitly to override.
    task : str
        Which key of the model's per-task logits dict to expose at the
        wrapper's output.
    num_classes : int | None
        If `None`, the wrapper returns raw logits. If `> 2`, applies
        `softmax` along the last axis. Otherwise applies `sigmoid` and
        squeezes the trailing dim. Output is then ONNX-compatible
        probabilities for the C++ side.
    ml_mass : float | None
        For parametric (mass-conditional) models: set the `mlmass` column
        of the flat input to this constant. The exporter wires up a
        `FixedMlMassInferenceWrapper` that overwrites the column inside
        the ONNX graph so downstream C++ doesn't need to fill it. When
        `None`, no mass wrapping happens.
    flat : list[InferenceFlatModality]
        Flat modality layouts. May be empty (then `X` is omitted from
        the wrapper signature).
    jagged : list[InferenceJaggedModality]
        Jagged modality layouts. May be empty (then `Xs` is empty).
    weight_task : str | None
        Composed-posterior mode: name of a `WeightHead` task (`mean_weight_regression`
        or `mdn_weight_regression`) whose conditional means w_bar_k(x) multiply the
        classifier posterior in-graph, `pi(k|x) ~ w_bar_k(x) * q(k|x)`. The wrapper
        removes the classifier's per-source class-weight tilt (log c_ks, source
        pinned) and floors w_bar at `composition_eps * f_sk`, where f_sk is the
        head's own floor scale. `None` gives a plain single-task output.
    composition_eps : float
        Floor factor for w_bar in composed-posterior mode, applied as
        `composition_eps * f_sk` so the log stays defined where the predicted mean
        is negative.
    constant_wbar : bool
        Ablation baseline: replace the learned per-event w_bar(x) with the constant
        per-class Z_k = E[W | K=k], i.e. the Saerens-Latinne-Decaestecker label-shift
        limit `softmax(z + log Z_k)`. Requires a head that carries Z (see
        `WeightHead.label_shift_rows`); it is NOT the composition floor scale, and
        substituting `median|W|` there would make the ablation meaningless.
    """

    source_name: str
    task: str
    source_id: int | None = None
    num_classes: int | None = None
    ml_mass: float | None = None
    flat: list[InferenceFlatModality] = field(default_factory=list)
    jagged: list[InferenceJaggedModality] = field(default_factory=list)
    weight_task: str | None = None
    composition_eps: float = 1.0e-4
    constant_wbar: bool = False

    def __post_init__(self) -> None:
        """Validate the composition scalars on every construction path."""
        # finite AND positive: `nan <= 0.0` is False, so a sign-only check would
        # accept nan/inf and produce NaN posteriors downstream
        if not math.isfinite(self.composition_eps) or self.composition_eps <= 0.0:
            raise ValueError(f"InferenceConfig: composition_eps must be finite and > 0, got {self.composition_eps}.")

        if self.constant_wbar and self.weight_task is None:
            raise ValueError("InferenceConfig: `constant_wbar: true` needs `weight_task`.")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> InferenceConfig:
        """Build from a plain dict (typically `OmegaConf.to_container(...)` output)."""
        _reject_unknown_inference_keys(
            raw,
            "InferenceConfig.from_dict",
            allowed=_INFERENCE_FROM_DICT_KEYS,
        )

        flat_raw = raw.get("flat") or []
        jagged_raw = raw.get("jagged") or []

        flat: list[InferenceFlatModality] = []
        for entry in flat_raw:
            flat.append(
                InferenceFlatModality(
                    modality=str(entry["modality"]),
                    columns=[str(c) for c in entry["columns"]],
                )
            )

        jagged: list[InferenceJaggedModality] = []
        for entry in jagged_raw:
            valid_type_field = entry.get("valid_type_field")
            valid_type_values = entry.get("valid_type_values")
            if (valid_type_field is None) != (valid_type_values is None):
                raise ValueError(
                    f"Inference jagged modality {entry.get('modality')!r}: "
                    "`valid_type_field` and `valid_type_values` must be set together "
                    "(or both omitted, in which case the trailing column is treated as a boolean mask)."
                )

            onnx_input = entry.get("onnx_input")
            jagged.append(
                InferenceJaggedModality(
                    modality=str(entry["modality"]),
                    columns=[str(c) for c in entry["columns"]],
                    valid_type_field=str(valid_type_field) if valid_type_field is not None else None,
                    valid_type_values=[int(v) for v in valid_type_values] if valid_type_values is not None else None,
                    onnx_input=str(onnx_input) if onnx_input is not None else None,
                )
            )

        return cls(flat=flat, jagged=jagged, **cls._scalar_kwargs(raw))

    @staticmethod
    def _scalar_kwargs(raw: Mapping[str, Any]) -> dict[str, Any]:
        """Parse the scalar constructor tail shared by `from_dict` and `from_embedders`."""
        if "source_name" not in raw or "task" not in raw:
            raise ValueError("InferenceConfig requires `source_name` and `task` (`source_id` is optional).")

        num_classes = raw.get("num_classes")
        ml_mass = raw.get("ml_mass")
        source_id_raw = raw.get("source_id")
        weight_task_raw = raw.get("weight_task")
        return dict(
            source_id=int(source_id_raw) if source_id_raw is not None else None,
            source_name=str(raw["source_name"]),
            task=str(raw["task"]),
            num_classes=int(num_classes) if num_classes is not None else None,
            ml_mass=float(ml_mass) if ml_mass is not None else None,
            weight_task=str(weight_task_raw) if weight_task_raw is not None else None,
            composition_eps=float(raw.get("composition_eps", 1.0e-4)),
            constant_wbar=bool(raw.get("constant_wbar", False)),
        )

    @classmethod
    def from_embedders(
        cls,
        embedders_cfg: Mapping[str, Mapping[str, Any]],
        inference_raw: Mapping[str, Any],
    ) -> InferenceConfig:
        """Build by inferring `flat`/`jagged` directly from a `model_conf.embedders` block."""
        _reject_unknown_inference_keys(
            inference_raw,
            "InferenceConfig.from_embedders",
            allowed=_INFERENCE_FROM_EMBEDDERS_KEYS,
        )

        flat, jagged = infer_modalities_from_embedders(
            embedders_cfg,
            modality_overrides=inference_raw.get("modality_overrides") or {},
        )

        return cls(flat=flat, jagged=jagged, **cls._scalar_kwargs(inference_raw))


class InferenceWrapper(nn.Module):
    """Adapt a multi-source / multi-task `Backbone` to a single-source / single-task ONNX graph.

    Forward signature
    -----------------
    `forward(X, *Xs)` where:

    * `X` (only when `InferenceConfig.flat` is non-empty): row-wise
      concatenation of every flat modality's columns, shape
      `(B, sum(len(m.columns) for m in cfg.flat))`.
    * `Xs`: one tensor per `InferenceConfig.jagged` entry, each
      shape `(B, N_i, len(m.columns) + 1)`. The trailing column is
      either the type-field value or a pre-computed boolean valid mask
      (see `InferenceJaggedModality`).

    Internally:

    1. Slice `X` into per-flat-modality tensors and per-column scalars,
       slice `Xs[i]` into per-jagged-column `(B, N)` tensors and a
       trailing valid mask.
    2. Pin the source: `source_ids = full((B,), cfg.source_id)`.
    3. Run `backbone(batch, source_ids=source_ids, source_name=cfg.source_name)`.
    4. Pull out `logits = per_task_logits[cfg.task]` and convert to
       probabilities (softmax / sigmoid).

    Composed-posterior mode (`cfg.weight_task` set): step 4 instead builds
    `z - log(c_ks) + log(max(w_bar_k(x), eps * f_sk))` with the classifier's
    per-source class-weight bias removed, times the weight head's conditional
    mean (`f_sk` is the head's own floor scale: `Z_sk` for the direct-mean head,
    `lambda_sk` for the MDN). The `softmax` of the output is the physical
    posterior `pi(k|x) ~ E[W|x,k] q(k|x)`. Everything stays in-graph.
    """

    _source_id_buffer: torch.Tensor
    _log_c: torch.Tensor | None
    _floor_row: torch.Tensor | None
    _const_row: torch.Tensor | None

    def __init__(self, backbone: nn.Module, cfg: InferenceConfig) -> None:
        super().__init__()
        self.backbone = backbone
        self.cfg = cfg

        composer = getattr(backbone, "composer", None)
        nn_scalers = getattr(composer, "nn_scalers", None) if composer is not None else None
        if nn_scalers is not None and cfg.source_name not in nn_scalers:
            raise KeyError(
                f"InferenceWrapper: cfg.source_name={cfg.source_name!r} is not in composer.nn_scalers. "
                f"Known sources: {sorted(nn_scalers.keys())}. "
                f"Fix `inference.source_name` in the export YAML to match the trained source key exactly."
            )

        # Resolve the id-keyed `source_id` (drives the additive `source_table`).
        # If the user didn't provide one explicitly, derive it from the backbone's
        # name -> id map (populated from `sources_conf` at backbone construction).
        # If both are given, verify they agree so a mistyped pair fails loudly.
        name_to_sid: dict[str, int] = getattr(backbone, "source_name_to_source_id", None) or {}
        derived_id: int | None = name_to_sid.get(cfg.source_name)

        if cfg.source_id is None:
            if derived_id is None:
                raise ValueError(
                    f"InferenceWrapper: no source_id for source_name={cfg.source_name!r} (known: {sorted(name_to_sid)})."
                )
            resolved_id = derived_id
        else:
            if derived_id is not None and derived_id != cfg.source_id:
                raise ValueError(
                    f"InferenceWrapper: source_name={cfg.source_name!r} maps to source_id={derived_id}, got {cfg.source_id}."
                )
            resolved_id = cfg.source_id

        # constant per-event source_id; broadcast to (B,) inside forward
        self.register_buffer("_source_id_buffer", torch.tensor(resolved_id, dtype=torch.long))

        self._setup_composition(backbone, cfg)

        # per-jagged-modality keep_values tensors (parallel list to cfg.jagged),
        # empty tensor when no type-field mapping is configured (the trailing
        # column will be treated as a pre-computed boolean mask instead)
        self._jagged_keep: nn.ParameterList = nn.ParameterList()
        for jagged_m in cfg.jagged:
            if jagged_m.valid_type_values is None:
                self._jagged_keep.append(nn.Parameter(torch.empty(0, dtype=torch.float32), requires_grad=False))
            else:
                self._jagged_keep.append(
                    nn.Parameter(torch.tensor(jagged_m.valid_type_values, dtype=torch.float32), requires_grad=False)
                )

        # precomputed [start, stop) ranges into the flat X tensor, one per flat modality
        self._flat_ranges: list[tuple[int, int]] = []
        offset = 0
        for flat_m in cfg.flat:
            self._flat_ranges.append((offset, offset + len(flat_m.columns)))
            offset += len(flat_m.columns)

        self._flat_total_cols: int = offset

    def _setup_composition(self, backbone: nn.Module, cfg: InferenceConfig) -> None:
        """Resolve the composed-posterior constants for the pinned source (`cfg.weight_task` mode).

        Registers, all selected at the pinned source's per-name index:
        `_log_c`     log of the classifier's per-source class weights c_ks (bias to remove)
        `_floor_row` the weight head's floor scale f_sk, for the `eps * f` composition floor
        `_const_row` the label-shift scale Z_k, for `constant_wbar` only (`None` otherwise)

        The floor and label-shift scales are resolved from separate `WeightHead` members
        because they are the same tensor only for a direct-mean head; see `weight_head`.
        """
        self.register_buffer("_log_c", None, persistent=False)
        self.register_buffer("_floor_row", None, persistent=False)
        self.register_buffer("_const_row", None, persistent=False)
        self._weight_task = None

        if cfg.weight_task is None:
            return None

        if not math.isfinite(cfg.composition_eps) or cfg.composition_eps <= 0.0:
            raise ValueError(f"InferenceWrapper: composition_eps must be finite and > 0, got {cfg.composition_eps}.")

        # An ensemble combines every task's output with the classifier-logit rule
        # (softmax-average by default), which destroys the weight head's physical
        # means / mixture parameters before this wrapper can decode them -- the
        # composition would silently degenerate to the tilt-removed classifier.
        from seesawml.inference.topk_model_average import CheckpointEnsemble

        if isinstance(backbone, CheckpointEnsemble):
            raise ValueError(
                "InferenceWrapper: composed posterior is not supported for CheckpointEnsemble -- the "
                "ensemble's per-task combination (e.g. mean_prob) is not meaningful for a weight head's "
                "raw output. Export/closure a single checkpoint, or combine physical posteriors downstream."
            )

        name_to_index: dict[str, int] = getattr(backbone, "source_name_to_index", None) or {}
        if cfg.source_name not in name_to_index:
            raise ValueError(
                f"InferenceWrapper: source_name={cfg.source_name!r} not in backbone.source_name_to_index "
                f"(known: {sorted(name_to_index)})."
            )
        src_idx = int(name_to_index[cfg.source_name])

        tasks = {getattr(t, "name", None): t for t in getattr(backbone, "tasks", None) or []}
        cls_task = tasks.get(cfg.task)
        weight_task = resolve_weight_head(tasks.get(cfg.weight_task), cfg.weight_task, [k for k in tasks if k])

        floor_row = (
            resolve_floor_for(weight_task, cfg.weight_task, src_idx).squeeze(0).detach().clone().to(dtype=torch.float32)
        )
        if floor_row.ndim != 1 or floor_row.numel() < 2:
            raise ValueError(
                "InferenceWrapper: composed posterior needs a K-way weight head with K >= 2; "
                f"weight_task={cfg.weight_task!r} supplied floor shape {tuple(floor_row.shape)}."
            )
        if not bool(torch.isfinite(floor_row).all()) or not bool((floor_row > 0.0).all()):
            raise ValueError(f"InferenceWrapper: weight_task={cfg.weight_task!r} floor scales must be finite and > 0.")
        n_composition_classes = int(floor_row.numel())

        if cls_task is None:
            raise ValueError(
                f"InferenceWrapper: classifier task={cfg.task!r} is not on this backbone "
                f"(tasks: {sorted(k for k in tasks if k)})."
            )

        classifier_n_classes = getattr(cls_task, "n_classes", None)
        if classifier_n_classes is not None and int(classifier_n_classes) != n_composition_classes:
            raise ValueError(
                f"InferenceWrapper: classifier task={cfg.task!r} declares n_classes={classifier_n_classes}, "
                f"but weight_task={cfg.weight_task!r} has K={n_composition_classes}."
            )

        classifier_output_dim = getattr(cls_task, "output_dim", None)
        if classifier_output_dim is not None and int(classifier_output_dim) != n_composition_classes:
            raise ValueError(
                f"InferenceWrapper: composed posterior requires K={n_composition_classes} classifier logits, "
                f"but task={cfg.task!r} emits {classifier_output_dim}. A binary ClassificationTask emits one "
                "logit and cannot be combined elementwise with a two-class weight head."
            )

        if cfg.num_classes is not None and cfg.num_classes != n_composition_classes:
            raise ValueError(
                f"InferenceWrapper: cfg.num_classes={cfg.num_classes} does not match the composed "
                f"posterior width K={n_composition_classes}."
            )

        const_row = None
        if cfg.constant_wbar:
            const_row = (
                resolve_label_shift_for(weight_task, cfg.weight_task, src_idx)
                .squeeze(0)
                .detach()
                .clone()
                .to(dtype=torch.float32)
            )
            if const_row.shape != floor_row.shape:
                raise ValueError(
                    f"InferenceWrapper: constant label-shift row has shape {tuple(const_row.shape)}, "
                    f"expected {(n_composition_classes,)}."
                )
            if not bool(torch.isfinite(const_row).all()) or not bool((const_row > 0.0).all()):
                raise ValueError(
                    f"InferenceWrapper: weight_task={cfg.weight_task!r} label-shift scales must be finite and > 0."
                )

        # the classifier was trained without `class_weights`
        pscw = getattr(cls_task, "per_source_class_weight", None)
        if pscw is None:
            log_c = torch.zeros_like(floor_row)
        else:
            if pscw.ndim != 2 or src_idx >= pscw.shape[0] or pscw.shape[1] != n_composition_classes:
                raise ValueError(
                    "InferenceWrapper: classifier per_source_class_weight must have shape "
                    f"(S, {n_composition_classes}) with source row {src_idx} available, got {tuple(pscw.shape)}."
                )
            class_weight_row = pscw[src_idx].detach().clone().to(dtype=torch.float32)
            if not bool(torch.isfinite(class_weight_row).all()) or not bool((class_weight_row > 0.0).all()):
                raise ValueError(
                    "InferenceWrapper: classifier per_source_class_weight values used by composition "
                    "must be finite and > 0."
                )
            log_c = torch.log(class_weight_row)

        # The composition double-counts W if the classifier saw weights at all. Removing the
        # `class_weights` tilt above handles only one of the ways that happens, so warn on the
        # rest rather than compose a silently-wrong posterior.
        reasons = detect_weighted_classifier(cls_task)
        if reasons:
            logger.warning(
                f"InferenceWrapper: classifier task {cfg.task!r} looks trained WEIGHTED "
                f"({', '.join(reasons)}). The composed posterior pi ~ q * w_bar assumes q is the raw "
                "unweighted count posterior, otherwise W is double-counted. Verify "
                "`use_2d_weights: false` and no class/loss weighting."
            )

        self.register_buffer("_log_c", log_c, persistent=False)
        self.register_buffer("_floor_row", floor_row, persistent=False)
        self.register_buffer("_const_row", const_row, persistent=False)
        self._weight_task = weight_task
        self._weight_source_index = src_idx
        self._composition_n_classes = n_composition_classes

    def _slice_flat(self, X: torch.Tensor, batch: dict[str, dict[str, torch.Tensor]]) -> None:
        """Populate `batch` with `(B,)` per-column tensors sliced out of `X`."""
        if X.shape[-1] != self._flat_total_cols:
            raise ValueError(
                f"InferenceWrapper: flat input X has {X.shape[-1]} cols, expected {self._flat_total_cols}."
            )

        for m, (start, _) in zip(self.cfg.flat, self._flat_ranges):
            modality_dct: dict[str, torch.Tensor] = {}
            for i, col in enumerate(m.columns):
                modality_dct[col] = X[:, start + i]

            batch[m.modality] = modality_dct

    def _compute_valid(self, last_col: torch.Tensor, jagged_idx: int) -> torch.Tensor:
        """Convert the trailing column of a jagged input into a `(B, N)` boolean mask."""
        keep = self._jagged_keep[jagged_idx]
        if keep.numel() == 0:
            return last_col.bool()

        # (B, N, 1) == (K,) -> (B, N, K) -> any(-1) -> (B, N)
        return (last_col.unsqueeze(-1) == keep).any(dim=-1)

    def _slice_jagged(
        self,
        Xs: tuple[torch.Tensor, ...] | list[torch.Tensor],
        batch: dict[str, dict[str, torch.Tensor]],
    ) -> None:
        """Populate `batch` with per-column `(B, N)` tensors plus a `_valid` mask."""
        if len(Xs) != len(self.cfg.jagged):
            raise ValueError(
                f"InferenceWrapper: expected {len(self.cfg.jagged)} jagged tensors "
                f"(one per `inference.jagged` entry), got {len(Xs)}."
            )

        for j, (m, X_j) in enumerate(zip(self.cfg.jagged, Xs)):
            expected = len(m.columns) + 1
            if X_j.shape[-1] != expected:
                raise ValueError(
                    f"InferenceWrapper: jagged modality {m.modality!r} expects "
                    f"{expected} columns (={len(m.columns)} features + 1 trailing valid/type), "
                    f"got {X_j.shape[-1]}."
                )

            modality_dct: dict[str, torch.Tensor] = {}
            for i, col in enumerate(m.columns):
                modality_dct[col] = X_j[:, :, i]

            modality_dct["valid"] = self._compute_valid(X_j[:, :, -1], j)

            batch[m.modality] = modality_dct

    def _select_logits(self, per_task_logits: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.cfg.task not in per_task_logits:
            raise KeyError(
                f"InferenceWrapper: task {self.cfg.task!r} not in model output (available: {sorted(per_task_logits)})."
            )

        return per_task_logits[self.cfg.task]

    def _activate(self, logits: torch.Tensor) -> torch.Tensor:
        n = self.cfg.num_classes

        if n is None:
            return logits

        if self._weight_task is not None:
            # Composition always produces one log-score per class, including
            # the two-class case. It is therefore a softmax path, never the
            # single-logit sigmoid convention used by a binary plain head.
            return torch.softmax(logits, dim=-1)
        if n > 2:
            return torch.softmax(logits, dim=-1)
        return torch.sigmoid(logits).squeeze(-1)

    def _run_backbone(self, *tensors: torch.Tensor) -> dict[str, torch.Tensor]:
        """Slice the ONNX inputs, pin the source, run the backbone, return the raw per-task dict."""
        # signature is `forward(X, *Xs)` when flat modalities exist, else `forward(*Xs)`
        has_flat = self._flat_total_cols > 0
        if has_flat:
            if not tensors:
                raise ValueError("InferenceWrapper expects a flat `X` as the first positional argument.")

            X, Xs = tensors[0], list(tensors[1:])
            ref = X
        else:
            X, Xs = None, list(tensors)
            if not Xs:
                raise ValueError("InferenceWrapper has no inputs configured (`flat` and `jagged` are both empty).")

            ref = Xs[0]

        batch: dict[str, dict[str, torch.Tensor]] = {}

        if has_flat and X is not None:
            self._slice_flat(X, batch)

        if Xs:
            self._slice_jagged(Xs, batch)

        # broadcast pinned source_id to one int per event; use the symbolic batch
        # dim of `ref` so onnx export keeps axis 0 dynamic
        source_ids = self._source_id_buffer.to(device=ref.device).expand(ref.shape[:1])

        per_task_logits = self.backbone(batch, source_ids=source_ids, source_name=self.cfg.source_name)
        if not isinstance(per_task_logits, dict):
            raise TypeError(
                "InferenceWrapper expects backbone.forward to return dict[task_name, Tensor] "
                f"(got {type(per_task_logits).__name__})."
            )

        return per_task_logits

    def forward(self, *tensors: torch.Tensor) -> torch.Tensor:
        per_task_logits = self._run_backbone(*tensors)
        logits = self._select_logits(per_task_logits)

        if self._weight_task is not None:
            # composed posterior: pi(k|x) ~ w_bar_k(x) * q(k|x), assembled in logit space so softmax is exact.
            weight_task_name = self.cfg.weight_task
            floor_row = self._floor_row
            log_c = self._log_c

            if weight_task_name is None or floor_row is None or log_c is None:
                raise RuntimeError("InferenceWrapper: `weight_task`, `_floor_row`, or `_log_c` unset in composed mode.")
            expected_k = self._composition_n_classes
            if logits.ndim != 2 or logits.shape[-1] != expected_k:
                raise ValueError(
                    f"InferenceWrapper: composed classifier logits must have shape (B, K={expected_k}), "
                    f"got {tuple(logits.shape)}."
                )

            if self.cfg.constant_wbar:
                # Label-shift (Saerens-Latinne-Decaestecker) limit: softmax(z + log Z_k)
                # with Z_k = E[W | K=k]. `_const_row` is that Z row, resolved separately
                # from the floor scale (the MDN floors on lambda = median|W|, not Z).
                if self._const_row is None:
                    raise RuntimeError("InferenceWrapper: `_const_row` unset in constant_wbar mode.")
                logits = logits - log_c + torch.log(self._const_row)
                return self._activate(logits)

            w_bar = self._weight_task.predicted_weight_all(
                per_task_logits[weight_task_name],
                self._weight_source_index,
            )
            if w_bar.ndim != 2 or w_bar.shape[-1] != expected_k:
                raise ValueError(
                    f"InferenceWrapper: weight_task={weight_task_name!r} must predict shape "
                    f"(B, K={expected_k}), got {tuple(w_bar.shape)}."
                )
            floor = self.cfg.composition_eps * floor_row
            logits = compose_posterior_logits(logits, log_c, w_bar, floor)

        return self._activate(logits)
