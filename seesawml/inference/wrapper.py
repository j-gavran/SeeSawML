from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

import torch
from torch import nn

from seesawml.calibration.focal_calibration import focal_posterior_correction
from seesawml.calibration.weight_composition import WeightCorrectionConfig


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


def _parse_focal_gamma(raw_value: Any) -> float | None:
    """Parse `focal_gamma`, rejecting booleans (YAML `true` would silently become gamma=1.0)."""
    if raw_value is None:
        return None
    if isinstance(raw_value, bool):
        raise ValueError(f"focal_gamma must be a number or null, got the boolean {raw_value!r}.")
    return float(raw_value)


@dataclass
class InferenceConfig:
    """User-configurable single-source / single-task wrapping spec.

    Parameters
    ----------
    source_name : str
        The source name to set for all inference events. Drives composer
        per-name dispatch (scalers, categorical embeddings, PLE bins).
    source_id : int | None
        The (id-keyed) source id for FiLM / additive `source_table`. If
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
    """

    source_name: str
    task: str
    source_id: int | None = None
    num_classes: int | None = None
    ml_mass: float | None = None
    flat: list[InferenceFlatModality] = field(default_factory=list)
    jagged: list[InferenceJaggedModality] = field(default_factory=list)
    # When set, apply the analytical focal-loss posterior correction
    # (Charoenphakdee et al. 2020, arXiv:2011.09172) to the post-softmax /
    # post-sigmoid probabilities. The correction is the identity at `gamma=0`
    # and recovers true class-posterior probabilities from a focal-loss-trained
    # model's underconfident outputs at `gamma > 0`. Requires `num_classes` to
    # be set (raw-logits mode is incompatible with a probability-space correction).
    focal_gamma: float | None = None
    # Factorized MC-weight correction (Eq. (star), see
    # `seesawml.calibration.weight_composition`). When present + enabled, the deploy
    # graph composes the physical posterior from an unweighted classifier head and a
    # conditional-mean weight head instead of exposing one task's probabilities. The
    # MC weight is NEVER an ONNX input. Mutually exclusive with `focal_gamma` (both
    # rewrite the same posterior; stacking them double-corrects).
    weight_correction: WeightCorrectionConfig | None = None

    def __post_init__(self) -> None:
        # focal_gamma is the identity at 0/None, so only a positive gamma clashes with the
        # weight correction (both rewrite the posterior). `focal_gamma: 0` stays allowed.
        focal_active = self.focal_gamma is not None and self.focal_gamma > 0.0
        if self.weight_correction is not None and focal_active:
            raise ValueError(
                "focal_gamma > 0 and weight_correction are mutually exclusive (both rewrite the posterior); "
                "pick one, or set focal_gamma: 0 to disable focal alongside the correction."
            )

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> InferenceConfig:
        """Build from a plain dict (typically `OmegaConf.to_container(...)` output)."""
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

        if "source_name" not in raw or "task" not in raw:
            raise ValueError("InferenceConfig requires `source_name` and `task` (`source_id` is optional).")

        num_classes = raw.get("num_classes")
        ml_mass = raw.get("ml_mass")
        source_id_raw = raw.get("source_id")
        focal_gamma_raw = _parse_focal_gamma(raw.get("focal_gamma"))
        weight_correction = WeightCorrectionConfig.from_raw(raw.get("weight_correction"))

        return cls(
            source_id=int(source_id_raw) if source_id_raw is not None else None,
            source_name=str(raw["source_name"]),
            task=str(raw["task"]),
            num_classes=int(num_classes) if num_classes is not None else None,
            ml_mass=float(ml_mass) if ml_mass is not None else None,
            flat=flat,
            jagged=jagged,
            focal_gamma=focal_gamma_raw,
            weight_correction=weight_correction,
        )

    @classmethod
    def from_embedders(
        cls,
        embedders_cfg: Mapping[str, Mapping[str, Any]],
        inference_raw: Mapping[str, Any],
    ) -> InferenceConfig:
        """Build by inferring `flat`/`jagged` directly from a `model_conf.embedders` block."""
        flat, jagged = infer_modalities_from_embedders(
            embedders_cfg,
            modality_overrides=inference_raw.get("modality_overrides") or {},
        )

        if "source_name" not in inference_raw or "task" not in inference_raw:
            raise ValueError(
                "InferenceConfig.from_embedders requires `source_name` and `task` "
                "in the inference block (`source_id` is optional)."
            )

        num_classes = inference_raw.get("num_classes")
        ml_mass = inference_raw.get("ml_mass")
        source_id_raw = inference_raw.get("source_id")
        focal_gamma_raw = _parse_focal_gamma(inference_raw.get("focal_gamma"))
        weight_correction = WeightCorrectionConfig.from_raw(inference_raw.get("weight_correction"))

        return cls(
            source_id=int(source_id_raw) if source_id_raw is not None else None,
            source_name=str(inference_raw["source_name"]),
            task=str(inference_raw["task"]),
            num_classes=int(num_classes) if num_classes is not None else None,
            ml_mass=float(ml_mass) if ml_mass is not None else None,
            flat=flat,
            jagged=jagged,
            focal_gamma=focal_gamma_raw,
            weight_correction=weight_correction,
        )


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
       probabilities (softmax / sigmoid + optional focal correction).
    """

    _source_id_buffer: torch.Tensor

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

        # Resolve the id-keyed `source_id` (drives FiLM / additive `source_table`).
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
        gamma = self.cfg.focal_gamma

        if gamma is not None:
            if not math.isfinite(gamma) or gamma < 0.0:
                raise ValueError(
                    f"InferenceConfig.focal_gamma must be a finite non-negative float; got {gamma!r}.",
                )

        if n is None:
            if gamma is not None:
                raise ValueError(
                    "InferenceConfig.focal_gamma requires num_classes to be set: the "
                    "analytical posterior correction operates on probabilities, not raw logits.",
                )
            return logits

        if n > 2:
            probs = torch.softmax(logits, dim=-1)
        else:
            probs = torch.sigmoid(logits).squeeze(-1)

        # gamma==0 is the identity map (`focal_posterior_correction` already
        # detects this and short-circuits); skip the call to avoid an
        # unnecessary tracing op in ONNX export.
        if gamma is not None and gamma > 0.0:
            probs = focal_posterior_correction(probs, gamma=gamma)

        return probs

    def _run_backbone(self, *tensors: torch.Tensor) -> dict[str, torch.Tensor]:
        """Slice the ONNX inputs, pin the source, run the backbone, return the raw per-task dict.

        This is the shared input-handling path: `forward` (single-task) selects +
        activates one task from it; `MultiTaskInferenceWrapper.forward` returns it
        verbatim for the factorized composition. Keeping it here means both wrappers
        slice features identically and pin the same source_id with the same dynamic
        batch axis (`ref.shape[:1]`).
        """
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
        return self._activate(logits)


class MultiTaskInferenceWrapper(InferenceWrapper):
    """Like `InferenceWrapper`, but `forward` returns the FULL per-task dict (raw, no activation).

    The `FactorizedPosteriorWrapper` composition needs both the classifier and weight heads from
    one forward pass, so unlike the parent this does not select/activate a single task. Everything
    else (input slicing, pinned `source_id`, source-name resolution) is inherited; only the output
    differs. `cfg.task` is unused but still required by `InferenceConfig`.
    """

    def forward(self, *tensors: torch.Tensor) -> dict[str, torch.Tensor]:  # type: ignore[override]
        return self._run_backbone(*tensors)
