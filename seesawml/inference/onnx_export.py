import argparse
import json
import logging
import os
import shutil
import time
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnxruntime as ort
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.jit import TracerWarning

from seesawml.calibration.gamma import resolve_focal_gamma_from_blob
from seesawml.commands import Command
from seesawml.configuration import Configuration
from seesawml.inference.ml_mass import FixedMlMassInferenceWrapper, find_ml_mass_column_idx
from seesawml.inference.weight_correction import (
    DeployPhysicalPosterior,
    DeploySignalScore,
    resolve_export_weight_correction,
    weight_correction_metadata,
)
from seesawml.inference.wrapper import (
    InferenceConfig,
    InferenceJaggedModality,
    InferenceWrapper,
    MultiTaskInferenceWrapper,
    WeightCorrectionConfig,
)
from seesawml.models.attention.attend import Attend, VarlenAttend
from seesawml.inference.topk_model_average import CheckpointEnsemble
from seesawml.training.train import load_checkpoint
from seesawml.utils.helpers import get_commit_hash

_DEFAULT_OPSET: int = 17


def _flat_input_name(cfg: InferenceConfig) -> str:
    return "X_events" if cfg.jagged else "X"


def _jagged_input_name(m: InferenceJaggedModality) -> str:
    return m.onnx_input if m.onnx_input is not None else f"X_{m.modality}"


@dataclass
class ONNXMetadata:
    """Metadata to write alongside the exported ONNX graph for downstream users."""

    output: Literal["probabilities", "logits", "physical_posterior", "signal_score"]
    model_type: Literal["jagged"] = "jagged"
    commit_hash: str | None = None
    class_labels: dict[str, int] = field(default_factory=dict)
    feature_names: dict[str, list[str]] = field(default_factory=dict)
    max_objects: dict[str, int] | None = None
    training_yields: dict[str, float] | None = None
    source_name: str | None = None
    source_id: int | None = None
    task_name: str | None = None
    # Provenance for the factorized MC-weight correction baked into the graph. ``None``
    # for a raw / focal-corrected export. When set, a consumer can tell the composed
    # physical posterior (or signal score) from raw classifier probabilities, and can
    # read back the exact mode / Z / eps / head names the graph was built with. This
    # closes the provenance gap: the correction is no longer invisible in the sidecar.
    weight_correction: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "output": self.output,
            "model_type": self.model_type,
            "framework": "SeeSawML",
            "class_labels": self.class_labels,
            "feature_names": self.feature_names,
        }

        if self.commit_hash is not None:
            out["commit_hash"] = self.commit_hash

        if self.source_name is not None:
            out["source_name"] = self.source_name

        if self.source_id is not None:
            out["source_id"] = self.source_id

        if self.task_name is not None:
            out["task_name"] = self.task_name

        if self.max_objects is not None:
            out["max_objects"] = self.max_objects
        if self.weight_correction is not None:
            out["weight_correction"] = self.weight_correction

        if self.training_yields is not None:
            out["training_yields"] = self.training_yields

        return out


def _metadata_key(onnx_input_name: str) -> str:
    """Strip the `X_` prefix so metadata dict keys match what C++ reads."""
    return onnx_input_name.removeprefix("X_")


def _build_metadata(
    cfg: InferenceConfig,
    max_objects: dict[str, int],
    class_labels: dict[str, int] | None,
    output_override: Literal["probabilities", "logits", "physical_posterior", "signal_score"] | None = None,
    weight_correction: dict[str, Any] | None = None,
    training_yields: dict[str, float] | None = None,
    source_id: int | None = None,
) -> ONNXMetadata:
    output: Literal["probabilities", "logits", "physical_posterior", "signal_score"]
    if output_override is not None:
        output = output_override
    else:
        output = "probabilities" if cfg.num_classes is not None else "logits"

    feature_names: dict[str, list[str]] = {}

    if cfg.flat:
        # the wrapper concatenates all flat modalities into one ONNX input
        flat_cols: list[str] = []
        for fm in cfg.flat:
            flat_cols.extend(fm.columns)

        feature_names[_metadata_key(_flat_input_name(cfg))] = flat_cols

    for jm in cfg.jagged:
        cols = list(jm.columns)
        if jm.valid_type_field is not None:
            cols.append(jm.valid_type_field)
        else:
            cols.append("valid")

        feature_names[_metadata_key(_jagged_input_name(jm))] = cols

    metadata_max_objects = {_metadata_key(k): v for k, v in max_objects.items()} if max_objects else None

    return ONNXMetadata(
        output=output,
        commit_hash=get_commit_hash(),
        class_labels=dict(class_labels or {}),
        feature_names=feature_names,
        max_objects=metadata_max_objects,
        weight_correction=weight_correction,
        training_yields=training_yields,
        source_name=cfg.source_name,
        source_id=source_id,
        task_name=cfg.task,
    )


def _resolve_max_objects(
    cfg: InferenceConfig,
    composer_max_tokens: Mapping[str, int],
) -> dict[str, int]:
    """Per-jagged-input padding dim, sourced from `composer.expected_max_tokens`."""
    if not cfg.jagged:
        return {}

    out: dict[str, int] = {}
    for jm in cfg.jagged:
        if jm.modality not in composer_max_tokens:
            raise KeyError(f"`composer.expected_max_tokens` has no entry for jagged modality {jm.modality!r}.")

        out[_jagged_input_name(jm)] = int(composer_max_tokens[jm.modality])

    return out


def _build_dummy_inputs(
    cfg: InferenceConfig,
    max_objects: dict[str, int],
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    """Trace-time dummy inputs matching the wrapper's `forward(X, *Xs)` signature."""
    inputs: list[torch.Tensor] = []

    if cfg.flat:
        n_flat = sum(len(fm.columns) for fm in cfg.flat)
        inputs.append(torch.randn(batch_size, n_flat, device=device))

    for jm in cfg.jagged:
        n_max = max_objects[_jagged_input_name(jm)]
        n_feat = len(jm.columns)
        # last column is the type field (or a boolean valid mask)
        x = torch.randn(batch_size, n_max, n_feat + 1, device=device)
        if jm.valid_type_values is not None:
            # write a value the keep-mask will accept so the dummy trace activates
            # the same code path as the real inference
            x[..., -1] = float(jm.valid_type_values[0])
        else:
            x[..., -1] = 1.0

        inputs.append(x)

    return tuple(inputs)


def _force_math_sdp_backend(model: nn.Module) -> int:
    """Swap every active SDP-backed `Attend` module to the MATH-only backend."""
    swapped = 0
    for module in model.modules():
        if isinstance(module, Attend) and module.use_sdp:
            module._setup_sdp_attention({"enable_math": True})
            swapped += 1

    if swapped > 0:
        logging.info(f"Forced MATH-only SDP backend on {swapped} Attend module(s).")

    return swapped


def _is_varlen_backbone(backbone: nn.Module) -> bool:
    """True if the backbone's encoder runs through the packed varlen kernel (`VarlenAttend`)."""
    if getattr(backbone, "use_varlen", False):
        return True
    return any(isinstance(m, VarlenAttend) for m in backbone.modules())


def _rebuild_dense_for_export(backbone: nn.Module) -> nn.Module:
    """Reconstruct `backbone` with `use_varlen=False` and copy the trained weights."""
    # an ensemble delegates backbone attributes to its first member
    if isinstance(backbone, CheckpointEnsemble):
        members = [_rebuild_dense_for_export(member) for member in backbone.models]
        return CheckpointEnsemble(members, mode=backbone.mode)

    cls = type(backbone)
    kwargs: dict[str, Any] = {
        "tasks": list(getattr(backbone, "tasks", [])),
        "attn_config": getattr(backbone, "attn_config", None),
        "model_config": getattr(backbone, "model_config", None),
        "composer": getattr(backbone, "composer", None),
        "stream_fuser": getattr(backbone, "stream_fuser", None),
        "use_varlen": False,
        "source_conditioning_config": getattr(backbone, "source_conditioning_config", None),
        "moe_config": getattr(backbone, "moe_config", None),
        "source_film_config": getattr(backbone, "source_film_config", None),
        "pooling_config": getattr(backbone, "pooling_config", None),
    }

    if kwargs["attn_config"] is None:
        kwargs["embedding_dim"] = getattr(backbone, "embedding_dim", None)

    dense = cls(**{k: v for k, v in kwargs.items() if v is not None or k == "use_varlen"})

    missing, unexpected = dense.load_state_dict(backbone.state_dict(), strict=False)

    if missing:
        raise RuntimeError(
            f"Dense rebuild missing {len(missing)} weight(s) from the varlen state_dict; these would ship "
            f"at random init. Names: {missing}. Likely cause: a parameter was renamed/added on the dense "
            "side without a corresponding entry in the varlen backbone, or the backbone constructor "
            "kwargs in `_rebuild_dense_for_export` are missing a config field."
        )

    if unexpected:
        logging.info(f"Dense rebuild discarded {len(unexpected)} varlen-only keys: {unexpected}")

    dense.eval()
    return dense


def swap_varlen_to_dense_sdp(wrapper: InferenceWrapper) -> bool:
    """Swap a varlen-built backbone to the dense SDP path in-place.

    The varlen path uses `VarlenAttend` (the flash-bias Triton kernel over
    packed `cu_seqlens` + `combined_perm`); the dense path uses regular
    `Attend` modules over `(B, N, F)` tensors with a boolean valid mask.
    The dense rebuild copies all trained weights and shares the same
    backbone class - only `use_varlen` flips. Returns `True` if a swap
    happened, `False` if the wrapper was already dense.

    Required for any consumer that feeds the backbone padded `(B, N, F)`
    tensors (ONNX export, columnar inference via `MLScoreProcessor`, etc.).
    """
    if not _is_varlen_backbone(wrapper.backbone):
        return False

    logging.info("Backbone built on varlen attention, rebuilding with `use_varlen=False` for the dense SDP path.")
    wrapper.backbone = _rebuild_dense_for_export(wrapper.backbone)
    return True


class ONNXExporter:
    """Export a `Backbone` as a single-source / single-task ONNX graph.

    Parameters
    ----------
    backbone : nn.Module
        Trained `nn.Module` whose `forward(batch, source_ids, source_name)`
        returns `dict[task_name, Tensor]`.
    inference_cfg : InferenceConfig
        `InferenceConfig` describing how the wrapper transforms ONNX inputs
        into the backbone's expected batch dict.
    output_dir : str or Path
        Directory the `.onnx` and `_metadata.json` files land in.
    composer_max_tokens : Mapping[str, int]
        Per-modality token budget (`{modality: max_N}`), sourced from
        `model_conf.composer.expected_max_tokens` so export reuses the
        same padding dim the model was trained against. The CLI pulls
        this automatically from the loaded checkpoint.
    class_labels : dict[str, int]
        Optional `{class_name: index}` map written into the metadata. C++
        consumers use it to print human-readable class names alongside
        per-class scores.
    training_yields : dict[str, dict[str, float]]
        Optional per-source `{class_name: sum_w}` MC training yields, written
        into the metadata under `training_yields` when present.
    config_yaml : str or pathlib.Path
        Optional path to the run's resolved `config.yaml` (written next to the
        checkpoint at train time). When it exists it is copied into each export
        bundle alongside the `.onnx` and `_metadata.json`.
    opset : int
        ONNX opset version to target.
    dummy_batch_size : int
        Trace-time batch dimension. The exported graph keeps axis 0 dynamic
        regardless, so this only affects tracing.
    signal_mask : list[bool] | None
        When the factorized MC-weight correction is enabled, optionally reduce the
        composed posterior to a 1-D signal score by summing the flagged (length-``K``)
        columns (exports :class:`DeploySignalScore` instead of the full ``(B, K)``
        :class:`DeployPhysicalPosterior`). Ignored when no `weight_correction` is set.

    Notes
    -----
    When `inference_cfg.weight_correction` is enabled, the exported graph is the
    **composed physical posterior** (or signal score): the wrapper is a
    :class:`~seesawml.inference.wrapper.MultiTaskInferenceWrapper` and the traced module
    is a :class:`DeployPhysicalPosterior` / :class:`DeploySignalScore`. The ONNX input is
    still features-only (no MC weight, no label); the weight head is internal to the graph.
    `inference_cfg.weight_correction.z_per_class` must already be resolved (the CLI fills
    it from the checkpoint blob when omitted).
    """

    def __init__(
        self,
        backbone: nn.Module,
        inference_cfg: InferenceConfig,
        output_dir: str | Path,
        composer_max_tokens: Mapping[str, int],
        class_labels: dict[str, int] | None = None,
        training_yields: dict[str, float] | None = None,
        config_yaml: str | Path | None = None,
        opset: int = _DEFAULT_OPSET,
        dummy_batch_size: int = 2,
        signal_mask: list[bool] | None = None,
    ) -> None:
        self.backbone = backbone
        self.inference_cfg = inference_cfg
        self.output_dir = Path(output_dir)
        self.config_yaml = Path(config_yaml) if config_yaml is not None else None
        self.opset = int(opset)
        self.dummy_batch_size = int(dummy_batch_size)

        self.max_objects: dict[str, int] = _resolve_max_objects(inference_cfg, composer_max_tokens)
        self.class_labels = dict(class_labels or {})
        self.training_yields = training_yields

        wc = inference_cfg.weight_correction
        self._weight_correction: WeightCorrectionConfig | None = wc
        self._deploy_module: nn.Module | None = None
        # output kind drives the output tensor name + metadata `output` field
        self._output_kind: Literal["probabilities", "logits", "physical_posterior", "signal_score"]

        if self._weight_correction is not None:
            self.wrapper: InferenceWrapper = MultiTaskInferenceWrapper(backbone=backbone, cfg=inference_cfg)
        else:
            self.wrapper = InferenceWrapper(backbone=backbone, cfg=inference_cfg)
            self._output_kind = "probabilities" if inference_cfg.num_classes is not None else "logits"

        self._ml_mass_idx: int | None = None
        if inference_cfg.ml_mass is not None:
            if self._weight_correction is not None:
                # ml_mass overwrites a flat column before slicing; composing it with the
                # multitask deploy graph is untested for v1, so refuse it loudly rather
                # than risk a silently-wrong nested override.
                raise ValueError(
                    "ONNXExporter: `ml_mass` together with `weight_correction` is not supported in v1 "
                    "(the parametric-mass override composed with the factorized deploy graph is untested). "
                    "Export the composed posterior without `ml_mass`, or the parametric model without the "
                    "weight correction."
                )
            self._ml_mass_idx = self._find_ml_mass_idx(inference_cfg)

        if self._weight_correction is not None:
            self._build_deploy_module(signal_mask)

    def _build_deploy_module(self, signal_mask: list[bool] | None) -> None:
        """Construct the composed deploy module (posterior or signal score)."""
        wc = self._weight_correction
        assert wc is not None  # guarded by caller

        if wc.z_per_class is None:
            raise ValueError(
                "ONNXExporter: weight_correction is enabled but `z_per_class` is unresolved (None). "
                "The CLI resolves it from the checkpoint blob via `resolve_z_per_class_from_blob`; when "
                "constructing the exporter directly, pass the per-class Z explicitly on the config."
            )

        inner = self.wrapper
        if not isinstance(inner, MultiTaskInferenceWrapper):
            raise TypeError("ONNXExporter: composed export requires a MultiTaskInferenceWrapper.")

        if signal_mask is not None:
            self._deploy_module = DeploySignalScore(inner, wc, list(wc.z_per_class), signal_mask)
            self._output_kind = "signal_score"
        else:
            self._deploy_module = DeployPhysicalPosterior(inner, wc, list(wc.z_per_class))
            self._output_kind = "physical_posterior"

    @staticmethod
    def _find_ml_mass_idx(cfg: InferenceConfig) -> int:
        """Locate the `mlmass` column in the concatenated flat X (raises on misconfig)."""
        if not cfg.flat:
            raise ValueError(
                "InferenceConfig.ml_mass is set but no flat modalities are configured; the wrapper has no "
                "flat `X` tensor to override."
            )

        flat_columns: list[str] = []
        for fm in cfg.flat:
            flat_columns.extend(fm.columns)

        idx = find_ml_mass_column_idx(flat_columns)
        if idx is None:
            raise ValueError(
                "InferenceConfig.ml_mass is set but no flat column named `mlmass` (case-insensitive substring) "
                f"was found among the configured flat columns: {flat_columns}."
            )

        return idx

    def _input_names(self) -> list[str]:
        names: list[str] = []
        if self.inference_cfg.flat:
            names.append(_flat_input_name(self.inference_cfg))

        for jm in self.inference_cfg.jagged:
            names.append(_jagged_input_name(jm))

        return names

    def _output_name(self) -> str:
        if self._output_kind == "signal_score":
            return "score"
        if self._output_kind == "logits":
            return "logits"
        # both "probabilities" (raw softmax/sigmoid) and "physical_posterior" (composed)
        # are probability vectors the C++ side reads from the same "probs" tensor.
        return "probs"

    def _dynamic_axes(self) -> dict[str, dict[int, str]]:
        axes: dict[str, dict[int, str]] = {}

        if self.inference_cfg.flat:
            # flat input has only batch dim 0 dynamic
            axes[_flat_input_name(self.inference_cfg)] = {0: "batch"}

        for jm in self.inference_cfg.jagged:
            axes[_jagged_input_name(jm)] = {0: "batch", 1: f"max_{jm.modality}"}

        # output dims: batch is always dynamic; class dim is static
        axes[self._output_name()] = {0: "batch"}

        return axes

    def _make_dir(self, name: str) -> Path:
        """Create a fresh, timestamped directory under `output_dir` for this export."""
        bundle_dir = self.output_dir / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        return bundle_dir

    def _copy_config_yaml(self, bundle_dir: Path, name: str) -> None:
        """Copy the run's resolved `config.yaml` into the bundle, if it exists."""
        if self.config_yaml is None:
            return None

        if not self.config_yaml.exists():
            logging.warning(f"No resolved config at {self.config_yaml}, skipping the config copy.")
            return None

        dst = bundle_dir / f"{name}.yaml"
        shutil.copyfile(self.config_yaml, dst)
        logging.info(f"Wrote config: {dst}")
        return None

    def export(self, name: str) -> Path:
        """Run torch.onnx.export and write the metadata + resolved config into a fresh dir."""
        bundle_dir = self._make_dir(name)
        onnx_path = bundle_dir / f"{name}.onnx"
        metadata_path = bundle_dir / f"{name}_metadata.json"

        self.wrapper.eval()
        device = (
            next(self.wrapper.parameters()).device
            if any(True for _ in self.wrapper.parameters())
            else torch.device("cpu")
        )

        dummy_inputs = _build_dummy_inputs(
            self.inference_cfg,
            self.max_objects,
            batch_size=self.dummy_batch_size,
            device=device,
        )

        # `swap_varlen_to_dense_sdp` reassigns `self.wrapper.backbone` in place; the
        # deploy module (when present) holds the SAME wrapper as its `inner`, so the
        # dense rebuild propagates without rewiring.
        swap_varlen_to_dense_sdp(self.wrapper)
        _force_math_sdp_backend(self.wrapper)

        # The composed deploy module wraps `self.wrapper`; trace it instead so the
        # graph output is the physical posterior / signal score (still features-only in).
        traced_module: nn.Module = self._deploy_module if self._deploy_module is not None else self.wrapper
        if self._deploy_module is not None:
            traced_module.eval()

        if self._ml_mass_idx is not None:
            ml_mass = self.inference_cfg.ml_mass
            if ml_mass is None:
                raise RuntimeError("`_ml_mass_idx` resolved but `inference_cfg.ml_mass` is None.")

            logging.info(f"Setting mlmass column (idx={self._ml_mass_idx}) to {ml_mass} GeV.")
            traced_module = FixedMlMassInferenceWrapper(
                inner=self.wrapper,
                ml_mass_feature_idx=self._ml_mass_idx,
                ml_mass=ml_mass,
            )
            traced_module.eval()

        input_names = self._input_names()
        output_name = self._output_name()
        dynamic_axes = self._dynamic_axes()

        with torch.inference_mode(), warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=TracerWarning)
            torch.onnx.export(
                traced_module,
                dummy_inputs,
                str(onnx_path),
                input_names=input_names,
                output_names=[output_name],
                dynamic_axes=dynamic_axes,
                opset_version=self.opset,
                do_constant_folding=True,
                dynamo=False,
            )

        weight_correction_md: dict[str, Any] | None = None
        if self._weight_correction is not None and self._weight_correction.z_per_class is not None:
            weight_correction_md = weight_correction_metadata(
                self._weight_correction, self._weight_correction.z_per_class
            )

        metadata = _build_metadata(
            self.inference_cfg,
            max_objects=self.max_objects,
            class_labels=self.class_labels,
            output_override=self._output_kind,
            weight_correction=weight_correction_md,
            training_yields=self.training_yields,
            source_id=int(self.wrapper._source_id_buffer),
        )

        with metadata_path.open("w") as f:
            json.dump(metadata.to_dict(), f, indent=2, sort_keys=True)

        logging.info(f"Wrote model: {onnx_path}")
        logging.info(f"Wrote metadata: {metadata_path}")

        self._copy_config_yaml(bundle_dir, name)

        self._verify_onnx_match(
            onnx_path=onnx_path,
            traced_module=traced_module,
            dummy_inputs=dummy_inputs,
            input_names=input_names,
            output_name=output_name,
        )

        return onnx_path

    @staticmethod
    def _verify_onnx_match(
        onnx_path: Path,
        traced_module: nn.Module,
        dummy_inputs: tuple[torch.Tensor, ...],
        input_names: list[str],
        output_name: str,
        atol: float = 1e-4,
        rtol: float = 1e-3,
    ) -> None:
        """Run torch and onnxruntime on the same dummy batch and assert outputs match."""
        with torch.inference_mode():
            torch_out = traced_module(*dummy_inputs)

        if not isinstance(torch_out, torch.Tensor):
            raise RuntimeError(f"Expected traced module to return a single Tensor, got {type(torch_out).__name__}.")

        torch_out_np = torch_out.detach().cpu().numpy()

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

        ort_inputs = {name: t.detach().cpu().numpy() for name, t in zip(input_names, dummy_inputs, strict=True)}

        logging.info(f"Running ONNX export check with dummy batch (atol={atol}, rtol={rtol}).")
        inputs_summary = ", ".join(f"{name}: shape={arr.shape}" for name, arr in ort_inputs.items())
        logging.info(f"ONNX export checking inputs for {inputs_summary}")

        ort_out = sess.run([output_name], ort_inputs)[0]

        np.testing.assert_allclose(torch_out_np, ort_out, atol=atol, rtol=rtol)
        max_abs = float(np.max(np.abs(torch_out_np - ort_out)))
        logging.info(f"Torch/ONNX check passed on dummy batch (max abs diff = {max_abs:.3e}).")


def _onnx_export_add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-o",
        "--output-dir",
        type=str,
        default=None,
        help="Directory to write `<name>.onnx` and `<name>_metadata.json` (default: `<checkpoint.save_path>/onnx`).",
    )
    parser.add_argument(
        "-n",
        "--name",
        type=str,
        default=None,
        help="Base name of the exported files.",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=_DEFAULT_OPSET,
        help="ONNX opset version.",
    )


def _resolve_class_labels(model_conf: Any, task_name: str) -> dict[str, int]:
    """Pull the ordered class-name list for `task_name` from `model_conf` and return `{name: idx}`.

    Prefers a per-task `classes` block under `model_conf.tasks[*]` (matched by `task_name` or `name`),
    then falls back to the global `model_conf.classes` that `unified._build_unified_module` already
    propagates as the builder-level fallback. Returns `{}` when neither is set.
    """
    classes_raw: Any = None

    tasks_block = model_conf.get("tasks") if hasattr(model_conf, "get") else None
    if tasks_block is not None:
        for entry in tasks_block:
            if not hasattr(entry, "get"):
                continue
            entry_name = entry.get("task_name") or entry.get("name")
            if entry_name is not None and str(entry_name) == task_name:
                classes_raw = entry.get("classes")
                break

    if classes_raw is None and hasattr(model_conf, "get"):
        classes_raw = model_conf.get("classes")

    if classes_raw is None:
        return {}

    if OmegaConf.is_config(classes_raw):
        classes_raw = OmegaConf.to_container(classes_raw, resolve=True)

    if not isinstance(classes_raw, list):
        raise RuntimeError(f"`classes` for task {task_name!r} must be a list, got {type(classes_raw).__name__}.")

    return {str(name): idx for idx, name in enumerate(classes_raw)}


def resolve_training_yields(backbone: nn.Module, task_name: str) -> dict[str, dict[str, float]] | None:
    """Pull per-source-class MC training yields off the exported task, if it exposes them.

    Only `ClassificationTask` carries `event_yields` (the per-source `{class: sum_w}`
    map populated from the MC-weights pickles at training time). Returns `None` when
    the task is missing, has no yields, or is a different task type.
    """
    tasks = getattr(backbone, "tasks", None) or []
    for task in tasks:
        if getattr(task, "name", None) != task_name:
            continue

        yields = getattr(task, "event_yields", None)
        if not yields:
            return None

        if OmegaConf.is_config(yields):
            yields = OmegaConf.to_container(yields, resolve=True)

        return yields

    return None


def resolve_source_training_yields(backbone: nn.Module, task_name: str, source_name: str) -> dict[str, float] | None:
    """Resolve the per-class MC training yields for a single `source_name`."""
    all_yields = resolve_training_yields(backbone, task_name)
    if not all_yields:
        return None

    if source_name not in all_yields:
        raise KeyError(f"source_name={source_name!r} has no training yields (known sources: {sorted(all_yields)}).")

    return {str(k): float(v) for k, v in all_yields[source_name].items()}


def _resolve_checkpoint_path(cfg: DictConfig) -> str:
    backbone_cfg = cfg.backbone_config
    if "checkpoint" not in backbone_cfg:
        raise RuntimeError("backbone_config.checkpoint is required to locate the model state dict.")

    save_path = backbone_cfg.checkpoint.get("save_path")
    if not save_path:
        save_path = os.environ.get("ANALYSIS_ML_MODELS_DIR")
        if not save_path:
            raise RuntimeError("backbone_config.checkpoint.save_path is null and ANALYSIS_ML_MODELS_DIR is not set.")

    load_name = backbone_cfg.checkpoint.get("load")
    if not load_name:
        raise RuntimeError("backbone_config.checkpoint.load must point to a checkpoint filename for ONNX export.")

    return str(Path(save_path) / load_name)


def _onnx_export_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    config = Configuration.from_omegaconf(cfg)
    config.set_run_name()
    config.setup_dirs(verbose=False)

    ckpt_path = _resolve_checkpoint_path(cfg)
    # Pre-load the raw blob so we can read the optional ``calibration`` payload
    # (written by `seesawml.calibration.calibrate`). `load_checkpoint` discards
    # it as it parses the blob into a `UnifiedLightningModule`.
    ckpt_blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = load_checkpoint(ckpt_path, disable_compile=True)

    backbone = model.model
    if not isinstance(backbone, nn.Module):
        raise TypeError(f"Expected `model.model` to be an nn.Module backbone, got {type(backbone).__name__}.")

    inference_raw = OmegaConf.to_container(cfg.backbone_config.inference, resolve=True)
    if not isinstance(inference_raw, dict):
        raise RuntimeError("backbone_config.inference must be a mapping.")

    inference_dct: dict[str, Any] = {str(k): v for k, v in inference_raw.items()}

    model_conf = model.hparams.get("model_conf")
    if model_conf is None or "embedders" not in model_conf:
        raise RuntimeError("ONNX export requires `model.hparams.model_conf.embedders`.")

    embedders_raw = OmegaConf.to_container(model_conf.embedders, resolve=True)
    if not isinstance(embedders_raw, dict):
        raise RuntimeError("model_conf.embedders must be a mapping.")

    embedders_cfg: dict[str, dict[str, Any]] = {
        str(k): {str(kk): vv for kk, vv in v.items()} if isinstance(v, dict) else {} for k, v in embedders_raw.items()
    }

    inference_cfg = InferenceConfig.from_embedders(embedders_cfg, inference_dct)

    # Auto-detect the analytical focal-loss posterior correction gamma when the
    # export YAML didn't pin it. Checks the checkpoint's `calibration` payload
    # first (set by `calibrate.py`), then falls back to the training config's
    # `loss.loss_params.gamma` if `loss.focal_calibration: true` was set. An
    # explicit `inference.focal_gamma` in the export YAML always wins.
    wc_enabled = inference_cfg.weight_correction is not None
    if wc_enabled:
        # Skip focal auto-detection: the correction and focal are mutually exclusive, so a stale
        # training-config gamma must not silently set focal_gamma here.
        resolve_export_weight_correction(inference_cfg, ckpt_blob)
    else:
        resolved_gamma = resolve_focal_gamma_from_blob(ckpt_blob, override=inference_cfg.focal_gamma)
        if resolved_gamma is not None and inference_cfg.focal_gamma is None:
            logging.info(
                f"ONNX export: auto-detected focal_gamma={resolved_gamma} from checkpoint. "
                "Set `backbone_config.inference.focal_gamma` to override.",
            )
            inference_cfg.focal_gamma = resolved_gamma

    composer_max_tokens: dict[str, int] = {}
    composer_cfg = model_conf.get("composer")
    if composer_cfg is not None:
        raw_max = composer_cfg.get("expected_max_tokens")
        if raw_max is not None:
            composer_max_tokens = {str(k): int(v) for k, v in raw_max.items()}

    if not composer_max_tokens and inference_cfg.jagged:
        raise RuntimeError("ONNX export requires `model_conf.composer.expected_max_tokens`.")

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = str(Path(ckpt_path).parent / "onnx")

    name = args.name
    if name is None:
        run_name = cfg.experiment_config.get("run_name") if "experiment_config" in cfg else None
        name = run_name or Path(ckpt_path).stem

    # For a composed export the K output columns are the *classifier* task's classes, so
    # the human-readable labels (and the file-name suffix) come from `classifier_task`.
    label_task = (
        str(inference_cfg.weight_correction.classifier_task)
        if wc_enabled and inference_cfg.weight_correction is not None
        else inference_cfg.task
    )

    name = f"{name}_{inference_cfg.source_name}_{label_task}"

    class_labels = _resolve_class_labels(model_conf, label_task)
    if not class_labels and (inference_cfg.num_classes is not None or wc_enabled):
        logging.warning(
            f"ONNX export: no `classes` list found for task {label_task!r} in "
            "`model_conf.tasks` or `model_conf.classes`. Metadata `class_labels` will be empty."
        )

    training_yields = resolve_source_training_yields(backbone, inference_cfg.task, inference_cfg.source_name)
    if training_yields is not None:
        logging.info(f"ONNX export: writing MC training yields for source {inference_cfg.source_name!r}.")

    config_yaml = Path(ckpt_path).parent / "config.yaml"

    exporter = ONNXExporter(
        backbone=backbone,
        inference_cfg=inference_cfg,
        output_dir=output_dir,
        composer_max_tokens=composer_max_tokens,
        class_labels=class_labels,
        training_yields=training_yields,
        config_yaml=config_yaml,
        opset=args.opset,
    )
    exporter.export(name)


onnx_export = Command(
    name="onnx-export",
    help="Export a trained Backbone as a single-source / single-task ONNX graph.",
    add_args=_onnx_export_add_args,
    run=_onnx_export_run,
)
