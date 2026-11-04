import argparse
import glob
import json
import os
import re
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

from seesawml.commands import Command
from seesawml.configuration import Configuration
from seesawml.inference.ml_mass import FixedMlMassInferenceWrapper, find_ml_mass_column_idx
from seesawml.inference.topk_model_average import CheckpointEnsemble
from seesawml.inference.wrapper import (
    InferenceConfig,
    InferenceJaggedModality,
    InferenceWrapper,
)
from seesawml.models.attention.attend import Attend, VarlenAttend
from seesawml.models.tasks.weight_head import WeightHead
from seesawml.models.tasks.weight_regression import MeanWeightRegressionTask
from seesawml.training.train import load_checkpoint
from seesawml.utils.helpers import get_commit_hash
from seesawml.utils.k_folding import KFolding
from seesawml.utils.logging import logger

_DEFAULT_OPSET: int = 17


def _jagged_input_name(m: InferenceJaggedModality) -> str:
    return m.onnx_input if m.onnx_input is not None else f"X_{m.modality}"


@dataclass
class ONNXMetadata:
    """Metadata to write alongside the exported ONNX graph for downstream users."""

    output: Literal["probabilities", "logits", "physical_posterior"]
    model_type: Literal["jagged"] = "jagged"
    commit_hash: str | None = None
    class_labels: dict[str, int] = field(default_factory=dict)
    feature_names: dict[str, list[str]] = field(default_factory=dict)
    max_objects: dict[str, int] | None = None
    training_yields: dict[str, float] | None = None
    source_name: str | None = None
    source_id: int | None = None
    task_name: str | None = None
    fold: int | None = None
    n_folds: int | None = None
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

        if self.fold is not None:
            out["fold"] = self.fold

        if self.n_folds is not None:
            out["n_folds"] = self.n_folds

        if self.max_objects is not None:
            out["max_objects"] = self.max_objects

        if self.training_yields is not None:
            out["training_yields"] = self.training_yields

        if self.weight_correction is not None:
            out["weight_correction"] = self.weight_correction

        return out


def _metadata_key(onnx_input_name: str) -> str:
    """Strip the `X_` prefix so metadata dict keys match what C++ reads."""
    return onnx_input_name.removeprefix("X_")


def _build_metadata(
    cfg: InferenceConfig,
    max_objects: dict[str, int],
    class_labels: dict[str, int] | None,
    training_yields: dict[str, float] | None = None,
    source_id: int | None = None,
    fold: int | None = None,
    n_folds: int | None = None,
    z_per_class: list[float] | None = None,
) -> ONNXMetadata:
    output: Literal["probabilities", "logits", "physical_posterior"]
    if cfg.num_classes is None:
        output = "logits"
    elif cfg.weight_task is not None:
        output = "physical_posterior"
    else:
        output = "probabilities"

    feature_names: dict[str, list[str]] = {}

    if cfg.flat:
        # the wrapper concatenates all flat modalities into one ONNX input
        flat_cols: list[str] = []
        for fm in cfg.flat:
            flat_cols.extend(fm.columns)

        feature_names[_metadata_key("X_events")] = flat_cols

    for jm in cfg.jagged:
        cols = list(jm.columns)
        if jm.valid_type_field is not None:
            cols.append(jm.valid_type_field)
        else:
            cols.append("valid")

        feature_names[_metadata_key(_jagged_input_name(jm))] = cols

    metadata_max_objects = {_metadata_key(k): v for k, v in max_objects.items()} if max_objects else None

    weight_correction: dict[str, Any] | None = None
    if cfg.weight_task is not None:
        weight_correction = {
            "method": "factorized_mean_weight",
            "classifier_task": cfg.task,
            "weight_task": cfg.weight_task,
            "composition_eps": cfg.composition_eps,
        }

        # the class means of the source, so that a consumer can take them back out of the physical posterior
        if z_per_class is not None:
            weight_correction["z_per_class"] = z_per_class

    return ONNXMetadata(
        output=output,
        commit_hash=get_commit_hash(),
        class_labels=dict(class_labels or {}),
        feature_names=feature_names,
        max_objects=metadata_max_objects,
        training_yields=training_yields,
        source_name=cfg.source_name,
        source_id=source_id,
        task_name=cfg.task,
        fold=fold,
        n_folds=n_folds,
        weight_correction=weight_correction,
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
        logger.info(f"Forced MATH-only SDP backend on {swapped} Attend module(s).")

    return swapped


def _register_expm1_symbolic(opset: int) -> None:
    """Teach the TorchScript exporter to lower `aten::expm1`, which it has no symbolic for."""

    def expm1(g: Any, x: torch._C.Value) -> torch._C.Value:
        one = g.op("Constant", value_t=torch.tensor(1.0))
        return g.op("Sub", g.op("Exp", x), one)

    torch.onnx.register_custom_op_symbolic("aten::expm1", expm1, opset)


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
        "pooling_config": getattr(backbone, "pooling_config", None),
    }

    if kwargs["attn_config"] is None:
        kwargs["embedding_dim"] = getattr(backbone, "embedding_dim", None)

    dense = cls(**{k: v for k, v in kwargs.items() if v is not None or k == "use_varlen"})

    missing, unexpected = dense.load_state_dict(backbone.state_dict(), strict=False)

    if missing:
        raise RuntimeError(f"Dense rebuild missing {len(missing)} weight(s) from the varlen state_dict.")

    if unexpected:
        logger.info(f"Dense rebuild discarded {len(unexpected)} varlen-only keys: {unexpected}.")

    dense.eval()
    return dense


def dense_backbone(backbone: nn.Module) -> nn.Module:
    """Return `backbone` on the dense SDP path, which reads padded `(B, N, F)` objects with a valid mask."""
    if not _is_varlen_backbone(backbone):
        return backbone

    logger.info("Backbone built on varlen attention, rebuilding with `use_varlen=False` for the dense SDP path.")
    device = next(backbone.parameters()).device
    return _rebuild_dense_for_export(backbone).to(device)


def swap_varlen_to_dense_sdp(wrapper: InferenceWrapper) -> bool:
    """Swap a varlen-built backbone to the dense SDP path in-place.

    The varlen path uses `VarlenAttend` (the flash-bias Triton kernel over
    packed `cu_seqlens` + `combined_perm`). The dense path uses regular
    `Attend` modules over `(B, N, F)` tensors with a boolean valid mask.
    The dense rebuild copies all trained weights and shares the same
    backbone class - only `use_varlen` flips. Returns `True` if a swap
    happened, `False` if the wrapper was already dense.

    Required for any consumer that feeds the backbone padded `(B, N, F)`
    tensors (ONNX export, columnar inference via `MLScoreProcessor`, etc.).
    """
    if not _is_varlen_backbone(wrapper.backbone):
        return False

    wrapper.backbone = dense_backbone(wrapper.backbone)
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
    fold : int
        Optional held-out fold of a cross validation.
    n_folds : int
        Optional number of folds `fold` was one of.
    config_yaml : str or pathlib.Path
        Optional path to the run's resolved `config.yaml` (written next to the
        checkpoint at train time). When it exists it is copied into each export
        bundle alongside the `.onnx` and `_metadata.json`.
    opset : int
        ONNX opset version to target.
    dummy_batch_size : int
        Trace-time batch dimension. The exported graph keeps axis 0 dynamic
        regardless, so this only affects tracing.
    wrapper : InferenceWrapper or None
        Exported instead of the default wrapper. Same inputs, one output tensor.
    output_name : str or None
        The name of the graph output, `logits` or `probs` by default.
    extra_metadata : Mapping[str, Any] or None
        Entries written into the metadata on top of the ones of the export.
    """

    def __init__(
        self,
        backbone: nn.Module,
        inference_cfg: InferenceConfig,
        output_dir: str | Path,
        composer_max_tokens: Mapping[str, int],
        class_labels: dict[str, int] | None = None,
        training_yields: dict[str, float] | None = None,
        fold: int | None = None,
        n_folds: int | None = None,
        config_yaml: str | Path | None = None,
        opset: int = _DEFAULT_OPSET,
        dummy_batch_size: int = 2,
        wrapper: InferenceWrapper | None = None,
        output_name: str | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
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
        self.fold = fold
        self.n_folds = n_folds

        if inference_cfg.weight_task is not None and inference_cfg.num_classes is None:
            raise ValueError("A composed export needs `num_classes: <K>`.")

        self.wrapper = wrapper if wrapper is not None else InferenceWrapper(backbone=backbone, cfg=inference_cfg)
        self.output_name = output_name
        self.extra_metadata = dict(extra_metadata or {})

        self._ml_mass_idx: int | None = None
        if inference_cfg.ml_mass is not None:
            self._ml_mass_idx = self._find_ml_mass_idx(inference_cfg)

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
            names.append("X_events")

        for jm in self.inference_cfg.jagged:
            names.append(_jagged_input_name(jm))

        return names

    def _output_name(self) -> str:
        if self.output_name is not None:
            return self.output_name

        return "logits" if self.inference_cfg.num_classes is None else "probs"

    def _dynamic_axes(self) -> dict[str, dict[int, str]]:
        axes: dict[str, dict[int, str]] = {}

        if self.inference_cfg.flat:
            # flat input has only batch dim 0 dynamic
            axes["X_events"] = {0: "batch"}

        for jm in self.inference_cfg.jagged:
            axes[_jagged_input_name(jm)] = {0: "batch", 1: f"max_{jm.modality}"}

        # output dims: batch is always dynamic; class dim is static
        axes[self._output_name()] = {0: "batch"}

        return axes

    def _source_z_per_class(self) -> list[float] | None:
        """The `Z_sk = E[W | s, k]` of the exported source, in class order, which the graph multiplies into the head.

        `None` without a composition, and for the MDN head, whose scale is `median|W|` and not a mean.
        """
        manager = self.wrapper.wbar_manager
        if manager is None or not isinstance(manager.head, MeanWeightRegressionTask):
            return None

        rows = manager.head.floor_scale_rows()
        if rows is None:
            raise RuntimeError(f"weight_task={self.inference_cfg.weight_task!r} carries no resolved Z.")

        # the row that the graph reads for the pinned source
        row = WeightHead.lookup_by_source(rows, self.wrapper._source_name_index, manager.head.floor_scale_valid_rows())

        return [float(z) for z in row[0].tolist()]

    def _make_dir(self, name: str) -> Path:
        """Create a fresh, timestamped directory under `output_dir` for this export."""
        bundle_dir = self.output_dir / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        return bundle_dir

    def _copy_config_yaml(self, bundle_dir: Path, name: str) -> None:
        """Copy the run's resolved `config.yaml` into the bundle, if it exists."""
        if self.config_yaml is None:
            return

        if not self.config_yaml.exists():
            logger.warning(f"No resolved config at {self.config_yaml}, skipping the config copy.")
            return

        dst = bundle_dir / f"{name}.yaml"
        shutil.copyfile(self.config_yaml, dst)
        logger.info(f"Wrote config: {dst}")
        return

    def export(self, name: str, timestamped: bool = True) -> Path:
        """Run torch.onnx.export and write the metadata + resolved config into a fresh dir.

        `timestamped=False` writes into `output_dir` itself, where the analysis reads the models. The files replace
        those of an earlier export only once they pass the torch/onnxruntime check.
        """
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

        swap_varlen_to_dense_sdp(self.wrapper)
        _force_math_sdp_backend(self.wrapper)
        _register_expm1_symbolic(self.opset)

        traced_module: nn.Module = self.wrapper
        if self._ml_mass_idx is not None:
            ml_mass = self.inference_cfg.ml_mass
            if ml_mass is None:
                raise RuntimeError("`_ml_mass_idx` resolved but `inference_cfg.ml_mass` is None.")

            logger.info(f"Setting mlmass column (idx={self._ml_mass_idx}) to {ml_mass} GeV.")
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

        metadata = _build_metadata(
            self.inference_cfg,
            max_objects=self.max_objects,
            class_labels=self.class_labels,
            training_yields=self.training_yields,
            source_id=int(self.wrapper._source_id_buffer),
            fold=self.fold,
            n_folds=self.n_folds,
            z_per_class=self._source_z_per_class(),
        )

        with metadata_path.open("w") as f:
            json.dump(metadata.to_dict() | self.extra_metadata, f, indent=2, sort_keys=True)

        logger.info(f"Wrote model: {onnx_path}")
        logger.info(f"Wrote metadata: {metadata_path}")

        self._copy_config_yaml(bundle_dir, name)

        self._verify_onnx_match(
            onnx_path=onnx_path,
            traced_module=traced_module,
            dummy_inputs=dummy_inputs,
            input_names=input_names,
            output_name=output_name,
        )

        if timestamped:
            return onnx_path

        for path in sorted(bundle_dir.iterdir()):
            path.replace(self.output_dir / path.name)

        bundle_dir.rmdir()
        logger.info(f"Moved the checked export into {self.output_dir}")

        return self.output_dir / onnx_path.name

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

        logger.info(f"Running ONNX export check with dummy batch (atol={atol}, rtol={rtol}).")
        inputs_summary = ", ".join(f"{name}: shape={arr.shape}" for name, arr in ort_inputs.items())
        logger.info(f"ONNX export checking inputs for {inputs_summary}")

        ort_out = sess.run([output_name], ort_inputs)[0]

        np.testing.assert_allclose(torch_out_np, ort_out, atol=atol, rtol=rtol)
        max_abs = float(np.max(np.abs(torch_out_np - ort_out)))
        logger.info(f"Torch/ONNX check passed on dummy batch (max abs diff = {max_abs:.3e}).")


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
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        type=str,
        default=None,
        help="Run directories or .ckpt files, glob patterns allowed (default: `backbone_config.checkpoint`).",
    )
    parser.add_argument(
        "--checkpoint",
        choices=["best", "last"],
        default="best",
        help="The checkpoint of a run directory: the best monitored value of the top-k files, or last.ckpt "
        "(default: best).",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        type=str,
        default=None,
        help="Sources to export, one graph each (default: `backbone_config.inference.source_name`).",
    )


def resolve_class_labels(model_conf: Any, task_name: str) -> dict[str, int]:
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

        yields: Any = getattr(task, "event_yields", None)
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


def resolve_checkpoint_k_folding(hparams: Any) -> KFolding | None:
    """The fold the checkpoint was trained on, from the `dataset_conf` it saved."""
    dataset_conf = hparams.get("dataset_conf", None)
    if dataset_conf is None:
        return None

    folding = KFolding.from_config(dataset_conf)

    return folding


def resolve_config_checkpoints(cfg: DictConfig) -> str:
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


def choose_checkpoint(run_dir: Path, training: DictConfig, choice: str) -> Path:
    """Return the `best` or the `last` checkpoint of a run directory."""
    if choice == "last":
        last = run_dir / "last.ckpt"
        if not last.is_file():
            raise FileNotFoundError(f"No last.ckpt in {run_dir}.")

        return last

    # the monitor and the file name of the ModelCheckpoint in training, see `get_callbacks`
    monitor = str(training.get("monitor", "val_metrics/loss"))
    monitor_mode = str(training.get("monitor_mode", "min"))
    pattern = re.compile(rf"_step=(\d+)_{re.escape(monitor.replace('/', '_'))}=(.+)\.ckpt$")

    candidates: list[tuple[float, int, Path]] = []
    for path in run_dir.glob("*.ckpt"):
        match = pattern.search(path.name)
        if match is None:
            continue

        value = float(match.group(2))
        if monitor_mode == "max":
            value = -value

        candidates.append((value, int(match.group(1)), path))

    if not candidates:
        raise FileNotFoundError(f"No checkpoint with a {monitor} value in {run_dir}.")

    # the earliest step wins a tie
    return min(candidates)[2]


def resolve_checkpoints(patterns: list[str], choice: str) -> list[Path]:
    """Expand the glob patterns into checkpoint files, with the `choice` checkpoint of each run directory."""
    checkpoints: list[Path] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"No run directory or checkpoint matches {pattern}.")

        for match in matches:
            path = Path(match)
            if path.is_dir():
                training = OmegaConf.load(path / "config.yaml").training_config.training
                path = choose_checkpoint(path, training, choice)
            elif path.suffix != ".ckpt":
                raise ValueError(f"{path} is not a run directory or a .ckpt file.")

            checkpoints.append(path)

    return checkpoints


def _onnx_export_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    config = Configuration.from_omegaconf(cfg)
    config.set_run_name()
    config.setup_dirs(verbose=False)

    if args.checkpoints is None:
        ckpt_paths = [Path(resolve_config_checkpoints(cfg))]
    else:
        ckpt_paths = resolve_checkpoints(args.checkpoints, args.checkpoint)

    if args.name is not None and len(ckpt_paths) > 1:
        raise ValueError(f"`--name` names the export of one checkpoint, got {len(ckpt_paths)} checkpoints.")

    found = f"Exporting {len(ckpt_paths)} checkpoints:"
    for ckpt_path in ckpt_paths:
        found += f"\n  {ckpt_path}"

    logger.info(found)

    inference_raw = OmegaConf.to_container(cfg.backbone_config.inference, resolve=True)
    if not isinstance(inference_raw, dict):
        raise RuntimeError("backbone_config.inference must be a mapping.")

    inference_dct: dict[str, Any] = {str(k): v for k, v in inference_raw.items()}

    sources: list[str] | None = args.sources
    if sources is None:
        source_name = inference_dct.get("source_name")
        if source_name is None:
            raise ValueError("Give `--sources` or `backbone_config.inference.source_name`.")

        sources = [str(source_name)]

    for ckpt_path in ckpt_paths:
        model = load_checkpoint(str(ckpt_path), disable_compile=True, disable_trackers=True)

        backbone = model.model
        if not isinstance(backbone, nn.Module):
            raise TypeError(f"Expected `model.model` to be an nn.Module backbone, got {type(backbone).__name__}.")

        model_conf = model.hparams.get("model_conf")
        if model_conf is None or "embedders" not in model_conf:
            raise RuntimeError("ONNX export requires `model.hparams.model_conf.embedders`.")

        embedders_raw = OmegaConf.to_container(model_conf.embedders, resolve=True)
        if not isinstance(embedders_raw, dict):
            raise RuntimeError("model_conf.embedders must be a mapping.")

        embedders_cfg: dict[str, dict[str, Any]] = {}
        for modality, embedder in embedders_raw.items():
            embedder_cfg: dict[str, Any] = {}
            if isinstance(embedder, dict):
                for key, value in embedder.items():
                    embedder_cfg[str(key)] = value

            embedders_cfg[str(modality)] = embedder_cfg

        composer_max_tokens: dict[str, int] = {}
        composer_cfg = model_conf.get("composer")
        if composer_cfg is not None:
            raw_max = composer_cfg.get("expected_max_tokens")
            if raw_max is not None:
                composer_max_tokens = {str(k): int(v) for k, v in raw_max.items()}

        output_dir = args.output_dir
        if output_dir is None:
            output_dir = str(ckpt_path.parent / "onnx")

        # the run directory names the exports of its checkpoint
        base_name = args.name if args.name is not None else ckpt_path.parent.name

        folding = resolve_checkpoint_k_folding(model.hparams)
        if folding is not None:
            logger.info(f"ONNX export: the checkpoint holds {folding.describe()}, writing it into the metadata.")

        config_yaml = ckpt_path.parent / "config.yaml"

        for source in sources:
            inference_cfg = InferenceConfig.from_embedders(embedders_cfg, inference_dct | {"source_name": source})

            if not composer_max_tokens and inference_cfg.jagged:
                raise RuntimeError("ONNX export requires `model_conf.composer.expected_max_tokens`.")

            label_task = inference_cfg.task

            name = f"{base_name}_{inference_cfg.source_name}_{label_task}"

            class_labels = resolve_class_labels(model_conf, label_task)
            if not class_labels and inference_cfg.num_classes is not None:
                logger.warning(
                    f"ONNX export: no `classes` list found for task {label_task!r} in "
                    "`model_conf.tasks` or `model_conf.classes`. Metadata `class_labels` will be empty."
                )

            training_yields = resolve_source_training_yields(backbone, inference_cfg.task, inference_cfg.source_name)
            if training_yields is not None:
                logger.info(f"ONNX export: writing MC training yields for source {inference_cfg.source_name!r}.")

            exporter = ONNXExporter(
                backbone=backbone,
                inference_cfg=inference_cfg,
                output_dir=output_dir,
                composer_max_tokens=composer_max_tokens,
                class_labels=class_labels,
                training_yields=training_yields,
                fold=folding.current_fold if folding is not None else None,
                n_folds=folding.n_folds if folding is not None else None,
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
