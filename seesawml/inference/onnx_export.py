import argparse
import glob
import json
import os
import re
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import onnxruntime as ort
import torch
from f9columnar.ml.sources import SourcesConfigBuilder
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.jit import TracerWarning

from seesawml.commands import Command
from seesawml.configuration import Configuration
from seesawml.inference.ml_mass import FixedMlMassInferenceWrapper
from seesawml.inference.wrapper import InferenceConfig, InferenceWrapper
from seesawml.models.attention.attend import Attend
from seesawml.models.embeddings.scaler import select_source_fields
from seesawml.models.tasks.weight_head import WeightHead
from seesawml.training.train import load_checkpoint
from seesawml.utils.helpers import get_commit_hash
from seesawml.utils.k_folding import KFolding
from seesawml.utils.logging import logger

DEFAULT_OPSET: int = 17
EVENT_INPUT = "event_features"


def object_input_name(modality: str) -> str:
    """Return the name of the graph input of the objects `modality`, for example `jet_features` for `jets`."""
    return f"{modality.removesuffix('s')}_features"


def graph_inputs(cfg: InferenceConfig) -> dict[str, list[str]]:
    """Return the columns of each graph input, keyed by its name, in the order of the graph."""
    inputs: dict[str, list[str]] = {}
    if cfg.flat:
        inputs[EVENT_INPUT] = []
        for modality in cfg.flat:
            inputs[EVENT_INPUT].extend(modality.columns)

    for modality in cfg.jagged:
        inputs[object_input_name(modality.modality)] = modality.columns

    return inputs


def _build_metadata(
    cfg: InferenceConfig,
    max_objects: dict[str, int],
    class_labels: dict[str, int],
    source_id: int,
    training_yields: dict[str, float] | None = None,
    fold: int | None = None,
    n_folds: int | None = None,
    z_per_class: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Return the metadata written next to the graph, without the entries that do not apply to it."""
    output = "probabilities"
    if cfg.num_classes is None:
        output = "logits"
    elif cfg.weight_task is not None:
        output = "physical_posterior"

    metadata: dict[str, Any] = {
        "output": output,
        "model_type": "jagged",
        "framework": "SeeSawML",
        "class_labels": class_labels,
        "feature_names": graph_inputs(cfg),
        "source_name": cfg.source_name,
        "source_id": source_id,
        "task_name": cfg.task,
    }
    optional = {
        "commit_hash": get_commit_hash(),
        "max_objects": max_objects or None,
        "training_yields": training_yields,
        "z_per_class": z_per_class,
        "fold": fold,
        "n_folds": n_folds,
    }

    for key, value in optional.items():
        if value is not None:
            metadata[key] = value

    return metadata


def _event_inputs(
    inputs: Mapping[str, list[str]],
    counts: Mapping[str, int],
    generator: torch.Generator,
) -> tuple[torch.Tensor, ...]:
    """Return random `inputs` of one event, with `counts[name]` objects in each object input."""
    tensors: list[torch.Tensor] = []
    for name, columns in inputs.items():
        rows = 1 if name == EVENT_INPUT else counts[name]
        # uniform in [0, 1), where the log and square-root transforms stay finite
        tensors.append(torch.rand(rows, len(columns), generator=generator))

    return tuple(tensors)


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


class ONNXExporter:
    """Export a `Backbone` as the ONNX graph of one source and one task, with the interface of a SALT graph.

    The graph reads one event, as TNAnalysis runs it: `event_features` is `(1, F)` and each object input is `(n, F)`
    with a dynamic `n >= 0`, named by `object_input_name`. It gives one 0-d output per class, named by the class.

    Parameters
    ----------
    backbone : nn.Module
        Trained `nn.Module` whose `forward(batch)` returns `dict[task_name, Tensor]`.
    inference_cfg : InferenceConfig
        `InferenceConfig` describing how the wrapper transforms ONNX inputs
        into the batch of the backbone.
    output_dir : str or Path
        Directory the `.onnx` and `_metadata.json` files land in.
    composer_max_tokens : Mapping[str, int]
        Per-modality object cap (`{modality: max_N}`), sourced from
        `model_conf.composer.expected_max_tokens` and written into the
        metadata as `max_objects`: TNAnalysis keeps at most this many
        objects of each input. A modality without a cap gets all the
        selected objects. The CLI pulls this automatically from the
        loaded checkpoint.
    class_labels : dict[str, int]
        The `{class_name: index}` map, written into the metadata. Its names, in index order, name the outputs.
    training_yields : dict[str, float]
        Optional `{class_name: sum_w}` MC training yields of the source, written
        into the metadata under `training_yields` when present.
    fold : int
        Optional held-out fold of a cross validation.
    n_folds : int
        Optional number of folds `fold` was one of.
    opset : int
        ONNX opset version to target.
    wrapper : InferenceWrapper or None
        Exported instead of the default wrapper. Same inputs, one 0-d tensor per output.
    output_names : list[str] or None
        The names of the outputs, instead of the class names.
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
        opset: int = DEFAULT_OPSET,
        wrapper: InferenceWrapper | None = None,
        output_names: list[str] | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.inference_cfg = inference_cfg
        self.output_dir = Path(output_dir)
        self.opset = int(opset)
        self.inputs = graph_inputs(inference_cfg)

        self.max_objects: dict[str, int] = {}

        # the objects of the traced event, any number above one gives the same graph
        self.traced_objects: dict[str, int] = {}
        for modality in inference_cfg.jagged:
            name = object_input_name(modality.modality)
            cap = composer_max_tokens.get(modality.modality)
            if cap is not None:
                self.max_objects[name] = int(cap)

            self.traced_objects[name] = 2 if cap is None else int(cap)

        self.class_labels = dict(class_labels or {})
        self.training_yields = training_yields
        self.fold = fold
        self.n_folds = n_folds
        self.extra_metadata = dict(extra_metadata or {})

        if inference_cfg.weight_task is not None and inference_cfg.num_classes is None:
            raise ValueError("A composed export needs `num_classes: <K>`.")

        self.output_names = output_names or sorted(self.class_labels, key=lambda name: self.class_labels[name])
        if not self.output_names:
            raise ValueError("The export needs the class labels, they name the outputs of the graph.")

        self.wrapper = wrapper if wrapper is not None else InferenceWrapper(backbone, inference_cfg)

        # the module that is traced
        self.graph: nn.Module = self.wrapper
        if inference_cfg.ml_mass is not None:
            event_columns = self.inputs.get(EVENT_INPUT, [])
            self.graph = FixedMlMassInferenceWrapper(self.wrapper, event_columns, inference_cfg.ml_mass)
            logger.info(f"The graph sets its mlmass column to {inference_cfg.ml_mass} GeV.")

    def _source_z_per_class(self) -> dict[str, float] | None:
        """The `Z_sk = E[W | s, k]` of each class of the exported source, which the graph multiplies into the head.

        A class that the source has no training events of is left out. `None` without a composition.
        """
        manager = self.wrapper.wbar_manager
        if manager is None:
            return None

        rows = manager.head.floor_scale_rows()
        if rows is None:
            raise RuntimeError(f"weight_task={self.inference_cfg.weight_task!r} carries no resolved Z.")

        # the row that the graph reads for the pinned source
        row = WeightHead.lookup_by_source(rows, self.wrapper._source_index)[0].tolist()

        z_per_class: dict[str, float] = {}
        for name, index in self.class_labels.items():
            if row[index] > 0.0:
                z_per_class[name] = row[index]

        return z_per_class

    def export(self, name: str) -> Path:
        """Run torch.onnx.export and write the metadata into `output_dir`.

        The files replace those of an earlier export with the same name only once they pass the torch/onnxruntime
        check of `_check_onnx`.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)

        onnx_path = self.output_dir / f"{name}.onnx"
        metadata_path = self.output_dir / f"{name}_metadata.json"

        # hidden temporary files, renamed only after the check, so a failed export keeps the earlier one
        onnx_tmp = self.output_dir / f".{onnx_path.name}.tmp"
        metadata_tmp = self.output_dir / f".{metadata_path.name}.tmp"

        # the varlen attention traces through its `math` backend, which runs on the CPU
        self.graph.eval().cpu()
        _force_math_sdp_backend(self.graph)

        # the number of objects is the only dynamic axis
        event = _event_inputs(self.inputs, self.traced_objects, torch.Generator().manual_seed(0))
        dynamic_axes: dict[str, dict[int, str]] = {}
        for modality in self.inference_cfg.jagged:
            dynamic_axes[object_input_name(modality.modality)] = {0: f"n_{modality.modality}"}

        with torch.inference_mode(), warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=TracerWarning)
            torch.onnx.export(
                self.graph,
                event,
                str(onnx_tmp),
                input_names=list(self.inputs),
                output_names=self.output_names,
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
            source_id=self.wrapper.source_id,
            fold=self.fold,
            n_folds=self.n_folds,
            z_per_class=self._source_z_per_class(),
        )

        with metadata_tmp.open("w") as f:
            json.dump(metadata | self.extra_metadata, f, indent=2, sort_keys=True)

        self._check_onnx(onnx_tmp)

        onnx_tmp.replace(onnx_path)
        metadata_tmp.replace(metadata_path)
        logger.info(f"Wrote {onnx_path} and its metadata.")

        return onnx_path

    def _check_onnx(self, onnx_path: Path) -> None:
        """Compare torch and onnxruntime on single events, as TNAnalysis feeds them."""
        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

        # the exporter drops an input that no output depends on, but TNAnalysis feeds it all the same
        read = {graph_input.name for graph_input in session.get_inputs()}
        ignored = sorted(set(self.inputs) - read)
        if ignored:
            raise RuntimeError(f"The outputs of the model do not depend on {', '.join(ignored)}.")

        outputs = [graph_output.name for graph_output in session.get_outputs()]
        if outputs != self.output_names:
            raise RuntimeError(f"The graph gives the outputs {outputs}, expected {self.output_names}.")

        events = [dict.fromkeys(self.traced_objects, 0), self.traced_objects]
        for name, traced in self.traced_objects.items():
            for n in range(traced + 1):
                events.append(dict.fromkeys(self.traced_objects, 1) | {name: n})

        generator = torch.Generator().manual_seed(1)
        worst = 0.0
        for counts in events:
            inputs = _event_inputs(self.inputs, counts, generator)
            with torch.inference_mode():
                expected = torch.stack(self.graph(*inputs)).numpy()

            feed = {name: tensor.numpy() for name, tensor in zip(self.inputs, inputs, strict=True)}
            served = np.stack(session.run(self.output_names, feed))
            if not np.isfinite(served).all():
                raise RuntimeError(f"The exported graph gives a non-finite output for the object counts {counts}.")

            diff = float(np.abs(served - expected).max())
            if not np.allclose(served, expected, atol=1e-4, rtol=1e-3):
                raise RuntimeError(f"Torch and onnxruntime differ by up to {diff:.3e} for the object counts {counts}.")

            worst = max(worst, diff)

        logger.info(f"Torch and onnxruntime agree on {len(events)} events (max abs diff {worst:.3e}).")


def _onnx_export_add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-o",
        "--output-dir",
        type=str,
        default=None,
        help="Directory to write `<name>.onnx` and `<name>_metadata.json` (default: `<run directory>/onnx`).",
    )
    parser.add_argument(
        "-n",
        "--name",
        type=str,
        default=None,
        help="Base name of the exported files (default: `experiment_config.experiment_name`).",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=DEFAULT_OPSET,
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


def resolve_class_labels(model_conf: Any, task_name: str) -> dict[str, int]:
    """Return `{class: index}` of the task `task_name`, empty when the config names no classes.

    The `classes` of the task come before the global `model_conf.classes`, as when the model is built.
    """
    classes: Any = None
    for task in model_conf.get("tasks") or []:
        if str(task.get("task_name") or task.get("name")) == task_name:
            classes = task.get("classes")
            break

    if classes is None:
        classes = model_conf.get("classes")

    return {str(name): index for index, name in enumerate(classes or [])}


def resolve_source_training_yields(backbone: nn.Module, task_name: str, source_name: str) -> dict[str, float] | None:
    """Return the MC training yields `{class: sum_w}` of a source, `None` for a task that has none.

    Only a `ClassificationTask` has `event_yields`, from the MC-weights pickles of its training.
    """
    all_yields: Any = None
    for task in getattr(backbone, "tasks", None) or []:
        if getattr(task, "name", None) == task_name:
            all_yields = getattr(task, "event_yields", None)
            break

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

    return KFolding.from_config(dataset_conf)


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

    found = f"Exporting {len(ckpt_paths)} checkpoints:"
    for ckpt_path in ckpt_paths:
        found += f"\n  {ckpt_path}"

    logger.info(found)

    inference = cast(dict[str, Any], OmegaConf.to_container(cfg.backbone_config.inference, resolve=True))

    # one graph per source, by label: a list labels each source with its own name
    sources = inference.pop("source_names", None)
    if isinstance(sources, list):
        sources = dict(zip(sources, sources, strict=True))

    if not isinstance(sources, dict) or not sources:
        raise ValueError("Set `backbone_config.inference.source_names`.")

    base_name = args.name if args.name is not None else str(cfg.experiment_config.experiment_name)
    exported: set[str] = set()

    for ckpt_path in ckpt_paths:
        model = load_checkpoint(str(ckpt_path), disable_compile=True, disable_trackers=True)

        backbone = model.model
        if not isinstance(backbone, nn.Module):
            raise TypeError(f"Expected `model.model` to be an nn.Module backbone, got {type(backbone).__name__}.")

        model_conf = model.hparams.get("model_conf")
        if model_conf is None or "embedders" not in model_conf:
            raise RuntimeError("ONNX export requires `model.hparams.model_conf.embedders`.")

        embedders = cast(dict[str, dict[str, Any]], OmegaConf.to_container(model_conf.embedders, resolve=True))
        max_tokens = (model_conf.get("composer") or {}).get("expected_max_tokens") or {}

        sources_conf = SourcesConfigBuilder.from_config(model.hparams["sources_conf"]).build()
        trained_sources = {source.name: source for source in sources_conf.sources}

        output_dir = args.output_dir
        if output_dir is None:
            output_dir = str(ckpt_path.parent / "onnx")

        folding = resolve_checkpoint_k_folding(model.hparams)
        if folding is not None:
            logger.info(f"ONNX export: the checkpoint holds {folding.describe()}, writing it into the metadata.")

        for label, source in sources.items():
            if source not in trained_sources:
                raise ValueError(f"{ckpt_path} has no source {source!r}, its sources are {list(trained_sources)}.")

            # the graph reads only the fields that the source had in the training
            source_embedders = select_source_fields(embedders, trained_sources[source])
            inference_cfg = InferenceConfig.from_embedders(source_embedders, {**inference, "source_name": str(source)})

            # <name>.<label>.fold<k>, the task is in the metadata as task_name
            name = f"{base_name}.{label}"
            if folding is not None:
                name += f".fold{folding.current_fold}"

            # a new export replaces an older one, but not one of the same command
            if name in exported:
                raise ValueError(f"Two checkpoints export to {name}.")

            exported.add(name)

            training_yields = resolve_source_training_yields(backbone, inference_cfg.task, inference_cfg.source_name)
            if training_yields is not None:
                logger.info(f"ONNX export: writing MC training yields for source {inference_cfg.source_name!r}.")

            exporter = ONNXExporter(
                backbone=backbone,
                inference_cfg=inference_cfg,
                output_dir=output_dir,
                composer_max_tokens=max_tokens,
                class_labels=resolve_class_labels(model_conf, inference_cfg.task),
                training_yields=training_yields,
                fold=folding.current_fold if folding is not None else None,
                n_folds=folding.n_folds if folding is not None else None,
                opset=args.opset,
                extra_metadata={
                    "source_label": str(label),
                    "backbone": str(model_conf.backbone.model),
                },
            )
            exporter.export(name)


onnx_export = Command(
    name="onnx-export",
    help="Export a trained Backbone as a single-source / single-task ONNX graph.",
    add_args=_onnx_export_add_args,
    run=_onnx_export_run,
)
