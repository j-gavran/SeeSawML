from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

from omegaconf import DictConfig, OmegaConf, open_dict

from seesawml.utils.helpers import stage_source_paths
from seesawml.utils.k_folding import KFolding, KFoldingManager
from seesawml.utils.logging import logger


@dataclass
class Configuration:
    """Top-level configuration container for SeeSawML runs.

    A `Configuration` instance groups every Hydra group composed at the entry
    point into one typed object:

        config.yaml  ─┬─ experiment_config:            # top-level
                      ├─ hdf5_config: <region>         # optional, used by `convert`
                      ├─ dataset_config: <recipe>      # sources + data + features
                      ├─ features_config: <recipe>     # embedders + composer + stream_fuser
                      ├─ backbone_config: <model>      # backbone: + checkpoint:
                      ├─ tasks_config: <recipe>        # tasks + classes
                      ├─ training_config: <schedule>   # optimizer, scheduler, EMA, ...
                      ├─ trackers_config: <recipe>     # tracker tasks
                      ├─ inference_config: <recipe>    # optional, used by `closure` and `onnx-export`
                      └─ analysis_config: <recipe>     # optional, used by external analysis scripts
    """

    experiment_config: DictConfig
    dataset_config: DictConfig
    backbone_config: DictConfig
    features_config: DictConfig
    tasks_config: DictConfig
    trackers_config: DictConfig
    training_config: DictConfig
    hdf5_config: DictConfig | None = None
    inference_config: DictConfig | None = None
    analysis_config: DictConfig | None = None
    k_folding: KFolding | None = None

    @classmethod
    def from_omegaconf(cls, cfg: DictConfig) -> Configuration:
        """Pull each named group out of a Hydra-composed `cfg`."""
        return cls(
            experiment_config=cfg.experiment_config,
            dataset_config=cfg.dataset_config,
            backbone_config=cfg.backbone_config,
            features_config=cfg.features_config,
            tasks_config=cfg.tasks_config,
            trackers_config=cfg.trackers_config,
            training_config=cfg.training_config,
            hdf5_config=cfg.get("hdf5_config", None),
            inference_config=cfg.get("inference_config", None),
            analysis_config=cfg.get("analysis_config", None),
        )

    @staticmethod
    def _resolved(node: Any) -> Any:
        """Convert a DictConfig branch into a plain (resolved) Python container."""
        return OmegaConf.to_container(node, resolve=True) if node is not None else None

    def to_unified(self) -> DictConfig:
        """Merge the split groups into the single dict shape that
        `build_backbone` and `build_unified_module` expect.

        Keys consumed downstream:
            backbone, checkpoint, embedders, composer, stream_fuser, tasks,
            trackers, classes, training.
        """
        backbone = self._resolved(self.backbone_config.backbone)
        checkpoint = self._resolved(self.backbone_config.get("checkpoint", None))
        composer = self._resolved(self.features_config.composer)
        embedders = self._resolved(self.features_config.embedders)
        stream_fuser = self._resolved(self.features_config.get("stream_fuser", None))

        tasks = self._resolved(self.tasks_config.tasks)
        classes = self._resolved(self.tasks_config.get("classes", None))

        trackers = self._resolved(self.trackers_config.get("trackers", None))
        tracker_composition = self._resolved(self.trackers_config.get("composition", None))
        training = self._resolved(self.training_config.training)

        merged: dict[str, Any] = {
            "backbone": backbone,
            "embedders": embedders,
            "composer": composer,
            "tasks": tasks,
            "training": training,
        }

        if checkpoint is not None:
            merged["checkpoint"] = checkpoint
        if stream_fuser is not None:
            merged["stream_fuser"] = stream_fuser
        if trackers is not None:
            merged["trackers"] = trackers
        if tracker_composition is not None:
            merged["tracker_composition"] = tracker_composition
        if classes is not None:
            merged["classes"] = classes

        return OmegaConf.create(merged)

    def set_run_name(self) -> str:
        """Pick (or accept) a run name and write it back to `experiment_config.run_name`.

        Behavior:
        - Existing `run_name` (no leading `+`) is kept verbatim.
        - `run_name == "+suffix"` keeps the auto-generated name and appends
          `_suffix`.
        - Otherwise generates `<experiment_name>_<backbone_model>_<timestamp>`.
        """
        run_name_existing = self.experiment_config.get("run_name", None)
        if run_name_existing is not None and not run_name_existing.startswith("+"):
            logger.opt(colors=True).info(f"<bold><green>Run name: {run_name_existing}.</green></bold>")
            return run_name_existing

        model_type = self.backbone_config.backbone.model
        experiment_name = self.experiment_config.get("experiment_name", "seesawml")

        run_name = f"{experiment_name}_{model_type}_{time.asctime(time.localtime())}"
        run_name = run_name.replace("  ", "_").replace(" ", "_").replace(":", "_")

        with open_dict(self.experiment_config):
            if run_name_existing is not None and run_name_existing.startswith("+"):
                run_name = f"{run_name}_{run_name_existing[1:]}"
            self.experiment_config.run_name = run_name

        logger.opt(colors=True).info(f"<bold><green>Run name: {run_name}.</green></bold>")
        return run_name

    def setup_dirs(self, verbose: bool = True) -> None:
        """Fill in default output directories and stage source data paths."""

        with open_dict(self.experiment_config):
            if self.experiment_config.get("save_dir", None) is None:
                self.experiment_config.save_dir = os.path.join(os.environ["ANALYSIS_ML_LOGS_DIR"], "mlruns")

            if self.experiment_config.get("tracker_path", None) is None:
                self.experiment_config.tracker_path = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "metrics")

        with open_dict(self.backbone_config):
            ckpt = self.backbone_config.get("checkpoint", None)
            if ckpt is None:
                self.backbone_config.checkpoint = {
                    "save_path": None,
                    "load": None,
                    "continue_training": False,
                    "resume_if_exists": False,
                }
                ckpt = self.backbone_config.checkpoint

            if ckpt.get("save_path", None) is None:
                run_name = self.experiment_config.get("run_name", None) or "default"
                ckpt.save_path = os.path.join(os.environ["ANALYSIS_ML_MODELS_DIR"], "checkpoints", run_name)

        with open_dict(self.dataset_config):
            default_scaler_dir = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "scalers")
            for source in self.dataset_config.sources:
                fs = source.get("feature_scaling", None)
                if fs is not None and fs.get("save_path", None) is None:
                    fs.save_path = default_scaler_dir

            manager = KFoldingManager.from_config(self.dataset_config)
            if manager is not None:
                self.k_folding = manager.apply(self.dataset_config, self.experiment_config)

            stage_source_paths(self.dataset_config.sources, fallback_dir=os.environ.get("ANALYSIS_ML_DATA_DIR"))

        if verbose:
            logger.info(f"Saving mlflow logs in {self.experiment_config.save_dir}.")
            logger.info(f"Saving tracker metrics in {self.experiment_config.tracker_path}.")
            logger.info(f"Checkpointing models in {self.backbone_config.checkpoint.save_path}.")
            for source in self.dataset_config.sources:
                paths = source.data.get("paths", None)
                if paths is None:
                    # a source that splits its stages by path holds one list per stage
                    stage_paths = dict(source.data.get("stage_paths", {}) or {})
                    logger.info(f"Source {source.name!r}: stage paths {stage_paths}.")
                else:
                    logger.info(f"Source {source.name!r}: data paths {list(paths)}.")

    def resolve_load_path(self) -> str | None:
        """Return the full path to the checkpoint or `None` when `checkpoint.load` is unset."""
        ckpt = self.backbone_config.get("checkpoint", None)
        if ckpt is None:
            return None

        load = ckpt.get("load", None)
        if not load:
            return None

        save_path = ckpt.get("save_path", None)
        if save_path is None:
            return load

        return os.path.join(save_path, load)
