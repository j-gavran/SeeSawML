from __future__ import annotations

import argparse
import copy
import logging
import os
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import awkward as ak
import torch
import yaml
from f9columnar.analysis.analysis_builder import AnalysisBuilder, PreselectionPhysicsAnalysis
from f9columnar.analysis.config.analysis_config import PlotConfig
from f9columnar.histograms import HistogramProcessor
from f9columnar.ml.inference_server import InferenceServer
from f9columnar.ml.ml_score import (
    DiscriminantArraysSaver,
    DiscriminantConfig,
    FlatModalityLayout,
    JaggedModalityLayout,
    MLDiscriminants,
    MLScoreProcessor,
    ModelInputSpec,
)
from f9columnar.processors import CheckpointProcessor, Processor, ProcessorsGraph
from omegaconf import DictConfig, OmegaConf, open_dict

from seesawml.commands import Command
from seesawml.configuration import Configuration
from seesawml.inference.closure_plotting import (
    combine_merged_hists,
    keep_dataset_names,
    merge_hists,
    render_plots,
)
from seesawml.inference.ml_mass import FixedMlMassInferenceWrapper, find_ml_mass_column_idx
from seesawml.inference.onnx_export import resolve_training_yields, swap_varlen_to_dense_sdp
from seesawml.inference.wrapper import InferenceConfig, InferenceWrapper
from seesawml.inference.weight_correction import (
    WeightCorrectionPlan,
    apply_weight_correction,
    build_weight_correction_inner,
    resolve_weight_correction,
)
from seesawml.registry import PROCESSORS_REGISTRY, ensure_processors_registered
from seesawml.training.train import load_checkpoint
from seesawml.training.trainer_utils import resolve_device_list


class InputBranchesHandler(Processor):
    """Declare the branches the ROOT dataloader must read."""

    def __init__(self, branches: list[str], name: str = "inputBranchesHandler") -> None:
        super().__init__(name=name)
        self.attach_branches(branches)

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        return {"arrays": arrays}


class ClosureHistsRoot(HistogramProcessor):
    """Per-discriminant 1D histograms weighted by `eventWeight` (ROOT-only)."""

    _skip_auto_count = True

    def __init__(
        self,
        plot_configs: dict[str, PlotConfig],
        weight_field: str = "eventWeight",
        prefix: str = "",
    ) -> None:
        super().__init__(prefix=prefix)
        self.plot_configs = plot_configs
        self.weight_field = weight_field
        self._check_is_data = False
        self._setup_hists()

    def _setup_hists(self) -> None:
        for name, conf in self.plot_configs.items():
            lower, upper = (None, None) if conf.hist_range is None else conf.hist_range
            self.make_hist1d(
                name,
                nbins=conf.hist_bins,
                lower=lower,
                upper=upper,
                bins=conf.hist_edges,
                underflow=True,
                overflow=True,
                log=conf.log_hist_bins,
            )

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        weight = arrays[self.weight_field]

        for name, conf in self.plot_configs.items():
            data = arrays[conf.var_name]
            self.fill_hist1d(name, data, weight=weight)

        return {"arrays": arrays}


class ClosureModel:
    """The trained model loaded for closure."""

    def __init__(
        self,
        backbone: torch.nn.Module,
        labels_dict: dict[str, int] | None,
        embedders_cfg: dict[str, dict[str, Any]],
        composer_max_tokens: dict[str, int],
        blob: dict[str, Any] | None = None,
    ) -> None:
        self.backbone = backbone
        self.labels_dict = labels_dict
        self.embedders_cfg = embedders_cfg
        self.composer_max_tokens = composer_max_tokens
        # Slim checkpoint view ({"hyper_parameters": ...}), consumed ONLY by the optional
        # factorized MC-weight correction to recover the per-class Z_k baked at train time
        # and to flag a weighted classifier. `None`/unused on the default closure path.
        self.blob = blob

    @classmethod
    def load(cls, config: Configuration) -> ClosureModel:
        """Load the trained UnifiedLightningModule and derive the model-side closure inputs."""
        ckpt = config.resolve_load_path()

        if not ckpt:
            raise ValueError("Checkpoint is not specified in `backbone_config.checkpoint.load`.")

        lmodule = load_checkpoint(ckpt, disable_compile=True)

        model_conf = lmodule.hparams.get("model_conf")
        if model_conf is None:
            raise ValueError("Loaded checkpoint has no `model_conf`, cannot resolve inference config.")

        if "embedders" not in model_conf:
            raise ValueError("Loaded checkpoint has no `model_conf.embedders`, cannot resolve inference config.")

        # to_container(resolve=True) already yields a plain dict with str keys and plain nested dicts
        embedders_cfg = OmegaConf.to_container(model_conf.embedders, resolve=True)
        if not isinstance(embedders_cfg, dict):
            raise ValueError("model_conf.embedders must be a mapping.")

        # composer.expected_max_tokens supplies the per-modality padding length (matches training)
        composer_max_tokens: dict[str, int] = {}
        composer_cfg = model_conf.get("composer")
        if composer_cfg is not None:
            raw_max = composer_cfg.get("expected_max_tokens")
            if raw_max is not None:
                composer_max_tokens = OmegaConf.to_container(raw_max, resolve=True)

        return cls(
            backbone=lmodule.model,
            labels_dict=cls._labels_dict(model_conf),
            embedders_cfg=embedders_cfg,
            composer_max_tokens=composer_max_tokens,
            # `_find_task_cfg` reads `blob["hyper_parameters"]["model_conf"].tasks`; the
            # Lightning hparams are exactly that hyper_parameters mapping.
            blob={"hyper_parameters": lmodule.hparams},
        )

    @staticmethod
    def _labels_dict(model_conf: Any) -> dict[str, int] | None:
        """class-name -> class-index map from `model_conf.classes` (drives discriminant labels)."""
        classes_global = model_conf.get("classes", None)

        if OmegaConf.is_config(classes_global):
            classes_resolved = OmegaConf.to_container(classes_global, resolve=True)
        else:
            classes_resolved = classes_global

        if not isinstance(classes_resolved, list) or not classes_resolved:
            return None

        return {str(name): i for i, name in enumerate(classes_resolved)}

    def resolve_inference_cfg(self, cfg: DictConfig, source_name: str) -> InferenceConfig:
        """Per-source scoring config: merge the ONNX-export `backbone_config.inference` with the
        closure `inference_config` overrides, pinned to `source_name` so it is scored with its
        own conditioning + priors.

        `inference_config.num_classes: null` makes the wrapper return raw logits so MLScoreProcessor
        applies the activation. A focal_gamma carried over from the export block would make the
        wrapper try to activate (invalid with num_classes=null), so it is cleared here.
        """
        backbone_dct = OmegaConf.to_container(cfg.backbone_config.inference, resolve=True)
        overrides = OmegaConf.to_container(cfg.inference_config, resolve=True)

        if not isinstance(backbone_dct, dict) or not isinstance(overrides, dict):
            raise ValueError("backbone_config.inference and inference_config must both be mappings.")

        merged: dict[str, Any] = dict(backbone_dct)
        for key in ("source_id", "source_name", "task", "num_classes", "ml_mass"):
            if key in overrides:
                merged[key] = overrides[key]

        merged["source_name"] = str(source_name)

        inference_cfg = InferenceConfig.from_embedders(self.embedders_cfg, merged)
        inference_cfg.focal_gamma = None
        return inference_cfg

    def build_input_spec(
        self, inference_cfg: InferenceConfig, sort_by_variable: dict[str, str] | None = None
    ) -> ModelInputSpec:
        """Convert the `InferenceConfig` to a F9Columnar `ModelInputSpec`."""
        flat: list[FlatModalityLayout] = []
        for fm in inference_cfg.flat:
            flat.append(FlatModalityLayout(modality=fm.modality, columns=list(fm.columns)))

        sort_map = dict(sort_by_variable or {})

        jagged: list[JaggedModalityLayout] = []
        for jm in inference_cfg.jagged:
            if jm.modality not in self.composer_max_tokens:
                raise KeyError(
                    f"composer.expected_max_tokens missing entry for jagged modality {jm.modality!r} "
                    f"(known: {sorted(self.composer_max_tokens)})."
                )

            valid_type_values: list[int] | None = None
            if jm.valid_type_values is not None:
                valid_type_values = [int(v) for v in jm.valid_type_values]

            jagged.append(
                JaggedModalityLayout(
                    modality=jm.modality,
                    columns=list(jm.columns),
                    max_length=int(self.composer_max_tokens[jm.modality]),
                    valid_type_field=jm.valid_type_field,
                    valid_type_values=valid_type_values,
                    sort_by_variable=sort_map.get(jm.modality),
                )
            )

        return ModelInputSpec(flat=flat, jagged=jagged)

    def build_inference_module(
        self, inference_cfg: InferenceConfig, weight_plan: WeightCorrectionPlan | None = None
    ) -> torch.nn.Module:
        """Wrap the backbone for single-source / single-task dense inference.

        When ``weight_plan`` is set (resolved by ``resolve_weight_correction`` from
        ``inference_config.weight_correction``), the scoring graph is the factorized MC-weight
        composition: a multi-task wrapper (raw ``dict[task -> logits]``) fed into a
        ``FactorizedPosteriorWrapper`` emitting ``log pi(k|x)``. ``weight_plan is None`` (the
        default) leaves the single-task ``InferenceWrapper`` path below untouched.
        """
        if not self.composer_max_tokens and inference_cfg.jagged:
            raise ValueError("Closure plot requires `model_conf.composer.expected_max_tokens` for jagged padding.")

        # The composition needs RAW per-task logits: force `num_classes: null` so no wrapper-side
        # softmax fires (FactorizedPosteriorWrapper(output_log=True) emits log pi and the downstream
        # MLScoreProcessor softmax is then the exact simplex identity).
        if weight_plan is not None:
            inference_cfg.num_classes = None

        # Default path: one task's logits (InferenceWrapper). The MC-weight composition needs every
        # head, so it uses the multi-task wrapper (raw `dict[task -> logits]`) instead.
        if weight_plan is not None:
            wrapped = build_weight_correction_inner(backbone=self.backbone, inference_cfg=inference_cfg)
        else:
            wrapped = InferenceWrapper(backbone=self.backbone, cfg=inference_cfg)
        wrapped.eval()
        swap_varlen_to_dense_sdp(wrapped)

        model_module: torch.nn.Module = wrapped
        if inference_cfg.ml_mass is not None:
            # bake `inference_config.ml_mass` into the flat `mlmass` column before each forward
            if not inference_cfg.flat:
                raise ValueError("inference_config.ml_mass is set but no flat modalities are configured.")

            flat_columns: list[str] = []
            for fm in inference_cfg.flat:
                flat_columns.extend(fm.columns)

            ml_mass_idx = find_ml_mass_column_idx(flat_columns)
            if ml_mass_idx is None:
                raise ValueError("inference_config.ml_mass is set but no flat column named `mlmass` was found.")

            logging.info(f"Setting mlmass column (idx={ml_mass_idx}) to {inference_cfg.ml_mass} GeV.")
            model_module = FixedMlMassInferenceWrapper(
                inner=wrapped,
                ml_mass_feature_idx=ml_mass_idx,
                ml_mass=inference_cfg.ml_mass,
            )
            model_module.eval()

        # Outermost wrapper for the composition: logits -> corrected log-posteriors, so the
        # downstream MLScoreProcessor softmax is an exact identity on them.
        if weight_plan is not None:
            model_module = apply_weight_correction(model_module, weight_plan)
            model_module.eval()

        return model_module

    def mc_class_weights(self, task_name: str, source_name: str) -> dict[str, dict[str, Any]] | None:
        """Per-class MC training yields for `source_name`, keyed by class index (frozen at training)."""
        yields = resolve_training_yields(self.backbone, task_name)

        if not yields or source_name not in yields:
            return None

        if not self.labels_dict:
            return None

        sum_w: dict[str, float] = {}
        for class_name, weight in yields[source_name].items():
            if class_name not in self.labels_dict:
                continue

            sum_w[str(self.labels_dict[class_name])] = float(weight)

        return {"closure": {"sum_w": sum_w}}

    @staticmethod
    def required_branches(input_spec: ModelInputSpec, weight_field: str, extra_branches: list[str]) -> list[str]:
        """ROOT branches the dataloader must read for this input spec, the event weight, and extras."""
        branches: list[str] = []
        for fm in input_spec.flat:
            branches.extend(fm.columns)

        for jm in input_spec.jagged:
            branches.extend(jm.columns)
            if jm.valid_type_field is not None and jm.valid_type_field not in branches:
                branches.append(jm.valid_type_field)

        if weight_field not in branches:
            branches.append(weight_field)

        for extra in extra_branches:
            if extra not in branches:
                branches.append(extra)

        return branches


@dataclass(frozen=True)
class ClosureSettings:
    """Parsed, validated `inference_config` shared by the full run and `--plot-only`."""

    inference_config: DictConfig
    source_names: list[str]
    stage_entries: list[str] | None
    plot_signals: list[str] | None
    sample_datasets: dict[str, list[str]] | None
    weight_field: str
    extra_branches: list[str]
    parsed_plot_configs: dict[str, PlotConfig]
    discriminant_configs: list[DiscriminantConfig]
    plot_signal_overrides: dict[str, list[str]]
    processors_block: DictConfig
    run_name: str
    combine: bool
    per_signal_plots: bool
    multi_source: bool
    multi_stage: bool
    compile_kwargs: dict[str, Any] | None

    _VALID_STAGES: tuple[str, ...] = ("train", "val", "test", "none")

    @classmethod
    def from_cfg(cls, cfg: DictConfig, config: Configuration) -> ClosureSettings:
        plotting_raw = cfg.inference_config.get("plotting_config", None)

        if plotting_raw is None:
            raise ValueError("inference_config.plotting_config is required.")

        plotting_dct = OmegaConf.to_container(plotting_raw, resolve=True)
        if not isinstance(plotting_dct, dict):
            raise ValueError("inference_config.plotting_config must be a mapping.")

        parsed_plot_configs, discriminant_configs, plot_signal_overrides = cls._parse_discriminant_configs(plotting_dct)

        processors_block = cfg.inference_config.get("processors", None)
        if processors_block is None:
            raise ValueError("inference_config.processors is required.")

        source_names = cls._get_source_names(cfg)
        multi_source = len(source_names) > 1
        combine = multi_source and bool(cfg.inference_config.get("combine_sources", True))

        stage_entries = cls._get_stages(cfg)
        multi_stage = stage_entries is not None and len(stage_entries) > 1

        plot_signals = cls._get_plot_signals(cfg.inference_config.get("plot_signals", None))
        per_signal_plots = bool(cfg.inference_config.get("per_signal_plots", False))

        compile_kwargs: dict[str, Any] | None = None
        if bool(cfg.inference_config.get("compile", False)):
            raw_ck = cfg.inference_config.get("compile_kwargs", None)
            compile_kwargs = OmegaConf.to_container(raw_ck, resolve=True) if raw_ck is not None else {}

        # model-independent validation both paths share
        cls._validate_source_labels(cfg, source_names, combine)

        extra_branches_raw = cfg.inference_config.get("extra_branches", None)
        extra_branches: list[str] = [str(b) for b in extra_branches_raw] if extra_branches_raw is not None else []

        return cls(
            inference_config=cfg.inference_config,
            source_names=source_names,
            stage_entries=stage_entries,
            plot_signals=plot_signals,
            sample_datasets=cls._parse_sample_datasets(cfg),
            weight_field=str(cfg.inference_config.get("weight_field", "eventWeight")),
            extra_branches=extra_branches,
            parsed_plot_configs=parsed_plot_configs,
            discriminant_configs=discriminant_configs,
            plot_signal_overrides=plot_signal_overrides,
            processors_block=processors_block,
            run_name=config.experiment_config.run_name or "closure",
            combine=combine,
            per_signal_plots=per_signal_plots,
            multi_source=multi_source,
            multi_stage=multi_stage,
            compile_kwargs=compile_kwargs,
        )

    @classmethod
    def _parse_discriminant_configs(
        cls, plotting_block: dict[str, Any]
    ) -> tuple[dict[str, PlotConfig], list[DiscriminantConfig], dict[str, list[str]]]:
        """Build PlotConfigs, DiscriminantConfigs, and per-plot signal overrides."""
        plot_configs: dict[str, PlotConfig] = {}
        discriminant_configs: list[DiscriminantConfig] = []
        plot_signal_overrides: dict[str, list[str]] = {}
        available = set(MLDiscriminants.DISCRIMINANTS.keys())
        no_signal_override = object()

        for name, raw_conf in plotting_block.items():
            if not isinstance(raw_conf, dict):
                raise RuntimeError(f"inference_config.plotting_config.{name} must be a mapping.")

            conf = dict(raw_conf)
            plot_signals_raw = conf.pop("plot_signals", no_signal_override)
            if plot_signals_raw is not no_signal_override:
                plot_signal_overrides[name] = cls._get_plot_signals(plot_signals_raw) or []

            plot_conf = PlotConfig(**conf)
            if not plot_conf.var_name:
                plot_conf.var_name = name

            if plot_conf.group_key is None:
                plot_conf.group_key = "proc_histogram"

            if "mc_only" not in conf and "data_only" not in conf:
                plot_conf.mc_only = True

            if plot_conf.var_name in available:
                discriminant_configs.append(DiscriminantConfig(name=name, kind=plot_conf.var_name, **plot_conf.kwargs))
                plot_conf.var_name = name

            plot_configs[name] = plot_conf

        return plot_configs, discriminant_configs, plot_signal_overrides

    @staticmethod
    def resolve_source(cfg: DictConfig, source_name: str) -> DictConfig:
        """Locate `dataset_config.sources[*]` by name."""
        for src in cfg.dataset_config.sources:
            if str(src.name) == str(source_name):
                return src

        known_names = [str(s.name) for s in cfg.dataset_config.sources]
        raise ValueError(
            f"inference_config.source_name={source_name!r} not found in dataset_config.sources (known: {known_names})."
        )

    @property
    def apply_z_scale(self) -> bool:
        return bool(self.inference_config.get("apply_z_scale", True))

    def labeled_plot_configs(self, label_key: str, stage_entry: str | None) -> dict[str, PlotConfig]:
        """Deep-copied PlotConfigs with this source's (or `combined`'s) title/com overrides applied,
        the active split appended to the title so multi-stage PDFs are labelled honestly.
        """
        overrides = self._source_plot_overrides(label_key)
        if stage_entry is not None:
            base_title = str(overrides.get("title", self.inference_config.get("title", "")))
            overrides["title"] = f"{base_title} ({stage_entry})".strip()

        return self._override_plot_configs(self.parsed_plot_configs, overrides)

    def plot_kwargs(self, stage: str | None, z_scale: float | None) -> dict[str, Any]:
        ic = self.inference_config

        neff_threshold_raw = ic.get("neff_threshold", None)
        sb_threshold_raw = ic.get("sb_threshold", None)

        sample_colors_raw = ic.get("sample_colors", None)
        sample_colors = None
        if sample_colors_raw is not None:
            sample_colors = OmegaConf.to_container(sample_colors_raw, resolve=True)

        return {
            "sample_datasets": self.sample_datasets,
            "sample_colors": sample_colors,
            "plot_signals": self.plot_signals,
            "plot_sb": bool(ic.get("plot_sb", False)),
            "plot_z": bool(ic.get("plot_z", False)),
            "z_mode": str(ic.get("z_mode", "per_bin")),
            "z_scale": z_scale,
            "neff_threshold": float(neff_threshold_raw) if neff_threshold_raw is not None else None,
            "sb_threshold": float(sb_threshold_raw) if sb_threshold_raw is not None else None,
            "stage": stage,
        }

    @staticmethod
    def _get_plot_signals(raw: Any) -> list[str] | None:
        if raw is None:
            return None

        if isinstance(raw, str):
            return [raw]

        return [str(x) for x in raw]

    @staticmethod
    def _get_source_names(cfg: DictConfig) -> list[str]:
        raw = cfg.inference_config.get("source_name", None)
        if raw is None:
            raw = cfg.backbone_config.inference.get("source_name", None)

        if raw is None:
            raise ValueError("source_name must be set in inference_config or backbone_config.inference.")

        if isinstance(raw, str):
            return [raw]

        names = [str(x) for x in raw]
        if not names:
            raise ValueError("inference_config.source_name is an empty list.")

        if len(set(names)) != len(names):
            raise ValueError(f"inference_config.source_name contains duplicates: {names}.")

        return names

    @classmethod
    def _get_stages(cls, cfg: DictConfig) -> list[str] | None:
        raw = cfg.inference_config.get("stage", None)
        if raw is None:
            return None

        stages = [str(raw)] if isinstance(raw, str) else [str(x) for x in raw]
        if not stages:
            raise ValueError("inference_config.stage is an empty list.")

        if len(set(stages)) != len(stages):
            raise ValueError(f"inference_config.stage contains duplicates: {stages}.")

        for s in stages:
            if s not in cls._VALID_STAGES:
                raise ValueError(f"inference_config.stage: unknown stage {s!r} (valid: {list(cls._VALID_STAGES)}).")

        return stages

    @staticmethod
    def _parse_sample_datasets(cfg: DictConfig) -> dict[str, list[str]] | None:
        """`inference_config.sample_datasets` as a plain `{label: [basenames]}` dict (or None)."""
        raw = cfg.inference_config.get("sample_datasets", None)
        if raw is None:
            return None

        return {str(k): [str(x) for x in v] for k, v in raw.items()}

    @staticmethod
    def _validate_source_labels(cfg: DictConfig, source_names: list[str], combine: bool) -> None:
        multi_source = len(source_names) > 1

        labels_block = cfg.inference_config.get("source_labels", None)
        if labels_block is not None:
            known_label_keys = {str(s.name) for s in cfg.dataset_config.sources} | {"combined"}
            for k in labels_block:
                if str(k) not in known_label_keys:
                    raise ValueError(
                        f"inference_config.source_labels: unknown key {str(k)!r} (valid: {sorted(known_label_keys)})."
                    )

        render_keys = list(source_names) + (["combined"] if combine else [])
        default_com = cfg.inference_config.get("com", None)

        for key in render_keys:
            entry = labels_block.get(key, None) if labels_block is not None else None
            if entry is not None and entry.get("com", None) is not None:
                continue

            if multi_source:
                raise ValueError(f"Add source_labels.{key}.com.")

            logging.warning(f"source_labels.{key}: no `com`, plots use the global com={default_com!r}.")

    def _source_plot_overrides(self, key: str) -> dict[str, Any]:
        """Per-source plot label overrides from `inference_config.source_labels.<key>` (title, com)."""
        block = self.inference_config.get("source_labels", None)
        if block is None:
            return {}

        sub = block.get(key, None)
        if sub is None:
            return {}

        out: dict[str, Any] = {}
        for k, v in sub.items():
            k_str = str(k)
            if k_str not in ("title", "com"):
                raise ValueError(
                    f"inference_config.source_labels.{key}: unsupported key {k_str!r} (supported: title, com)."
                )
            out[k_str] = str(v) if k_str == "title" else v
        return out

    @staticmethod
    def _override_plot_configs(plot_configs: dict[str, PlotConfig], overrides: dict[str, Any]) -> dict[str, PlotConfig]:
        """Deep-copied PlotConfigs with `overrides` (title/com) applied to every entry."""
        if not overrides:
            return plot_configs

        out: dict[str, PlotConfig] = {}
        for name, conf in plot_configs.items():
            new_conf = copy.deepcopy(conf)
            for k, v in overrides.items():
                setattr(new_conf, k, v)
            out[name] = new_conf
        return out


class ClosureJob:
    """One `(stage, source)` closure pass: run the event loop and render the plots."""

    def __init__(
        self,
        cfg: DictConfig,
        settings: ClosureSettings,
        stage_entry: str | None,
        source_name: str,
    ) -> None:
        self.cfg = cfg
        self.settings = settings
        self.stage_entry = stage_entry
        self.source = ClosureSettings.resolve_source(cfg, source_name)

        if stage_entry is not None:
            self.stage_processors = self._override_stage_in_processors(settings.processors_block, stage_entry)
        else:
            self.stage_processors = settings.processors_block

        # `stage` + `z_scale` derive from this job's (possibly stage-overridden) processors
        stage = self._get_stage_from_processors(self.stage_processors)
        if settings.apply_z_scale:
            z_scale = self._derive_z_scale_from_stage_split(self.stage_processors)
        else:
            z_scale = None

        self.plot_kwargs = settings.plot_kwargs(stage, z_scale)

        # per-source title/com overrides (with the active split in the title) on every page
        self.source_plot_configs = settings.labeled_plot_configs(self.source.name, stage_entry)

        # one artifact dir per (source, stage) so multi-stage hist pickles don't mix
        subdir_name = f"{self.source.name}_{stage_entry}" if settings.multi_stage else self.source.name
        self.save_subdir = os.path.join("closure", settings.run_name, subdir_name)

        self.save_path: Path | None = None

    @staticmethod
    def _override_stage_in_processors(processors_block: DictConfig, stage: str) -> DictConfig:
        """Deep-copied processors block with every StageSplitProcessor's `stage` set."""
        new_block = copy.deepcopy(processors_block)

        found = False
        for section_value in new_block.values():
            if isinstance(section_value, DictConfig) and "StageSplitProcessor" in section_value:
                section_value["StageSplitProcessor"]["stage"] = stage
                found = True

        if not found:
            raise ValueError(
                "inference_config.stage is set but no StageSplitProcessor was found in inference_config.processors."
            )
        return new_block

    @staticmethod
    def _get_stage_from_processors(processors_block: DictConfig) -> str | None:
        raw = OmegaConf.to_container(processors_block, resolve=True)

        if not isinstance(raw, dict):
            return None

        for section_value in raw.values():
            if not isinstance(section_value, dict):
                continue

            block = section_value.get("StageSplitProcessor")
            if not isinstance(block, dict):
                continue

            stage = block.get("stage", "none")

            if stage == "none":
                return None

            return str(stage)

        return None

    @staticmethod
    def _derive_z_scale_from_stage_split(processors_block: DictConfig) -> float | None:
        raw = OmegaConf.to_container(processors_block, resolve=True)
        if not isinstance(raw, dict):
            return None

        for section_value in raw.values():
            if not isinstance(section_value, dict):
                continue
            block = section_value.get("StageSplitProcessor")
            if not isinstance(block, dict):
                continue

            stage = block.get("stage", "none")
            if stage == "none":
                return None

            divisor = int(block.get("divisor", 10))

            splits = block.get("splits")
            if not isinstance(splits, dict):
                # default split scheme defined on the processor class itself
                default_residues = {"train": [2, 3, 4, 5, 6, 7, 8, 9], "val": [0], "test": [1]}
                residues = default_residues.get(stage)
            else:
                residues = splits.get(stage)

            if not residues:
                raise ValueError(
                    f"StageSplitProcessor.stage={stage!r} has no residues declared; cannot derive z_scale."
                )

            z_scale = float(divisor) / float(len(residues))
            logging.info(
                f"Auto-derived z_scale={z_scale:.3f} from StageSplitProcessor "
                f"(stage={stage!r}, divisor={divisor}, residues={list(residues)})."
            )
            return z_scale

        return None

    def _sort_by_variable(self) -> dict[str, str]:
        """Mirror the source's `collate.sort_by_variable` so MLScoreProcessor sorts each event's
        particle list by the same field (descending) before clipping to max_length."""
        raw = self.source.collate.get("sort_by_variable", None)
        out: dict[str, str] = {}
        if raw is not None:
            for k, v in raw.items():
                out[str(k)] = str(v)
        return out

    def _resolve_dataloader_config(self) -> dict[str, Any]:
        """Resolve the closure dataloader settings from `source.data`, patched with the optional
        `inference_config.dataloader_overrides`."""
        src_data = self.source.data
        resolved: dict[str, Any] = {
            "step_size": int(src_data.step_size),
            "key": str(src_data.key),
            "num_workers": int(src_data.get("num_workers", 0)),
            "prefetch_factor": int(src_data.get("prefetch_factor", 2)),
            "pin_memory": bool(src_data.get("pin_memory", False)),
            "multiprocessing_context": str(src_data.get("multiprocessing_context", "fork")),
        }

        overrides_block = self.cfg.inference_config.get("dataloader_overrides", None)
        if not overrides_block:
            return resolved

        if OmegaConf.is_config(overrides_block):
            overrides_raw = OmegaConf.to_container(overrides_block, resolve=True)
        else:
            overrides_raw = overrides_block
        overrides = {str(k): v for k, v in overrides_raw.items()}

        allowed = frozenset({"step_size", "num_workers", "prefetch_factor", "pin_memory", "multiprocessing_context"})
        unknown = set(overrides) - allowed
        if unknown:
            raise ValueError(
                f"`dataloader_overrides` contains unknown keys: {sorted(unknown)}. Allowed: {sorted(allowed)}."
            )

        for key in ("step_size", "num_workers", "prefetch_factor"):
            if key in overrides:
                resolved[key] = int(overrides[key])

        if "pin_memory" in overrides:
            resolved["pin_memory"] = bool(overrides["pin_memory"])

        if "multiprocessing_context" in overrides:
            resolved["multiprocessing_context"] = str(overrides["multiprocessing_context"])

        logging.info(f"Applied dataloader_overrides for source {self.source.name!r}: {overrides}.")
        return resolved

    @staticmethod
    def _plot_config_to_yaml(conf: PlotConfig) -> dict[str, Any]:
        out: dict[str, Any] = {
            "var_name": conf.var_name,
            "yscale": conf.yscale,
            "xscale": conf.xscale,
            "log_hist_bins": conf.log_hist_bins,
            "hist_bins": conf.hist_bins,
            "hist_range": list(conf.hist_range) if conf.hist_range is not None else None,
            "underflow": conf.underflow,
            "overflow": conf.overflow,
            "xlabel": conf.xlabel,
            "ylabel": conf.ylabel,
            "title": conf.title,
            "mc_only": conf.mc_only,
            "data_only": conf.data_only,
            "group_key": conf.group_key,
            "kwargs": dict(conf.kwargs),
        }
        if conf.com is not None:
            out["com"] = conf.com

        return {k: v for k, v in out.items() if v is not None or k in {"var_name", "kwargs", "hist_bins"}}

    def _build_tmp_analysis_yaml(self, dataloader_config: dict[str, Any]) -> str:
        """Build a temporary AnalysisConfig YAML file that PreselectionPhysicsAnalysis uses."""
        results_path = os.environ["ANALYSIS_ML_RESULTS_DIR"]
        data_path = os.environ.get("ANALYSIS_ML_DATA_DIR") or results_path

        plotting_block: dict[str, Any] = {
            name: self._plot_config_to_yaml(conf) for name, conf in self.source_plot_configs.items()
        }
        if self.settings.plot_signals is not None:
            plotting_block["plot_signals"] = list(self.settings.plot_signals)

        merged: dict[str, Any] = {
            "common": {"results_path": results_path, "data_path": data_path},
            "dataloader_config": {
                "step_size": int(dataloader_config["step_size"]),
                "key": str(dataloader_config["key"]),
                "num_workers": int(dataloader_config["num_workers"]),
                "prefetch_factor": int(dataloader_config["prefetch_factor"]),
                "pin_memory": bool(dataloader_config["pin_memory"]),
                "multiprocessing_context": str(dataloader_config["multiprocessing_context"]),
            },
            "plotting": plotting_block,
        }

        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False)
        yaml.safe_dump(merged, tmp)
        tmp.close()
        return tmp.name

    def _prepare_analysis(self) -> tuple[PreselectionPhysicsAnalysis, dict[str, Any], str]:
        """Build the PreselectionPhysicsAnalysis from a temp AnalysisConfig YAML.

        Returns the analysis, the resolved dataloader config, and the temp YAML path - the
        caller must `os.unlink` that path once the analysis run is done.
        """
        dataloader_config = self._resolve_dataloader_config()
        tmp_path = self._build_tmp_analysis_yaml(dataloader_config)

        try:
            analysis = PreselectionPhysicsAnalysis(
                config_file=tmp_path,
                local_job_name="closure",
                save_subdir=self.save_subdir,
                is_hdf5_preselection=False,
            )
            analysis.build_analysis_config(keep=["common", "samples", "dataloader", "plotting_config"])
        except Exception:
            os.unlink(tmp_path)
            raise

        return analysis, dataloader_config, tmp_path

    @staticmethod
    def _ntuple_location(source: DictConfig) -> str:
        """Return the directory PreselectionPhysicsAnalysis should glob `**/*.root` under."""
        paths = list(source.data.paths)
        if not paths:
            raise ValueError(f"Source {source.name!r} has no data.paths!")

        candidates = [os.path.dirname(p.replace("*", "")) or "/" for p in paths]
        common = os.path.commonpath(candidates)
        if not os.path.isdir(common):
            raise ValueError(
                f"Source {source.name!r}: resolved ntuple_location {common!r} is not a directory "
                f"(from data.paths {paths!r})."
            )
        return common

    @staticmethod
    def _build_preprocessing_graph(
        processors_block: DictConfig, extra_processors: list[type[Processor]]
    ) -> ProcessorsGraph:
        """Parse `inference_config.processors` into a `ProcessorsGraph`."""
        raw = OmegaConf.to_container(processors_block, resolve=True)
        if not isinstance(raw, dict):
            raise ValueError("inference_config.processors must be a mapping.")

        cfg: dict[str, Any] = {str(k): v for k, v in raw.items()}
        ab = AnalysisBuilder(cfg)
        if extra_processors:
            ab.add_processors(*extra_processors)

        graph, _ = ab.build()
        return graph

    @staticmethod
    def warn_missing_group_members(
        analysis: PreselectionPhysicsAnalysis,
        sample_datasets: dict[str, list[str]] | None,
    ) -> None:
        """Warn when a grouped `sample_datasets` member was never discovered.

        DatasetHandler silently drops the whole group if any member is missing. Call after
        `analysis.initialize(...)`, when the event loop holds the kept (discovered ∩ requested) sets.
        """
        if sample_datasets is None or analysis.event_loop is None:
            return None

        discovered: set[str] = set()
        for attr in ("mc_datasets", "data_datasets"):
            datasets = getattr(analysis.event_loop, attr, None)
            if datasets is None:
                continue

            for ds in datasets:
                discovered.add(ds.name)

        for label, members in sample_datasets.items():
            missing = [m for m in members if m not in discovered]
            if missing:
                logging.warning(f"sample_datasets[{label!r}]: members {missing} not discovered!")

    def run_inference(self, model: ClosureModel, config: Configuration) -> str:
        """Run one full inference event loop and merge the hists. Returns the merged-store path."""
        inference_cfg = model.resolve_inference_cfg(self.cfg, self.source.name)

        # Optional factorized MC-weight posterior correction. Absent / `enabled: false`
        # -> `weight_plan` is None and `build_inference_module` takes the default path.
        weight_correction_raw = self.cfg.inference_config.get("weight_correction", None)
        weight_correction_block: dict[str, Any] | None = None
        if weight_correction_raw is not None:
            wc_container = OmegaConf.to_container(weight_correction_raw, resolve=True)
            if not isinstance(wc_container, dict):
                raise RuntimeError("inference_config.weight_correction must be a mapping.")
            weight_correction_block = {str(k): v for k, v in wc_container.items()}
        # Closure applies no focal correction (focal_gamma is cleared in resolve_inference_cfg), so
        # pass focal_gamma=None; `resolve_weight_correction` still enforces the mutual exclusion.
        weight_plan = resolve_weight_correction(
            weight_correction_block, model.blob, inference_cfg, None, self.source.name
        )

        model_module = model.build_inference_module(inference_cfg, weight_plan=weight_plan)
        input_spec = model.build_input_spec(inference_cfg, self._sort_by_variable())

        # per-class MC-weight sums for prior-corrected discriminants (frozen training yields)
        mc_class_weights = model.mc_class_weights(inference_cfg.task, self.source.name)
        if mc_class_weights is not None:
            logging.info(f"Using MC training yields read from the model for source {self.source.name!r}.")
        else:
            logging.warning(f"No MC training yields found for source {self.source.name!r}.")

        # run the analysis, then clean up in finally: shut the GPU server down first, then remove
        # the temp YAML - whether the event loop succeeds or raises
        analysis, dataloader_config, tmp_path = self._prepare_analysis()
        try:
            # wipe and recreate the per-source save dir so reruns don't accumulate stale pickles
            save_path = Path(analysis._save_path)
            if save_path.exists():
                shutil.rmtree(save_path)

            save_path.mkdir(parents=True, exist_ok=True)
            self.save_path = save_path

            # GPU server: dataloader workers send (X, *Xs) tensors here, get logits back over IPC
            num_workers = int(dataloader_config["num_workers"])
            inference_devices = resolve_device_list(config.experiment_config)
            if num_workers == 0 and len(inference_devices) > 1:
                inference_devices = inference_devices[:1]

            dl_context = str(dataloader_config["multiprocessing_context"])
            server_context = "forkserver" if dl_context == "fork" else dl_context

            inference_server = InferenceServer(
                models={"model": model_module},
                devices=inference_devices,
                num_workers=num_workers,
                server_id="closure_server",
                multiprocessing_context=server_context,
                compile_kwargs=self.settings.compile_kwargs,
            )
            inference_server.start()

            try:
                self._run_event_loop(analysis, inference_cfg, input_spec, model, mc_class_weights, inference_server)
            except Exception as e:
                raise RuntimeError(
                    f"Closure inference failed for source {self.source.name!r} (stage={self.stage_entry!r})."
                ) from e
            finally:
                inference_server.shutdown()

        finally:
            os.unlink(tmp_path)

        # server down + temp YAML removed: merge the per-dataset hist pickles
        return merge_hists(save_path)

    def _run_event_loop(
        self,
        analysis: PreselectionPhysicsAnalysis,
        inference_cfg: InferenceConfig,
        input_spec: ModelInputSpec,
        model: ClosureModel,
        mc_class_weights: dict[str, dict[str, Any]] | None,
        inference_server: InferenceServer,
    ) -> None:
        if self.save_path is None:
            raise ValueError("ClosureJob._run_event_loop called before save_path was set.")

        ensure_processors_registered()
        graph = self._build_preprocessing_graph(self.stage_processors, list(PROCESSORS_REGISTRY.values()))

        last_pre_node = graph.last_node
        if isinstance(last_pre_node, list):
            raise RuntimeError(f"inference_config.processors must be a chain, got {last_pre_node!r}.")

        # MLScoreProcessor packs (X, *Xs) and runs inference, needs class labels + class weights
        is_multiclass = inference_cfg.num_classes is None or inference_cfg.num_classes > 2
        ml_score = MLScoreProcessor(
            input_spec=input_spec,
            discriminants=self.settings.discriminant_configs,
            labels=model.labels_dict,
            mc_class_weights=mc_class_weights,
            stage="closure",
            model_key="model",
            is_multiclass=is_multiclass,
        )

        # the rest: stash discriminants on arrays, fill histograms, mark output
        discr_saver = DiscriminantArraysSaver("discriminants")
        hist_proc = ClosureHistsRoot(self.source_plot_configs, weight_field=self.settings.weight_field)
        inputs_proc = InputBranchesHandler(
            ClosureModel.required_branches(input_spec, self.settings.weight_field, self.settings.extra_branches)
        )
        output_cp = CheckpointProcessor("output")

        tail: list[Processor] = [inputs_proc, ml_score, discr_saver, hist_proc, output_cp]
        graph.add(*tail)

        tail_edges: list[tuple[str, str]] = [(last_pre_node, inputs_proc.name)]
        for prev, nxt in zip(tail, tail[1:]):
            tail_edges.append((prev.name, nxt.name))

        graph.connect(tail_edges)

        # `inference_server` is auto-injected onto MLScoreProcessor via global_attributes
        graph.global_attributes = {"inference_server": inference_server}
        graph.draw(str(self.save_path / "analysis_graph.pdf"))

        # discover ROOT files, drop datasets the user didn't ask for before any dataloader prep, then run
        analysis.add_analysis_graph(graph, postprocessors_graph=None)
        analysis.initialize(
            ntuple_location=self._ntuple_location(self.source),
            draw_graph=False,
            keep_datasets=keep_dataset_names(self.settings.sample_datasets),
        )

        self.warn_missing_group_members(analysis, self.settings.sample_datasets)
        analysis.run()

    def locate_existing_merged(self) -> str:
        """Recover this job's save_path and return its existing merged-store path (--plot-only)."""
        analysis, _, tmp_path = self._prepare_analysis()
        try:
            self.save_path = Path(analysis._save_path)
        finally:
            os.unlink(tmp_path)

        merged_path = os.path.join(str(self.save_path), "merged", "closure_merged_hists.p")
        if not os.path.exists(merged_path):
            raise ValueError(f"--plot-only requires the merged hist pickle at {merged_path}!")

        return merged_path

    def render(self, merged_path: str) -> None:
        """Render this job's closure PDF(s) from its merged store."""
        if self.save_path is None:
            raise ValueError("ClosureJob.render called before inference.")

        render_plots(
            save_path=self.save_path,
            merged_path=merged_path,
            plot_configs=self.source_plot_configs,
            pdf_tag_base=self.source.name if self.settings.multi_source else None,
            plot_kwargs=self.plot_kwargs,
            per_signal_plots=self.settings.per_signal_plots,
            plot_signal_overrides=self.settings.plot_signal_overrides,
        )


class ClosureRunner:
    """Run one event loop per `(stage, source)` job and combine the per-source results."""

    def __init__(self, cfg: DictConfig, config: Configuration, settings: ClosureSettings) -> None:
        self.cfg = cfg
        self.config = config
        self.settings = settings
        self.model: ClosureModel | None = None  # set by run() (full run only), plot-only needs none

    def run(self) -> None:
        torch.set_float32_matmul_precision(self.config.experiment_config.get("float32_matmul_precision", "high"))
        self.model = ClosureModel.load(self.config)

        if torch.cuda.is_initialized():
            raise RuntimeError("A CUDA context is already initialized before the closure inference loop!")

        jobs = self._jobs()
        merged_by_stage: dict[str | None, list[str]] = {}
        stage_plot_kwargs: dict[str | None, dict[str, Any]] = {}

        for job in jobs:
            merged_path = job.run_inference(self.model, self.config)
            merged_by_stage.setdefault(job.stage_entry, []).append(merged_path)
            stage_plot_kwargs.setdefault(job.stage_entry, job.plot_kwargs)
            job.render(merged_path)

        self._combine(jobs, merged_by_stage, stage_plot_kwargs, clean=True)

    def plot_only(self) -> None:
        jobs = self._jobs()
        merged_by_stage: dict[str | None, list[str]] = {}
        stage_plot_kwargs: dict[str | None, dict[str, Any]] = {}

        for job in jobs:
            merged_path = job.locate_existing_merged()
            merged_by_stage.setdefault(job.stage_entry, []).append(merged_path)
            stage_plot_kwargs.setdefault(job.stage_entry, job.plot_kwargs)
            job.render(merged_path)

        self._combine(jobs, merged_by_stage, stage_plot_kwargs, clean=False)

    def _jobs(self) -> list[ClosureJob]:
        stages: Sequence[str | None] = [None]
        if self.settings.stage_entries is not None:
            stages = self.settings.stage_entries

        jobs: list[ClosureJob] = []
        for stage_entry in stages:
            for source_name in self.settings.source_names:
                job = ClosureJob(self.cfg, self.settings, stage_entry, source_name)
                jobs.append(job)

        return jobs

    def _combine(
        self,
        jobs: list[ClosureJob],
        merged_by_stage: dict[str | None, list[str]],
        stage_plot_kwargs: dict[str | None, dict[str, Any]],
        clean: bool,
    ) -> None:
        """Combined plots: per-source merged stores summed histogram-by-histogram, one per stage."""
        if not self.settings.combine:
            return None

        run_root = next((job.save_path.parent for job in jobs if job.save_path is not None), None)
        if run_root is None:
            return None

        for stage_entry, stage_merged in merged_by_stage.items():
            combined_plot_configs = self.settings.labeled_plot_configs("combined", stage_entry)

            combined_dir = run_root / (f"combined_{stage_entry}" if self.settings.multi_stage else "combined")
            if clean and combined_dir.exists():
                shutil.rmtree(combined_dir)

            combined_dir.mkdir(parents=True, exist_ok=True)

            combined_merged = combine_merged_hists(stage_merged, combined_dir)

            render_plots(
                save_path=combined_dir,
                merged_path=combined_merged,
                plot_configs=combined_plot_configs,
                pdf_tag_base="combined",
                plot_kwargs=stage_plot_kwargs[stage_entry],
                per_signal_plots=self.settings.per_signal_plots,
                plot_signal_overrides=self.settings.plot_signal_overrides,
            )


def _closure_add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help=(
            "Skip the inference event loop and re-render the closure PDF from existing per-dataset hist pickles. "
            "Pair with `--run-name` to point at the directory of a prior full closure run."
        ),
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help=(
            "Override `experiment_config.run_name`. Closure outputs are saved under "
            "`<ANALYSIS_ML_RESULTS_DIR>/closure/<RUN_NAME>/<source>/`. "
        ),
    )


def _closure_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    run_name_override = getattr(args, "run_name", None)
    if run_name_override is not None:
        with open_dict(cfg.experiment_config):
            cfg.experiment_config.run_name = str(run_name_override)

    config = Configuration.from_omegaconf(cfg)
    config.set_run_name()
    config.setup_dirs(verbose=False)

    settings = ClosureSettings.from_cfg(cfg, config)
    runner = ClosureRunner(cfg, config, settings)

    if getattr(args, "plot_only", False):
        runner.plot_only()
    else:
        runner.run()


closure = Command(
    name="closure",
    help="Run a trained model over ROOT files and plot closure scores (discriminants).",
    add_args=_closure_add_args,
    run=_closure_run,
)
