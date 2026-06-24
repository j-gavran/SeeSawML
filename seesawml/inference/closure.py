import argparse
import logging
import math
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

import awkward as ak
import torch
import yaml
from f9columnar.analysis.analysis_builder import AnalysisBuilder, PreselectionPhysicsAnalysis
from f9columnar.analysis.config.analysis_config import PlotConfig
from f9columnar.analysis.merge_hists import MergedHistsBuilder
from f9columnar.analysis.plotting.plot_merged_hists import MergedHistsPlotter, ZMode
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
from f9columnar.submit.act_merger import ActMerger
from omegaconf import DictConfig, OmegaConf, open_dict

from seesawml.commands import Command
from seesawml.configuration import Configuration
from seesawml.inference.ml_mass import FixedMlMassInferenceWrapper, find_ml_mass_column_idx
from seesawml.inference.onnx_export import resolve_training_yields, swap_varlen_to_dense_sdp
from seesawml.inference.wrapper import InferenceConfig, InferenceWrapper
from seesawml.registry import PROCESSORS_REGISTRY, ensure_processors_registered
from seesawml.training.train import load_checkpoint
from seesawml.training.trainer_utils import resolve_device_list


class InputBranchesHandler(Processor):
    """Declare the branches the ROOT dataloader must read.

    `attach_branches` registers the requested fields with F9Columnar's
    branch-collection machinery; the dataloader's `filter_name` then
    materializes them into the awkward batch.
    """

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
                underflow=conf.underflow,
                overflow=conf.overflow,
                log=conf.log_hist_bins,
            )

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        weight = arrays[self.weight_field]

        for name, conf in self.plot_configs.items():
            data = arrays[conf.var_name]
            self.fill_hist1d(name, data, weight=weight)

        return {"arrays": arrays}


def _resolve_inference_cfg(
    backbone_inference: DictConfig,
    inference_cfg_block: DictConfig,
    embedders_cfg: dict[str, dict[str, Any]],
) -> InferenceConfig:
    """Merge the ONNX-export `backbone_config.inference` with closure overrides
    from `inference_config` and return a parsed `InferenceConfig`.

    `inference_config.num_classes: null` makes the wrapper return raw logits
    so MLDiscriminants applies softmax cleanly.
    """
    backbone_dct = OmegaConf.to_container(backbone_inference, resolve=True)
    overrides = OmegaConf.to_container(inference_cfg_block, resolve=True)
    if not isinstance(backbone_dct, dict) or not isinstance(overrides, dict):
        raise RuntimeError("backbone_config.inference and inference_config must both be mappings.")

    merged: dict[str, Any] = {str(k): v for k, v in backbone_dct.items()}
    overrides_str: dict[str, Any] = {str(k): v for k, v in overrides.items()}
    for key in ("source_id", "source_name", "task", "num_classes", "ml_mass"):
        if key in overrides_str:
            merged[key] = overrides_str[key]

    return InferenceConfig.from_embedders(embedders_cfg, merged)


def _build_input_spec(
    inference_cfg: InferenceConfig,
    composer_max_tokens: dict[str, int],
    sort_by_variable: dict[str, str] | None = None,
) -> ModelInputSpec:
    """Convert SeeSawML's `InferenceConfig` to the F9Columnar `ModelInputSpec`.

    `sort_by_variable` is the per-modality sort field map (typically pulled
    from the chosen source's `collate.sort_by_variable`); the processor sorts
    each event's particle list descending by this field before padding so
    closure mirrors training's `sort_by_variable`.
    """
    flat: list[FlatModalityLayout] = []
    for fm in inference_cfg.flat:
        flat.append(FlatModalityLayout(modality=fm.modality, columns=list(fm.columns)))

    sort_map = dict(sort_by_variable or {})

    jagged: list[JaggedModalityLayout] = []
    for jm in inference_cfg.jagged:
        if jm.modality not in composer_max_tokens:
            raise KeyError(
                f"composer.expected_max_tokens missing entry for jagged modality {jm.modality!r} "
                f"(known: {sorted(composer_max_tokens)})."
            )

        valid_type_values: list[int] | None = None
        if jm.valid_type_values is not None:
            valid_type_values = []
            for v in jm.valid_type_values:
                valid_type_values.append(int(v))

        jagged.append(
            JaggedModalityLayout(
                modality=jm.modality,
                columns=list(jm.columns),
                max_length=int(composer_max_tokens[jm.modality]),
                valid_type_field=jm.valid_type_field,
                valid_type_values=valid_type_values,
                sort_by_variable=sort_map.get(jm.modality),
            )
        )

    return ModelInputSpec(flat=flat, jagged=jagged)


def _required_branches(input_spec: ModelInputSpec, weight_field: str, extra_branches: list[str]) -> list[str]:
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


def _resolve_source(cfg: DictConfig, source_name: str) -> DictConfig:
    """Locate `dataset_config.sources[*]` by name.

    Names are the unique identifier per source. `source_id` can be shared across
    sources (e.g. Run2/Run3 mapping to the same id-keyed model params), so
    name-based lookup is the only unambiguous option.
    """
    for src in cfg.dataset_config.sources:
        if str(src.name) == str(source_name):
            return src

    known_names: list[str] = []
    for s in cfg.dataset_config.sources:
        known_names.append(str(s.name))

    raise RuntimeError(
        f"inference_config.source_name={source_name!r} not found in dataset_config.sources (known: {known_names})."
    )


def _ntuple_location(source: DictConfig) -> str:
    """Return the directory PreselectionPhysicsAnalysis should glob `**/*.root` under."""
    paths = list(source.data.paths)
    if not paths:
        raise RuntimeError(f"Source {source.name!r} has no data.paths!")

    candidates: list[str] = []
    for p in paths:
        candidates.append(os.path.dirname(p.replace("*", "")) or "/")
    common = os.path.commonpath(candidates)
    if not os.path.isdir(common):
        raise RuntimeError(
            f"Source {source.name!r}: resolved ntuple_location {common!r} is not a directory "
            f"(from data.paths {paths!r})."
        )
    return common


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
            raise RuntimeError(f"StageSplitProcessor.stage={stage!r} has no residues declared; cannot derive z_scale.")

        z_scale = float(divisor) / float(len(residues))
        logging.info(
            f"Auto-derived z_scale={z_scale:.3f} from StageSplitProcessor "
            f"(stage={stage!r}, divisor={divisor}, residues={list(residues)})."
        )
        return z_scale

    return None


def _build_preprocessing_graph(
    processors_block: DictConfig,
    extra_processors: list[type[Processor]],
) -> ProcessorsGraph:
    """Parse `inference_config.processors` into a `ProcessorsGraph`.

    Same parsing path `f9columnar.ml.sources.CombinedSourcesBuilder._build_processors_graph`
    uses for per-source training preprocessing — `AnalysisBuilder` consumes a
    `{section: {chain: [...], <ClassName>: {<kwargs>}}}` mapping and returns a
    fully-instantiated graph. `extra_processors` are SeeSawML's user-defined
    classes (`ScaleBranchProcessor`, `RemoveInvalidParticlesProcessor`,
    `SafeCastProcessor`, `StageSplitProcessor`, ...).
    """
    raw = OmegaConf.to_container(processors_block, resolve=True)
    if not isinstance(raw, dict):
        raise RuntimeError("inference_config.processors must be a mapping.")

    cfg: dict[str, Any] = {}
    for k, v in raw.items():
        cfg[str(k)] = v

    ab = AnalysisBuilder(cfg)
    if extra_processors:
        ab.add_processors(*extra_processors)
    graph, _ = ab.build()
    return graph


def _mc_class_weights_from_model(
    backbone: torch.nn.Module,
    task_name: str,
    source_name: str,
    labels: dict[str, int] | None,
) -> dict[str, dict[str, Any]] | None:
    """Read the frozen per-class MC training yields for `source_name`."""
    yields = resolve_training_yields(backbone, task_name)

    if not yields or source_name not in yields:
        return None

    if not labels:
        return None

    sum_w: dict[str, float] = {}
    for class_name, weight in yields[source_name].items():
        if class_name not in labels:
            continue

        sum_w[str(labels[class_name])] = float(weight)

    return {"closure": {"sum_w": sum_w}}


def _parse_discriminant_configs(
    plotting_block: dict[str, Any],
) -> tuple[dict[str, PlotConfig], list[DiscriminantConfig]]:
    """Build PlotConfigs (for histograms) + DiscriminantConfigs (for MLDiscriminants)."""
    plot_configs: dict[str, PlotConfig] = {}
    discriminant_configs: list[DiscriminantConfig] = []
    available = set(MLDiscriminants.DISCRIMINANTS.keys())

    for name, conf in plotting_block.items():
        plot_conf = PlotConfig(**conf)
        if not plot_conf.var_name:
            plot_conf.var_name = name

        if plot_conf.group_key is None:
            plot_conf.group_key = "proc_histogram"

        plot_configs[name] = plot_conf

        if plot_conf.var_name in available:
            discriminant_configs.append(DiscriminantConfig(name=plot_conf.var_name, **plot_conf.kwargs))

    return plot_configs, discriminant_configs


def _resolve_dataloader_config(source: DictConfig, overrides_block: Any) -> dict[str, Any]:
    """Resolve the closure dataloader settings from `source.data`, then patch them with
    the optional `inference_config.dataloader_overrides`.
    """
    src_data = source.data
    resolved: dict[str, Any] = {
        "step_size": int(src_data.step_size),
        "key": str(src_data.key),
        "num_workers": int(src_data.get("num_workers", 0)),
        "prefetch_factor": int(src_data.get("prefetch_factor", 2)),
        "pin_memory": bool(src_data.get("pin_memory", False)),
        "multiprocessing_context": str(src_data.get("multiprocessing_context", "forkserver")),
    }

    if not overrides_block:
        return resolved

    if OmegaConf.is_config(overrides_block):
        overrides_raw = OmegaConf.to_container(overrides_block, resolve=True)
    else:
        overrides_raw = overrides_block

    overrides = {str(k): v for k, v in overrides_raw.items()}

    _allowed_overrides: frozenset[str] = frozenset(
        {
            "step_size",
            "num_workers",
            "prefetch_factor",
            "pin_memory",
            "multiprocessing_context",
        }
    )

    unknown = set(overrides) - _allowed_overrides
    if unknown:
        raise ValueError(
            f"`dataloader_overrides` contains unknown keys: {sorted(unknown)}. Allowed: {sorted(_allowed_overrides)}."
        )

    for key in ("step_size", "num_workers", "prefetch_factor"):
        if key in overrides:
            resolved[key] = int(overrides[key])

    if "pin_memory" in overrides:
        resolved["pin_memory"] = bool(overrides["pin_memory"])

    if "multiprocessing_context" in overrides:
        resolved["multiprocessing_context"] = str(overrides["multiprocessing_context"])

    logging.info(f"Applied dataloader_overrides for source {source.name!r}: {overrides}.")
    return resolved


def _build_tmp_analysis_yaml(
    dataloader_config: dict[str, Any],
    plot_configs: dict[str, PlotConfig],
    plot_signals: list[str] | None,
) -> tuple[Any, str]:
    """Materialize the YAML that PreselectionPhysicsAnalysis ingests.

    `dataloader_config` is the resolved settings dict from `_resolve_dataloader_config`.
    Returns the open temp-file handle (caller must close it after the
    analysis run is done) and its path.
    """
    results_path = os.environ["ANALYSIS_ML_RESULTS_DIR"]
    data_path = os.environ.get("ANALYSIS_ML_DATA_DIR") or results_path

    common_block: dict[str, Any] = {
        "common": {
            "results_path": results_path,
            "data_path": data_path,
        }
    }

    dataloader_block: dict[str, Any] = {
        "dataloader_config": {
            "step_size": int(dataloader_config["step_size"]),
            "key": str(dataloader_config["key"]),
            "num_workers": int(dataloader_config["num_workers"]),
            "prefetch_factor": int(dataloader_config["prefetch_factor"]),
            "pin_memory": bool(dataloader_config["pin_memory"]),
            "multiprocessing_context": str(dataloader_config["multiprocessing_context"]),
        }
    }

    plotting_block: dict[str, Any] = {name: _plot_config_to_yaml(conf) for name, conf in plot_configs.items()}
    if plot_signals is not None:
        plotting_block["plot_signals"] = list(plot_signals)

    merged: dict[str, Any] = {**common_block, **dataloader_block, "plotting": plotting_block}

    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False)
    yaml.safe_dump(merged, tmp)
    tmp.close()
    return tmp, tmp.name


def _plot_config_to_yaml(conf: PlotConfig) -> dict[str, Any]:
    """Round-trip a PlotConfig through the same fields the YAML loader sets."""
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


def _keep_dataset_names(sample_datasets: dict[str, list[str]] | None) -> set[str] | None:
    """Real event-loop dataset names to keep, so EWK/VH/etc. can be plotted
    alongside the training-class datasets without reading every ROOT file.
    """
    if sample_datasets is None:
        return None

    return {name for samples in sample_datasets.values() for name in samples}


def _merge_hists(save_path: Path) -> str:
    """Merge per-dataset hist pickles under `save_path` into one store.

    Returns the path to the merged `signal_closure_merged_hists.p` pickle.
    """
    merger = ActMerger(job_name="signal_closure", job_submit_dir=str(save_path))
    merger.merge()
    return os.path.join(merger.merged_dir, "signal_closure_merged_hists.p")


def _plot_merged_hists(
    save_path: Path,
    merged_path: str,
    plot_configs: dict[str, PlotConfig],
    sample_datasets: dict[str, list[str]] | None,
    plot_signals: list[str] | None,
    plot_sb: bool,
    plot_z: bool,
    z_mode: ZMode,
    z_scale: float | None,
    neff_threshold: float | None,
    sb_threshold: float | None,
    stage: str | None,
) -> str:
    # build the plotter on top of the merged store
    builder = MergedHistsBuilder(merged_path, sample_datasets=sample_datasets)
    plotter = MergedHistsPlotter(builder)

    stage_prefix = f"{stage}_" if stage else ""

    # plot config (one PlotConfig per variable, wrapped in a list as multi_plot expects)
    plot_pdf = save_path / f"{stage_prefix}signal_closure.pdf"
    multi_plot_configs = {name: [conf] for name, conf in plot_configs.items()}

    # restrict the plotter to the configured datasets only
    datasets_filter: list[str] | None = None
    keep_names = _keep_dataset_names(sample_datasets)
    if keep_names is not None:
        datasets_filter = [f"^{re.escape(name)}$" for name in sorted(keep_names)]

    scale_z = 1.0 / math.sqrt(z_scale) if z_scale is not None else None

    # render the PDF and capture the yields table
    logging.info(f"Using Z mode: {z_mode}, z_scale: {z_scale}, stage: {stage}.")
    yields_str = plotter.multi_plot(
        plot_configs=multi_plot_configs,
        save_path=str(plot_pdf),
        yields=True,
        datasets=datasets_filter,
        plot_signals=plot_signals,
        plot_sb=plot_sb,
        plot_z=plot_z,
        z_mode=z_mode,
        scale_z=scale_z,
        neff_threshold=neff_threshold,
        sb_threshold=sb_threshold,
    )

    # promote the PDF + yields out of the per-source subdir to the run root
    final_dir = save_path.parent
    final_dir.mkdir(parents=True, exist_ok=True)

    final_pdf = final_dir / plot_pdf.name
    shutil.move(str(plot_pdf), str(final_pdf))

    yields_file = final_dir / f"{stage_prefix}closure_yields.txt"
    with open(yields_file, "w") as f:
        f.write(yields_str)

    logging.info(f"Saved closure plots to {final_pdf}.")
    return str(final_pdf)


def _closure_plot_only(cfg: DictConfig, config: Configuration) -> None:
    """Re-render the closure PDF from an already processed closure run.

    Skips checkpoint loading and the event loop. Reuses the per-dataset hist
    pickles produced by a previous full `seesawml closure` invocation and
    re-runs the merge + plot stages against them.
    """
    sample_datasets_raw = cfg.inference_config.get("sample_datasets", None)
    sample_datasets: dict[str, list[str]] | None = None
    if sample_datasets_raw is not None:
        sample_datasets = {}
        for k, v in sample_datasets_raw.items():
            entries: list[str] = []
            for x in v:
                entries.append(str(x))
            sample_datasets[str(k)] = entries

    plot_signals_raw = cfg.inference_config.get("plot_signals", None)
    plot_signals: list[str] | None = None
    if plot_signals_raw is not None:
        plot_signals = []
        for x in plot_signals_raw:
            plot_signals.append(str(x))

    plotting_raw = cfg.inference_config.get("plotting_config", None)
    if plotting_raw is None:
        raise RuntimeError("inference_config.plotting_config is required.")

    plotting_dct = OmegaConf.to_container(plotting_raw, resolve=True)
    if not isinstance(plotting_dct, dict):
        raise RuntimeError("inference_config.plotting_config must be a mapping.")

    plotting_dct_str: dict[str, Any] = {str(k): v for k, v in plotting_dct.items()}
    parsed_plot_configs, _ = _parse_discriminant_configs(plotting_dct_str)

    # resolve source directly from inference_config / backbone_config (no checkpoint needed for plotting)
    source_name_raw = cfg.inference_config.get("source_name", None)
    if source_name_raw is None:
        source_name_raw = cfg.backbone_config.inference.get("source_name", None)
    if source_name_raw is None:
        raise RuntimeError("source_name must be set in inference_config or backbone_config.inference.")
    source = _resolve_source(cfg, str(source_name_raw))

    # build the same tmp YAML / PreselectionPhysicsAnalysis the full path uses, only to recover save_path
    dataloader_config = _resolve_dataloader_config(source, cfg.inference_config.get("dataloader_overrides", None))
    _, tmp_path = _build_tmp_analysis_yaml(
        dataloader_config=dataloader_config,
        plot_configs=parsed_plot_configs,
        plot_signals=plot_signals,
    )

    run_name = config.experiment_config.run_name or "closure"
    save_subdir = os.path.join("signal_closure", run_name, source.name)

    analysis = PreselectionPhysicsAnalysis(
        config_file=tmp_path,
        local_job_name="signal_closure",
        save_subdir=save_subdir,
        is_hdf5_preselection=False,
    )
    analysis.build_analysis_config(keep=["common", "samples", "dataloader", "plotting_config"])
    os.unlink(tmp_path)

    save_path = Path(analysis._save_path)
    merged_path = os.path.join(str(save_path), "merged", "signal_closure_merged_hists.p")
    if not os.path.exists(merged_path):
        raise RuntimeError(
            f"--plot-only requires the merged hist pickle at {merged_path}, but it does not exist. "
            "Run `seesawml closure` (without --plot-only) first."
        )

    # z_scale + stage are derived from the same processors block the full flow uses
    processors_block = cfg.inference_config.get("processors", None)
    if processors_block is None:
        raise RuntimeError("inference_config.processors is required (used to derive z_scale and stage).")

    stage = _get_stage_from_processors(processors_block)
    if bool(cfg.inference_config.get("apply_z_scale", True)):
        z_scale = _derive_z_scale_from_stage_split(processors_block)
    else:
        logging.info("Z-scaling disabled via inference_config.apply_z_scale=false.")
        z_scale = None

    neff_threshold_raw = cfg.inference_config.get("neff_threshold", None)
    neff_threshold = float(neff_threshold_raw) if neff_threshold_raw is not None else None

    sb_threshold_raw = cfg.inference_config.get("sb_threshold", None)
    sb_threshold = float(sb_threshold_raw) if sb_threshold_raw is not None else None

    _plot_merged_hists(
        save_path=save_path,
        merged_path=merged_path,
        plot_configs=parsed_plot_configs,
        sample_datasets=sample_datasets,
        plot_signals=plot_signals,
        plot_sb=bool(cfg.inference_config.get("plot_sb", False)),
        plot_z=bool(cfg.inference_config.get("plot_z", False)),
        z_mode=str(cfg.inference_config.get("z_mode", "per_bin")),  # type: ignore[arg-type]
        z_scale=z_scale,
        neff_threshold=neff_threshold,
        sb_threshold=sb_threshold,
        stage=stage,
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
            "Override `experiment_config.run_name`. Closure outputs live under "
            "`<ANALYSIS_ML_RESULTS_DIR>/signal_closure/<RUN_NAME>/<source>/`. "
            "Use this on the initial run to give the directory a stable name, then pass the same name "
            "alongside `--plot-only` to re-plot it. Without this flag a fresh timestamped name is auto-generated."
        ),
    )


def _closure_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    # `--run-name` overrides the auto-generated timestamped run name so plot-only reruns can
    # target a previous closure's output directory. Must happen before `set_run_name()` because
    # that helper keeps any pre-set `experiment_config.run_name` verbatim.
    run_name_override = getattr(args, "run_name", None)
    if run_name_override is not None:
        with open_dict(cfg.experiment_config):
            cfg.experiment_config.run_name = str(run_name_override)

    # resolve the run name and output dirs from the Hydra-composed config
    config = Configuration.from_omegaconf(cfg)
    config.set_run_name()
    config.setup_dirs(verbose=False)

    if getattr(args, "plot_only", False):
        _closure_plot_only(cfg, config)
        return None

    torch.set_float32_matmul_precision(config.experiment_config.get("float32_matmul_precision", "high"))

    # load the trained UnifiedLightningModule from disk
    ckpt = config.resolve_load_path()
    if not ckpt:
        raise RuntimeError("`seesawml closure` requires a checkpoint via `backbone_config.checkpoint.load`.")

    lmodule = load_checkpoint(ckpt, disable_compile=True)
    backbone = lmodule.model

    # pull model_conf.embedders off the loaded checkpoint to derive flat/jagged modality layouts
    model_conf = lmodule.hparams.get("model_conf")
    if model_conf is None or "embedders" not in model_conf:
        raise RuntimeError("Loaded checkpoint has no `model_conf.embedders`; cannot resolve inference config.")

    embedders_raw = OmegaConf.to_container(model_conf.embedders, resolve=True)
    if not isinstance(embedders_raw, dict):
        raise RuntimeError("model_conf.embedders must be a mapping.")

    embedders_cfg: dict[str, dict[str, Any]] = {
        str(k): {str(kk): vv for kk, vv in v.items()} if isinstance(v, dict) else {} for k, v in embedders_raw.items()
    }

    # merge backbone's ONNX-export inference block with closure-time overrides (num_classes -> null)
    inference_cfg = _resolve_inference_cfg(
        backbone_inference=cfg.backbone_config.inference,
        inference_cfg_block=cfg.inference_config,
        embedders_cfg=embedders_cfg,
    )

    # composer.expected_max_tokens supplies the per-modality padding length (matches training)
    composer_max_tokens: dict[str, int] = {}
    composer_cfg = model_conf.get("composer")
    if composer_cfg is not None:
        raw_max = composer_cfg.get("expected_max_tokens")
        if raw_max is not None:
            composer_max_tokens = {str(k): int(v) for k, v in raw_max.items()}

    if not composer_max_tokens and inference_cfg.jagged:
        raise RuntimeError("Closure plot requires `model_conf.composer.expected_max_tokens` for jagged padding.")

    # wrap the backbone for single-source / single-task inference (mirrors what production ONNX runs)
    wrapped = InferenceWrapper(backbone=backbone, cfg=inference_cfg)
    wrapped.eval()

    # MLScoreProcessor feeds dense (B, N, F) tensors, so a varlen-trained backbone must be rebuilt onto the dense SDP path
    swap_varlen_to_dense_sdp(wrapped)

    # parametric-mass override: bake `inference_config.ml_mass` into the flat `mlmass` column
    # before each forward, matching the ONNX-export path (FixedMlMassInferenceWrapper).
    model_module: torch.nn.Module = wrapped
    if inference_cfg.ml_mass is not None:
        if not inference_cfg.flat:
            raise RuntimeError(
                "inference_config.ml_mass is set but no flat modalities are configured - the wrapper has no "
                "flat `X` tensor to override."
            )

        flat_columns: list[str] = []
        for fm in inference_cfg.flat:
            flat_columns.extend(fm.columns)

        ml_mass_idx = find_ml_mass_column_idx(flat_columns)
        if ml_mass_idx is None:
            raise RuntimeError(
                "inference_config.ml_mass is set but no flat column named `mlmass` (case-insensitive substring) "
                f"was found among the configured flat columns: {flat_columns}."
            )

        logging.info(f"Setting mlmass column (idx={ml_mass_idx}) to {inference_cfg.ml_mass} GeV.")
        model_module = FixedMlMassInferenceWrapper(
            inner=wrapped,
            ml_mass_feature_idx=ml_mass_idx,
            ml_mass=inference_cfg.ml_mass,
        )
        model_module.eval()

    # name is the unique source identifier; source_id can be shared across sources
    source = _resolve_source(cfg, inference_cfg.source_name)

    # the columnar pipeline pads jagged inputs to `composer.expected_max_tokens`, so the source's collate
    # config must agree (varlen ROOT sources need to be reconfigured to padding before running this command)
    source_layout = str(source.collate.get("layout", "varlen"))
    if source_layout != "padding":
        raise RuntimeError(
            f"closure requires source {source.name!r} to use `collate.layout: padding`, got {source_layout!r}. "
            "ROOT closure plotting only supports the dense / padded layout."
        )

    # resolve the closure dataloader settings
    dataloader_config = _resolve_dataloader_config(source, cfg.inference_config.get("dataloader_overrides", None))

    # mirror the source's `collate.sort_by_variable` so MLScoreProcessor sorts each event's particle list
    # by the same field (descending) before clipping to max_length — same top-N selection training saw
    sort_by_variable_raw = source.collate.get("sort_by_variable", None)
    sort_by_variable: dict[str, str] = {}
    if sort_by_variable_raw is not None:
        for k, v in sort_by_variable_raw.items():
            sort_by_variable[str(k)] = str(v)

    input_spec = _build_input_spec(inference_cfg, composer_max_tokens, sort_by_variable=sort_by_variable)

    # closure-time scalars from inference_config
    weight_field = str(cfg.inference_config.get("weight_field", "eventWeight"))

    # any branches the dataloader must read beyond what the model needs (e.g. eventNumber for StageSplit)
    extra_branches_raw = cfg.inference_config.get("extra_branches", None)
    extra_branches: list[str] = []
    if extra_branches_raw is not None:
        for b in extra_branches_raw:
            extra_branches.append(str(b))

    # which discovered ROOT datasets to keep in the closure plot
    sample_datasets_raw = cfg.inference_config.get("sample_datasets", None)
    sample_datasets: dict[str, list[str]] | None = None
    if sample_datasets_raw is not None:
        sample_datasets = {}
        for k, v in sample_datasets_raw.items():
            entries: list[str] = []
            for x in v:
                entries.append(str(x))
            sample_datasets[str(k)] = entries

    # which class names get the "signal" treatment in S/B and Z plots
    plot_signals_raw = cfg.inference_config.get("plot_signals", None)
    plot_signals: list[str] | None = None
    if plot_signals_raw is not None:
        plot_signals = []
        for x in plot_signals_raw:
            plot_signals.append(str(x))

    # plotting_config -> (PlotConfig per variable, DiscriminantConfig per matching variable name)
    plotting_raw = cfg.inference_config.get("plotting_config", None)
    if plotting_raw is None:
        raise RuntimeError("inference_config.plotting_config is required.")

    plotting_dct = OmegaConf.to_container(plotting_raw, resolve=True)
    if not isinstance(plotting_dct, dict):
        raise RuntimeError("inference_config.plotting_config must be a mapping.")

    plotting_dct_str: dict[str, Any] = {}
    for k, v in plotting_dct.items():
        plotting_dct_str[str(k)] = v

    parsed_plot_configs, discriminant_configs = _parse_discriminant_configs(plotting_dct_str)

    # class-name -> class-index map drives label resolution for the discriminants
    classes_global = model_conf.get("classes", None)
    if OmegaConf.is_config(classes_global):
        classes_resolved = OmegaConf.to_container(classes_global, resolve=True)
    else:
        classes_resolved = classes_global

    classes_list: list[str] = []
    if isinstance(classes_resolved, list):
        for name in classes_resolved:
            classes_list.append(str(name))

    labels_dict: dict[str, int] | None = None
    if classes_list:
        labels_dict = {}
        for i, name in enumerate(classes_list):
            labels_dict[name] = i

    mc_class_weights = _mc_class_weights_from_model(backbone, inference_cfg.task, source.name, labels_dict)
    if mc_class_weights is not None:
        logging.info(f"Using MC training yields read from the model for source {source.name!r}.")
    else:
        logging.warning(f"No MC training yields found for source {source.name!r}.")

    # synthesize the AnalysisConfig YAML PreselectionPhysicsAnalysis ingests
    _, tmp_path = _build_tmp_analysis_yaml(
        dataloader_config=dataloader_config,
        plot_configs=parsed_plot_configs,
        plot_signals=plot_signals,
    )

    # output goes under signal_closure/<run_name>/<source>/ to keep multiple runs separate
    run_name = config.experiment_config.run_name or "closure"
    save_subdir = os.path.join("signal_closure", run_name, source.name)

    analysis = PreselectionPhysicsAnalysis(
        config_file=tmp_path,
        local_job_name="signal_closure",
        save_subdir=save_subdir,
        is_hdf5_preselection=False,
    )
    analysis.build_analysis_config(keep=["common", "samples", "dataloader", "plotting_config"])

    # wipe and recreate the per-source save dir so reruns don't accumulate stale pickles
    save_path = Path(analysis._save_path)
    if save_path.exists():
        shutil.rmtree(save_path)

    save_path.mkdir(parents=True, exist_ok=True)

    # GPU server: dataloader workers send (X, *Xs) tensors here, get logits back over IPC queues
    num_workers = int(dataloader_config["num_workers"])
    inference_devices = resolve_device_list(config.experiment_config)
    if num_workers == 0 and len(inference_devices) > 1:
        inference_devices = inference_devices[:1]

    inference_server = InferenceServer(
        models={"model": model_module},
        devices=inference_devices,
        num_workers=num_workers,
        server_id="closure_server",
        multiprocessing_context=str(dataloader_config["multiprocessing_context"]),
    )
    inference_server.start()

    # build the user-defined preprocessing chain (Scale / Invalid / Cast / optional StageSplit)
    processors_block = cfg.inference_config.get("processors", None)
    if processors_block is None:
        raise RuntimeError("inference_config.processors is required (preprocessing chain).")

    extra_proc_classes: list[type[Processor]] = []
    ensure_processors_registered()
    for proc_cls in PROCESSORS_REGISTRY.values():
        extra_proc_classes.append(proc_cls)

    graph = _build_preprocessing_graph(processors_block, extra_proc_classes)

    last_pre_node = graph.last_node
    if isinstance(last_pre_node, list):
        raise RuntimeError(
            f"inference_config.processors must yield a linear chain ending in one node, got {last_pre_node!r}."
        )

    # MLScoreProcessor packs (X, *Xs) and runs inference; needs class labels + class weights for discriminants
    is_multiclass = inference_cfg.num_classes is None or inference_cfg.num_classes > 2

    ml_score = MLScoreProcessor(
        input_spec=input_spec,
        discriminants=discriminant_configs,
        labels=labels_dict,
        mc_class_weights=mc_class_weights,
        stage="closure",
        model_key="model",
        is_multiclass=is_multiclass,
    )

    # the rest of the tail: stash discriminants on arrays, fill histograms, mark output
    discr_saver = DiscriminantArraysSaver("discriminants")
    hist_proc = ClosureHistsRoot(parsed_plot_configs, weight_field=weight_field)
    inputs_proc = InputBranchesHandler(_required_branches(input_spec, weight_field, extra_branches))
    output_cp = CheckpointProcessor("output")

    # splice the tail onto the user's preprocessing chain at last_pre_node
    tail: list[Processor] = [inputs_proc, ml_score, discr_saver, hist_proc, output_cp]
    graph.add(*tail)

    tail_edges: list[tuple[str, str]] = [(last_pre_node, inputs_proc.name)]
    for prev, nxt in zip(tail, tail[1:]):
        tail_edges.append((prev.name, nxt.name))
    graph.connect(tail_edges)

    # `inference_server` is auto-injected onto MLScoreProcessor via global_attributes
    graph.global_attributes = {"inference_server": inference_server}
    graph.draw(str(save_path / "analysis_graph.pdf"))

    # discover ROOT files, drop datasets the user didn't ask for before any dataloader prep, then run
    analysis.add_analysis_graph(graph, postprocessors_graph=None)
    analysis.initialize(
        ntuple_location=_ntuple_location(source),
        draw_graph=False,
        keep_datasets=_keep_dataset_names(sample_datasets),
    )
    analysis.run()

    # cleanup: stop the GPU server and remove the temp config
    inference_server.shutdown()
    os.unlink(tmp_path)

    # derive the Z-scaling from the StageSplitProcessor unless the user disabled it
    stage = _get_stage_from_processors(processors_block)
    if bool(cfg.inference_config.get("apply_z_scale", True)):
        z_scale = _derive_z_scale_from_stage_split(processors_block)
    else:
        logging.info("Z-scaling disabled via inference_config.apply_z_scale=false.")
        z_scale = None

    neff_threshold_raw = cfg.inference_config.get("neff_threshold", None)
    neff_threshold = float(neff_threshold_raw) if neff_threshold_raw is not None else None

    sb_threshold_raw = cfg.inference_config.get("sb_threshold", None)
    sb_threshold = float(sb_threshold_raw) if sb_threshold_raw is not None else None

    # merge the per-dataset hist pickles and render the closure PDF
    save_path = Path(analysis._save_path)
    merged_path = _merge_hists(save_path)
    _plot_merged_hists(
        save_path=save_path,
        merged_path=merged_path,
        plot_configs=parsed_plot_configs,
        sample_datasets=sample_datasets,
        plot_signals=plot_signals,
        plot_sb=bool(cfg.inference_config.get("plot_sb", False)),
        plot_z=bool(cfg.inference_config.get("plot_z", False)),
        z_mode=str(cfg.inference_config.get("z_mode", "per_bin")),  # type: ignore[arg-type]
        z_scale=z_scale,
        neff_threshold=neff_threshold,
        sb_threshold=sb_threshold,
        stage=stage,
    )


closure = Command(
    name="closure",
    help="Run a trained UnifiedLightningModule over ROOT files (single source + task) and plot closure discriminants.",
    add_args=_closure_add_args,
    run=_closure_run,
)
