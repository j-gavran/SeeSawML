import glob
import logging
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import IO, Any

import awkward as ak
import hydra
import torch
import yaml
from f9columnar.analysis.analysis_builder import PreselectionPhysicsAnalysis
from f9columnar.analysis.config.analysis_config import PlotConfig
from f9columnar.analysis.merge_hists import MergedHistsBuilder
from f9columnar.analysis.plotting.plot_merged_hists import MergedHistsPlotter
from f9columnar.histograms import HistogramProcessor, LabelSplitHistogramProcessor
from f9columnar.ml.inference_server import InferenceServer
from f9columnar.ml.ml_score import (
    DiscriminantArraysSaver,
    DiscriminantConfig,
    MLDiscriminants,
    MLScoreProcessor,
    ModelMetadata,
    ValidProcessor,
)
from f9columnar.processors import CheckpointProcessor, Processor, ProcessorsGraph
from f9columnar.submit.act_merger import ActMerger
from f9columnar.utils.hdf5_dataloader_helpers import get_column_selection, get_hdf5_metadata
from f9columnar.utils.hdf5_to_awkward import WeightedDatasetBatchToAwkward
from f9columnar.utils.helpers import load_pickle
from hydra.utils import to_absolute_path
from omegaconf import DictConfig

from seesawml.signal.models.ml_mass import wrap_fixed_ml_mass
from seesawml.signal.training.sig_bkg_trainer import load_sig_bkg_model
from seesawml.signal.utils import FullSignalSetupFn
from seesawml.utils.helpers import setup_analysis_dirs
from seesawml.utils.loggers import setup_logger


class InputBranchesHandler(Processor):
    def __init__(self, branches: list[str], weight_field: str, prefix: str = "") -> None:
        super().__init__(name=f"{prefix}inputBranchesHandler")
        self.attach_branches(branches + [weight_field])

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        return {"arrays": arrays}


class ScaleJaggedBranchesHandler(Processor):
    def __init__(self, to_gev_jagged: list[str] | None = None, prefix: str = "") -> None:
        super().__init__(name=f"{prefix}scaleJaggedBranchesHandler")
        self.to_gev_jagged = set(to_gev_jagged) if to_gev_jagged is not None else None

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        if self.to_gev_jagged is not None:
            for f in arrays.fields:
                _, sep, suffix = f.rpartition("_")
                if sep and suffix in self.to_gev_jagged:
                    arrays[f] = arrays[f] / 1000.0

        return {"arrays": arrays}


class ClosureHists(HistogramProcessor):
    _skip_auto_count = True

    def __init__(self, plot_configs: dict[str, PlotConfig], weight_field: str, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.plot_configs = plot_configs
        self.weight_field = weight_field
        self._setup_plot_hists()

        self._check_is_data = False

        self._tot = 0

    def _setup_plot_hists(self) -> None:
        for name, conf in self.plot_configs.items():
            if conf.hist_range is not None:
                lower, upper = conf.hist_range
            else:
                lower, upper = None, None

            bins = conf.hist_bins if conf.hist_bins is not None else None
            edges = conf.hist_edges if conf.hist_edges is not None else None

            self.make_hist1d(name, nbins=bins, lower=lower, upper=upper, bins=edges, log=conf.log_hist_bins)

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        weight = arrays[self.weight_field]

        for name, plot_conf in self.plot_configs.items():
            data = arrays[plot_conf.var_name]
            self.fill_hist1d(name, data, weight=weight)

        return {"arrays": arrays}


class ClosureHistsRoot(ClosureHists):
    def __init__(self, plot_configs: dict[str, PlotConfig], weight_field: str, prefix: str = "") -> None:
        super().__init__(plot_configs, weight_field, prefix=prefix)


class ClosureHistsHdf5(ClosureHists, LabelSplitHistogramProcessor):
    def __init__(
        self,
        plot_configs: dict[str, PlotConfig],
        weight_field: str,
        labels: dict[str, int],
        label_field: str = "label",
        data_labels: set[str] | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            plot_configs,
            weight_field,
            labels=labels,
            label_field=label_field,
            data_labels=data_labels,
            prefix=prefix,
        )


def _parse_score_cut(score_cut: tuple[float | None, float | None] | None) -> tuple[float, float]:
    if score_cut is None:
        return (float("-inf"), float("inf"))

    if not isinstance(score_cut, tuple) or len(score_cut) != 2:
        raise ValueError("score_cut must be a tuple of (min_score, max_score).")

    lo = float(score_cut[0]) if score_cut[0] is not None else float("-inf")
    hi = float(score_cut[1]) if score_cut[1] is not None else float("inf")

    if lo >= hi:
        raise ValueError("score_cut must be a tuple of (min_score, max_score) with min_score < max_score.")

    return (lo, hi)


def _build_tmp_config(
    config: DictConfig,
) -> tuple[IO[str], dict[str, Any], dict[str, PlotConfig], tuple[float, float], float | list[float] | None]:
    dataloader_kwargs = config.dataset_config.dataloader_kwargs
    dataset_kwargs = config.dataset_config.dataset_kwargs

    dataloader_conf = {
        "dataloader_config": {
            "step_size": dataloader_kwargs.get("step_size", dataloader_kwargs["batch_size"]),
            "key": dataset_kwargs["key"],  # root tree name
            "num_workers": dataloader_kwargs.get("num_workers", 0),
            "prefetch_factor": dataloader_kwargs.get("prefetch_factor", 2),
            "pin_memory": dataloader_kwargs.get("pin_memory", False),
            "multiprocessing_context": dataloader_kwargs.get("multiprocessing_context", "forkserver"),
        }
    }

    common_conf = {
        "common": {
            "results_path": os.environ["ANALYSIS_ML_RESULTS_DIR"],
            "data_path": os.environ["ANALYSIS_ML_DATA_DIR"],
        }
    }

    signal_plot_conf_path = to_absolute_path(
        os.path.join(os.environ["ANALYSIS_ML_CONFIG_DIR"], "signal", "plotting_config", "signal_plot.yaml")
    )

    with open(signal_plot_conf_path) as f:
        signal_plot_conf = yaml.safe_load(f)

    parsed_plot_configs: dict[str, PlotConfig] = {}
    for name, plot_conf in signal_plot_conf.get("plotting_config", {}).items():
        plt_cfg = PlotConfig(**plot_conf)
        if plt_cfg.var_name == "":
            plt_cfg.var_name = name

        if plt_cfg.group_key is None:
            plt_cfg.group_key = "proc_histogram"

        parsed_plot_configs[name] = plt_cfg

    merged_conf = {**common_conf, **dataloader_conf, **signal_plot_conf}
    tmp_conf_file = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False)

    yaml.dump(merged_conf, tmp_conf_file)
    tmp_conf_file.close()

    score_cut = _parse_score_cut(signal_plot_conf.get("score_cut", None))

    ml_mass: float | list[float] | None = signal_plot_conf.get("ml_mass", None)

    return tmp_conf_file, merged_conf, parsed_plot_configs, score_cut, ml_mass


def _merge_hists(results_path) -> str:
    merger = ActMerger(job_name="signal_closure", job_submit_dir=results_path)
    merger.merge()

    merged_path = os.path.join(merger.merged_dir, "signal_closure_merged_hists.p")
    return merged_path


def _plot_hists(
    merged_path: str,
    parsed_plot_configs: dict[str, PlotConfig],
    sample_datasets: dict[str, list[str]] | None = None,
    signal_datasets: list[str] | None = None,
    plot_sb: bool = False,
    plot_z: bool = False,
    scale_z: float | None = None,
) -> str:
    if sample_datasets is None:
        sample_datasets = {name: [name] for name in load_pickle(merged_path).keys() if not name.startswith("data")}

    builder = MergedHistsBuilder(merged_path, sample_datasets=sample_datasets)

    plotter = MergedHistsPlotter(builder)

    plot_configs = {name: [cfg] for name, cfg in parsed_plot_configs.items()}
    merged_dir = Path(merged_path).parent
    save_path = merged_dir / "signal_closure.pdf"

    datasets_filter = [f"^{re.escape(name)}$" for name in sample_datasets.keys()]

    yields = plotter.multi_plot(
        plot_configs=plot_configs,
        save_path=str(save_path),
        yields=True,
        datasets=datasets_filter,
        plot_signals=signal_datasets,
        plot_sb=plot_sb,
        plot_z=plot_z,
        scale_z=scale_z,
    )

    final_dir = merged_dir.parent
    final_dir.mkdir(parents=True, exist_ok=True)

    final_save_path = final_dir / save_path.name
    shutil.move(str(save_path), str(final_save_path))

    yields_save_path = final_dir / "closure_yields.txt"
    with open(yields_save_path, "w") as f:
        f.write(yields)

    logging.info(f"Saved closure test plots to {final_save_path}.")

    return yields


def _parse_discriminants_config(plot_confs: list[PlotConfig]) -> list[DiscriminantConfig]:
    available_discriminants = set(list(MLDiscriminants.DISCRIMINANTS.keys()))

    discriminants = []
    for plot_conf in plot_confs:
        var_name = plot_conf.var_name
        if var_name not in available_discriminants:
            continue

        discriminants.append(DiscriminantConfig(var_name, **plot_conf.kwargs))

    return discriminants


def _get_z_scale(ntuple_location: str, stage_split_piles: dict[str, Any], stage: str = "test") -> float:
    total_piles = len(glob.glob(os.path.join(ntuple_location, "**", "*.hdf5"), recursive=True))

    stage_piles = 0
    for stage_name, n_piles in stage_split_piles.items():
        if not isinstance(n_piles, int):
            logging.warning("Number of piles is not an integer, skipping z scale calculation.")
            return 1.0

        if stage_name == stage:
            stage_piles = n_piles

    if stage_piles == 0:
        logging.warning(f"No piles found for stage '{stage}', skipping z scale calculation.")
        return 1.0

    scale = (stage_piles / total_piles) ** 0.5

    logging.info(f"Total piles: {total_piles}, stage '{stage}' piles: {stage_piles}, Z scale factor: {scale:.3f}")

    return scale


def _normalize_ml_mass_list(ml_mass: float | list[float] | None) -> list[float | None]:
    if ml_mass is None:
        return [None]

    if isinstance(ml_mass, (int, float)):
        return [float(ml_mass)]

    masses: list[float | None] = [float(m) for m in ml_mass]
    if len(masses) == 0:
        masses = [None]

    return masses


def _save_subdir_for_mass(load_checkpoint: str, ml_mass: float | None) -> str:
    base = os.path.join("signal_closure", Path(load_checkpoint).stem)
    if ml_mass is None:
        return base
    return os.path.join(base, f"mass_{int(ml_mass)}")


def _filter_event_loop_datasets(
    analysis: PreselectionPhysicsAnalysis,
    sample_datasets: dict[str, list[str]] | None,
) -> None:
    if sample_datasets is None or analysis.event_loop is None:
        return

    keep_names = set(sample_datasets.keys())
    for attr in ("mc_datasets", "data_datasets"):
        datasets = getattr(analysis.event_loop, attr, None)
        if datasets is None:
            continue

        kept = [ds for ds in datasets if ds.name in keep_names]
        skipped = [ds.name for ds in datasets if ds.name not in keep_names]

        if skipped:
            logging.info(f"Skipping datasets not in sample_datasets: {skipped}")
        setattr(analysis.event_loop, attr, kept if kept else None)


def _run_one_mass(
    *,
    config: DictConfig,
    base_model: torch.nn.Module,
    model_selection: Any,
    events_only: bool,
    use_varlen: bool,
    varlen_to_padded: bool,
    combine_varlen_objects: bool,
    tmp_conf_path: str,
    merged_conf: dict[str, Any],
    parsed_plot_configs: dict[str, PlotConfig],
    score_cut: tuple[float, float],
    all_columns: set[str],
    proc_columns: set[str],
    is_hdf5_preselection: bool,
    hdf5_metadata: dict[str, Any] | None,
    load_checkpoint: str,
    ml_mass: float | None,
) -> None:
    """Run the full closure pipeline for a single mass hypothesis."""
    if ml_mass is not None:
        logging.info(f"[bold cyan]=== Running closure for ml_mass = {ml_mass} GeV ===[/bold cyan]")

    wrapped_model = wrap_fixed_ml_mass(
        base_model,
        model_selection,
        events_only=events_only,
        ml_mass=ml_mass,
    )

    analysis = PreselectionPhysicsAnalysis(
        tmp_conf_path,
        local_job_name="signal_closure",
        save_subdir=_save_subdir_for_mass(load_checkpoint, ml_mass),
        is_hdf5_preselection=is_hdf5_preselection,
    )

    if is_hdf5_preselection:
        analysis.setup_hdf5_info(
            column_names=list(proc_columns),
            stage_split_piles=config.dataset_config.stage_split_piles,
            stage=merged_conf.get("stage", "test"),
            varlen_to_padded=varlen_to_padded,
            combine_varlen_objects=combine_varlen_objects,
            setup_fn=FullSignalSetupFn(),
        )

    model_metadata = ModelMetadata(
        selection=model_selection,
        events_only=events_only,
        use_varlen=use_varlen,
        score_cut=score_cut,
        ml_mass=ml_mass,
    )

    analysis.build_analysis_config(keep=["common", "samples", "dataloader", "plotting_config"])

    save_path = Path(analysis._save_path)
    if save_path.exists():
        shutil.rmtree(save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    inference_server = InferenceServer(
        models={"model": wrapped_model},
        device="cuda:0" if config.experiment_config.accelerator == "gpu" else "cpu",
        num_workers=config.dataset_config.dataloader_kwargs.get("num_workers", 0),
        server_id="signal_closure_server",
        multiprocessing_context=config.dataset_config.dataloader_kwargs.get("multiprocessing_context", "forkserver"),
    )
    inference_server.start()

    global_attributes_dct = {"inference_server": inference_server, "model_metadata": model_metadata}

    weight_field = merged_conf.get("weight_field", "eventWeight")
    requested_default_branches = list(all_columns.intersection(proc_columns))

    analysis_graph = ProcessorsGraph()

    inputs_proc: Processor
    hist_proc: Processor

    scale_proc = ScaleJaggedBranchesHandler(to_gev_jagged=["pt", "e"] if not is_hdf5_preselection else None)

    if is_hdf5_preselection:
        assert hdf5_metadata is not None
        dl_selection = get_column_selection(config.dataset_config.files, list(proc_columns))
        inputs_proc = WeightedDatasetBatchToAwkward(
            selection=dl_selection,
            selected_columns=list(proc_columns),
            weight_field=weight_field,
            label_field="label",
            ignore_columns=["weights", "sig_type", "label_type"],
        )
        hist_proc = ClosureHistsHdf5(
            plot_configs=parsed_plot_configs,
            weight_field=weight_field,
            labels=hdf5_metadata["labels"],
        )
        ntuple_location = os.environ["ANALYSIS_ML_DATA_DIR"]
    else:
        inputs_proc = InputBranchesHandler(requested_default_branches, weight_field)
        hist_proc = ClosureHistsRoot(parsed_plot_configs, weight_field)
        ntuple_location = os.environ["ANALYSIS_ML_NTUPLES_DIR"]

    discr_saver = DiscriminantArraysSaver("discriminants")

    object_names = [k for k in model_selection.keys() if k != "events"]
    valid_proc = ValidProcessor(
        object_names=object_names,
        valid_type_fields=merged_conf.get("valid_type_fields", None),
    )

    discriminants = _parse_discriminants_config(list(parsed_plot_configs.values()))
    ml_score = MLScoreProcessor(
        model_key="model",
        discriminants=discriminants,
        selection=model_selection,
        labels=model_selection.used_labels,
        mc_class_weights=model_selection.mc_class_weights,
        stage=None if not is_hdf5_preselection else merged_conf.get("stage", "test"),
    )

    analysis_graph.add(
        CheckpointProcessor("input"),
        scale_proc,
        inputs_proc,
        valid_proc,
        ml_score,
        discr_saver,
        hist_proc,
        CheckpointProcessor("output"),
    )
    analysis_graph.connect(
        [
            ("input", scale_proc.name),
            (scale_proc.name, inputs_proc.name),
            (inputs_proc.name, valid_proc.name),
            (valid_proc.name, ml_score.name),
            (valid_proc.name, discr_saver.name),
            (ml_score.name, discr_saver.name),
            (discr_saver.name, hist_proc.name),
            (hist_proc.name, "output"),
        ]
    )

    analysis_graph.draw(str(save_path / "analysis_graph.pdf"))

    analysis_graph.global_attributes = global_attributes_dct

    analysis.add_analysis_graph(analysis_graph, postprocessors_graph=None)

    analysis.initialize(ntuple_location=ntuple_location, draw_graph=False)

    if not is_hdf5_preselection:
        _filter_event_loop_datasets(analysis, merged_conf.get("sample_datasets", None))

    if merged_conf.get("run_inference", True):
        analysis.run()

    inference_server.shutdown()

    if is_hdf5_preselection:
        z_scale = _get_z_scale(
            ntuple_location,
            config.dataset_config.stage_split_piles,
            stage=merged_conf.get("stage", "test"),
        )
    else:
        z_scale = None

    merged_path = _merge_hists(analysis._save_path)
    _plot_hists(
        merged_path,
        parsed_plot_configs,
        sample_datasets=merged_conf.get("sample_datasets", None),
        signal_datasets=merged_conf.get("plot_signals", None),
        plot_sb=merged_conf.get("plot_sb", False),
        plot_z=merged_conf.get("plot_z", False),
        scale_z=z_scale,
    )


@hydra.main(
    config_path=os.path.join(os.environ["ANALYSIS_ML_CONFIG_DIR"], "signal"),
    config_name="training_config",
    version_base=None,
)
def main(config: DictConfig):
    setup_logger(config.min_logging_level)

    setup_analysis_dirs(config, verbose=False)

    torch.set_float32_matmul_precision(config.experiment_config.get("float32_matmul_precision", "high"))

    l_module, load_checkpoint = load_sig_bkg_model(config, events_only=True, device=torch.device("cpu"))
    base_model = l_module.model
    model_selection = l_module.selection

    use_varlen: bool = hasattr(l_module.model, "use_varlen") and l_module.model.use_varlen  # type: ignore[assignment]
    data_is_varlen: bool = model_selection.is_varlen()
    varlen_to_padded: bool = data_is_varlen and config.dataset_config.get("varlen_to_padded", False)
    combine_varlen_objects: bool = False

    if use_varlen:
        if not varlen_to_padded:
            combine_varlen_objects = True
            logging.info("[green]Enabled varlen data input.")
        else:
            logging.info("[yellow]Enabled padding of varlen objects.")
    elif varlen_to_padded:
        logging.info("[yellow]Enabled padding of varlen objects (model uses padded input).")

    tmp_conf_file, merged_conf, parsed_plot_configs, score_cut, ml_mass = _build_tmp_config(config)

    all_columns, used_columns = set(), set()
    for k in model_selection.keys():
        all_columns.update(model_selection[k].all_columns)
        used_columns.update(model_selection[k].used_columns)

    plotting_columns = set()
    for plot_conf in parsed_plot_configs.values():
        plotting_columns.add(plot_conf.var_name)

    proc_columns = plotting_columns.union(used_columns)
    proc_columns.add("valid")

    is_hdf5_preselection = merged_conf.get("hdf5_preselection", True)
    if is_hdf5_preselection:
        logging.info("Running closure test with HDF5 preselection.")
    else:
        logging.info("Running closure test with ROOT preselection.")

    hdf5_metadata: dict[str, Any] | None = None
    if is_hdf5_preselection:
        hdf5_metadata = get_hdf5_metadata(config.dataset_config.files, resolve_path=True)

    ml_mass_list = _normalize_ml_mass_list(ml_mass)
    if len(ml_mass_list) > 1:
        logging.info(f"Looping over {len(ml_mass_list)} mass hypotheses: {ml_mass_list}")

    for m in ml_mass_list:
        _run_one_mass(
            config=config,
            base_model=base_model,
            model_selection=model_selection,
            events_only=l_module.events_only,
            use_varlen=use_varlen,
            varlen_to_padded=varlen_to_padded,
            combine_varlen_objects=combine_varlen_objects,
            tmp_conf_path=tmp_conf_file.name,
            merged_conf=merged_conf,
            parsed_plot_configs=parsed_plot_configs,
            score_cut=score_cut,
            all_columns=all_columns,
            proc_columns=proc_columns,
            is_hdf5_preselection=is_hdf5_preselection,
            hdf5_metadata=hdf5_metadata,
            load_checkpoint=load_checkpoint,
            ml_mass=m,
        )


if __name__ == "__main__":
    main()
