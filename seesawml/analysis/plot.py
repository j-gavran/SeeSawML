import argparse
import copy
import dataclasses
import itertools
import logging
import math
import multiprocessing
import os
import re
import shutil
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, cast

import awkward as ak
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from f9columnar.analysis.analysis_builder import AnalysisBuilder
from f9columnar.analysis.config.analysis_config import PlotConfig
from f9columnar.analysis.config.samples import DatasetHandler
from f9columnar.analysis.dataset_builder import ReaderPhysicsDataset
from f9columnar.analysis.histograms import Hist1d, HistogramProcessor
from f9columnar.analysis.merge_hists import MergedHistsBuilder
from f9columnar.analysis.plotting.plot_merged_hists import MergedHistsPlotter, ZMode
from f9columnar.analysis.run import ColumnarEventLoop
from f9columnar.ml.collate import ModalitiesDict
from f9columnar.ml.discriminants import DiscriminantConfig
from f9columnar.ml.inference_server import InferenceServer
from f9columnar.ml.ml_score import KFoldModelProcessor, MLScoreProcessor
from f9columnar.ml.sources import SourceConfig, Stage, StaticCombinedSourcesBuilder
from f9columnar.pipeline.processors import (
    CheckpointPostprocessor,
    Postprocessor,
    PostprocessorsGraph,
    Processor,
    ProcessorsGraph,
)
from f9columnar.utils.helpers import dump_pickle, load_pickle, resolve_num_workers
from f9columnar.utils.loggers import get_progress
from f9columnar.utils.pile_helpers import get_pile_metadata
from hist import Hist
from matplotlib.backends.backend_pdf import PdfPages
from omegaconf import DictConfig, OmegaConf
from rich.progress import Progress

from seesawml.analysis.processors import sample_name
from seesawml.commands import Command
from seesawml.inference.onnx_export import (
    resolve_checkpoint_k_folding,
    resolve_class_labels,
    resolve_source_training_yields,
)
from seesawml.inference.topk_model_average import CheckpointEnsemble
from seesawml.models.backbone import Backbone
from seesawml.models.model_builder import compile_backbone
from seesawml.models.tasks.classification import ClassificationTask
from seesawml.models.tasks.weight_head import WeightHead, WeightRegressionManager
from seesawml.preprocessing.overrides import apply_preprocessing_overrides
from seesawml.registry import PROCESSORS_REGISTRY, ensure_processors_registered
from seesawml.training.batch import model_inputs
from seesawml.training.train import load_checkpoint
from seesawml.training.trainer_utils import resolve_device_list
from seesawml.utils.k_folding import KFolding, KFoldingManager, fold_run_name
from seesawml.utils.logging import logger

# the plots are drawn without a display, also in the drawing processes
mpl.use("Agg")

STAGES = ("train", "val", "test")

# the values of `analysis_config.plot.precision`, the precision of the training: the inference server autocasts to
# the dtype of a mixed precision and runs the others in float32
PRECISIONS = ("32", "32-true", "bf16-mixed", "16-mixed")
AUTOCAST_DTYPES = {"bf16-mixed": torch.bfloat16, "16-mixed": torch.float16}

# the window `low <= x < high` of a region on one field, as a TNAnalysis Range: `None` leaves that side open, and
# equal bounds keep `x == low`
Window = tuple[float | None, float | None]

# a block keeps an event when every window keeps it, a region keeps an event when one of its blocks keeps it
Block = dict[str, Window]

# a region in the YAML: one block as a mapping, or several blocks as a list of mappings
RawRegion = dict[str, list[float | None]] | list[dict[str, list[float | None]]] | None

# the plotter of each `hists.p` that a process draws from, and the group patterns of its entries, so that a store
# loads once per process
_PLOTTERS: dict[str, tuple[MergedHistsPlotter, dict[str, list[str]]]] = {}


class PlotInput:
    """One input of the plot: the files to read, the training source that scores them, and the plot labels."""

    def __init__(
        self,
        name: str,
        source: str | None = None,
        data: dict[str, Any] | None = None,
        processors: dict[str, Any] | None = None,
        collate: dict[str, Any] | None = None,
        title: str | None = None,
        com: float | None = None,
    ) -> None:
        self.name = str(name)
        # the training source of the checkpoints, with the collate, the id and the conditioning of the model
        self.source = None if source is None else str(source)
        self.data = None if data is None else dict(data)
        self.processors = None if processors is None else dict(processors)
        self.collate = None if collate is None else dict(collate)
        self.title = self.name if title is None else str(title)
        self.com = None if com is None else float(com)


class PlotSettings:
    """The `analysis_config.plot` block: what to read, what to fill and how to draw it."""

    def __init__(
        self,
        histograms: dict[str, dict[str, Any] | None],
        inputs: dict[str, dict[str, Any] | None],
        stages: list[str] | None = None,
        checkpoints: list[str] | None = None,
        fold_field: str = "eventNumber",
        task: str | None = None,
        weight_task: str | None = None,
        compile: bool = False,  # noqa: A002 - the YAML key
        precision: str | None = None,
        accelerator: str = "auto",
        devices: int | str | list[int] = "auto",
        preprocessing_overrides: dict[str, Any] | None = None,
        weight_field: str = "w",
        extra_fields: list[str] | None = None,
        discriminants: dict[str, dict[str, Any]] | None = None,
        processors: dict[str, Any] | None = None,
        regions: dict[str, RawRegion] | None = None,
        region_histograms: dict[str, dict[str, dict[str, Any] | None]] | None = None,
        blind_regions: list[str] | None = None,
        combine: bool = False,
        combined_com: float | str | None = None,
        meta_groups: list[str] | None = None,
        sample_pattern: str | None = None,
        sample_datasets: dict[str, list[str]] | None = None,
        sample_labels: dict[str, str] | None = None,
        sample_colors: dict[str, str] | None = None,
        plot_signals: list[str] | None = None,
        histogram_signals: dict[str, list[str] | None] | None = None,
        per_signal_plots: bool = False,
        plot_sb: bool = False,
        plot_z: bool = False,
        z_mode: str = "per_bin",
        apply_z_scale: bool = True,
        neff_threshold: float | None = None,
        sb_threshold: float | None = None,
        draw_workers: int = 1,
    ) -> None:
        self.histograms = self._plot_configs(histograms)
        self.inputs = self._inputs(inputs)
        self.stages = self._stages(stages)

        self.checkpoints = None if checkpoints is None else [str(path) for path in checkpoints]
        self.fold_field = str(fold_field)
        self.task = None if task is None else str(task)
        self.weight_task = None if weight_task is None else str(weight_task)
        self.compile = bool(compile)

        if precision is not None and str(precision) not in PRECISIONS:
            raise ValueError(
                f"analysis_config.plot.precision is {precision!r}, use the precision of the training: one of "
                f"{list(PRECISIONS)}, or null for float32."
            )

        self.precision = None if precision is None else str(precision)
        self.accelerator = str(accelerator)
        self.devices = devices
        self.preprocessing_overrides = dict(preprocessing_overrides or {})
        self.weight_field = str(weight_field)
        self.extra_fields = [str(field) for field in extra_fields or []]
        self.processors = None if processors is None else dict(processors)
        self.regions = self._regions(regions)
        self.region_histograms = self._region_histograms(region_histograms, self.histograms, self.regions)

        self.blind_regions = [str(region) for region in blind_regions or []]
        for region in self.blind_regions:
            if region not in self.regions:
                raise ValueError(
                    f"analysis_config.plot.blind_regions names {region!r}, which is not a region. The regions are "
                    f"{list(self.regions)}."
                )

        self.combine = bool(combine)
        # the centre-of-mass label of the `combined/` plots, for example `13+13.6`
        self.combined_com = None if combined_com is None else str(combined_com)
        self.meta_groups = [str(group) for group in meta_groups or []]

        self.sample_pattern = None if sample_pattern is None else str(sample_pattern)
        if self.sample_pattern is not None:
            try:
                n_groups = re.compile(self.sample_pattern).groups
            except re.error as error:
                raise ValueError(
                    f"analysis_config.plot.sample_pattern {self.sample_pattern!r} is not a regular expression: {error}."
                ) from error

            if n_groups != 1:
                raise ValueError(
                    f"analysis_config.plot.sample_pattern is {self.sample_pattern!r}, "
                    "give it one group (...) for the sample."
                )

        self.per_signal_plots = bool(per_signal_plots)
        self.plot_sb = bool(plot_sb)
        self.plot_z = bool(plot_z)

        if z_mode not in ("per_bin", "integrated"):
            raise ValueError(f"analysis_config.plot.z_mode is {z_mode!r}, use 'per_bin' or 'integrated'.")

        self.z_mode = cast(ZMode, str(z_mode))
        self.apply_z_scale = bool(apply_z_scale)
        self.neff_threshold = None if neff_threshold is None else float(neff_threshold)
        self.sb_threshold = None if sb_threshold is None else float(sb_threshold)

        # -1 draws with a process per CPU core, as `num_workers: -1` of the loaders
        self.draw_workers = resolve_num_workers(int(draw_workers), world_size=1)
        if self.draw_workers < 1:
            raise ValueError(
                f"analysis_config.plot.draw_workers is {draw_workers}, give at least 1, or -1 for a process per CPU core."
            )

        self.discriminants: list[DiscriminantConfig] = []
        for name, kwargs in (discriminants or {}).items():
            self.discriminants.append(DiscriminantConfig(name=str(name), **(kwargs or {})))

        if self.checkpoints is None:
            for key, value in (
                ("discriminants", self.discriminants),
                ("task", self.task),
                ("weight_task", self.weight_task),
            ):
                if value:
                    raise ValueError(
                        f"analysis_config.plot.{key} needs a model, set analysis_config.plot.checkpoints or remove it."
                    )

            if self.compile:
                raise ValueError("analysis_config.plot.compile needs a model, set analysis_config.plot.checkpoints.")
        elif not self.checkpoints:
            raise ValueError(
                "analysis_config.plot.checkpoints is empty, give the checkpoints, or null to plot the inputs only."
            )
        elif len(self.checkpoints) > 1 and self.stages != [None]:
            raise ValueError(
                f"analysis_config.plot.stages is {stages}, but the {len(self.checkpoints)} checkpoints are the folds "
                "of a k-fold training, which score every event with the model that did not train on it. "
                "Set analysis_config.plot.stages=null."
            )

        self.sample_datasets: dict[str, list[str]] | None = None
        if sample_datasets is not None:
            self.sample_datasets = {}
            for group, samples in sample_datasets.items():
                self.sample_datasets[str(group)] = [str(sample) for sample in samples]

        self.sample_labels = {str(entry): str(label) for entry, label in (sample_labels or {}).items()}
        self.sample_colors = {str(entry): str(color) for entry, color in (sample_colors or {}).items()}

        self.plot_signals = None if plot_signals is None else [str(signal) for signal in plot_signals]

        # the signals of the pages of one histogram, in place of `plot_signals`
        self.histogram_signals: dict[str, list[str]] = {}
        for name, signals in (histogram_signals or {}).items():
            # an entry set to null is dropped, as in `histograms`
            if signals is None:
                continue

            if name not in self.histograms:
                raise ValueError(
                    f"analysis_config.plot.histogram_signals names {name!r}, which is not in "
                    f"analysis_config.plot.histograms {list(self.histograms)}."
                )

            self.histogram_signals[str(name)] = [str(signal) for signal in signals]

        if self.per_signal_plots and not self.plot_signals:
            raise ValueError("analysis_config.plot.per_signal_plots needs analysis_config.plot.plot_signals.")

    @staticmethod
    def _plot_configs(histograms: dict[str, dict[str, Any] | None]) -> dict[str, PlotConfig]:
        configs: dict[str, PlotConfig] = {}
        for name, kwargs in histograms.items():
            # a histogram set to null is dropped, so that a config can remove one that its defaults give
            if kwargs is None:
                continue

            conf = PlotConfig(**{"var_name": str(name), **kwargs})

            if conf.hist_edges is None and (conf.hist_bins is None or conf.hist_range is None):
                raise ValueError(
                    f"analysis_config.plot.histograms.{name}: give `hist_edges`, or `hist_bins` and `hist_range`."
                )

            configs[str(name)] = conf

        if not configs:
            raise ValueError("analysis_config.plot.histograms is empty, give at least one observable to plot.")

        return configs

    @staticmethod
    def _region_histograms(
        region_histograms: dict[str, dict[str, dict[str, Any] | None]] | None,
        histograms: dict[str, PlotConfig],
        regions: dict[str, list[Block]],
    ) -> dict[str, dict[str, PlotConfig]]:
        """The histograms that a region draws differently, `{region: {name: PlotConfig}}`."""
        known_fields = set()
        for config_field in dataclasses.fields(PlotConfig):
            known_fields.add(config_field.name)

        out: dict[str, dict[str, PlotConfig]] = {}
        for region, overrides in (region_histograms or {}).items():
            if region not in regions:
                raise ValueError(
                    f"analysis_config.plot.region_histograms names {region!r}, which is not a region. The regions are "
                    f"{list(regions)}."
                )

            out[str(region)] = {}
            for name, raw_fields in (overrides or {}).items():
                # an entry set to null is dropped, as in `histograms`
                if raw_fields is None:
                    continue

                where = f"analysis_config.plot.region_histograms.{region}.{name}"
                if name not in histograms:
                    raise ValueError(f"{where}: {name!r} is not in analysis_config.plot.histograms {list(histograms)}.")

                fields = dict(raw_fields)
                unknown = sorted(set(fields) - known_fields)
                if unknown:
                    raise ValueError(f"{where}: {unknown} are not PlotConfig fields.")

                if "var_name" in fields:
                    raise ValueError(f"{where}: the field is filled once for every region, `var_name` cannot change.")

                # new edges replace the bins and the range of the histogram, and new bins replace its edges
                if "hist_edges" in fields:
                    fields.setdefault("hist_bins", None)
                    fields.setdefault("hist_range", None)
                elif "hist_bins" in fields or "hist_range" in fields:
                    fields.setdefault("hist_edges", None)

                conf = dataclasses.replace(histograms[name], **fields)
                if conf.hist_edges is None and (conf.hist_bins is None or conf.hist_range is None):
                    raise ValueError(f"{where}: give `hist_edges`, or `hist_bins` and `hist_range`.")

                out[str(region)][str(name)] = conf

        return out

    @staticmethod
    def _inputs(inputs: dict[str, dict[str, Any] | None]) -> dict[str, PlotInput]:
        if not inputs:
            raise ValueError("analysis_config.plot.inputs is empty, give at least one input to read.")

        out: dict[str, PlotInput] = {}
        for name, kwargs in inputs.items():
            out[str(name)] = PlotInput(str(name), **(kwargs or {}))

        return out

    @staticmethod
    def _stages(stages: list[str] | None) -> list[Stage | None]:
        # no stages read every event, for sources without a stage split
        if stages is None:
            return [None]

        out: list[Stage | None] = []
        for stage in stages:
            if stage not in STAGES:
                raise ValueError(f"analysis_config.plot.stages has {stage!r}, the stages are {list(STAGES)}.")

            if stage in out:
                raise ValueError(f"analysis_config.plot.stages has {stage!r} twice.")

            out.append(cast(Stage, stage))

        if not out:
            raise ValueError("analysis_config.plot.stages is empty, give a stage or null for all events.")

        return out

    @staticmethod
    def _regions(regions: dict[str, RawRegion] | None) -> dict[str, list[Block]]:
        # without regions every event is in one region
        if not regions:
            return {"all": [{}]}

        out: dict[str, list[Block]] = {}
        for region, raw_blocks in regions.items():
            # a mapping is one block, a list of mappings keeps the events of any of its blocks
            if raw_blocks is None or isinstance(raw_blocks, dict):
                raw_blocks = [raw_blocks or {}]

            if not raw_blocks:
                raise ValueError(f"analysis_config.plot.regions.{region} is an empty list, give at least one block.")

            out[str(region)] = []
            for raw_block in raw_blocks:
                block: Block = {}
                for field, window in (raw_block or {}).items():
                    if len(window) != 2:
                        raise ValueError(
                            f"analysis_config.plot.regions.{region}.{field} is {window}, give [low, high]."
                        )

                    low = None if window[0] is None else float(window[0])
                    high = None if window[1] is None else float(window[1])
                    if low is not None and high is not None and low > high:
                        raise ValueError(
                            f"analysis_config.plot.regions.{region}.{field} is {window}, low is above high."
                        )

                    block[str(field)] = (low, high)

                out[str(region)].append(block)

        return out

    @property
    def fields(self) -> list[str]:
        """The fields that the plot reads besides the collate fields."""
        fields = [*self.extra_fields, self.weight_field]
        for conf in self.histograms.values():
            fields.append(conf.var_name)

        for blocks in self.regions.values():
            for block in blocks:
                fields.extend(block)

        # the k-fold scoring finds the fold of each event
        if self.checkpoints is not None and len(self.checkpoints) > 1:
            fields.append(self.fold_field)

        return fields

    @property
    def signals(self) -> set[str]:
        """Every entry that a page overlays as a signal."""
        signals = set(self.plot_signals or [])
        for histogram_signals in self.histogram_signals.values():
            signals.update(histogram_signals)

        return signals

    @property
    def signal_sets(self) -> list[tuple[str, list[str] | None]]:
        """The overlaid signals of each PDF of a region, with the tag of its file name."""
        signal_sets: list[tuple[str, list[str] | None]] = [("", self.plot_signals)]

        # the PDF of the only signal would be a copy of the PDF of all the signals
        if self.per_signal_plots and self.plot_signals is not None and len(self.plot_signals) > 1:
            for signal in self.plot_signals:
                signal_sets.append((f"_{signal}", [signal]))

        return signal_sets


class ObservableHistograms(HistogramProcessor):
    """Fill one histogram for each group, region and observable.

    A group is a sample of the files, or a class `y` of the piles. A meta group is a boolean field: its events go to
    the group of that name instead of their own group, always weighted. A jagged observable fills one entry per object.
    The data events that pass a blinded region are not filled in any region.
    """

    def __init__(
        self,
        observables: dict[str, PlotConfig],
        groups: list[str],
        regions: dict[str, list[Block]],
        weight_field: str,
        classes: dict[int, str] | None = None,
        meta_groups: list[str] | None = None,
        blind_regions: list[str] | None = None,
        region_histograms: dict[str, dict[str, PlotConfig]] | None = None,
    ) -> None:
        super().__init__(prefix="observables")
        self.observables = observables
        self.regions = regions
        self.region_histograms = dict(region_histograms or {})
        self.weight_field = weight_field
        self.classes = classes
        self.meta_groups = list(meta_groups or [])
        self.blind_regions = list(blind_regions or [])

        # the graph fills this from `global_attributes`, the attribute must exist
        self.sample_pattern: str | None = None

        for group in [*groups, *self.meta_groups]:
            for region in regions:
                for name, base_conf in observables.items():
                    # a region can bin a histogram on its own, the fill reads the same field
                    conf = self.region_histograms.get(region, {}).get(name, base_conf)
                    lower, upper = (None, None) if conf.hist_range is None else conf.hist_range
                    # the axis carries the observable name, so the histograms of two groups add up
                    hist1d = Hist1d(
                        name,
                        nbins=conf.hist_bins,
                        lower=lower,
                        upper=upper,
                        bins=conf.hist_edges,
                        storage="weight",
                        underflow=True,
                        overflow=True,
                        log=conf.log_hist_bins,
                    )
                    self.hists_collection.add_hist(f"{group}/{region}/{name}", hist1d.hist)

    def _region_mask(self, arrays: ak.Array, blocks: list[Block]) -> np.ndarray:
        mask = np.zeros(len(arrays), dtype=bool)
        for block in blocks:
            block_mask = np.ones(len(arrays), dtype=bool)
            for field, (low, high) in block.items():
                if arrays[field].ndim != 1:
                    raise RuntimeError(f"Region field {field!r} is jagged, a region cuts on flat fields.")

                values = ak.to_numpy(arrays[field])

                # an undefined value fails every window, the ntuples write -inf for a quantity with no value
                block_mask &= np.isfinite(values)

                if low is not None and low == high:
                    block_mask &= values == low
                    continue

                if low is not None:
                    block_mask &= values >= low

                if high is not None:
                    block_mask &= values < high

            mask |= block_mask

        return mask

    def _fill(self, group: str, arrays: ak.Array) -> None:
        weights = None
        if not group.lower().startswith("data"):
            weights = arrays[self.weight_field]
        elif self.blind_regions:
            # the data events of a blinded region leave every region, also the ones that overlap it
            blinded = np.zeros(len(arrays), dtype=bool)
            for region in self.blind_regions:
                blinded |= self._region_mask(arrays, self.regions[region])

            arrays = arrays[~blinded]

        for region, blocks in self.regions.items():
            mask = self._region_mask(arrays, blocks)
            region_arrays = arrays[mask]

            for name, conf in self.observables.items():
                values = region_arrays[conf.var_name]

                fill_weights = None
                if weights is not None:
                    fill_weights = weights[mask]

                if values.ndim > 1:
                    if fill_weights is not None:
                        fill_weights = ak.flatten(ak.broadcast_arrays(fill_weights, values)[0])

                    values = ak.flatten(values)

                values = ak.to_numpy(values)

                # an undefined value is not filled, for example the same-sign mass of an opposite-sign event
                finite = np.isfinite(values)
                values = values[finite]

                if fill_weights is not None:
                    fill_weights = ak.to_numpy(fill_weights)[finite]

                self.fill_hist1d(f"{group}/{region}/{name}", values, weight=fill_weights)

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        fields = [self.weight_field]
        for conf in self.observables.values():
            fields.append(conf.var_name)

        for blocks in self.regions.values():
            for block in blocks:
                fields.extend(block)

        fields.extend(self.meta_groups)

        missing = []
        for field in fields:
            if field not in arrays.fields and field not in missing:
                missing.append(field)

        if missing:
            raise RuntimeError(
                f"{self.reports.get('file')} has no {missing}. Read them with analysis_config.plot.extra_fields."
            )

        # the events of a meta group, for example the fake events of a fake-factor estimate, leave their own group
        rest = np.ones(len(arrays), dtype=bool)
        for meta_group in self.meta_groups:
            selected = ak.to_numpy(arrays[meta_group]).astype(bool)
            self._fill(meta_group, arrays[selected])
            rest &= ~selected

        arrays_rest = arrays[rest]
        if self.classes is None:
            self._fill(sample_name(self.reports["file"], self.sample_pattern), arrays_rest)
        else:
            y = ak.to_numpy(arrays_rest["y"])
            for label, group in self.classes.items():
                self._fill(group, arrays_rest[y == label])

        # the event loop needs only the histograms, the events of the chunk stay in this worker
        return {"arrays": None}


class PayloadCollector(Postprocessor):
    """Keep the last histogram payloads each worker sent, per dataset."""

    def __init__(self) -> None:
        super().__init__(name="payloadCollector")
        self.payloads: dict[str, dict[int, dict[str, Any]]] = {}

    def run(self, leaf_results: dict[str, Any]) -> dict[str, Any]:
        metadata = leaf_results["metadata"]
        dataset = str(metadata["reports"]["name"])
        worker = int(metadata["worker_id"])

        if dataset not in self.payloads:
            self.payloads[dataset] = {}

        # a worker sends all its histograms once, after its last chunk, so its last payload holds all its events
        self.payloads[dataset][worker] = metadata["save_payloads"]

        return {"leaf_results": leaf_results}

    def histograms(self) -> dict[str, Hist]:
        """The histograms of all the workers, added together."""
        out: dict[str, Hist] = {}
        for workers in self.payloads.values():
            for payload in workers.values():
                for saved in payload.values():
                    for name, h in saved["hists"]["nominal"].items():
                        if name in out:
                            out[name] = out[name] + h
                        else:
                            out[name] = h.copy()

        return out


class BatchModel(torch.nn.Module):
    """Run the backbone on one collated batch, as in training, and give the logits of one classification task.

    With a `composition`, the forward also gives the composed logits of the weight head under
    `<task>_corrected`. Their softmax is the physical posterior, as for the trackers with `remove_priors`.
    """

    def __init__(
        self,
        backbone: Backbone,
        task: str,
        composition: WeightRegressionManager | None = None,
        compile_kwargs: dict[str, Any] | None = None,
        recompile_limit: int = 8,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.task = task
        self.composition = composition
        self.compile_kwargs = compile_kwargs
        self.recompile_limit = recompile_limit
        self._compiled = False

    def forward(self, modalities: ModalitiesDict, source_name: str) -> dict[str, torch.Tensor]:
        # the inductor settings of the compile are global to a process, so the backbone compiles in the server
        if self.compile_kwargs is not None and not self._compiled:
            # the server process has no `setup_logger`, its lines would cut into the bar of the main process in
            # the default loguru format. `TrainedModel.served_models` logs the compile in the main process
            logger.disable("seesawml.models.model_builder")
            compile_backbone(self.backbone, self.compile_kwargs, self.recompile_limit)
            logger.enable("seesawml.models.model_builder")
            self._compiled = True

        per_task_logits = self.backbone(model_inputs(modalities, source_name))

        outputs = {self.task: per_task_logits[self.task]}
        if self.composition is not None:
            source_index = self.backbone.source_name_to_index[source_name]
            outputs[f"{self.task}_corrected"] = self.composition(per_task_logits, source_index)

        return outputs


class Checkpoint:
    """One checkpoint: the model, its training sources and fold, and the classification task that the plot scores.

    The task and the weight head that corrects it come from `analysis_config.plot`, or else from the composition of
    the training trackers (`trackers_config.composition`), which the checkpoint keeps.
    """

    def __init__(self, path: str, settings: PlotSettings) -> None:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"analysis_config.plot.checkpoints names {path}, which does not exist. Train it first, the folds "
                "of a k-fold training with `seesawml train-kfold`."
            )

        lmodule = load_checkpoint(path, disable_compile=True, disable_trackers=True)
        hparams = lmodule.hparams
        model_conf = hparams["model_conf"]

        self.path = path
        # the fold that the checkpoint held out of its training, `None` without k-folding
        self.folding = resolve_checkpoint_k_folding(hparams)

        # a checkpoint ensemble passes the attributes of its first backbone through
        self.backbone = cast(Backbone, lmodule.model)

        composition = model_conf.get("tracker_composition", None) or {}
        task = settings.task if settings.task is not None else composition.get("task", None)
        self.task = self._classification_task(None if task is None else str(task))

        weight_task = settings.weight_task if settings.weight_task is not None else composition.get("weight_task", None)
        if weight_task is not None and isinstance(lmodule.model, CheckpointEnsemble):
            if settings.weight_task is not None:
                raise ValueError(
                    f"{path} is a checkpoint ensemble, analysis_config.plot.weight_task does not work for it."
                )

            logger.info(f"{path} is a checkpoint ensemble, the plot gives no `{self.task}_corrected` scores.")
            weight_task = None

        # the weight head composes the physical posterior, the same as `InferenceWrapper` and the trackers
        self.composition: WeightRegressionManager | None = None
        if weight_task is not None:
            eps = float(composition.get("composition_eps", 1.0e-4))
            self.composition = WeightRegressionManager(self.backbone.tasks, self.task, str(weight_task), eps)

        self.labels = resolve_class_labels(model_conf, self.task)
        if not self.labels:
            raise ValueError(f"{path} has no class names for task {self.task!r}.")

        sources_conf = hparams["sources_conf"]
        if OmegaConf.is_config(sources_conf):
            sources_conf = OmegaConf.to_container(sources_conf, resolve=True)

        # the training sources hold the collate, the id, the processors and the files that the model trained with
        self.training_sources: dict[str, dict[str, Any]] = {}
        for source in sources_conf["sources"]:
            self.training_sources[str(source["name"])] = source

        # the compile of the training, used with `analysis_config.plot.compile`
        backbone_conf = model_conf["backbone"]
        self.compile_kwargs: dict[str, Any] | None = None
        if settings.compile:
            self.compile_kwargs = dict(backbone_conf.get("compile_kwargs", None) or {})
            # a CUDA graph has a fixed number of events, and the requests to the server have any
            self.compile_kwargs.pop("mode", None)

        self.recompile_limit = int(backbone_conf.get("recompile_limit", 8))

    def _classification_task(self, task: str | None) -> str:
        names = []
        for model_task in self.backbone.tasks:
            if isinstance(model_task, ClassificationTask):
                names.append(str(model_task.name))

        if task is None:
            if len(names) != 1:
                raise ValueError(
                    f"The model has the classification tasks {names} and no tracker composition, set "
                    "analysis_config.plot.task to one."
                )

            return names[0]

        if task not in names:
            raise ValueError(
                f"analysis_config.plot.task is {task!r}, the classification tasks of the model are {names}."
            )

        return task

    def class_weights(self, model_source: str, mean_weights: bool) -> dict[str, dict[str, Any]] | None:
        """The class yields of the training, for the prior-corrected discriminants. `None` when the model has none.

        With `mean_weights` and a weight head, `mean_w` also gives the mean MC event weight `Z_sk = E[W | s, k]`
        of each class of the source that has one, for `event_counts_argmax`.
        """
        yields = resolve_source_training_yields(self.backbone, self.task, model_source)
        if yields is None:
            return None

        sum_w = {}
        for class_name, weight in yields.items():
            if class_name in self.labels:
                sum_w[str(self.labels[class_name])] = weight

        weights: dict[str, Any] = {"sum_w": sum_w}

        head = None if self.composition is None else self.composition.head
        if mean_weights and head is not None:
            rows = head.floor_scale_rows()
            if rows is not None:
                source_index = self.backbone.source_name_to_index[model_source]
                row = WeightHead.lookup_by_source(rows, source_index)[0].tolist()

                # a class without training events in the source has no Z
                valid = [True] * len(row)
                valid_rows = head.floor_scale_valid_rows()
                if valid_rows is not None:
                    valid = WeightHead.lookup_by_source(valid_rows, source_index)[0].tolist()

                mean_w = {}
                for class_index, z in enumerate(row):
                    if valid[class_index]:
                        mean_w[str(class_index)] = float(z)

                weights["mean_w"] = mean_w

        return {"plot": weights}


class TrainedModel:
    """The models that score the plot, from `analysis_config.plot.checkpoints`.

    One checkpoint scores every event. Several checkpoints are the folds of a k-fold training, and every event gets the
    score of the checkpoint that held its fold out of the training, as in TNAnalysis. The fold of an event is
    `fold_field % n_folds`, the rule of the stage split and of the fold directories of the piles.
    """

    def __init__(self, settings: PlotSettings) -> None:
        paths = settings.checkpoints or []
        if len(paths) == 1:
            self.checkpoints = [Checkpoint(paths[0], settings)]
            self.model_keys = ["model"]
        else:
            self.checkpoints = self._fold_checkpoints(paths, settings)

            self.model_keys = []
            for fold in range(len(self.checkpoints)):
                self.model_keys.append(f"fold_{fold}")

        # the folds differ only in their weights, the first checkpoint gives the task, the classes and the sources
        first = self.checkpoints[0]
        for checkpoint in self.checkpoints[1:]:
            if checkpoint.labels != first.labels:
                raise ValueError(
                    f"{checkpoint.path} has the classes {checkpoint.labels}, {first.path} has {first.labels}."
                )

            if list(checkpoint.backbone.source_names) != list(first.backbone.source_names):
                raise ValueError(
                    f"{checkpoint.path} has the sources {list(checkpoint.backbone.source_names)}, {first.path} has "
                    f"{list(first.backbone.source_names)}."
                )

        self.task = first.task
        self.labels = first.labels
        self.fold_field = settings.fold_field

    @staticmethod
    def _fold_checkpoints(paths: list[str], settings: PlotSettings) -> list[Checkpoint]:
        """Load the checkpoints of the folds, in the order of the fold that each one held out."""
        by_fold: dict[int, Checkpoint] = {}
        for path in paths:
            checkpoint = Checkpoint(path, settings)

            # the fold comes from the checkpoint and not from the list order, a wrong order would score events with
            # the model that trained on them
            folding = checkpoint.folding
            if folding is None:
                raise ValueError(f"{path} trained without dataset_config.k_folding, it holds out no fold.")

            if folding.n_folds != len(paths):
                raise ValueError(
                    f"{path} is one of {folding.n_folds} folds, but analysis_config.plot.checkpoints lists "
                    f"{len(paths)} checkpoints. List one checkpoint for every fold, or one checkpoint."
                )

            if folding.current_fold in by_fold:
                raise ValueError(
                    f"{path} and {by_fold[folding.current_fold].path} both hold out fold {folding.current_fold}. "
                    "Each fold needs one checkpoint."
                )

            by_fold[folding.current_fold] = checkpoint

        # n checkpoints with n different folds of n fill every fold
        checkpoints = []
        for fold in range(len(paths)):
            checkpoints.append(by_fold[fold])

        return checkpoints

    def model_source(self, plot_input: PlotInput) -> str:
        """The training source that scores an input: its `source`, or the only training source of the checkpoints."""
        first = self.checkpoints[0]
        names = list(first.training_sources)

        if plot_input.source is None:
            if len(names) != 1:
                raise ValueError(
                    f"analysis_config.plot.inputs.{plot_input.name}: the checkpoints trained on the sources {names}, "
                    "set `source` to the one that scores this input."
                )

            return names[0]

        if plot_input.source not in first.training_sources or plot_input.source not in first.backbone.source_names:
            raise ValueError(
                f"analysis_config.plot.inputs.{plot_input.name}: the model has no source {plot_input.source!r}, its "
                f"sources are {names}."
            )

        return plot_input.source

    def input_source(self, plot_input: PlotInput) -> dict[str, Any]:
        """The source of an input: the training source of the checkpoints, with the input's `data` and `processors`.

        The collate and the id are those of the training, so the model reads its inputs as in the training.
        """
        if plot_input.collate is not None:
            raise ValueError(
                f"analysis_config.plot.inputs.{plot_input.name}: the collate comes from the checkpoint, remove `collate`."
            )

        training = self.checkpoints[0].training_sources[self.model_source(plot_input)]
        data = plot_input.data if plot_input.data is not None else training["data"]
        processors = plot_input.processors if plot_input.processors is not None else training["processors"]

        source = {
            "name": plot_input.name,
            "id": int(training["id"]),
            "data": copy.deepcopy(data),
            "processors": copy.deepcopy(processors),
            "collate": copy.deepcopy(training["collate"]),
        }

        # one model reads the stages of its own training split, the folds of a k-fold training read every event
        if len(self.checkpoints) == 1:
            source = training_split(source, training, self.checkpoints[0].folding)

        return source

    def score_processor(
        self, source: SourceConfig, model_source: str, discriminants: list[DiscriminantConfig]
    ) -> MLScoreProcessor | KFoldModelProcessor:
        """The processor that writes the probabilities `<output>_<class>` and the discriminants `<output>_<name>`.

        The outputs are `<task>`, and `<task>_corrected` with a weight head.
        """
        if source.collate_config is None:
            raise ValueError(f"Source {source.name!r} has no collate block.")

        # the model reads no metadata, so the requests to the server stay small
        collate = dataclasses.replace(source.collate_config, modalities_metadata=None)

        outputs = [self.task]

        output_discriminants: dict[str, list[DiscriminantConfig]] = {self.task: []}
        for discriminant in discriminants:
            kind = discriminant.kind or discriminant.name
            if not kind.startswith("prior_free_") and kind != "event_counts_argmax":
                output_discriminants[self.task].append(discriminant)

            elif self.checkpoints[0].composition is None:
                raise ValueError(f"{discriminant.name}: {kind!r} needs a weight head, the checkpoints have none.")
            else:
                logger.info(f"{self.task!r} gets no {discriminant.name!r}, it holds no class yields to divide out.")

        if self.checkpoints[0].composition is not None:
            corrected = f"{self.task}_corrected"
            outputs.append(corrected)

            # the composed posterior already holds the class yields, a prior correction would count them twice
            output_discriminants[corrected] = []
            for discriminant in discriminants:
                kind = discriminant.kind or discriminant.name
                if kind.startswith("prior_corrected_"):
                    logger.info(f"{corrected!r} gets no {discriminant.name!r}, it already holds the class yields.")
                else:
                    output_discriminants[corrected].append(discriminant)

        # the prior-corrected discriminants need the class yields of the training of each model
        # only `event_counts_argmax` reads the mean weights of the weight head
        mean_weights = False
        for discriminant in discriminants:
            if (discriminant.kind or discriminant.name) == "event_counts_argmax":
                mean_weights = True

        fold_weights = []
        for checkpoint in self.checkpoints:
            weights = checkpoint.class_weights(model_source, mean_weights)
            if weights is not None:
                fold_weights.append(weights)

        has_weights = len(fold_weights) == len(self.checkpoints)
        stage = "plot" if has_weights else None

        if len(self.checkpoints) == 1:
            return MLScoreProcessor(
                collate,
                self.labels,
                outputs,
                discriminants=output_discriminants,
                mc_class_weights=fold_weights[0] if has_weights else None,
                stage=stage,
                model_key=self.model_keys[0],
                model_kwargs={"source_name": model_source},
            )

        return KFoldModelProcessor(
            collate,
            self.labels,
            outputs,
            self.model_keys,
            branch=self.fold_field,
            discriminants=output_discriminants,
            mc_class_weights=fold_weights if has_weights else None,
            stage=stage,
            model_kwargs={"source_name": model_source},
        )

    def served_models(self) -> dict[str, torch.nn.Module]:
        """The models of the inference server, by model key: `model`, or `fold_<k>` for the folds."""
        compile_kwargs = self.checkpoints[0].compile_kwargs
        if compile_kwargs is not None:
            logger.info(f"The inference server compiles the backbone at its first batch, with {compile_kwargs}.")

        models: dict[str, torch.nn.Module] = {}
        for model_key, checkpoint in zip(self.model_keys, self.checkpoints):
            # the folds run one compiled `forward` and torch counts its recompiles over all of them, so each fold
            # brings the limit it trained with
            models[model_key] = BatchModel(
                checkpoint.backbone,
                self.task,
                checkpoint.composition,
                checkpoint.compile_kwargs,
                checkpoint.recompile_limit * len(self.checkpoints),
            )

        return models


def training_split(source: dict[str, Any], training: dict[str, Any], folding: KFolding | None) -> dict[str, Any]:
    """Give an input the stage split of the training, so that a stage holds the same events as in training.

    A k-folded checkpoint gives its fold: the `StageSplitProcessor` of the input splits by the folds, and a
    `data.folds_path` reads the fold directories. Without k-folding, the input gets the `StageSplitProcessor` settings
    of the training source.
    """
    if folding is not None:
        config = OmegaConf.create(source)
        KFoldingManager(folding).apply_to_source(config)
        return cast(dict[str, Any], OmegaConf.to_container(config, resolve=True))

    training_settings = None
    for subgraph in (training.get("processors", None) or {}).values():
        for yaml_key in subgraph.get("chain", None) or []:
            if KFoldingManager.is_stage_split_key(str(yaml_key)):
                training_settings = subgraph.get(yaml_key, None) or {}

    if training_settings is None:
        return source

    for subgraph in (source.get("processors", None) or {}).values():
        for yaml_key in subgraph.get("chain", None) or []:
            if not KFoldingManager.is_stage_split_key(str(yaml_key)):
                continue

            settings = dict(subgraph.get(yaml_key, None) or {})
            for key in ("branch", "divisor", "splits"):
                if key in training_settings:
                    settings[key] = copy.deepcopy(training_settings[key])

            subgraph[yaml_key] = settings

    return source


def plot_sources(settings: PlotSettings, model: TrainedModel | None) -> list[dict[str, Any]]:
    """One source per input, for the builders of the event loops.

    With checkpoints an input is a training source of the checkpoints, see `TrainedModel.input_source`. Without them
    it needs its own `data` and `processors`, and its `collate` says which modalities to read.
    """
    sources = []
    for index, plot_input in enumerate(settings.inputs.values()):
        if model is not None:
            sources.append(model.input_source(plot_input))
            continue

        if plot_input.source is not None:
            raise ValueError(
                f"analysis_config.plot.inputs.{plot_input.name}: `source` names a training source of the "
                "checkpoints, but analysis_config.plot.checkpoints is null."
            )

        if plot_input.data is None or plot_input.processors is None:
            raise ValueError(
                f"analysis_config.plot.inputs.{plot_input.name}: without checkpoints an input needs `data` and "
                "`processors`."
            )

        # without a collate the reader reads only the fields of the plot
        collate = plot_input.collate if plot_input.collate is not None else {"modalities": {}}

        source = {
            "name": plot_input.name,
            "id": index,
            "data": copy.deepcopy(plot_input.data),
            "processors": copy.deepcopy(plot_input.processors),
            "collate": copy.deepcopy(collate),
        }
        sources.append(source)

    return sources


def user_processors(block: dict[str, Any] | None) -> list[Processor]:
    """The processors of `analysis_config.plot.processors`, one chain that runs after the scoring."""
    if block is None:
        return []

    builder = AnalysisBuilder(copy.deepcopy(block))
    builder.add_processors(*PROCESSORS_REGISTRY.values())
    graph, _ = builder.build()

    names = list(graph.processors)
    expected = []
    for first, second in itertools.pairwise(names):
        expected.append((first, second))

    if graph.processors_edges != expected:
        raise ValueError("analysis_config.plot.processors must be one chain, it holds a graph with branches.")

    return list(graph.processors.values())


def processor_models(block: dict[str, Any] | None) -> dict[str, torch.nn.Module]:
    """The models that the processors of `analysis_config.plot.processors` need on the inference server, by key.

    A processor that runs a model on the server, for example `FakeFactorProcessor` with neural fake factors, gives it
    with `served_models()`.
    """
    models: dict[str, torch.nn.Module] = {}
    for processor in user_processors(block):
        served_models = getattr(processor, "served_models", None)
        if served_models is None:
            continue

        for model_key, model in served_models().items():
            if model_key in models:
                raise ValueError(f"Two processors serve a model under {model_key!r}, rename one of the processors.")

            models[model_key] = model

    return models


def start_server(models: dict[str, torch.nn.Module], settings: PlotSettings, num_workers: int) -> InferenceServer:
    """Start the inference server with `models`, before the dataloader workers exist.

    The server process starts from a forkserver, so a CUDA context of this process does not reach it.
    """
    # the precision of the classifier training, a fake-factor model runs in float32 all the same
    autocast_dtype = None if settings.precision is None else AUTOCAST_DTYPES.get(settings.precision, None)

    server = InferenceServer(
        models=models,
        devices=resolve_device_list({"accelerator": settings.accelerator, "devices": settings.devices}),
        num_workers=num_workers,
        to_numpy=True,
        server_id="plot",
        multiprocessing_context="forkserver",
        autocast_dtype=autocast_dtype,
        sharing_strategy="file_system",
    )
    server.start()

    return server


def make_graph(
    builder: StaticCombinedSourcesBuilder,
    source: SourceConfig,
    processors: list[Processor],
    server: InferenceServer | None,
    sample_pattern: str | None,
) -> ProcessorsGraph:
    """The training processors of `source`, followed by `processors` in one chain."""
    graph = builder.processors_graph(source)

    last = graph.last_node
    if not isinstance(last, str):
        raise ValueError(f"Source {source.name!r}: its processors must end in one node, they end in {last}.")

    for processor in processors:
        graph.add(processor)
        graph.connect([(last, processor.name)])
        last = processor.name

    graph.global_attributes = {"inference_server": server, "sample_pattern": sample_pattern}

    return graph


def plot_groups(
    source: SourceConfig, files: list[str], sample_pattern: str | None
) -> tuple[list[str], dict[int, str] | None]:
    """The groups of the plots and, for piles, the group of each class `y`."""
    if source.data.reader != "piles":
        groups = []
        for path in files:
            sample = sample_name(path, sample_pattern)
            if sample not in groups:
                groups.append(sample)

        return sorted(groups), None

    labels = get_pile_metadata(files[0]).get("labels", None)
    if not labels:
        raise RuntimeError(f"{files[0]} has no class labels in its metadata.")

    classes = {}
    for name, label in sorted(labels.items(), key=lambda item: int(item[1])):
        classes[int(label)] = str(name)

    return list(classes.values()), classes


def fill_histograms(dataset: ReaderPhysicsDataset, graph: ProcessorsGraph) -> dict[str, Hist]:
    """Run the event loop over `dataset` and return the histograms of all the workers."""
    # histograms sent after every chunk would keep the main process busy unpickling them
    graph.payloads_at_end = True
    dataset.init_dataloader(processors=graph)

    # the event loop gives the results of each chunk to the postprocessors, the collector keeps the histograms
    head, collector = CheckpointPostprocessor("leafResults"), PayloadCollector()
    postprocessors = PostprocessorsGraph()
    postprocessors.add(head, collector)
    postprocessors.chain()

    event_loop = ColumnarEventLoop(mc_datasets=[dataset], postprocessors_graph=postprocessors, fit_postprocessors=True)
    event_loop.run(mc_only=True)

    if not collector.payloads:
        raise RuntimeError(f"The files of {dataset.name!r} hold no events.")

    return collector.histograms()


def make_store(histograms: dict[str, Hist], groups: list[str], settings: PlotSettings) -> dict[str, Any]:
    """The histograms as `{group: {region: {"nominal": {observable: Hist}}}}`, the layout of `MergedHistsBuilder`."""
    store: dict[str, Any] = {}
    for group in groups:
        group_store: dict[str, Any] = {}
        filled = False

        for region in settings.regions:
            region_hists = {}
            for name in settings.histograms:
                h = histograms[f"{group}/{region}/{name}"]
                region_hists[name] = h

                # a meta group such as the fakes is data minus prompt MC, a bin with more MC holds no events
                # values() is a view of the histogram storage, so this clips the histogram itself
                if group in settings.meta_groups:
                    values = h.values(flow=True)
                    np.maximum(values, 0.0, out=values)

                # the sum of the squared weights is above zero once an entry has a weight
                variances = h.variances(flow=True)
                if variances is not None and variances.sum() > 0.0:
                    filled = True

            group_store[region] = {"nominal": region_hists}

        if filled:
            store[group] = group_store
        else:
            logger.warning(f"{group!r} has no events, it gets no entry in the plots.")

    return store


def add_stores(stores: list[dict[str, Any]]) -> dict[str, Any]:
    """The sum of the stores of several inputs, histogram by histogram."""
    combined: dict[str, Any] = {}
    for store in stores:
        for group, regions in store.items():
            if group not in combined:
                combined[group] = {}

            for region, variations in regions.items():
                if region not in combined[group]:
                    combined[group][region] = {"nominal": {}}

                target = combined[group][region]["nominal"]
                for name, h in variations["nominal"].items():
                    if name in target:
                        target[name] = target[name] + h
                    else:
                        target[name] = h.copy()

    return combined


@dataclasses.dataclass
class PdfJob:
    """One PDF of a region and its overlaid signals, drawn from one `hists.p`."""

    store_path: str
    title: str
    region: str
    plot_configs: dict[str, list[PlotConfig]]
    plot_signals: list[str] | None
    scale_z: float | None
    save_path: str
    yields_path: str


def pdf_jobs(
    out_dir: str, settings: PlotSettings, title: str, com: float | str | None, scale_z: float | None
) -> list[PdfJob]:
    """The PDFs of one input: one per region, and one more per signal with `per_signal_plots`.

    A histogram without entries in the shown samples gets no page, and a region without any gets no PDF.
    """
    store_path = os.path.join(out_dir, "hists.p")
    store = load_pickle(store_path)

    # the plots show only the samples that `sample_datasets` groups
    shown = list(store)
    if settings.sample_datasets is not None:
        shown = []
        for samples in settings.sample_datasets.values():
            for sample in samples:
                if sample in store:
                    shown.append(sample)

        if not shown:
            raise ValueError(
                f"{title}: analysis_config.plot.sample_datasets lists none of the groups {sorted(store)}. "
                "Piles give one group per class, set analysis_config.plot.sample_datasets=null for them."
            )

    jobs: list[PdfJob] = []
    empty_regions = []
    for region in settings.regions:
        plot_configs = {}
        empty_histograms = []
        for name, base_conf in settings.histograms.items():
            # the sum of the squared weights is above zero once an entry has a weight
            filled = False
            for group in shown:
                variances = store[group][region]["nominal"][name].variances(flow=True)
                if variances is not None and variances.sum() > 0.0:
                    filled = True
                    break

            # for example a same-sign mass in an opposite-sign region
            if not filled:
                empty_histograms.append(name)
                continue

            conf = settings.region_histograms.get(region, {}).get(name, base_conf)
            # the fill already binned the histograms, the plotter must not rebin them again
            region_conf = dataclasses.replace(
                conf,
                var_name=name,
                hist_bins=None,
                hist_range=None,
                hist_edges=None,
                group_key=region,
                title=conf.title or f"{title}, {region}",
            )
            if com is not None:
                region_conf.com = com  # type: ignore[assignment]  # F9 types it as a float, a combined com is a label

            # F9 draws a region without data as MC only, with the S/B and Z panels in place of the data ratio
            if region in settings.blind_regions:
                region_conf.mc_only = True

            plot_configs[name] = [region_conf]

        # for example an ee region of an input with only tau channels
        if not plot_configs:
            empty_regions.append(region)
            continue

        if empty_histograms:
            logger.warning(f"{title}, {region}: the histograms {empty_histograms} have no entries, they get no page.")

        for tag, plot_signals in settings.signal_sets:
            jobs.append(
                PdfJob(
                    store_path=store_path,
                    title=title,
                    region=region,
                    plot_configs=plot_configs,
                    plot_signals=plot_signals,
                    scale_z=scale_z,
                    save_path=os.path.join(out_dir, f"{region}{tag}.pdf"),
                    yields_path=os.path.join(out_dir, f"{region}{tag}_yields.txt"),
                )
            )

    if empty_regions:
        logger.warning(f"{title}: the regions {empty_regions} have no events, they get no PDF.")

    return jobs


def store_plotter(store_path: str, settings: PlotSettings) -> tuple[MergedHistsPlotter, dict[str, list[str]]]:
    """The plotter of a `hists.p`, and the patterns of the groups of each entry that its plots can show."""
    if store_path in _PLOTTERS:
        return _PLOTTERS[store_path]

    # without `sample_datasets` every group is its own entry, f9columnar would otherwise group by its ATLAS sample names
    builder = MergedHistsBuilder(store_path, sample_datasets={})

    # f9columnar drops an entry unless the store holds all its samples, so an entry gets only the samples of the store
    stored_datasets: dict[str, list[str]] = {}
    for entry, samples in (settings.sample_datasets or {}).items():
        stored = []
        for sample in samples:
            if sample in builder.merged_hists:
                stored.append(sample)

        if stored:
            stored_datasets[entry] = stored

    builder.ds_handler = DatasetHandler(sample_datasets=stored_datasets)
    plotter = MergedHistsPlotter(builder, labels=settings.sample_labels, colors=settings.sample_colors)

    # the plots show only the samples that `sample_datasets` groups, `pdf_jobs` checked that the store has one
    entries: dict[str, list[str]] = {}
    if settings.sample_datasets is not None:
        for entry, samples in settings.sample_datasets.items():
            entries[entry] = []
            for sample in samples:
                entries[entry].append(f"^{re.escape(sample)}$")
    else:
        for group in builder.merged_hists:
            entries[str(group)] = [f"^{re.escape(str(group))}$"]

    _PLOTTERS[store_path] = (plotter, entries)
    return plotter, entries


def page_datasets(entries: dict[str, list[str]], signals: list[str] | None, settings: PlotSettings) -> list[str]:
    """Return the group patterns of a page: every entry but the signals of other pages.

    F9 stacks a shown entry that the page does not overlay as a signal with the backgrounds.
    """
    datasets = []
    for entry, patterns in entries.items():
        if entry in settings.signals and entry not in (signals or []):
            continue

        datasets.extend(patterns)

    return datasets


def draw_pdf(job: PdfJob, settings: PlotSettings, progress: Progress | None = None) -> list[str]:
    """Draw the PDF and the yields table of `job`, and return the warnings of the drawing.

    A drawing process returns its warnings to the main process, which logs them, so they do not cut into the bar.
    """
    # a drawing process has no `setup_logger`, which quiets the TeX glyphs that mathtext cannot map
    logging.getLogger("matplotlib.mathtext").setLevel(logging.ERROR)

    # without a progress F9 starts a display of its own, which would draw over the bar of the main process
    if progress is None:
        progress = Progress(disable=True)

    plotter, entries = store_plotter(job.store_path, settings)

    # the pages as F9 `multi_plot` draws them, each with the signals of its histogram
    task = progress.add_task("Creating plots", total=len(job.plot_configs))
    yields = ""
    with warnings.catch_warnings(record=True) as caught, PdfPages(job.save_path) as pdf:
        warnings.simplefilter("always")
        for name, configs in job.plot_configs.items():
            signals = settings.histogram_signals.get(name, job.plot_signals)
            for config in configs:
                fig, _, _, page_yields = plotter.plot(
                    variable=name,
                    datasets=page_datasets(entries, signals, settings),
                    plot_signals=signals,
                    plot_config=config,
                    yields=True,
                    plot_sb=settings.plot_sb,
                    plot_z=settings.plot_z,
                    z_mode=settings.z_mode,
                    scale_z=job.scale_z,
                    neff_threshold=settings.neff_threshold,
                    sb_threshold=settings.sb_threshold,
                )
                pdf.savefig(fig)
                plt.close(fig)

                if page_yields is not None:
                    yields += f"config: {config}\n\n{page_yields}\n\n"

            progress.advance(task)

    progress.remove_task(task)

    # one final newline, as F9 `multi_plot` writes the table
    with open(job.yields_path, "w") as f:
        f.write(yields.rstrip("\n") + "\n" if yields else yields)

    messages: list[str] = []
    for warning in caught:
        message = str(warning.message)
        if message not in messages:
            messages.append(message)

    return messages


def draw_pdfs(jobs: list[PdfJob], settings: PlotSettings) -> None:
    """Draw every PDF, in `draw_workers` processes, each PDF on its own."""
    # a store written again since the last drawing of this process must load again
    _PLOTTERS.clear()

    # one PDF, or none, needs no other process
    workers = min(settings.draw_workers, len(jobs))

    progress = get_progress()
    task = progress.add_task("Plotting", total=len(jobs))
    progress.start()

    # an error must stop the display, rich shows one live display at a time
    try:
        if workers <= 1:
            # one process: the bar of each PDF counts its histograms below the main bar
            for job in jobs:
                progress.update(task, description=f"Plotting {job.title}, {job.region}")
                for message in draw_pdf(job, settings, progress):
                    logger.warning(f"{job.save_path}: {message}")

                progress.advance(task)
        else:
            # forkserver, as the inference server: a fork copies the CUDA context and the thread locks of this process
            context = multiprocessing.get_context("forkserver")
            pool = ProcessPoolExecutor(max_workers=workers, mp_context=context)

            # after an error the PDFs that wait for a process are not drawn, the context manager would draw them
            try:
                futures = {}
                for job in jobs:
                    futures[pool.submit(draw_pdf, job, settings)] = job

                for future in as_completed(futures):
                    job = futures[future]
                    for message in future.result():
                        logger.warning(f"{job.save_path}: {message}")

                    progress.update(task, description=f"Plotted {job.title}, {job.region}")
                    progress.advance(task)
            finally:
                pool.shutdown(cancel_futures=True)
    finally:
        progress.stop()


def z_scale(settings: PlotSettings, folding: KFolding | None, stage: Stage | None) -> float | None:
    """The factor that divides the Z of a stage, to show the Z of all the folds."""
    if not settings.apply_z_scale or folding is None or stage is None:
        return None

    stage_folds = folding.splits()[stage]
    return 1.0 / math.sqrt(folding.n_folds / len(stage_folds))


def plot_source(
    builder: StaticCombinedSourcesBuilder,
    source: SourceConfig,
    settings: PlotSettings,
    model: TrainedModel | None,
    server: InferenceServer | None,
    out_dir: str,
) -> dict[str, Any]:
    """Fill the histograms of one input in one event loop, save them and return the store."""
    # without a stage the plot reads the files of every stage, for example the piles of all the folds. F9 refuses
    # stage paths without a stage, so that a training never reads every stage by mistake
    if source.data.stage is None and source.data.stage_paths is not None:
        paths = []
        for stage_files in source.data.stage_paths.values():
            paths.extend(stage_files)

        source.data.paths = paths
        source.data.stage_paths = None

    files = source.data.paths_for_stage()
    groups, classes = plot_groups(source, files, settings.sample_pattern)

    fields = settings.fields
    if classes is not None:
        fields.append("y")

    processors: list[Processor] = []
    if model is not None:
        model_source = model.model_source(settings.inputs[source.name])
        processors.append(model.score_processor(source, model_source, settings.discriminants))

    processors.extend(user_processors(settings.processors))
    processors.append(
        ObservableHistograms(
            settings.histograms,
            groups,
            settings.regions,
            settings.weight_field,
            classes,
            settings.meta_groups,
            settings.blind_regions,
            settings.region_histograms,
        )
    )

    graph = make_graph(builder, source, processors, server, settings.sample_pattern)

    loader_kwargs: dict[str, Any] = {}
    if resolve_num_workers(source.data.num_workers, world_size=1) > 0:
        context = source.data.extra_dataloader_kwargs.get("multiprocessing_context", None)
        if context is not None:
            loader_kwargs["multiprocessing_context"] = context

        if source.data.prefetch_factor is not None:
            loader_kwargs["prefetch_factor"] = int(source.data.prefetch_factor)

    reader = builder.reader_for_source(source, extra_fields=fields)
    dataset = ReaderPhysicsDataset(source.name, files, is_data=False, reader=reader)
    dataset.setup_dataloader(source.data.step_size, source.data.num_workers, **loader_kwargs)

    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)

    os.makedirs(out_dir)
    graph.draw(os.path.join(out_dir, "graph.pdf"))

    logger.info(f"Reading {len(files)} {source.data.reader} files of {source.name!r}.")

    hists = fill_histograms(dataset, graph)
    store = make_store(hists, [*groups, *settings.meta_groups], settings)

    dump_pickle(os.path.join(out_dir, "hists.p"), store, pickle_fallback=True)

    return store


def fill_run(settings: PlotSettings, model: TrainedModel | None, stage_dirs: list[tuple[Stage | None, str]]) -> None:
    """Run one event loop for each stage and input, and save the histograms of each."""
    ensure_processors_registered()
    extra_processors = list(PROCESSORS_REGISTRY.values())

    sources = plot_sources(settings, model)

    builders = []
    num_workers = 0
    for stage, stage_dir in stage_dirs:
        # this builder turns the augmentations off and points the stage split of every source at `stage`
        raw = {"sources": copy.deepcopy(sources)}
        builder = StaticCombinedSourcesBuilder(raw, extra_processors=extra_processors, stage=stage)
        apply_preprocessing_overrides(builder.config, {"preprocessing_overrides": settings.preprocessing_overrides})
        builders.append((builder, stage_dir))

        for source in builder.config.sources:
            num_workers = max(num_workers, resolve_num_workers(source.data.num_workers, world_size=1))

    # one server for every model: the classifier, and the models of the processors such as the fake factors
    models: dict[str, torch.nn.Module] = {}
    if model is not None:
        models.update(model.served_models())

    for model_key, served in processor_models(settings.processors).items():
        if model_key in models:
            raise ValueError(f"A processor serves a model under {model_key!r}, which is a key of the classifier.")

        models[model_key] = served

    server = start_server(models, settings, num_workers) if models else None

    try:
        for builder, stage_dir in builders:
            stores = []
            for source in builder.config.sources:
                stores.append(
                    plot_source(
                        builder,
                        source,
                        settings,
                        model,
                        server,
                        os.path.join(stage_dir, source.name),
                    )
                )

            if settings.combine:
                combined_dir = os.path.join(stage_dir, "combined")
                os.makedirs(combined_dir, exist_ok=True)
                dump_pickle(os.path.join(combined_dir, "hists.p"), add_stores(stores), pickle_fallback=True)
    finally:
        if server is not None:
            server.shutdown()


def checkpoint_hparams(path: str) -> Any:
    """The hyperparameters that a checkpoint saved, read without building the model."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"analysis_config.plot.checkpoints names {path}, which does not exist.")

    return torch.load(path, map_location="cpu", weights_only=False)["hyper_parameters"]


def plot_run_name(run_name: str | None, settings: PlotSettings, hparams: Any) -> str:
    """The name of the plot directory: `--run-name`, else the training run of the checkpoints, else a timestamp."""
    if run_name is not None:
        return str(run_name)

    if hparams is None:
        return time.strftime("plot_%Y-%m-%d_%H-%M-%S")

    training_run = hparams.get("run_name", None)
    if training_run is None:
        raise ValueError("The checkpoint saved no run name, give the plot directory with --run-name.")

    # the folds of `seesawml train-kfold` share the run name before their `_fold<k>`
    folding = resolve_checkpoint_k_folding(hparams)
    if settings.checkpoints is not None and len(settings.checkpoints) > 1 and folding is not None:
        return str(training_run).removesuffix(fold_run_name("", folding.current_fold))

    return str(training_run)


def replace_placeholder(node: Any, placeholder: str, text: str) -> Any:
    """Return a copy of `node` with `placeholder` replaced by `text` in every key and string."""
    if isinstance(node, dict):
        out = {}
        for key, value in node.items():
            out[str(key).replace(placeholder, text)] = replace_placeholder(value, placeholder, text)

        return out

    if isinstance(node, list):
        return [replace_placeholder(item, placeholder, text) for item in node]

    if isinstance(node, str):
        return node.replace(placeholder, text)

    return node


def expand_placeholder(node: Any, name: str, values: list[Any], where: str) -> Any:
    """Return `node` with each key and list string that holds `{name}` copied once for every value.

    A copy has `{name}` replaced by the value in its key and in everything below it.
    """
    placeholder = "{" + name + "}"

    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for key, value in node.items():
            copies = {}
            if placeholder in str(key):
                for item in values:
                    copies[str(key).replace(placeholder, str(item))] = replace_placeholder(
                        value, placeholder, str(item)
                    )
            else:
                copies[str(key)] = expand_placeholder(value, name, values, f"{where}.{key}")

            for copy_key, copy_value in copies.items():
                if copy_key in out:
                    raise ValueError(f"{where} has {copy_key!r} twice after the copies for each {name}.")

                out[copy_key] = copy_value

        return out

    if isinstance(node, list):
        items = []
        for item in node:
            if isinstance(item, str) and placeholder in item:
                for value in values:
                    items.append(item.replace(placeholder, str(value)))
            else:
                items.append(expand_placeholder(item, name, values, where))

        return items

    if isinstance(node, str) and placeholder in node:
        raise ValueError(
            f"{where} is {node!r}, but only an entry whose name holds {placeholder} gets a copy for each {name}. Put "
            f"{placeholder} in the name of the entry."
        )

    return node


def plot_settings(cfg: DictConfig) -> PlotSettings:
    """The `analysis_config.plot` block of the config, with the copies of `expand`."""
    analysis_config = cfg.get("analysis_config", None)
    if analysis_config is None or analysis_config.get("plot", None) is None:
        raise ValueError("The config has no analysis_config.plot block, add an analysis_config to the entry point.")

    raw_settings = OmegaConf.to_container(analysis_config.plot, resolve=True)
    if not isinstance(raw_settings, dict):
        raise TypeError("analysis_config.plot must be a mapping.")

    settings_kwargs: dict[str, Any] = {}
    for key, value in raw_settings.items():
        settings_kwargs[str(key)] = value

    # every entry whose name holds `{name}` is copied for each value of `expand.name`
    expand = settings_kwargs.pop("expand", None) or {}
    for name, values in expand.items():
        if not values:
            raise ValueError(f"analysis_config.plot.expand.{name} is empty, give the values of {{{name}}}.")

        settings_kwargs = expand_placeholder(settings_kwargs, str(name), list(values), "analysis_config.plot")

    return PlotSettings(**settings_kwargs)


def run_plot(cfg: DictConfig, args: argparse.Namespace) -> None:
    settings = plot_settings(cfg)

    # the run name and the fold of the training, read without the model, so that --plot-only stays fast
    hparams = None
    if settings.checkpoints is not None:
        hparams = checkpoint_hparams(settings.checkpoints[0])

    run_name = plot_run_name(args.run_name, settings, hparams)
    run_dir = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "plots", run_name)

    # the Z of one model scales up to the events of all the folds, the k-fold scoring reads every event
    folding = None
    if hparams is not None and settings.checkpoints is not None and len(settings.checkpoints) == 1:
        folding = resolve_checkpoint_k_folding(hparams)

    stage_dirs = []
    for stage in settings.stages:
        stage_dirs.append((stage, os.path.join(run_dir, stage or "all")))

    names = list(settings.inputs)
    if settings.combine:
        names.append("combined")

    if not args.plot_only:
        model = TrainedModel(settings) if settings.checkpoints is not None else None
        fill_run(settings, model, stage_dirs)

    jobs: list[PdfJob] = []
    out_dirs: list[tuple[str, str]] = []
    for stage, stage_dir in stage_dirs:
        for name in names:
            out_dir = os.path.join(stage_dir, name)
            store_path = os.path.join(out_dir, "hists.p")
            if not os.path.exists(store_path):
                raise FileNotFoundError(f"{store_path} is missing. Run the plot without --plot-only first.")

            title = name
            com: float | str | None = settings.combined_com
            if name in settings.inputs:
                title = settings.inputs[name].title
                com = settings.inputs[name].com

            jobs.extend(pdf_jobs(out_dir, settings, title, com, z_scale(settings, folding, stage)))
            out_dirs.append((title, out_dir))

    draw_pdfs(jobs, settings)

    for title, out_dir in out_dirs:
        logger.info(f"Saved the plots of {title!r} to {out_dir}.")


def _plot_add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Skip the event loops and draw the plots again from the saved histograms. Give --run-name of that run.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="The plots go to <ANALYSIS_ML_RESULTS_DIR>/plots/<RUN_NAME>/. Default: the training run of the checkpoints.",
    )


plot = Command(
    name="plot",
    help="Plot any observable of the inputs and of the model, for ROOT files, piles or any other reader.",
    add_args=_plot_add_args,
    run=run_plot,
)
