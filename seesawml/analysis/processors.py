import dataclasses
import os
import re
from collections.abc import Callable
from typing import Any, cast

import awkward as ak
import numpy as np
import torch
import uproot
from f9columnar.ml.collate import ModalitiesDict
from f9columnar.ml.inference_server import InferenceServer
from f9columnar.ml.sources import SourcesConfigBuilder
from f9columnar.pipeline.processors import Processor
from omegaconf import OmegaConf

from seesawml.registry import register_processor
from seesawml.training.batch import model_inputs
from seesawml.utils.logging import logger


def sample_name(path: str, pattern: str | None = None) -> str:
    """The sample of a file: its name up to the first dot, or the group of the regular expression `pattern` in it."""
    name = os.path.basename(path)
    if pattern is None:
        return name.split(".")[0]

    match = re.search(pattern, name)
    if match is None or not match.group(1):
        raise ValueError(f"analysis_config.plot.sample_pattern {pattern!r} finds no sample in {name!r}.")

    return match.group(1)


def _check_fields(arrays: ak.Array, fields: list[str], processor: str) -> None:
    missing = []
    for field in fields:
        if field not in arrays.fields:
            missing.append(field)

    if missing:
        raise RuntimeError(
            f"{processor}: the arrays have no {missing}. Read them with the inputs, in `seesawml plot` with "
            "analysis_config.plot.extra_fields."
        )


def _leptons(arrays: ak.Array, flavour: str, unit_factor: float, processor: str) -> ak.Array:
    """Return the leptons of one flavour as records of `pt` (times `unit_factor`), `eta`, `phi` and `charge`."""
    fields = [f"{flavour}_pt", f"{flavour}_eta", f"{flavour}_phi", f"{flavour}_charge"]
    _check_fields(arrays, fields, processor)

    return ak.zip(
        {
            "pt": arrays[f"{flavour}_pt"] * unit_factor,
            "eta": arrays[f"{flavour}_eta"],
            "phi": arrays[f"{flavour}_phi"],
            "charge": arrays[f"{flavour}_charge"],
        }
    )


def _pair_mass(first: ak.Array, second: ak.Array) -> ak.Array:
    """Return the mass of each pair of two massless leptons."""
    mass_squared = 2.0 * first.pt * second.pt * (np.cosh(first.eta - second.eta) - np.cos(first.phi - second.phi))

    # the clip removes a negative rounding error of collinear leptons
    return np.sqrt(np.maximum(mass_squared, 0.0))


@register_processor
class SumFieldsProcessor(Processor):
    """Write the sum of some fields of each event into a new flat field.

    A jagged field adds the sum of its objects. With `absolute`, the new field holds the absolute value of the sum.

    Example
    -------
    The absolute charge of the leptons, which tells the sign category of the event:
    `fields: [el_charge, mu_charge, tau_charge]`, `output: lep_charge`, `absolute: true`.
    """

    def __init__(
        self, fields: list[str], output: str, absolute: bool = False, name: str = "sumFieldsProcessor"
    ) -> None:
        super().__init__(name=name)

        if not fields:
            raise ValueError("SumFieldsProcessor: `fields` is empty, give at least one field to add.")

        self.fields = [str(field) for field in fields]
        self.output = str(output)
        self.absolute = bool(absolute)

        if self.absolute:
            logger.info(f"[SumFieldsProcessor] Writing the absolute sum of {self.fields} into {self.output!r}.")
        else:
            logger.info(f"[SumFieldsProcessor] Writing the sum of {self.fields} into {self.output!r}.")

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        _check_fields(arrays, self.fields, "SumFieldsProcessor")

        total = np.zeros(len(arrays), dtype=np.float64)
        for field in self.fields:
            values = arrays[field]
            if values.ndim > 1:
                values = ak.sum(values, axis=1)

            total += ak.to_numpy(values)

        if self.absolute:
            total = np.abs(total)

        arrays[self.output] = total
        return {"arrays": arrays}


@register_processor
class SameSignCutProcessor(Processor):
    """Keep the events whose leptons have the charges of the decays of a pair of doubly charged Higgs bosons."""

    def __init__(
        self, flavours: list[str], lepton_types: list[int] | None = None, name: str = "sameSignCutProcessor"
    ) -> None:
        super().__init__(name=name)

        if not flavours:
            raise ValueError("SameSignCutProcessor: `flavours` is empty, give the lepton flavours, e.g. [el, mu].")

        if lepton_types is not None and not lepton_types:
            raise ValueError("SameSignCutProcessor: `lepton_types` is empty, give the types or null for every object.")

        self.flavours = [str(flavour) for flavour in flavours]
        self.lepton_types = None if lepton_types is None else [int(lepton_type) for lepton_type in lepton_types]

        if self.lepton_types is None:
            leptons = f"every object of {self.flavours}"
        else:
            leptons = f"the {self.flavours} of types {self.lepton_types}"

        logger.info(f"[SameSignCutProcessor] Keeping the events whose more common {leptons} charge appears twice.")

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        fields = []
        for flavour in self.flavours:
            fields.append(f"{flavour}_charge")
            if self.lepton_types is not None:
                fields.append(f"{flavour}_type")

        _check_fields(arrays, fields, "SameSignCutProcessor")

        positive = np.zeros(len(arrays), dtype=np.int64)
        negative = np.zeros(len(arrays), dtype=np.int64)
        for flavour in self.flavours:
            charge = arrays[f"{flavour}_charge"]

            if self.lepton_types is not None:
                types = arrays[f"{flavour}_type"]
                is_lepton = types == self.lepton_types[0]
                for lepton_type in self.lepton_types[1:]:
                    is_lepton = is_lepton | (types == lepton_type)

                charge = charge[is_lepton]

            positive += ak.to_numpy(ak.sum(charge > 0, axis=1))
            negative += ak.to_numpy(ak.sum(charge <= 0, axis=1))

        # one same-sign pair of the more common charge, and at most one pair of the other
        keep = np.maximum(positive, negative) == 2

        return {"arrays": arrays[keep]}


@register_processor
class ZCandidatesProcessor(Processor):
    """Count the leptonic Z candidates of each event.

    A candidate is a pair of leptons of one flavour with a mass in the window `low <= m < high`. The two leptons
    must have opposite charges, except for the flavours of `same_sign_flavours`, whose same-sign pairs count too.
    Every pair counts, so one lepton can be in several candidates. The mass neglects the masses of the leptons.
    """

    def __init__(
        self,
        flavours: list[str],
        mass_window: list[float],
        same_sign_flavours: list[str] | None = None,
        unit_factor: float = 1.0,
        output: str = "nzbosonslep",
        name: str = "zCandidatesProcessor",
    ) -> None:
        super().__init__(name=name)

        if not flavours:
            raise ValueError("ZCandidatesProcessor: `flavours` is empty, give at least one lepton flavour.")

        if len(mass_window) != 2 or float(mass_window[0]) >= float(mass_window[1]):
            raise ValueError(f"ZCandidatesProcessor: mass_window is {mass_window}, give [low, high] with low < high.")

        self.flavours = [str(flavour) for flavour in flavours]
        self.low = float(mass_window[0])
        self.high = float(mass_window[1])
        self.same_sign_flavours = [str(flavour) for flavour in same_sign_flavours or []]
        self.unit_factor = float(unit_factor)
        self.output = str(output)

        for flavour in self.same_sign_flavours:
            if flavour not in self.flavours:
                raise ValueError(f"ZCandidatesProcessor: same-sign flavour {flavour!r} is not in {self.flavours}.")

        logger.info(
            f"[ZCandidatesProcessor] Counting the same-flavour pairs of {self.flavours} with {self.low} <= m < "
            f"{self.high} into {self.output!r}, same-sign pairs count for {self.same_sign_flavours}."
        )

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        count = np.zeros(len(arrays), dtype=np.int64)

        for flavour in self.flavours:
            leptons = _leptons(arrays, flavour, self.unit_factor, "ZCandidatesProcessor")
            first, second = ak.unzip(ak.combinations(leptons, 2))
            mass = _pair_mass(first, second)

            candidate = (mass >= self.low) & (mass < self.high)
            if flavour not in self.same_sign_flavours:
                candidate = candidate & (first.charge != second.charge)

            count += ak.to_numpy(ak.sum(candidate, axis=1))

        arrays[self.output] = count
        return {"arrays": arrays}


@register_processor
class AverageSameSignMassProcessor(Processor):
    """Write the mean mass of the same-sign lepton pairs of each event, as `MassAvgSS` (`mavgSS`)."""

    def __init__(
        self,
        flavours: list[str],
        unit_factor: float = 1.0,
        output: str = "mavgSS",
        name: str = "averageSameSignMassProcessor",
    ) -> None:
        super().__init__(name=name)

        if not flavours:
            raise ValueError("AverageSameSignMassProcessor: `flavours` is empty, give at least one lepton flavour.")

        self.flavours = [str(flavour) for flavour in flavours]
        self.unit_factor = float(unit_factor)
        self.output = str(output)

        logger.info(
            f"[AverageSameSignMassProcessor] Writing the mean mass of the same-sign pairs of {self.flavours} into "
            f"{self.output!r}."
        )

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        # a pair can mix the flavours, so the leptons of all the flavours go into one list per event
        flavour_leptons = []
        for flavour in self.flavours:
            flavour_leptons.append(_leptons(arrays, flavour, self.unit_factor, "AverageSameSignMassProcessor"))

        leptons = ak.concatenate(flavour_leptons, axis=1)
        first, second = ak.unzip(ak.combinations(leptons, 2))
        same_sign = first.charge == second.charge

        n_pairs = ak.to_numpy(ak.sum(same_sign, axis=1))
        mass_sum = ak.to_numpy(ak.sum(_pair_mass(first, second)[same_sign], axis=1))

        average = np.full(len(arrays), -np.inf)
        has_pair = n_pairs > 0
        average[has_pair] = mass_sum[has_pair] / n_pairs[has_pair]

        arrays[self.output] = average
        return {"arrays": arrays}


class FakeFactorInput:
    """One value of each loose object that a fake factor reads: the field, its units and its sign.

    `fill` replaces a value that is not finite, such as the leading-jet pT of an event without a jet.
    """

    def __init__(self, field: str, unit_factor: float = 1.0, absolute: bool = False, fill: float | None = None) -> None:
        self.field = str(field)
        self.unit_factor = float(unit_factor)
        self.absolute = bool(absolute)
        self.fill = None if fill is None else float(fill)

    def values(self, arrays: ak.Array, loose: ak.Array) -> np.ndarray:
        """One value per loose object, in the order of the loose objects. An event field repeats for each of them."""
        values = arrays[self.field]
        if values.ndim == 1:
            values = ak.broadcast_arrays(values, loose)[0]

        return self.transform(ak.to_numpy(ak.flatten(values[loose])))

    def transform(self, column: np.ndarray) -> np.ndarray:
        """The units, the sign and the fill of the input applied to the values of a field."""
        # in float64, so that a value on a bin edge stays on it
        if self.unit_factor != 1.0:
            column = column.astype(np.float64) * self.unit_factor

        if self.absolute:
            column = np.abs(column)

        if self.fill is not None:
            column = np.where(np.isfinite(column), column, self.fill)

        return column


class FakeFactorAxis(FakeFactorInput):
    """One axis of a fake-factor histogram.

    `clip` moves a value below the first bin (above the last bin) to the centre of that bin, as TNAnalysis does.
    """

    def __init__(
        self, field: str, unit_factor: float = 1.0, absolute: bool = False, clip: list[bool] | None = None
    ) -> None:
        super().__init__(field, unit_factor, absolute)

        clip = clip if clip is not None else [False, False]
        if len(clip) != 2:
            raise ValueError(f"FakeFactorAxis {field!r}: clip is {clip}, give [low, high] booleans.")

        self.clip_low = bool(clip[0])
        self.clip_high = bool(clip[1])


class FakeFactorHistogram:
    """A fake-factor histogram of a ROOT file, looked up with the bin numbers of ROOT `FindBin`."""

    def __init__(self, file: str, histogram: str, axes: list[dict[str, Any]]) -> None:
        with uproot.open(file) as root_file:
            if histogram not in root_file:
                raise KeyError(f"{file} has no histogram {histogram!r}, it has {root_file.keys()}.")

            hist = root_file[histogram]
            # the flow bins too: ROOT reads a value outside an axis from its underflow or overflow bin
            self.values = np.asarray(hist.values(flow=True), dtype=np.float64)
            self.edges = [np.asarray(axis.edges(), dtype=np.float64) for axis in hist.axes]

        self.axes = [FakeFactorAxis(**axis) for axis in axes]
        if len(self.axes) != len(self.edges):
            raise ValueError(f"{histogram!r} has {len(self.edges)} axes, but {len(self.axes)} are configured.")

    def lookup(self, columns: list[np.ndarray]) -> np.ndarray:
        """The fake factor of each object, from one column of values per axis."""
        indices = []
        for axis, edges, values in zip(self.axes, self.edges, columns):
            centres = (edges[:-1] + edges[1:]) / 2.0
            if axis.clip_low:
                values = np.maximum(values, centres[0])

            if axis.clip_high:
                values = np.minimum(values, centres[-1])

            # a bin is [low, high): 0 is below the axis and n + 1 is above it, as in ROOT
            indices.append(np.searchsorted(edges, values, side="right"))

        return self.values[tuple(indices)]

    @property
    def fields(self) -> list[str]:
        """The fields that the axes read."""
        fields = []
        for axis in self.axes:
            fields.append(axis.field)

        return fields

    def fake_factors(self, arrays: ak.Array, loose: ak.Array) -> np.ndarray:
        """The fake factor of each loose object."""
        columns = []
        for axis in self.axes:
            columns.append(axis.values(arrays, loose).astype(np.float64))

        return self.lookup(columns)


class ServedFakeFactor(torch.nn.Module):
    """The model that the inference server runs for a fake factor: `fake_factor` of the backbone on a collated batch."""

    def __init__(self, backbone: torch.nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, modalities: ModalitiesDict, source_name: str) -> torch.Tensor:
        inputs = model_inputs(modalities, source_name)
        fake_factor = cast(Callable[..., torch.Tensor], self.backbone.fake_factor)

        # the server autocasts to the precision of the classifier, nnsf trains the fake factors in float32
        with torch.autocast(device_type="cuda", enabled=False):
            return fake_factor(inputs)


class NominalFakeFactorModel:
    """The nominal fit of a neural fake factor of nnsf, which the inference server of the graph runs.

    The model is a SeeSawML checkpoint whose backbone has `fake_factor(batch)`. The method gives `F` of each object,
    `[channels, objects]`, with the nominal fit in channel 0 and the bootstrap resamples in the other channels. This
    class gives channel 0.

    A model of objects reads the objects of an event as the arrays hold them. Select the objects before this processor
    as the training did, for example with `RemoveInvalidParticlesProcessor`.

    See: https://gitlab.cern.ch/ijs-f9-ljubljana/nnsf for more information.
    """

    def __init__(
        self,
        model: str,
        model_key: str,
        inputs: dict[str, dict[str, Any]] | None = None,
        source: str | None = None,
        probe: str | None = None,
    ) -> None:
        """Read the input fields and the training source of the model from its checkpoint.

        Parameters
        ----------
        model : str
            The path of the nnsf checkpoint.
        model_key : str
            The key of the model on the inference server.
        inputs : dict[str, dict[str, Any]] | None, optional
            How to read a model field from the arrays, `{model field: {field, unit_factor, absolute, fill}}` as in
            `FakeFactorInput`. A model field without an entry reads the field of the same name.
        source : str | None, optional
            The training source whose scalers the model uses. Required when the model trained on several sources.
        probe : str | None, optional
            The modality of objects that holds the loose object, for a model of objects. The processor sets it to the
            flavour, such as `el`.
        """
        self.path = str(model)
        self.model_key = str(model_key)

        # the checkpoint gives the fields and the sources here, the model itself runs on the server
        lmodule = self._load_checkpoint(self.path)

        sources_conf = lmodule.hparams["sources_conf"]
        if OmegaConf.is_config(sources_conf):
            sources_conf = OmegaConf.to_container(sources_conf, resolve=True)

        training_sources: dict[str, dict[str, Any]] = {}
        for training_source in sources_conf["sources"]:
            training_sources[str(training_source["name"])] = training_source

        # the scalers of the model are per training source
        if source is None:
            if len(training_sources) != 1:
                raise ValueError(
                    f"{self.path} trained on the sources {list(training_sources)}, set `source` to the one to use."
                )

            source = list(training_sources)[0]

        if source not in training_sources:
            raise ValueError(f"{self.path} has no source {source!r}, its sources are {list(training_sources)}.")

        self.source = str(source)

        inputs = dict(inputs or {})
        model_fields = []

        # modality -> model field -> how to read it
        self.inputs: dict[str, dict[str, FakeFactorInput]] = {}
        for modality, fields in training_sources[self.source]["collate"]["modalities"].items():
            self.inputs[str(modality)] = {}
            for field in fields:
                config = inputs.get(field, {"field": field})
                self.inputs[str(modality)][str(field)] = FakeFactorInput(**config)
                model_fields.append(str(field))

        # the categorical inputs are integers that the embedding reads, every other input is a float
        model_conf = lmodule.hparams.get("model_conf")
        if OmegaConf.is_config(model_conf):
            model_conf = OmegaConf.to_container(model_conf, resolve=True)

        self.categorical: set[str] | None = None
        if isinstance(model_conf, dict) and model_conf.get("embedders"):
            self.categorical = set()
            for embedder in model_conf["embedders"].values():
                for spec in embedder.get("fields", []):
                    if spec.get("kind") == "categorical":
                        self.categorical.add(str(spec["name"]))

        unknown = sorted(set(inputs) - set(model_fields))
        if unknown:
            raise ValueError(f"{self.path}: `inputs` names {unknown}, but the model reads {model_fields}.")

        # the modalities of objects and the number of objects of each that the model was trained on
        self.objects: dict[str, int] = {}
        if isinstance(model_conf, dict):
            max_tokens = (model_conf.get("composer") or {}).get("expected_max_tokens") or {}
            for modality, embedder in (model_conf.get("embedders") or {}).items():
                if embedder.get("kind") == "particle" and modality in self.inputs:
                    if modality not in max_tokens:
                        raise ValueError(
                            f"{self.path}: no `composer.expected_max_tokens` for the objects {modality!r}."
                        )

                    self.objects[str(modality)] = int(max_tokens[modality])

        self.probe = None if probe is None else str(probe)
        if self.objects and self.probe not in self.objects:
            raise ValueError(
                f"{self.path} reads the objects {sorted(self.objects)}, the loose object is in none of them: set `probe`, "
                f"now {self.probe!r}."
            )

        # the batches of the training, without its augmentations and its metadata, which the model does not read
        collate_config = SourcesConfigBuilder.build_collate_config(training_sources[self.source]["collate"])
        if collate_config is None:
            raise ValueError(f"{self.path}: the source {self.source!r} has no collate.")

        self.collate = dataclasses.replace(
            collate_config, augmentations=None, modalities_metadata=None
        ).resolved_collate_fn()

    @staticmethod
    def _load_checkpoint(path: str) -> Any:
        """The checkpoint of a fake-factor model. Its backbone must have `fake_factor(batch)`."""
        # deferred: keeps the processors registry, which the data commands load, free of the training stack
        from seesawml.training.train import load_checkpoint

        lmodule = load_checkpoint(path, disable_compile=True, disable_trackers=True)

        if not callable(getattr(lmodule.model, "fake_factor", None)):
            raise TypeError(f"{path}: {type(lmodule.model).__name__} has no `fake_factor` method, use an nnsf model.")

        return lmodule

    def _typed(self, name: str, column: np.ndarray) -> np.ndarray:
        """A category is an integer that the embedding reads, any other input a float like the model weights."""
        if self.categorical is None:
            categorical = not np.issubdtype(column.dtype, np.floating)
        else:
            categorical = name in self.categorical

        if not categorical:
            return column.astype(np.float32)

        if not np.all(np.isfinite(column)):
            raise ValueError(
                f"{self.path}: the category {name!r} has values that are not finite. Give it a `fill` in `inputs`."
            )

        return np.rint(column).astype(np.int64)

    @property
    def fields(self) -> list[str]:
        """The fields that the model inputs read."""
        fields = []
        for modality_inputs in self.inputs.values():
            for model_input in modality_inputs.values():
                fields.append(model_input.field)

        return fields

    def served_model(self) -> ServedFakeFactor:
        """The model for the inference server, which the processor asks under `model_key`."""
        return ServedFakeFactor(self._load_checkpoint(self.path).model)

    def fake_factors(self, arrays: ak.Array, loose: ak.Array, server: InferenceServer) -> np.ndarray:
        """The fake factor of each loose object, from the nominal fit of the model on the server."""
        n_objects = int(ak.sum(loose))
        if n_objects == 0:
            return np.zeros(0)

        # the event of each loose object
        counts = ak.to_numpy(ak.sum(loose, axis=1))
        events = np.repeat(np.arange(len(counts)), counts)

        # one entry per loose object, in the fields of the model
        columns: dict[str, np.ndarray | ak.Array] = {}
        for modality, modality_inputs in self.inputs.items():
            for name, model_input in modality_inputs.items():
                if modality in self.objects and modality != self.probe:
                    # the objects of its event, the leading ones as the model was trained: the varlen collate keeps
                    # every object it is given
                    objects = arrays[model_input.field][events][:, : self.objects[modality]]
                    values = model_input.transform(ak.to_numpy(ak.flatten(objects)))
                    columns[name] = ak.unflatten(self._typed(name, values), ak.num(objects))
                elif modality == self.probe:
                    # the loose object is the one object of its modality
                    columns[name] = ak.unflatten(self._typed(name, model_input.values(arrays, loose)), 1)
                else:
                    columns[name] = self._typed(name, model_input.values(arrays, loose))

        modalities, _ = self.collate((ak.zip(columns, depth_limit=1), {}))
        factors = np.asarray(server.infer(modalities, model_key=self.model_key, source_name=self.source))

        if factors.ndim != 2 or factors.shape[1] != n_objects:
            raise RuntimeError(
                f"{self.path}: `fake_factor` gave the shape {factors.shape} for {n_objects} objects, it must give "
                "[channels, objects]."
            )

        # channel 0 is the nominal fit, the other channels are the bootstrap resamples
        return factors[0].astype(np.float64)


class RunPeriodFakeFactors:
    """The fake-factor histograms `<period>/<histogram>` of several run periods, as in the TNAnalysis files.

    An object takes the fake factor of the run period of its event. That period is the last one whose first run is at
    or below the run number of the event.

    A period in `models` takes its fake factors from a model of nnsf instead of its histogram, for example a neural
    fake factor trained on Run 2 while Run 3 keeps the histogram.
    """

    def __init__(
        self,
        file: str,
        histogram: str,
        axes: list[dict[str, Any]],
        run_field: str,
        first_runs: dict[str, int],
        models: dict[str, dict[str, Any]] | None = None,
        model_key: str = "fakeFactorModel",
        probe: str | None = None,
    ) -> None:
        """Read the histogram of each run period from `file`, or the model of the period.

        Parameters
        ----------
        file : str
            The ROOT file with one directory per run period.
        histogram : str
            The histogram path inside a period directory, for example `e/FF`.
        axes : list[dict[str, Any]]
            The axes of the histogram, as in `FakeFactorHistogram`. Every period uses the same axes.
        run_field : str
            The event field with the run number, for example `run`.
        first_runs : dict[str, int]
            The first run of each period, for example `{"Run2": 0, "Run3": 400000}`. The order does not matter.
        models : dict[str, dict[str, Any]] | None, optional
            The periods whose fake factors come from a model, `{period: {model, inputs, source}}` as in
            `NominalFakeFactorModel`. Their histograms are not read.
        model_key : str, optional
            The server key of a model is `<model_key>_<period>`.
        probe : str | None, optional
            The modality of objects of a model that holds the loose object, see `NominalFakeFactorModel`.
        """
        self.run = FakeFactorInput(run_field)

        models = dict(models or {})
        unknown = sorted(set(models) - set(first_runs))
        if unknown:
            raise ValueError(f"`models` names the run periods {unknown}, the periods are {sorted(first_runs)}.")

        # the periods in the order of their first runs, each with a histogram or a model
        self.periods: list[str] = []
        self.first_runs: list[int] = []
        self.sources: list[FakeFactorHistogram | NominalFakeFactorModel] = []
        for period in sorted(first_runs, key=lambda period: first_runs[period]):
            self.periods.append(str(period))
            self.first_runs.append(int(first_runs[period]))

            if period in models:
                self.sources.append(
                    NominalFakeFactorModel(model_key=f"{model_key}_{period}", **{"probe": probe, **models[period]})
                )
            else:
                self.sources.append(FakeFactorHistogram(file, f"{period}/{histogram}", axes))

        # the axes are read for every period with a histogram, so they are read once
        self.axes = [FakeFactorAxis(**axis) for axis in axes]

    @property
    def histograms(self) -> list[FakeFactorHistogram]:
        """The histograms of the periods without a model."""
        return [source for source in self.sources if isinstance(source, FakeFactorHistogram)]

    @property
    def models(self) -> list[NominalFakeFactorModel]:
        """The models of the periods that have one."""
        return [source for source in self.sources if isinstance(source, NominalFakeFactorModel)]

    @property
    def fields(self) -> list[str]:
        """The run field, the fields that the axes read and the fields that the models read."""
        fields = [self.run.field]
        if self.histograms:
            fields.extend(axis.field for axis in self.axes)

        for model in self.models:
            fields.extend(model.fields)

        return list(dict.fromkeys(fields))

    def served_models(self) -> dict[str, torch.nn.Module]:
        """The models that the inference server must hold, by model key."""
        return {model.model_key: model.served_model() for model in self.models}

    def fake_factors(self, arrays: ak.Array, loose: ak.Array, server: InferenceServer | None = None) -> np.ndarray:
        """The fake factor of each loose object, from the histogram or the model of its run period."""
        runs = self.run.values(arrays, loose)
        periods = np.searchsorted(self.first_runs, runs, side="right") - 1

        if np.any(periods < 0):
            raise ValueError(
                f"An event of run {runs[periods < 0][0]} is before the first run period, which starts at run "
                f"{self.first_runs[0]}. Lower the first run of run_periods."
            )

        columns = []
        if self.histograms:
            for axis in self.axes:
                columns.append(axis.values(arrays, loose).astype(np.float64))

        event_periods = None
        factors = np.zeros(len(runs))
        for index, source in enumerate(self.sources):
            in_period = periods == index
            if not np.any(in_period):
                continue

            if isinstance(source, FakeFactorHistogram):
                factors[in_period] = source.lookup([column[in_period] for column in columns])
                continue

            if server is None:
                raise RuntimeError(
                    f"The fake factors of {self.periods[index]} run on the inference server, there is none."
                )

            # the model reads the loose objects of the events of this period, in the order of all the loose objects
            if event_periods is None:
                event_runs = ak.to_numpy(arrays[self.run.field])
                event_periods = np.searchsorted(self.first_runs, event_runs, side="right") - 1

            factors[in_period] = source.fake_factors(arrays, loose & (event_periods == index), server)

        return factors


@register_processor
class FakeFactorProcessor(Processor):
    """Weight the events with loose leptons by their fake factors.

    An event with a loose object (`<flavour>_type == loose_type`) is a fake event. Its weight is `-B * prod(-FF)`,
    with one fake factor per loose object and `B` the base weight of the event: 1 for data, the product of
    `mc_weight_fields` (or `weight_field`) for MC. The fake events of the MC samples in `subtracted_samples` enter
    with the opposite sign, so a meta sample holds data minus prompt MC. The fake events of other MC samples get
    weight 0.

    `missing_weights` gives a value for a field of `mc_weight_fields` that some ntuples do not hold. For example the
    Run 3 ntuples have no `weight_beamspot`, which TNAnalysis applies to Run 2 only, so it stands in as 1.

    `run_periods` gives the first run of each run period, for example `{Run2: 0, Run3: 400000}`. A flavour then reads
    the histogram `<period>/<histogram>` of each period, and an event takes the fake factors of the period of its
    `run_field`. So one file holds the fake factors of Run 2 and Run 3, as in TNAnalysis. With run periods, the
    `models` of a flavour, `{period: {model, inputs}}`, give some periods the neural fake factors of nnsf instead of
    their histograms, for example Run 2 from a model and Run 3 from the file.
    """

    def __init__(
        self,
        fake_factors: dict[str, dict[str, Any]],
        meta_samples: dict[str, list[str]],
        subtracted_samples: list[str],
        weight_field: str,
        file: str | None = None,
        mc_weight_fields: list[str] | None = None,
        missing_weights: dict[str, float] | None = None,
        run_field: str | None = None,
        run_periods: dict[str, int] | None = None,
        loose_type: int = 1,
        name: str = "fakeFactorProcessor",
    ) -> None:
        super().__init__(name=name)

        if (run_field is None) != (run_periods is None):
            raise ValueError(
                f"FakeFactorProcessor: run_field is {run_field!r} and run_periods is {run_periods}. Give both to read "
                "the histograms of each run period, or neither."
            )

        if run_periods is not None and file is None:
            raise ValueError(
                "FakeFactorProcessor: run_periods selects the histograms of `file`, the fake-factor models have no run "
                "periods. Remove run_field and run_periods, or give `file` and the models of some periods in `models`."
            )

        self.fake_factors: dict[str, FakeFactorHistogram | RunPeriodFakeFactors | NominalFakeFactorModel] = {}
        for flavour, config in fake_factors.items():
            # an empty `models`, such as the default of an analysis config, replaces no histogram
            config = dict(config)
            period_models = config.pop("models", None)

            if file is not None and "model" in config:
                raise ValueError(
                    f"FakeFactorProcessor: {flavour!r} has a model, but the processor reads the histograms of {file}. "
                    "Give either `file` and a histogram per flavour, or a model per flavour and no `file`."
                )

            if file is None and "model" not in config:
                raise ValueError(
                    f"FakeFactorProcessor: {flavour!r} has no model and the processor has no `file`. "
                    "Give either `file` and a histogram per flavour, or a model per flavour and no `file`."
                )

            if period_models and run_periods is None:
                raise ValueError(
                    f"FakeFactorProcessor: {flavour!r} has `models`, which replace the histograms of some run periods. "
                    "Give run_field and run_periods."
                )

            if file is not None and run_periods is not None:
                self.fake_factors[str(flavour)] = RunPeriodFakeFactors(
                    str(file),
                    run_field=str(run_field),
                    first_runs=run_periods,
                    models=period_models,
                    model_key=f"{name}_{flavour}",
                    **{"probe": str(flavour), **config},
                )
            elif file is not None:
                self.fake_factors[str(flavour)] = FakeFactorHistogram(str(file), **config)
            else:
                self.fake_factors[str(flavour)] = NominalFakeFactorModel(
                    model_key=f"{name}_{flavour}", **{"probe": str(flavour), **config}
                )

        self.meta_samples: dict[str, list[str]] = {}
        covered: set[str] = set()
        for meta_sample, flavours in meta_samples.items():
            self.meta_samples[str(meta_sample)] = [str(flavour) for flavour in flavours]
            for flavour in flavours:
                if flavour not in self.fake_factors:
                    raise ValueError(
                        f"FakeFactorProcessor: meta sample {meta_sample!r} names {flavour!r}, the fake factors are "
                        f"for {list(self.fake_factors)}."
                    )

                covered.add(str(flavour))

        if covered != set(self.fake_factors):
            raise ValueError(
                f"FakeFactorProcessor: the meta samples cover {sorted(covered)}, but the fake factors are for "
                f"{sorted(self.fake_factors)}. Give every flavour a meta sample."
            )

        self.subtracted_samples = [str(sample) for sample in subtracted_samples]
        self.weight_field = str(weight_field)
        self.mc_weight_fields = [str(field) for field in mc_weight_fields or []]

        self.missing_weights: dict[str, float] = {}
        for field, value in (missing_weights or {}).items():
            if field not in self.mc_weight_fields:
                raise ValueError(
                    f"FakeFactorProcessor: missing_weights names {field!r}, which is not in mc_weight_fields "
                    f"{self.mc_weight_fields}. Give a value only to a field of mc_weight_fields."
                )

            self.missing_weights[str(field)] = float(value)

        self.loose_type = int(loose_type)

        # the graph fills these from `global_attributes`, the attributes must exist
        self.inference_server: InferenceServer | None = None
        self.sample_pattern: str | None = None

        models: dict[str, str] = {}
        for flavour, fake_factor in self.fake_factors.items():
            if isinstance(fake_factor, NominalFakeFactorModel):
                models[flavour] = fake_factor.path
            elif isinstance(fake_factor, RunPeriodFakeFactors):
                for period, source in zip(fake_factor.periods, fake_factor.sources, strict=True):
                    if isinstance(source, NominalFakeFactorModel):
                        models[f"{flavour} {period}"] = source.path

        if file is not None:
            logger.info(
                f"[FakeFactorProcessor] Fake factors of {list(self.fake_factors)} from the histograms of {file}."
            )

        if models:
            logger.info(f"[FakeFactorProcessor] Fake factors from the models {models}, run by the inference server.")

    @property
    def models(self) -> list[NominalFakeFactorModel]:
        """The fake-factor models of all the flavours."""
        models = []
        for fake_factor in self.fake_factors.values():
            if isinstance(fake_factor, NominalFakeFactorModel):
                models.append(fake_factor)
            elif isinstance(fake_factor, RunPeriodFakeFactors):
                models.extend(fake_factor.models)

        return models

    def served_models(self) -> dict[str, torch.nn.Module]:
        """The models that the inference server must hold for this processor, by model key. None with the ROOT file."""
        return {model.model_key: model.served_model() for model in self.models}

    def _base_weight(self, arrays: ak.Array, is_data: bool) -> np.ndarray:
        if is_data:
            return np.ones(len(arrays))

        if not self.mc_weight_fields:
            return ak.to_numpy(arrays[self.weight_field]).astype(np.float64)

        # a field that the ntuples do not hold takes its value of `missing_weights`
        read = []
        for field in self.mc_weight_fields:
            if field in arrays.fields or field not in self.missing_weights:
                read.append(field)

        _check_fields(arrays, read, "FakeFactorProcessor")

        base = np.ones(len(arrays))
        for field in self.mc_weight_fields:
            if field in read:
                base = base * ak.to_numpy(arrays[field])
            else:
                base = base * self.missing_weights[field]

        return base

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        sample = sample_name(self.reports["file"], self.sample_pattern)
        is_data = sample.lower().startswith("data")

        product = np.ones(len(arrays))
        loose_events: dict[str, np.ndarray] = {}
        for flavour, fake_factor in self.fake_factors.items():
            _check_fields(arrays, [f"{flavour}_type", *fake_factor.fields], "FakeFactorProcessor")

            loose = arrays[f"{flavour}_type"] == self.loose_type

            if isinstance(fake_factor, NominalFakeFactorModel):
                if self.inference_server is None:
                    raise RuntimeError(
                        "The fake-factor models run on the inference server, but the graph has no server."
                    )

                values = fake_factor.fake_factors(arrays, loose, self.inference_server)
            elif isinstance(fake_factor, RunPeriodFakeFactors):
                values = fake_factor.fake_factors(arrays, loose, self.inference_server)
            else:
                values = fake_factor.fake_factors(arrays, loose)

            # every loose object multiplies the weight by -FF
            factors = ak.unflatten(-values, ak.to_numpy(ak.sum(loose, axis=1)))
            product = product * ak.to_numpy(ak.prod(factors, axis=1))
            loose_events[flavour] = ak.to_numpy(ak.any(loose, axis=1))

        fake = np.zeros(len(arrays), dtype=bool)
        for has_loose in loose_events.values():
            fake |= has_loose

        fake_weight = -self._base_weight(arrays, is_data) * product

        # a meta sample is data minus prompt MC
        if not is_data:
            if sample in self.subtracted_samples:
                fake_weight = -fake_weight
            else:
                fake_weight = np.zeros(len(arrays))

        weight = ak.to_numpy(arrays[self.weight_field]).astype(np.float64)
        arrays[self.weight_field] = np.where(fake, fake_weight, weight)

        assigned = np.zeros(len(arrays), dtype=bool)
        for meta_sample, flavours in self.meta_samples.items():
            selected = np.zeros(len(arrays), dtype=bool)
            for flavour in flavours:
                selected |= loose_events[flavour]

            selected &= fake & ~assigned
            arrays[meta_sample] = selected
            assigned |= selected

        return {"arrays": arrays}
