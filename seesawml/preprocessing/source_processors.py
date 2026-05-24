import logging
import os
import re

import awkward as ak
import numpy as np
from f9columnar.processors import Processor
from f9columnar.utils.helpers import INVALID_CATEG_TOKEN
from f9columnar.utils.regex_helpers import extract_dataset_from_job

PROCESSORS_REGISTRY: dict[str, type[Processor]] = {}


def register_processor(processor_cls: type[Processor], name: str | None = None) -> type[Processor]:
    """Add a `Processor` subclass to the SeeSawML :data:`PROCESSORS_REGISTRY`.

    Doubles as a class decorator::

        @register_processor
        class MySourceProcessor(Processor):
            ...

    Parameters
    ----------
    processor_cls
        The `Processor` subclass to register.
    name
        Registry key. Defaults to `processor_cls.__name__`.

    """
    if not isinstance(processor_cls, type) or not issubclass(processor_cls, Processor):
        raise TypeError(f"register_processor expected a Processor subclass, got {processor_cls!r}.")

    key = name or processor_cls.__name__
    existing = PROCESSORS_REGISTRY.get(key)
    if existing is not None and existing is not processor_cls:
        raise ValueError(
            f"Processor name {key!r} is already registered to {existing.__name__!r}; "
            f"refusing to overwrite with {processor_cls.__name__!r}."
        )

    PROCESSORS_REGISTRY[key] = processor_cls
    return processor_cls


_DEFAULT_STRIP_SUFFIXES: tuple[str, ...] = (
    ".Nominal.root",
    ".tree.root",
    ".tree_metadata.root",
    ".root",
)


def _dataset_name_from_path(file_path: str, strip_suffixes: tuple[str, ...] = _DEFAULT_STRIP_SUFFIXES) -> str:
    """Extract a dataset name from `file_path`."""
    parsed = extract_dataset_from_job(file_path)
    if parsed is not None:
        return parsed.dataset

    name = os.path.basename(file_path)
    for suffix in strip_suffixes:
        if name.endswith(suffix):
            return name[: -len(suffix)]

    raise RuntimeError(
        f"Could not infer dataset name from file path {file_path!r}; "
        f"none of the suffixes {list(strip_suffixes)} matched and the rucio parser returned None."
    )


@register_processor
class LabelProcessor(Processor):
    """Attach a per-file integer `y` field to `arrays`.

    Parameters
    ----------
    labels : list[str]
        Ordered list of class names. The label index assigned to events from a
        file matching `labels[i]` is `i + offset` where `offset` is 1
        when `other_label` is true, else 0.
    other_label : bool
        If true, files that don't match any entry in `labels` are tagged
        with `label_type = 0` and label indexing for `labels` is offset
        by 1. If false, the unmatched-file behavior is controlled by
        `skip_unmatched`.
    skip_unmatched : bool
        If true, files whose dataset does not match any entry in `labels`
        yield zero events (`arrays` is sliced to length 0) so downstream
        processors and writers simply see no input from that file.
        If false (default), an unmatched file raises.
    strip_suffixes : tuple[str, ...]
        File-name suffixes tried (in order) when the rucio-style parser
        cannot identify the dataset. The first matching suffix is stripped
        from the basename and the remainder is used as the dataset name.
    name : str
        Processor instance name (override only for graph-naming reasons).
    """

    _NO_LABEL: int = -1

    def __init__(
        self,
        labels: list[str],
        other_label: bool = False,
        skip_unmatched: bool = False,
        strip_suffixes: tuple[str, ...] = _DEFAULT_STRIP_SUFFIXES,
        name: str = "labelProcessor",
    ) -> None:
        super().__init__(name=name)

        if other_label and skip_unmatched:
            raise ValueError("LabelProcessor: `other_label` and `skip_unmatched` are mutually exclusive.")

        self.labels = list(labels)
        self.other_label = other_label
        self.skip_unmatched = skip_unmatched
        self.strip_suffixes = tuple(strip_suffixes)

        self.offset = 1 if other_label else 0

        label_dct = {label: i + self.offset for i, label in enumerate(self.labels)}
        logging.info(f"[LabelProcessor] Selecting labels: {label_dct}.")

        if self.other_label:
            logging.info("[LabelProcessor] Label 0 will be assigned to files that do not match any label.")
        elif self.skip_unmatched:
            logging.info("[LabelProcessor] Files that do not match any label will yield zero events.")

    @staticmethod
    def _matches(label: str, dataset: str) -> bool:
        if label == dataset:
            return True

        # treat labels with regex metacharacters as full-match patterns
        if any(c in label for c in r".^$*+?{}[]\|()"):
            return re.fullmatch(label, dataset) is not None

        return False

    def _get_label(self) -> int:
        file_path = self.reports.get("file_path")
        if file_path is None:
            raise RuntimeError("LabelProcessor requires `reports['file_path']`!")

        dataset = _dataset_name_from_path(file_path, self.strip_suffixes)

        for i, label in enumerate(self.labels):
            if self._matches(label, dataset):
                return i + self.offset

        if self.other_label:
            return 0

        if self.skip_unmatched:
            return self._NO_LABEL

        raise RuntimeError(f"LabelProcessor: no match for dataset {dataset!r} (file {file_path!r}).")

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        label = self._get_label()
        if label == self._NO_LABEL:
            return {"arrays": arrays[:0]}

        arrays["y"] = label
        return {"arrays": arrays}


@register_processor
class WeightsProcessor(Processor):
    """Attach a per-event float `w` field to `arrays`.

    Parameters
    ----------
    weights_field : str
        Name of the source branch on the input record.
    drop_source : bool
        Drop the source branch from the awkward record after copying.
    name : str
        Processor instance name (override only for graph-naming reasons).
    """

    def __init__(
        self,
        weights_field: str = "eventWeight",
        drop_source: bool = True,
        name: str = "weightsProcessor",
    ) -> None:
        super().__init__(name=name)

        self.weights_field = weights_field
        self.drop_source = drop_source

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        if self.weights_field not in arrays.fields:
            raise RuntimeError(
                f"WeightsProcessor: branch {self.weights_field!r} not in arrays (available: {sorted(arrays.fields)})."
            )

        arrays["w"] = arrays[self.weights_field]

        if self.drop_source and self.weights_field != "w":
            arrays = ak.without_field(arrays, self.weights_field)

        return {"arrays": arrays}


@register_processor
class ScaleBranchProcessor(Processor):
    """Multiply selected branches by a per-branch scale factor.

    Parameters
    ----------
    scale_dct : dict[str, float] or None
        Mapping `{branch_name: scale_factor}`. `None` disables scaling.
    name : str
        Processor instance name (override only for graph-naming reasons).
    """

    def __init__(
        self,
        scale_dct: dict[str, float] | None = None,
        name: str = "scaleBranchProcessor",
    ) -> None:
        super().__init__(name=name)

        self.scale_dct: dict[str, float] | None = dict(scale_dct) if scale_dct else None

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        if self.scale_dct is None:
            return {"arrays": arrays}

        for branch, scale in self.scale_dct.items():
            if branch not in arrays.fields:
                raise RuntimeError(f"ScaleBranchProcessor: branch {branch!r} not found in arrays, cannot scale!")

            elements_type = str(ak.type(arrays[branch])).split("*")[-1].strip()
            arrays[branch] = arrays[branch] * getattr(np, elements_type)(scale)

        return {"arrays": arrays}


@register_processor
class SafeCastProcessor(Processor):
    """Sanitize NaN/Inf in selected branches and cast them to user-specified dtypes.

    Floating branches are first scanned for non-finite slots (NaN, +Inf, -Inf):
    those are replaced with `INVALID_CATEG_TOKEN` when the target dtype is
    integer (a direct cast would be undefined), and with NaN otherwise.

    Parameters
    ----------
    dtype_dct : dict[str, str] or None
        Mapping `{branch_name: dtype_string}`. `None` disables sanitization and casting.
    sanitize : bool
        If True replaces NaN/Inf with `INVALID_CATEG_TOKEN` or NaN.
    name : str
        Processor instance name (override only for graph-naming reasons).
    """

    def __init__(
        self,
        dtype_dct: dict[str, str] | None = None,
        sanitize: bool = True,
        name: str = "safeCastProcessor",
    ) -> None:
        super().__init__(name=name)
        self.dtype_dct: dict[str, str] | None = dict(dtype_dct) if dtype_dct else None
        self.sanitize = sanitize

        logging.info(f"[SafeCastProcessor] Enforcing dtypes: {self.dtype_dct} (sanitize={self.sanitize}).")

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        if self.dtype_dct is None:
            return {"arrays": arrays}

        for branch, dtype in self.dtype_dct.items():
            if branch not in arrays.fields:
                raise RuntimeError(f"SafeCastProcessor: branch {branch!r} not found in arrays, cannot cast!")

            target_dtype = np.dtype(dtype)
            column = arrays[branch]

            if self.sanitize:
                elements_type = str(ak.type(column)).split("*")[-1].strip()
                if elements_type.startswith("float"):
                    invalid_mask = ~np.isfinite(column)
                    if ak.any(invalid_mask, axis=None):
                        replacement = INVALID_CATEG_TOKEN if np.issubdtype(target_dtype, np.integer) else np.nan
                        column = ak.where(invalid_mask, replacement, column)

            arrays[branch] = ak.values_astype(column, target_dtype)

        return {"arrays": arrays}


@register_processor
class SourceIdProcessor(Processor):
    """Attach a constant per-event integer `source_id` field to `arrays`."""

    def __init__(self, source_id: int, name: str = "sourceIdProcessor") -> None:
        super().__init__(name=name)

        self.source_id = int(source_id)

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        arrays["source_id"] = np.int64(self.source_id)
        return {"arrays": arrays}


@register_processor
class StageSplitProcessor(Processor):
    _DEFAULT_STAGE_SPLITS: dict[str, list[int]] = {
        "train": [2, 3, 4, 5, 6, 7, 8, 9],
        "val": [0],
        "test": [1],
    }

    """Filter `arrays` to events that belong to a given train/val/test split.

    Default scheme (`branch="eventNumber"`, `divisor=10`):
        train: eventNumber % 10 in {2,3,4,5,6,7,8,9}   (i.e. >= 2)
        val:   eventNumber % 10 == 0
        test:  eventNumber % 10 == 1

    Parameters
    ----------
    stage : str
        Which key of `splits` to apply at run-time (typically `"train"`/`"val"`/`"test"`).
    branch : str
        Integer-valued branch used for the modulo split.
    divisor : int
        Modulo divisor (must be positive).
    splits : dict[str, list[int]] or None
        Mapping `{stage: residues}`. Residues across stages must be
        disjoint and together cover `range(divisor)` (the constructor
        validates this). When `None`, the default 10-modulo train/val/test
        split shown above is used.
    name : str
        Processor instance name (override only for graph-naming reasons).
    """

    def __init__(
        self,
        stage: str = "none",
        branch: str = "eventNumber",
        divisor: int = 10,
        splits: dict[str, list[int]] | None = None,
        name: str = "stageSplitProcessor",
    ) -> None:
        super().__init__(name=name)

        self._split = True
        if stage == "none":
            self._split = False
            return None

        if divisor <= 0:
            raise ValueError(f"StageSplitProcessor: divisor must be positive, got {divisor}.")

        if splits is None:
            source_splits = self._DEFAULT_STAGE_SPLITS
        else:
            source_splits = splits

        resolved_splits: dict[str, list[int]] = {}
        for stage_name, residues in source_splits.items():
            resolved_splits[stage_name] = list(residues)

        if stage not in resolved_splits:
            raise ValueError(
                f"StageSplitProcessor: stage {stage!r} not declared in splits "
                f"(known stages: {sorted(resolved_splits)})."
            )

        all_residues: list[int] = []
        for stage_name, residues in resolved_splits.items():
            for r in residues:
                if not 0 <= r < divisor:
                    raise ValueError(
                        f"StageSplitProcessor: residue {r} for stage {stage_name!r} out of range [0, {divisor})."
                    )
            all_residues.extend(residues)

        if len(set(all_residues)) != len(all_residues):
            raise ValueError(f"StageSplitProcessor: residues overlap across stages: {resolved_splits}.")

        if set(all_residues) != set(range(divisor)):
            missing = sorted(set(range(divisor)) - set(all_residues))
            raise ValueError(
                f"StageSplitProcessor: residues must cover range(0, {divisor}); "
                f"missing {missing} (have {sorted(all_residues)})."
            )

        self.stage = stage
        self.branch = branch
        self.divisor = int(divisor)
        self.splits = resolved_splits

        self.stage_residues = np.asarray(sorted(resolved_splits[stage]), dtype=np.int64)

        # precomputed bool LUT indexed by `branch % divisor` — turns the per-event
        # filter into a single modulo + gather
        self._residue_lookup = np.zeros(self.divisor, dtype=bool)
        self._residue_lookup[self.stage_residues] = True

        logging.info(
            f"[StageSplitProcessor] Keeping events for {stage} where {branch} % {divisor} "
            f"in {self.stage_residues.tolist()}."
        )

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        if not self._split:
            return {"arrays": arrays}

        if self.branch not in arrays.fields:
            raise RuntimeError(
                f"StageSplitProcessor: branch {self.branch!r} not in arrays (available: {sorted(arrays.fields)})."
            )

        residue = np.asarray(ak.to_numpy(arrays[self.branch])) % self.divisor
        mask = self._residue_lookup[residue]

        return {"arrays": arrays[mask]}


@register_processor
class RemoveInvalidParticlesProcessor(Processor):
    """Keep only valid particles per modality based on allowed values.

    For each modality declared in `modality_fields`, particles are kept
    only when every valid-filter branch owned by that modality (i.e.
    branches listed in both `valid_filter_fields` and
    `modality_fields[modality]`) takes a value listed in
    `valid_filter_fields[branch]`. The resulting mask is applied to every
    branch of the modality so its jagged structure stays aligned.

    Example
    -------
    `valid_filter_fields = {"mu_type": [2], "jet_type": [1, 2]}` together with
    `modality_fields = {"mu": ["mu_pt", "mu_type"], "jet": ["jet_type", "jet_pt"]}`
    keeps muons with `mu_type == 2` (filtering `mu_pt` and `mu_type` in lockstep)
    and jets with `jet_type in {1, 2}` (filtering `jet_type` and `jet_pt`).

    Parameters
    ----------
    valid_filter_fields : dict[str, list[int]] or None
        Mapping `{branch: [values_to_keep]}`. Particles whose value in
        `branch` is not listed are removed.
    modality_fields : dict[str, list[str]] or None
        Mapping `{modality: [branches]}` of jagged data branches. All
        branches of a modality must have equal per-event length.
    modalities_metadata : dict[str, list[str]] or None
        Mapping `{modality: [branches]}` of jagged metadata branches that
        share each modality's per-event length. Merged with
        `modality_fields` so filter branches living in metadata
        (e.g. `mu_type`) are recognised and stay aligned.
    name : str
        Processor instance name (override only for graph-naming reasons).
    """

    def __init__(
        self,
        valid_filter_fields: dict[str, list[int]] | None = None,
        modality_fields: dict[str, list[str]] | None = None,
        modalities_metadata: dict[str, list[str]] | None = None,
        name: str = "removeInvalidParticlesProcessor",
    ) -> None:
        super().__init__(name=name)

        self.valid_filter_fields = valid_filter_fields
        self.modality_fields = modality_fields
        self.modalities_metadata = modalities_metadata
        self.modality_branches: dict[str, list[str]] = {}
        self.modality_applicable: dict[str, list[str]] = {}

        if self.valid_filter_fields is None:
            return None

        if self.modality_fields is None:
            return None

        for modality, branches in self.modality_fields.items():
            extra = (modalities_metadata or {}).get(modality, [])
            self.modality_branches[modality] = list(branches) + list(extra)

        for modality, branches in self.modality_branches.items():
            applicable = [b for b in branches if b in self.valid_filter_fields]
            if applicable:
                self.modality_applicable[modality] = applicable

        logging.info(
            f"[RemoveInvalidParticlesProcessor] Filtering particles based on {self.valid_filter_fields} "
            f"for applicable: {self.modality_applicable}."
        )

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        if self.valid_filter_fields is None or self.modality_fields is None:
            return {"arrays": arrays}

        for modality, applicable in self.modality_applicable.items():
            branches = self.modality_branches[modality]

            mask = None
            for branch in applicable:
                if branch not in arrays.fields:
                    raise RuntimeError(
                        f"RemoveInvalidParticlesProcessor: branch {branch!r} "
                        f"not in arrays (available: {sorted(arrays.fields)})."
                    )

                values = arrays[branch]
                good = self.valid_filter_fields[branch]
                branch_mask = values == good[0]
                for v in good[1:]:
                    branch_mask = branch_mask | (values == v)

                mask = branch_mask if mask is None else mask & branch_mask

            if ak.all(mask, axis=None):
                continue

            for branch in branches:
                if branch not in arrays.fields:
                    raise RuntimeError(
                        f"RemoveInvalidParticlesProcessor: branch {branch!r} "
                        f"not in arrays (available: {sorted(arrays.fields)})."
                    )

                arrays[branch] = arrays[branch][mask]

        return {"arrays": arrays}
