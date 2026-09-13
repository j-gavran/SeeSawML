import os
import re

import awkward as ak
import numpy as np
from f9columnar.pipeline.processors import Processor
from f9columnar.utils.helpers import INVALID_CATEG_TOKEN, load_pickle
from f9columnar.utils.regex_helpers import extract_dataset_from_job

from seesawml.preprocessing.weights_2d import resolve_weights_path
from seesawml.registry import register_processor
from seesawml.utils.logging import logger

_DEFAULT_STRIP_SUFFIXES: tuple[str, ...] = (
    ".Nominal.root",
    ".tree.root",
    ".tree_metadata.root",
    ".root",
    ".parquet",
    ".hdf5",
    ".h5",
    ".npz",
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
    label_patterns : dict[str, list[str]] or None
        Optional per-class match patterns, keyed by an entry of `labels`.
        A class with an entry here matches a file when any of its patterns
        matches the dataset name (same exact-or-regex rule as a label
        entry). A class without an entry matches on the label itself. This
        keeps `labels` readable (e.g. `signal`) when the files need a regex.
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
        label_patterns: dict[str, list[str]] | None = None,
        name: str = "labelProcessor",
    ) -> None:
        super().__init__(name=name)

        if other_label and skip_unmatched:
            raise ValueError("LabelProcessor: `other_label` and `skip_unmatched` are mutually exclusive.")

        self.labels = list(labels)
        self.other_label = other_label
        self.skip_unmatched = skip_unmatched
        self.strip_suffixes = tuple(strip_suffixes)

        self.label_patterns: dict[str, list[str]] = {}
        for label, patterns in (label_patterns or {}).items():
            if label not in self.labels:
                raise ValueError(f"LabelProcessor: label_patterns key {label!r} is not an entry of {self.labels}.")

            self.label_patterns[str(label)] = [str(pattern) for pattern in patterns]

        self.offset = 1 if other_label else 0

        label_dct = {label: i + self.offset for i, label in enumerate(self.labels)}
        logger.info(f"[LabelProcessor] Selecting labels: {label_dct}.")

        if self.other_label:
            logger.info("[LabelProcessor] Label 0 will be assigned to files that do not match any label.")
        elif self.skip_unmatched:
            logger.info("[LabelProcessor] Files that do not match any label will yield zero events.")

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
            # a class without patterns matches on the label itself
            for pattern in self.label_patterns.get(label, [label]):
                if self._matches(pattern, dataset):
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

        logger.info(f"[WeightsProcessor] Reading the event weight from {self.weights_field!r} into 'w'.")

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
class ConstantBranchesProcessor(Processor):
    """Add branches with one constant value each, for what a dataset does not carry.

    `flat` branches get one value per event, `jagged` branches one value per object with the
    structure of the `like` branch. Typical uses: `w: 1.0` for unweighted datasets, `y: -1` for
    unlabeled ones, zero track and pid branches for detectors without tracking.

    Parameters
    ----------
    flat : dict[str, float] or None
        `{branch: value}` event-level branches.
    jagged : dict[str, float] or None
        `{branch: value}` per-object branches shaped like `like`.
    like : str or None
        Jagged branch whose structure the `jagged` branches copy, required with `jagged`.
    name : str
        Processor instance name (override only for graph-naming reasons).
    """

    def __init__(
        self,
        flat: dict[str, float] | None = None,
        jagged: dict[str, float] | None = None,
        like: str | None = None,
        name: str = "constantBranchesProcessor",
    ) -> None:
        super().__init__(name=name)
        self.flat = {} if flat is None else {str(k): float(v) for k, v in flat.items()}
        self.jagged = {} if jagged is None else {str(k): float(v) for k, v in jagged.items()}
        self.like = None if like is None else str(like)

        if not self.flat and not self.jagged:
            raise ValueError("ConstantBranchesProcessor: give `flat` or `jagged` branches to add.")

        if self.jagged and self.like is None:
            raise ValueError(
                "ConstantBranchesProcessor: `jagged` branches need `like`, the branch whose structure they copy."
            )

        added = f"flat={self.flat}" if self.flat else ""
        if self.jagged:
            added = f"{added}, " if added else ""
            added += f"jagged={self.jagged} shaped like {self.like!r}"

        logger.info(f"[ConstantBranchesProcessor] Adding constant branches: {added}.")

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        for branch, value in self.flat.items():
            arrays[branch] = np.full(len(arrays), value, dtype=np.float32)

        if self.jagged:
            if self.like not in arrays.fields:
                raise RuntimeError(
                    f"ConstantBranchesProcessor: `like` branch {self.like!r} not in arrays (available: {arrays.fields})."
                )

            for branch, value in self.jagged.items():
                arrays[branch] = ak.values_astype(ak.full_like(arrays[self.like], value), np.float32)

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

        if self.scale_dct is None:
            logger.info("[ScaleBranchProcessor] No `scale_dct` given, every branch passes through unscaled.")
        else:
            logger.info(f"[ScaleBranchProcessor] Scaling branches: {self.scale_dct}.")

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

        logger.info(f"[SafeCastProcessor] Enforcing dtypes: {self.dtype_dct} (sanitize={self.sanitize}).")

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

        logger.info(f"[SourceIdProcessor] Tagging every event with source_id={self.source_id}.")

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

        logger.info(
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

        logger.info(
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


@register_processor
class ColumnLabelProcessor(Processor):
    """Set the integer label `y` from a column of the input.

    The counterpart of `LabelProcessor` for files that store the label inside rather than in
    the file name. `field` takes an integer column as it is, `one_hot_fields` takes the argmax
    over several boolean or integer columns. `value_map` renumbers the labels afterwards and
    rejects values it does not list.

    Parameters
    ----------
    field : str or None
        Column holding an integer label per event.
    one_hot_fields : list[str] or None
        Columns holding one class each, the label is the position of the column that is set.
    value_map : dict[int, int] or None
        Mapping `{value in the file: label}` applied after reading.
    offset : int
        Added to every label last, to place the classes of one dataset after those of another.
    drop_source : bool
        Remove the source column(s) from the arrays once `y` is set.
    name : str
        Processor instance name (override only for graph-naming reasons).
    """

    def __init__(
        self,
        field: str | None = None,
        one_hot_fields: list[str] | None = None,
        value_map: dict[int, int] | None = None,
        offset: int = 0,
        drop_source: bool = True,
        name: str = "columnLabelProcessor",
    ) -> None:
        super().__init__(name=name)

        self.field = None if field is None else str(field)
        self.one_hot_fields = None if one_hot_fields is None else [str(column) for column in one_hot_fields]
        self.value_map = None if value_map is None else {int(k): int(v) for k, v in value_map.items()}
        self.offset = int(offset)
        self.drop_source = bool(drop_source)

        if (self.field is None) == (self.one_hot_fields is None):
            raise ValueError("ColumnLabelProcessor: give exactly one of `field` or `one_hot_fields`.")

        if self.one_hot_fields is not None and len(self.one_hot_fields) < 2:
            raise ValueError("ColumnLabelProcessor: `one_hot_fields` needs at least two columns.")

        if self.field is not None:
            source = f"column {self.field!r}"
        else:
            source = f"the argmax over {self.one_hot_fields}"

        logger.info(
            f"[ColumnLabelProcessor] Reading the label 'y' from {source} "
            f"(value_map={self.value_map}, offset={self.offset})."
        )

    def _source_columns(self) -> list[str]:
        if self.field is not None:
            return [self.field]

        return list(self.one_hot_fields or [])

    def _read_labels(self, arrays: ak.Array) -> np.ndarray:
        columns = []
        for column in self._source_columns():
            if column not in arrays.fields:
                raise RuntimeError(
                    f"ColumnLabelProcessor: column {column!r} not in arrays (available: {arrays.fields})."
                )

            columns.append(np.asarray(ak.to_numpy(arrays[column])))

        if self.field is not None:
            return columns[0].astype(np.int64)

        one_hot = np.stack(columns, axis=1)

        empty = np.flatnonzero(~one_hot.any(axis=1))
        if empty.size:
            raise ValueError("ColumnLabelProcessor: every row must set one column.")

        return np.argmax(one_hot, axis=1).astype(np.int64)

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        labels = self._read_labels(arrays)

        if self.value_map is not None:
            unknown = sorted(set(np.unique(labels).tolist()) - set(self.value_map))
            if unknown:
                raise ValueError(
                    f"ColumnLabelProcessor: values {unknown} are not in value_map {self.value_map}. "
                    "Add them to the map or drop those events upstream."
                )

            mapped = np.empty_like(labels)
            for value, label in self.value_map.items():
                mapped[labels == value] = label
            labels = mapped

        arrays["y"] = labels + self.offset

        if self.drop_source:
            for column in self._source_columns():
                if column != "y":
                    arrays = ak.without_field(arrays, column)

        return {"arrays": arrays}


@register_processor
class EventIndexProcessor(Processor):
    """Add the running index of every event inside its input file.

    Public datasets rarely carry an event number, this index lets `StageSplitProcessor` split
    them by modulo all the same. It is the chunk start from the reports plus the position in
    the chunk, so it is unique inside a file and reproducible across runs.

    Parameters
    ----------
    field : str
        Name of the index column.
    name : str
        Processor instance name (override only for graph-naming reasons).
    """

    def __init__(self, field: str = "event_index", name: str = "eventIndexProcessor") -> None:
        super().__init__(name=name)
        self.field = str(field)

        logger.info(f"[EventIndexProcessor] Numbering the events of every file into {self.field!r}.")

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        start = self.reports.get("start")
        if start is None:
            raise RuntimeError("EventIndexProcessor requires `reports['start']`!")

        arrays[self.field] = np.arange(int(start), int(start) + len(arrays), dtype=np.int64)
        return {"arrays": arrays}


@register_processor
class Weights2DProcessor(Processor):
    """Apply a fitted `WeightMap2D` to each event, into the weight branch `w`.

    The pickle is found the way the other fitters find theirs: the command saves
    `<source_name>_<hash>.p`, and the processor loads the one pickle of `source_name`. Give
    `weights_hash` when several fits of the same source exist, or `weights_path` for an
    explicit file. The pickle also carries the config of the fit, and `x_field`, `y_field` and
    `label_field` have to be the ones it was fitted with. A lookup in other variables cannot fail
    on its own, it just returns wrong weights.

    Parameters
    ----------
    x_field : str
        Branch of the first map axis.
    y_field : str
        Branch of the second map axis.
    source_name : str or None
        The name of the fitted source, whose pickle the processor loads.
    weights_hash : str or None
        The config hash of the fit, to select one of several pickles of the source.
    weights_dir : str or None
        The directory of the pickles. `None` reads `ANALYSIS_ML_RESULTS_DIR/weights_2d`.
    weights_path : str or None
        An explicit pickle file. It takes the place of the three arguments above.
    label_field : str
        Branch of the integer class label.
    mode : str
        `multiply` multiplies the looked-up weight into the `w` branch, which must exist.
        `replace` writes the looked-up weight as `w`.
    name : str
        Processor instance name (override only for graph-naming reasons).
    """

    MODES = ("multiply", "replace")

    def __init__(
        self,
        x_field: str,
        y_field: str,
        source_name: str | None = None,
        weights_hash: str | None = None,
        weights_dir: str | None = None,
        weights_path: str | None = None,
        label_field: str = "y",
        mode: str = "multiply",
        name: str = "weights2DProcessor",
    ) -> None:
        super().__init__(name=name)

        self.x_field = str(x_field)
        self.y_field = str(y_field)
        self.label_field = str(label_field)
        self.mode = str(mode)

        if self.mode not in self.MODES:
            raise ValueError(f"Weights2DProcessor: `mode` is one of {self.MODES}, got {self.mode!r}.")

        if (weights_path is None) == (source_name is None):
            raise ValueError("Weights2DProcessor: give `source_name` or `weights_path`, not both.")

        if weights_path is None:
            weights_path = resolve_weights_path(str(source_name), weights_hash=weights_hash, weights_dir=weights_dir)

        self.weights_path = str(weights_path)

        payload = load_pickle(self.weights_path)
        self.weight_map = payload["weight_map"]

        fit_config = payload.get("config")
        if fit_config is None:
            raise RuntimeError(f"Weights2DProcessor: {self.weights_path} carries no fit config, refit the map.")

        for key, fitted, given in (
            ("x_field", fit_config.x_field, self.x_field),
            ("y_field", fit_config.y_field, self.y_field),
            ("label_field", fit_config.label_field, self.label_field),
        ):
            if fitted != given:
                raise ValueError(f"Weights2DProcessor: the map was fitted with {key}={fitted!r}, not {given!r}.")

        name_of_map = os.path.basename(self.weights_path)
        logger.info(f"[Weights2DProcessor] Applying the '{fit_config.target}' map {name_of_map} ({self.mode}).")

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        for branch in (self.x_field, self.y_field, self.label_field):
            if branch not in arrays.fields:
                raise RuntimeError(f"Weights2DProcessor: branch {branch!r} not in arrays ({arrays.fields}).")

        x = np.asarray(ak.to_numpy(arrays[self.x_field]), dtype=np.float64)
        y = np.asarray(ak.to_numpy(arrays[self.y_field]), dtype=np.float64)
        labels = np.asarray(ak.to_numpy(arrays[self.label_field]), dtype=np.int64)

        weights = self.weight_map.lookup(x, y, labels)

        if self.mode == "multiply":
            if "w" not in arrays.fields:
                raise RuntimeError("Weights2DProcessor: mode 'multiply' needs a `w` branch, use mode 'replace'.")

            weights = weights * np.asarray(ak.to_numpy(arrays["w"]), dtype=np.float64)

        arrays["w"] = weights.astype(np.float32)

        return {"arrays": arrays}
