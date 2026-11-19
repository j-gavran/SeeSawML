import math
import os
from typing import Any, NoReturn

from f9columnar.utils.helpers import load_pickle
from omegaconf import DictConfig, OmegaConf, open_dict
from omegaconf.errors import OmegaConfBaseException

from seesawml.utils.helpers import get_hash_key
from seesawml.utils.logging import logger


def _unique_source_names(dataset_conf: DictConfig | dict[str, Any], *, owner: str) -> list[str]:
    """Yaml-order unique source names, one MC-weights pickle per name."""
    names: list[str] = []
    seen: set[str] = set()
    for src in dataset_conf.get("sources", None) or []:
        sid = src.get("id") if hasattr(src, "get") else src["id"]
        name = src.get("name") if hasattr(src, "get") else src["name"]
        if name is None or sid is None:
            continue

        int(sid)  # a non-integer source id is a config error, fail here
        if str(name) not in seen:
            seen.add(str(name))
            names.append(str(name))

    if not names:
        raise RuntimeError(f"{owner}: no sources declared in dataset_conf.sources.")

    return names


def _mc_blob_path(source_name: str, hash_key: str) -> str:
    """The one path convention for a source's MC-weights pickle."""
    return os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "mc_class_weights", f"{source_name}_{hash_key}.p")


def _per_source_sumw_counts(
    source_name: str,
    hash_key: str,
) -> tuple[dict[int, float], dict[int, int]] | None:
    """Read per-class signed `sum_w` and `counts` from the source's MC-weights pickle.

    A class absent from a source contributes 0 to both pooled sums, so callers use
    `.get(k, 0)`. Returns `None` when the pickle is missing or malformed, so the
    caller can collect the offending source names into one error.
    """
    path = _mc_blob_path(source_name, hash_key)
    if not os.path.exists(path):
        return None

    blob = load_pickle(path)
    if not isinstance(blob, dict):
        return None

    sum_w = blob.get("sum_w")
    counts = blob.get("counts")
    if sum_w is None or counts is None:
        return None

    return {int(k): float(v) for k, v in sum_w.items()}, {int(k): int(v) for k, v in counts.items()}


def _class_labels(class_names: list[str] | None, n_classes: int) -> list[str]:
    """Class labels for error messages, falling back to stringified indices."""
    if class_names and len(class_names) == n_classes:
        return class_names
    return [str(c) for c in range(n_classes)]


def _raise_missing_pickles(owner: str, missing: list[str], hash_key: str) -> NoReturn:
    """Raise the shared missing/malformed MC-weights pickle error."""
    cw_dir = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "mc_class_weights")
    raise FileNotFoundError(
        f"{owner}: MC-weights pickles missing or malformed (no `sum_w`/`counts`) for sources {missing} "
        f"at {cw_dir}/<source>_{hash_key}.p. Run `seesawml weights --mc` to produce them."
    )


def resolve_z_per_class(
    dataset_conf: DictConfig | dict[str, Any],
    n_classes: int,
    class_names: list[str] | None = None,
) -> list[float]:
    """Pool the per-class signed-weight mean `Z_k = E[W|K=k]` across all sources.

    Numerators (`sum_w`, signed) and denominators (`counts`) are summed separately
    over sources and divided once. That is the pooled conditional mean, not the mean
    of per-source means. Every returned `Z_k` is finite and `> 0`, otherwise raises.
    With `--merge-source-ids` preprocessing, grouped names carry the same pooled
    blob, so per-name pooling would count each group once per member.
    """
    if n_classes < 2:
        # The composition is a K-way softmax with K >= 2 (cf. InferenceWrapper).
        raise ValueError(f"resolve_z_per_class: n_classes must be >= 2 (K-way softmax), got {n_classes}.")

    source_names = _unique_source_names(dataset_conf, owner="z_per_class")
    hash_key = get_hash_key(dataset_conf, to_hash=True)

    pooled_sum_w = [0.0] * n_classes
    pooled_counts = [0] * n_classes

    missing: list[str] = []
    for name in source_names:
        loaded = _per_source_sumw_counts(name, hash_key)
        if loaded is None:
            missing.append(name)
            continue

        sum_w, counts = loaded
        for label, c in counts.items():
            if not (0 <= label < n_classes):
                # out-of-range labels (e.g. a `data` sentinel) are not composition classes
                continue
            pooled_counts[label] += int(c)
            pooled_sum_w[label] += float(sum_w.get(label, 0.0))

    if missing:
        _raise_missing_pickles("z_per_class", missing, hash_key)

    labels = _class_labels(class_names, n_classes)

    z_per_class: list[float] = []
    for k in range(n_classes):
        n_k = pooled_counts[k]
        if n_k <= 0:
            raise ValueError(f"Class {labels[k]!r} (index {k}) has zero pooled count, so Z_k is undefined.")

        z_k = pooled_sum_w[k] / n_k

        if not math.isfinite(z_k) or z_k <= 0.0:
            # Z_k = E[W|K=k] > 0 is the physicality requirement re-checked at task construction.
            raise ValueError(f"Class {labels[k]!r} (index {k}) has non-positive or non-finite Z_k = {z_k:.6g}.")

        z_per_class.append(z_k)

    width = max(len(label) for label in labels)
    lines = [f"z_per_class, E[W|K=k] pooled over {len(source_names)} sources:"]
    for k in range(n_classes):
        lines.append(f"  {labels[k]:<{width}}  Z={z_per_class[k]:.4e}  N={pooled_counts[k]:,}")

    logger.info("\n".join(lines))

    return z_per_class


def resolve_z_per_source_class(
    dataset_conf: DictConfig | dict[str, Any],
    n_classes: int,
    class_names: list[str] | None = None,
) -> tuple[list[str], list[list[float]], list[list[bool]]]:
    """Resolve `Z_sk = E[W|source=s,K=k]` without pooling sources.

    Rows follow yaml-order unique source names, matching the `source_name_indices`
    convention. A source may omit classes: those elements get the neutral placeholder
    `1.0` and `False` in the validity mask. Observed elements must be finite and `> 0`.
    """
    if n_classes < 2:
        raise ValueError(f"resolve_z_per_source_class: n_classes must be >= 2, got {n_classes}.")

    source_names = _unique_source_names(dataset_conf, owner="z_per_source_class")
    hash_key = get_hash_key(dataset_conf, to_hash=True)
    labels = _class_labels(class_names, n_classes)
    z_rows: list[list[float]] = []
    valid_rows: list[list[bool]] = []
    missing: list[str] = []

    for source_name in source_names:
        loaded = _per_source_sumw_counts(source_name, hash_key)
        if loaded is None:
            missing.append(source_name)
            continue

        sum_w, counts = loaded
        z_row = [1.0] * n_classes
        valid_row = [False] * n_classes
        for k in range(n_classes):
            n_sk = int(counts.get(k, 0))
            if n_sk <= 0:
                continue
            z_sk = float(sum_w.get(k, 0.0)) / n_sk
            if not math.isfinite(z_sk) or z_sk <= 0.0:
                raise ValueError(
                    f"z_per_source_class: source {source_name!r}, class {labels[k]!r} (index {k}) has "
                    f"non-positive or non-finite Z_s,k = {sum_w.get(k, 0.0):.6g} / {n_sk} = {z_sk:.6g}. "
                    "W/Z_s,k standardization requires every observed element to have Z_s,k > 0."
                )
            z_row[k] = z_sk
            valid_row[k] = True

        z_rows.append(z_row)
        valid_rows.append(valid_row)

    if missing:
        _raise_missing_pickles("z_per_source_class", missing, hash_key)

    # one column for each source
    width = max(len(label) for label in labels)
    col = max(len(name) for name in source_names)
    lines = [
        "z_per_source_class, E[W|s,K=k] of each source:",
        f"  {'':<{width}}" + "".join(f"  {n:>{col}}" for n in source_names),
    ]
    for k in range(n_classes):
        row = f"  {labels[k]:<{width}}"
        for z_row, valid_row in zip(z_rows, valid_rows, strict=True):
            cell = f"{z_row[k]:.4e}" if valid_row[k] else "absent"
            row += f"  {cell:>{col}}"

        lines.append(row)

    logger.info("\n".join(lines))

    return source_names, z_rows, valid_rows


def _is_concrete_z_list(value: Any) -> bool:
    """True if `value` is an already-resolved non-empty numeric list (idempotency check)."""
    if value is None:
        return False

    if OmegaConf.is_config(value):
        if not OmegaConf.is_list(value):
            return False
        try:
            container = OmegaConf.to_container(value, resolve=True)
        except OmegaConfBaseException:
            return False

        value = container

    if not isinstance(value, (list, tuple)):
        return False

    try:
        for v in value:
            float(v)
    except (TypeError, ValueError):
        return False

    return len(value) > 0


def _is_concrete_z_matrix(value: Any) -> bool:
    """True for a non-empty rectangular numeric `[source][class]` matrix."""
    if value is None:
        return False
    if OmegaConf.is_config(value):
        if not OmegaConf.is_list(value):
            return False
        try:
            value = OmegaConf.to_container(value, resolve=True)
        except OmegaConfBaseException:
            return False

    if not isinstance(value, (list, tuple)) or not value:
        return False

    width: int | None = None
    for row in value:
        if not isinstance(row, (list, tuple)) or not row:
            return False
        if width is None:
            width = len(row)
        elif len(row) != width:
            return False

        try:
            for cell in row:
                float(cell)
        except (TypeError, ValueError):
            return False

    return True


def _set_task_field(task_cfg: Any, key: str, value: Any) -> None:
    """Write `task_cfg[key] = value`, honoring OmegaConf's open_dict where needed."""
    if OmegaConf.is_config(task_cfg):
        with open_dict(task_cfg):
            task_cfg[key] = value
        return None

    task_cfg[key] = value
    return None


def _weight_head_kind(task_cfg: Any) -> str | None:
    """Return the configured weight-head registry kind, if any.

    `kind` then `name` is the `TasksBuilder.build` routing; the historical registry
    name in `task_name` is kept for backwards compatibility with the original pre-pass.
    """
    for field in ("kind", "name", "task_name"):
        value = str(task_cfg.get(field, "") or "")
        if value == "mean_weight_regression":
            return value
    return None


def _task_configs(model_conf: DictConfig) -> list[Any]:
    """Task config entries under `tasks:`, `[]` when absent."""
    if not hasattr(model_conf, "get"):
        return []

    tasks = model_conf.get("tasks", None)
    if tasks is None:
        return []

    return list(tasks)


def _global_classes(model_conf: DictConfig) -> list[Any] | None:
    """The top-level `model_conf.classes` list, resolved to a plain container."""
    classes_global = model_conf.get("classes", None)
    if OmegaConf.is_config(classes_global):
        classes_global = list(OmegaConf.to_container(classes_global, resolve=True))  # type: ignore[arg-type]
    return classes_global


def _task_label(task_cfg: Any) -> str:
    """Display name for log/error messages."""
    return str(task_cfg.get("task_name", None) or task_cfg.get("name", "?"))


def _task_class_names(task_cfg: Any, classes_global: list[Any] | None, *, kind: str) -> tuple[list[str] | None, int]:
    """Resolve `(class_names, n_classes)` the same way the task's `from_config` does."""
    task_classes = task_cfg.get("classes", None) or classes_global
    if OmegaConf.is_config(task_classes):
        task_classes = list(OmegaConf.to_container(task_classes, resolve=True))  # type: ignore[arg-type]

    if task_classes:
        class_names = [str(c) for c in task_classes]
        return class_names, len(class_names)

    if task_cfg.get("n_classes", None) is not None:
        return None, int(task_cfg.get("n_classes"))

    raise ValueError(
        f"Task {_task_label(task_cfg)!r}: {kind} requires `classes` or `n_classes` (on the task or globally on "
        "model_conf.classes) to resolve weight statistics."
    )


def add_z_per_class(model_conf: DictConfig, dataset_conf: DictConfig) -> None:
    """Bake pooled and per-source `Z` onto every mean weight head that requests it.

    The mean head requests Z whenever `standardize_by_z` is true (the default).
    Writes `z_per_class`, `z_source_names`, `z_per_source_class`, and
    `z_per_source_class_valid` onto the task config in place, before task construction.
    Idempotent: a task whose pooled and per-source Z are already concrete is left
    untouched, so reloading a checkpoint needs no pickles.
    """
    classes_global = _global_classes(model_conf) if hasattr(model_conf, "get") else None

    for task_cfg in _task_configs(model_conf):
        kind = _weight_head_kind(task_cfg)
        if kind != "mean_weight_regression":
            continue

        if not bool(task_cfg.get("standardize_by_z", True)):
            # raw-W regression consumes no Z during training; composition can still be
            # given an explicit `z_per_class` when needed
            logger.info(f"Task {_task_label(task_cfg)!r}: standardize_by_z is disabled, skipping Z resolution.")
            continue

        pooled_z_is_concrete = _is_concrete_z_list(task_cfg.get("z_per_class", None))
        source_z_is_concrete = _is_concrete_z_matrix(task_cfg.get("z_per_source_class", None))

        # A legacy pinned pooled vector alone does not suppress resolving the source rows.
        if pooled_z_is_concrete and source_z_is_concrete:
            logger.info(f"Task {_task_label(task_cfg)!r}: pooled and per-source Z already set, skipping resolution.")
            continue

        class_names, n_classes = _task_class_names(task_cfg, classes_global, kind=kind)

        if pooled_z_is_concrete:
            z_per_class = [float(v) for v in task_cfg.get("z_per_class")]
        else:
            z_per_class = resolve_z_per_class(
                dataset_conf=dataset_conf,
                n_classes=n_classes,
                class_names=class_names,
            )

        z_source_names, z_per_source_class, z_per_source_class_valid = resolve_z_per_source_class(
            dataset_conf=dataset_conf,
            n_classes=n_classes,
            class_names=class_names,
        )

        _set_task_field(task_cfg, "z_per_class", z_per_class)
        _set_task_field(task_cfg, "z_source_names", z_source_names)
        _set_task_field(task_cfg, "z_per_source_class", z_per_source_class)
        _set_task_field(task_cfg, "z_per_source_class_valid", z_per_source_class_valid)

        logger.info(
            f"Task {_task_label(task_cfg)!r}: added pooled z_per_class plus per-source Z "
            f"({len(z_source_names)} sources x {n_classes} classes)."
        )

    return None
