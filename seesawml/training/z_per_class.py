"""Resolve exact MC-weight statistics and bake them onto the weight-head task configs.

`Z_k = E[W|K=k]` (signed per-class mean) standardizes the direct-mean head's target and
provides the `constant_wbar` label-shift baseline for both heads. `lambda_sk = median|W|`
is the MDN's asinh scale. Both are read from the per-source MC-weight pickles at
`$ANALYSIS_ML_RESULTS_DIR/mc_class_weights/{name}_{hash}.p` (written by
`seesawml weights --mc`), resolved before task construction, and written into the task
config, so a checkpoint reloads without the pickles.
"""

import math
import os
from typing import Any, NoReturn

from f9columnar.utils.helpers import load_pickle
from omegaconf import DictConfig, OmegaConf, open_dict

from seesawml.utils.helpers import get_hash_key
from seesawml.utils.logging import logger

_WEIGHT_HEAD_KINDS = {"mean_weight_regression", "mdn_weight_regression"}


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
            raise ValueError(
                f"z_per_class: class {labels[k]!r} (index {k}) has zero pooled count across all sources, so "
                f"Z_k = E[W|K=k] is undefined (0/0). Either this class is not in the training data, or the "
                f"MC-weights pickles are stale. If the class is genuinely empty, drop it; otherwise set "
                f"`standardize_by_z: false` on the mean_weight_regression task (regress W directly) and handle "
                f"that process separately."
            )

        z_k = pooled_sum_w[k] / n_k

        if not math.isfinite(z_k) or z_k <= 0.0:
            # Z_k = E[W|K=k] > 0 is the physicality requirement re-checked at task construction.
            raise ValueError(
                f"z_per_class: class {labels[k]!r} (index {k}) has a non-positive or non-finite pooled signed-weight "
                f"mean Z_k = sum_w/N = {pooled_sum_w[k]:.6g} / {n_k} = {z_k:.6g}, but Z_k = E[W|K=k] > 0 is required "
                f"by physicality (the W/Z_k standardization and the eps*Z_k inference floor need it). Set "
                f"`standardize_by_z: false` on the mean_weight_regression task to regress the raw signed weight W "
                f"directly, and handle that process separately."
            )

        z_per_class.append(z_k)

    cells = ", ".join(f"{labels[k]}: Z={z_per_class[k]:.6g} (N={pooled_counts[k]})" for k in range(n_classes))
    logger.info(f"z_per_class (pooled E[W|K=k] over {len(source_names)} sources): {cells}")

    return z_per_class


def resolve_z_per_source_class(
    dataset_conf: DictConfig | dict[str, Any],
    n_classes: int,
    class_names: list[str] | None = None,
) -> tuple[list[str], list[list[float]], list[list[bool]]]:
    """Resolve `Z_sk = E[W|source=s,K=k]` without pooling sources.

    Rows follow yaml-order unique source names, matching the `source_name_indices`
    convention. A source may omit classes: those cells get the neutral placeholder
    `1.0` and `False` in the validity mask. Observed cells must be finite and `> 0`.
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
                    "W/Z_s,k standardization requires every observed cell to have Z_s,k > 0."
                )
            z_row[k] = z_sk
            valid_row[k] = True

        z_rows.append(z_row)
        valid_rows.append(valid_row)
        cells = ", ".join(
            f"{labels[k]}: Z={z_row[k]:.6g}" if valid_row[k] else f"{labels[k]}: absent" for k in range(n_classes)
        )
        logger.info(f"z_per_source_class[{source_name!r}]: {cells}")

    if missing:
        _raise_missing_pickles("z_per_source_class", missing, hash_key)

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
        except Exception:
            return False
        value = container

    if not isinstance(value, (list, tuple)):
        return False

    try:
        for v in value:
            float(v)
    except Exception:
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
        except Exception:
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
        if value in _WEIGHT_HEAD_KINDS:
            return value
    return None


def _task_configs(model_conf: DictConfig) -> list[Any]:
    """Task config entries under `tasks:` (or the single `task:`), `[]` when absent."""
    if not hasattr(model_conf, "get"):
        return []

    tasks = model_conf.get("tasks", None)
    if tasks is None:
        single = model_conf.get("task", None)
        tasks = [single] if single is not None else []

    out: list[Any] = []
    for task_cfg in tasks:
        if hasattr(task_cfg, "get"):
            out.append(task_cfg)
    return out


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
    """Bake pooled and per-source `Z` onto every weight head that requests fresh statistics.

    The direct-mean head requests Z whenever `standardize_by_z` is true (the default);
    a fresh MDN requests it together with lambda via `lambda_from_weights: true`.
    Writes `z_per_class`, `z_source_names`, `z_per_source_class`, and
    `z_per_source_class_valid` onto the task config in place, before task construction.
    Idempotent: a task whose pooled and per-source Z are already concrete is left
    untouched, so reloading a checkpoint needs no pickles.
    """
    classes_global = _global_classes(model_conf) if hasattr(model_conf, "get") else None

    for task_cfg in _task_configs(model_conf):
        kind = _weight_head_kind(task_cfg)
        if kind is None:
            continue

        if kind == "mean_weight_regression" and not bool(task_cfg.get("standardize_by_z", True)):
            # raw-W regression consumes no Z during training; composition can still be
            # given an explicit `z_per_class` when needed
            logger.info(f"Task {_task_label(task_cfg)!r}: standardize_by_z is disabled, skipping Z resolution.")
            continue

        if kind == "mdn_weight_regression":
            lambda_spec = task_cfg.get("lambda_from_weights", None)
            if lambda_spec is not True:  # bool True, not the "resolved" sentinel
                # Never turn loading a self-contained checkpoint into host-file I/O.
                # Old resolved MDNs did not carry Z; they remain valid except for the
                # explicit constant_wbar ablation.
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


def add_weight_lambdas(model_conf: DictConfig, dataset_conf: DictConfig) -> None:
    """Resolve MDN `lambda_from_weights: true` into lambda rows and mean seeds.

    Writes `lambda_per_source_class` (`median|W|` per source and class, no validity
    mask: every source must populate every class) and `head_mu_init`, then replaces
    the request with the self-contained `"resolved"` sentinel.
    """
    classes_global = _global_classes(model_conf) if hasattr(model_conf, "get") else None

    for task_cfg in _task_configs(model_conf):
        if _weight_head_kind(task_cfg) != "mdn_weight_regression":
            continue

        spec = task_cfg.get("lambda_from_weights", None)
        if spec is None:
            continue
        if spec == "resolved":
            if not _is_concrete_z_matrix(task_cfg.get("lambda_per_source_class", None)):
                raise ValueError(
                    "MDN task has `lambda_from_weights: resolved` but no concrete `lambda_per_source_class` table."
                )
            continue
        if spec is not True:
            raise ValueError(f"lambda_from_weights must be true, 'resolved', or absent, got {spec!r}.")

        class_names, n_classes = _task_class_names(task_cfg, classes_global, kind="lambda_from_weights")
        labels = _class_labels(class_names, n_classes)

        source_names = _unique_source_names(dataset_conf, owner="lambda_from_weights")
        hash_key = get_hash_key(dataset_conf, to_hash=True)

        lam: list[list[float]] = []
        pooled_sum_w = [0.0] * n_classes
        pooled_counts = [0] * n_classes
        pooled_median_w = [0.0] * n_classes

        for source_name in source_names:
            path = _mc_blob_path(source_name, hash_key)
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"lambda_from_weights: MC-weights pickle missing for source {source_name!r} at {path}. "
                    "Run `seesawml weights --mc` to produce it."
                )

            blob = load_pickle(path)
            if not isinstance(blob, dict):
                raise ValueError(f"MC-weights pickle {path} must contain a mapping.")
            median_abs_w = blob.get("median_abs_w")
            sum_w = blob.get("sum_w")
            counts = blob.get("counts")
            if not median_abs_w:
                raise ValueError(
                    f"MC-weights pickle {path} has no `median_abs_w` -- it predates the lambda scheme. "
                    "Re-run `seesawml weights --mc` to regenerate it."
                )
            if sum_w is None or counts is None:
                raise ValueError(f"MC-weights pickle {path} missing sum_w or counts keys.")

            row: list[float] = []
            for k in range(n_classes):
                # an absent (source, class) cell must fail with "no events", not with a
                # misleading complaint about the zero default median
                n_k = int(counts.get(k, 0))
                if n_k <= 0:
                    raise ValueError(
                        f"lambda_from_weights: class {labels[k]!r} in source {source_name!r} "
                        "has no events, so its asinh scale is undefined. Unlike the per-source Z table, "
                        "the MDN's lambda table has no validity mask: every source must populate every class."
                    )
                med = float(median_abs_w.get(k, 0.0))
                if not math.isfinite(med) or med <= 0.0:
                    raise ValueError(
                        f"lambda_from_weights: median|w| for class {labels[k]!r} in source "
                        f"{source_name!r} must be finite and positive, got {med}."
                    )

                row.append(med)
                pooled_sum_w[k] += float(sum_w.get(k, 0.0))
                pooled_counts[k] += n_k
                pooled_median_w[k] += med * n_k
            lam.append(row)

        mu_init: list[float] = []
        for k in range(n_classes):
            n_k = pooled_counts[k]
            if n_k <= 0:  # pragma: no cover - every source/class was checked above
                raise RuntimeError(f"lambda_from_weights: class {labels[k]!r} has no pooled counts.")
            mean_k = pooled_sum_w[k] / n_k
            lambda_k = pooled_median_w[k] / n_k
            if not math.isfinite(mean_k):
                raise ValueError(f"lambda_from_weights: class {labels[k]!r} has non-finite pooled mean.")
            mu_init.append(math.asinh(mean_k / lambda_k))

        _set_task_field(task_cfg, "lambda_per_source_class", lam)
        _set_task_field(task_cfg, "head_mu_init", mu_init)
        _set_task_field(task_cfg, "lambda_from_weights", "resolved")

        flat = [value for row in lam for value in row]
        logger.info(
            f"Task {task_cfg.get('task_name', 'mdn_weight_regression')!r}: resolved lambda and head_mu_init for "
            f"{source_names} (lambda range [{min(flat):.4g}, {max(flat):.4g}])."
        )

    return None


def add_weight_head_statistics(model_conf: DictConfig, dataset_conf: DictConfig) -> None:
    """Run the immutable-statistics pre-pass for both weight-head families."""
    # Z must run first: a fresh MDN is identified by `lambda_from_weights: true`,
    # which the lambda resolver replaces with the "resolved" sentinel.
    add_z_per_class(model_conf, dataset_conf)
    add_weight_lambdas(model_conf, dataset_conf)
