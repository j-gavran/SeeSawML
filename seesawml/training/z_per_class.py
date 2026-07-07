"""Resolve the per-class signed-weight normalization Z_k and bake it onto the weight task.

``Z_k = E[W | K=k]`` is the per-class signed MC-weight mean, computed by exact arithmetic (not
ML). It is used by ``MeanWeightRegressionTask`` for target standardization (``W / Z_k``) and by
the composition floor (``eps * Z_k``). Z_k is pooled across sources as
``sum_s sum_w_s[k] / sum_s counts_s[k]`` -- sum the numerators and denominators separately and
divide once, which is NOT the mean of per-source means (they differ when class counts vary by
source). For multi-domain training the source-conditioned matrix ``Z_{s,k} = E[W | S=s, K=k]`` is
also resolved (used event-by-event; incomplete-source cells are masked).

Reads the per-source MC-weight pickles at ``$ANALYSIS_ML_RESULTS_DIR/mc_class_weights/{name}_{hash}.p``
(same convention as ``seesawml.training.mc_weights``). See ``docs/evaluation/weight_correction.md``.
"""

import logging
import math
import os
from typing import Any

from f9columnar.utils.helpers import load_pickle
from omegaconf import DictConfig, OmegaConf, open_dict

from seesawml.utils.helpers import get_hash_key


def _sources(dataset_conf: DictConfig | dict[str, Any]) -> list[tuple[int, str]]:
    """`(source_id, source_name)` pairs for every active source in `dataset_conf.sources`."""
    sources = dataset_conf.get("sources", None) or []
    out: list[tuple[int, str]] = []
    for src in sources:
        sid = src.get("id") if hasattr(src, "get") else src["id"]
        name = src.get("name") if hasattr(src, "get") else src["name"]
        if name is None or sid is None:
            continue
        out.append((int(sid), str(name)))
    return out


def _per_source_sumw_counts(
    source_name: str,
    hash_key: str,
) -> tuple[dict[int, float], dict[int, int]] | None:
    """Read per-class signed `sum_w` and `counts` from the source's MC-weights pickle.

    The pickle is written by `seesawml.preprocessing.weights.calculate_mc_weights`
    at `$ANALYSIS_ML_RESULTS_DIR/mc_class_weights/{name}_{hash}.p`. The two keys
    read here are:

    * ``sum_w``  -- `dict[int label, float]`, the per-class **signed** weight sum
      `sum_i W_i` (negative MC weights kept; *not* `sum_abs_w`).
    * ``counts`` -- `dict[int label, int]`, the per-class event count `N`.

    Both are keyed by the integer class label. A class absent from a source's
    dicts simply means that source observed no events of that class -- it
    contributes 0 to both pooled sums, so callers must `.get(k, 0)` rather than
    require every class in every source.

    Returns `None` when the pickle is missing or malformed (no `sum_w`/`counts`),
    so the caller can collect the offending source names into one error.
    """
    path = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "mc_class_weights", f"{source_name}_{hash_key}.p")
    if not os.path.exists(path):
        return None

    blob = load_pickle(path)
    if not isinstance(blob, dict):
        return None

    sum_w = blob.get("sum_w")
    counts = blob.get("counts")
    if sum_w is None or counts is None:
        return None

    sum_w_out = {int(k): float(v) for k, v in sum_w.items()}
    counts_out = {int(k): int(v) for k, v in counts.items()}
    return sum_w_out, counts_out


def resolve_z_per_class(
    dataset_conf: DictConfig | dict[str, Any],
    n_classes: int,
    class_names: list[str] | None = None,
) -> list[float]:
    r"""Pool the per-class signed-weight mean `Z_k = E[W|K=k]` across all sources.

    For each class `k in [0, n_classes)`:

    .. math::

        Z_k \;=\; \frac{\sum_{\text{sources } s}\ \mathtt{sum\_w}_s[k]}
                        {\sum_{\text{sources } s}\ \mathtt{counts}_s[k]}.

    The numerators (`sum_w`, signed) and denominators (`counts`) are summed
    **separately over sources** and divided **once** -- a single pooled
    conditional mean, *not* the average of per-source means. Sources are
    deduplicated by yaml-order unique name (one MC-weights pickle per name),
    matching :func:`seesawml.training.mc_weights.resolve_mc_normalization` and
    :func:`seesawml.training.class_weights.resolve_class_weights`.

    .. note::
       When the preprocessing ``weights`` command is run with
       ``--merge-source-ids``, every source name sharing a ``source_id`` is
       written the *same pooled* `sum_w`/`counts` blob. This resolver -- exactly
       like its ``mc_weights`` / ``class_weights`` / ``source_weights`` siblings
       -- pools by unique source *name* and so would double-count such grouped
       names. That is a pre-existing, shared assumption of the per-source-name
       resolvers, not introduced here; `--merge-source-ids` is an opt-in
       preprocessing path that is not combined with these per-name pickles.

    Parameters
    ----------
    dataset_conf : DictConfig | dict
        Multi-source dataset config (with a `sources:` list). Used for the source
        names and the `get_hash_key(...)` pickle hash.
    n_classes : int
        Number of classes `K` (`>= 2`). The returned list has this length.
    class_names : list[str] | None
        Optional ordered class-name list for human-readable logging only.

    Returns
    -------
    list[float]
        Length-`n_classes` list of `Z_k`, every entry finite and `> 0`.

    Raises
    ------
    FileNotFoundError
        If any source's MC-weights pickle is missing or malformed.
    ValueError
        If any class has zero pooled count, or a non-finite or non-positive
        pooled mean (`Z_k <= 0`). The message names the offending class and
        points at the `standardize_by_z: false` escape hatch (regress `W`
        directly and handle that process separately), matching the physicality
        assumption `Z_k = E[W|K=k] > 0` enforced by
        `seesawml.calibration.weight_composition._validate_z`.
    """
    if n_classes < 2:
        # The composition is a K-way softmax with K >= 2 (mirrors weight_composition).
        raise ValueError(f"resolve_z_per_class: n_classes must be >= 2 (K-way softmax), got {n_classes}.")

    sources = _sources(dataset_conf)
    if not sources:
        raise RuntimeError("z_per_class: no sources declared in dataset_conf.sources.")

    # yaml-order unique source names: one MC-weights pickle per name. Matches the
    # de-duplication in resolve_mc_normalization / resolve_class_weights so the
    # pooling reads each per-source pickle exactly once.
    source_names: list[str] = []
    seen_names: set[str] = set()
    for _, name in sources:
        if name not in seen_names:
            seen_names.add(name)
            source_names.append(name)

    hash_key = get_hash_key(dataset_conf, to_hash=True)

    # Pooled accumulators: sum_w (signed numerator) and counts (denominator) per class.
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
                # Out-of-range labels (e.g. a `data` sentinel) are not composition
                # classes; ignore them rather than corrupt the pooled sums.
                continue
            pooled_counts[label] += int(c)
            pooled_sum_w[label] += float(sum_w.get(label, 0.0))

    if missing:
        cw_dir = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "mc_class_weights")
        raise FileNotFoundError(
            f"z_per_class: MC-weights pickles missing or malformed (no `sum_w`/`counts`) for sources {missing} "
            f"at {cw_dir}/<source>_{hash_key}.p. Run `seesawml weights --mc` to produce them."
        )

    labels = class_names if class_names and len(class_names) == n_classes else [str(c) for c in range(n_classes)]

    z_per_class: list[float] = []
    for k in range(n_classes):
        n_k = pooled_counts[k]
        if n_k <= 0:
            # No events of this class anywhere -> the conditional mean E[W|K=k] is
            # undefined (0/0). Cannot standardize or floor by it.
            raise ValueError(
                f"z_per_class: class {labels[k]!r} (index {k}) has zero pooled count across all sources, so "
                f"Z_k = E[W|K=k] is undefined (0/0). Either this class is not in the training data, or the "
                f"MC-weights pickles are stale. If the class is genuinely empty, drop it; otherwise set "
                f"`standardize_by_z: false` on the mean_weight_regression task (regress W directly) and handle "
                f"that process separately."
            )

        z_k = pooled_sum_w[k] / n_k

        if not math.isfinite(z_k) or z_k <= 0.0:
            # Z_k = E[W|K=k] > 0 is the physicality requirement (derivation; mirrors
            # weight_composition._validate_z). A non-positive / non-finite pooled mean
            # makes the W/Z_k standardization and the eps*Z_k floor ill-defined.
            raise ValueError(
                f"z_per_class: class {labels[k]!r} (index {k}) has a non-positive or non-finite pooled signed-weight "
                f"mean Z_k = sum_w/N = {pooled_sum_w[k]:.6g} / {n_k} = {z_k:.6g}, but Z_k = E[W|K=k] > 0 is required "
                f"by physicality (the W/Z_k standardization and the eps*Z_k inference floor need it). Set "
                f"`standardize_by_z: false` on the mean_weight_regression task to regress the raw signed weight W "
                f"directly, and handle that process separately."
            )

        z_per_class.append(z_k)

    cells = ", ".join(f"{labels[k]}: Z={z_per_class[k]:.6g} (N={pooled_counts[k]})" for k in range(n_classes))
    logging.info(f"z_per_class (pooled E[W|K=k] over {len(source_names)} sources): {cells}")

    return z_per_class


def resolve_z_per_source_class(
    dataset_conf: DictConfig | dict[str, Any],
    n_classes: int,
    class_names: list[str] | None = None,
) -> tuple[list[str], list[list[float]], list[list[bool]]]:
    r"""Resolve ``Z_{s,k}=E[W|source=s,K=k]`` without pooling sources.

    Rows follow yaml-order unique source names, exactly matching the
    ``source_name_indices`` convention used by the backbone and task losses.
    A source is allowed to omit classes (systematic augmentation sources often
    do): those cells receive a neutral numeric placeholder ``1.0`` and are
    marked ``False`` in the returned validity mask.  Observed cells must have a
    finite, strictly-positive signed mean.

    The mask is part of the contract: training may use an incomplete source
    because no event can select an absent cell, while inference must reject a
    source whose full K-way composition would touch invalid cells.
    """
    if n_classes < 2:
        raise ValueError(f"resolve_z_per_source_class: n_classes must be >= 2, got {n_classes}.")

    sources = _sources(dataset_conf)
    if not sources:
        raise RuntimeError("z_per_source_class: no sources declared in dataset_conf.sources.")

    source_names: list[str] = []
    seen_names: set[str] = set()
    for _, name in sources:
        if name not in seen_names:
            seen_names.add(name)
            source_names.append(name)

    hash_key = get_hash_key(dataset_conf, to_hash=True)
    labels = class_names if class_names and len(class_names) == n_classes else [str(c) for c in range(n_classes)]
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
        logging.info(f"z_per_source_class[{source_name!r}]: {cells}")

    if missing:
        cw_dir = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "mc_class_weights")
        raise FileNotFoundError(
            "z_per_source_class: MC-weights pickles missing or malformed (no `sum_w`/`counts`) for sources "
            f"{missing} at {cw_dir}/<source>_{hash_key}.p. Run `seesawml weights --mc`."
        )

    return source_names, z_rows, valid_rows


def _is_concrete_z_list(value: Any) -> bool:
    """True if `value` is an already-resolved length-checked numeric list/ListConfig.

    Used for idempotency: a `z_per_class` that is already a concrete list (written
    by a previous pre-pass invocation, or pinned by the user) is left untouched.
    A `None` / missing field is *not* concrete and triggers resolution.
    """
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
    """True for a non-empty rectangular numeric ``[source][class]`` matrix."""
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
        except TypeError, ValueError:
            return False
    return True


def _set_task_field(task_cfg: Any, key: str, value: Any) -> None:
    """Write `task_cfg[key] = value`, honoring OmegaConf's open_dict where needed.

    Same helper shape as `seesawml.training.mc_weights._set_task_field`.
    """
    if OmegaConf.is_config(task_cfg):
        with open_dict(task_cfg):
            task_cfg[key] = value
        return None

    task_cfg[key] = value
    return None


def _is_weight_regression_task(task_cfg: Any) -> bool:
    """True if a task config block selects the `mean_weight_regression` task.

    The task type is routed by `kind` (then `name`) in
    `seesawml.models.tasks.base.TasksBuilder.build`; the contract also allows the
    per-instance `task_name`. We check all three so a `mean_weight_regression`
    task is matched however it was keyed (mirrors `weight_composition._find_task_cfg`,
    which also matches on any of the three).
    """
    for field in ("kind", "name", "task_name"):
        if str(task_cfg.get(field, "") or "") == "mean_weight_regression":
            return True
    return False


def add_z_per_class(model_conf: DictConfig, dataset_conf: DictConfig) -> None:
    r"""Bake the pooled per-class `Z_k` onto every `mean_weight_regression` task.

    Walks `model_conf.tasks` (or `model_conf.task`); for each task that selects the
    `mean_weight_regression` task (by `kind` / `name` / `task_name`), resolves the
    class count `K`, pools `Z_k = sum_w/N` per class across sources via
    :func:`resolve_z_per_class`, and writes the length-`K` `list[float]` onto the
    task config field `z_per_class` (the field
    :meth:`seesawml.models.tasks.weight_regression.MeanWeightRegressionTask.from_config`
    reads, and that :func:`seesawml.calibration.weight_composition.resolve_z_per_class_from_blob`
    later recovers from the checkpoint). `model_conf` is mutated in place.

    Idempotent: a task whose `z_per_class` is already a concrete numeric list
    (written by a previous call, or pinned by the user) is left untouched. Tasks
    that are not `mean_weight_regression` are skipped.

    Tasks with ``standardize_by_z: false`` are also skipped. They regress the raw
    signed weight ``W`` and therefore do not consume either pooled or per-source
    Z values during training. This keeps raw-weight training independent of the
    optional MC-weight preprocessing artifacts; inference-time composition can
    still be given ``z_per_class`` explicitly when needed.

    Must run **before** task construction: with `standardize_by_z=True` (the
    default) `MeanWeightRegressionTask.__init__` requires `z_per_class` to form the
    `W / Z_k` target, so this pre-pass supplies it (exactly as `add_class_weights`
    / `add_mc_weight_normalization` resolve their fields before the tasks/heads are
    built).

    The class count `K` is resolved the same way the task's `from_config` does:
    the task's own `classes` (name list) -> `len(classes)`, else the task's
    `n_classes`, else the global `model_conf.classes`. This keeps the `Z_k` length
    in lock-step with the head width.

    YAML configuration
    ------------------

    ```yaml
    tasks:
      - kind: mean_weight_regression
        task_name: wreg
        classes: [proc0, proc1, proc2]   # or n_classes: 3
        standardize_by_z: true           # target = W / Z_k (needs z_per_class)
        # z_per_class: [...]             # WRITTEN HERE by the pre-pass
    ```

    Required artifacts
    ------------------
    Run `seesawml weights --mc` first so each source's MC-weights pickle exists at
    `$ANALYSIS_ML_RESULTS_DIR/mc_class_weights/{source}_{hash}.p` with populated
    `sum_w` and `counts`.
    """
    if not hasattr(model_conf, "get"):
        return None

    tasks = model_conf.get("tasks", None)
    if tasks is None:
        single = model_conf.get("task", None)
        tasks = [single] if single is not None else None

    if tasks is None:
        return None

    classes_global = model_conf.get("classes", None)
    if OmegaConf.is_config(classes_global):
        classes_global = list(OmegaConf.to_container(classes_global, resolve=True))  # type: ignore[arg-type]

    for task_cfg in tasks:
        if not hasattr(task_cfg, "get"):
            continue

        if not _is_weight_regression_task(task_cfg):
            continue

        if not bool(task_cfg.get("standardize_by_z", True)):
            logging.info(
                f"Task {task_cfg.get('task_name', None) or task_cfg.get('name', '?')!r}: "
                "standardize_by_z is disabled, skipping Z resolution."
            )
            continue

        pooled_z_is_concrete = _is_concrete_z_list(task_cfg.get("z_per_class", None))
        source_z_is_concrete = _is_concrete_z_matrix(task_cfg.get("z_per_source_class", None))

        # Fully resolved/pinned source-aware configuration is idempotent. A legacy
        # pinned pooled vector alone does not suppress resolving the new source rows.
        if pooled_z_is_concrete and source_z_is_concrete:
            logging.info(
                f"Task {task_cfg.get('task_name', None) or task_cfg.get('name', '?')!r}: "
                "pooled and per-source Z already set, skipping resolution."
            )
            continue

        # Resolve n_classes exactly as MeanWeightRegressionTask.from_config does:
        # the task's `classes` (name list) -> len, else the task's `n_classes`,
        # else the global classes list.
        task_classes = task_cfg.get("classes", None) or classes_global
        if OmegaConf.is_config(task_classes):
            task_classes = list(OmegaConf.to_container(task_classes, resolve=True))  # type: ignore[arg-type]

        class_names: list[str] | None
        if task_classes:
            class_names = [str(c) for c in task_classes]
            n_classes = len(class_names)
        elif task_cfg.get("n_classes", None) is not None:
            class_names = None
            n_classes = int(task_cfg.get("n_classes"))
        else:
            raise ValueError(
                f"Task {task_cfg.get('task_name', None) or task_cfg.get('name', '?')!r}: "
                "mean_weight_regression requires `classes` or `n_classes` (on the task or globally on "
                "model_conf.classes) to resolve z_per_class."
            )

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

        logging.info(
            f"Task {task_cfg.get('task_name', None) or task_cfg.get('name', '?')!r}: "
            f"added pooled z_per_class plus per-source Z ({len(z_source_names)} sources x {n_classes} classes)."
        )

    return None
