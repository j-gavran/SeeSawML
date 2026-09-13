import math
import os
from typing import Any

from f9columnar.utils.helpers import load_pickle
from omegaconf import DictConfig, OmegaConf, open_dict

from seesawml.utils.helpers import get_hash_key
from seesawml.utils.logging import logger


def _get_source_names(dataset_conf: DictConfig | dict[str, Any]) -> list[str]:
    sources = dataset_conf.get("sources", None) or []

    names: list[str] = []
    for src in sources:
        sid = src.get("id")
        name = src.get("name")

        if sid is None or name is None:
            continue

        names.append(str(name))

    if not names:
        raise RuntimeError("No sources declared in dataset_conf.sources.")

    seen: set[str] = set()
    unique: list[str] = []
    for name in names:
        if name not in seen:
            seen.add(name)
            unique.append(name)

    return unique


def _extract_source_weight_yields(dataset_conf: DictConfig | dict[str, Any]) -> dict[str, dict[str, float]] | None:
    if not dataset_conf.get("sources", None):
        return None

    source_names = _get_source_names(dataset_conf)
    hash_key = get_hash_key(dataset_conf, to_hash=True)

    weight_yields: dict[str, dict[str, float]] = {}

    for name in source_names:
        path = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "mc_class_weights", f"{name}_{hash_key}.p")
        if not os.path.exists(path):
            return None

        blob = load_pickle(path)
        sum_w, inverse_labels = blob.get("sum_w", None), blob.get("inverse_labels", None)

        if sum_w is None or inverse_labels is None:
            raise ValueError(f"MC-weights pickle {path} missing sum_w or inverse_labels keys!")

        weight_yields[name] = {}

        for inverse_label, label in inverse_labels.items():
            weight_yields[name][str(label)] = float(sum_w.get(inverse_label, 0.0))

    return weight_yields


def _extract_source_normalization(source_name: str, hash_key: str) -> dict[int, dict[str, float]] | None:
    """Read per-class `{clip, mean_clipped}` from the source's MC-weights pickle."""
    path = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "mc_class_weights", f"{source_name}_{hash_key}.p")
    if not os.path.exists(path):
        return None

    blob = load_pickle(path)

    norm = blob.get("normalization", None)
    if not norm:
        return None

    out: dict[int, dict[str, float]] = {}
    for label, stats in norm.items():
        if not isinstance(stats, dict):
            continue

        clip = stats.get("clip")
        mean_clipped = stats.get("mean_clipped")

        if clip is None or mean_clipped is None:
            continue

        out[int(label)] = {"clip": float(clip), "mean_clipped": float(mean_clipped)}

    return out


def _resolve_mc_normalization(
    dataset_conf: DictConfig | dict[str, Any],
    n_classes: int,
    class_names: list[str] | None = None,
) -> tuple[list[list[float]], list[list[float]]]:
    """Build `[n_source_names, n_classes]` clip + mean_clipped tables from per-source MC pickles.

    Missing (source, class) cells fall back to `clip=+inf` and `mean=1.0` so the
    runtime normalization is a no-op for that cell rather than producing zeros.
    """
    source_names = _get_source_names(dataset_conf)
    hash_key = get_hash_key(dataset_conf, to_hash=True)

    n_source_names = len(source_names)
    clip = [[math.inf] * n_classes for _ in range(n_source_names)]
    mean_clipped = [[1.0] * n_classes for _ in range(n_source_names)]

    missing: list[str] = []
    for idx, name in enumerate(source_names):
        stats = _extract_source_normalization(name, hash_key)
        if stats is None:
            missing.append(name)
            continue

        for label, vals in stats.items():
            if not (0 <= label < n_classes):
                continue
            clip[idx][int(label)] = float(vals["clip"])
            mean_clipped[idx][int(label)] = float(vals["mean_clipped"])

    if missing:
        cw_dir = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "mc_class_weights")
        raise FileNotFoundError(
            f"mc_weight_normalization=auto: MC-weights pickles missing or have no `normalization` key for sources "
            f"{missing} at {cw_dir}/<source>_{hash_key}.p."
        )

    labels = class_names if class_names and len(class_names) == n_classes else [str(c) for c in range(n_classes)]
    for idx, name in enumerate(source_names):
        cells = ", ".join(
            f"{labels[c]}: clip={clip[idx][c]:.4g} mean={mean_clipped[idx][c]:.4g}" for c in range(n_classes)
        )
        logger.info(f"MC weight normalization {name!r}: {cells}")

    return clip, mean_clipped


def _set_task_field(task_cfg: Any, key: str, value: Any) -> None:
    """Write `task_cfg[key] = value`, honoring OmegaConf's open_dict where needed."""
    if OmegaConf.is_config(task_cfg):
        with open_dict(task_cfg):
            task_cfg[key] = value
        return None

    task_cfg[key] = value
    return None


def add_mc_weight_normalization(model_conf: DictConfig, dataset_conf: DictConfig) -> None:
    """Resolve every `mc_weight_normalization: true` entry on a classification task.

    Walks `model_conf.tasks` (or `model_conf.task`), for each task with
    `use_mc_weights: true` and `mc_weight_normalization: true`, computes
    `[n_source_names, n_classes]` `clip` + `mean_clipped` tables from the
    per-source MC pickles and writes them onto the task as `mc_norm_clip` /
    `mc_norm_mean`. After resolution the flag is flipped to `false`.
    `model_conf` is mutated in place.

    YAML configuration
    ------------------

    ```yaml
    tasks:
      - name: classification
        use_mc_weights: true            # required for normalization to apply
        mc_weight_normalization: true   # opt in (default: false)
    ```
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

        if task_cfg.get("name") == "classification" and task_cfg.get("per_source_mc_weight_yields", None) is None:
            weight_yields = _extract_source_weight_yields(dataset_conf)
            if weight_yields is not None:
                _set_task_field(task_cfg, "per_source_mc_weight_yields", weight_yields)
                logger.info(
                    f"Task {task_cfg.get('name', '?')!r}: extracted MC event yields for sources "
                    f"{list(weight_yields.keys())}."
                )

        if not bool(task_cfg.get("mc_weight_normalization", False)):
            continue

        if not bool(task_cfg.get("use_mc_weights", False)):
            logger.warning(
                f"Task {task_cfg.get('name', '?')!r}: mc_weight_normalization=true but "
                f"use_mc_weights=false, skipping (set use_mc_weights=true to apply normalization)."
            )
            continue

        task_classes = task_cfg.get("classes", None) or classes_global
        if not task_classes:
            raise RuntimeError(
                f"mc_weight_normalization on task {task_cfg.get('name', '?')!r} requires a classes list "
                "(set on the task or globally on model_conf.classes)."
            )
        if OmegaConf.is_config(task_classes):
            task_classes = list(OmegaConf.to_container(task_classes, resolve=True))  # type: ignore[arg-type]

        clip, mean_clipped = _resolve_mc_normalization(
            dataset_conf=dataset_conf,
            n_classes=len(task_classes),
            class_names=task_classes,
        )

        _set_task_field(task_cfg, "mc_norm_clip", clip)
        _set_task_field(task_cfg, "mc_norm_mean", mean_clipped)

        _set_task_field(task_cfg, "mc_weight_normalization", False)

        logger.info(
            f"Task {task_cfg.get('name', '?')!r}: added mc_norm_clip / mc_norm_mean "
            f"({len(clip)} source names x {len(task_classes)} classes)"
        )

    return None
