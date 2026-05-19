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
        if hasattr(src, "get"):
            sid = src.get("id")
            name = src.get("name")
        else:
            sid = src.get("id")
            name = src.get("name")
        if name is None or sid is None:
            continue
        out.append((int(sid), str(name)))
    return out


def _per_source_normalization(source_name: str, hash_key: str) -> dict[int, dict[str, float]] | None:
    """Read per-class `{clip, mean_clipped}` from the source's MC-weights pickle."""
    path = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "mc_class_weights", f"{source_name}_{hash_key}.p")
    if not os.path.exists(path):
        return None

    blob = load_pickle(path)
    if not isinstance(blob, dict):
        return None

    norm = blob.get("normalization")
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


def resolve_mc_normalization(
    dataset_conf: DictConfig | dict[str, Any],
    n_classes: int,
) -> tuple[list[list[float]], list[list[float]]]:
    """Build `[n_sources, n_classes]` clip + mean_clipped tables from per-source MC pickles.

    Missing (source, class) cells fall back to `clip=+inf` and `mean=1.0` so the
    runtime normalization is a no-op for that cell rather than producing zeros.
    """
    sources = _sources(dataset_conf)
    if not sources:
        raise RuntimeError("mc_weight_normalization=auto: no sources declared in dataset_conf.sources.")

    hash_key = get_hash_key(dataset_conf, to_hash=True)

    n_sources = max(sid for sid, _ in sources) + 1
    clip = [[math.inf] * n_classes for _ in range(n_sources)]
    mean_clipped = [[1.0] * n_classes for _ in range(n_sources)]

    pooled_clip: dict[tuple[int, int], float] = {}
    pooled_mean_num: dict[tuple[int, int], float] = {}  # sum of mean_clipped weighted by 1 per name
    pooled_mean_den: dict[tuple[int, int], int] = {}

    missing: list[str] = []
    for sid, name in sources:
        stats = _per_source_normalization(name, hash_key)
        if stats is None:
            missing.append(name)
            continue
        for label, vals in stats.items():
            if not (0 <= label < n_classes):
                continue
            key = (sid, int(label))
            v_clip = float(vals["clip"])
            v_mean = float(vals["mean_clipped"])
            pooled_clip[key] = max(pooled_clip.get(key, -math.inf), v_clip)
            pooled_mean_num[key] = pooled_mean_num.get(key, 0.0) + v_mean
            pooled_mean_den[key] = pooled_mean_den.get(key, 0) + 1

    if missing:
        cw_dir = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "mc_class_weights")
        raise FileNotFoundError(
            f"mc_weight_normalization=auto: MC-weights pickles missing or have no `normalization` key for sources "
            f"{missing} at {cw_dir}/<source>_{hash_key}.p."
        )

    for (sid, label), v in pooled_clip.items():
        clip[sid][label] = v
        mean_clipped[sid][label] = pooled_mean_num[(sid, label)] / max(pooled_mean_den[(sid, label)], 1)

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
    `[n_sources, n_classes]` `clip` + `mean_clipped` tables from the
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

        if not bool(task_cfg.get("mc_weight_normalization", False)):
            continue

        if not bool(task_cfg.get("use_mc_weights", False)):
            logging.warning(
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

        clip, mean_clipped = resolve_mc_normalization(
            dataset_conf=dataset_conf,
            n_classes=len(task_classes),
        )

        _set_task_field(task_cfg, "mc_norm_clip", clip)
        _set_task_field(task_cfg, "mc_norm_mean", mean_clipped)

        _set_task_field(task_cfg, "mc_weight_normalization", False)

        logging.info(
            f"Task {task_cfg.get('name', '?')!r}: added mc_norm_clip / mc_norm_mean "
            f"({len(clip)} sources x {len(task_classes)} classes)"
        )

    return None
