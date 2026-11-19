import os
from typing import Any

import numpy as np
from f9columnar.utils.helpers import load_pickle
from omegaconf import DictConfig, OmegaConf, open_dict

from seesawml.training.z_per_class import _class_labels, _global_classes, _task_class_names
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


def _extract_weight_statistics(
    dataset_conf: DictConfig | dict[str, Any], n_classes: int, standardize_by_z: bool
) -> tuple[list[list[float]], int]:
    """Return the quantiles of the target of all sources for each class, and the number of quantiles of one source.

    The target is `W / Z_sk` with `standardize_by_z`, else `W`.
    """
    source_names = _get_source_names(dataset_conf)
    hash_key = get_hash_key(dataset_conf, to_hash=True)

    quantiles: list[list[float]] = [[] for _ in range(n_classes)]
    n_quantiles = 0

    for name in source_names:
        path = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "mc_class_weights", f"{name}_{hash_key}.p")
        if not os.path.exists(path):
            raise FileNotFoundError(f"MC-weights pickle {path} not found, run `seesawml weights --mc`.")

        blob = load_pickle(path)
        w_quantiles, sum_w, counts = blob.get("w_quantiles", None), blob.get("sum_w", None), blob.get("counts", None)

        if w_quantiles is None or sum_w is None or counts is None:
            raise ValueError(f"MC-weights pickle {path} missing w_quantiles, sum_w or counts keys!")

        for label, w_values in w_quantiles.items():
            # labels outside the classes, for example a data sentinel, are not weight head classes
            if not 0 <= label < n_classes:
                continue

            # the target is W / Z_sk, with Z_sk the mean weight of the class in the source
            z = 1.0
            if standardize_by_z:
                z = float(sum_w[label]) / int(counts[label])

            for value in w_values:
                quantiles[label].append(float(value) / z)

            n_quantiles = len(w_values)

    return quantiles, n_quantiles


def _set_task_field(task_cfg: Any, key: str, value: Any) -> None:
    """Write `task_cfg[key] = value`, honoring OmegaConf's open_dict where needed."""
    if OmegaConf.is_config(task_cfg):
        with open_dict(task_cfg):
            task_cfg[key] = value
        return None

    task_cfg[key] = value
    return None


def add_mc_weight_yields(model_conf: DictConfig, dataset_conf: DictConfig) -> None:
    """Write the per-source MC yields onto every classification task, as `per_source_mc_weight_yields`.

    The yields are the per-class sums of `w` in the pickles of `seesawml weights --mc`. Without the pickles the
    tasks stay as they are. `model_conf` is mutated in place.
    """
    if not hasattr(model_conf, "get"):
        return None

    tasks = model_conf.get("tasks", None)
    if tasks is None:
        return None

    for task_cfg in tasks:
        if task_cfg.get("name") == "classification" and task_cfg.get("per_source_mc_weight_yields", None) is None:
            weight_yields = _extract_source_weight_yields(dataset_conf)
            if weight_yields is not None:
                _set_task_field(task_cfg, "per_source_mc_weight_yields", weight_yields)
                logger.info(
                    f"Task {task_cfg.get('name', '?')!r}: extracted MC event yields for sources "
                    f"{list(weight_yields.keys())}."
                )

    return None


def add_weight_bins(model_conf: DictConfig, dataset_conf: DictConfig) -> None:
    """Write the bins of each class onto every mean weight head with `binned_mean`, as `w_bins`.

    The bins are the quantiles of the target, `W / Z_sk` with `standardize_by_z` (the default), else `W`. Each source
    stores the quantiles of `w` of each class, and the bins of a class are the quantiles of those of all sources. So
    each bin holds about the same number of events. With `w_bin_spacing: equidistant` the bins are evenly spaced
    from the smallest to the largest target of the class.

    A task that already has `w_bins`, as in the saved config of a checkpoint, keeps them, so a checkpoint loads
    without the pickles.
    """
    if not hasattr(model_conf, "get"):
        return None

    tasks = model_conf.get("tasks", None)
    if tasks is None:
        return None

    classes_global = _global_classes(model_conf)

    for task_cfg in tasks:
        kind = task_cfg.get("kind", None) or task_cfg.get("name", None)
        if kind != "mean_weight_regression" or not task_cfg.get("binned_mean", False):
            continue

        if task_cfg.get("w_bins", None) is not None:
            continue

        class_names, n_classes = _task_class_names(task_cfg, classes_global, kind="binned_mean")
        labels = _class_labels(class_names, n_classes)

        standardize_by_z = bool(task_cfg.get("standardize_by_z", True))
        spacing = str(task_cfg.get("w_bin_spacing", "quantile"))
        quantiles, n_bins = _extract_weight_statistics(dataset_conf, n_classes, standardize_by_z)

        w_bins: list[list[float]] = []
        for k in range(n_classes):
            values = np.unique(quantiles[k])  # sorted, without ties
            if values.size == 0:
                raise ValueError(f"Class {labels[k]!r} has no MC events, so its bins are undefined.")

            if spacing == "quantile" and values.size >= n_bins:
                bins = np.quantile(values, np.linspace(0.0, 1.0, n_bins))
            else:
                # equidistant bins over the range of the class, also when tied weights leave fewer values than bins
                bins = np.linspace(values[0], values[-1], n_bins)

            # the head keeps the bins as float32, which cannot tell the bins of a constant weight apart: one value,
            # or the values of several sources that differ by rounding, such a class gets a range of at least 1
            if not bool(np.all(np.diff(bins.astype(np.float32)) > 0.0)):
                bins = np.linspace(values[0], max(values[-1], values[0] + 1.0), n_bins)

            w_bins.append(bins.tolist())

        _set_task_field(task_cfg, "w_bins", w_bins)

        units = "W / Z" if standardize_by_z else "W"
        width = max(len(label) for label in labels)
        lines = [f"Task {task_cfg.get('task_name', kind)!r}: {n_bins} {spacing} bins in {units}, first and last bin:"]
        for k in range(n_classes):
            lines.append(f"  {labels[k]:<{width}}  {w_bins[k][0]:>10.4g}  {w_bins[k][-1]:>10.4g}")

        logger.info("\n".join(lines))

    return None
