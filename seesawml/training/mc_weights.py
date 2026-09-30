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
