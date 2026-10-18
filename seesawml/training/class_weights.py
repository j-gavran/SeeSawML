import os
from typing import Any

from f9columnar.utils.helpers import load_pickle
from omegaconf import DictConfig, OmegaConf, open_dict

from seesawml.preprocessing.weights import calculate_class_weights
from seesawml.utils.helpers import get_hash_key
from seesawml.utils.logging import logger


def _sources_with_ids(dataset_conf: DictConfig | dict[str, Any]) -> list[tuple[int, str]]:
    """`(source_id, source_name)` pairs for every active source."""
    sources = dataset_conf.get("sources", None) or []
    out: list[tuple[int, str]] = []
    for src in sources:
        sid = src.get("id") if hasattr(src, "get") else src["id"]
        name = src.get("name") if hasattr(src, "get") else src["name"]
        if name is None or sid is None:
            continue
        out.append((int(sid), str(name)))
    return out


def _per_source_counts(source_name: str, hash_key: str) -> dict[int, int] | None:
    """Read per-source class counts from the class-weights pickle."""
    path = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "class_weights", f"{source_name}_{hash_key}.p")
    if not os.path.exists(path):
        return None

    blob = load_pickle(path)
    if not isinstance(blob, dict):
        return None

    counts = blob.get("counts")
    if counts is None:
        return None

    return {int(k): int(v) for k, v in counts.items()}


def _manual_dict_to_list(spec: dict[str, Any], class_names: list[str]) -> list[float]:
    """Convert a `{class_name: weight}` user mapping to an order-aligned list.

    Strict: every class in `class_names` must appear, and no extra
    keys are allowed - silently dropping or zeroing a class is too easy
    to miss.
    """
    missing = [name for name in class_names if name not in spec]
    if missing:
        raise ValueError(
            f"class_weights manual dict missing entries for {missing}; all classes {class_names} must be specified."
        )
    extra = sorted(set(spec.keys()) - set(class_names))
    if extra:
        raise ValueError(
            f"class_weights manual dict contains unknown class names {extra}; expected one of {class_names}."
        )
    return [float(spec[name]) for name in class_names]


def _resolve_per_source_weights(
    per_source_counts: list[tuple[str, dict[int, int]]],
    class_names: list[str],
    source_names: list[str],
    norm: bool,
    max_class_weight_ratio: float | None,
    power: float,
) -> list[list[float]]:
    """Per-NAME inverse-frequency class weights -> `[n_source_names, n_classes]`.

    Each source name gets its own inverse-frequency vector calibrated on its
    own counts. Sources that share a `source_id` (id-keyed model params like the
    additive `source_table` and the source-loss buffer) still get **independent**
    class-balance weights because their internal class compositions can diverge
    meaningfully.

    The runtime indexes this by per-event source-name-index (see
    `Backbone.source_name_to_index`), not by `source_id`.
    """
    n_classes = len(class_names)
    n_source_names = len(source_names)
    out: list[list[float]] = [[1.0] * n_classes for _ in range(n_source_names)]

    name_to_index = {name: i for i, name in enumerate(source_names)}

    for source_name, counts in per_source_counts:
        idx = name_to_index.get(source_name)
        if idx is None:
            continue

        if not counts:
            continue

        inverse_labels: dict[int, str] = {}
        for label in counts:
            if 0 <= label < n_classes:
                inverse_labels[label] = str(class_names[label])
            else:
                inverse_labels[label] = str(label)

        total = sum(counts.values())
        logger.info(f"Per-name class weights for {source_name!r} (idx={idx}, n_events={total}):")
        weights_dict = calculate_class_weights(
            counts=counts,
            inverse_labels=inverse_labels,
            norm=norm,
            max_class_weight_ratio=max_class_weight_ratio,
            power=power,
        )
        out[idx] = [float(weights_dict.get(i, 0.0)) for i in range(n_classes)]

    return out


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *_):
        return False


def _set_loss_param(task_cfg: Any, key: str, value: Any) -> None:
    """Write task_cfg.loss.loss_params[key] = value, creating intermediates as needed."""
    if OmegaConf.is_config(task_cfg):
        with open_dict(task_cfg):
            loss = task_cfg.get("loss", None)
            if loss is None:
                task_cfg["loss"] = {"loss_name": "ce", "loss_params": {key: value}}
                return None

            with open_dict(loss):
                params = loss.get("loss_params", None)
                if params is None:
                    loss["loss_params"] = {key: value}
                else:
                    with open_dict(params):
                        params[key] = value
        return None

    # plain dict path
    loss = task_cfg.setdefault("loss", {"loss_name": "ce", "loss_params": {}})
    params = loss.setdefault("loss_params", {})
    params[key] = value

    return None


def resolve_class_weights(
    dataset_conf: DictConfig | dict[str, Any],
    class_names: list[str],
    norm: bool = False,
    max_class_weight_ratio: float | None = None,
    power: float = 1.0,
) -> list[list[float]]:
    """Per-NAME power-scaled inverse-frequency class weights -> `[n_source_names, n_classes]`.

    `power` controls the strength of class rebalancing (`w_c proportional to counts[c]^(-power)`):
    1.0 = standard inverse frequency, 0.5 = sqrt scaling, 0.0 = uniform.
    """
    pairs = _sources_with_ids(dataset_conf)
    if not pairs:
        raise RuntimeError("class_weights=auto: no sources declared in dataset_conf.sources.")

    # yaml-order unique names, row order in the output matches this list,
    # which must agree with `Backbone.source_name_to_index` so the runtime index
    # lookup hits the right row
    source_names: list[str] = []
    seen_names: set[str] = set()
    for _, name in pairs:
        if name not in seen_names:
            seen_names.add(name)
            source_names.append(name)

    hash_key = get_hash_key(dataset_conf, to_hash=True)

    per_source_counts: list[tuple[str, dict[int, int]]] = []
    missing: list[str] = []
    for name in source_names:
        c = _per_source_counts(name, hash_key)
        if c is None:
            missing.append(name)
        else:
            per_source_counts.append((name, c))

    if missing:
        cw_dir = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "class_weights")
        raise FileNotFoundError(
            f"class_weights=auto: class-weights pickles missing for sources {missing} at "
            f"{cw_dir}/<source>_{hash_key}.p. Run `seesawml weights` to produce them."
        )

    return _resolve_per_source_weights(
        per_source_counts=per_source_counts,
        class_names=class_names,
        source_names=source_names,
        norm=norm,
        max_class_weight_ratio=max_class_weight_ratio,
        power=power,
    )


def add_class_weights(model_conf: DictConfig, dataset_conf: DictConfig) -> None:
    """Resolve every `class_weights:` entry in a task config to a concrete weight list.

    Walks `model_conf.tasks`; for each task that
    declares a `class_weights` field, computes the weights and writes them
    onto the task. `model_conf` is mutated in place. Tasks without
    `class_weights` are left untouched.

    YAML configuration
    ------------------
    Two modes are supported (per task):

    1. `auto` - per-source inverse-frequency weights derived from the
       count pickles produced by `seesawml weights`. Returns
       `[n_sources, n_classes]` to the task field `per_source_class_weight`.

       ```yaml
       tasks:
         - name: classification
           classes: *classes
           loss:
             loss_name: ce
             loss_params:
               label_smoothing: 0.05
           class_weights: auto
       ```

    2. manual - explicit `{class_name: weight}` mapping. 1D vector shared
       across all sources, written to `loss.loss_params.weight` and passed
       to `CrossEntropyLoss(weight=...)`. Strict: must list every class
       declared on the task (no missing keys, no extras). Order is
       irrelevant - this function aligns by name:

       ```yaml
       class_weights:
         ttH_cc: 5.5
         ttH_bb: 2.0
         ttZ_cc: 1.5
         ttZ_bb: 1.5
         ttbar_HFlight: 0.8
         # ... every class in `classes` must appear ...
       ```

    Required artifacts
    ------------------
    For `auto` mode, run `seesawml weights --class` first so each source's
    pickle exists at `$ANALYSIS_ML_RESULTS_DIR/class_weights/{source}_{hash}.p`
    with a populated `counts` field.
    """
    if not hasattr(model_conf, "get"):
        return None

    tasks = model_conf.get("tasks", None)
    if tasks is None:
        return None

    classes_global = model_conf.get("classes", None)
    if OmegaConf.is_config(classes_global):
        classes_global = list(OmegaConf.to_container(classes_global, resolve=True))  # type: ignore[arg-type]

    norm = bool(dataset_conf.get("norm_class_weights", False)) if hasattr(dataset_conf, "get") else False
    max_ratio = dataset_conf.get("max_class_weight_ratio", None) if hasattr(dataset_conf, "get") else None

    for task_cfg in tasks:
        cw_spec = task_cfg.get("class_weights", None)
        if cw_spec is None or cw_spec == "resolved":
            continue

        task_classes = task_cfg.get("classes", None) or classes_global
        if not task_classes:
            raise RuntimeError(
                f"class_weights on task {task_cfg.get('name', '?')!r} requires a classes list "
                "(set on the task or globally on model_conf.classes)."
            )
        if OmegaConf.is_config(task_classes):
            task_classes = list(OmegaConf.to_container(task_classes, resolve=True))  # type: ignore[arg-type]

        task_classes = list(task_classes)

        # per-task: lives next to `class_weights: auto` in the same task block
        # pop so it's not forwarded to the task constructor as an unknown kwarg
        with open_dict(task_cfg) if OmegaConf.is_config(task_cfg) else _nullcontext():
            power = float(task_cfg.pop("class_weight_power", 1.0))

        weights: list[float] | list[list[float]]
        if cw_spec == "auto":
            # always per-source `[n_sources, n_classes]`
            weights = resolve_class_weights(
                dataset_conf=dataset_conf,
                class_names=task_classes,
                norm=norm,
                max_class_weight_ratio=max_ratio,
                power=power,
            )
            target_field = "per_source_class_weight"
            mode = "auto"
        elif isinstance(cw_spec, dict) or (OmegaConf.is_config(cw_spec) and OmegaConf.is_dict(cw_spec)):
            loss_block = task_cfg.get("loss", None)
            loss_name = loss_block if isinstance(loss_block, str) else (loss_block or {}).get("loss_name", None)
            if loss_name == "factorized_ce":
                raise ValueError(
                    f"class_weights on task {task_cfg.get('name', '?')!r}: `factorized_ce` takes its own "
                    "`loss_params.weight`, the weight of the split between the signal classes, so it has no manual "
                    "class weights. Use `class_weights: auto`."
                )

            spec_dict = (
                dict(OmegaConf.to_container(cw_spec, resolve=True))  # type: ignore[arg-type]
                if OmegaConf.is_config(cw_spec)
                else dict(cw_spec)
            )
            weights = _manual_dict_to_list(spec_dict, task_classes)
            target_field = "loss_params.weight"
            mode = "manual"
        else:
            raise ValueError(
                f"class_weights on task {task_cfg.get('name', '?')!r}: unsupported value {cw_spec!r}, "
                f"expected 'auto' or a {{class_name: weight}} dict."
            )

        if target_field == "loss_params.weight":
            _set_loss_param(task_cfg, "weight", weights)
        else:
            with open_dict(task_cfg) if OmegaConf.is_config(task_cfg) else _nullcontext():
                task_cfg[target_field] = weights

        with open_dict(task_cfg) if OmegaConf.is_config(task_cfg) else _nullcontext():
            task_cfg["class_weights"] = "resolved"

        logger.info(f"Task {task_cfg.get('name', '?')!r}: added weights to {target_field} (mode={mode!r})")

    return None
