import os
from typing import Any

from f9columnar.utils.helpers import load_pickle
from omegaconf import DictConfig, OmegaConf, open_dict

from seesawml.utils.helpers import get_hash_key
from seesawml.utils.logging import logger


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


def _per_source_total_count(source_name: str, hash_key: str) -> int | None:
    """Read `sum(counts.values())` (per-source total event count) from the class-weights pickle."""
    path = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "class_weights", f"{source_name}_{hash_key}.p")
    if not os.path.exists(path):
        return None

    blob = load_pickle(path)
    if not isinstance(blob, dict):
        return None

    counts = blob.get("counts")
    if counts is None:
        return None

    try:
        return int(sum(int(v) for v in counts.values()))
    except (TypeError, ValueError) as e:
        logger.warning(f"Error occurred while calculating total count for source {source_name}: {e}")
        return None


def resolve_source_weights(dataset_conf: DictConfig | dict[str, Any], power: float = 1.0) -> dict[int, float]:
    """Power-scaled per-NAME weights derived from per-source event counts.

    Returns a dict keyed by per-name index (the yaml-order slot of each unique source name),
    matching `Backbone.source_name_to_index` and the runtime lookup at `view.source_name_indices`.
    """
    if power < 0.0:
        raise ValueError(f"resolve_source_weights: `power` must be >= 0, got {power}.")

    sources = _sources(dataset_conf)
    if not sources:
        raise RuntimeError("source_weights=auto: no sources declared in dataset_conf.sources.")

    hash_key = get_hash_key(dataset_conf, to_hash=True)

    # yaml-order unique source names define the per-name index axis, the runtime indexes the
    # loss buffer by `view.source_name_indices` which is built from this same order
    source_names: list[str] = []
    seen: set[str] = set()
    for _, name in sources:
        if name in seen:
            continue
        seen.add(name)
        source_names.append(name)

    counts_per_name: list[int] = []
    missing: list[str] = []
    for name in source_names:
        n = _per_source_total_count(name, hash_key)
        if n is None or n <= 0:
            missing.append(name)
            continue
        counts_per_name.append(int(n))

    if missing:
        cw_dir = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "class_weights")
        raise FileNotFoundError(
            f"source_weights=auto: class-weights pickles missing or empty for sources {missing} at "
            f"{cw_dir}/<source>_{hash_key}.p. Run `seesawml weights --class` to produce them."
        )

    n_total = sum(counts_per_name)

    # raw_i = N_i^(-power)
    raw_w: list[float] = []
    for n in counts_per_name:
        if n > 0:
            raw_w.append(float(n) ** (-power))
        else:
            raw_w.append(0.0)

    # weight_sum = sum(raw_i * N_i) = sum(N_i^(1-power))
    weight_sum = 0.0
    for i, n in enumerate(counts_per_name):
        weight_sum += raw_w[i] * n

    # mean-per-event = 1.0: w_i = raw_i * N_total / weight_sum
    weights: dict[int, float] = {}
    for i in range(len(counts_per_name)):
        if weight_sum > 0:
            weights[i] = raw_w[i] * n_total / weight_sum
        else:
            weights[i] = 0.0

    width = max((len(repr(source_names[i])) for i in weights), default=0)
    lines = [f"source_weights=auto: derived per-name weights from per-source counts (power={power})."]
    for i, w in sorted(weights.items()):
        lines.append(
            f"  name_idx={i}  {source_names[i]!r:<{width}}  weight={w:.4f}  n_events={counts_per_name[i]:>12,}"
        )

    logger.info("\n".join(lines))

    return weights


def _set_field(cfg: Any, key: str, value: Any) -> None:
    """Write `cfg[key] = value`, honoring OmegaConf's open_dict where needed."""
    if OmegaConf.is_config(cfg):
        with open_dict(cfg):
            cfg[key] = value
        return None

    cfg[key] = value
    return None


def add_source_weights(model_conf: DictConfig, dataset_conf: DictConfig) -> None:
    """Resolve `training.source_weights: auto` into a `{name_idx: weight}` dict.

    Reads the global `model_conf.training.source_weights` field. When set to the literal
    string `"auto"`, computes equal-per-NAME weights from the per-source event counts in
    the class-weights pickles and replaces the field with the resolved dict. An explicit
    `{name_idx: weight}` mapping or `None` is left untouched. `model_conf` is mutated in
    place.

    YAML configuration
    ------------------
    Two modes are supported:

    1. `auto` - derive power-scaled per-name weights from class-weights pickles. The strength
       is controlled by `training.source_weight_power` (default 1.0 = inverse-frequency,
       0.5 = sqrt scaling, 0.0 = uniform):

       ```yaml
           training:
             source_weights: auto
             source_weight_power: 0.5  # optional, default 1.0
       ```

    2. `{name_idx: weight}` - explicit dict keyed by per-name index (yaml-order slot of
       the source name, matching `Backbone.source_name_to_index`):

       ```yaml
           training:
             source_weights:
               0: 1.093
               1: 0.907
       ```
    """
    if not hasattr(model_conf, "get"):
        return None

    training_cfg = model_conf.get("training", None)
    if training_cfg is None or not hasattr(training_cfg, "get"):
        return None

    spec = training_cfg.get("source_weights", None)
    if spec != "auto":
        return None

    power = float(training_cfg.get("source_weight_power", 1.0))
    weights = resolve_source_weights(dataset_conf=dataset_conf, power=power)
    _set_field(training_cfg, "source_weights", {int(k): float(v) for k, v in weights.items()})

    logger.info(f"training.source_weights resolved (auto -> {len(weights)} sources, power={power}).")

    return None
