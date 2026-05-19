"""Configuration for rank-3 (triplet) attention."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

from seesawml.models.attention.rank3_attention.routing import RoutingConfig, validate_routing_config

if TYPE_CHECKING:
    from omegaconf import DictConfig


@dataclass(frozen=True)
class Rank3Config:
    """Configuration for rank-3 tensor attention.

    Block-as-layer install (``layers``) is the single supported path:
    list the encoder layer indices to replace with rank-3 blocks. The
    install router picks ``Rank3AttentionBlock`` for particle-layer
    slots and ``Rank3ClassAttentionBlock`` for class-attention slots.

    Parameters
    ----------
    enabled : bool
        Master gate. ``False`` skips all rank-3 wiring.
    layers : tuple[int, ...] | None
        Encoder layer indices to replace with a rank-3 block. The block
        type is picked automatically based on each target layer's
        ``is_class_attention`` flag.
    class_value_mode : str
        Value aggregation in class-attention rank-3 slots
        (``"minimal"`` | ``"rich"``). Applies only to indices that hit
        an ``is_class_attention=True`` slot.
    scoring : str
        Scoring function: ``"hadamard"`` | ``"esp"`` | ``"strassen"`` | ``"sum_of_dets"``.
    value_mode : str
        Value combination: ``"minimal"`` (v_j + v_k) | ``"rich"`` (MLP).
    mixing : str
        Rank-2/3 mixing: ``"gated_residual"`` | ``"product_of_experts"``.
    gate_init_bias : float
        Initial bias for gating sigmoid. ``-1.5`` → gamma ~ 0.18.
    learnable_temperature : bool
        Per-head learnable temperature scaling.
    triplet_bias : bool
        Whether to compute and use triplet physics bias.
    triplet_bias_dim : int
        Hidden dimension for triplet bias embedding MLP.
    triplet_bias_quantities : tuple[str, ...]
        Which triplet features to compute.
    use_linear_embedder : bool
        Use ``LinearTripletFeaturesEmbedder`` (nn.Linear, ~20% faster) instead
        of the Conv1d-based ``TripletFeaturesEmbedder``.
    lazy_init_scale : float
        Std for output projection initialisation (near-zero at init).
        ``0.0`` (default) uses PyTorch default init; set e.g. ``0.01`` to
        dampen rank-3 output at the start of training.
    score_clamp : float
        Clamp score magnitudes before softmax for numerical stability.
        Set ≤ 0 to disable.
    separate_rank3_keys : bool
        Use a separate key projection for rank-3 attention instead of
        sharing keys with rank-2.  Allows rank-3 to learn key
        representations optimised for Hadamard/ESP interaction rather
        than reusing keys trained for pairwise dot products.
    routing : RoutingConfig | None
        Optional pT-hard top-k routing config. When set, every
        ``Rank3AttentionBlock`` installed via ``layers`` is wrapped in
        ``RoutedRank3AttentionBlock``, which runs the inner block on the
        top-k particles by pT and scatter-adds a gated residual back to
        the full sequence. Class-attention rank-3 blocks are never
        routed (CLS already attends across all particles).

    """

    enabled: bool = False
    layers: tuple[int, ...] | None = None
    class_value_mode: str = "minimal"
    scoring: str = "esp"
    value_mode: str = "minimal"
    mixing: str = "gated_residual"
    gate_init_bias: float = -1.5
    learnable_temperature: bool = False
    triplet_bias: bool = True
    triplet_bias_dim: int = 64
    triplet_bias_quantities: tuple[str, ...] = (
        "ln_m_ijk",
        "dalitz_1",
        "dalitz_2",
    )
    use_linear_embedder: bool = False
    lazy_init_scale: float = 0.0
    score_clamp: float = 15.0
    separate_rank3_keys: bool = False
    routing: RoutingConfig | None = None


_VALID_SCORING = ("hadamard", "esp", "strassen", "sum_of_dets")
_VALID_VALUE_MODES = ("minimal", "rich")
_VALID_MIXING = ("gated_residual", "product_of_experts")
_VALID_TRIPLET_QUANTITIES = ("ln_m_ijk", "dalitz_1", "dalitz_2", "stp", "helicity_angle")


_REMOVED_RANK3_KEYS: dict[str, str] = {
    "gradient_checkpointing": (
        "`rank3.gradient_checkpointing` was removed. Configure checkpointing "
        "via the attention encoder (`attn_config.gradient_checkpointing`), "
        "which now governs all blocks uniformly."
    ),
    "num_blocks": (
        "`rank3.num_blocks` was removed (post-encoder rank-3 stack is gone). "
        "Use `rank3.layers: [<idx>, ...]` to install rank-3 blocks inside the "
        "main encoder. Pick indices in the particle-block range to get rank-3 "
        "particle attention; pick indices in the class-attention tail to get "
        "the CLS-reads-particle-pairs readout."
    ),
    "class_attention": (
        "`rank3.class_attention` was removed. To install the class-attention "
        "rank-3 readout, add the class-block index to `rank3.layers` "
        "(e.g. for `particle_blocks: 4, class_blocks: 2` use `layers: [4, 5]` "
        "to replace both class-attention blocks with rank-3 versions)."
    ),
}


_KNOWN_RANK3_KEYS: frozenset[str] = frozenset(
    {
        "enabled",
        "layers",
        "class_value_mode",
        "scoring",
        "value_mode",
        "mixing",
        "gate_init_bias",
        "learnable_temperature",
        "triplet_bias",
        "triplet_bias_dim",
        "triplet_bias_quantities",
        "use_linear_embedder",
        "lazy_init_scale",
        "score_clamp",
        "separate_rank3_keys",
        "routing",
    }
)


def _validate_rank3_yaml_keys(rank3_block: "DictConfig") -> None:
    """Raise ``ValueError`` on removed or unknown keys in the YAML rank3 block."""
    for key in rank3_block.keys():
        key_str = str(key)
        if key_str in _REMOVED_RANK3_KEYS:
            raise ValueError(_REMOVED_RANK3_KEYS[key_str])
        if key_str not in _KNOWN_RANK3_KEYS:
            raise ValueError(f"Unknown rank3 config key: `{key_str}`. Known keys: {sorted(_KNOWN_RANK3_KEYS)}.")


def validate_rank3_config(cfg: Rank3Config) -> None:
    """Validate a ``Rank3Config``, raising ``ValueError`` on invalid fields."""
    if cfg.scoring not in _VALID_SCORING:
        raise ValueError(f"Invalid scoring '{cfg.scoring}'. Choose from {_VALID_SCORING}.")
    if cfg.value_mode not in _VALID_VALUE_MODES:
        raise ValueError(f"Invalid value_mode '{cfg.value_mode}'. Choose from {_VALID_VALUE_MODES}.")
    if cfg.class_value_mode not in _VALID_VALUE_MODES:
        raise ValueError(f"Invalid class_value_mode '{cfg.class_value_mode}'. Choose from {_VALID_VALUE_MODES}.")
    if cfg.mixing not in _VALID_MIXING:
        raise ValueError(f"Invalid mixing '{cfg.mixing}'. Choose from {_VALID_MIXING}.")
    for q in cfg.triplet_bias_quantities:
        if q not in _VALID_TRIPLET_QUANTITIES:
            raise ValueError(f"Unknown triplet quantity '{q}'. Available: {_VALID_TRIPLET_QUANTITIES}.")

    has_layers = cfg.layers is not None and len(cfg.layers) > 0

    if cfg.enabled and not has_layers:
        raise ValueError(
            "rank3.enabled=true requires `layers: [<idx>, ...]`. The install "
            "router picks `Rank3AttentionBlock` for particle-layer slots and "
            "`Rank3ClassAttentionBlock` for class-attention slots."
        )

    if cfg.layers is not None:
        if any(int(i) < 0 for i in cfg.layers):
            raise ValueError(f"rank3.layers must be non-negative, got {cfg.layers}.")
        if len(set(cfg.layers)) != len(cfg.layers):
            raise ValueError(f"rank3.layers contains duplicates: {cfg.layers}.")
    if cfg.triplet_bias_dim < 1:
        raise ValueError(f"triplet_bias_dim must be >= 1, got {cfg.triplet_bias_dim}")
    if cfg.lazy_init_scale < 0:
        raise ValueError(f"lazy_init_scale must be >= 0, got {cfg.lazy_init_scale}")

    if cfg.scoring == "sum_of_dets" and cfg.score_clamp > 0 and cfg.score_clamp < 20.0:
        warnings.warn(
            f"scoring='sum_of_dets' with score_clamp={cfg.score_clamp}: "
            "sum_of_dets scores have higher variance than other scoring functions. "
            "If you see high clamping rates, consider raising score_clamp or "
            "disabling it (score_clamp=0).",
            stacklevel=2,
        )


def _build_rank3_config(particle_attention_cfg: DictConfig) -> Rank3Config | None:
    """Build ``Rank3Config`` from the ``rank3:`` block inside ``particle_attention:``.

    Returns ``None`` when the block is absent or ``enabled: false``.

    Config format::

        particle_attention:
          rank3:
            enabled: true
            layers: [1]
            scoring: esp
            ...
    """
    rank3_block = particle_attention_cfg.get("rank3", None)
    if rank3_block is None:
        return None
    if not rank3_block.get("enabled", False):
        return None

    _validate_rank3_yaml_keys(rank3_block)

    quantities_raw = rank3_block.get(
        "triplet_bias_quantities",
        ["ln_m_ijk", "dalitz_1", "dalitz_2"],
    )
    quantities = tuple(str(q) for q in quantities_raw)

    layers_raw = rank3_block.get("layers", None)
    layers: tuple[int, ...] | None
    if layers_raw is None:
        layers = None
    else:
        layers = tuple(int(i) for i in layers_raw)

    routing_block = rank3_block.get("routing", None)
    routing: RoutingConfig | None = None
    if routing_block is not None and routing_block.get("enabled", False):
        routing = RoutingConfig(
            rank3_k=int(routing_block.get("rank3_k", 16)),
            gate_init_bias=float(routing_block.get("gate_init_bias", -3.0)),
        )
        validate_routing_config(routing)

    cfg = Rank3Config(
        enabled=True,
        layers=layers,
        class_value_mode=str(rank3_block.get("class_value_mode", "minimal")),
        scoring=str(rank3_block.get("scoring", "esp")),
        value_mode=str(rank3_block.get("value_mode", "minimal")),
        mixing=str(rank3_block.get("mixing", "gated_residual")),
        gate_init_bias=float(rank3_block.get("gate_init_bias", -1.5)),
        learnable_temperature=bool(rank3_block.get("learnable_temperature", False)),
        triplet_bias=bool(rank3_block.get("triplet_bias", True)),
        triplet_bias_dim=int(rank3_block.get("triplet_bias_dim", 64)),
        triplet_bias_quantities=quantities,
        use_linear_embedder=bool(rank3_block.get("use_linear_embedder", False)),
        lazy_init_scale=float(rank3_block.get("lazy_init_scale", 0.0)),
        score_clamp=float(rank3_block.get("score_clamp", 15.0)),
        separate_rank3_keys=bool(rank3_block.get("separate_rank3_keys", False)),
        routing=routing,
    )
    validate_rank3_config(cfg)
    return cfg
