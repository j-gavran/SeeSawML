"""Configuration for rank-3 (triplet) attention."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from omegaconf import DictConfig


@dataclass(frozen=True)
class Rank3Config:
    """Configuration for rank-3 tensor attention.

    Parameters
    ----------
    enabled : bool
        Whether rank-3 attention is active.
    num_blocks : int
        Number of ``HigherOrderAttentionBlock`` layers.
    scoring : str
        Scoring function: ``"hadamard"`` | ``"esp"`` | ``"strassen"`` | ``"sum_of_dets"``.
    value_mode : str
        Value combination: ``"minimal"`` (v_j + v_k) | ``"rich"`` (MLP).
    mixing : str
        Rank-2/3 mixing: ``"gated_residual"`` | ``"product_of_experts"``.
    gate_init_bias : float
        Initial bias for gating sigmoid. ``-1.5`` → γ ≈ 0.18.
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
    class_attention : bool
        Replace standard class attention blocks with rank-3 class
        attention.  CLS queries *pairs* of particles → ``A[cls, j, k]``
        with score shape ``(B, H, N, N)``, i.e. O(N²) per event.
        Reuses ``scoring``, ``gate_init_bias``, ``lazy_init_scale``,
        ``score_clamp`` and ``learnable_temperature`` from this config.
    class_value_mode : str
        Value aggregation for rank-3 class attention:
        ``"minimal"`` (v_j + v_k via marginalisation) |
        ``"rich"`` (MLP on [v_j+v_k; v_j*v_k; |v_j-v_k|]).
    gradient_checkpointing : bool
        Use ``torch.utils.checkpoint`` for rank-3 blocks to trade compute
        for memory.  Reduces peak memory by ~60% at ~30% compute overhead.
        Only active during training.

    """

    enabled: bool = False
    num_blocks: int = 1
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
    class_attention: bool = False
    class_value_mode: str = "minimal"
    gradient_checkpointing: bool = False


_VALID_SCORING = ("hadamard", "esp", "strassen", "sum_of_dets")
_VALID_VALUE_MODES = ("minimal", "rich")
_VALID_MIXING = ("gated_residual", "product_of_experts")
_VALID_TRIPLET_QUANTITIES = ("ln_m_ijk", "dalitz_1", "dalitz_2", "stp", "helicity_angle")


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
    if cfg.num_blocks < 0:
        raise ValueError(f"num_blocks must be >= 0, got {cfg.num_blocks}")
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
            num_blocks: 1
            scoring: esp
            ...
    """
    rank3_block = particle_attention_cfg.get("rank3", None)
    if rank3_block is None:
        return None
    if not rank3_block.get("enabled", False):
        return None

    quantities_raw = rank3_block.get(
        "triplet_bias_quantities",
        ["ln_m_ijk", "dalitz_1", "dalitz_2"],
    )
    quantities = tuple(str(q) for q in quantities_raw)

    cfg = Rank3Config(
        enabled=True,
        num_blocks=int(rank3_block.get("num_blocks", 1)),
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
        class_attention=bool(rank3_block.get("class_attention", False)),
        class_value_mode=str(rank3_block.get("class_value_mode", "minimal")),
        gradient_checkpointing=bool(rank3_block.get("gradient_checkpointing", False)),
    )
    validate_rank3_config(cfg)
    return cfg
