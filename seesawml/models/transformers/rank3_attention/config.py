"""Configuration builders for CANDY models."""

from __future__ import annotations

from typing import TYPE_CHECKING

from seesawml.models.transformers.rank3_attention.rank3_config import Rank3Config, _build_rank3_config
from seesawml.models.transformers.rank3_attention.routing import RoutingConfig, _build_routing_config

if TYPE_CHECKING:
    from omegaconf import DictConfig


def build_rank3_config_from_particle_attention(
    particle_attention_cfg: DictConfig | None,
) -> Rank3Config | None:
    """Extract ``Rank3Config`` from the ``rank3:`` block inside ``particle_attention:``.

    Returns ``None`` when the block is absent or ``enabled: false``.
    """
    if particle_attention_cfg is None:
        return None
    return _build_rank3_config(particle_attention_cfg)


def build_routing_config_from_particle_attention(
    particle_attention_cfg: DictConfig | None,
) -> RoutingConfig | None:
    """Extract ``RoutingConfig`` from the ``routing:`` block inside ``particle_attention:``.

    Returns ``None`` when the block is absent or ``enabled: false``.
    """
    if particle_attention_cfg is None:
        return None
    return _build_routing_config(particle_attention_cfg)
