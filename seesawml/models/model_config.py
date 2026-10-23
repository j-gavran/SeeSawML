from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from seesawml.models.attention.config import AttentionEncoderConfig


class ModelConfig(ABC):
    """Per-backbone configuration container.

    Every concrete `Backbone` subclass with extra options declares
    a `ModelConfig` subclass and points `Backbone.model_config_cls`
    at it. The builder calls `from_yaml` polymorphically.

    To add a new backbone with custom options:

    1. Subclass `ModelConfig` for the new backbone:

       ```python
        @dataclass
        class MyBackboneConfig(ModelConfig):
            foo: int = 4
            bar: str = "x"

            @classmethod
            def from_yaml(cls, backbone_cfg, embedders_cfg, attn_config):
                return cls(
                    foo=int(backbone_cfg.get("foo", 4)),
                    bar=str(backbone_cfg.get("bar", "x")),
                )
       ```

    2. Set `model_config_cls = MyBackboneConfig` on the
       `Backbone` subclass.

    3. Have the backbone's `__init__` accept `model_config:
       MyBackboneConfig | None = None` and consume its fields.

    Backbones with no extra options leave `model_config_cls = None`
    and skip `model_config` from their constructor entirely - the
    builder won't pass it.
    """

    @classmethod
    @abstractmethod
    def from_yaml(
        cls,
        backbone_cfg: Mapping[str, Any],
        embedders_cfg: Mapping[str, Any],
        attn_config: AttentionEncoderConfig,
    ) -> ModelConfig:
        """Parse a `model_conf.backbone` YAML block into this config."""
