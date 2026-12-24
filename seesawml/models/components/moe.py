from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from seesawml.models.components.activations import SwiGLU
from seesawml.models.components.norms import select_norm


class ModalityMoEFFN(nn.Module):
    """One SwiGLU FFN per modality, which each packed token runs by its modality id.

    There is no router, no top-k selection and no auxiliary loss. A token of a modality without an FFN, such as a CLS
    token, gets zeros, so only the residual carries it through the layer.
    """

    def __init__(
        self,
        dim: int,
        modality_ids: list[int] | tuple[int, ...],
        expert_hidden_dim: int | None = None,
        norm_type: str | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not modality_ids:
            raise ValueError("ModalityMoEFFN requires at least one modality id.")

        self.dim = int(dim)
        hidden = expert_hidden_dim if expert_hidden_dim is not None else 4 * dim
        self.modality_ids: list[int] = sorted({int(m) for m in modality_ids})

        experts: dict[str, nn.Module] = {}
        for mid in self.modality_ids:
            layers: list[nn.Module] = [nn.Linear(self.dim, hidden * 2), SwiGLU()]
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))

            layers.append(nn.Linear(hidden, self.dim))

            experts[str(mid)] = nn.Sequential(*layers)

        self.experts_by_modality = nn.ModuleDict(experts)

        for module in self.experts_by_modality.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        self.norm, _ = select_norm(norm_type, self.dim, allowed={"LayerNorm", "RMSNorm"})

    def forward(self, x: torch.Tensor, modality_ids: torch.Tensor) -> torch.Tensor:
        """Run the FFN of its modality on each token of `x` `(T, D)`, whose modality ids are `modality_ids` `(T,)`."""
        x = self.norm(x)
        out = torch.zeros_like(x)
        for mid_str, expert in self.experts_by_modality.items():
            mask = (modality_ids == int(mid_str)).unsqueeze(-1).to(x.dtype)  # (T, 1)
            out = out + expert(x).to(out.dtype) * mask
        return out


class ModalityMoEFFNAdapter(nn.Module):
    """Run a `ModalityMoEFFN` in the FFN slot of an encoder layer, which passes the tokens alone.

    The backbone keeps the modality ids of the stream that its encoder runs on in `_current_modality_ids`.
    """

    _backbone: nn.Module

    def __init__(self, modality_moe: ModalityMoEFFN, backbone: nn.Module) -> None:
        super().__init__()
        self.moe = modality_moe
        # a plain reference: as a submodule, the backbone that holds this module would hold itself
        object.__setattr__(self, "_backbone", backbone)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.moe(x, self._backbone._current_modality_ids)


@dataclass
class MoEConfig:
    """The `backbone.moe` block: the encoder layers whose FFN becomes one FFN per modality."""

    layers: list[int]
    modality_ids: list[int] | None = None
    expert_hidden_dim: int | None = None
    dropout: float = 0.0
    disable_drop_path: bool = True
    disable_layer_dropout: bool = True

    @classmethod
    def from_yaml(cls, raw: Mapping[str, Any] | None) -> MoEConfig | None:
        """Parse `backbone.moe`, or give `None` when the block is absent."""
        if raw is None:
            return None

        cfg = dict(raw)
        if cfg.get("layers") is None:
            raise ValueError("backbone.moe needs `layers`, the encoder layers that get one FFN per modality.")

        modality_ids = cfg.pop("modality_ids", None)
        expert_hidden_dim = cfg.pop("expert_hidden_dim", None)
        moe_config = cls(
            layers=sorted({int(i) for i in cfg.pop("layers")}),
            modality_ids=None if modality_ids is None else [int(m) for m in modality_ids],
            expert_hidden_dim=None if expert_hidden_dim is None else int(expert_hidden_dim),
            dropout=float(cfg.pop("dropout", 0.0)),
            disable_drop_path=bool(cfg.pop("disable_drop_path", True)),
            disable_layer_dropout=bool(cfg.pop("disable_layer_dropout", True)),
        )
        if cfg:
            raise ValueError(f"backbone.moe has unknown keys {sorted(cfg)}.")

        return moe_config
