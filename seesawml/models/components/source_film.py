from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import Tensor, nn

from seesawml.models.embeddings.config import DenseTokenStream, VarlenTokenStream


class SourceFiLM(nn.Module):
    """Per-source feature-wise linear modulation.

    Given source IDs of shape (B,), produces per-sample (gamma, beta) of
    shape (B, D) and applies them to features:
        x' = gamma * x + beta

    Same gamma and beta apply to every token in a sample (broadcast across
    the sequence axis). This is per-sample conditioning, not per-token.

    Initialized as identity: gamma=1, beta=0. The model learns deviations
    gradually during training.

    Parameters
    ----------
    dim : int
        Feature dimension.
    n_sources : int
        Number of source slots. Should equal model.n_sources_max so unused
        slots are available for future sources without resizing.
    """

    def __init__(self, dim: int, n_sources: int):
        super().__init__()
        self.gamma = nn.Embedding(n_sources, dim)
        self.beta = nn.Embedding(n_sources, dim)
        # identity init: scale=1, shift=0 -> behaves as no-op at start.
        nn.init.ones_(self.gamma.weight)
        nn.init.zeros_(self.beta.weight)

    def forward(self, x: Tensor, source_ids: Tensor) -> Tensor:
        """
        x:           (B, N, D) dense or (T, D) varlen
        source_ids:  (B,) per-sample source ID
                     For varlen: caller must expand to per-token (T,) ID
                     beforehand. This module assumes source_ids matches
                     x's leading dim.
        Returns same shape as x.
        """
        if x.dim() == 3:
            # dense: (B, N, D), source_ids: (B,) -> (B, 1, D)
            gamma = self.gamma(source_ids).unsqueeze(1)
            beta = self.beta(source_ids).unsqueeze(1)
        elif x.dim() == 2:
            # varlen: (T, D), source_ids: (T,) (caller-expanded)
            gamma = self.gamma(source_ids)
            beta = self.beta(source_ids)
        else:
            raise ValueError(f"x must be 2D or 3D, got {x.dim()}")
        return gamma * x + beta


class SourceFiLMBlockAdapter(nn.Module):
    """Drop-in block-shaped wrapper that films a block's output tokens."""

    def __init__(self, block: nn.Module, dim: int, n_sources: int, backbone: nn.Module) -> None:
        super().__init__()
        self.block = block
        self.film = SourceFiLM(dim=dim, n_sources=n_sources)

        object.__setattr__(self, "_backbone", backbone)

    def forward(self, *args, **kwargs) -> DenseTokenStream | VarlenTokenStream:
        stream = self.block(*args, **kwargs)
        source_ids = self._backbone._current_source_ids  # type: ignore[union-attr]
        if source_ids is None:
            return stream

        if isinstance(stream, DenseTokenStream):
            stream.tokens = self.film(stream.tokens, source_ids)
        elif isinstance(stream, VarlenTokenStream):
            cu = stream.cu_seqlens.to(torch.long)
            lens = cu[1:] - cu[:-1]
            sid_per_token = torch.repeat_interleave(source_ids, lens)  # type: ignore[arg-type]
            stream.tokens = self.film(stream.tokens, sid_per_token)
        else:
            raise TypeError("SourceFiLMBlockAdapter expected DenseTokenStream or VarlenTokenStream.")

        return stream


@dataclass
class SourceFiLMConfig:
    """YAML config for the per-block source FiLM adapter."""

    n_sources: int
    layers: list[int] | None = None

    @classmethod
    def from_yaml(cls, raw: Mapping[str, Any] | None) -> "SourceFiLMConfig | None":
        if raw is None:
            return None

        cfg = dict(raw)
        if "n_sources" not in cfg:
            raise ValueError("backbone.source_film must specify `n_sources`.")

        return cls(
            n_sources=int(cfg["n_sources"]),
            layers=list(cfg["layers"]) if cfg.get("layers") is not None else None,
        )
