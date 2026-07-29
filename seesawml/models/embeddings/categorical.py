from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import nn


class PerSourceCategorical(nn.Module):
    """Shared per-source categorical encoder."""

    def __init__(
        self,
        field_name: str,
        embedding_dim: int,
        cardinalities_per_source: Mapping[str, int],
    ) -> None:
        super().__init__()

        if not cardinalities_per_source:
            raise ValueError(f"Field '{field_name}': `cardinalities_per_source` is required and non-empty.")

        self.field_name = field_name
        self.embedding_dim = embedding_dim

        self._cards: dict[str, int] = {}
        for src, card in cardinalities_per_source.items():
            self._cards[src] = int(card)

        self._max_card: int = max(self._cards.values())
        self._source_keys: list[str] = sorted(cardinalities_per_source.keys())

    @property
    def n_slots(self) -> int:
        """Number of categories, counting the reserved invalid one."""
        return self._max_card + 1

    def _select_invalid(self, x_long: torch.Tensor, source_name: str | None) -> torch.Tensor:
        """Send `INVALID_CATEG_TOKEN`, negatives and values past this source's cardinality to the last slot."""
        if source_name is None:
            raise RuntimeError(f"Field '{self.field_name}' requires `source_name: str`.")

        if source_name not in self._cards:
            raise KeyError(f"Field '{self.field_name}': no cardinality for {source_name!r} ({self._source_keys}).")

        card = self._cards[source_name]
        invalid = (x_long < 0) | (x_long >= card)

        return x_long.masked_fill(invalid, self._max_card)


class PerSourceCategoricalEmbedding(PerSourceCategorical):
    """Categorical embedding shared across sources, with per-source invalid routing.

    A single `nn.Embedding(max(cards) + 1, embedding_dim)` table backs all
    sources for this field. The `+1` row is the reserved invalid /
    unseen slot (`INVALID_CATEG_TOKEN`, negatives, or values >= observed).

    For fields where the integer category carries the same physical
    meaning across sources (e.g. `jet_ftag_quantile`, source-invariant by
    construction), sharing the table lets every source's gradients reinforce
    the same representation.
    """

    def __init__(
        self,
        field_name: str,
        embedding_dim: int,
        cardinalities_per_source: Mapping[str, int],
    ) -> None:
        super().__init__(field_name, embedding_dim, cardinalities_per_source)

        # shared table sized by max(card) + 1, last row is the invalid slot
        self.table = nn.Embedding(self.n_slots, embedding_dim)

    def forward(self, x_long: torch.Tensor, source_name: str | None = None) -> torch.Tensor:
        return self.table(self._select_invalid(x_long, source_name))


class PerSourceCategoricalOneHot(PerSourceCategorical):
    """One-hot of a categorical field, per source exactly like the embedding above."""

    _dtype_probe: torch.Tensor

    def __init__(
        self,
        field_name: str,
        embedding_dim: int,
        cardinalities_per_source: Mapping[str, int],
    ) -> None:
        super().__init__(field_name, embedding_dim, cardinalities_per_source)

        self.register_buffer("_dtype_probe", torch.empty(0), persistent=False)

    def forward(self, x_long: torch.Tensor, source_name: str | None = None) -> torch.Tensor:
        selected = self._select_invalid(x_long, source_name)

        return F.one_hot(selected, num_classes=self.n_slots).to(self._dtype_probe.dtype)
