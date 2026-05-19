from collections.abc import Mapping

import torch
import torch.nn as nn


class PerSourceCategoricalEmbedding(nn.Module):
    """Categorical embedding shared across sources, with per-source invalid routing.

    A single `nn.Embedding(max(cards) + 1, embedding_dim)` table backs all
    sources for this field. The trailing `+1` row is the reserved invalid /
    unseen slot (`INVALID_CATEG_TOKEN`, negatives, or values >= the source's
    own observed cardinality).

    Rationale: for fields where the integer category carries the same physical
    meaning across sources (e.g. `jet_ftag_quantile` — a quantile bin index of
    the flavour-tagging score, source-invariant by construction), sharing the
    table lets every source's gradients reinforce the same representation
    instead of training four independent random-init copies in parallel.
    Sources with a smaller observed cardinality simply never write gradients
    into the higher rows, which are still trainable by sources that do see
    those values.
    """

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

        # shared table sized by max(card) + 1, last row is the invalid slot
        self._cards: dict[str, int] = {}
        for src, card in cardinalities_per_source.items():
            self._cards[src] = int(card)

        self._max_card: int = max(self._cards.values())
        self.table = nn.Embedding(self._max_card + 1, embedding_dim)

        self._source_keys: list[str] = sorted(cardinalities_per_source.keys())

    def forward(self, x_long: torch.Tensor, source_name: str | None = None) -> torch.Tensor:
        if source_name is None:
            raise RuntimeError(
                f"Field '{self.field_name}': PerSourceCategoricalEmbedding requires `source_name=...` "
                f"to select the per-source cardinality (known: {self._source_keys})."
            )

        if source_name not in self._cards:
            raise KeyError(
                f"Field '{self.field_name}': no cardinality for source {source_name!r} (known: {self._source_keys})."
            )

        card = self._cards[source_name]
        invalid = (x_long < 0) | (x_long >= card)
        x_long = x_long.masked_fill(invalid, self._max_card)

        return self.table(x_long)
