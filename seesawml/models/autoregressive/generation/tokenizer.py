from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from seesawml.models.autoregressive.generation.features import (
    TYPE,
    TokenSpec,
    count_name,
    event_features,
    feature_name,
)
from seesawml.training.batch import ModelInputs

PROCESS = "process"


@dataclass(frozen=True)
class Codebook:
    """The tokens of every feature, as `seesawml codebook` fits them.

    `edges` holds the increasing bin edges of a continuous feature, for example of `jet_pt`. `categories` holds the
    sorted values of a categorical feature and of a number of objects, for example of `n_jet`.
    """

    edges: dict[str, list[float]]
    categories: dict[str, list[int]]

    def to_dict(self) -> dict[str, Any]:
        """Return plain Python containers, as the backbone config and the checkpoint keep them."""
        return asdict(self)

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any]) -> Codebook:
        """Read a codebook from the backbone config or from the file of `seesawml codebook`."""
        edges: dict[str, list[float]] = {}
        for name, values in cfg["edges"].items():
            edges[str(name)] = [float(value) for value in values]

        categories: dict[str, list[int]] = {}
        for name, values in cfg["categories"].items():
            categories[str(name)] = [int(value) for value in values]

        return cls(edges=edges, categories=categories)


@dataclass(frozen=True)
class TokenFeature:
    """One feature of the tokens. Its `n_values` tokens are followed by `invalid` and `null`."""

    name: str
    n_values: int
    continuous: bool

    @property
    def invalid(self) -> int:
        """Return the token of a value that is not finite, or that the codebook does not know."""
        return self.n_values

    @property
    def null(self) -> int:
        """Return the token of a value that is not given, such as the process in the classification."""
        return self.n_values + 1

    @property
    def vocab_size(self) -> int:
        """Return the number of tokens with the two special ones."""
        return self.n_values + 2


@dataclass
class TokenTable:
    """The tokens of `B` events in `S` slots, with up to `C` features each.

    `EventTokenizer.slot_feature` says which feature a column of a slot holds. Columns without a feature, and slots
    without an object, hold no meaningful token.

    Attributes
    ----------
    tokens : torch.Tensor
        `(B, S, C)` long.
    values : torch.Tensor
        The exact values of the tokens in the standard frame, `(B, S, C)` float32.
    present : torch.Tensor
        Whether the slot holds something in the event, `(B, S)` bool.
    numbers : torch.Tensor
        `ObjectTable.numbers` of the object in the slot, `(B, S)` long, -1 for a slot without one.
    """

    tokens: torch.Tensor
    values: torch.Tensor
    present: torch.Tensor
    numbers: torch.Tensor


class EventTokenizer(nn.Module):
    """Turn the events of a batch into tokens with a codebook.

    The slots of an event are the process, the numbers of objects, then the objects of every kind in the order of the
    `tokens` block, for example `process, n_jet, lep, lep, jet, jet, jet, met`.

    Parameters
    ----------
    spec : TokenSpec
        The `tokens` block of the backbone config.
    codebook : Codebook
        The bins and categories that `seesawml codebook` fitted.
    n_processes : int
        Number of processes.
    """

    slot_feature: torch.Tensor  # (S, C) the place of the feature in `features`, -1 for a column without one
    slot_type: torch.Tensor  # (S,) index into `slot_types`

    def __init__(self, spec: TokenSpec, codebook: Codebook, n_processes: int) -> None:
        super().__init__()
        self.spec = spec
        self.features = {PROCESS: TokenFeature(PROCESS, n_processes, continuous=False)}

        types: list[str] = [PROCESS]
        slots: list[list[int]] = [[0]]
        for kind in spec.kinds:
            if kind.count_token:
                name = count_name(kind.name)
                types.append(name)
                slots.append([self._add_categories(name, codebook.categories[name])])

        for kind in spec.kinds:
            columns: list[int] = []
            for feature in kind.features:
                name = feature_name(kind.name, feature)
                if kind.is_continuous(feature):
                    columns.append(self._add_edges(name, codebook.edges[name]))
                elif feature == TYPE:
                    columns.append(self._add_categories(name, range(len(kind.sources))))
                else:
                    columns.append(self._add_categories(name, codebook.categories[name]))

            for rank in range(kind.max_count):
                types.append(kind.name)
                slots.append(list(columns))
                if kind.name == spec.frame and rank == 0:
                    slots[-1][kind.features.index("phi")] = -1  # always 0

        self.slot_types = list(dict.fromkeys(types))
        self.n_slots = len(slots)
        self.n_columns = max(len(columns) for columns in slots)

        slot_feature = torch.full((self.n_slots, self.n_columns), -1)
        for s, columns in enumerate(slots):
            slot_feature[s, : len(columns)] = torch.tensor(columns)

        slot_type = torch.tensor([self.slot_types.index(name) for name in types])
        self.register_buffer("slot_feature", slot_feature, persistent=False)
        self.register_buffer("slot_type", slot_type, persistent=False)

    def _add_edges(self, name: str, edges: Sequence[float]) -> int:
        """Add a continuous feature and return its place in `features`."""
        self.register_buffer(f"edges_{name}", torch.tensor(edges, dtype=torch.float32), persistent=False)
        self.features[name] = TokenFeature(name, len(edges) - 1, continuous=True)
        return len(self.features) - 1

    def _add_categories(self, name: str, categories: Sequence[int]) -> int:
        """Add a categorical feature and return its place in `features`."""
        self.register_buffer(f"categories_{name}", torch.tensor(list(categories), dtype=torch.long), persistent=False)
        self.features[name] = TokenFeature(name, len(categories), continuous=False)
        return len(self.features) - 1

    def edges(self, name: str) -> torch.Tensor:
        """Return the bin edges of a continuous feature, `(n_values + 1,)`."""
        return getattr(self, f"edges_{name}")

    def categories(self, name: str) -> torch.Tensor:
        """Return the sorted values of a categorical feature, `(n_values,)`."""
        return getattr(self, f"categories_{name}")

    def encode_values(self, feature: TokenFeature, x: torch.Tensor) -> torch.Tensor:
        """Return the tokens of the values `x` of one feature. A value beyond the last edge is in the last bin."""
        x = x.contiguous()  # `bucketize` would copy a column of a table too, with a warning
        if feature.continuous:
            tokens = torch.bucketize(x, self.edges(feature.name)[1:-1], right=True)
            return torch.where(torch.isfinite(x), tokens, feature.invalid)

        categories = self.categories(feature.name)
        tokens = torch.bucketize(x.long(), categories).clamp(max=feature.n_values - 1)
        return torch.where(categories[tokens] == x, tokens, feature.invalid)

    def encode(self, batches: Sequence[ModelInputs]) -> TokenTable:
        """Return the tokens of the events of all `batches`, one batch after the other, with the process hidden."""
        tables = event_features(batches, self.spec)
        valid = tables[self.spec.kinds[0].name].valid

        # the process and the numbers of objects are in every event, and none of them is an object
        always = torch.ones_like(valid[:, :1])  # (B, 1)
        no_number = torch.full_like(always, -1, dtype=torch.long)
        process = torch.full((valid.shape[0], 1, self.n_columns), self.features[PROCESS].null, device=valid.device)
        rows = [(process, torch.zeros_like(process, dtype=torch.float32), always, no_number)]

        for kind in self.spec.kinds:
            if kind.count_token:
                count = tables[kind.name].valid.sum(dim=1, keepdim=True)
                rows.append((*self._encode_slots({count_name(kind.name): count}), always, no_number))

        for kind in self.spec.kinds:
            table = tables[kind.name]
            columns = {feature_name(kind.name, feature): table.values[feature] for feature in kind.features}
            rows.append((*self._encode_slots(columns), table.valid, table.numbers))

        tokens, values, present, numbers = zip(*rows, strict=True)
        return TokenTable(torch.cat(tokens, 1), torch.cat(values, 1), torch.cat(present, 1), torch.cat(numbers, 1))

    def _encode_slots(self, columns: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the tokens and values of `n` slots, `(B, n, C)` each, from their features by name, `(B, n)` each."""
        tokens = [self.encode_values(self.features[name], x) for name, x in columns.items()]
        pad = (0, self.n_columns - len(columns))
        return F.pad(torch.stack(tokens, dim=-1), pad), F.pad(torch.stack(list(columns.values()), dim=-1).float(), pad)
