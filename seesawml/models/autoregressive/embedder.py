import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from seesawml.models.autoregressive.generation.features import combined_layouts
from seesawml.models.autoregressive.generation.tokenizer import EventTokenizer
from seesawml.models.components.ff_blocks import SwiGLUNet
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.config import VarlenTokenStream
from seesawml.training.batch import ModelInputs


class ValueEmbedding(nn.Module):
    """A learned vector of the exact values of the continuous tokens, which the bins alone would round.

    It reads the place of a value among the bins of its feature, from 0 at the first edge to 1 at the last one.
    """

    edges: torch.Tensor  # (n_features, max_bins + 1), padded with the last edge, 0 for a categorical feature
    n_bins: torch.Tensor  # (n_features,), 0 for a categorical feature
    frequencies: torch.Tensor  # (n_frequencies,)

    def __init__(self, tokenizer: EventTokenizer, dim: int, n_frequencies: int = 8) -> None:
        super().__init__()
        n_bins = [feature.n_values if feature.continuous else 0 for feature in tokenizer.features.values()]
        edges = torch.zeros(len(n_bins), max(n_bins) + 1)
        for i, feature in enumerate(tokenizer.features.values()):
            if feature.continuous:
                edges[i] = tokenizer.edges(feature.name)[-1]
                edges[i, : n_bins[i] + 1] = tokenizer.edges(feature.name)

        frequencies = 2.0 * math.pi * torch.arange(1, n_frequencies + 1, dtype=torch.float32)
        self.register_buffer("edges", edges, persistent=False)
        self.register_buffer("n_bins", torch.tensor(n_bins), persistent=False)
        self.register_buffer("frequencies", frequencies, persistent=False)

        self.proj_in = nn.Linear(2 * n_frequencies + 1, dim)
        self.feature_bias = nn.Embedding(len(n_bins), dim)
        nn.init.normal_(self.feature_bias.weight, std=0.02)

        # starts as if there were only the bins
        self.proj_out = nn.Linear(dim, dim)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, values: torch.Tensor, tokens: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """Return the sum of the vectors of every row, `(T, D)`, for the values of its tokens, `(T, C)` each.

        A categorical token and a special one have none.
        """
        n_bins = self.n_bins[features]  # (T, C)
        ordinary = tokens < n_bins
        token = torch.where(ordinary, tokens, 0)

        low, high = self.edges[features, token], self.edges[features, token + 1]
        fraction = ((values - low) / (high - low)).clamp(0.0, 1.0)
        place = torch.where(ordinary, (token + fraction) / n_bins, 0.0).unsqueeze(-1)  # (T, C, 1)

        angles = place * self.frequencies
        x = torch.cat([place, angles.sin(), angles.cos()], dim=-1)  # (T, C, 2 * n_frequencies + 1)
        x = self.proj_out(F.silu(self.proj_in(x) + self.feature_bias(features)))  # (T, C, D)
        return (x * ordinary.unsqueeze(-1)).sum(dim=1)


class TokenEmbedder(Composer):
    """Embed events as the tokens of a codebook, where a `ParticleTransformer` has its `Composer`.

    Every object is one token of the stream: the sum of the vectors of its features, which `object_blocks` residual
    SwiGLU blocks then mix. The process and the numbers of objects are tokens of their own.

    It embeds the events of all sources at once, as the sources share the codebook.
    """

    slot_feature: torch.Tensor  # (S, C)
    used: torch.Tensor  # (S, C) bool
    offsets: torch.Tensor  # (n_features,) the first row of every feature in the table

    def __init__(
        self, tokenizer: EventTokenizer, dim: int, add_cls: bool, object_blocks: int = 0, dropout: float = 0.0
    ) -> None:
        # the modalities have no module of their own
        super().__init__({name: nn.Identity() for name in tokenizer.spec.modalities}, dim, add_cls=add_cls)
        self.modality_registry = {name: i for i, name in enumerate(tokenizer.slot_types)}

        self.tokenizer = tokenizer
        self.register_buffer("slot_feature", tokenizer.slot_feature.clamp(min=0), persistent=False)
        self.register_buffer("used", tokenizer.slot_feature >= 0, persistent=False)

        sizes = torch.tensor([feature.vocab_size for feature in tokenizer.features.values()])
        self.register_buffer("offsets", sizes.cumsum(0) - sizes, persistent=False)
        self.table = nn.Embedding(int(sizes.sum()), dim)
        nn.init.normal_(self.table.weight, std=0.02)

        self.values = ValueEmbedding(tokenizer, dim)

        self.object_net = nn.ModuleList()
        for _ in range(object_blocks):
            block = SwiGLUNet(dim, mult=1.0, dropout=dropout, norm_type="RMSNorm", output_dropout=False)
            for module in block.modules():
                if isinstance(module, nn.Linear):
                    nn.init.trunc_normal_(module.weight, std=0.02)
                    nn.init.zeros_(module.bias)

            self.object_net.append(block)

    def forward(  # type: ignore[override]
        self, batches: Sequence[ModelInputs]
    ) -> tuple[VarlenTokenStream, torch.Tensor]:
        """Return the stream of the events of all `batches`, and the `TokenTable.numbers` of its tokens, `(T,)`."""
        table = self.tokenizer.encode(batches)
        n_events, n_slots = table.present.shape

        # every event has the tokens that are no objects, and at most all objects of the batch have one
        n_rows = n_events * (n_slots - sum(kind.max_count for kind in self.tokenizer.spec.kinds if not kind.per_event))
        for order in combined_layouts(batches):
            n_rows += order.perm.shape[0]

        # the tokens event by event, and filler after the last one
        rows = table.present.nonzero_static(size=n_rows, fill_value=0)  # (T, 2)
        events, slots = rows[:, 0], rows[:, 1]

        # a column without a feature reads the process, which has no value, and its vector is left out
        tokens, features = table.tokens[events, slots], self.slot_feature[slots]  # (T, C)
        x = (self.table(tokens + self.offsets[features]) * self.used[slots].unsqueeze(-1)).sum(dim=1)  # (T, D)
        x = x + self.values(table.values[events, slots], tokens, features)
        for block in self.object_net:
            x = x + block(x)

        lens = table.present.sum(dim=1)
        stream = VarlenTokenStream(
            tokens=x,
            cu_seqlens=F.pad(lens.cumsum(0), (1, 0)).to(torch.int32),
            max_seqlen=n_slots,
            modality_ids=self.tokenizer.slot_type[slots],
            side=self._build_side(batches[0], n_events, x.device),
        )
        return stream, table.numbers[events, slots]
