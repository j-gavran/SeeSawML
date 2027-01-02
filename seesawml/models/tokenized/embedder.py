import math
from collections.abc import Sequence
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn

from seesawml.models.components.ff_blocks import SwiGLUNet
from seesawml.models.embeddings.composer import Composer
from seesawml.models.tokenized.codebook import Codebook
from seesawml.models.tokenized.features import TokenSpec, read_features
from seesawml.training.batch import ModelInputs


class CategoryTokens(nn.Module):
    """The tokens of a categorical feature: one for each value of the codebook, and a last one for any other value.

    With the categories `[0, 1, 5]`, the value 5 has the token 2, and the values 3 and NaN have the token 3.
    """

    categories: torch.Tensor  # (n_values,) sorted

    def __init__(self, categories: Sequence[int], dim: int) -> None:
        super().__init__()
        self.n_values = len(categories)
        self.register_buffer("categories", torch.tensor(categories, dtype=torch.long), persistent=False)

        self.table = nn.Embedding(self.n_values + 1, dim)
        nn.init.normal_(self.table.weight, std=0.02)

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Return the token of every value of `x`."""
        token = torch.bucketize(x.long(), self.categories).clamp(max=self.n_values - 1)
        return torch.where(self.categories[token] == x, token, self.n_values)


class BinTokens(nn.Module):
    """The tokens of a continuous feature: one for each bin of the codebook, and a last one for NaN and infinity.

    With the edges `[20, 50, 100]`, the value 30 has the token 0, the values 60 and 500 have the token 1, and NaN has
    the token 2.
    """

    edges: torch.Tensor  # (n_bins + 1,) increasing

    def __init__(self, edges: Sequence[float], dim: int) -> None:
        super().__init__()
        self.n_bins = len(edges) - 1
        self.register_buffer("edges", torch.tensor(edges, dtype=torch.float32), persistent=False)

        self.table = nn.Embedding(self.n_bins + 1, dim)
        nn.init.normal_(self.table.weight, std=0.02)

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Return the token of every value of `x`. A value beyond the edges is in the first or in the last bin."""
        token = torch.bucketize(x, self.edges[1:-1], right=True)
        return torch.where(torch.isfinite(x), token, self.n_bins)

    def place(self, x: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
        """Return where every value is among the bins: 0 at the first edge, 1 at the last one, and NaN for none."""
        bins = token.clamp(max=self.n_bins - 1)
        low, high = self.edges[bins], self.edges[bins + 1]
        place = (bins + ((x - low) / (high - low)).clamp(0.0, 1.0)) / self.n_bins
        return torch.where(token < self.n_bins, place, math.nan)


class ValueEmbedding(nn.Module):
    """A small network for the exact values of the continuous features, which their bins alone would round.

    It reads the place of a value among the bins of its feature. All features share it, and each has a bias of its own.
    """

    frequencies: torch.Tensor  # (n_frequencies,)

    def __init__(self, features: Sequence[str], dim: int, n_frequencies: int = 8) -> None:
        super().__init__()
        frequencies = 2.0 * math.pi * torch.arange(1, n_frequencies + 1, dtype=torch.float32)
        self.register_buffer("frequencies", frequencies, persistent=False)

        self.proj_in = nn.Linear(2 * n_frequencies + 1, dim)
        self.bias = nn.ParameterDict({name: 0.02 * torch.randn(dim) for name in features})

        # starts as if there were only the bins
        self.proj_out = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.proj_out.weight)

    def forward(self, places: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return one vector per object, `(T, D)`, from `BinTokens.place` of its features, `(T,)` each."""
        place = torch.stack(list(places.values()), dim=1).unsqueeze(-1)  # (T, C, 1)
        known = torch.isfinite(place)
        place = torch.where(known, place, 0.0)

        angles = place * self.frequencies
        x = self.proj_in(torch.cat([place, angles.sin(), angles.cos()], dim=-1))  # (T, C, D)
        x = F.silu(x + torch.stack([self.bias[name] for name in places]))

        return self.proj_out((x * known).sum(dim=1))


class TokenEmbedder(Composer):
    """The composer of a `TokenizedParticleTransformer`, which embeds the objects as tokens of the codebook.

    The vector of an object is the sum of the vectors of its tokens, one per feature, and of the vector of its exact
    values. Then `object_blocks` residual SwiGLU blocks mix the features.

    Only the embedding of a modality differs from `Composer`. It packs the objects event by event in the same way, and
    a kind with one object per event becomes a side token.
    """

    def __init__(
        self,
        spec: TokenSpec,
        codebook: Codebook,
        dim: int,
        add_cls: bool,
        object_blocks: int = 0,
        dropout: float = 0.0,
    ) -> None:
        # the modalities have no embedder of their own, see `_embed`
        super().__init__({name: nn.Identity() for name in spec.modalities}, dim, add_cls=add_cls)

        self.kinds = spec.modalities  # the kind of every modality
        self.main_names = [name for name, kind in self.kinds.items() if not kind.per_event]
        self.side_names = [name for name, kind in self.kinds.items() if kind.per_event]
        self._n_side_per_embedder = dict.fromkeys(self.side_names, 1)  # one token each

        self.features = nn.ModuleDict()  # by the names in the codebook, for example `jet_pt`
        continuous: list[str] = []
        for kind in spec.kinds:
            for feature in kind.features:
                name = f"{kind.name}_{feature}"
                if feature in kind.categorical:
                    self.features[name] = CategoryTokens(codebook.categories[name], dim)
                else:
                    self.features[name] = BinTokens(codebook.edges[name], dim)
                    continuous.append(name)

        self.values = ValueEmbedding(continuous, dim)

        self.object_net = nn.ModuleList()
        for _ in range(object_blocks):
            block = SwiGLUNet(dim, mult=1.0, dropout=dropout, norm_type="RMSNorm", output_dropout=False)
            for module in block.modules():
                if isinstance(module, nn.Linear):
                    nn.init.trunc_normal_(module.weight, std=0.02)
                    nn.init.zeros_(module.bias)

            self.object_net.append(block)

    def input_fields(self, name: str) -> set[str]:
        """Return the fields that the tokens of a modality are made of."""
        kind = self.kinds[name]
        return {kind.modalities[name][feature] for feature in kind.fields}

    def _embed(self, name: str, batch: ModelInputs) -> torch.Tensor:
        """Return one vector per object of a modality, `(T, D)`, or `(B, 1, D)` with one object per event."""
        kind = self.kinds[name]

        vectors: list[torch.Tensor] = []  # what is summed to the vector of an object, (T, D) per feature
        places: dict[str, torch.Tensor] = {}  # feature -> its exact values as places among the bins, 0 to 1, (T,)

        for feature, values in read_features(batch, kind, name).items():
            key = f"{kind.name}_{feature}"
            module = cast(CategoryTokens | BinTokens, self.features[key])

            token = module.tokens(values)
            vectors.append(module.table(token))
            if isinstance(module, BinTokens):
                places[key] = module.place(values, token)

        if places:
            vectors.append(self.values(places))

        # an object is the sum of its vectors, and the blocks mix what is in it
        x = sum(vectors[1:], start=vectors[0])
        for block in self.object_net:
            x = x + block(x)

        return x.unsqueeze(1) if kind.per_event else x
