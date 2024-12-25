import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import einsum, nn

from seesaw.fakes.models.activations import GeGLU


class FTFeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * mult * 2),
            GeGLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mult, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int = 8, dim_head: int = 64, dropout: float = 0.0) -> None:
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head**-0.5

        self.norm = nn.LayerNorm(dim)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.heads

        x = self.norm(x)

        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=h), (q, k, v))
        q = q * self.scale

        sim = einsum("b h i d, b h j d -> b h i j", q, k)

        attn = sim.softmax(dim=-1)
        dropped_attn = self.dropout(attn)

        out = einsum("b h i j, b h j d -> b h i d", dropped_attn, v)
        out = rearrange(out, "b h n d -> b n (h d)", h=h)
        out = self.to_out(out)

        return out, attn


class Transformer(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        heads: int,
        dim_head: int,
        attn_dropout: float,
        ff_dropout: float,
        mult: int = 4,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList([])

        for _ in range(depth):
            att = Attention(dim, heads=heads, dim_head=dim_head, dropout=attn_dropout)
            ff = FTFeedForward(dim, mult=mult, dropout=ff_dropout)
            self.layers.append(nn.ModuleList([att, ff]))

    def forward(self, x: torch.Tensor, return_attn: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        post_softmax_attns = []

        for attn, ff in self.layers:
            attn_out, post_softmax_attn = attn(x)

            if return_attn:
                post_softmax_attns.append(post_softmax_attn)

            x = attn_out + x
            x = ff(x) + x

        if not return_attn:
            return x

        return x, torch.stack(post_softmax_attns)


class NumericalEmbedder(nn.Module):
    def __init__(self, dim: int, num_numerical_types: int) -> None:
        super().__init__()
        self.weights = nn.Parameter(torch.randn(num_numerical_types, dim))
        self.biases = nn.Parameter(torch.randn(num_numerical_types, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = rearrange(x, "b n -> b n 1")
        return x * self.weights + self.biases


class FTTransformer(nn.Module):
    def __init__(
        self,
        categories: list[int],
        x_categ_idx: torch.Tensor | None,
        x_numer_idx: torch.Tensor | None,
        embedding_dim: int = 32,
        transformer_depth: int = 6,
        ff_hidden_mult: int = 4,
        heads: int = 8,
        dim_head: int = 16,
        dim_out: int = 1,
        attn_dropout: float = 0.0,
        ff_dropout: float = 0.0,
    ) -> None:
        """Feature Tokenizer Transformer model.

        Revisiting Deep Learning Models for Tabular Data: https://arxiv.org/abs/2106.11959.

        Code adapted from: https://github.com/lucidrains/tab-transformer-pytorch.

        Parameters
        ----------
        categories : list[int]
            List containing the number of unique values within each category.
        x_categ_idx : torch.Tensor | None
            Indices for categorical features. If None, no categorical features are used.
        x_numer_idx : torch.Tensor | None
            Indices for numerical features. If None, no numerical features are used.
        embedding_dim : int
            Embedding dimension, paper set at 32.
        transformer_depth : int
            Number of transformer blocks, paper recommended 6.
        ff_hidden_mult : int
            Feed forward hidden layer dimension multiplier, by default 4.
        heads : int
            Attention heads, paper recommends 8.
        dim_head : int, optional
            Dimension of the head, by default 16.
        dim_out : int, optional
            Binary prediction, but could be anything, by default 1.
        num_special_tokens : int, optional
            _description_, by default 2
        attn_dropout : float, optional
            Post-attention dropout, by default 0.0.
        ff_dropout : float, optional
            Feed forward dropout, by default 0.0.
        """
        super().__init__()

        if x_numer_idx is None:
            self.num_continuous = 0
        else:
            self.num_continuous = len(x_numer_idx)

        self.num_categories = len(categories)
        self.num_unique_categories = sum(categories)

        if not all(map(lambda n: n > 0, categories)):
            raise ValueError("Categories must be a list of positive integers.")

        if not len(categories) + self.num_continuous > 0:
            raise ValueError("You must have at least one continuous or categorical feature.")

        if self.num_categories == 0 and x_categ_idx is not None:
            raise ValueError("You passed in categorical indices but no categories.")

        if x_categ_idx is None and self.num_categories > 0:
            raise ValueError("You passed in categories but no categorical indices.")

        if x_categ_idx is not None and self.num_categories != len(x_categ_idx):
            raise ValueError("Number of categories must match the number of passed in categorical indices.")

        # store indices for categorical and numerical features
        self.x_categ_idx = x_categ_idx
        self.x_numer_idx = x_numer_idx

        # categories related calculations
        num_special_tokens = 2

        # create category embeddings table
        total_tokens = self.num_unique_categories + num_special_tokens

        # for automatically offsetting unique category ids to the correct position in the categories embedding table
        if self.num_unique_categories > 0:
            categories_offset = F.pad(torch.tensor(list(categories)), (1, 0), value=num_special_tokens)
            categories_offset = categories_offset.cumsum(dim=-1)[:-1]
            self.register_buffer("categories_offset", categories_offset)

            # categorical embedding
            self.categorical_embeds = nn.Embedding(total_tokens, embedding_dim)

        if self.num_continuous > 0:
            self.numerical_embedder = NumericalEmbedder(embedding_dim, self.num_continuous)

        # cls token
        self.cls_token = nn.Parameter(torch.randn(1, 1, embedding_dim))

        # transformer
        self.transformer = Transformer(
            dim=embedding_dim,
            depth=transformer_depth,
            heads=heads,
            dim_head=dim_head,
            attn_dropout=attn_dropout,
            ff_dropout=ff_dropout,
            mult=ff_hidden_mult,
        )

        # to logits
        self.to_logits = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, dim_out),
        )

    def forward(self, x: torch.Tensor, return_attn: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.x_categ_idx is not None:
            x_categ = x[:, self.x_categ_idx]
            x_categ = x_categ.to(torch.int64)

        if self.x_numer_idx is not None:
            x_numer = x[:, self.x_numer_idx]

        xs: list[torch.Tensor] = []

        if self.num_categories > 0:
            x_categ = x_categ + self.categories_offset
            x_categ = self.categorical_embeds(x_categ)
            xs.append(x_categ)

        # add numerically embedded tokens
        if self.num_continuous > 0:
            x_numer = self.numerical_embedder(x_numer)
            xs.append(x_numer)

        # concat categorical and numerical
        x = torch.cat(xs, dim=1)

        # append cls tokens
        b = x.shape[0]
        cls_tokens = repeat(self.cls_token, "1 1 d -> b 1 d", b=b)
        x = torch.cat((cls_tokens, x), dim=1)

        # attend
        x, attns = self.transformer(x, return_attn=True)

        # get cls token
        x = x[:, 0]

        # out in the paper is linear(relu(ln(cls)))
        logits = self.to_logits(x)

        if not return_attn:
            return logits

        return logits, attns


if __name__ == "__main__":
    x_categ = torch.randint(0, 5, (1, 5))
    x_numer = torch.randn(1, 10)

    x = torch.hstack([x_categ, x_numer]).to(torch.float32)

    x_categ_idx = torch.arange(x_categ.shape[1]).to(torch.long)
    x_numer_idx = torch.arange(x_categ.shape[1], x_categ.shape[1] + x_numer.shape[1]).to(torch.int64)

    model = FTTransformer(
        categories=[10, 5, 6, 5, 8],
        x_categ_idx=x_categ_idx,
        x_numer_idx=x_numer_idx,
        embedding_dim=32,
        dim_out=1,
        transformer_depth=6,
        heads=8,
        attn_dropout=0.1,
        ff_dropout=0.1,
    )

    pred = model(x)  # (1, 1)
