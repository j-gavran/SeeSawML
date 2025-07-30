from typing import Any

import numpy as np
import torch
from einops import rearrange, repeat
from torch import einsum, nn

from seesaw.models.activations import GeGLU, get_activation
from seesaw.models.categ_embeddings import setup_categ_embeddings
from seesaw.models.numer_embeddings import setup_numer_embeddings
from seesaw.models.ple import PiecewiseEncodingLayer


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


class FTTransformer(nn.Module):
    def __init__(
        self,
        numer_idx: np.ndarray,
        categ_idx: np.ndarray,
        embedding_dim: int = 32,
        transformer_depth: int = 6,
        ff_hidden_mult: int = 4,
        heads: int = 8,
        dim_head: int = 16,
        dim_out: int = 1,
        attn_dropout: float = 0.0,
        ff_dropout: float = 0.0,
        act_out: str | None = None,
        categories: np.ndarray | None = None,
        numer_embedding_config_dct: dict[str, Any] | None = None,
        categ_embedding_config_dct: dict[str, Any] | None = None,
        ple_config_dct: dict[str, Any] | None = None,
    ) -> None:
        """Feature Tokenizer Transformer model.

        Revisiting Deep Learning Models for Tabular Data: https://arxiv.org/abs/2106.11959.

        Code adapted from: https://github.com/lucidrains/tab-transformer-pytorch.

        Parameters
        ----------
        numer_idx : np.ndarray
            Indices of numerical features.
        categ_idx : np.ndarray
            Indices of categorical features.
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
        act_out : str, optional
            Activation function for the output layer, by default None. If None, Identity is applied.
        categories : np.ndarray, optional
            Array of categories, by default None. If None, no categorical embeddings are used.
        numer_embedding_config_dct : dict[str, Any] | None, optional
            Configuration dictionary for numerical embeddings, by default None.
        categ_embedding_config_dct : dict[str, Any] | None, optional
            Configuration dictionary for categorical embeddings, by default None.
        ple_config_dct : dict[str, Any] | None, optional
            Configuration dictionary for Piecewise Encoding Layer, by default None. If None, no PLE is used.
        """
        super().__init__()
        self.has_numer, self.has_categ = len(numer_idx) > 0, len(categ_idx) > 0

        self.numer_idx = nn.parameter.Parameter(torch.tensor(numer_idx, dtype=torch.int64), requires_grad=False)
        self.categ_idx = nn.parameter.Parameter(torch.tensor(categ_idx, dtype=torch.int64), requires_grad=False)

        self.ple: PiecewiseEncodingLayer | None = None

        if ple_config_dct is not None:
            if not self.has_numer:
                raise ValueError("PiecewiseEncodingLayer requires numerical features!")

            if ple_config_dct.get("per_feature", False):
                ple_config_dct["num_features"] = len(numer_idx)

            ple_config_dct.pop("per_feature", None)
            self.ple = PiecewiseEncodingLayer(**ple_config_dct)

        # categorical embedding
        categorical_embedder = setup_categ_embeddings(
            categ_idx,
            categories,
            embedding_dim,
            categ_embedding_config_dct=categ_embedding_config_dct,
            valid_reductions=[None, "none", "single"],
        )

        if categorical_embedder is None and self.has_categ:
            raise ValueError("Transformer model requires categorical embeddings!")

        self.categorical_embedder = categorical_embedder

        if self.ple is not None and numer_embedding_config_dct is not None:
            numer_embedding_config_dct["input_dim"] = self.ple.bins

        # numerical embedding
        numerical_embedder = setup_numer_embeddings(
            numer_idx,
            embedding_dim,
            numer_embedding_config_dct=numer_embedding_config_dct,
            valid_reductions=[None, "none", "single"],
        )

        if numerical_embedder is None and self.has_numer:
            raise ValueError("Transformer model requires numerical embeddings!")

        self.numerical_embedder = numerical_embedder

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
        last_layer = [nn.LayerNorm(embedding_dim), nn.ReLU(), nn.Linear(embedding_dim, dim_out)]
        last_layer += [get_activation(act_out)]

        self.to_logits = nn.Sequential(*last_layer)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        if self.has_categ:
            X_categ = X[:, self.categ_idx]

        if self.has_numer:
            X_numer = X[:, self.numer_idx]

        if self.ple is not None:
            X_numer = self.ple(X_numer)

        if self.categorical_embedder is not None:
            X_categ = self.categorical_embedder(X_categ)

        if self.numerical_embedder is not None:
            X_numer = self.numerical_embedder(X_numer)

        if self.has_categ and self.has_numer:
            X = torch.cat([X_categ, X_numer], dim=1)
        elif self.has_categ:
            X = X_categ
        else:
            X = X_numer

        # append cls tokens
        b = X.shape[0]
        cls_tokens = repeat(self.cls_token, "1 1 d -> b 1 d", b=b)
        X = torch.cat((cls_tokens, X), dim=1)

        # attend
        X, _ = self.transformer(X, return_attn=True)

        # get cls token
        X = X[:, 0]

        # out in the paper is linear(relu(ln(cls)))
        logits = self.to_logits(X)

        return logits
