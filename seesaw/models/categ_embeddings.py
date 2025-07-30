from typing import Any

import numpy as np
import torch
from torch import nn

from seesaw.models.activations import get_activation


class CategoricalEmbedder(nn.Module):
    def __init__(
        self,
        num_categories: np.ndarray,
        embedding_dim: int,
        embedding_reduction: str | None = None,
        embedding_bias: bool = False,
        input_dim: int = 1,
        act: str | None = None,
        layernorm: bool = False,
        dropout: float = 0.0,
    ) -> None:
        """Embedding layer for categorical features.

        Parameters
        ----------
        num_categories : np.ndarray
            Number of categories for each categorical feature.
        embedding_dim : int
            Embedding dimension.
        embedding_reduction : str | None, optional
            Type of embedding reduction. Options are "single", "sum", "reshape", or None (no reduction), by default None.
        embedding_bias : bool, optional
            If True, the linear embedding layer will have a bias term, by default False.
        input_dim : int, optional
            Input dimension for the linear embedding layer, by default 1. This is used only if `input_dim > 1`.
        act : str, optional
            Activation function after the embedding, by default None. If None, Identity is applied.
        layernorm : bool, optional
            If True, LayerNorm is applied after the embedding, by default False.
        dropout : float, optional
            Dropout rate after the embedding, by default 0.0.

        Note
        ----
        single_embedding: If True, all categories are embedded in a single embedding layer. If False will calculate
            embeddings for each categorical feature separately (per column).
        sum_embedding: If True, embeddings are summed.
        reshape_embedding: If True, embeddings are reshaped to a tensor of shape (B, L * D), where B is the batch size,
            L is the number of categorical features, and D is the embedding dimension.
        none: If None, no embedding reduction is applied and each categorical feature is embedded separately.
        """
        super().__init__()
        self.num_categories = num_categories
        self.embedding_dim = embedding_dim
        self.embedding_reduction = embedding_reduction

        self.single_embedding, self.reshape_embedding = False, False
        self.sum_embedding, self.mean_embedding = False, False

        if embedding_reduction == "single":
            self.single_embedding = True
        elif embedding_reduction == "reshape":
            self.reshape_embedding = True
        elif embedding_reduction == "sum":
            self.sum_embedding = True
        elif embedding_reduction == "mean":
            self.mean_embedding = True
        elif embedding_reduction is None or embedding_reduction == "none":
            pass
        else:
            raise ValueError(f"Invalid embedding_reduction: {embedding_reduction}!")

        self.linear_embedding = True if input_dim > 1 else False
        self.embedding_bias = embedding_bias

        self.cat_dim = len(num_categories)

        if self.single_embedding:
            if self.linear_embedding:
                raise ValueError("Single embedding with linear embedding reduction is not supported!")

            total_tokens = np.sum(num_categories)
            self.embedding_layer = nn.Embedding(total_tokens, embedding_dim)
        else:
            column_embeddings: list[nn.Module] = []

            if self.linear_embedding:
                for _ in range(len(num_categories)):
                    column_embeddings.append(nn.Linear(input_dim, self.embedding_dim, bias=self.embedding_bias))
            else:
                for num_category in num_categories:
                    column_embeddings.append(nn.Embedding(num_category, embedding_dim))

            self.embeddings = nn.ModuleList(column_embeddings)

        post_embeddings = []

        if act is not None:
            act_func = get_activation(act)
            post_embeddings.append(act_func)

        if layernorm:
            post_embeddings.append(nn.LayerNorm(embedding_dim))

        if dropout > 0.0:
            post_embeddings.append(nn.Dropout(dropout))

        self.post_embeddings = nn.Sequential(*post_embeddings) if len(post_embeddings) > 0 else None

        if (self.single_embedding or self.sum_embedding) and self.post_embeddings is not None:
            raise ValueError("Post-embeddings are not supported with single or sum embedding reductions!")

    def forward(self, x: torch.Tensor):
        if self.single_embedding:
            return self.embedding_layer(x.to(torch.int64))

        n_embeddings = []
        for i in range(self.cat_dim):
            x_in = x[:, i].unsqueeze(dim=-1)

            if self.linear_embedding:
                x_in = x[:, i, :].to(torch.float32)
            else:
                x_in = x[:, i].to(torch.int64).unsqueeze(dim=-1)

            column_embedding = self.embeddings[i](x_in)
            n_embeddings.append(column_embedding)

        embeddings = torch.cat(n_embeddings, dim=1)
        if self.post_embeddings is not None:
            embeddings = self.post_embeddings(embeddings)

        if self.sum_embedding:
            return torch.sum(embeddings, dim=1)
        elif self.mean_embedding:
            return torch.mean(embeddings, dim=1)
        elif self.reshape_embedding:
            B, L, D = embeddings.shape
            return embeddings.reshape(B, L * D)
        else:
            return embeddings


def setup_categ_embeddings(
    categ_idx: np.ndarray,
    categories: np.ndarray | None,
    embedding_dim: int,
    categ_embedding_config_dct: dict[str, Any] | None = None,
    valid_reductions: list[str | None] | None = None,
):
    has_categ = len(categ_idx) > 0

    if has_categ and categories is None:
        categ_embedding = None
    elif not has_categ and categories is None:
        categ_embedding = None
    elif has_categ and categ_embedding_config_dct is not None:
        embedding_reduction = categ_embedding_config_dct.get("embedding_reduction", None)
        if valid_reductions is not None and embedding_reduction not in valid_reductions:
            raise ValueError(f"Invalid categorical embedding reduction: {embedding_reduction}!")
        categ_embedding = CategoricalEmbedder(
            categories,  # type: ignore
            embedding_dim=embedding_dim,
            **categ_embedding_config_dct,
        )
    elif has_categ and categ_embedding_config_dct is None:
        categ_embedding = None
    elif not has_categ and categ_embedding_config_dct is None:
        categ_embedding = None
    else:
        raise ValueError("Something went wrong with categorical embedding setup!")

    return categ_embedding
