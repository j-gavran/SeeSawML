from typing import Any

import numpy as np
import torch
from einops import rearrange
from torch import nn

from seesaw.models.activations import get_activation


class RearrangedLinear(nn.Module):
    def __init__(self, dim: int, num_numerical_types: int) -> None:
        super().__init__()
        self.weights = nn.Parameter(torch.randn(num_numerical_types, dim))
        self.biases = nn.Parameter(torch.randn(num_numerical_types, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = rearrange(x, "b n -> b n 1")
        return x * self.weights + self.biases


class NumericalEmbedder(nn.Module):
    def __init__(
        self,
        num_features: int,
        embedding_dim: int,
        embedding_reduction: str | None = None,
        embedding_bias: bool = False,
        input_dim: int = 1,
        act: str | None = None,
        layernorm: bool = False,
        dropout: float = 0.0,
    ) -> None:
        """Numerical embedding layer for numerical features.

        Parameters
        ----------
        num_features : int
            Number of numerical features.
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
        single_embedding: If True, all numerical features are embedded in a single embedding layer.
        sum_embedding: If True, embeddings are summed.
        reshape_embedding: If True, embeddings are reshaped to a tensor of shape (B, L * D), where B is the batch size,
            L is the number of numerical features, and D is the embedding dimension.
        none: If None, no embedding reduction is applied and each numerical feature is embedded separately.
        """
        super().__init__()
        self.num_features = num_features
        self.input_dim = input_dim
        self.embedding_reduction = embedding_reduction

        self.reshape_embedding, self.single_embedding = False, False
        self.sum_embedding, self.mean_embedding = False, False

        if embedding_reduction == "single":
            self.single_embedding = True
            if input_dim != 1:
                raise ValueError("Single embedding reduction requires input_dim to be 1.")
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

        self.embeddings = nn.ModuleList()
        if self.single_embedding:
            self.embeddings.append(RearrangedLinear(embedding_dim, num_features))
        else:
            for _ in range(num_features):
                self.embeddings.append(nn.Linear(input_dim, embedding_dim, bias=embedding_bias))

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
            raise ValueError("Post-embeddings are not supported with linear or sum embedding reductions!")

    def forward(self, x: torch.Tensor):
        if self.single_embedding:
            return self.embeddings[0](x)

        n_embeddings = []
        for i in range(self.num_features):
            if self.input_dim > 1:
                x_in = x[:, i, :]
            else:
                x_in = x[:, i].unsqueeze(dim=-1)

            column_embedding = self.embeddings[i](x_in)
            n_embeddings.append(column_embedding)

        embeddings = torch.stack(n_embeddings, dim=1)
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


def setup_numer_embeddings(
    numer_idx: np.ndarray,
    embedding_dim: int,
    numer_embedding_config_dct: dict[str, Any] | None = None,
    valid_reductions: list[str | None] | None = None,
) -> NumericalEmbedder | None:
    has_numer = len(numer_idx) > 0

    if not has_numer:
        numer_embedding = None
    elif has_numer and numer_embedding_config_dct is not None:
        embedding_reduction = numer_embedding_config_dct.get("embedding_reduction", None)
        if valid_reductions is not None and embedding_reduction not in valid_reductions:
            raise ValueError(f"Invalid numerical embedding reduction: {embedding_reduction}!")
        numer_embedding = NumericalEmbedder(
            len(numer_idx),
            embedding_dim=embedding_dim,
            **numer_embedding_config_dct,
        )
    elif has_numer and numer_embedding_config_dct is None:
        numer_embedding = None
    else:
        raise ValueError("Something went wrong with numerical embedding setup!")

    return numer_embedding
