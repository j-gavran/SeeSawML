import logging

import numpy as np
import torch
from torch import nn


class CategoricalEmbedder(nn.Module):
    def __init__(
        self,
        num_categories: np.ndarray,
        embedding_dim: int,
        single_embedding: bool = False,
        sum_embeddings: bool = True,
    ) -> None:
        """Embedding layer for categorical features.

        TODO: implement categorical feature scaling to also work properly with single embedding.

        Parameters
        ----------
        num_categories : np.ndarray
            Number of categories for each categorical feature.
        embedding_dim : int
            Embedding dimension.
        single_embedding : bool, optional
            If True, all categories are embedded in a single embedding layer, by default False. If False will calculate
            embeddings for each categorical feature separately (per column).
        sum_embeddings : bool, optional
            If True, embeddings are summed, by default True. If False, embeddings are concatenated. Only used when
            single_embedding is False.
        """
        super().__init__()
        self.num_categories = num_categories
        self.embedding_dim = embedding_dim
        self.single_embedding = single_embedding
        self.sum_embeddings = sum_embeddings

        if single_embedding:
            logging.warning("Work in progress: use column embeddings instead. Results may be wrong!")
            total_tokens = np.sum(num_categories)
            self.embedding_layer = nn.Embedding(total_tokens, embedding_dim)
        else:
            column_embeddings = []

            for num_category in num_categories:
                column_embeddings.append(nn.Embedding(num_category, embedding_dim))

            self.embeddings = nn.ModuleList(column_embeddings)

    def _single_embedding(self, x: torch.Tensor) -> torch.Tensor:
        return self.embedding_layer(x)

    def _column_embedding(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[1]

        n_embeddings = []
        for i in range(n):
            column_embedding = self.embeddings[i](x[:, i].unsqueeze(dim=-1))
            n_embeddings.append(column_embedding)

        if self.sum_embeddings:
            embeddings = torch.stack(n_embeddings, dim=0)
            return torch.sum(embeddings, dim=0)
        else:
            return torch.cat(n_embeddings, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[1]

        if n != len(self.num_categories):
            raise RuntimeError("Number of columns in X does not match the number of categories!")

        if self.single_embedding:
            return self._single_embedding(x)
        else:
            return self._column_embedding(x)
