from typing import Any

import numpy as np
import torch
from einops import rearrange
from torch import nn

from seesawml.models.embeddings.ple import LearnablePiecewiseEncodingLayer, QuantilePiecewiseEncodingLayer
from seesawml.models.layers import FeatureWiseLinear
from seesawml.models.transformers.norms import select_norm


class FlatNumEmbeddingModel(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_numerical_types: int,
        feature_wise_linear: bool = False,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.bias = bias

        if feature_wise_linear:
            self.per_feature = True

            self.features_linear = FeatureWiseLinear(num_numerical_types, embedding_dim, bias=bias)
        else:
            self.per_feature = False

            self.weights = nn.Parameter(torch.empty(num_numerical_types, embedding_dim))
            if self.bias:
                self.biases = nn.Parameter(torch.empty(num_numerical_types, embedding_dim))

            self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weights, mean=0.0, std=0.02)

        if self.bias:
            nn.init.zeros_(self.biases)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.per_feature:
            return self.features_linear(x)

        x = rearrange(x, "b n -> b n 1")

        if self.bias:
            return x * self.weights + self.biases
        else:
            return x * self.weights


class FlatPLENumEmbeddingModel(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_numerical_types: int,
        ple_dct: dict[str, Any],
        dataset_key: str | None = None,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.bias = bias

        learn_bins = ple_dct.get("learn_bins", False)
        uniform_bins = ple_dct.get("uniform_bins", False)

        act = ple_dct.get("act", None)

        dropout = ple_dct.get("dropout", 0.0)
        self.use_dropout = True if dropout > 0.0 else False

        norm_type = ple_dct.get("norm_type", None)
        self.use_norm = norm_type is not None

        if learn_bins and uniform_bins:
            raise ValueError("Only one of learn_bins or uniform_bins can be True!")

        ples: list[nn.Module] = []

        if learn_bins or uniform_bins:
            for i in range(num_numerical_types):
                learnable_ple = LearnablePiecewiseEncodingLayer(
                    n_bins=ple_dct["n_bins"],
                    embedding_dim=embedding_dim,
                    act=act,
                    learn_bins=True if learn_bins else False,
                    bias=bias,
                )
                ples.append(learnable_ple)
        else:
            for i in range(num_numerical_types):
                quantile_ple = QuantilePiecewiseEncodingLayer(
                    ple_file_hash_str=ple_dct["ple_file_hash_str"],
                    feature_idx=i,
                    embedding_dim=embedding_dim,
                    act=act,
                    bias=bias,
                    dataset_key=dataset_key,
                )
                ples.append(quantile_ple)

        self.ple = nn.ModuleList(ples)

        if self.use_norm:
            self.norm, _ = select_norm(norm_type, embedding_dim, allowed={"LayerNorm", "RMSNorm"})

        if self.use_dropout:
            self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embeddings = [self.ple[i](x[:, i]) for i in range(x.shape[1])]
        x = torch.stack(embeddings, dim=1)

        if self.use_norm:
            x = self.norm(x)

        if self.use_dropout:
            x = self.dropout(x)

        return x


class FlatCatEmbeddingModel(nn.Module):
    def __init__(self, embedding_sizes: list[tuple[int, int]]) -> None:
        super().__init__()

        if set(emb_dim for _, emb_dim in embedding_sizes) != {embedding_sizes[0][1]}:
            raise ValueError("All embedding dimensions must be the same!")

        self.embeddings = nn.ModuleList(
            [nn.Embedding(num_categories + 1, emb_dim, padding_idx=0) for num_categories, emb_dim in embedding_sizes]
        )

    def forward(self, x_cat: torch.Tensor) -> torch.Tensor:
        x_cat = (x_cat + 1).clamp(min=0)  # [0,N-1] -> [1,N], invalid negatives -> 0 (padding)
        embedded = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        return torch.stack(embedded, dim=1)


class JaggedNumEmbeddingModel(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_numerical_types: int,
        feature_wise_linear: bool = False,
        bias: bool = True,
        norm_type: str | None = None,
    ) -> None:
        super().__init__()
        self.bias = bias
        self.use_norm = norm_type is not None

        if feature_wise_linear:
            self.per_feature = True

            self.features_linear = FeatureWiseLinear(num_numerical_types, embedding_dim, bias=bias)
        else:
            self.per_feature = False

            self.weights = nn.Parameter(torch.empty(num_numerical_types, embedding_dim))
            if self.bias:
                self.biases = nn.Parameter(torch.empty(num_numerical_types, embedding_dim))

            self.reset_parameters()

        if self.use_norm:
            self.norm, _ = select_norm(norm_type, embedding_dim, allowed={"LayerNorm", "RMSNorm"})

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weights, mean=0.0, std=0.02)

        if self.bias:
            nn.init.zeros_(self.biases)

    def forward(self, x_num: torch.Tensor) -> torch.Tensor:
        """Forward for padded input.

        Input: (batch_size, n_objects, features)
        Output: (batch_size, n_objects, features, embed_dim).

        """
        x: torch.Tensor

        if self.per_feature:
            x = self.features_linear(x_num)
        else:
            x = rearrange(x_num, "b o f -> b o f 1")

            if self.bias:
                x = x * self.weights + self.biases
            else:
                x = x * self.weights

        if self.use_norm:
            x = self.norm(x)

        return x

    def varlen_forward(self, x_num: torch.Tensor) -> torch.Tensor:
        """Forward for varlen (no padding).

        Input: (n_tokens, features)
        Output: (n_tokens, features, embed_dim)

        """
        x: torch.Tensor

        if self.per_feature:
            x = self.features_linear(x_num)
        else:
            x = x_num.unsqueeze(-1)  # (n_tokens, f, 1)

            if self.bias:
                x = x * self.weights + self.biases
            else:
                x = x * self.weights

        if self.use_norm:
            x = self.norm(x)

        return x


class JaggedPLENumEmbeddingModel(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_numerical_types: int,
        ple_dct: dict[str, Any],
        dataset_key: str | None = None,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.bias = bias

        learn_bins = ple_dct.get("learn_bins", False)
        uniform_bins = ple_dct.get("uniform_bins", False)

        act = ple_dct.get("act", None)

        dropout = ple_dct.get("dropout", 0.0)
        self.use_dropout = True if dropout > 0.0 else False

        norm_type = ple_dct.get("norm_type", None)
        self.use_norm = norm_type is not None

        if learn_bins and uniform_bins:
            raise ValueError("Only one of learn_bins or uniform_bins can be True!")

        ples: list[nn.Module] = []

        if learn_bins or uniform_bins:
            for i in range(num_numerical_types):
                learnable_ple = LearnablePiecewiseEncodingLayer(
                    n_bins=ple_dct["n_bins"],
                    embedding_dim=embedding_dim,
                    act=act,
                    learn_bins=True if learn_bins else False,
                    bias=bias,
                )
                ples.append(learnable_ple)
        else:
            for i in range(num_numerical_types):
                quantile_ple = QuantilePiecewiseEncodingLayer(
                    ple_file_hash_str=ple_dct["ple_file_hash_str"],
                    feature_idx=i,
                    embedding_dim=embedding_dim,
                    act=act,
                    bias=bias,
                    dataset_key=dataset_key,
                )
                ples.append(quantile_ple)

        self.ple = nn.ModuleList(ples)

        if self.use_norm:
            self.norm, _ = select_norm(norm_type, embedding_dim, allowed={"LayerNorm", "RMSNorm"})

        if self.use_dropout:
            self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_value: torch.Tensor | None = None) -> torch.Tensor:
        embeddings = []
        for i in range(x.shape[2]):
            x_f = rearrange(x[:, :, i], "b o -> (b o)")
            emb = self.ple[i](x_f, pad_value)
            emb = rearrange(emb, "(b o) d -> b o d", b=x.shape[0], o=x.shape[1])
            embeddings.append(emb)

        x = torch.stack(embeddings, dim=2)

        if self.use_norm:
            x = self.norm(x)

        if self.use_dropout:
            x = self.dropout(x)

        return x

    def varlen_forward(self, x: torch.Tensor) -> torch.Tensor:
        embeddings = []
        for i in range(x.shape[1]):
            emb = self.ple[i](x[:, i])  # (n_tokens,) -> (n_tokens, embed_dim), no pad_value
            embeddings.append(emb)

        x = torch.stack(embeddings, dim=1)  # (n_tokens, features, embed_dim)

        if self.use_norm:
            x = self.norm(x)

        if self.use_dropout:
            x = self.dropout(x)

        return x


class JaggedCatEmbeddingModel(nn.Module):
    def __init__(
        self,
        num_categories: np.ndarray,
        embedding_dim: int,
        pad_token: int | None = None,
        norm_type: str | None = None,
    ) -> None:
        super().__init__()
        self.pad_token = pad_token
        self.embedding_dim = embedding_dim
        self.use_norm = norm_type is not None

        self.embeddings = nn.ModuleList(
            [nn.Embedding(int(n_cat) + 1, embedding_dim, padding_idx=0) for n_cat in num_categories.ravel()],
        )

        if self.use_norm:
            self.norm, _ = select_norm(norm_type, embedding_dim, allowed={"LayerNorm", "RMSNorm"})

    def forward(self, x_cat: torch.Tensor) -> torch.Tensor:
        if len(self.embeddings) == 0:
            # no categorical features: return (B, N, 0, D) so downstream dim-2 concat is a no-op.
            b, n = x_cat.shape[:2]
            return x_cat.new_zeros(b, n, 0, self.embedding_dim)

        # [0, N-1] -> [1, N], negatives -> 0 (padding_idx)
        shifted = (x_cat + 1).clamp(min=0)

        if self.pad_token is not None:
            pad_mask = x_cat == self.pad_token
            x_cat = torch.where(pad_mask, torch.zeros_like(shifted), shifted)
        else:
            x_cat = shifted

        embedded = [emb(x_cat[:, :, i]) for i, emb in enumerate(self.embeddings)]

        x = torch.stack(embedded, dim=2)

        if self.use_norm:
            x = self.norm(x)

        return x

    def varlen_forward(self, x_cat: torch.Tensor) -> torch.Tensor:
        shifted = (x_cat + 1).clamp(min=0)

        embedded = [emb(shifted[:, i]) for i, emb in enumerate(self.embeddings)]

        x = torch.stack(embedded, dim=1)  # (n_tokens, features, embed_dim)

        if self.use_norm:
            x = self.norm(x)

        return x


class JaggedIdentityEmbedder(nn.Module):
    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Use unsqueeze instead of rearrange — einops crashes ONNX exporter on zero-size tensors
        return x.unsqueeze(-1).expand(-1, -1, -1, self.embedding_dim)

    def varlen_forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(-1).expand(-1, -1, self.embedding_dim)
