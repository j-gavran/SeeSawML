import math
from typing import Any

import numpy as np
import torch
from einops import rearrange
from torch import nn

from seesaw.models.activations import get_activation


class JaggedNumEmbeddingModel(nn.Module):
    def __init__(self, embedding_dim: int, num_numerical_types: int, bias: bool = True) -> None:
        super().__init__()
        self.bias = bias

        self.weights = nn.Parameter(torch.empty(num_numerical_types, embedding_dim))
        if self.bias:
            self.biases = nn.Parameter(torch.empty(num_numerical_types, embedding_dim))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        torch.nn.init.kaiming_uniform_(self.weights, a=math.sqrt(5))

        if self.bias:
            fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(self.weights)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            torch.nn.init.uniform_(self.biases, -bound, bound)

    def forward(self, x_num: torch.Tensor) -> torch.Tensor:
        x = rearrange(x_num, "b o f -> b o f 1")

        if self.bias:
            return x * self.weights + self.biases
        else:
            return x * self.weights


class JaggedCatEmbeddingModel(nn.Module):
    def __init__(self, embedding_sizes: list[tuple[int, int]]) -> None:
        super().__init__()

        if set(emb_dim for _, emb_dim in embedding_sizes) != {embedding_sizes[0][1]}:
            raise ValueError("All embedding dimensions must be the same!")

        self.embeddings = nn.ModuleList(
            [nn.Embedding(num_categories, emb_dim) for num_categories, emb_dim in embedding_sizes]
        )

    def forward(self, x_cat: torch.Tensor) -> torch.Tensor:
        embedded = [emb(x_cat[:, :, i]) for i, emb in enumerate(self.embeddings)]
        return torch.stack(embedded, dim=2)


class IdentityEmbedder(nn.Module):
    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rearrange(x, "b o f -> b o f 1").expand(-1, -1, -1, self.embedding_dim)


class JaggedPreprocessor(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        numer_idx: dict[str, np.ndarray],
        categ_idx: dict[str, np.ndarray],
        categories: dict[str, np.ndarray],
        numer_padding_tokens: dict[str, float | None],
        categ_padding_tokens: dict[str, int | None],
        object_dimensions: dict[str, int],
        post_embeddings_dct: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self._setup_numer_categ_indices(numer_idx, categ_idx)
        self._setup_padding_tokens(numer_padding_tokens, categ_padding_tokens)

        self._setup_embeddings(embedding_dim, numer_idx, categories)
        self._setup_post_embeddings(embedding_dim, post_embeddings_dct)
        self._setup_object_projections(embedding_dim, object_dimensions, numer_idx, categ_idx)

    def _setup_numer_categ_indices(self, numer_idx: dict[str, np.ndarray], categ_idx: dict[str, np.ndarray]) -> None:
        numer_jagged_idx: list[np.ndarray | None] = []
        categ_jagged_idx: list[np.ndarray | None] = []

        for key in numer_idx:
            if key == "events":
                continue

            numer_idx_key = numer_idx[key]
            if len(numer_idx_key) > 0:
                numer_jagged_idx.append(numer_idx_key)
            else:
                numer_jagged_idx.append(None)

        for key in categ_idx:
            if key == "events":
                continue

            categ_idx_key = categ_idx[key]
            if len(categ_idx_key) > 0:
                categ_jagged_idx.append(categ_idx_key)
            else:
                categ_jagged_idx.append(None)

        numer_param_jagged_idx = []
        for idx in numer_jagged_idx:
            if idx is None:
                idx = np.array([], dtype=np.int64)

            param = nn.Parameter(torch.tensor(idx, dtype=torch.int64), requires_grad=False)
            numer_param_jagged_idx.append(param)

        self.numer_jagged_idx = nn.ParameterList(numer_param_jagged_idx)

        categ_param_jagged_idx = []
        for idx in categ_jagged_idx:
            if idx is None:
                idx = np.array([], dtype=np.int64)

            param = nn.Parameter(torch.tensor(idx, dtype=torch.int64), requires_grad=False)
            categ_param_jagged_idx.append(param)

        self.categ_jagged_idx = nn.ParameterList(categ_param_jagged_idx)

    def _setup_padding_tokens(
        self,
        numer_padding_tokens: dict[str, float | None],
        categ_padding_tokens: dict[str, int | None],
    ) -> None:
        self.numer_padding_tokens = nn.ParameterList()
        for t_num in numer_padding_tokens.values():
            if t_num is None:
                numer_param_token = -1.0
            else:
                numer_param_token = t_num

            param = nn.Parameter(torch.tensor(numer_param_token, dtype=torch.float32), requires_grad=False)
            self.numer_padding_tokens.append(param)

        self.categ_padding_tokens = nn.ParameterList()
        for t_cat in categ_padding_tokens.values():
            if t_cat is None:
                categ_param_token = -1
            else:
                categ_param_token = t_cat

            param = nn.Parameter(torch.tensor(categ_param_token, dtype=torch.int64), requires_grad=False)
            self.categ_padding_tokens.append(param)

    def _setup_embeddings(
        self,
        embedding_dim: int,
        numer_idx: dict[str, np.ndarray],
        categories: dict[str, np.ndarray],
    ) -> None:
        numer_embedding_lst: list[nn.Module] = []
        for obj_name, idx in numer_idx.items():
            if obj_name == "events":
                continue

            numer_embedder: nn.Module

            if len(idx) == 0:
                numer_embedder = IdentityEmbedder(embedding_dim)
            else:
                numer_embedder = JaggedNumEmbeddingModel(embedding_dim, num_numerical_types=len(idx))

            numer_embedding_lst.append(numer_embedder)

        self.numer_jagged_embeddings = nn.ModuleList(numer_embedding_lst)

        categ_embeddings_lst: list[nn.Module] = []
        for obj_name, number_categ_arr in categories.items():
            if obj_name == "events":
                continue

            categ_embedder: nn.Module

            if number_categ_arr.shape[1] == 0:
                categ_embedder = IdentityEmbedder(embedding_dim)
                categ_embeddings_lst.append(categ_embedder)
                continue

            embedding_sizes = []

            for num_f in range(number_categ_arr.shape[1]):
                embedding_sizes.append((int(np.max(number_categ_arr[:, num_f])), embedding_dim))

            categ_embedder = JaggedCatEmbeddingModel(embedding_sizes)
            categ_embeddings_lst.append(categ_embedder)

        self.categ_jagged_embeddings = nn.ModuleList(categ_embeddings_lst)

    def _setup_object_projections(
        self,
        embedding_dim: int,
        object_dimensions: dict[str, int],
        numer_idx: dict[str, np.ndarray],
        categ_idx: dict[str, np.ndarray],
    ) -> None:
        self.object_projections = nn.ModuleList()

        for obj_name in object_dimensions:
            if obj_name not in numer_idx and obj_name not in categ_idx:
                raise ValueError(f"Object {obj_name} not found in numer_idx or categ_idx!")

            if obj_name == "events":
                continue

            if obj_name in numer_idx:
                n_numer = len(numer_idx[obj_name])
            else:
                n_numer = 0

            if obj_name in categ_idx:
                n_categ = len(categ_idx[obj_name])
            else:
                n_categ = 0

            if n_numer + n_categ == 0:
                raise ValueError(f"No features found for object {obj_name}!")

            total_in = n_numer + n_categ

            self.object_projections.append(
                nn.Sequential(
                    nn.LayerNorm(total_in * embedding_dim),
                    nn.Linear(total_in * embedding_dim, embedding_dim),
                    nn.LayerNorm(embedding_dim),
                )
            )

    def _setup_post_embeddings(self, embedding_dim: int, post_embeddings_dct: dict[str, Any] | None) -> None:
        if post_embeddings_dct is None:
            self.post_embeddings = None
            return None

        post_embeddings: list[nn.Module] = []

        post_act = post_embeddings_dct.get("act", None)
        post_layernorm = post_embeddings_dct.get("layernorm", False)
        post_dropout = post_embeddings_dct.get("dropout", 0.0)

        if post_layernorm:
            post_embeddings.append(nn.LayerNorm(embedding_dim))

        if post_act is not None:
            post_embeddings.append(get_activation(post_act))

        if post_dropout > 0.0:
            post_embeddings.append(nn.Dropout(post_dropout))

        if len(post_embeddings) == 0:
            self.post_embeddings = None
            return None

        self.post_embeddings = nn.Sequential(*post_embeddings)

    def forward(self, *Xs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        numer_jagged_embeddings: list[torch.Tensor] = []
        numer_jagged_masks: list[torch.Tensor] = []

        for i in range(len(Xs)):
            jagged_idx = self.numer_jagged_idx[i]

            x = Xs[i]
            x = x[:, :, jagged_idx]

            padding_token = self.numer_padding_tokens[i]
            mask = torch.isclose(x, padding_token).all(dim=-1)
            numer_jagged_masks.append(mask)

            embedded = self.numer_jagged_embeddings[i](x)

            numer_jagged_embeddings.append(embedded)

        categ_jagged_embeddings: list[torch.Tensor] = []
        categ_jagged_masks: list[torch.Tensor] = []

        for i in range(len(Xs)):
            jagged_idx = self.categ_jagged_idx[i]

            x = Xs[i]
            x = x[:, :, jagged_idx].to(torch.int64)

            padding_token = self.categ_padding_tokens[i]
            mask = (x == padding_token).all(dim=-1)
            categ_jagged_masks.append(mask)

            embedded = self.categ_jagged_embeddings[i](x)

            categ_jagged_embeddings.append(embedded)

        jagged_inputs: list[torch.Tensor] = []
        jagged_masks: list[torch.Tensor] = []

        for i in range(len(Xs)):
            numer_embed, categ_embed = numer_jagged_embeddings[i], categ_jagged_embeddings[i]
            numer_mask, categ_mask = numer_jagged_masks[i], categ_jagged_masks[i]

            jagged_cat = torch.cat((numer_embed, categ_embed), dim=2)
            jagged_mask = numer_mask & categ_mask

            if self.post_embeddings is not None:
                jagged_cat = self.post_embeddings(jagged_cat)

            jagged_rearranged = rearrange(jagged_cat, "b o f emb -> b o (f emb)")
            jagged_projected = self.object_projections[i](jagged_rearranged)

            jagged_inputs.append(jagged_projected)
            jagged_masks.append(jagged_mask)

        x_jagged = torch.cat(jagged_inputs, dim=1)
        x_jagged_masks = ~torch.cat(jagged_masks, dim=1)

        return x_jagged, x_jagged_masks
