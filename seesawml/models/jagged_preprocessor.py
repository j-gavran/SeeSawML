import logging
from typing import Any

import numpy as np
import torch
from einops import rearrange
from einops.layers.torch import Rearrange
from f9columnar.ml.nn_scalers import NNDatasetScaler
from f9columnar.utils.helpers import INVALID_CATEG_TOKEN
from torch import nn

from seesawml.models.activations import get_activation
from seesawml.models.layers import FeatureWiseLinear, MeanPoolingLayer
from seesawml.models.masked_batchnorm import MaskedBatchNorm1d
from seesawml.models.ple import LearnablePiecewiseEncodingLayer, QuantilePiecewiseEncodingLayer
from seesawml.models.transformers.norms import select_norm


class JaggedNumEmbeddingModel(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_numerical_types: int,
        feature_wise_linear: bool = False,
        bias: bool = True,
        use_layernorm: bool = False,
    ) -> None:
        super().__init__()
        self.bias = bias
        self.use_layernorm = use_layernorm

        if feature_wise_linear:
            self.per_feature = True

            self.features_linear = FeatureWiseLinear(num_numerical_types, embedding_dim, bias=bias)
        else:
            self.per_feature = False

            self.weights = nn.Parameter(torch.empty(num_numerical_types, embedding_dim))
            if self.bias:
                self.biases = nn.Parameter(torch.empty(num_numerical_types, embedding_dim))

            self.reset_parameters()

        if self.use_layernorm:
            self.norm = nn.LayerNorm(embedding_dim)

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

        if self.use_layernorm:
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

        if self.use_layernorm:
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
        self.use_layernorm = ple_dct.get("layernorm", False)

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

        if self.use_layernorm:
            self.norm = nn.LayerNorm(embedding_dim)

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

        if self.use_layernorm:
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

        if self.use_layernorm:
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
        use_layernorm: bool = False,
    ) -> None:
        super().__init__()
        self.pad_token = pad_token
        self.embedding_dim = embedding_dim
        self.use_layernorm = use_layernorm

        self.embeddings = nn.ModuleList(
            [nn.Embedding(int(n_cat) + 1, embedding_dim, padding_idx=0) for n_cat in num_categories.ravel()],
        )

        if self.use_layernorm:
            self.norm = nn.LayerNorm(embedding_dim)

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

        if self.use_layernorm:
            x = self.norm(x)

        return x

    def varlen_forward(self, x_cat: torch.Tensor) -> torch.Tensor:
        shifted = (x_cat + 1).clamp(min=0)

        embedded = [emb(shifted[:, i]) for i, emb in enumerate(self.embeddings)]

        x = torch.stack(embedded, dim=1)  # (n_tokens, features, embed_dim)

        if self.use_layernorm:
            x = self.norm(x)

        return x


class IdentityEmbedder(nn.Module):
    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Use unsqueeze instead of rearrange — einops crashes ONNX exporter on zero-size tensors
        return x.unsqueeze(-1).expand(-1, -1, -1, self.embedding_dim)

    def varlen_forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(-1).expand(-1, -1, self.embedding_dim)


class MaskedSequential(nn.Module):
    def __init__(
        self,
        seq: nn.Sequential,
        first_mask_rearrange: Rearrange | None = None,
        second_mask_rearrange: Rearrange | None = None,
        skip_second_mask: bool = False,
    ) -> None:
        super().__init__()
        self.seq = seq
        self.first_mask_rearrange = first_mask_rearrange
        self.second_mask_rearrange = second_mask_rearrange
        self.skip_second_mask = skip_second_mask

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is None:
            x = self.seq(x)
            return x

        if self.first_mask_rearrange is not None:
            first_mask = self.first_mask_rearrange(mask)
        else:
            first_mask = mask

        x = x.masked_fill(first_mask, 0.0)

        x = self.seq(x)

        if self.skip_second_mask:
            return x

        if self.second_mask_rearrange is not None:
            second_mask = self.second_mask_rearrange(mask)
        else:
            second_mask = first_mask

        x = x.masked_fill(second_mask, 0.0)

        return x

    def varlen_forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.seq(x.unsqueeze(0)).squeeze(0)


class Attention2DPoolingReduction(nn.Module):
    def __init__(self, embedding_dim: int, simple: bool = False) -> None:
        super().__init__()
        self.simple = simple

        self.conv = nn.Conv2d(embedding_dim, 1, kernel_size=(1, 1))
        self.softmax = nn.Softmax(dim=-1)

        if not self.simple:
            self.ln = nn.LayerNorm(embedding_dim)
            self.act = nn.GELU()
            self.dropout = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor, object_mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: (b, o, f, e), mask: (b, o)
        x = rearrange(x, "b o f e -> b e o f")  # (b, e, o, f)

        a = self.conv(x)  # (b, 1, o, f)

        if object_mask is not None:
            object_mask = rearrange(object_mask, "b o -> b 1 o 1")
            a = a.masked_fill(object_mask, float("-inf"))

        # normalize over f dimension only
        a = self.softmax(a)  # (b, 1, o, f)

        if object_mask is not None:
            a = torch.nan_to_num(a)

        y: torch.Tensor
        y = (a * x).sum(dim=-1)  # (b, e, o, f) -> (b, e, o)

        y = rearrange(y, "b e o -> b o e")

        if not self.simple:
            y = self.dropout(self.ln(self.act(y)))

        return y

    def varlen_forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x.unsqueeze(0), object_mask=None).squeeze(0)


class Conv1dJaggedEmbedding(nn.Module):
    VALID_NORM_TYPES = {"batchnorm", "layernorm", "rmsnorm", "setnorm"}

    def __init__(self, input_dim: int, output_dim: int, norm_type: str = "rmsnorm") -> None:
        super().__init__()
        norm_type = norm_type.lower()

        self.norm: nn.Module

        if norm_type == "batchnorm":
            self.norm = MaskedBatchNorm1d(input_dim)
        else:
            self.norm, _ = select_norm(norm_type, input_dim)

        self.norm_type = norm_type
        self.input_rearrange = Rearrange("b o f -> b f o")

        self.seq = nn.Sequential(
            nn.Conv1d(in_channels=input_dim, out_channels=output_dim, kernel_size=1),
            Rearrange("b e o -> b o e"),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.norm_type == "batchnorm":
            x = self.input_rearrange(x)

            if mask is not None:
                x_mask = rearrange(mask, "b o -> b o 1")
                bn_mask = (~rearrange(mask, "b o -> b 1 o")).to(dtype=x.dtype)

                x = x.masked_fill(rearrange(mask, "b o -> b 1 o"), 0.0)
                x = self.norm(x, bn_mask)
                x = self.seq(x)
                x = x.masked_fill(x_mask, 0.0)
            else:
                x = self.norm(x, None)
                x = self.seq(x)
        elif self.norm_type == "setnorm":
            # SetNorm expects (b, o, f) and mask with True=valid (inverted from ours)
            valid_mask = ~mask if mask is not None else None
            x = self.norm(x, mask=valid_mask)  # (b, o, f)
            x = self.input_rearrange(x)  # (b, f, o)
            x = self.seq(x)

            if mask is not None:
                x = x.masked_fill(rearrange(mask, "b o -> b o 1"), 0.0)
        else:
            # LayerNorm / RMSNorm: normalizes over feature dim independently per token
            # padded objects don't affect valid ones — only mask the output
            x = self.norm(x)  # (b, o, f) — normalizes over f
            x = self.input_rearrange(x)  # (b, f, o)
            x = self.seq(x)

            if mask is not None:
                x = x.masked_fill(rearrange(mask, "b o -> b o 1"), 0.0)

        return x

    def varlen_forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x.unsqueeze(0), mask=None).squeeze(0)


class JaggedPreprocessor(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        numer_idx: dict[str, np.ndarray],
        categ_idx: dict[str, np.ndarray],
        categories: dict[str, np.ndarray | None],
        numer_padding_tokens: dict[str, float | None],
        categ_padding_tokens: dict[str, int | None],
        numer_feature_wise_linear: bool = False,
        reduction: str = "mean",
        conv1d_embedding: bool = False,
        conv1d_norm_type: str = "rmsnorm",
        post_embeddings_dct: dict[str, Any] | None = None,
        ple_dct: dict[str, Any] | None = None,
        valid_type_values: dict[str, list[int]] | None = None,
        nn_scaler: NNDatasetScaler | None = None,
    ) -> None:
        super().__init__()
        if conv1d_embedding and ple_dct is not None:
            raise ValueError("conv1d_embedding and ple_dct cannot be used together!")

        # Store object names for type field lookup
        self.object_names = [k for k in numer_idx.keys() if k != "events"]

        # Setup type-based masking config
        self._setup_type_field_config(valid_type_values)

        self.nn_scaler = nn_scaler

        self.use_ple = True if ple_dct is not None else False

        if conv1d_embedding:
            logging.info("Using object conv1d embedding, disabling other embeddings.")
            reduction = "conv1d"
            self.disable_embeddings = True
        else:
            self.disable_embeddings = False

        self._setup_numer_categ_indices(numer_idx, categ_idx)
        self._setup_padding_tokens(numer_padding_tokens, categ_padding_tokens)

        self._setup_embeddings(
            embedding_dim,
            categories,
            categ_padding_tokens,
            numer_feature_wise_linear,
            ple_dct=ple_dct,
        )

        self._setup_projections(embedding_dim, numer_idx, categ_idx, reduction, conv1d_norm_type)

        self._setup_post_embeddings(embedding_dim, post_embeddings_dct)

    def _setup_type_field_config(self, valid_type_values: dict[str, list[int]] | None) -> None:
        if not valid_type_values:
            self.use_type_field_masking = False
            self._valid_type_tensors = nn.ParameterList()
            self._logged_masking_stats = False
            return None

        missing_or_empty = [name for name in self.object_names if len(valid_type_values.get(name, [])) == 0]
        if len(missing_or_empty) > 0:
            raise ValueError(
                "Type-field masking requires non-empty valid_type_values for all jagged collections. "
                f"Missing/empty entries: {missing_or_empty}",
            )

        self.use_type_field_masking = True
        self._logged_masking_stats = False

        # ParameterList for ONNX compatibility (indexed by object position)
        self._valid_type_tensors = nn.ParameterList(
            [
                nn.Parameter(
                    torch.tensor(valid_type_values.get(name, []), dtype=torch.float32),
                    requires_grad=False,
                )
                for name in self.object_names
            ],
        )
        logging.info("[green]TYPE-BASED MASKING ENABLED[/green]")
        for name in self.object_names:
            vals = valid_type_values.get(name, [])
            if vals:
                logging.info(f"  {name}: valid_values={vals}")

    def _derive_mask_from_type(self, type_tensor: torch.Tensor, obj_idx: int) -> torch.Tensor:
        """Derive validity mask from type tensor. Returns True for invalid/masked.

        Parameters
        ----------
        type_tensor : torch.Tensor
            Type values tensor of shape (batch, max_objects) containing particle type values.
        obj_idx : int
            Index of the object type in self.object_names.

        Returns
        -------
        torch.Tensor
            Boolean mask where True = invalid/masked, False = valid.

        """
        valid_types = self._valid_type_tensors[obj_idx]
        if valid_types.numel() == 0:
            obj_name = self.object_names[obj_idx] if obj_idx < len(self.object_names) else f"object_{obj_idx}"
            raise RuntimeError(
                f"[{obj_name}] Type-field masking active but valid_type_values are empty. "
                "Provide at least one valid type value for this collection.",
            )

        return ~(type_tensor.unsqueeze(-1) == valid_types).any(dim=-1)

    def _derive_mask_from_padding(self, x: torch.Tensor, obj_idx: int) -> torch.Tensor:
        """Fallback: derive mask where ALL numerical features equal padding token."""
        jagged_idx = self.numer_jagged_idx[obj_idx]
        if jagged_idx.numel() == 0:
            # no numerical features - can't determine padding, assume all valid
            return torch.zeros(x.size(0), x.size(1), dtype=torch.bool, device=x.device)

        pad_token = self.numer_padding_tokens[obj_idx]

        x_num = torch.index_select(x, dim=2, index=jagged_idx)
        return (x_num == pad_token).all(dim=-1)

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
                numer_param_token = np.nan
            else:
                numer_param_token = t_num

            param = nn.Parameter(torch.tensor(numer_param_token, dtype=torch.float32), requires_grad=False)
            self.numer_padding_tokens.append(param)

        self.categ_padding_tokens = nn.ParameterList()
        for t_cat in categ_padding_tokens.values():
            if t_cat is None:
                categ_param_token = INVALID_CATEG_TOKEN
            else:
                categ_param_token = t_cat

            param = nn.Parameter(torch.tensor(categ_param_token, dtype=torch.int64), requires_grad=False)
            self.categ_padding_tokens.append(param)

    def _setup_embeddings(
        self,
        embedding_dim: int,
        categories: dict[str, np.ndarray | None],
        categ_padding_tokens: dict[str, int | None],
        numer_feature_wise_linear: bool = False,
        ple_dct: dict[str, Any] | None = None,
    ) -> None:
        if self.disable_embeddings:
            return None

        numer_embedding_lst: list[nn.Module] = []

        # Use filtered indices (self.numer_jagged_idx) which excludes type field
        for i, obj_name in enumerate(self.object_names):
            filtered_idx = self.numer_jagged_idx[i]
            num_features = len(filtered_idx)

            numer_embedder: nn.Module

            if num_features == 0:
                numer_embedder = IdentityEmbedder(embedding_dim)
            elif ple_dct is None:
                numer_embedder = JaggedNumEmbeddingModel(
                    embedding_dim,
                    num_numerical_types=num_features,
                    feature_wise_linear=numer_feature_wise_linear,
                )
            else:
                numer_embedder = JaggedPLENumEmbeddingModel(
                    embedding_dim,
                    num_numerical_types=num_features,
                    ple_dct=ple_dct,
                    dataset_key=obj_name,
                )

            numer_embedding_lst.append(numer_embedder)

        self.numer_jagged_embeddings = nn.ModuleList(numer_embedding_lst)

        categ_embeddings_lst: list[nn.Module] = []

        for obj_name, categ_arr in categories.items():
            if obj_name == "events":
                continue

            categ_embedder: nn.Module

            if categ_arr is None:
                categ_embedder = IdentityEmbedder(embedding_dim)
                categ_embeddings_lst.append(categ_embedder)
                continue

            pad_token = categ_padding_tokens[obj_name]

            if pad_token is None:
                pad_token = INVALID_CATEG_TOKEN

            categ_embedder = JaggedCatEmbeddingModel(categ_arr, embedding_dim, pad_token=pad_token)
            categ_embeddings_lst.append(categ_embedder)

        self.categ_jagged_embeddings = nn.ModuleList(categ_embeddings_lst)

    def _setup_post_embeddings(self, embedding_dim: int, post_embeddings_dct: dict[str, Any] | None) -> None:
        if post_embeddings_dct is None:
            self.post_embeddings = None
            return None

        post_embeddings: list[nn.Module] = []

        post_bn = post_embeddings_dct.get("batchnorm", False)
        post_layernorm = post_embeddings_dct.get("layernorm", False)
        post_act = post_embeddings_dct.get("act", None)
        post_dropout = post_embeddings_dct.get("dropout", 0.0)

        if post_bn and post_layernorm:
            raise ValueError("Only one of batchnorm or layernorm can be used in post embeddings!")

        if post_bn:
            post_embeddings.append(
                nn.Sequential(
                    Rearrange("b o e -> b e o"),
                    nn.BatchNorm1d(embedding_dim),
                    Rearrange("b e o -> b o e"),
                ),
            )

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

    def _setup_projections(
        self,
        embedding_dim: int,
        numer_idx: dict[str, np.ndarray],
        categ_idx: dict[str, np.ndarray],
        reduction: str,
        conv1d_norm_type: str = "batchnorm",
    ) -> None:
        projections: list[nn.Module] = []

        self.masked_mean = False

        for k in numer_idx.keys():
            if k == "events":
                continue

            # input: (batch_size, n_objects, features)
            # itermediate: (batch_size, n_objects, features, embedding_dim)
            # output: (batch_size, n_objects, embedding_dim)

            numer_idx_k, categ_idx_k = numer_idx[k], categ_idx[k]
            total_features = len(numer_idx_k) + len(categ_idx_k)

            if reduction == "mean":
                self.masked_mean = True
                projections.append(MeanPoolingLayer(dim=2))
            elif reduction == "reshape":
                projections.append(
                    MaskedSequential(
                        seq=nn.Sequential(
                            Rearrange("b o f e -> b o (f e)"),
                            nn.Linear(total_features * embedding_dim, embedding_dim),
                        ),
                        first_mask_rearrange=Rearrange("b o -> b o 1 1") if not self.use_ple else None,
                        second_mask_rearrange=Rearrange("b o -> b o 1") if not self.use_ple else None,
                    ),
                )
            elif reduction == "conv1d":
                projections.append(Conv1dJaggedEmbedding(total_features, embedding_dim, norm_type=conv1d_norm_type))
            elif reduction == "conv2d":
                projections.append(
                    MaskedSequential(
                        seq=nn.Sequential(
                            Rearrange("b o f e -> b f o e"),
                            nn.Conv2d(in_channels=total_features, out_channels=1, kernel_size=1),
                            Rearrange("b 1 o e -> b o e"),
                        ),
                        first_mask_rearrange=Rearrange("b o -> b o 1 1") if not self.use_ple else None,
                        second_mask_rearrange=Rearrange("b o -> b o 1") if not self.use_ple else None,
                    ),
                )
            elif reduction == "attn":
                projections.append(Attention2DPoolingReduction(embedding_dim))
            else:
                raise ValueError(f"Unknown reduction method: {reduction}!")

        self.projections = nn.ModuleList(projections)

    def _padding_forward(
        self,
        Xs: list[torch.Tensor],
        type_tensors: list[torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.nn_scaler is not None:
            _, Xs = self.nn_scaler(None, Xs)

        jagged_inputs: list[torch.Tensor] = []
        jagged_masks: list[torch.Tensor] = []

        for t in range(len(Xs)):
            x_full = Xs[t]  # per object tensor of shape (batch_size, max_objects, features)

            # derive mask (type-based or padding-based)
            if self.use_type_field_masking and type_tensors is not None and type_tensors[t] is not None:
                # type tensors passed from dataloader
                jagged_mask = self._derive_mask_from_type(type_tensors[t], t)  # type: ignore[arg-type]
            else:
                # fallback to padding-based masking
                if not self._logged_masking_stats and self.use_type_field_masking:
                    logging.warning("Falling back to padding-based masking, no type_tensors provided!")
                    self._logged_masking_stats = True

                jagged_mask = self._derive_mask_from_padding(x_full, t)

            # numerical embeddings
            jagged_idx = self.numer_jagged_idx[t]

            if jagged_idx.numel() == 0:
                x = x_full.new_zeros((x_full.shape[0], x_full.shape[1], 0))
            else:
                x = torch.index_select(x_full, dim=2, index=jagged_idx)

            if self.disable_embeddings:
                numer_embed = x
            elif self.use_ple:
                # PLE embeddings need padding token for special handling, pass it in forward
                numer_embed = self.numer_jagged_embeddings[t](x, self.numer_padding_tokens[t])
            else:
                numer_embed = self.numer_jagged_embeddings[t](x)

            # categorical embeddings
            jagged_idx = self.categ_jagged_idx[t]

            if jagged_idx.numel() == 0:
                x = torch.zeros((x_full.shape[0], x_full.shape[1], 0), dtype=torch.int64, device=x_full.device)
            else:
                x = torch.index_select(x_full, dim=2, index=jagged_idx).to(torch.int64)

            if self.disable_embeddings:
                categ_embed = x
            else:
                categ_embed = self.categ_jagged_embeddings[t](x)

            # project to embedding dim
            jagged_cat = torch.cat((numer_embed, categ_embed), dim=2)

            if self.masked_mean:
                proj_jagged_mask = rearrange(jagged_mask, "b o -> b o 1 1") if not self.use_ple else None
                jagged_cat_proj = self.projections[t](jagged_cat, proj_jagged_mask)
            else:
                jagged_cat_proj = self.projections[t](jagged_cat, jagged_mask if not self.use_ple else None)

            # append results for this object
            jagged_inputs.append(jagged_cat_proj)
            jagged_masks.append(jagged_mask)

        # concatenate all objects and masks
        x_jagged = torch.cat(jagged_inputs, dim=1)
        x_jagged_masks = torch.cat(jagged_masks, dim=1)  # padded: True, valid: False

        if self.post_embeddings is not None:
            x_jagged = self.post_embeddings(x_jagged)

        return x_jagged, x_jagged_masks

    def _varlen_forward(self, Xs: list[torch.Tensor], culens_perm: torch.Tensor) -> torch.Tensor:
        if self.nn_scaler is not None:
            _, Xs = self.nn_scaler(None, Xs)

        x_jagged_embed_proj: list[torch.Tensor] = []

        for t in range(len(Xs)):
            x_full = Xs[t]

            # numeric features
            jagged_idx = self.numer_jagged_idx[t]
            if jagged_idx.numel() == 0:
                x = x_full.new_zeros((x_full.shape[0], 0))
            else:
                x = torch.index_select(x_full, dim=1, index=jagged_idx)

            if self.disable_embeddings:
                numer_embed = x
            else:
                numer_embed = self.numer_jagged_embeddings[t].varlen_forward(x)  # type: ignore[operator]

            # categorical features
            jagged_idx = self.categ_jagged_idx[t]
            if jagged_idx.numel() == 0:
                x = torch.zeros((x_full.shape[0], 0), dtype=torch.int64, device=x_full.device)
            else:
                x = torch.index_select(x_full, dim=1, index=jagged_idx).to(torch.int64)

            if self.disable_embeddings:
                categ_embed = x
            else:
                categ_embed = self.categ_jagged_embeddings[t].varlen_forward(x)  # type: ignore[operator]

            # project to embedding dim
            jagged_cat = torch.cat((numer_embed, categ_embed), dim=1)
            projected = self.projections[t].varlen_forward(jagged_cat)  # type: ignore[operator]

            x_jagged_embed_proj.append(projected)

        x_jagged = torch.cat(x_jagged_embed_proj, dim=0)

        # reorder rows so each batch element's rows are contiguous across all tensor types
        # before: [all_t0_rows | all_t1_rows | ... ]  (grouped by tensor type)
        # after:  [batch0_t0 batch0_t1 ... | batch1_t0 batch1_t1 ... | ...]  (grouped by batch element)
        x_jagged = x_jagged[culens_perm]

        if self.post_embeddings is not None:
            x_jagged = self.post_embeddings(x_jagged)

        return x_jagged

    def forward(
        self,
        Xs: list[torch.Tensor],
        type_tensors: list[torch.Tensor | None] | None = None,
        culens_perm: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        if culens_perm is not None:
            return self._varlen_forward(Xs, culens_perm), culens_perm

        return self._padding_forward(Xs, type_tensors)
