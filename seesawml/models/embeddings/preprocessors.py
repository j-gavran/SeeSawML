import logging
from abc import ABC, abstractmethod
from dataclasses import asdict
from typing import Any

import numpy as np
import torch
from einops import rearrange
from einops.layers.torch import Rearrange
from f9columnar.ml.nn_scalers import NNDatasetScaler
from f9columnar.utils.helpers import INVALID_CATEG_TOKEN
from torch import nn

from seesawml.models.activations import get_activation
from seesawml.models.embeddings.config import (
    FlatPreprocessorConfig,
    JaggedPreprocessorConfig,
    PostEmbeddingsConfig,
)
from seesawml.models.embeddings.embedders import (
    FlatCatEmbeddingModel,
    FlatNumEmbeddingModel,
    FlatPLENumEmbeddingModel,
    JaggedCatEmbeddingModel,
    JaggedIdentityEmbedder,
    JaggedNumEmbeddingModel,
    JaggedPLENumEmbeddingModel,
)
from seesawml.models.embeddings.mixers import JaggedIntraObjectTransformer, JaggedMLPMixer
from seesawml.models.embeddings.reducers import (
    Conv1dJaggedEmbedding,
    FlatAttentionPoolingReduction,
    JaggedAttentionPoolingReduction,
    MaskedSequential,
)
from seesawml.models.layers import MeanPoolingLayer
from seesawml.models.transformers.norms import select_norm


class PostEmbeddings(nn.Module):
    def __init__(self, embedding_dim: int, config: PostEmbeddingsConfig) -> None:
        super().__init__()

        layers: list[nn.Module] = []

        if config.norm_type is not None:
            norm, _ = select_norm(config.norm_type, embedding_dim, allowed={"LayerNorm", "RMSNorm"})
            layers.append(norm)

        if config.act is not None:
            layers.append(get_activation(config.act))

        if config.dropout > 0.0:
            layers.append(nn.Dropout(config.dropout))

        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class PreprocessorBase(ABC, nn.Module):
    def __init__(
        self,
        nn_scaler: NNDatasetScaler | None = None,
        disable_embeddings: bool = False,
    ) -> None:
        super().__init__()
        self.nn_scaler = nn_scaler
        self.disable_embeddings = disable_embeddings

        self.post_embeddings: PostEmbeddings | None = None

    def _setup_post_embeddings(self, embedding_dim: int, config: PostEmbeddingsConfig | None) -> None:
        if config is None:
            return None

        self.post_embeddings = PostEmbeddings(embedding_dim, config)

    @abstractmethod
    def _setup_embedders(self, *args: Any, **kwargs: Any) -> None:
        pass

    @abstractmethod
    def _setup_reducers(self, *args: Any, **kwargs: Any) -> None:
        pass


class FlatPreprocessor(PreprocessorBase):
    def __init__(
        self,
        config: FlatPreprocessorConfig,
        numer_idx: np.ndarray,
        categ_idx: np.ndarray,
        categories: np.ndarray | None,
        nn_scaler: NNDatasetScaler | None = None,
    ) -> None:
        disable_embeddings = config.disable_embeddings or config.reduction == "linear"

        super().__init__(nn_scaler=nn_scaler, disable_embeddings=disable_embeddings)
        self.embedding_dim = config.embedding_dim
        self.reduction = config.reduction

        ple_dct = asdict(config.ple) if config.ple is not None else None

        self.has_numer, self.has_categ = False, False

        self._get_output_dim(numer_idx, categ_idx)

        if len(numer_idx) > 0:
            self.has_numer = True
            self.numer_flat_idx = nn.Parameter(torch.tensor(numer_idx, dtype=torch.int64), requires_grad=False)

        if len(categ_idx) > 0:
            self.has_categ = True
            self.categ_flat_idx = nn.Parameter(torch.tensor(categ_idx, dtype=torch.int64), requires_grad=False)

        self.numer_embeddings: nn.Module | None = None
        self.categ_embeddings: nn.Module | None = None

        if not self.disable_embeddings:
            self._setup_embedders(
                config.embedding_dim, numer_idx, categories, config.numer_feature_wise_linear, ple_dct
            )
            self._setup_post_embeddings(config.embedding_dim, config.post_embeddings)
        else:
            if config.reduction == "linear":
                logging.info("Using linear reduction, disabling per-feature embeddings.")
            else:
                logging.warning("Embeddings are disabled in FlatPreprocessor!")

        self.linear: nn.Module | None = None
        if config.reduction == "linear":
            n_features = len(numer_idx) + len(categ_idx)
            self.linear = nn.Linear(n_features, config.embedding_dim)
            self._setup_post_embeddings(config.embedding_dim, config.post_embeddings)

        self.reducer: nn.Module | None = None
        self._setup_reducers(config.embedding_dim, numer_idx, categ_idx, config.reduction)

    def _get_output_dim(self, numer_idx: np.ndarray, categ_idx: np.ndarray) -> None:
        n_features = len(numer_idx) + len(categ_idx)

        if self.reduction == "conv1d":
            self._output_dim = n_features
            return None

        if self.disable_embeddings and self.reduction != "linear":
            self._output_dim = n_features
            return None

        self._output_dim = self.embedding_dim

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def _setup_embedders(
        self,
        embedding_dim: int,
        numer_idx: np.ndarray,
        categories: np.ndarray | None,
        numer_feature_wise_linear: bool = False,
        ple_dct: dict[str, Any] | None = None,
    ) -> None:
        if self.has_numer:
            if ple_dct is not None:
                self.numer_embeddings = FlatPLENumEmbeddingModel(
                    embedding_dim,
                    len(numer_idx),
                    ple_dct,
                    dataset_key="events",
                )
            else:
                self.numer_embeddings = FlatNumEmbeddingModel(
                    embedding_dim,
                    len(numer_idx),
                    feature_wise_linear=numer_feature_wise_linear,
                )

        if self.has_categ:
            if categories is None:
                raise ValueError("Categories must be provided if categ_idx is not empty!")

            categ_sizes = [(num_cat, embedding_dim) for num_cat in categories]
            self.categ_embeddings = FlatCatEmbeddingModel(categ_sizes)

    def _setup_reducers(
        self,
        embedding_dim: int,
        numer_idx: np.ndarray,
        categ_idx: np.ndarray,
        embedding_reduction: str | None,
    ) -> None:
        n_features = len(numer_idx) + len(categ_idx)

        if embedding_reduction == "mean":
            self.reducer = MeanPoolingLayer(dim=1)
        elif embedding_reduction == "reshape":
            self.reducer = nn.Sequential(
                Rearrange("b f e -> b (f e)"),
                nn.Linear(n_features * embedding_dim, embedding_dim),
            )
        elif embedding_reduction == "conv1d":
            self.reducer = nn.Sequential(
                Rearrange("b f e -> b e f"),
                nn.Conv1d(in_channels=embedding_dim, out_channels=1, kernel_size=1),
                Rearrange("b 1 f -> b f"),
            )
        elif embedding_reduction == "attn":
            self.reducer = FlatAttentionPoolingReduction(embedding_dim)
        elif embedding_reduction == "res_attn":
            self.reducer = FlatAttentionPoolingReduction(embedding_dim, residual="mean")
        elif embedding_reduction in ("none", "linear", None):
            self.reducer = None
        else:
            raise ValueError(f"Unknown embedding_reduction: {embedding_reduction}!")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.nn_scaler is not None:
            x, _ = self.nn_scaler(x, None)

        if self.disable_embeddings:
            xs = []
            if self.has_numer:
                x_numer = x[:, self.numer_flat_idx]
                xs.append(x_numer)

            if self.has_categ:
                x_categ = x[:, self.categ_flat_idx]
                xs.append(x_categ)

            x = torch.cat(xs, dim=1)

            if self.linear is not None:
                x = self.linear(x)
                if self.post_embeddings is not None:
                    x = self.post_embeddings(x)

            return x

        embeddings = []

        if self.numer_embeddings is not None:
            x_numer = x[:, self.numer_flat_idx]
            x_numer = torch.nan_to_num(x_numer, nan=0.0)
            numer_embedded = self.numer_embeddings(x_numer)
            embeddings.append(numer_embedded)

        if self.categ_embeddings is not None:
            x_categ = x[:, self.categ_flat_idx].to(torch.int64)
            categ_embedded = self.categ_embeddings(x_categ)
            embeddings.append(categ_embedded)

        x_embedded = torch.cat(embeddings, dim=1)

        if self.post_embeddings is not None:
            x_embedded = self.post_embeddings(x_embedded)

        if self.reducer is not None:
            x_embedded = self.reducer(x_embedded)

        return x_embedded


class JaggedPreprocessor(PreprocessorBase):
    def __init__(
        self,
        config: JaggedPreprocessorConfig,
        numer_idx: dict[str, np.ndarray],
        categ_idx: dict[str, np.ndarray],
        categories: dict[str, np.ndarray | None],
        numer_padding_tokens: dict[str, float | None],
        categ_padding_tokens: dict[str, int | None],
        nn_scaler: NNDatasetScaler | None = None,
    ) -> None:
        reduction = config.reduction
        disable_embeddings = False
        if config.conv1d_embedding:
            reduction = "conv1d"
            if config.ple is not None:
                raise ValueError("conv1d_embedding and ple cannot be used together!")

            logging.info("Using object conv1d embedding, disabling other embeddings.")
            disable_embeddings = True

        super().__init__(nn_scaler=nn_scaler, disable_embeddings=disable_embeddings)

        embedding_dim = config.embedding_dim
        ple_dct = asdict(config.ple) if config.ple is not None else None
        mixer_dct = asdict(config.mixer) if config.mixer is not None else None

        self.use_ple = config.ple is not None
        self.use_mixer = config.mixer is not None
        self.object_names = [k for k in numer_idx.keys() if k != "events"]

        # determines whether to use type-based masking or fallback to padding-based masking
        self.use_type_field_masking, self._logged_masking_stats = False, False
        self._valid_type_tensors = nn.ParameterList()
        self._setup_type_field_config(config.valid_type_values)

        # setup numerical and categorical jagged indices
        self.numer_jagged_idx: nn.ParameterList
        self.categ_jagged_idx: nn.ParameterList
        self._setup_numer_categ_indices(numer_idx, categ_idx)

        # setup padding tokens
        self.numer_padding_tokens: nn.ParameterList
        self.categ_padding_tokens: nn.ParameterList
        self._setup_padding_tokens(numer_padding_tokens, categ_padding_tokens)

        # setup embedders
        self.numer_jagged_embeddings: nn.ModuleList | None = None
        self.categ_jagged_embeddings: nn.ModuleList | None = None
        self._setup_embedders(
            embedding_dim,
            categories,
            categ_padding_tokens,
            config.numer_feature_wise_linear,
            ple_dct=ple_dct,
            numer_embedding_norm_type=config.numer_embedding_norm_type,
            categ_embedding_norm_type=config.categ_embedding_norm_type,
        )
        self._setup_post_embeddings(embedding_dim, config.post_embeddings)

        # setup mixers for intra-object feature interactions before reduction
        self.mixers: nn.ModuleList | None = None
        self._setup_mixers(embedding_dim, numer_idx, categ_idx, mixer_dct)

        # setup reducers to get from (num_objects, num_features, embedding_dim) to (num_objects, embedding_dim)
        self.masked_mean = False
        self.reducers: nn.ModuleList
        self._setup_reducers(embedding_dim, numer_idx, categ_idx, reduction, config.conv1d_norm_type)

    def _setup_type_field_config(self, valid_type_values: dict[str, list[int]] | None) -> None:
        if not valid_type_values:
            return None

        missing_or_empty = [name for name in self.object_names if len(valid_type_values.get(name, [])) == 0]
        if len(missing_or_empty) > 0:
            raise ValueError(
                "Type-field masking requires non-empty valid_type_values for all jagged collections. "
                f"Missing/empty entries: {missing_or_empty}",
            )

        self.use_type_field_masking = True

        self._valid_type_tensors = nn.ParameterList(
            [
                nn.Parameter(
                    torch.tensor(valid_type_values.get(name, []), dtype=torch.float32),
                    requires_grad=False,
                )
                for name in self.object_names
            ],
        )
        logging.info("[green]Type-field masking enabled[/green]")
        for name in self.object_names:
            vals = valid_type_values.get(name, [])
            if vals:
                logging.info(f"  {name}: valid_values={vals}")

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
            numer_param_token = np.nan if t_num is None else t_num
            param = nn.Parameter(torch.tensor(numer_param_token, dtype=torch.float32), requires_grad=False)
            self.numer_padding_tokens.append(param)

        self.categ_padding_tokens = nn.ParameterList()
        for t_cat in categ_padding_tokens.values():
            categ_param_token = INVALID_CATEG_TOKEN if t_cat is None else t_cat
            param = nn.Parameter(torch.tensor(categ_param_token, dtype=torch.int64), requires_grad=False)
            self.categ_padding_tokens.append(param)

    def _setup_embedders(
        self,
        embedding_dim: int,
        categories: dict[str, np.ndarray | None],
        categ_padding_tokens: dict[str, int | None],
        numer_feature_wise_linear: bool = False,
        ple_dct: dict[str, Any] | None = None,
        numer_embedding_norm_type: str | None = None,
        categ_embedding_norm_type: str | None = None,
    ) -> None:
        if self.disable_embeddings:
            return None

        numer_embedding_lst: list[nn.Module] = []

        for i, obj_name in enumerate(self.object_names):
            filtered_idx = self.numer_jagged_idx[i]
            num_features = len(filtered_idx)

            numer_embedder: nn.Module

            if num_features == 0:
                numer_embedder = JaggedIdentityEmbedder(embedding_dim)
            elif ple_dct is None:
                numer_embedder = JaggedNumEmbeddingModel(
                    embedding_dim,
                    num_numerical_types=num_features,
                    feature_wise_linear=numer_feature_wise_linear,
                    norm_type=numer_embedding_norm_type,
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
                categ_embedder = JaggedIdentityEmbedder(embedding_dim)
                categ_embeddings_lst.append(categ_embedder)
                continue

            pad_token = categ_padding_tokens[obj_name]

            if pad_token is None:
                pad_token = INVALID_CATEG_TOKEN

            categ_embedder = JaggedCatEmbeddingModel(
                categ_arr,
                embedding_dim,
                pad_token=pad_token,
                norm_type=categ_embedding_norm_type,
            )
            categ_embeddings_lst.append(categ_embedder)

        self.categ_jagged_embeddings = nn.ModuleList(categ_embeddings_lst)

    def _setup_mixers(
        self,
        embedding_dim: int,
        numer_idx: dict[str, np.ndarray],
        categ_idx: dict[str, np.ndarray],
        mixer_dct: dict[str, Any] | None,
    ) -> None:
        if mixer_dct is None:
            return None

        mode = mixer_dct.get("mode", "mlp")

        mixers: list[nn.Module] = []
        for k in numer_idx.keys():
            if k == "events":
                continue
            total_features = len(numer_idx[k]) + len(categ_idx[k])

            if mode == "mlp":
                mixers.append(
                    JaggedMLPMixer(
                        num_features=total_features,
                        embedding_dim=embedding_dim,
                        num_layers=mixer_dct.get("num_layers", 1),
                        feature_expansion=mixer_dct.get("feature_expansion", 2.0),
                        channel_expansion=mixer_dct.get("channel_expansion", 2.0),
                        norm_type=mixer_dct.get("norm_type", "RMSNorm"),
                        dropout=mixer_dct.get("dropout", 0.1),
                    )
                )
            elif mode == "attn":
                mixers.append(
                    JaggedIntraObjectTransformer(
                        embedding_dim=embedding_dim,
                        num_layers=mixer_dct.get("num_layers", 1),
                        num_heads=mixer_dct.get("num_heads", 4),
                        channel_expansion=mixer_dct.get("channel_expansion", 2.0),
                        norm_type=mixer_dct.get("norm_type", "RMSNorm"),
                        dropout=mixer_dct.get("dropout", 0.1),
                        ff_block_variant=mixer_dct.get("ff_block_variant", "SwiGLU"),
                        sdp_backend=mixer_dct.get("sdp_backend", None),
                    )
                )
            else:
                raise ValueError(f"Invalid mlp_mixer mode: {mode}!")

        self.mixers = nn.ModuleList(mixers)

    def _setup_reducers(
        self,
        embedding_dim: int,
        numer_idx: dict[str, np.ndarray],
        categ_idx: dict[str, np.ndarray],
        reduction: str,
        conv1d_norm_type: str = "batchnorm",
    ) -> None:
        reducers: list[nn.Module] = []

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
                reducers.append(MeanPoolingLayer(dim=2))
            elif reduction == "reshape":
                reducers.append(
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
                reducers.append(Conv1dJaggedEmbedding(total_features, embedding_dim, norm_type=conv1d_norm_type))
            elif reduction == "conv2d":
                reducers.append(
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
                reducers.append(JaggedAttentionPoolingReduction(embedding_dim, residual="none"))
            elif reduction == "res_attn":
                reducers.append(JaggedAttentionPoolingReduction(embedding_dim, residual="mean"))
            else:
                raise ValueError(f"Unknown reduction method: {reduction}!")

        self.reducers = nn.ModuleList(reducers)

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

            if self.numer_jagged_embeddings is None:  # disabled embeddings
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

            if self.categ_jagged_embeddings is None:  # disabled embeddings
                categ_embed = x
            else:
                categ_embed = self.categ_jagged_embeddings[t](x)

            jagged_cat = torch.cat((numer_embed, categ_embed), dim=2)

            # mixer: intra-object feature interactions before reduction
            if self.mixers is not None:
                jagged_cat = self.mixers[t](jagged_cat, jagged_mask)

            if self.masked_mean:
                reduced_jagged_mask = rearrange(jagged_mask, "b o -> b o 1 1") if not self.use_ple else None
                jagged_cat_reduced = self.reducers[t](jagged_cat, reduced_jagged_mask)
            else:
                jagged_cat_reduced = self.reducers[t](jagged_cat, jagged_mask if not self.use_ple else None)

            # append results for this object
            jagged_inputs.append(jagged_cat_reduced)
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

        x_jagged_embed_reduced: list[torch.Tensor] = []

        for t in range(len(Xs)):
            x_full = Xs[t]

            # numeric features
            jagged_idx = self.numer_jagged_idx[t]
            if jagged_idx.numel() == 0:
                x = x_full.new_zeros((x_full.shape[0], 0))
            else:
                x = torch.index_select(x_full, dim=1, index=jagged_idx)

            if self.numer_jagged_embeddings is None:  # disabled embeddings
                numer_embed = x
            else:
                numer_embed = self.numer_jagged_embeddings[t].varlen_forward(x)  # type: ignore[operator]

            # categorical features
            jagged_idx = self.categ_jagged_idx[t]
            if jagged_idx.numel() == 0:
                x = torch.zeros((x_full.shape[0], 0), dtype=torch.int64, device=x_full.device)
            else:
                x = torch.index_select(x_full, dim=1, index=jagged_idx).to(torch.int64)

            if self.categ_jagged_embeddings is None:  # disabled embeddings
                categ_embed = x
            else:
                categ_embed = self.categ_jagged_embeddings[t].varlen_forward(x)  # type: ignore[operator]

            jagged_cat = torch.cat((numer_embed, categ_embed), dim=1)

            # mixer: intra-object feature interactions before reduction
            if self.mixers is not None:
                jagged_cat = self.mixers[t].varlen_forward(jagged_cat)  # type: ignore[operator]

            reduced = self.reducers[t].varlen_forward(jagged_cat)  # type: ignore[operator]

            x_jagged_embed_reduced.append(reduced)

        x_jagged = torch.cat(x_jagged_embed_reduced, dim=0)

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
