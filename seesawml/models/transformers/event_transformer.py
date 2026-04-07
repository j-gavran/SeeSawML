from typing import Any

import numpy as np
import torch
from einops import repeat
from f9columnar.ml.nn_scalers import NNDatasetScaler
from torch import nn

from seesawml.models.activations import get_activation
from seesawml.models.flat_preprocessor import FlatPreprocessor
from seesawml.models.transformers.attention import AttentionEncoder
from seesawml.models.transformers.attention_config import AttentionEncoderConfig
from seesawml.models.transformers.norms import select_norm


class EventTransformer(nn.Module):
    def __init__(
        self,
        attn_config: AttentionEncoderConfig,
        numer_idx: np.ndarray,
        categ_idx: np.ndarray,
        dim_out: int = 1,
        act_out: str | None = None,
        categories: np.ndarray | None = None,
        embedding_config_dct: dict[str, Any] | None = None,
        use_cls_token: bool = True,
        nn_scaler: NNDatasetScaler | None = None,
    ) -> None:
        """Transformer classifier model for event data.

        Parameters
        ----------
        attn_config : AttentionEncoderConfig
            Configuration for the attention encoder.
        numer_idx : np.ndarray
            Indices of numerical features.
        categ_idx : np.ndarray
            Indices of categorical features.
        dim_out : int, optional
            Binary prediction, but could be anything, by default 1.
        act_out : str, optional
            Activation function for the output layer, by default None. If None, Identity is applied.
        categories : np.ndarray, optional
            Array of categories, by default None. If None, no categorical embeddings are used.
        embedding_config_dct : dict[str, Any] | None, optional
            Configuration dictionary for embeddings, by default None.
        use_cls_token : bool, optional
            Whether to use a classification token, by default True.
        nn_scaler : NNDatasetScaler | None, optional
            If provided, the scaler will be applied to the input features before processing.

        References
        ----------
        [1] - Revisiting Deep Learning Models for Tabular Data: https://arxiv.org/abs/2106.11959
        [2] - https://github.com/lucidrains/tab-transformer-pytorch

        """
        super().__init__()

        block_config = attn_config.block
        embedding_dim = block_config.embedding_dim

        if embedding_config_dct is None:
            embedding_config_dct = {}

        self.flat_preprocessor = FlatPreprocessor(
            embedding_dim=embedding_dim,
            numer_idx=numer_idx,
            categ_idx=categ_idx,
            categories=categories,
            embedding_reduction=None,
            numer_feature_wise_linear=embedding_config_dct.get("numer_feature_wise_linear", False),
            post_embeddings_dct=embedding_config_dct.get("post_embeddings_dct", None),
            ple_dct=embedding_config_dct.get("ple_config", None),
            disable_embeddings=False,
            nn_scaler=nn_scaler,
        )

        norm_type = block_config.norm_type
        if norm_type.lower() not in {"rmsnorm", "layernorm"}:
            raise ValueError(f"Unsupported norm type: {norm_type}!")

        self.encoder = AttentionEncoder(
            embedding_dim=embedding_dim,
            depth=attn_config.depth,
            heads=block_config.heads,
            dim_head=block_config.dim_head,
            mlp_dim=block_config.mlp_dim,
            attn_dropout=block_config.attn_dropout,
            ff_dropout=block_config.ff_dropout,
            ff_block_variant=block_config.ff_block_variant,
            first_attn_no_residual=attn_config.first_attn_no_residual,
            first_attn_no_layernorm=attn_config.first_attn_no_layernorm,
            norm_type=norm_type,
            qk_norm_type=block_config.qk_norm_type,
            talking_heads=block_config.talking_heads,
            drop_path_rates=attn_config.drop_path_rates,
            sdp_backend=block_config.sdp_backend,
        )

        self.use_cls_token = use_cls_token
        if self.use_cls_token:
            self.cls_token = nn.Parameter(torch.randn(1, 1, embedding_dim))

        self.to_logits = nn.Sequential(
            select_norm(norm_type, embedding_dim)[0],
            nn.ReLU(),
            nn.Linear(embedding_dim, dim_out),
            get_activation(act_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flat_preprocessor(x)

        if self.use_cls_token:
            b = x.shape[0]
            cls_tokens = repeat(self.cls_token, "1 1 d -> b 1 d", b=b)
            x = torch.cat((cls_tokens, x), dim=1)

        x = self.encoder(x)

        if self.use_cls_token:
            x = x[:, 0]
        else:
            x = torch.mean(x, dim=1)

        logits = self.to_logits(x)

        return logits
