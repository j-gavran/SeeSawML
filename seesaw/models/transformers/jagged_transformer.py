import logging
import os
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from einops import rearrange, repeat
from torch import nn

from seesaw.models.activations import get_activation
from seesaw.models.jagged_preprocessor import JaggedPreprocessor
from seesaw.models.transformers.attention import AttentionEncoder
from seesaw.models.transformers.ff_blocks import ReLUNet


def build_object_padding_mask(valid: torch.Tensor, has_cls: bool = False) -> torch.Tensor:
    # 1 = valid, 0 = invalid
    outer = torch.einsum("b i, b j -> b i j", valid, valid)
    # 0 = valid, 1 = invalid
    outer = ~outer

    if has_cls:
        outer[:, 0, 0] = False

    return rearrange(outer, "b i j -> b 1 i j")


def build_cls_padding_mask(valid: torch.Tensor) -> torch.Tensor:
    # 1 = valid, 0 = invalid
    outer = torch.einsum("b i, b j -> b i j", valid[:, 1:], valid[:, 1:])
    # 0 = valid, 1 = invalid
    outer = ~outer

    outer_all = outer.all(dim=-1)

    outer_cat = torch.cat((valid[:, 0].unsqueeze(-1), outer_all), dim=1)
    outer_cat[:, 0] = False

    return rearrange(outer_cat, "b j -> b 1 1 j")


def plot_attention_mask(mask: torch.Tensor, postfix: str | None = None, max_batch: int = 10) -> None:
    for b_i in range(mask.shape[0]):
        if b_i == max_batch:
            break

        mask_np = mask[b_i].squeeze(0).cpu().numpy()

        mask_dir = f"{os.environ['ANALYSIS_ML_RESULTS_DIR']}/masks/"
        os.makedirs(mask_dir, exist_ok=True)

        plt.figure(figsize=(8, 7))
        sns.heatmap(mask_np, cmap="viridis", linewidths=0.1, linecolor="k", cbar=True)

        plt.title("Attention Mask (0=Valid, 1=Masked)")
        plt.xlabel("Key Positions")
        plt.ylabel("Query Positions")

        file_name = f"debug_attention_mask_{b_i}"
        if postfix is not None:
            file_name += f"_{postfix}"

        logging.info(f"Saving {file_name} attention mask to {mask_dir} for debugging...")

        plt.tight_layout()
        plt.savefig(mask_dir + f"{file_name}.png", dpi=300)
        plt.close()


class JaggedTransformer(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        numer_idx: dict[str, np.ndarray],
        categ_idx: dict[str, np.ndarray],
        categories: dict[str, np.ndarray],
        numer_padding_tokens: dict[str, float | None],
        categ_padding_tokens: dict[str, int | None],
        object_dimensions: dict[str, int],
        heads: int = 8,
        transformer_depth: int = 4,
        ff_hidden_mult: int = 4,
        ff_dropout: float = 0.1,
        dim_head: int = 8,
        attn_dropout: float = 0.1,
        dim_out: int = 1,
        act_out: str | None = None,
        use_cls_token: bool = True,
        post_embeddings_dct: dict[str, Any] | None = None,
        use_flash: bool = False,
        debug_masks: bool = False,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.heads = heads
        self.transformer_depth = transformer_depth
        self.ff_hidden_mult = ff_hidden_mult
        self.ff_dropout = ff_dropout
        self.dim_head = dim_head
        self.attn_dropout = attn_dropout
        self.use_cls_token = use_cls_token
        self.use_flash = use_flash
        self.debug_masks = debug_masks

        if self.use_cls_token:
            self.cls_token = nn.Parameter(torch.randn(1, 1, embedding_dim))

        self.preprocessor = JaggedPreprocessor(
            embedding_dim=embedding_dim,
            numer_idx=numer_idx,
            categ_idx=categ_idx,
            categories=categories,
            numer_padding_tokens=numer_padding_tokens,
            categ_padding_tokens=categ_padding_tokens,
            object_dimensions=object_dimensions,
            post_embeddings_dct=post_embeddings_dct,
        )

        self.encoder = AttentionEncoder(
            embedding_dim,
            transformer_depth,
            heads,
            dim_head,
            ff_hidden_mult * embedding_dim,
            attn_dropout=attn_dropout,
            ff_dropout=ff_dropout,
            use_flash=self.use_flash,
        )

        self.to_logits = nn.Sequential(
            ReLUNet(
                dim=embedding_dim,
                mult=ff_hidden_mult,
                dropout=ff_dropout,
                dim_out=dim_out,
            ),
            get_activation(act_out),
        )

    def forward(self, X_events: torch.Tensor, *Xs: torch.Tensor) -> torch.Tensor:
        # X_events is a placeholder for now
        x, x_valid = self.preprocessor(*Xs)

        if self.use_cls_token:
            b = x.shape[0]
            cls_tokens = repeat(self.cls_token, "1 1 d -> b 1 d", b=b)
            x = torch.cat((cls_tokens, x), dim=1)
            x_valid = torch.cat((torch.ones((b, 1), dtype=torch.bool, device=x.device), x_valid), dim=1)

        x_mask = build_object_padding_mask(x_valid, has_cls=self.use_cls_token)

        if self.debug_masks:
            timestamp = int(time.time())
            plot_attention_mask(x_mask, postfix=f"{timestamp}_obj")

        x = self.encoder(x, mask=x_mask, context=None)

        if self.use_cls_token:
            x = x[:, 0]
        else:
            pool_mask = x_valid.unsqueeze(-1)
            x = (x * pool_mask).sum(dim=1) / pool_mask.sum(dim=1).clamp(min=1)

        logits = self.to_logits(x)

        return logits


class JaggedClassAttentionTransformer(JaggedTransformer):
    def __init__(
        self,
        *args: Any,
        cls_depth: int = 2,
        **kwargs: Any,
    ) -> None:
        if "use_cls_token" not in kwargs or not kwargs["use_cls_token"]:
            raise ValueError("Class attention transformer requires cls token!")

        super().__init__(*args, **kwargs)
        self.cls_encoder = AttentionEncoder(
            self.embedding_dim,
            cls_depth,
            self.heads,
            self.dim_head,
            self.ff_hidden_mult * self.embedding_dim,
            attn_dropout=self.attn_dropout,
            ff_dropout=self.ff_dropout,
            use_flash=self.use_flash,
        )

    def forward(self, X_events: torch.Tensor, *Xs: torch.Tensor) -> torch.Tensor:
        # X_events is a placeholder for now
        x, x_valid = self.preprocessor(*Xs)
        b = x_valid.shape[0]

        x_mask = build_object_padding_mask(x_valid, has_cls=False)

        x = self.encoder(x, mask=x_mask, context=None)

        cls_tokens = repeat(self.cls_token, "1 1 d -> b 1 d", b=b)
        x_cls_valid = torch.cat((torch.ones((b, 1), dtype=torch.bool, device=x.device), x_valid), dim=1)

        x_cls_mask = build_cls_padding_mask(x_cls_valid)

        if self.debug_masks:
            timestamp = int(time.time())
            plot_attention_mask(x_mask, postfix=f"{timestamp}_obj")
            plot_attention_mask(x_cls_mask, postfix=f"{timestamp}_cls")

        x = self.cls_encoder(cls_tokens, mask=x_cls_mask, context=x)

        logits = self.to_logits(x[:, 0])

        return logits
