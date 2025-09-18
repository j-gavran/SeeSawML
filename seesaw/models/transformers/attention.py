import logging
from functools import partial

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from torch.nn.attention import SDPBackend

from seesaw.models.transformers.ff_blocks import GeGLUNet


class Attention(nn.Module):
    def __init__(
        self, dim: int, heads: int = 8, dim_head: int = 64, dropout: float = 0.1, norm_context: bool = False
    ) -> None:
        super().__init__()
        self.heads = heads
        self.scale = dim_head**-0.5

        self.norm = nn.LayerNorm(dim)

        self.norm_context: nn.Module
        if norm_context:
            self.norm_context = nn.LayerNorm(dim)
        else:
            self.norm_context = nn.Identity()

        inner_dim = dim_head * heads

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)

        self.attend = nn.Softmax(dim=-1)
        self.attn_dropout = nn.Dropout(dropout)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.norm(x)

        if context is not None:
            context = torch.cat((x, self.norm_context(context)), dim=1)
        else:
            context = x

        q = self.to_q(x)
        k, v = self.to_kv(context).chunk(2, dim=-1)

        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads), (q, k, v))

        dots = torch.einsum("b h i d, b h j d -> b h i j", q, k) * self.scale

        if mask is not None:
            dots = dots.masked_fill(mask, float("-inf"))

        attn = torch.nan_to_num(self.attend(dots))
        attn = self.attn_dropout(attn)

        out = torch.einsum("b h i j, b h j d -> b h i d", attn, v)

        out = rearrange(out, "b h n d -> b n (h d)")

        out = self.to_out(out)

        return out


class FlashAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.1,
        norm_context: bool = False,
        sdp_kwargs: dict[str, bool] | None = None,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.scale = dim_head**-0.5

        self.norm = nn.LayerNorm(dim)

        self.norm_context: nn.Module
        if norm_context:
            self.norm_context = nn.LayerNorm(dim)
        else:
            self.norm_context = nn.Identity()

        inner_dim = dim_head * heads

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )

        self._setup_flash_attention(sdp_kwargs)

    def _setup_flash_attention(self, sdp_kwargs: dict[str, bool] | None = None) -> None:
        if sdp_kwargs is None:
            use_sdp_kwargs = {
                "enable_flash": True,
                "enable_math": True,
                "enable_mem_efficient": True,
                "enable_cudnn": True,
            }
        else:
            use_sdp_kwargs = sdp_kwargs

        str_to_backend = {
            "enable_flash": SDPBackend.FLASH_ATTENTION,
            "enable_mem_efficient": SDPBackend.EFFICIENT_ATTENTION,
            "enable_math": SDPBackend.MATH,
            "enable_cudnn": SDPBackend.CUDNN_ATTENTION,
        }

        sdpa_backends = [str_to_backend[enable_str] for enable_str, enable in use_sdp_kwargs.items() if enable]

        self.sdp_context_manager = partial(torch.nn.attention.sdpa_kernel, sdpa_backends)

    def flash_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dropout_p = self.dropout if self.training else 0.0

        if mask is not None:
            # True indicates that the element should take part in attention
            mask = ~mask

        with self.sdp_context_manager():
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p, scale=self.scale)

        return out

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.norm(x)

        if context is not None:
            context = torch.cat((x, self.norm_context(context)), dim=1)
        else:
            context = x

        q = self.to_q(x)
        k, v = self.to_kv(context).chunk(2, dim=-1)

        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads), (q, k, v))

        flash_out = self.flash_attention(q, k, v, mask)

        out = rearrange(flash_out, "b h n d -> b n (h d)")

        out = self.to_out(out)

        return out


class AttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        attn_dropout: float = 0.1,
        ff_dropout: float = 0.1,
        use_flash: bool = False,
        attention_residual: bool = True,
    ) -> None:
        super().__init__()
        self.attention_residual = attention_residual

        self.attn: nn.Module

        if use_flash:
            self.attn = FlashAttention(dim, heads=heads, dim_head=dim_head, dropout=attn_dropout)
        else:
            self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=attn_dropout)

        self.ff = GeGLUNet(dim, mult=mlp_dim // dim, dropout=ff_dropout)

    def forward(
        self, x: torch.Tensor, context: torch.Tensor | None = None, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.attention_residual:
            x = x + self.attn(x, context, mask)
        else:
            x = self.attn(x, context, mask)

        x = x + self.ff(x)
        return x


class AttentionEncoder(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        attn_dropout: float = 0.1,
        ff_dropout: float = 0.1,
        use_flash: bool = False,
    ) -> None:
        super().__init__()
        if use_flash:
            logging.info("Using Flash Attention!")

        attn_blocks = []

        for i in range(depth):
            if i == 0:
                attn_blocks.append(
                    AttentionBlock(
                        dim, heads, dim_head, mlp_dim, attn_dropout, ff_dropout, use_flash, attention_residual=False
                    )
                )
            else:
                attn_blocks.append(
                    AttentionBlock(
                        dim, heads, dim_head, mlp_dim, attn_dropout, ff_dropout, use_flash, attention_residual=True
                    )
                )

        self.layers = nn.ModuleList(attn_blocks)
        self.norm = nn.LayerNorm(dim)

    def forward(
        self, x: torch.Tensor, context: torch.Tensor | None = None, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, context, mask)
        return self.norm(x)
