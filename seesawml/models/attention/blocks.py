from collections.abc import Sequence
from dataclasses import replace
from typing import cast

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from seesawml.models.attention.attend import PairBias
from seesawml.models.attention.layers import KeyValueCache, VarlenAttention, VarlenClassAttention
from seesawml.models.attention.residual_mods import DropPath, LayerScale
from seesawml.models.components.ff_blocks import select_ff_block
from seesawml.models.components.norms import select_norm
from seesawml.models.embeddings.config import VarlenTokenStream


class _AttentionBlockBase(nn.Module):
    """Shared init and residual update of the self-attention and the class-attention block."""

    _attention_cls: type[VarlenAttention] | type[VarlenClassAttention]

    def __init__(
        self,
        embedding_dim: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        attn_dropout: float = 0.1,
        ff_dropout: float = 0.1,
        ff_block_variant: str = "SwiGLU",
        residual: bool = True,
        attn_pre_norm: bool = True,
        norm_type: str = "RMSNorm",
        qk_norm_type: str | None = None,
        gated: bool = False,
        drop_path_rate: float = 0.0,
        layer_scale_init: float | None = None,
        varlen_backend: str = "triton",
    ) -> None:
        super().__init__()
        self.residual = residual

        self.attn = self._attention_cls(
            embedding_dim,
            heads=heads,
            dim_head=dim_head,
            dropout=attn_dropout,
            pre_norm=attn_pre_norm,
            norm_type=norm_type,
            qk_norm_type=qk_norm_type,
            gated=gated,
            varlen_backend=varlen_backend,
        )

        # any module from (T, D) to (T, D), as the per-modality FFNs of `backbone.moe` take this slot
        self.ff: nn.Module = select_ff_block(
            ff_block_variant,
            embedding_dim,
            mult=mlp_dim / embedding_dim,
            dropout=ff_dropout,
            norm_type=norm_type,
            output_dropout=False,
        )

        self.layer_scale_attn: nn.Module | None = None
        self.layer_scale_ff: nn.Module | None = None

        if layer_scale_init is not None:
            self.layer_scale_attn = LayerScale(embedding_dim, init_value=layer_scale_init)
            self.layer_scale_ff = LayerScale(embedding_dim, init_value=layer_scale_init)

        self.drop_path_attn: nn.Module | None = None
        self.drop_path_ff: nn.Module | None = None

        if drop_path_rate > 0.0:
            self.drop_path_attn = DropPath(drop_path_rate)
            self.drop_path_ff = DropPath(drop_path_rate)

    def _apply_residual_mods(
        self,
        x: torch.Tensor,
        layer_scale: nn.Module | None,
        drop_path: nn.Module | None,
        cu_seqlens: torch.Tensor | None,
    ) -> torch.Tensor:
        """Apply LayerScale and DropPath to a residual branch.

        Parameters
        ----------
        x : torch.Tensor
            Residual branch, per-sample `(B, N, D)` or packed `(T_total, D)`.
        layer_scale : nn.Module | None
            LayerScale of the branch, skipped when None.
        drop_path : nn.Module | None
            DropPath of the branch, skipped when None.
        cu_seqlens : torch.Tensor | None
            Cumulative sequence lengths `(B + 1,)` of a packed `x`, so DropPath drops whole samples.

        Returns
        -------
        torch.Tensor
            The modified branch, same shape as `x`.
        """
        if layer_scale is not None:
            x = layer_scale(x)

        if drop_path is not None:
            x = drop_path(x, cu_seqlens)

        return x

    def _update_tokens(
        self, x: torch.Tensor, attn_out: torch.Tensor, cu_seqlens: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Add the attention branch to the tokens `x`, then the feed-forward branch."""
        if self.residual:
            x = x + self._apply_residual_mods(attn_out, self.layer_scale_attn, self.drop_path_attn, cu_seqlens)
        else:
            x = attn_out

        return x + self._apply_residual_mods(self.ff(x), self.layer_scale_ff, self.drop_path_ff, cu_seqlens)


class VarlenClassAttentionBlock(_AttentionBlockBase):
    """CaiT-style class-attention block: class tokens read the main tokens of a stream, which stay as they are."""

    _attention_cls = VarlenClassAttention

    def forward(self, tokens: torch.Tensor, stream: VarlenTokenStream) -> torch.Tensor:
        """Return the updated class tokens `(B, n_cls, D)`."""
        attn_out = self.attn(tokens, stream.tokens, stream.cu_seqlens, stream.max_seqlen)
        return self._update_tokens(tokens, attn_out)


class VarlenAttentionBlock(_AttentionBlockBase):
    """Self-attention block on the main tokens of a stream."""

    _attention_cls = VarlenAttention
    attn: VarlenAttention

    def forward(
        self, stream: VarlenTokenStream, bias: PairBias | None = None, causal: bool = False
    ) -> VarlenTokenStream:
        attn_out = self.attn(stream.tokens, stream.cu_seqlens, stream.max_seqlen, bias=bias, causal=causal)
        return replace(stream, tokens=self._update_tokens(stream.tokens, attn_out, stream.cu_seqlens))

    def step(
        self, x: torch.Tensor, cache: KeyValueCache | None, key_valid: torch.Tensor
    ) -> tuple[torch.Tensor, KeyValueCache]:
        """Run the block on the next token of every sequence, see `VarlenAttention.step`."""
        attn_out, cache = self.attn.step(x, cache, key_valid)
        return self._update_tokens(x, attn_out), cache


class VarlenAttentionEncoder(nn.Module):
    """Stack of `VarlenAttentionBlock`s. A class-attention tail runs after it, in the `StreamFuser`.

    A norm in front of the first layer acts on the tokens themselves, so those of every modality and source enter
    the residual stream with the same size. The first attention then needs no norm of its own. The tokens leave the
    last layer without a norm, whatever reads them norms them first.
    """

    def __init__(
        self,
        embedding_dim: int,
        depth: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        attn_dropout: float = 0.1,
        ff_dropout: float = 0.1,
        ff_block_variant: str = "SwiGLU",
        first_attn_no_residual: bool = False,
        norm_type: str = "RMSNorm",
        qk_norm_type: str | None = None,
        gated: bool = False,
        drop_path_rates: Sequence[float] | None = None,
        layer_scale_init: float | None = None,
        varlen_backend: str = "triton",
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.gradient_checkpointing = gradient_checkpointing

        self.input_norm, _ = select_norm(norm_type, embedding_dim, allowed={"LayerNorm", "RMSNorm"})

        blocks: list[nn.Module] = []
        for i in range(depth):
            if i == 0:
                attn_pre_norm = False  # `input_norm` has normed these tokens already
            else:
                attn_pre_norm = True

            blocks.append(
                VarlenAttentionBlock(
                    embedding_dim=embedding_dim,
                    heads=heads,
                    dim_head=dim_head,
                    mlp_dim=mlp_dim,
                    attn_dropout=attn_dropout,
                    ff_dropout=ff_dropout,
                    ff_block_variant=ff_block_variant,
                    residual=not (first_attn_no_residual and i == 0),
                    attn_pre_norm=attn_pre_norm,
                    norm_type=norm_type,
                    qk_norm_type=qk_norm_type,
                    gated=gated,
                    drop_path_rate=(drop_path_rates[i] if drop_path_rates is not None else 0.0),
                    layer_scale_init=layer_scale_init,
                    varlen_backend=varlen_backend,
                )
            )

        self.layers = nn.ModuleList(blocks)

    def forward(
        self,
        stream: VarlenTokenStream,
        bias: PairBias | list[PairBias] | None = None,
        causal: bool = False,
    ) -> VarlenTokenStream:
        per_layer_bias = self._resolve_bias_per_layer(bias)
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()

        stream = replace(stream, tokens=self.input_norm(stream.tokens))
        for layer, b in zip(self.layers, per_layer_bias, strict=True):
            if use_ckpt:
                stream = checkpoint(layer, stream, b, causal, use_reentrant=False)
            else:
                stream = layer(stream, bias=b, causal=causal)

        return stream

    def step(
        self, x: torch.Tensor, caches: list[KeyValueCache] | None, key_valid: torch.Tensor
    ) -> tuple[torch.Tensor, list[KeyValueCache]]:
        """Run all layers on the next token of every sequence, with a cache for each, see `VarlenAttention.step`."""
        x = self.input_norm(x)

        new_caches: list[KeyValueCache] = []
        for i, layer in enumerate(self.layers):
            old_cache = None if caches is None else caches[i]
            x, new_cache = cast(VarlenAttentionBlock, layer).step(x, old_cache, key_valid)
            new_caches.append(new_cache)

        return x, new_caches

    def _resolve_bias_per_layer(self, bias: PairBias | list[PairBias] | None) -> list[PairBias | None]:
        """Broadcast a single bias to every layer or validate a per-layer list."""
        depth = len(self.layers)
        if bias is None:
            return [None] * depth

        if isinstance(bias, list):
            if len(bias) != depth:
                raise RuntimeError(f"per-layer bias has {len(bias)} entries but encoder has {depth} layers.")

            return bias  # type: ignore[return-value]

        return [bias] * depth
