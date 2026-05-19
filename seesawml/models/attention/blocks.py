from typing import Callable, Sequence

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from seesawml.models.attention.attend import build_adjacency_mask
from seesawml.models.attention.flex_varlen import (
    FlexVarlenContext,
    build_flex_varlen_self_context,
    make_pairwise_bias_score_mod,
)
from seesawml.models.attention.layers import Attention, ClassAttention, VarlenAttention, _AttentionBase
from seesawml.models.attention.residual_mods import DropPath, LayerScale
from seesawml.models.components.ff_blocks import select_ff_block
from seesawml.models.embeddings.config import DenseTokenStream, SideTokens, VarlenTokenStream


class _AttentionBlockBase(nn.Module):
    """Shared init for batched and varlen blocks."""

    _attention_cls: type[_AttentionBase]
    _class_attention_cls: type[_AttentionBase] | None = None

    def __init__(
        self,
        embedding_dim: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        attn_dropout: float = 0.1,
        ff_dropout: float = 0.1,
        ff_block_variant: str = "SwiGLU",
        class_attention: bool = False,
        side_group_name: str = "cls",
        residual: bool = True,
        pre_norm: bool = True,
        norm_type: str = "RMSNorm",
        qk_norm_type: str | None = None,
        talking_heads: bool = False,
        drop_path_rate: float = 0.0,
        layer_scale_init: float | None = None,
        sdp_backend: dict[str, bool] | None = None,
    ) -> None:
        super().__init__()
        self.residual = residual
        self.is_class_attention = class_attention
        self.side_group_name = side_group_name

        attn_cls = self._class_attention_cls if class_attention else self._attention_cls
        if attn_cls is None:
            raise RuntimeError(f"{type(self).__name__} does not define _class_attention_cls!")

        self.attn = attn_cls(
            embedding_dim,
            heads=heads,
            dim_head=dim_head,
            dropout=attn_dropout,
            pre_norm=pre_norm,
            norm_type=norm_type,
            qk_norm_type=qk_norm_type,
            talking_heads=talking_heads,
            sdp_backend=sdp_backend,
        )

        self.ff = select_ff_block(
            ff_block_variant,
            embedding_dim,
            mult=mlp_dim / embedding_dim,
            dropout=ff_dropout,
            norm_type=norm_type if pre_norm else None,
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
        self, x: torch.Tensor, layer_scale: nn.Module | None, drop_path: nn.Module | None
    ) -> torch.Tensor:
        if layer_scale is not None:
            x = layer_scale(x)

        if drop_path is not None:
            x = drop_path(x)

        return x


class AttentionBlock(_AttentionBlockBase):
    """Dense attention block operating on `DenseTokenStream`.

    For self-attention: uses `stream.valid` for both query and key masks.
    For class-attention: CLS queries are always valid. Keys span
    `[cls | main]` with validity `[ones, stream.valid]`.
    """

    _attention_cls: type[_AttentionBase] = Attention
    _class_attention_cls: type[_AttentionBase] = ClassAttention

    def forward(
        self,
        stream: DenseTokenStream,
        mask: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ) -> DenseTokenStream:
        if self.is_class_attention:
            new_tokens, new_side = self._forward_class_attention(stream, bias)
        else:
            new_tokens = self._forward_self_attention(stream, mask, bias)
            new_side = stream.side

        return DenseTokenStream(
            tokens=new_tokens,
            valid=stream.valid,
            modality_ids=stream.modality_ids,
            kinematics=stream.kinematics,
            has_kin=stream.has_kin,
            side=new_side,
            known_max_seqlen=stream.known_max_seqlen,
        )

    def _forward_self_attention(
        self,
        stream: DenseTokenStream,
        mask: torch.Tensor | None,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        x = stream.tokens

        if mask is None:
            mask = build_adjacency_mask(stream.valid, stream.valid, x.shape[1])

        attn_out = self.attn(x, context=None, mask=mask, bias=bias)

        if self.residual:
            x = x + self._apply_residual_mods(attn_out, self.layer_scale_attn, self.drop_path_attn)
        else:
            x = attn_out

        x = x + self._apply_residual_mods(self.ff(x), self.layer_scale_ff, self.drop_path_ff)

        return x

    def _forward_class_attention(self, stream: DenseTokenStream, bias: torch.Tensor | None):
        group = self.side_group_name

        if stream.side is None or group not in stream.side.slices:
            raise RuntimeError(f"class-attention block requires stream.side with a '{group}' slice!")

        start, stop = stream.side.slices[group]
        cls_tokens = stream.side.tokens[:, start:stop]  # (B, n_cls, D)
        context_tokens = stream.tokens  # (B, N, D)

        B, n_cls, _ = cls_tokens.shape
        device = cls_tokens.device
        cls_valid = torch.ones(B, n_cls, dtype=torch.bool, device=device)
        full_valid_k = torch.cat([cls_valid, stream.valid], dim=1)
        mask = build_adjacency_mask(cls_valid, full_valid_k, n_cls)

        attn_out = self.attn(
            cls_tokens,
            context=context_tokens,
            mask=mask,
            bias=bias,
        )

        if self.residual:
            cls_out = cls_tokens + self._apply_residual_mods(attn_out, self.layer_scale_attn, self.drop_path_attn)
        else:
            cls_out = attn_out

        cls_out = cls_out + self._apply_residual_mods(self.ff(cls_out), self.layer_scale_ff, self.drop_path_ff)

        # write updated CLS back into a fresh SideTokens - main unchanged
        new_side_tokens = stream.side.tokens.clone()
        new_side_tokens[:, start:stop] = cls_out
        new_side = SideTokens(
            tokens=new_side_tokens,
            modality_ids=stream.side.modality_ids,
            slices=stream.side.slices,
        )
        return stream.tokens, new_side


class VarlenAttentionBlock(_AttentionBlockBase):
    """Varlen self-attention block operating on `VarlenTokenStream`.

    Class-attention has no varlen path — the StreamFuser tail runs dense,
    so this block only handles self-attention.
    """

    _attention_cls: type[_AttentionBase] = VarlenAttention

    def __init__(self, *args, **kwargs) -> None:
        if kwargs.get("class_attention", False):
            raise ValueError("VarlenAttentionBlock does not support class_attention; run the CaiT tail on dense.")

        super().__init__(*args, **kwargs)

    def forward(
        self,
        stream: VarlenTokenStream,
        ctx: FlexVarlenContext,
        score_mod: Callable | None = None,
    ) -> VarlenTokenStream:
        x = stream.tokens
        attn_out = self.attn(x, ctx, score_mod=score_mod)

        if self.residual:
            x = x + self._apply_residual_mods(attn_out, self.layer_scale_attn, self.drop_path_attn)
        else:
            x = attn_out

        x = x + self._apply_residual_mods(self.ff(x), self.layer_scale_ff, self.drop_path_ff)

        return VarlenTokenStream(
            tokens=x,
            cu_seqlens=stream.cu_seqlens,
            max_seqlen=stream.max_seqlen,
            modality_ids=stream.modality_ids,
            kinematics=stream.kinematics,
            has_kin=stream.has_kin,
            side=stream.side,
        )


class AttentionEncoder(nn.Module):
    """Stack of `AttentionBlock`s with optional CaiT-style class-attention final block.

    When `class_attention=True`, the last block is a class-attention
    block: CLS tokens (from `stream.side`) act as queries, all main
    tokens act as keys/values.
    """

    _block_cls: type[nn.Module] = AttentionBlock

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
        class_attention: bool = False,
        first_attn_no_residual: bool = False,
        first_attn_no_layernorm: bool = False,
        norm_type: str = "RMSNorm",
        qk_norm_type: str | None = None,
        talking_heads: bool = False,
        drop_path_rates: Sequence[float] | None = None,
        layer_scale_init: float | None = None,
        sdp_backend: dict[str, bool] | None = None,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.class_attention = class_attention
        self.gradient_checkpointing = gradient_checkpointing

        blocks: list[nn.Module] = []
        for i in range(depth):
            is_last = i == depth - 1
            is_class_block = class_attention and is_last

            residual = not (first_attn_no_residual and i == 0)
            pre_norm = not (first_attn_no_layernorm and i == 0)

            blocks.append(
                self._block_cls(
                    embedding_dim=embedding_dim,
                    heads=heads,
                    dim_head=dim_head,
                    mlp_dim=mlp_dim,
                    attn_dropout=attn_dropout,
                    ff_dropout=ff_dropout,
                    ff_block_variant=ff_block_variant,
                    class_attention=is_class_block,
                    residual=residual,
                    pre_norm=pre_norm,
                    norm_type=norm_type,
                    qk_norm_type=qk_norm_type,
                    talking_heads=talking_heads,
                    drop_path_rate=(drop_path_rates[i] if drop_path_rates is not None else 0.0),
                    layer_scale_init=layer_scale_init,
                    sdp_backend=sdp_backend,
                )
            )

        self.layers = nn.ModuleList(blocks)

    def forward(
        self,
        stream: DenseTokenStream,
        bias: torch.Tensor | list[torch.Tensor] | None = None,
    ) -> DenseTokenStream:
        mask = build_adjacency_mask(stream.valid, stream.valid, stream.tokens.shape[1])

        per_layer_bias = self._resolve_bias_per_layer(bias)
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()

        for layer, b in zip(self.layers, per_layer_bias, strict=True):
            if use_ckpt:
                stream = self._ckpt_dense(layer, stream, mask, b)
            else:
                stream = layer(stream, mask=mask, bias=b)

        return stream

    @torch.compiler.disable(recursive=False)
    def _ckpt_dense(
        self,
        layer: nn.Module,
        stream: DenseTokenStream,
        mask: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> DenseTokenStream:
        return checkpoint(layer, stream, mask, bias, use_reentrant=False)

    def _resolve_bias_per_layer(self, bias: torch.Tensor | list[torch.Tensor] | None) -> list[torch.Tensor | None]:
        """Broadcast a single bias to every layer or validate a per-layer list."""
        depth = len(self.layers)
        if bias is None:
            return [None] * depth

        if isinstance(bias, list):
            if len(bias) != depth:
                raise RuntimeError(f"per-layer bias has {len(bias)} entries but encoder has {depth} layers.")

            return bias  # type: ignore[return-value]

        return [bias] * depth


class VarlenAttentionEncoder(AttentionEncoder):
    """Self-attention-only varlen encoder. CaiT-style CLS tails run dense via StreamFuser."""

    _block_cls: type[nn.Module] = VarlenAttentionBlock

    def __init__(self, *args, class_attention: bool = False, **kwargs) -> None:
        if class_attention:
            raise ValueError("VarlenAttentionEncoder does not support class_attention!")

        super().__init__(*args, **kwargs)

    def forward(  # type: ignore[override]
        self,
        stream: VarlenTokenStream,
        bias: torch.Tensor | list[torch.Tensor] | None = None,
    ) -> VarlenTokenStream:
        ctx = build_flex_varlen_self_context(stream.cu_seqlens, stream.tokens.shape[0])

        per_layer_bias = self._resolve_bias_per_layer(bias)
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()

        for layer, b in zip(self.layers, per_layer_bias, strict=True):
            score_mod: Callable | None
            if b is None:
                score_mod = None
            else:
                score_mod = make_pairwise_bias_score_mod(b, ctx.seq_id, ctx.local_pos)

            if use_ckpt:
                stream = self._ckpt_varlen(layer, stream, ctx, score_mod)
            else:
                stream = layer(stream, ctx, score_mod=score_mod)

        return stream

    @torch.compiler.disable(recursive=False)
    def _ckpt_varlen(
        self,
        layer: nn.Module,
        stream: VarlenTokenStream,
        ctx: FlexVarlenContext,
        score_mod: Callable | None,
    ) -> VarlenTokenStream:
        return checkpoint(layer, stream, ctx, score_mod=score_mod, use_reentrant=False)
