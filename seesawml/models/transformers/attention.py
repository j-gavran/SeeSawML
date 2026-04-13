from functools import partial
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from torch.nn.attention import SDPBackend
from torch.nn.attention.varlen import varlen_attn

from seesawml.models.transformers.ff_blocks import select_ff_block
from seesawml.models.transformers.norms import select_norm


class DropPath(nn.Module):
    """Stochastic depth: drop entire residual branch per sample during training.

    Implements 'Deep Networks with Stochastic Depth' (https://arxiv.org/abs/1603.09382).
    During training, each sample in the batch independently has its residual
    contribution dropped with probability `drop_prob`, with rescaling to
    maintain expected values.

    """

    keep_prob: torch.Tensor

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob
        self.use_drop_path = drop_prob > 0.0
        self.register_buffer("keep_prob", torch.tensor(1.0 - drop_prob), persistent=False)

    def extra_repr(self) -> str:
        return f"drop_prob={self.drop_prob:.4f}"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or not self.use_drop_path:
            return x

        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.bernoulli(self.keep_prob.view(1).expand(shape))

        return x * mask / self.keep_prob


class Attend(nn.Module):
    def __init__(
        self,
        heads: int,
        dim_head: int,
        dropout_p: float = 0.1,
        talking_heads: bool = False,
        qk_norm_type: str | None = None,
        sdp_backend: dict[str, bool] | None = None,
    ) -> None:
        """Batched attention supporting standard and scaled dot-product attention (SDPA).

        Parameters
        ----------
        heads : int
            Number of attention heads.
        dim_head : int
            Dimension of each attention head.
        dropout_p : float, optional
            Dropout probability for attention weights, by default 0.1.
        qk_norm_type : bool, optional
            Type of normalization to apply to queries and keys before attention, by default None (no normalization).
            Allowed values are "LayerNorm" and "RMSNorm". See: https://arxiv.org/abs/2302.05442.
        talking_heads : bool, optional
            Enable talking heads (https://arxiv.org/abs/2003.02436): learned `Linear(H, H)` projections
            on attention logits (pre-softmax) and weights (post-softmax). Incompatible with SDPA
            backends (fused softmax prevents head mixing).
        sdp_backend : dict[str, bool] | None, optional
            Dictionary specifying which SDP backends to enable. If None, standard attention is used, by default None.
            Valid keys are: `enable_math`, `enable_flash`, `enable_mem_efficient`, `enable_cudnn`. If multiple
            backends are enabled, the most efficient available will be used at runtime.

        Note
        ----
        Forward method can optionally take mask and bias tensors to modify attention scores before softmax. Mask should
        be a boolean tensor where True values are masked (set to -inf). Bias should be an additive tensor (float) added
        to the attention scores.

        """
        super().__init__()
        if talking_heads and sdp_backend is not None:
            raise ValueError("Talking heads requires the manual attention path but sdp_backend was specified")

        self.heads = heads
        self.dim_head = dim_head
        self.dropout_p = dropout_p
        self.qk_norm = True if qk_norm_type is not None else False
        self.talking_heads = talking_heads

        if sdp_backend is not None:
            self.use_sdp = True
            self._setup_sdp_attention(sdp_backend)
        else:
            self.use_sdp = False

        self.softmax = nn.Softmax(dim=-1)

        if self.dropout_p > 0.0 and not self.use_sdp:
            self.dropout = nn.Dropout(dropout_p)

        if self.qk_norm:
            self.q_norm, _ = select_norm(qk_norm_type, dim_head, allowed={"LayerNorm", "RMSNorm"})
            self.k_norm, _ = select_norm(qk_norm_type, dim_head, allowed={"LayerNorm", "RMSNorm"})

        if talking_heads:
            self.talking_pre = nn.Linear(heads, heads, bias=False)
            self.talking_post = nn.Linear(heads, heads, bias=False)

        self._mask_value = -1e9 if talking_heads else float("-inf")

    def _headwise_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        mask: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply attention to already projected ``(B, H, N, D)`` tensors."""
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)

        if self.use_sdp:
            return self._sdp_attention(q, k, v, scale, mask, bias)

        return self._manual_attention(q, k, v, scale, mask, bias)

    def _setup_sdp_attention(self, sdp_backend: dict[str, bool]) -> None:
        str_to_backend = {
            "enable_math": SDPBackend.MATH,
            "enable_flash": SDPBackend.FLASH_ATTENTION,
            "enable_mem_efficient": SDPBackend.EFFICIENT_ATTENTION,
            "enable_cudnn": SDPBackend.CUDNN_ATTENTION,
        }

        used_sdp_backend: dict[str, bool] = {}

        for key, is_used in sdp_backend.items():
            if key not in str_to_backend:
                raise ValueError(f"Invalid key '{key}' in sdp_backend. Valid keys are: {list(str_to_backend.keys())}.")

            used_sdp_backend[key] = is_used

        for k in str_to_backend.keys():
            if k not in used_sdp_backend:
                used_sdp_backend[k] = False

        if not any(used_sdp_backend.values()):
            self.use_sdp = False
            return None

        sdpa_backends = [str_to_backend[enable_str] for enable_str, enable in used_sdp_backend.items() if enable]

        self.sdp_context_manager = partial(torch.nn.attention.sdpa_kernel, backends=sdpa_backends)

    def _sdp_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        mask: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dropout_p = self.dropout_p if self.training else 0.0

        additive_mask: torch.Tensor | None = None

        if mask is not None:
            additive_mask = torch.zeros_like(mask, dtype=q.dtype)
            additive_mask = additive_mask.masked_fill(mask, self._mask_value)

        if bias is not None:
            additive_mask = bias if additive_mask is None else additive_mask + bias

        with self.sdp_context_manager():
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=additive_mask, dropout_p=dropout_p, scale=scale)

        out = torch.nan_to_num(out)

        return out

    def _manual_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        mask: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dots = torch.einsum("b h i d, b h j d -> b h i j", q, k) * scale

        if mask is not None:
            dots = dots.masked_fill(mask, self._mask_value)

        if bias is not None:
            dots = dots + bias

        if self.talking_heads:
            dots = torch.einsum("b h i j, g h -> b g i j", dots, self.talking_pre.weight)
            # re-apply mask after head mixing to prevent leakage from masked positions
            if mask is not None:
                dots = dots.masked_fill(mask, self._mask_value)

        attn = torch.nan_to_num(self.softmax(dots))

        if self.talking_heads:
            attn = torch.einsum("b h i j, g h -> b g i j", attn, self.talking_post.weight)

        if self.dropout_p > 0.0:
            attn = self.dropout(attn)

        out = torch.einsum("b h i j, b h j d -> b h i d", attn, v)

        return out

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        mask: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads), (q, k, v))
        return self._headwise_attention(q, k, v, scale, mask, bias)


class VarlenAttend(nn.Module):
    def __init__(self, heads: int, dim_head: int, qk_norm_type: str | None = None, **kwargs: Any) -> None:
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head

        self.qk_norm_type = qk_norm_type
        self.qk_norm = True if qk_norm_type is not None else False

        if self.qk_norm:
            self.q_norm, _ = select_norm(qk_norm_type, dim_head, allowed={"LayerNorm", "RMSNorm"})
            self.k_norm, _ = select_norm(qk_norm_type, dim_head, allowed={"LayerNorm", "RMSNorm"})

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        culens_q: torch.Tensor,
        max_len_q: int,
        culens_k: torch.Tensor | None = None,
        max_len_k: int | None = None,
    ) -> torch.Tensor:
        q, k, v = map(lambda t: rearrange(t, "n (h d) -> n h d", h=self.heads), (q, k, v))

        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)

        # uses Flash Attention internally
        return varlen_attn(  # type: ignore[return-value]
            q,
            k,
            v,
            cu_seq_q=culens_q,
            cu_seq_k=culens_k if culens_k is not None else culens_q,
            max_q=max_len_q,
            max_k=max_len_k if max_len_k is not None else max_len_q,
            scale=scale,
        )


class _AttentionBase(nn.Module):
    """Shared init for batched and varlen attention modules."""

    _attend_cls: type[nn.Module]

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.1,
        pre_norm: bool = True,
        norm_type: str = "RMSNorm",
        qk_norm_type: str | None = None,
        talking_heads: bool = False,
        sdp_backend: dict[str, bool] | None = None,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.pre_norm = pre_norm
        self.qk_norm = True if qk_norm_type is not None else False

        self.scale = dim_head**-0.5

        self.is_masked_norm = False
        if self.pre_norm:
            self.norm, self.is_masked_norm = select_norm(norm_type, dim, allowed={"LayerNorm", "RMSNorm", "SetNorm"})

        inner_dim = dim_head * heads

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)

        self.attend = self._attend_cls(
            heads,
            dim_head,
            dropout_p=dropout,
            qk_norm_type=qk_norm_type,
            talking_heads=talking_heads,
            sdp_backend=sdp_backend,
        )

        self.to_out = nn.Linear(inner_dim, dim, bias=False)


class Attention(_AttentionBase):
    """Batched self-attention."""

    _attend_cls: type[nn.Module] = Attend

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.pre_norm:
            # mask is (B, 1, N, N) True=invalid; norm expects (B, N) True=valid
            # use diagonal of adjacency mask: mask[b, 0, i, i] = invalid[b, i]
            # .bool() is needed because ONNX diagonal() may lose the bool dtype
            if mask is not None and self.is_masked_norm:
                norm_mask = ~mask[:, 0].diagonal(dim1=-2, dim2=-1).bool()
            else:
                norm_mask = None

            x = self.norm(x, mask=norm_mask)

        if context is None:
            context = x

        q = self.to_q(x)
        k, v = self.to_kv(context).chunk(2, dim=-1)

        attn = self.attend(q, k, v, self.scale, mask=mask, bias=bias)

        out = rearrange(attn, "b h n d -> b n (h d)")
        return self.to_out(out)


class VarlenAttention(_AttentionBase):
    """Variable-length self-attention."""

    _attend_cls: type[nn.Module] = VarlenAttend

    def forward(
        self,
        x: torch.Tensor,
        culens: torch.Tensor,
        max_len: int,
    ) -> torch.Tensor:
        if self.pre_norm:
            x = self.norm.varlen_forward(x, culens)

        q = self.to_q(x)
        k, v = self.to_kv(x).chunk(2, dim=-1)

        attn = self.attend(q, k, v, self.scale, culens, max_len)

        out = rearrange(attn, "n h d -> n (h d)")
        return self.to_out(out)


class ClassAttention(_AttentionBase):
    """Batched class attention (CLS queries attend to all tokens)."""

    _attend_cls: type[nn.Module] = Attend

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n_cls = x.shape[1]

        cat_context = torch.cat((x, context), dim=1) if context is not None else x

        if self.pre_norm:
            # mask is (B, 1, Lq, Lk) where Lk = context length; norm expects (B, Lk) True=valid
            norm_mask = ~mask[:, 0, 0, :] if mask is not None else None
            cat_context = self.norm(cat_context, mask=norm_mask)

        x = cat_context[:, :n_cls]

        q = self.to_q(x)
        k, v = self.to_kv(cat_context).chunk(2, dim=-1)

        attn = self.attend(q, k, v, self.scale, mask=mask, bias=bias)

        out = rearrange(attn, "b h n d -> b n (h d)")
        return self.to_out(out)


class VarlenClassAttention(_AttentionBase):
    """Variable-length class attention.

    `x` contains CLS tokens (one per sequence), `context` is the combined
    jagged tensor (CLS + particles) structured according to `culens_k`.

    Queries come only from CLS - keys/values come from the full context with
    normed CLS tokens swapped in to match the batched `ClassAttention` path.

    """

    _attend_cls: type[nn.Module] = VarlenAttend

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        culens_q: torch.Tensor,
        max_len_q: int,
        culens_k: torch.Tensor,
        max_len_k: int,
    ) -> torch.Tensor:
        # swap current CLS tokens into context before norming the full set
        context = context.clone()
        context[culens_k[:-1]] = x

        if self.pre_norm:
            context = self.norm.varlen_forward(context, culens_k)

        x = context[culens_k[:-1]]

        q = self.to_q(x)
        k, v = self.to_kv(context).chunk(2, dim=-1)

        attn = self.attend(q, k, v, self.scale, culens_q, max_len_q, culens_k=culens_k, max_len_k=max_len_k)

        out = rearrange(attn, "n h d -> n (h d)")
        return self.to_out(out)


class CrossAttention(nn.Module):
    """Batched cross-attention with separate norms for query and context."""

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        attn_dropout: float = 0.1,
        normalize_q: bool = False,
        dim_out: int | None = None,
        norm_type: str = "RMSNorm",
        sdp_backend: dict[str, bool] | None = None,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.normalize_q = normalize_q

        if self.normalize_q:
            self.q_norm, _ = select_norm(norm_type, dim, allowed={"LayerNorm", "RMSNorm", "SetNorm"})

        self.kv_norm, self.is_masked_norm = select_norm(norm_type, dim, allowed={"LayerNorm", "RMSNorm", "SetNorm"})

        self.scale = dim_head**-0.5

        inner_dim = dim_head * heads

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)

        self.attend = Attend(heads, dim_head, dropout_p=attn_dropout, sdp_backend=sdp_backend)

        self.to_out = nn.Linear(inner_dim, dim if dim_out is None else dim_out, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        mask: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.normalize_q:
            # mask is (B, 1, Lq, Lk); extract q padding from first key column
            q_norm_mask = ~mask[:, 0, :, 0] if mask is not None and self.is_masked_norm else None
            x = self.q_norm(x, mask=q_norm_mask)

        # extract kv padding from first query row
        kv_norm_mask = ~mask[:, 0, 0, :] if mask is not None and self.is_masked_norm else None
        context = self.kv_norm(context, mask=kv_norm_mask)

        q = self.to_q(x)
        k, v = self.to_kv(context).chunk(2, dim=-1)

        attn = self.attend(q, k, v, self.scale, mask=mask, bias=bias)

        out = rearrange(attn, "b h n d -> b n (h d)")
        return self.to_out(out)


class _AttentionBlockBase(nn.Module):
    """Shared init for batched and varlen attention blocks."""

    _attention_cls: type[_AttentionBase]
    _class_attention_cls: type[_AttentionBase]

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
        residual: bool = True,
        pre_norm: bool = True,
        norm_type: str = "RMSNorm",
        qk_norm_type: str | None = None,
        talking_heads: bool = False,
        drop_path_rate: float = 0.0,
        sdp_backend: dict[str, bool] | None = None,
    ) -> None:
        super().__init__()
        self.residual = residual

        attn_cls = self._class_attention_cls if class_attention else self._attention_cls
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

        self.is_masked_norm = self.attn.is_masked_norm if pre_norm else False

        self.ff = select_ff_block(
            ff_block_variant,
            embedding_dim,
            mult=mlp_dim / embedding_dim,
            dropout=ff_dropout,
            norm_type=norm_type if pre_norm else None,
            output_dropout=False,
        )

        self.drop_path_attn = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()
        self.drop_path_ff = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()


class AttentionBlock(_AttentionBlockBase):
    """Batched attention + residual + feed-forward block."""

    _attention_cls: type[_AttentionBase] = Attention
    _class_attention_cls: type[_AttentionBase] = ClassAttention

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.residual:
            x = x + self.drop_path_attn(self.attn(x, context, mask=mask, bias=bias))
        else:
            x = self.attn(x, context, mask=mask, bias=bias)

        # derive (B, N) True=valid mask for FF norm from attention mask
        # for class-attention blocks, FF runs on query tokens (Lq), not key tokens (Lk)
        norm_mask = None
        if mask is not None and self.is_masked_norm:
            if mask.shape[2] == mask.shape[3]:
                # square (self-attention): use diagonal of adjacency mask
                norm_mask = ~mask[:, 0].diagonal(dim1=-2, dim2=-1).bool()
            elif mask.shape[2] == x.shape[1]:
                # non-square, query-side: class-attn mask is (B, 1, Lq, Lk) broadcast, column 0 is CLS (always valid)
                norm_mask = ~mask[:, 0, :, 0]
            elif mask.shape[3] == x.shape[1]:
                # non-square, key-side validity (B, Lk)
                norm_mask = ~mask[:, 0, 0, :]

        x = x + self.drop_path_ff(self.ff(x, mask=norm_mask))
        return x


class VarlenAttentionBlock(_AttentionBlockBase):
    """Variable-length attention + residual + feed-forward block."""

    _attention_cls: type[_AttentionBase] = VarlenAttention
    _class_attention_cls: type[_AttentionBase] = VarlenClassAttention

    def forward(
        self,
        x: torch.Tensor,
        culens_q: torch.Tensor,
        max_len_q: int,
        context: torch.Tensor | None = None,
        culens_k: torch.Tensor | None = None,
        max_len_k: int | None = None,
    ) -> torch.Tensor:
        if context is not None:
            attn_out = self.attn(x, context, culens_q, max_len_q, culens_k=culens_k, max_len_k=max_len_k)
        else:
            attn_out = self.attn(x, culens_q, max_len_q)

        if self.residual:
            x = x + self.drop_path_attn(attn_out)
        else:
            x = attn_out

        x = x + self.drop_path_ff(self.ff.varlen_forward(x, culens_q))
        return x


class AttentionEncoder(nn.Module):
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
        sdp_backend: dict[str, bool] | None = None,
    ) -> None:
        super().__init__()

        attn_blocks = []

        for i in range(depth):
            if first_attn_no_residual is True and i == 0:
                residual = False
            else:
                residual = True

            if first_attn_no_layernorm is True and i == 0:
                pre_norm = False
            else:
                pre_norm = True

            attn_blocks.append(
                AttentionBlock(
                    embedding_dim,
                    heads,
                    dim_head,
                    mlp_dim,
                    attn_dropout,
                    ff_dropout,
                    ff_block_variant=ff_block_variant,
                    class_attention=class_attention,
                    residual=residual,
                    pre_norm=pre_norm,
                    norm_type=norm_type,
                    qk_norm_type=qk_norm_type,
                    talking_heads=talking_heads,
                    drop_path_rate=drop_path_rates[i] if drop_path_rates is not None else 0.0,
                    sdp_backend=sdp_backend,
                )
            )

        self.layers = nn.ModuleList(attn_blocks)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, context, mask=mask, bias=bias)
        return x


def build_adjacency_attention_mask(invalid: torch.Tensor) -> torch.Tensor:
    """Computes adjacency attention mask from valid (i, j) mask.

    Position i is batch, j is object. If object does no exist (padded), then invalid j is True.

    The mask is passed to the pre-softmax attention scores, where True values are masked (set to -inf).

    Parameters
    ----------
    invalid : torch.Tensor
        Valid mask of shape (i, j), where True indicates padded (not present) entries.

    Returns
    -------
    torch.Tensor
        Adjacency attention mask of shape (b, 1, i, j).

    """
    mask = invalid[:, :, None] | invalid[:, None, :]
    return rearrange(mask, "b i j -> b 1 i j")
