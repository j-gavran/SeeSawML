"""
seesawml.models.transformers.attention — dual-layout attention module.

Provides headwise attention primitives, layout-specific attention layers,
transformer blocks, and an encoder stack that consume `DenseTokenStream` /
`VarlenTokenStream` and return the same type.

Design:

* Headwise modules (`Attend`, `VarlenAttend`) take already-projected q/k/v
  tensors and run the attention math. `Attend` supports the full feature
  set — talking heads, QK norm, configurable SDPA backends, optional
  manual fallback. `VarlenAttend` wraps `torch.nn.attention.varlen.
  varlen_attn`; it does not accept bias (the kernel has no hook) and runs
  on CUDA.

* Projection wrappers (`Attention`, `VarlenAttention`, `ClassAttention`,
  `VarlenClassAttention`) share `_AttentionBase`, which owns the
  `to_q` / `to_kv` / `to_out` Linears and the optional pre-norm.

* `Attention` accepts `valid_q` / `valid_k` directly (`True = real token`)
  and builds the `(B, 1, Nq, Nk)` adjacency mask internally. This lets
  the same module handle self-attention (`Nq == Nk`) and asymmetric cross-
  or class-attention (`Nq != Nk`) with no external mask-building helper.

* Blocks (`AttentionBlock`, `VarlenAttentionBlock`) consume a TokenStream,
  derive the required validity masks from `stream.valid`, run attention
  + optional DropPath + FF, and return a stream of the same type. The
  `valid=True` convention is preserved across the API.

* Dense and varlen paths share parameters. A varlen-trained checkpoint
  can be loaded into the dense wrappers and produce numerically
  equivalent outputs up to FP precision — the invariant that makes ONNX
  deployment on CPU portable from GPU training.

* `max_seqlen` on a `VarlenTokenStream` may be a Python `int` or a 0-d
  int tensor; `varlen_attn` and the attention code accept either
  transparently. The canonical producer (dataloader) emits Python ints,
  so the common path has no host syncs.

* No `.item()` calls on the hot path of the encoder. The one remaining
  host sync lives inside `VarlenAttentionBlock._forward_class_attention`,
  which runs at most once per forward when class-attention is enabled.
"""

from __future__ import annotations

import logging
from functools import partial
from typing import Sequence

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn
from torch.nn.attention import SDPBackend

from seesawml.models.new_embeddings.config import DenseTokenStream, SideTokens, VarlenTokenStream
from seesawml.models.transformers.ff_blocks import select_ff_block
from seesawml.models.transformers.norms import select_norm

try:
    from torch.nn.attention.varlen import varlen_attn
except Exception:
    logging.warning("Failed to import torch.nn.attention.varlen.varlen_attn. Varlen attention will not work!")


__all__ = [
    "Attend",
    "Attention",
    "AttentionBlock",
    "AttentionEncoder",
    "ClassAttention",
    "DropPath",
    "LayerScale",
    "VarlenAttend",
    "VarlenAttention",
    "VarlenAttentionBlock",
    "VarlenAttentionEncoder",
    "VarlenClassAttention",
]


# ---------------------------------------------------------------------------
# DropPath
# ---------------------------------------------------------------------------


class DropPath(nn.Module):
    """Stochastic depth: drop the entire residual branch per sample during training.

    Reference: Huang et al., "Deep Networks with Stochastic Depth" (1603.09382).
    Rescales kept samples by ``1/(1 - drop_prob)`` to keep expected magnitude
    constant.
    """

    keep_prob: Tensor

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob
        self.use_drop_path = drop_prob > 0.0
        self.register_buffer("keep_prob", torch.tensor(1.0 - drop_prob), persistent=False)

    def extra_repr(self) -> str:
        return f"drop_prob={self.drop_prob:.4f}"

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or not self.use_drop_path:
            return x
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.bernoulli(self.keep_prob.view(1).expand(shape))
        return x * mask / self.keep_prob


# ---------------------------------------------------------------------------
# LayerScale
# ---------------------------------------------------------------------------


class LayerScale(nn.Module):
    """Per-channel learned gamma multiplied onto a residual branch.

    Reference: Touvron et al., "Going deeper with Image Transformers"
    (CaiT, 2103.17239). Each residual branch gets its own ``gamma``
    vector of shape ``(dim,)`` initialised near zero (default 1e-4).
    Deep transformers train stably without careful learning-rate warmup
    because every branch starts out as an approximate no-op.

    Intended use: wrap the branch BEFORE DropPath (LayerScale always
    runs; DropPath may zero the whole branch at training time).
    """

    def __init__(self, dim: int, init_value: float = 1e-4) -> None:
        super().__init__()
        self.gamma = nn.Parameter(init_value * torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.gamma


# ---------------------------------------------------------------------------
# Internal mask helper
# ---------------------------------------------------------------------------


def _build_adjacency_mask(
    valid_q: Tensor | None,
    valid_k: Tensor | None,
    Nq: int,
) -> Tensor | None:
    """Build an asymmetric ``(B, 1, Nq, Nk)`` adjacency mask from validity
    arrays, where ``True`` marks positions to MASK OUT.

    Returns ``None`` if no masking is needed (both valid arrays absent) —
    this lets SDPA pick its fastest kernel. Under tracing / torch.compile
    the mask is still None when validity arrays are absent; callers that
    require a materialised mask should pass explicit validity.

    ``Nq`` is only used to synthesise an all-valid query mask when
    ``valid_q is None`` but ``valid_k`` is given (cross-attention where
    queries are assumed fully real).
    """
    if valid_q is None and valid_k is None:
        return None

    if valid_q is not None and valid_k is None:
        valid_k = valid_q
    if valid_k is not None and valid_q is None:
        B = valid_k.shape[0]
        device = valid_k.device
        valid_q = torch.ones(B, Nq, dtype=torch.bool, device=device)

    invalid_q = ~valid_q
    invalid_k = ~valid_k
    pair_invalid = invalid_q[:, :, None] | invalid_k[:, None, :]
    return pair_invalid.unsqueeze(1)  # (B, 1, Nq, Nk)


# ---------------------------------------------------------------------------
# Headwise Attend (batched, SDPA or manual)
# ---------------------------------------------------------------------------


class Attend(nn.Module):
    """Batched headwise attention. Accepts already-projected
    ``(B, H, Nq, D_head)`` q and ``(B, H, Nk, D_head)`` k/v and returns
    ``(B, H, Nq, D_head)``.

    Features:

    * SDPA path (``torch.nn.functional.scaled_dot_product_attention``) with
      configurable backends via ``sdp_backend`` dict.
    * Manual path (einsum softmax) — required for talking heads, since
      SDPA's fused softmax prevents head mixing.
    * QK norm: optional LayerNorm/RMSNorm on per-head q and k before the
      dot product (Dehghani et al., 2302.05442).
    * Talking heads: learned ``Linear(H, H)`` projections before and after
      softmax (Shazeer et al., 2003.02436).
    * Dropout applied either inside SDPA or on the attention weights of
      the manual path.

    Masks follow the "True = masked out" convention at this internal
    boundary. The `Attention` wrapper converts `valid` (True = real) to
    this form before calling.
    """

    _SDP_BACKENDS: dict[str, str] = {
        "enable_math": "MATH",
        "enable_flash": "FLASH_ATTENTION",
        "enable_mem_efficient": "EFFICIENT_ATTENTION",
        "enable_cudnn": "CUDNN_ATTENTION",
    }

    def __init__(
        self,
        heads: int,
        dim_head: int,
        dropout_p: float = 0.1,
        talking_heads: bool = False,
        qk_norm_type: str | None = None,
        sdp_backend: dict[str, bool] | None = None,
    ) -> None:
        super().__init__()
        if talking_heads and sdp_backend is not None:
            raise ValueError(
                "talking_heads requires the manual attention path but sdp_backend was specified; "
                "the two are mutually exclusive (SDPA's fused softmax blocks post-softmax head mixing)."
            )

        self.heads = heads
        self.dim_head = dim_head
        self.dropout_p = dropout_p
        self.talking_heads = talking_heads
        self.qk_norm = qk_norm_type is not None

        self.use_sdp = False
        if sdp_backend is not None:
            self._setup_sdp_attention(sdp_backend)

        self.softmax = nn.Softmax(dim=-1)

        if self.dropout_p > 0.0 and not self.use_sdp:
            self.dropout = nn.Dropout(dropout_p)

        if self.qk_norm:
            self.q_norm, _ = select_norm(qk_norm_type, dim_head, allowed={"LayerNorm", "RMSNorm"})
            self.k_norm, _ = select_norm(qk_norm_type, dim_head, allowed={"LayerNorm", "RMSNorm"})

        if talking_heads:
            self.talking_pre = nn.Linear(heads, heads, bias=False)
            self.talking_post = nn.Linear(heads, heads, bias=False)

        # Large finite negative under talking heads (to survive the
        # post-softmax head-mixing matmul without NaN); -inf otherwise.
        self._mask_value: float = -1e9 if talking_heads else float("-inf")

    def _setup_sdp_attention(self, sdp_backend: dict[str, bool]) -> None:
        valid_keys = set(self._SDP_BACKENDS.keys())
        used: dict[str, bool] = {k: False for k in valid_keys}
        for key, is_used in sdp_backend.items():
            if key not in valid_keys:
                raise ValueError(f"invalid key '{key}' in sdp_backend; valid keys are {sorted(valid_keys)}.")
            used[key] = is_used

        if not any(used.values()):
            self.use_sdp = False
            return

        self.use_sdp = True
        self._sdp_backend_keys: list[str] = [k for k, v in used.items() if v]

    @property
    def sdp_context_manager(self):
        backends = [getattr(SDPBackend, self._SDP_BACKENDS[k]) for k in self._sdp_backend_keys]
        return partial(torch.nn.attention.sdpa_kernel, backends=backends)

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        scale: float,
        mask: Tensor | None = None,
        bias: Tensor | None = None,
    ) -> Tensor:
        """``q``: ``(B, H, Nq, D_head)``; ``k``, ``v``: ``(B, H, Nk, D_head)``.

        ``mask``: bool, True = masked out. ``bias``: additive float,
        broadcastable to attention-logit shape.
        """
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)

        if self.use_sdp:
            return self._sdp_attention(q, k, v, scale, mask, bias)
        return self._manual_attention(q, k, v, scale, mask, bias)

    def _sdp_attention(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        scale: float,
        mask: Tensor | None,
        bias: Tensor | None,
    ) -> Tensor:
        dropout_p = self.dropout_p if self.training else 0.0

        additive: Tensor | None = None
        if mask is not None:
            additive = torch.zeros_like(mask, dtype=q.dtype)
            additive = additive.masked_fill(mask, self._mask_value)
        if bias is not None:
            additive = bias if additive is None else additive + bias

        with self.sdp_context_manager():
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=additive, dropout_p=dropout_p, scale=scale)

        # Fully-masked rows produce NaNs via 0/0 in softmax; zero them out
        # so downstream norms don't propagate NaN. Padded queries' outputs
        # are discarded anyway by the block's residual+valid contract.
        return torch.nan_to_num(out)

    def _manual_attention(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        scale: float,
        mask: Tensor | None,
        bias: Tensor | None,
    ) -> Tensor:
        dots = torch.einsum("b h i d, b h j d -> b h i j", q, k) * scale

        if mask is not None:
            dots = dots.masked_fill(mask, self._mask_value)
        if bias is not None:
            dots = dots + bias

        if self.talking_heads:
            # Pre-softmax head mixing. Re-apply mask afterwards so masked
            # positions can't leak through the head-mixing matmul.
            dots = torch.einsum("b h i j, g h -> b g i j", dots, self.talking_pre.weight)
            if mask is not None:
                dots = dots.masked_fill(mask, self._mask_value)

        attn = torch.nan_to_num(self.softmax(dots))

        if self.talking_heads:
            attn = torch.einsum("b h i j, g h -> b g i j", attn, self.talking_post.weight)

        if self.dropout_p > 0.0:
            attn = self.dropout(attn)

        return torch.einsum("b h i j, b h j d -> b h i d", attn, v)


# ---------------------------------------------------------------------------
# Headwise VarlenAttend (packed Flash)
# ---------------------------------------------------------------------------


class VarlenAttend(nn.Module):
    """Packed headwise attention for varlen streams. Wraps
    ``torch.nn.attention.varlen.varlen_attn``. CUDA only (FlashAttention).

    Does not accept mask or bias: varlen packing is self-masking
    (cu_seqlens encode sequence boundaries) and the Flash kernel has no
    hook for additive bias.

    ``max_len_q`` / ``max_len_k`` accept either a Python int or a 0-d int
    tensor — ``varlen_attn`` handles both, so we pass them through
    unchanged. The canonical producer (dataloader) emits Python ints.
    """

    def __init__(
        self,
        heads: int,
        dim_head: int,
        dropout_p: float = 0.0,
        qk_norm_type: str | None = None,
        talking_heads: bool = False,
        sdp_backend: dict[str, bool] | None = None,
    ) -> None:
        super().__init__()
        if talking_heads:
            raise ValueError(
                "talking_heads is not supported on the varlen path; use the dense attention layer "
                "for talking-heads training."
            )
        # sdp_backend accepted for construction-API parity with `Attend`; ignored.
        del sdp_backend

        self.heads = heads
        self.dim_head = dim_head
        self.dropout_p = dropout_p
        self.qk_norm = qk_norm_type is not None

        if self.qk_norm:
            self.q_norm, _ = select_norm(qk_norm_type, dim_head, allowed={"LayerNorm", "RMSNorm"})
            self.k_norm, _ = select_norm(qk_norm_type, dim_head, allowed={"LayerNorm", "RMSNorm"})

        if self.dropout_p > 0.0:
            self.dropout = nn.Dropout(dropout_p)

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        scale: float,
        culens_q: Tensor,
        max_len_q: int | Tensor,
        culens_k: Tensor | None = None,
        max_len_k: int | Tensor | None = None,
    ) -> Tensor:
        """``q``, ``k``, ``v``: ``(T_*, H, D_head)``. cu_seqlens are ``(B+1,)`` int32."""
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)

        out = varlen_attn(
            q,
            k,
            v,
            cu_seq_q=culens_q,
            cu_seq_k=culens_k if culens_k is not None else culens_q,
            max_q=max_len_q,
            max_k=max_len_k if max_len_k is not None else max_len_q,
            scale=scale,
        )

        if self.dropout_p > 0.0:
            out = self.dropout(out)
        return out  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Attention layers: shared init + layout-specific forwards
# ---------------------------------------------------------------------------


class _AttentionBase(nn.Module):
    """Shared init for batched and varlen attention layers."""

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
        self.scale = dim_head**-0.5

        if pre_norm:
            self.norm, _ = select_norm(norm_type, dim, allowed={"LayerNorm", "RMSNorm"})

        inner_dim = dim_head * heads
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

        self.attend = self._attend_cls(
            heads,
            dim_head,
            dropout_p=dropout,
            qk_norm_type=qk_norm_type,
            talking_heads=talking_heads,
            sdp_backend=sdp_backend,
        )


class Attention(_AttentionBase):
    """Batched self- or cross-attention.

    Accepts validity masks directly; the adjacency ``(B, 1, Nq, Nk)`` mask
    is built internally. Works for symmetric self-attention
    (``valid_q is valid_k``, ``Nq == Nk``) and asymmetric cross/class-
    attention (``Nq != Nk``, different valid arrays).

    Parameters
    ----------
    x
        Query input, ``(B, Nq, D)``.
    context
        Optional key/value input, ``(B, Nk, D_kv)``. If None, uses `x`.
    valid_q
        ``(B, Nq)`` bool, True = real query token. If None, assumes all real.
    valid_k
        ``(B, Nk)`` bool, True = real key token. If None, defaults to
        ``valid_q`` (self-attention).
    bias
        Optional additive ``(B, H, Nq, Nk)`` attention-logit bias.
    """

    _attend_cls: type[nn.Module] = Attend

    def forward(
        self,
        x: Tensor,
        context: Tensor | None = None,
        valid_q: Tensor | None = None,
        valid_k: Tensor | None = None,
        bias: Tensor | None = None,
    ) -> Tensor:
        if self.pre_norm:
            x = self.norm(x)

        if context is None:
            context = x

        q = self.to_q(x)
        k, v = self.to_kv(context).chunk(2, dim=-1)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.heads) for t in (q, k, v))

        mask = _build_adjacency_mask(valid_q, valid_k, x.shape[1])
        attn = self.attend(q, k, v, self.scale, mask=mask, bias=bias)

        out = rearrange(attn, "b h n d -> b n (h d)")
        return self.to_out(out)


class VarlenAttention(_AttentionBase):
    """Variable-length self-attention."""

    _attend_cls: type[nn.Module] = VarlenAttend

    def forward(
        self,
        x: Tensor,
        culens: Tensor,
        max_len: int | Tensor,
    ) -> Tensor:
        if self.pre_norm:
            x = self.norm.varlen_forward(x, culens) if hasattr(self.norm, "varlen_forward") else self.norm(x)

        q = self.to_q(x)
        k, v = self.to_kv(x).chunk(2, dim=-1)

        q, k, v = (rearrange(t, "n (h d) -> n h d", h=self.heads) for t in (q, k, v))
        attn = self.attend(q, k, v, self.scale, culens, max_len)

        out = rearrange(attn, "n h d -> n (h d)")
        return self.to_out(out)


class ClassAttention(_AttentionBase):
    """CaiT-style class attention: CLS queries, ``[cls | main]`` keys/values.

    ``x`` are the CLS tokens ``(B, n_cls, D)``. ``context`` is the main stream
    ``(B, N, D)``. They are concatenated before the optional pre-norm so
    the normed CLS statistics reflect the full set, matching the standard
    transformer convention.
    """

    _attend_cls: type[nn.Module] = Attend

    def forward(
        self,
        x: Tensor,
        context: Tensor | None = None,
        valid_q: Tensor | None = None,
        valid_k: Tensor | None = None,
        bias: Tensor | None = None,
    ) -> Tensor:
        n_cls = x.shape[1]
        cat_context = torch.cat((x, context), dim=1) if context is not None else x

        if self.pre_norm:
            cat_context = self.norm(cat_context)

        x = cat_context[:, :n_cls]
        q = self.to_q(x)
        k, v = self.to_kv(cat_context).chunk(2, dim=-1)

        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.heads) for t in (q, k, v))
        mask = _build_adjacency_mask(valid_q, valid_k, x.shape[1])
        attn = self.attend(q, k, v, self.scale, mask=mask, bias=bias)

        out = rearrange(attn, "b h n d -> b n (h d)")
        return self.to_out(out)


class VarlenClassAttention(_AttentionBase):
    """Varlen class attention.

    ``x`` are CLS tokens ``(B, 1, D)`` — always dense because CLS sits in
    ``stream.side``. ``context`` is the packed stream ``(T, D)`` with CLS slots
    at ``culens_k[:-1]``. We re-insert the current CLS tokens before
    norming so the normalization sees them in their new state.
    """

    _attend_cls: type[nn.Module] = VarlenAttend

    def forward(
        self,
        x: Tensor,  # (B, 1, D)
        context: Tensor,  # (T, D)
        culens_q: Tensor,
        max_len_q: int | Tensor,
        culens_k: Tensor,
        max_len_k: int | Tensor,
    ) -> Tensor:
        if x.shape[1] != 1:
            raise ValueError(
                "VarlenClassAttention expects exactly one CLS token per sample; "
                "for multiple CLS tokens use the dense path."
            )

        cls_flat = x.squeeze(1)
        context = context.clone()
        context[culens_k[:-1]] = cls_flat

        if self.pre_norm:
            context = (
                self.norm.varlen_forward(context, culens_k)
                if hasattr(self.norm, "varlen_forward")
                else self.norm(context)
            )

        q_tokens = context[culens_k[:-1]]  # (B, D)

        q = self.to_q(q_tokens)
        k, v = self.to_kv(context).chunk(2, dim=-1)

        q = rearrange(q, "n (h d) -> n h d", h=self.heads)
        k, v = (rearrange(t, "n (h d) -> n h d", h=self.heads) for t in (k, v))

        attn = self.attend(
            q,
            k,
            v,
            self.scale,
            culens_q=culens_q,
            max_len_q=max_len_q,
            culens_k=culens_k,
            max_len_k=max_len_k,
        )

        out = rearrange(attn, "n h d -> n (h d)")
        out = self.to_out(out)
        return out.unsqueeze(1)  # (B, 1, D)


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------


class _AttentionBlockBase(nn.Module):
    """Shared init for batched and varlen blocks."""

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
        layer_scale_init: float | None = None,
        sdp_backend: dict[str, bool] | None = None,
    ) -> None:
        super().__init__()
        self.residual = residual
        self.is_class_attention = class_attention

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

        self.ff = select_ff_block(
            ff_block_variant,
            embedding_dim,
            mult=mlp_dim / embedding_dim,
            dropout=ff_dropout,
            norm_type=norm_type if pre_norm else None,
            output_dropout=False,
        )

        # LayerScale — per-channel learnable gamma on each residual branch,
        # initialised near zero so the branch starts as a no-op. Only
        # meaningful when `residual=True`; disabled via Identity otherwise.
        self.layer_scale_attn: nn.Module = (
            LayerScale(embedding_dim, init_value=layer_scale_init) if layer_scale_init is not None else nn.Identity()
        )
        self.layer_scale_ff: nn.Module = (
            LayerScale(embedding_dim, init_value=layer_scale_init) if layer_scale_init is not None else nn.Identity()
        )

        self.drop_path_attn = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()
        self.drop_path_ff = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()


class AttentionBlock(_AttentionBlockBase):
    """Dense attention block operating on `DenseTokenStream`.

    For self-attention: uses ``stream.valid`` for both query and key masks.
    For class-attention: CLS queries are always valid; keys span
    ``[cls | main]`` with validity ``[ones, stream.valid]``.
    """

    _attention_cls: type[_AttentionBase] = Attention
    _class_attention_cls: type[_AttentionBase] = ClassAttention

    def forward(self, stream: DenseTokenStream, bias: Tensor | None = None) -> DenseTokenStream:
        if self.is_class_attention:
            new_tokens, new_side = self._forward_class_attention(stream, bias)
        else:
            new_tokens = self._forward_self_attention(stream, bias)
            new_side = stream.side

        return DenseTokenStream(
            tokens=new_tokens,
            valid=stream.valid,
            modality_ids=stream.modality_ids,
            kinematics=stream.kinematics,
            has_kin=stream.has_kin,
            side=new_side,
        )

    def _forward_self_attention(self, stream: DenseTokenStream, bias: Tensor | None) -> Tensor:
        x = stream.tokens
        attn_out = self.attn(
            x,
            context=None,
            valid_q=stream.valid,
            valid_k=stream.valid,
            bias=bias,
        )
        x = x + self.drop_path_attn(self.layer_scale_attn(attn_out)) if self.residual else attn_out
        x = x + self.drop_path_ff(self.layer_scale_ff(self.ff(x)))
        return x

    def _forward_class_attention(self, stream: DenseTokenStream, bias: Tensor | None):
        if stream.side is None or "cls" not in stream.side.slices:
            raise RuntimeError("class-attention block requires stream.side with a CLS slice.")
        start, stop = stream.side.slices["cls"]
        cls_tokens = stream.side.tokens[:, start:stop]  # (B, n_cls, D)
        context_tokens = stream.tokens  # (B, N, D)

        B, n_cls, _ = cls_tokens.shape
        device = cls_tokens.device
        cls_valid = torch.ones(B, n_cls, dtype=torch.bool, device=device)
        full_valid_k = torch.cat([cls_valid, stream.valid], dim=1)

        attn_out = self.attn(
            cls_tokens,
            context=context_tokens,
            valid_q=cls_valid,
            valid_k=full_valid_k,
            bias=bias,
        )
        cls_out = cls_tokens + self.drop_path_attn(self.layer_scale_attn(attn_out)) if self.residual else attn_out
        cls_out = cls_out + self.drop_path_ff(self.layer_scale_ff(self.ff(cls_out)))

        # Write updated CLS back into a fresh SideTokens; main unchanged.
        new_side_tokens = stream.side.tokens.clone()
        new_side_tokens[:, start:stop] = cls_out
        new_side = SideTokens(
            tokens=new_side_tokens,
            modality_ids=stream.side.modality_ids,
            slices=stream.side.slices,
        )
        return stream.tokens, new_side


class VarlenAttentionBlock(_AttentionBlockBase):
    """Varlen attention block operating on `VarlenTokenStream`.

    Bias is not supported on the varlen path (FlashAttention has no bias
    hook). Passing one raises ``ValueError``.
    """

    _attention_cls: type[_AttentionBase] = VarlenAttention
    _class_attention_cls: type[_AttentionBase] = VarlenClassAttention

    def forward(
        self,
        stream: VarlenTokenStream,
        bias: Tensor | None = None,
    ) -> VarlenTokenStream:
        if bias is not None:
            raise ValueError(
                "VarlenAttentionBlock does not accept attention bias; the FlashAttention kernel has no "
                "hook for it. Use the dense block for pairwise-bias training."
            )

        if self.is_class_attention:
            new_tokens, new_side = self._forward_class_attention(stream)
        else:
            new_tokens = self._forward_self_attention(stream)
            new_side = stream.side

        return VarlenTokenStream(
            tokens=new_tokens,
            cu_seqlens=stream.cu_seqlens,
            max_seqlen=stream.max_seqlen,
            modality_ids=stream.modality_ids,
            kinematics=stream.kinematics,
            has_kin=stream.has_kin,
            side=new_side,
        )

    def _forward_self_attention(self, stream: VarlenTokenStream) -> Tensor:
        x = stream.tokens
        attn_out = self.attn(x, stream.cu_seqlens, stream.max_seqlen)
        x = x + self.drop_path_attn(self.layer_scale_attn(attn_out)) if self.residual else attn_out
        x = x + self.drop_path_ff(self.layer_scale_ff(self.ff.varlen_forward(x, stream.cu_seqlens)))
        return x

    def _forward_class_attention(self, stream: VarlenTokenStream):
        if stream.side is None or "cls" not in stream.side.slices:
            raise RuntimeError("class-attention block requires stream.side with a CLS slice.")
        start, stop = stream.side.slices["cls"]
        if stop - start != 1:
            raise ValueError("varlen class-attention requires exactly one CLS token per sample.")
        cls_tokens = stream.side.tokens[:, start:stop]  # (B, 1, D)

        # Build a packed `(T_full, D)` buffer: `[cls_row, main_rows...]`
        # per sample. `VarlenClassAttention` expects this layout on the key
        # side. One CLS row added per sample shifts cu_seqlens by +1 per
        # sample.
        B = cls_tokens.shape[0]
        device = cls_tokens.device
        cu_main = stream.cu_seqlens.to(torch.long)
        lens_main = cu_main[1:] - cu_main[:-1]  # (B,)
        lens_full = lens_main + 1
        cu_full = torch.zeros(B + 1, dtype=torch.int32, device=device)
        cu_full[1:] = lens_full.cumsum(0).to(torch.int32)

        # T_full is a pure shape op; no sync.
        main_T = stream.tokens.shape[0]
        T_full = main_T + B

        D = stream.tokens.shape[-1]
        full = torch.empty(T_full, D, device=device, dtype=stream.tokens.dtype)
        cls_positions = cu_full[:-1].to(torch.long)
        full[cls_positions] = cls_tokens.squeeze(1)

        sample_ids = torch.repeat_interleave(torch.arange(B, device=device), lens_main)
        within_main = torch.arange(main_T, device=device) - cu_main[:-1].repeat_interleave(lens_main)
        dest = cu_full[sample_ids].to(torch.long) + 1 + within_main
        full[dest] = stream.tokens

        # max_len_full: one host sync per forward when class-attn is
        # enabled. Acceptable — it's a single per-layer call.
        max_len_full = int(lens_full.max())
        culens_q = torch.arange(B + 1, dtype=torch.int32, device=device)

        attn_out = self.attn(
            cls_tokens,
            context=full,
            culens_q=culens_q,
            max_len_q=1,
            culens_k=cu_full,
            max_len_k=max_len_full,
        )  # (B, 1, D)

        cls_out = cls_tokens + self.drop_path_attn(self.layer_scale_attn(attn_out)) if self.residual else attn_out

        # FF on CLS with per-sample lengths of 1.
        cls_flat = cls_out.reshape(B, D)
        cls_flat = cls_flat + self.drop_path_ff(self.layer_scale_ff(self.ff.varlen_forward(cls_flat, culens_q)))
        cls_final = cls_flat.unsqueeze(1)

        new_side_tokens = stream.side.tokens.clone()
        new_side_tokens[:, start:stop] = cls_final
        new_side = SideTokens(
            tokens=new_side_tokens,
            modality_ids=stream.side.modality_ids,
            slices=stream.side.slices,
        )
        return stream.tokens, new_side


# ---------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------


class AttentionEncoder(nn.Module):
    """Stack of `AttentionBlock`s with optional CaiT-style class-attention
    final block.

    When ``class_attention=True``, the last block is a class-attention
    block: CLS tokens (from ``stream.side``) act as queries, all main
    tokens act as keys/values. This is CaiT's design (Touvron et al.,
    2103.17239) — let CLS attend after the main stream is already well
    contextualised, and don't let CLS perturb per-token representations
    until that point.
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
    ) -> None:
        super().__init__()
        self.class_attention = class_attention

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
        bias: Tensor | None = None,
    ) -> DenseTokenStream:
        for layer in self.layers:
            stream = layer(stream, bias=bias)
        return stream


class VarlenAttentionEncoder(AttentionEncoder):
    """Varlen counterpart to `AttentionEncoder`. Same block composition,
    varlen kernel dispatch inside each block. Does not accept attention
    bias; pairwise features are a dense-path-only feature.
    """

    _block_cls: type[nn.Module] = VarlenAttentionBlock

    def forward(  # type: ignore[override]
        self,
        stream: VarlenTokenStream,
        bias: Tensor | None = None,
    ) -> VarlenTokenStream:
        if bias is not None:
            raise ValueError("VarlenAttentionEncoder does not accept attention bias.")
        for layer in self.layers:
            stream = layer(stream)
        return stream
