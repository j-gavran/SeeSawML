from collections.abc import Callable
from contextlib import AbstractContextManager
from functools import partial
from types import ModuleType
from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import nn
from torch.nested import nested_tensor_from_jagged
from torch.nn.attention import SDPBackend, sdpa_kernel

from seesawml.models.components.norms import select_norm

_SDPA_VARLEN_BACKENDS: dict[str, SDPBackend] = {
    "flash": SDPBackend.FLASH_ATTENTION,
    "mem_efficient": SDPBackend.EFFICIENT_ATTENTION,
    "cudnn": SDPBackend.CUDNN_ATTENTION,  # hangs on torch 2.12 / RTX 4090, verify before using
    "math": SDPBackend.MATH,
}

VARLEN_BACKENDS = ("triton", "kernels", *_SDPA_VARLEN_BACKENDS)

_FLASH_ATTN_KERNEL = None


def _flash_attn_kernel(flash_version: int = 2, kernel_version: int = 2) -> ModuleType:
    """Get Tri Dao's FlashAttention kernel from the Hugging Face Hub."""
    global _FLASH_ATTN_KERNEL

    if _FLASH_ATTN_KERNEL is None:
        from kernels import get_kernel

        _FLASH_ATTN_KERNEL = get_kernel(f"kernels-community/flash-attn{flash_version}", version=kernel_version)

    return _FLASH_ATTN_KERNEL


@torch.compiler.disable
def kernels_varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
) -> torch.Tensor:
    """Packed varlen attention through the FlashAttention kernel.

    Same contract as `flash_bias_varlen_attention` minus the bias:
    `q: (T_q, H, D)`, `k`/`v`: `(T_k, H, D)`, int32 `cu_seqlens`. fp16/bf16
    only, head dim <= 256 (backward <= 192 on consumer sm86/sm89, odd dims
    padded to a multiple of 8 internally) and no bias support.
    """
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise RuntimeError(f"varlen_backend='kernels' needs fp16/bf16 inputs, got {q.dtype}.")

    fn = _flash_attn_kernel().flash_attn_varlen_func
    return fn(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale=softmax_scale,
    )


@torch.compiler.disable
def sdpa_varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    backend: str,
) -> torch.Tensor:
    """Packed varlen attention through one SDPA kernel.

    `q: (T_q, H, D)`, `k`/`v`: `(T_k, H, D)` with `cu_seqlens` boundaries -
    the same contract as `flash_bias_varlen_attention`, minus the bias. The
    available `backend` strings are:

    * `"flash"` - native FlashAttention varlen. fp16/bf16 only, rejects
      zero-length samples.
    * `"mem_efficient"` - memory-efficient kernel. Also takes fp32, rejects
      zero-length samples.
    * `"cudnn"` - the cuDNN fused kernel.
    * `"math"` - reference. Any dtype, any lengths, slow.
    """
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()

    off_k = cu_seqlens_k.to(torch.int64)
    qn = nested_tensor_from_jagged(q, offsets=cu_seqlens_q.to(torch.int64), max_seqlen=max_seqlen_q)
    kn = nested_tensor_from_jagged(k, offsets=off_k, max_seqlen=max_seqlen_k)
    vn = nested_tensor_from_jagged(v, offsets=off_k, max_seqlen=max_seqlen_k)

    # (B, j, H, D) -> (B, H, j, D)
    qn, kn, vn = qn.transpose(1, 2), kn.transpose(1, 2), vn.transpose(1, 2)

    with sdpa_kernel(backends=[_SDPA_VARLEN_BACKENDS[backend]]):
        out = F.scaled_dot_product_attention(qn, kn, vn, scale=softmax_scale)

    return out.transpose(1, 2).values()  # (T_q, H, D)


def bias_free_varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    backend: str,
) -> torch.Tensor:
    """A non-bias packed attention call to the non-triton backend."""

    if backend == "kernels":
        return kernels_varlen_attention(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale,
        )

    return sdpa_varlen_attention(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        backend,
    )


def varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    backend: str,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Packed attention through the `backend` kernel, returns `(T_q, H, D)`.

    Only the `triton` kernel takes the additive `(B, H, L_q, L_k)` attention-logit `bias`.
    """
    if backend != "triton":
        if bias is not None:
            raise RuntimeError(f"varlen_backend={backend!r} has no attention-bias support!")

        return bias_free_varlen_attention(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale,
            backend,
        )

    # imported here, a CPU-only torch install has no triton
    from seesawml.models.attention.flash_bias_triton import flash_bias_varlen_attention

    return flash_bias_varlen_attention(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        bias=bias,
        softmax_scale=softmax_scale,
    )


def build_adjacency_mask(
    valid_q: torch.Tensor | None,
    valid_k: torch.Tensor | None,
    Nq: int,
) -> torch.Tensor | None:
    """Build an asymmetric `(B, 1, Nq, Nk)` adjacency mask from validity
    arrays, where `True` marks positions to MASK OUT.

    Returns `None` if no masking is needed (both valid arrays absent) -
    this lets SDPA pick its fastest kernel.

    `Nq` is only used to synthesise an all-valid query mask when
    `valid_q is None` but `valid_k` is given (cross-attention where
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

    invalid_q, invalid_k = ~valid_q, ~valid_k  # type: ignore[operator]
    pair_invalid = invalid_q[:, :, None] | invalid_k[:, None, :]

    return pair_invalid.unsqueeze(1)  # (B, 1, Nq, Nk)


def scatter_pairwise_bias(bias: torch.Tensor, scatter_index: torch.Tensor, n_total: int) -> torch.Tensor:
    """Scatter a `(B, H, K, K)` pairwise-bias block into a `(B, H, N_total, N_total)`
    tensor at rows / cols given by `scatter_index` (a `(K,)` long tensor of
    positions in the full dense stream). Off-scatter positions stay at zero.
    """
    if torch.onnx.is_in_onnx_export():
        # the exporter cannot lower an `index_put` with two index tensors, so select with a
        # one-hot matmul instead: `M[i, p] = 1` iff `scatter_index[i] == p`, which makes
        # `(M^T @ X @ M)[..., p, q]` equal `X[..., i_p, i_q]` on scattered positions and 0 elsewhere
        one_hot = F.one_hot(scatter_index, num_classes=n_total).to(bias.dtype)  # (K, N_total)
        return one_hot.transpose(0, 1) @ bias @ one_hot

    # an index-put is exact in every dtype and keeps `n_total` symbolic under `torch.compile`
    b, h = bias.shape[:2]
    out = bias.new_zeros(b, h, n_total, n_total)
    out[:, :, scatter_index.unsqueeze(1), scatter_index.unsqueeze(0)] = bias
    return out


class Attend(nn.Module):
    """Batched headwise attention.

    Accepts already-projected `(B, H, Nq, D_head)` q and `(B, H, Nk, D_head)` k/v.
    Returns `(B, H, Nq, D_head)`.

    Masks follow the "True = masked out" convention. The `Attention` wrapper converts
    `valid` (True = real) to this form before calling.

    **References**

    - Vaswani et al., "Attention Is All You Need" (arXiv:1706.03762)
    - Shazeer et al., "Talking-Heads Attention" (arXiv:2003.02436)
    - Dehghani et al., "Scaling Vision Transformers to 22 Billion Parameters" (arXiv:2302.05442)
    """

    _SDP_BACKENDS: ClassVar[dict[str, str]] = {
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
        varlen_backend: str = "triton",
    ) -> None:
        super().__init__()
        if talking_heads and sdp_backend is not None:
            raise ValueError("talking_heads requires the manual attention path but sdp_backend was specified!")

        if varlen_backend not in VARLEN_BACKENDS:
            raise ValueError(f"varlen_backend must be one of {VARLEN_BACKENDS}, got {varlen_backend!r}.")

        self.varlen_backend = varlen_backend  # the kernel of `forward_varlen`
        self.heads = heads
        self.dim_head = dim_head
        self.dropout_p = dropout_p
        self.talking_heads = talking_heads
        self.qk_norm = qk_norm_type is not None

        self.use_sdp = False
        if sdp_backend is not None:
            self._setup_sdp_attention(sdp_backend)

        if self.dropout_p > 0.0 and not self.use_sdp:
            self.dropout = nn.Dropout(dropout_p)

        if self.qk_norm:
            self.q_norm, _ = select_norm(qk_norm_type, dim_head, allowed={"LayerNorm", "RMSNorm"})
            self.k_norm, _ = select_norm(qk_norm_type, dim_head, allowed={"LayerNorm", "RMSNorm"})

        if talking_heads:
            self.talking_pre = nn.Linear(heads, heads, bias=False)
            self.talking_post = nn.Linear(heads, heads, bias=False)

    def _mask_value(self, dtype: torch.dtype) -> float:
        if self.talking_heads:
            return torch.finfo(dtype).min / 2.0
        return float("-inf")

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
    def sdp_context_manager(self) -> Callable[[], AbstractContextManager[None]]:
        backends = [getattr(SDPBackend, self._SDP_BACKENDS[k]) for k in self._sdp_backend_keys]
        return partial(torch.nn.attention.sdpa_kernel, backends=backends)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        mask: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`q`: `(B, H, Nq, D_head)` and `k`, `v`: `(B, H, Nk, D_head)`.

        `mask`: bool, True = masked out. `bias`: additive float, broadcastable to attention-logit shape.
        """
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)

        if self.use_sdp:
            return self._sdp_attention(q, k, v, scale, mask, bias)

        return self._manual_attention(q, k, v, scale, mask, bias)

    def forward_varlen(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Packed attention with the qk-norm weights of `forward`, so one module serves both layouts.

        `q`: `(T_q, H, D_head)`, `k`/`v`: `(T_k, H, D_head)`. `bias` is an optional additive
        `(B, H, L_q, L_k)` attention-logit bias in per-sample local coordinates.
        """
        if self.talking_heads:
            raise RuntimeError("talking_heads has no varlen kernel. Set talking_heads to false for a packed stream.")

        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)

        out = varlen_attention(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            scale,
            self.varlen_backend,
            bias=bias,
        )

        # no varlen kernel has attention-matrix dropout, so drop the output like `VarlenAttend`
        if self.dropout_p > 0.0:
            out = F.dropout(out, p=self.dropout_p, training=self.training)

        return out

    def _manual_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        mask: torch.Tensor | None,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        dots = torch.einsum("b h i d, b h j d -> b h i j", q, k) * scale

        if bias is not None:
            dots = dots + bias

        mask_value = self._mask_value(dots.dtype)
        if mask is not None:
            dots = dots.masked_fill(mask, mask_value)

        if self.talking_heads:
            dots = torch.einsum("b h i j, g h -> b g i j", dots, self.talking_pre.weight)
            if mask is not None:
                dots = dots.masked_fill(mask, mask_value)

        # softmax in fp32 to avoid bf16/fp16 underflow on saturated logits
        attn = torch.softmax(dots, dim=-1, dtype=torch.float32).to(dots.dtype)

        if mask is not None:
            all_masked = mask.all(dim=-1, keepdim=True)
            attn = torch.where(all_masked, torch.zeros_like(attn), attn)

        if self.talking_heads:
            attn = torch.einsum("b h i j, g h -> b g i j", attn, self.talking_post.weight)

        if self.dropout_p > 0.0:
            attn = self.dropout(attn)

        return torch.einsum("b h i j, b h j d -> b h i d", attn, v)

    def _sdp_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        mask: torch.Tensor | None,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        dropout_p = self.dropout_p if self.training else 0.0

        additive: torch.Tensor | None = bias
        if mask is not None:
            if additive is None:
                additive = torch.zeros_like(mask, dtype=q.dtype)

            additive = additive.masked_fill(mask, self._mask_value(q.dtype))

        with self.sdp_context_manager():
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=additive, dropout_p=dropout_p, scale=scale)

        if mask is not None:
            all_masked = mask.all(dim=-1, keepdim=True)
            out = torch.where(all_masked, torch.zeros_like(out), out)

        return out


class VarlenAttend(nn.Module):
    """Packed varlen attention using a user selected kernel.

    The SDPA kernels have no bias support - they fit bias-free models

    Dropout is applied on the attention output (no fused kernel has
    attention-matrix dropout), matching the previous varlen behaviour.
    """

    def __init__(
        self,
        heads: int,
        dim_head: int,
        dropout_p: float = 0.0,
        qk_norm_type: str | None = None,
        talking_heads: bool = False,
        sdp_backend: dict[str, bool] | None = None,
        varlen_backend: str = "triton",
    ) -> None:
        super().__init__()
        if talking_heads:
            raise ValueError("talking_heads is not supported on the varlen path.")

        del sdp_backend  # dense-path only: the varlen kernel uses `varlen_backend`

        if varlen_backend not in VARLEN_BACKENDS:
            raise ValueError(f"varlen_backend must be one of {VARLEN_BACKENDS}, got {varlen_backend!r}.")

        self.varlen_backend = varlen_backend

        self.heads = heads
        self.dim_head = dim_head
        self.dropout_p = dropout_p
        self.qk_norm_type = qk_norm_type
        self.qk_norm = qk_norm_type is not None

        if self.qk_norm:
            self.q_norm, _ = select_norm(qk_norm_type, dim_head, allowed={"LayerNorm", "RMSNorm"})
            self.k_norm, _ = select_norm(qk_norm_type, dim_head, allowed={"LayerNorm", "RMSNorm"})

        if self.dropout_p > 0.0:
            self.dropout = nn.Dropout(dropout_p)

    def forward_self(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Packed self-attention. `q`, `k`, `v`: `(T_total, H, D_head)`.

        `bias` is an optional additive `(B, H, L, L)` attention-logit bias in
        per-sample local coordinates (`varlen_backend='triton'` only).
        """
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)

        out = varlen_attention(
            q,
            k,
            v,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            scale,
            self.varlen_backend,
            bias=bias,
        )

        if self.dropout_p > 0.0:
            out = self.dropout(out)

        return out

    def forward_cross(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
    ) -> torch.Tensor:
        """Packed cross-attention. `q`: `(T_q, H, D_head)`, `k`/`v`: `(T_k, H, D_head)`."""
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)

        out = varlen_attention(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            scale,
            self.varlen_backend,
        )

        if self.dropout_p > 0.0:
            out = self.dropout(out)

        return out
