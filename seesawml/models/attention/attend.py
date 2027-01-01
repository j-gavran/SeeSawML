from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from functools import partial
from types import ModuleType
from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import nn
from torch.nested import nested_tensor_from_jagged
from torch.nn.attention import SDPBackend, sdpa_kernel

from seesawml.models.components.norms import select_norm
from seesawml.utils.varlen_ops import pad_sequences, varlen_seq_index

_SDPA_VARLEN_BACKENDS: dict[str, SDPBackend] = {
    "flash": SDPBackend.FLASH_ATTENTION,
    "mem_efficient": SDPBackend.EFFICIENT_ATTENTION,
    "cudnn": SDPBackend.CUDNN_ATTENTION,  # hangs on torch 2.12 / RTX 4090, verify before using
}

VARLEN_BACKENDS = ("triton", "kernels", *_SDPA_VARLEN_BACKENDS, "math")

_FLASH_ATTN_KERNEL = None


def _flash_attn_kernel(flash_version: int = 2, kernel_version: int = 4) -> ModuleType:
    """Get Tri Dao's FlashAttention kernel from the Hugging Face Hub."""
    global _FLASH_ATTN_KERNEL

    if _FLASH_ATTN_KERNEL is None:
        from kernels import get_kernel

        _FLASH_ATTN_KERNEL = get_kernel(f"kernels-community/flash-attn{flash_version}", version=kernel_version)

    return _FLASH_ATTN_KERNEL


def _drop_filler(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cut the packs after their last sequence, for the kernels that take no filler rows. It waits for the GPU."""
    n_q, n_k = int(cu_seqlens_q[-1]), int(cu_seqlens_k[-1])
    return q[:n_q], k[:n_k], v[:n_k]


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
    causal: bool = False,
) -> torch.Tensor:
    """Packed varlen attention through the FlashAttention kernel.

    Same contract as `flash_bias_varlen_attention` minus the bias:
    `q: (T_q, H, D)`, `k`/`v`: `(T_k, H, D)`, int32 `cu_seqlens`. fp16/bf16
    only, head dim <= 256 (backward <= 192 on consumer sm86/sm89, odd dims
    padded to a multiple of 8 internally) and no bias support.
    """
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise RuntimeError(f"varlen_backend='kernels' needs fp16/bf16 inputs, got {q.dtype}.")

    t_q = q.shape[0]
    q, k, v = _drop_filler(q, k, v, cu_seqlens_q, cu_seqlens_k)

    fn = _flash_attn_kernel().flash_attn_varlen_func
    out = fn(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale=softmax_scale,
        causal=causal,
    )
    return F.pad(out, (0, 0, 0, 0, 0, t_q - out.shape[0]))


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
    causal: bool = False,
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
    """
    t_q = q.shape[0]
    q, k, v = _drop_filler(q, k, v, cu_seqlens_q, cu_seqlens_k)
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()

    off_k = cu_seqlens_k.to(torch.int64)
    qn = nested_tensor_from_jagged(q, offsets=cu_seqlens_q.to(torch.int64), max_seqlen=max_seqlen_q)
    kn = nested_tensor_from_jagged(k, offsets=off_k, max_seqlen=max_seqlen_k)
    vn = nested_tensor_from_jagged(v, offsets=off_k, max_seqlen=max_seqlen_k)

    # (B, j, H, D) -> (B, H, j, D)
    qn, kn, vn = qn.transpose(1, 2), kn.transpose(1, 2), vn.transpose(1, 2)

    with sdpa_kernel(backends=[_SDPA_VARLEN_BACKENDS[backend]]):
        out = F.scaled_dot_product_attention(qn, kn, vn, is_causal=causal, scale=softmax_scale)

    out = out.transpose(1, 2).values()  # (T_q, H, D), without the filler
    return F.pad(out, (0, 0, 0, 0, 0, t_q - out.shape[0]))


@dataclass
class PairBias:
    """Hold the attention bias between the objects of each event.

    The bias is the same in both directions, so every pair of objects is stored once.

    Attributes
    ----------
    rows : torch.Tensor
        `(P, H)`, the bias of each pair in every head. The pairs of an event have the order (0, 0), (1, 0), (1, 1),
        (2, 0) and so on.
    starts : torch.Tensor
        `(B,)` long, the first row of each event.
    slots : torch.Tensor
        `(T,)` long, the number of the object that each token stands for, counted from 0 in every event and negative
        for a token without a bias. Two tokens of an event never share a slot.

    Examples
    --------
    One event with an event token and two jets, for one head:

    ```python
    bias = PairBias(
        rows=torch.tensor([[0.1], [0.2], [0.3]]),  # jet 0 with itself, jet 1 with jet 0, jet 1 with itself
        starts=torch.tensor([0]),
        slots=torch.tensor([-1, 0, 1]),  # event token, jet 0, jet 1
    )

    bias.dense(torch.tensor([[-1, 0, 1]]))[0, 0]
    #               event  jet 0  jet 1
    # event token    0.0    0.0    0.0
    # jet 0          0.0    0.1    0.2
    # jet 1          0.0    0.2    0.3
    ```
    """

    rows: torch.Tensor
    starts: torch.Tensor
    slots: torch.Tensor

    def dense(self, slots: torch.Tensor) -> torch.Tensor:
        """Return the bias of padded events as a table with an entry for any two tokens.

        Parameters
        ----------
        slots : torch.Tensor
            `(B, L)` long, the slot of every token, with one event per row. `slots[b, m]` is the number of the object
            that token `m` of event `b` stands for, counted from 0. It is negative for a token that is not an object
            and for the padding.

        Returns
        -------
        torch.Tensor
            `(B, H, L, L)`, where `[b, h, m, n]` is the bias between the tokens `m` and `n` of event `b` in head `h`.
            It is zero when one of the two slots is negative.
        """
        first = torch.maximum(slots.unsqueeze(2), slots.unsqueeze(1))  # (B, L, L)
        second = torch.minimum(slots.unsqueeze(2), slots.unsqueeze(1))  # (B, L, L)
        row = self.starts.view(-1, 1, 1) + first * (first + 1) // 2 + second

        # row 0, a zero row put before the others, for the pairs without a bias
        rows = F.pad(self.rows, (0, 0, 1, 0))
        return rows[torch.where(second >= 0, row + 1, 0)].permute(0, 3, 1, 2)


def math_varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    bias: PairBias | None = None,
    causal: bool = False,
) -> torch.Tensor:
    """Packed attention in plain torch: pad each sequence, run SDPA with the `bias`, unpad."""
    if cu_seqlens_q.shape[0] == 2 and torch.jit.is_tracing():
        # an exported event is one sequence without filler rows: the pack is already the padded batch
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
            attn_mask=bias.dense(bias.slots.unsqueeze(0)).to(q.dtype) if bias is not None else None,
            is_causal=causal,
            scale=softmax_scale,
        )  # (1, H, T_q, D)
        return out[0].transpose(0, 1)

    q_pad, _ = pad_sequences(q, cu_seqlens_q, max_seqlen_q)
    k_pad, valid_k = pad_sequences(k, cu_seqlens_k, max_seqlen_k)
    v_pad, _ = pad_sequences(v, cu_seqlens_k, max_seqlen_k)

    # an empty key sequence keeps its zero padding: attention over zero values gives the zero output of
    # the triton kernel, with finite gradients where masking every key would softmax to NaN
    keep = valid_k | ~valid_k.any(dim=1, keepdim=True)  # (B, L_k)
    mask = keep[:, None, None, :]  # (B, 1, 1, L_k)
    if causal:
        mask = mask & torch.ones(max_seqlen_q, max_seqlen_k, dtype=torch.bool, device=q.device).tril()

    attn_mask = mask
    if bias is not None:
        slots, valid = pad_sequences(bias.slots, cu_seqlens_q, max_seqlen_q)
        attn_mask = bias.dense(slots.masked_fill(~valid, -1)).to(q.dtype).masked_fill(~mask, float("-inf"))

    out = F.scaled_dot_product_attention(
        q_pad.transpose(1, 2),
        k_pad.transpose(1, 2),
        v_pad.transpose(1, 2),
        attn_mask=attn_mask,
        scale=softmax_scale,
    )  # (B, H, L_q, D)

    # the filler after the last sequence counts on past its end
    seq_q, pos_q = varlen_seq_index(cu_seqlens_q, q.shape[0])
    return out.transpose(1, 2)[seq_q, pos_q.clamp(max=max_seqlen_q - 1)]  # (T_q, H, D)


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
    bias: PairBias | None = None,
    causal: bool = False,
) -> torch.Tensor:
    """Packed attention through the `backend` kernel, returns `(T_q, H, D)`.

    Off CUDA every backend runs the `math` kernel. Only the `triton` and `math` kernels take the
    additive `bias` of a self-attention. In a `causal` self-attention every token attends only to
    itself and the tokens before it in its sequence.
    """
    if backend == "math" or not q.is_cuda:
        return math_varlen_attention(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale,
            bias=bias,
            causal=causal,
        )

    if backend == "triton":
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
            causal=causal,
        )

    if bias is not None:
        raise RuntimeError(f"varlen_backend={backend!r} has no attention-bias support!")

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
            causal=causal,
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
        causal=causal,
    )


class Attend(nn.Module):
    """Dense multi-head attention over padded `(B, H, N, D_head)` tensors.

    It takes projected queries, keys and values, and holds no projections of its own. Plain matrix products compute
    the attention, or one of the SDPA kernels in `sdp_backend`. Packed streams go through `VarlenAttend`.

    Parameters
    ----------
    heads : int
        Number of attention heads `H`.
    dim_head : int
        Width of each head `D_head`.
    dropout_p : float, default 0.1
        Dropout probability of the attention weights.
    qk_norm_type : str or None, default None
        Norm of the queries and the keys of each head. One of `"LayerNorm"`, `"RMSNorm"`. `None` adds no norm.
    talking_heads : bool, default False
        Mix the heads with two learned `(H, H)` matrices, one for the attention logits and one for the attention
        weights. No SDPA kernel can do that, so it needs the matrix products.
    sdp_backend : dict[str, bool] or None, default None
        SDPA kernels that PyTorch may use. The keys are `"enable_math"`, `"enable_flash"`, `"enable_mem_efficient"`
        and `"enable_cudnn"`. `None`, or a dict without a `True`, selects the matrix products.

    Note
    ----
    This class is never directly used by SeeSawML since all attention related models use the variable length inputs. It
    is only here for completeness and proof of concept. The `VarlenAttend` class is the one that is actually used in
    the models.

    References
    ----------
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
        qk_norm_type: str | None = None,
        talking_heads: bool = False,
        sdp_backend: dict[str, bool] | None = None,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.dropout_p = dropout_p
        self.qk_norm = qk_norm_type is not None
        self.talking_heads = talking_heads

        self.use_sdp = False
        if sdp_backend is not None:
            self._setup_sdp_attention(sdp_backend)

        if talking_heads and self.use_sdp:
            raise ValueError("No SDPA kernel runs talking_heads. Set sdp_backend to null.")

        if self.dropout_p > 0.0 and not self.use_sdp:
            self.dropout = nn.Dropout(dropout_p)

        if self.qk_norm:
            self.q_norm, _ = select_norm(qk_norm_type, dim_head, allowed={"LayerNorm", "RMSNorm"})
            self.k_norm, _ = select_norm(qk_norm_type, dim_head, allowed={"LayerNorm", "RMSNorm"})

        if talking_heads:
            self.talking_pre = nn.Linear(heads, heads, bias=False)
            self.talking_post = nn.Linear(heads, heads, bias=False)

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
    ) -> torch.Tensor:
        """Run attention from the queries to the keys of each sample.

        Parameters
        ----------
        q : torch.Tensor
            Queries, `(B, H, Nq, D_head)`.
        k : torch.Tensor
            Keys, `(B, H, Nk, D_head)`.
        v : torch.Tensor
            Values, `(B, H, Nk, D_head)`.
        scale : float
            Factor of the attention logits, usually `D_head**-0.5`.
        mask : torch.Tensor, optional
            Bool mask, True = masked out, broadcastable to the `(B, H, Nq, Nk)` attention logits. `None` masks nothing.

        Returns
        -------
        torch.Tensor
            Attention output for each query, `(B, H, Nq, D_head)`. It is zero for a query with every key masked.
        """
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)

        if self.use_sdp:
            return self._sdp_attention(q, k, v, scale, mask)

        return self._manual_attention(q, k, v, scale, mask)

    def _manual_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        # not `einsum`: the `Einsum` of ONNX Runtime crashes on an empty batch, such as an event without jets
        dots = torch.matmul(q, k.transpose(-2, -1)) * scale  # (B, H, Nq, Nk)

        # before the mask: the heads mix within one query and key, so a masked key reaches no other, and no inf mixes
        if self.talking_heads:
            dots = self.talking_pre(dots.transpose(1, -1)).transpose(1, -1)

        if mask is not None:
            dots = dots.masked_fill(mask, float("-inf"))

        # softmax in fp32 to avoid bf16/fp16 underflow on saturated logits
        attn = torch.softmax(dots, dim=-1, dtype=torch.float32).to(dots.dtype)

        if mask is not None:
            all_masked = mask.all(dim=-1, keepdim=True)
            attn = torch.where(all_masked, torch.zeros_like(attn), attn)

        if self.talking_heads:
            attn = self.talking_post(attn.transpose(1, -1)).transpose(1, -1)

        if self.dropout_p > 0.0:
            attn = self.dropout(attn)

        return torch.matmul(attn, v)

    def _sdp_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        dropout_p = self.dropout_p if self.training else 0.0

        additive: torch.Tensor | None = None
        if mask is not None:
            additive = torch.zeros_like(mask, dtype=q.dtype).masked_fill(mask, float("-inf"))

        with self.sdp_context_manager():
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=additive, dropout_p=dropout_p, scale=scale)

        if mask is not None:
            all_masked = mask.all(dim=-1, keepdim=True)
            out = torch.where(all_masked, torch.zeros_like(out), out)

        return out


class VarlenAttend(nn.Module):
    """Packed self-, cross- and class-attention through a user selected kernel, see `varlen_attention`.

    Dropout is applied on the attention output, as no fused kernel has attention-matrix dropout.
    """

    def __init__(
        self,
        heads: int,
        dim_head: int,
        dropout_p: float = 0.0,
        qk_norm_type: str | None = None,
        varlen_backend: str = "triton",
    ) -> None:
        super().__init__()
        if varlen_backend not in VARLEN_BACKENDS:
            raise ValueError(f"varlen_backend must be one of {VARLEN_BACKENDS}, got {varlen_backend!r}.")

        self.varlen_backend = varlen_backend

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
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        bias: PairBias | None = None,
        causal: bool = False,
    ) -> torch.Tensor:
        """`q`: `(T_q, H, D_head)` and `k`, `v`: `(T_k, H, D_head)`, equal packs in self-attention.

        `bias` is an optional additive bias of the attention logits (the `triton` and `math` kernels only).
        With `causal` every token attends only to itself and the tokens before it. Both are for
        self-attention only.
        """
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
            causal=causal,
        )

        if self.dropout_p > 0.0:
            out = self.dropout(out)

        return out
