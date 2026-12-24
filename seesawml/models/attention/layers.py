import torch
from torch import nn

from seesawml.models.attention.attend import Attend, VarlenAttend
from seesawml.models.components.norms import select_norm
from seesawml.utils.varlen_ops import prepend_values_per_sample


class _AttentionBase(nn.Module):
    """The pre-norm, the projections and the gate that the attention layers share, around the `attend` they run."""

    def __init__(
        self,
        attend: Attend | VarlenAttend,
        dim: int,
        pre_norm: bool,
        norm_type: str,
        gated: bool,
    ) -> None:
        super().__init__()
        self.heads = attend.heads
        self.dim_head = attend.dim_head
        self.pre_norm = pre_norm
        self.gated = gated
        self.scale = attend.dim_head**-0.5

        if pre_norm:
            self.norm, _ = select_norm(norm_type, dim, allowed={"LayerNorm", "RMSNorm"})

        inner_dim = attend.dim_head * attend.heads
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

        if gated:
            self.to_gate = nn.Linear(dim, inner_dim, bias=False)

        # last, as the optimizer state of a checkpoint follows the order of the parameters
        self.attend = attend

    def _split_heads(self, t: torch.Tensor) -> torch.Tensor:
        """Split the last dim `(..., H * D)` into the heads `(..., H, D)`."""
        # no `-1`, which an exported graph cannot resolve next to a token count of 0
        return t.reshape(*t.shape[:-1], self.heads, self.dim_head)

    def _merge_heads(self, t: torch.Tensor) -> torch.Tensor:
        """Merge the heads `(..., H, D)` into the last dim `(..., H * D)`."""
        return t.reshape(*t.shape[:-2], self.heads * self.dim_head)

    def _gate(self, out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Gate the concatenated head output with `sigmoid(x W_g)`, where `x`
        is the pre-normed query-side input. Elementwise on the full inner dim,
        so equivalent to gating each head's SDPA output before concatenation."""
        if not self.gated:
            return out

        return out * torch.sigmoid(self.to_gate(x))


class VarlenAttention(_AttentionBase):
    """Self-attention of a packed stream."""

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.1,
        pre_norm: bool = True,
        norm_type: str = "RMSNorm",
        qk_norm_type: str | None = None,
        gated: bool = False,
        varlen_backend: str = "triton",
    ) -> None:
        attend = VarlenAttend(heads, dim_head, dropout, qk_norm_type, varlen_backend)
        super().__init__(attend, dim, pre_norm, norm_type, gated)

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`x`: packed `(T_total, D)`. `bias`: optional additive `(B, H, L, L)`
        attention-logit bias in per-sample local coordinates."""
        if self.pre_norm:
            x = self.norm(x)

        q = self.to_q(x)
        k, v = self.to_kv(x).chunk(2, dim=-1)

        q, k, v = (self._split_heads(t) for t in (q, k, v))
        attn = self.attend(q, k, v, self.scale, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, bias=bias)

        out = self._merge_heads(attn)
        return self.to_out(self._gate(out, x))


class ClassAttention(_AttentionBase):
    """CaiT-style class attention: the class tokens of each sample query its `[class | main]` tokens."""

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.1,
        pre_norm: bool = True,
        norm_type: str = "RMSNorm",
        qk_norm_type: str | None = None,
        gated: bool = False,
        varlen_backend: str = "triton",
    ) -> None:
        attend = VarlenAttend(heads, dim_head, dropout, qk_norm_type, varlen_backend)
        super().__init__(attend, dim, pre_norm, norm_type, gated)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        """`x`: the class tokens `(B, n_cls, D)`. `context`: the packed main stream `(T, D)`. Returns `(B, n_cls, D)`."""
        B, n_cls, _ = x.shape

        # the norm acts on each token alone, so norming the two parts equals norming their concat
        if self.pre_norm:
            x = self.norm(x)
            context = self.norm(context)

        cat_context, cu_seqlens_k = prepend_values_per_sample(context, cu_seqlens, x)
        cu_seqlens_q = torch.arange(B + 1, device=x.device, dtype=torch.int32) * n_cls

        q = self._split_heads(self.to_q(x)).flatten(0, 1)  # (B * n_cls, H, D)
        k, v = self.to_kv(cat_context).chunk(2, dim=-1)
        k, v = (self._split_heads(t) for t in (k, v))

        attn = self.attend(q, k, v, self.scale, cu_seqlens_q, cu_seqlens_k, n_cls, max_seqlen + n_cls)

        out = self._merge_heads(attn).unflatten(0, (B, n_cls))
        return self.to_out(self._gate(out, x))


class CrossAttention(_AttentionBase):
    """Dense cross-attention: queries from `x`, keys/values from `context`.

    `context` is pre-normed with a dedicated norm so each stream's
    statistics stay independent (the two streams typically come from
    different distributions). Q and KV share the same embedding dim.
    """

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
        gated: bool = False,
        sdp_backend: dict[str, bool] | None = None,
    ) -> None:
        attend = Attend(heads, dim_head, dropout, qk_norm_type, talking_heads, sdp_backend)
        super().__init__(attend, dim, pre_norm, norm_type, gated)
        if pre_norm:
            self.context_norm, _ = select_norm(norm_type, dim, allowed={"LayerNorm", "RMSNorm"})

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run cross-attention.

        Parameters
        ----------
        x : torch.Tensor
            Query input, `(B, Nq, D)`.
        context : torch.Tensor
            Key/value input, `(B, Nk, D)`.
        mask : torch.Tensor or None
            Optional bool mask, True = masked out, broadcastable to the `(B, H, Nq, Nk)` attention logits.
        """
        if self.pre_norm:
            x = self.norm(x)
            context = self.context_norm(context)

        q = self.to_q(x)
        k, v = self.to_kv(context).chunk(2, dim=-1)
        q, k, v = (self._split_heads(t).transpose(1, 2) for t in (q, k, v))  # (B, H, N, D)

        attn = self.attend(q, k, v, self.scale, mask=mask)

        out = self._merge_heads(attn.transpose(1, 2))
        return self.to_out(self._gate(out, x))


class VarlenCrossAttention(_AttentionBase):
    """Packed cross-attention.

    Queries come from a packed stream `x` of length `T_q`, keys/values from
    a separate packed stream `context` of length `T_k`. The i-th sequence of
    the query pack attends only to the i-th sequence of the key pack - the
    kernel never crosses `cu_seqlens` boundaries.
    """

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.1,
        pre_norm: bool = True,
        norm_type: str = "RMSNorm",
        qk_norm_type: str | None = None,
        gated: bool = False,
        varlen_backend: str = "triton",
    ) -> None:
        attend = VarlenAttend(heads, dim_head, dropout, qk_norm_type, varlen_backend)
        super().__init__(attend, dim, pre_norm, norm_type, gated)
        if pre_norm:
            self.context_norm, _ = select_norm(norm_type, dim, allowed={"LayerNorm", "RMSNorm"})

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
    ) -> torch.Tensor:
        if self.pre_norm:
            x = self.norm(x)
            context = self.context_norm(context)

        q = self.to_q(x)
        k, v = self.to_kv(context).chunk(2, dim=-1)

        q, k, v = (self._split_heads(t) for t in (q, k, v))
        attn = self.attend(q, k, v, self.scale, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k)

        out = self._merge_heads(attn)
        return self.to_out(self._gate(out, x))
