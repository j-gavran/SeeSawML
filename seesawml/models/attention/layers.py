import torch
from einops import rearrange
from torch import nn

from seesawml.models.attention.attend import Attend, VarlenAttend
from seesawml.models.components.norms import select_norm
from seesawml.utils.varlen_ops import prepend_values_per_sample


class _AttentionBase(nn.Module):
    """Shared init for batched and varlen attention layers.

    Dense and varlen paths share parameters. A varlen-trained checkpoint
    can be loaded into the dense wrappers and produce numerically
    equivalent outputs up to FP precision - this makes ONNX
    deployment on CPU portable from GPU training.
    """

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
        gated: bool = False,
        sdp_backend: dict[str, bool] | None = None,
        varlen_backend: str = "triton",
    ) -> None:
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.pre_norm = pre_norm
        self.gated = gated
        self.scale = dim_head**-0.5

        if pre_norm:
            self.norm, _ = select_norm(norm_type, dim, allowed={"LayerNorm", "RMSNorm"})

        inner_dim = dim_head * heads
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

        if gated:
            self.to_gate = nn.Linear(dim, inner_dim, bias=False)

        self.attend = self._attend_cls(
            heads,
            dim_head,
            dropout_p=dropout,
            qk_norm_type=qk_norm_type,
            talking_heads=talking_heads,
            sdp_backend=sdp_backend,
            varlen_backend=varlen_backend,
        )

    def _gate(self, out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Gate the concatenated head output with `sigmoid(x W_g)`, where `x`
        is the pre-normed query-side input. Elementwise on the full inner dim,
        so equivalent to gating each head's SDPA output before concatenation."""
        if not self.gated:
            return out

        return out * torch.sigmoid(self.to_gate(x))


class Attention(_AttentionBase):
    """Batched self- or cross-attention.

    Callers pass a precomputed adjacency mask. Works for symmetric
    self-attention (`Nq == Nk`) and asymmetric cross/class-attention
    (`Nq != Nk`). Use `build_adjacency_mask(valid_q, valid_k, Nq)` at
    the call site to build one from per-token validity arrays.
    """

    _attend_cls: type[nn.Module] = Attend

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run attention.

        Parameters
        ----------
        x : torch.Tensor
            Query input, `(B, Nq, D)`.
        context : torch.Tensor or None
            Optional key/value input, `(B, Nk, D_kv)`. If None, uses `x`.
        mask : torch.Tensor or None
            Optional `(B, 1, Nq, Nk)` bool adjacency mask, True = masked out.
            If None, no masking is applied (SDPA picks its fastest kernel).
        bias : torch.Tensor or None
            Optional additive `(B, H, Nq, Nk)` attention-logit bias.
        """
        if self.pre_norm:
            x = self.norm(x)

        if context is None:
            context = x

        q = self.to_q(x)
        k, v = self.to_kv(context).chunk(2, dim=-1)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.heads) for t in (q, k, v))

        attn = self.attend(q, k, v, self.scale, mask=mask, bias=bias)

        out = rearrange(attn, "b h n d -> b n (h d)")
        return self.to_out(self._gate(out, x))


class VarlenAttention(_AttentionBase):
    """Variable-length self-attention via the flash-bias varlen kernel."""

    _attend_cls: type[nn.Module] = VarlenAttend
    attend: VarlenAttend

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

        q, k, v = (rearrange(t, "n (h d) -> n h d", h=self.heads) for t in (q, k, v))
        attn = self.attend.forward_self(q, k, v, self.scale, cu_seqlens, max_seqlen, bias=bias)

        out = rearrange(attn, "n h d -> n (h d)")
        return self.to_out(self._gate(out, x))


class ClassAttention(_AttentionBase):
    """CaiT-style class attention: CLS queries, `[cls | main]` keys/values.

    `x` are the CLS tokens `(B, n_cls, D)`. `context` is the main stream
    `(B, N, D)`. They are concatenated before the optional pre-norm so
    the normed CLS statistics reflect the full set, matching the standard
    transformer convention.

    `mask` is the precomputed `(B, 1, n_cls, n_cls + N)` adjacency mask.

    `forward_varlen` runs the same weights on a packed main stream, so a
    model trained on packed inputs exports to the dense path unchanged.
    """

    _attend_cls: type[nn.Module] = Attend
    attend: Attend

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
            cat_context = self.norm(cat_context)

        x = cat_context[:, :n_cls]
        q = self.to_q(x)
        k, v = self.to_kv(cat_context).chunk(2, dim=-1)

        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.heads) for t in (q, k, v))
        attn = self.attend(q, k, v, self.scale, mask=mask, bias=bias)

        out = rearrange(attn, "b h n d -> b n (h d)")
        return self.to_out(self._gate(out, x))

    def forward_varlen(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run class attention over the packed main stream `context` `(T, D)`, returns `(B, n_cls, D)`.

        `bias` is an optional additive `(B, H, n_cls, L_k)` attention-logit bias in per-sample local
        coordinates, with the keys of each sample ordered `[cls | main]`.
        """
        B, n_cls, _ = x.shape

        # the norm acts on each token alone, so norming the two parts equals norming their concat
        if self.pre_norm:
            x = self.norm(x)
            context = self.norm(context)

        # every sample attends to its own `[cls | main]` tokens, the packed form of the dense concat
        cat_context, cu_seqlens_k = prepend_values_per_sample(context, cu_seqlens, x)
        cu_seqlens_q = torch.arange(B + 1, device=x.device, dtype=torch.int32) * n_cls

        q = rearrange(self.to_q(x), "b n (h d) -> (b n) h d", h=self.heads)
        k, v = self.to_kv(cat_context).chunk(2, dim=-1)
        k, v = (rearrange(t, "n (h d) -> n h d", h=self.heads) for t in (k, v))

        attn = self.attend.forward_varlen(
            q,
            k,
            v,
            self.scale,
            cu_seqlens_q,
            cu_seqlens_k,
            n_cls,
            max_seqlen + n_cls,
            bias=bias,
        )

        out = rearrange(attn, "(b n) h d -> b n (h d)", b=B)
        return self.to_out(self._gate(out, x))


class CrossAttention(_AttentionBase):
    """Batched cross-attention: queries from `x`, keys/values from `context`.

    Unlike `Attention`, `context` is required and is pre-normed with a
    dedicated norm so each stream's statistics stay independent (the two
    streams typically come from different distributions). Q and KV share
    the same embedding dim.
    """

    _attend_cls: type[nn.Module] = Attend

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
        varlen_backend: str = "triton",
    ) -> None:
        super().__init__(
            dim,
            heads=heads,
            dim_head=dim_head,
            dropout=dropout,
            pre_norm=pre_norm,
            norm_type=norm_type,
            qk_norm_type=qk_norm_type,
            talking_heads=talking_heads,
            gated=gated,
            sdp_backend=sdp_backend,
            varlen_backend=varlen_backend,
        )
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
            Optional `(B, 1, Nq, Nk)` bool adjacency mask, True = masked out.
        """
        if self.pre_norm:
            x = self.norm(x)
            context = self.context_norm(context)

        q = self.to_q(x)
        k, v = self.to_kv(context).chunk(2, dim=-1)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.heads) for t in (q, k, v))

        attn = self.attend(q, k, v, self.scale, mask=mask)

        out = rearrange(attn, "b h n d -> b n (h d)")
        return self.to_out(self._gate(out, x))


class VarlenCrossAttention(_AttentionBase):
    """Variable-length cross-attention via the flash-bias varlen kernel.

    Queries come from a packed stream `x` of length `T_q`, keys/values from
    a separate packed stream `context` of length `T_k`. The i-th sequence of
    the query pack attends only to the i-th sequence of the key pack - the
    kernel never crosses `cu_seqlens` boundaries.
    """

    _attend_cls: type[nn.Module] = VarlenAttend
    attend: VarlenAttend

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
        varlen_backend: str = "triton",
    ) -> None:
        super().__init__(
            dim,
            heads=heads,
            dim_head=dim_head,
            dropout=dropout,
            pre_norm=pre_norm,
            norm_type=norm_type,
            qk_norm_type=qk_norm_type,
            talking_heads=talking_heads,
            gated=gated,
            sdp_backend=sdp_backend,
            varlen_backend=varlen_backend,
        )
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

        q, k, v = (rearrange(t, "n (h d) -> n h d", h=self.heads) for t in (q, k, v))
        attn = self.attend.forward_cross(q, k, v, self.scale, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k)

        out = rearrange(attn, "n h d -> n (h d)")
        return self.to_out(self._gate(out, x))
