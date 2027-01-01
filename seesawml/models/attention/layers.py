import torch
import torch.nn.functional as F
from torch import nn

from seesawml.models.attention.attend import PairBias, VarlenAttend
from seesawml.models.components.norms import select_norm
from seesawml.utils.varlen_ops import prepend_values_per_sample

# keys and values of the tokens so far, `(B, H, t, D_head)` each
KeyValueCache = tuple[torch.Tensor, torch.Tensor]


class _AttentionBase(nn.Module):
    """The pre-norm, the projections and the gate that the attention layers share, around the `attend` they run."""

    def __init__(
        self,
        attend: VarlenAttend,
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
        """Multiply the merged head output by the gate `sigmoid(x W_g)`.

        The gate acts on each element, so this equals gating every head before the merge.

        Parameters
        ----------
        out : torch.Tensor
            Merged head output, `(..., heads * dim_head)`.
        x : torch.Tensor
            Query input after the pre-norm, `(..., dim)`.

        Returns
        -------
        torch.Tensor
            Gated output with the shape of `out`, or `out` itself without `gated`.
        """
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
        bias: PairBias | None = None,
        causal: bool = False,
    ) -> torch.Tensor:
        """Run self-attention within each sequence of the pack.

        Parameters
        ----------
        x : torch.Tensor
            Packed tokens, `(T, D)`.
        cu_seqlens : torch.Tensor
            Cumulative sequence lengths of `x`, `(B + 1,)`.
        max_seqlen : int
            Upper bound of the sequence lengths in `x`.
        bias : PairBias, optional
            Bias between the objects of each event, added to the attention logits. `None` adds no bias.
        causal : bool, default False
            Whether each token attends only to itself and the tokens before it in its sequence.

        Returns
        -------
        torch.Tensor
            Attention output for each token, `(T, D)`.
        """
        if self.pre_norm:
            x = self.norm(x)

        q = self.to_q(x)
        k, v = self.to_kv(x).chunk(2, dim=-1)

        q, k, v = (self._split_heads(t) for t in (q, k, v))
        attn = self.attend(
            q, k, v, self.scale, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, bias=bias, causal=causal
        )

        out = self._merge_heads(attn)
        return self.to_out(self._gate(out, x))

    def step(
        self, x: torch.Tensor, cache: KeyValueCache | None, key_valid: torch.Tensor
    ) -> tuple[torch.Tensor, KeyValueCache]:
        """Run causal self-attention on the next token of every sequence.

        Token after token this gives the output of a causal `forward` over the whole sequences, without dropout.

        Parameters
        ----------
        x : torch.Tensor
            The next token of each sequence, `(B, 1, D)`.
        cache : KeyValueCache or None
            Keys and values of the tokens before it. `None` for the first token.
        key_valid : torch.Tensor
            `(B, t + 1)` bool, which of the tokens up to this one each sequence has. The others are left out.

        Returns
        -------
        tuple[torch.Tensor, KeyValueCache]
            Attention output for the token, `(B, 1, D)`, and the cache with its key and value.
        """
        if self.pre_norm:
            x = self.norm(x)

        q = self.to_q(x)
        k, v = self.to_kv(x).chunk(2, dim=-1)
        q, k, v = (self._split_heads(t).transpose(1, 2) for t in (q, k, v))  # (B, H, 1, D_head)

        if self.attend.qk_norm:
            q, k = self.attend.q_norm(q), self.attend.k_norm(k)

        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)

        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=key_valid[:, None, None, :], scale=self.scale)

        out = self._merge_heads(attn.transpose(1, 2))
        return self.to_out(self._gate(out, x)), (k, v)


class VarlenClassAttention(_AttentionBase):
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
        """Run class attention.

        Parameters
        ----------
        x : torch.Tensor
            Class tokens, `(B, n_cls, D)`.
        context : torch.Tensor
            Packed main stream without the class tokens, `(T, D)`.
        cu_seqlens : torch.Tensor
            Cumulative sequence lengths of `context`, `(B + 1,)`.
        max_seqlen : int
            Upper bound of the sequence lengths in `context`, without the class tokens.

        Returns
        -------
        torch.Tensor
            Updated class tokens, `(B, n_cls, D)`.
        """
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
        """Run cross-attention from each sequence of `x` to the same sequence of `context`.

        Parameters
        ----------
        x : torch.Tensor
            Packed query tokens, `(T_q, D)`.
        context : torch.Tensor
            Packed key/value tokens, `(T_k, D)`.
        cu_seqlens_q : torch.Tensor
            Cumulative sequence lengths of `x`, `(B + 1,)`.
        cu_seqlens_k : torch.Tensor
            Cumulative sequence lengths of `context`, `(B + 1,)`.
        max_seqlen_q : int
            Upper bound of the sequence lengths in `x`.
        max_seqlen_k : int
            Upper bound of the sequence lengths in `context`.

        Returns
        -------
        torch.Tensor
            Attention output for each query token, `(T_q, D)`.
        """
        if self.pre_norm:
            x = self.norm(x)
            context = self.context_norm(context)

        q = self.to_q(x)
        k, v = self.to_kv(context).chunk(2, dim=-1)

        q, k, v = (self._split_heads(t) for t in (q, k, v))
        attn = self.attend(q, k, v, self.scale, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k)

        out = self._merge_heads(attn)
        return self.to_out(self._gate(out, x))
