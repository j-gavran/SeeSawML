from typing import Any

import torch
import torch.nn as nn
from einops import rearrange
from torch.nn.attention.varlen import varlen_attn

from seesawml.models.transformers.attention import (
    VarlenAttend,
    VarlenClassAttention,
    _AttentionBase,
    _AttentionBlockBase,
)
from seesawml.models.transformers.attention_config import AttentionEncoderConfig
from seesawml.models.transformers.norms import select_norm
from seesawml.models.transformers.part.particle_transformer import EncoderOutput, ParticleTransformer


class LearnedLowRankBias(nn.Module):
    def __init__(
        self,
        particle_dim: int,
        n_heads: int,
        norm_type: str = "RMSNorm",
        dropout_p: float = 0.0,
        rank: int = 4,
        hidden_dim: int = 64,
    ) -> None:
        """Learned low-rank bias for pairwise interactions.

        Parameters
        ----------
        particle_dim: int
            Dimensionality of particle features.
        n_heads: int
            Number of attention heads.
        norm_type: str
            Type of normalization to use in the MLPs (e.g., "RMSNorm", "LayerNorm").
        dropout_p: float
            Dropout probability in the MLPs.
        rank: int
            Rank of the low-rank bias (number of factors).

        U_ij ~ sum_r  P_r(x_i) Q_r(x_j)   summed over rank dimension
             = (P(x_i) * Q(x_j)).sum(-1)    elementwise mul then sum

        P and Q are separate MLPs operating on individual particles.
        Their dot product implicitly reconstructs pairwise interactions.

        rank: how many factors — 4 is usually enough for ParT features
        """
        super().__init__()
        self.rank = rank
        self.n_heads = n_heads

        self.P = self._build_mlp(particle_dim, hidden_dim, n_heads * rank, norm_type, dropout_p)
        self.R = self._build_mlp(particle_dim, hidden_dim, n_heads * rank, norm_type, dropout_p)

        self.reset_parameters()

    @staticmethod
    def _build_mlp(in_dim: int, hidden_dim: int, out_dim: int, norm_type: str, dropout_p: float) -> nn.Sequential:
        layers: list[nn.Module] = [
            nn.Linear(in_dim, hidden_dim),
            select_norm(norm_type, hidden_dim, allowed={"RMSNorm", "LayerNorm"})[0],
            nn.GELU(),
        ]

        if dropout_p > 0.0:
            layers.append(nn.Dropout(dropout_p))

        layers.append(nn.Linear(hidden_dim, out_dim))

        return nn.Sequential(*layers)

    def reset_parameters(self) -> None:
        for mlp in (self.P, self.R):
            input_linear: nn.Linear = mlp[0]  # type: ignore[assignment]
            output_linear: nn.Linear = mlp[-1]  # type: ignore[assignment]

            nn.init.xavier_uniform_(input_linear.weight, gain=nn.init.calculate_gain("leaky_relu", 0.1))
            nn.init.zeros_(input_linear.bias)

            nn.init.normal_(output_linear.weight, std=0.02)
            nn.init.zeros_(output_linear.bias)

    def extra_repr(self):
        return f"rank={self.rank}, n_heads={self.n_heads}"

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [total_tokens, particle_dim]
        T = x.shape[0]

        p = self.P(x).reshape(T, self.n_heads, self.rank)
        r = self.R(x).reshape(T, self.n_heads, self.rank)

        # returns p, r: [total_tokens, n_heads, rank]
        return p, r


class JaggedLowRankBias(nn.Module):
    def __init__(
        self,
        numer_feature_counts: list[int],
        n_heads: int,
        norm_type: str = "RMSNorm",
        dropout_p: float = 0.0,
        rank: int = 4,
        hidden_dim: int = 64,
    ) -> None:
        """Per-object learned low-rank bias for particle collections.

        Each object type (electrons, muons, jets, ...) has different raw features
        and gets its own (P_t, R_t) MLP pair, but all map to the same shared
        output space [n_heads, rank]. Cross-type pairwise interactions work
        naturally: P_t(x_i) * R_s(x_j) is well-defined.

        After computing per-type factors, they are concatenated and reordered
        via culens_perm to match the varlen token layout.

        Parameters
        ----------
        numer_feature_counts: list[int]
            Number of raw numerical features for each object type (from JaggedPreprocessor).
        n_heads: int
            Number of attention heads (must match the attention blocks).
        norm_type: str
            Type of normalization to use in the MLPs (e.g., "RMSNorm", "LayerNorm").
        dropout_p: float
            Dropout probability in the MLPs.
        rank: int
            Rank of the low-rank bias (number of factors).
        hidden_dim: int
            Hidden dimension of the MLPs computing the bias factors.
        """
        super().__init__()
        self.n_heads = n_heads
        self.rank = rank

        # per-type BatchNorm to normalize raw features before the MLPs
        self.input_norms = nn.ModuleList(
            [nn.BatchNorm1d(count) if count > 0 else nn.Identity() for count in numer_feature_counts]
        )

        self.biases = nn.ModuleList(
            [
                LearnedLowRankBias(
                    count,
                    n_heads,
                    norm_type=norm_type,
                    dropout_p=dropout_p,
                    rank=rank,
                    hidden_dim=hidden_dim,
                )
                for count in numer_feature_counts
            ]
        )

    def forward(
        self,
        Xs: list[torch.Tensor],
        numer_jagged_idx: nn.ParameterList,
        culens_perm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-object low-rank bias factors and reorder for varlen attention.

        Parameters
        ----------
        Xs : list[torch.Tensor]
            Per-object raw feature tensors, each [n_tokens_t, features_t].
        numer_jagged_idx : nn.ParameterList
            Per-object numerical feature index tensors (from JaggedPreprocessor).
        culens_perm : torch.Tensor
            Permutation to interleave per-object tokens into varlen layout.

        Returns
        -------
        p, r : tuple[torch.Tensor, torch.Tensor]
            Low-rank bias factors, each [total_tokens, n_heads, rank], reordered to match the varlen token order.
        """
        ps: list[torch.Tensor] = []
        rs: list[torch.Tensor] = []

        for t in range(len(Xs)):
            idx = numer_jagged_idx[t]

            if idx.numel() == 0:
                # no numerical features for this type — zero bias factors
                T = Xs[t].shape[0]
                device = Xs[t].device
                ps.append(torch.zeros(T, self.n_heads, self.rank, device=device))
                rs.append(torch.zeros(T, self.n_heads, self.rank, device=device))
            else:
                x_num = torch.index_select(Xs[t], dim=1, index=idx)
                x_num = self.input_norms[t](x_num)
                p, r = self.biases[t](x_num)
                ps.append(p)
                rs.append(r)

        # concatenate all types then reorder to match varlen interleaved layout
        p_all = torch.cat(ps, dim=0)[culens_perm]
        r_all = torch.cat(rs, dim=0)[culens_perm]

        return p_all, r_all


class VarlenLowRankBiasAttention(_AttentionBase):
    """Variable-length self-attention with concatenated low-rank pairwise bias.

    Instead of adding a bias to attention logits, the low-rank factors (p, r)
    are concatenated onto Q and K respectively. The standard dot product then
    computes:  qk + pr  = content attention + pairwise bias in a single operation
    compatible with flash attention.

    """

    _attend_cls: type[nn.Module] = VarlenAttend

    def forward(
        self,
        x: torch.Tensor,
        culens: torch.Tensor,
        max_len: int,
        p: torch.Tensor,
        r: torch.Tensor,
    ) -> torch.Tensor:
        if self.pre_norm:
            x = self.norm.varlen_forward(x, culens)

        q = rearrange(self.to_q(x), "n (h d) -> n h d", h=self.heads)

        k, v = self.to_kv(x).chunk(2, dim=-1)
        k = rearrange(k, "n (h d) -> n h d", h=self.heads)
        v = rearrange(v, "n (h d) -> n h d", h=self.heads)

        # apply QK norm before concatenation (norms shouldn't touch bias factors)
        if self.qk_norm:
            q, k = self.attend.q_norm(q), self.attend.k_norm(k)  # type: ignore[operator]

        # concatenate low-rank bias factors onto Q and K
        # QK^T becomes (q||p)(k||r)^T = qk^T + pr^T
        q_biased = torch.cat([q, p], dim=-1)  # [T, H, d+R]
        k_biased = torch.cat([k, r], dim=-1)  # [T, H, d+R]

        # flash attention requires all head dims equal and a multiple of 8
        # pad v with zeros to match q/k dim, then slice output back to d
        head_dim_qk = q_biased.shape[-1]
        head_dim_v = v.shape[-1]
        v = torch.nn.functional.pad(v, (0, head_dim_qk - head_dim_v))  # [T, H, d+R]

        # pad to multiple of 8 if needed
        pad = (8 - head_dim_qk % 8) % 8
        if pad > 0:
            q_biased = torch.nn.functional.pad(q_biased, (0, pad))
            k_biased = torch.nn.functional.pad(k_biased, (0, pad))
            v = torch.nn.functional.pad(v, (0, pad))

        scale = head_dim_qk**-0.5  # scale by true dim, not padded

        attn = varlen_attn(
            q_biased,
            k_biased,
            v,
            cu_seq_q=culens,
            cu_seq_k=culens,
            max_q=max_len,
            max_k=max_len,
            scale=scale,
        )

        # slice back to original v head dim
        attn = attn[:, :, :head_dim_v]  # type: ignore[call-overload]

        out = rearrange(attn, "n h d -> n (h d)")
        return self.to_out(out)


class VarlenLowRankBiasAttentionBlock(_AttentionBlockBase):
    """Variable-length attention block with low-rank pairwise bias.

    Includes a per-head learned gate that controls the magnitude of the
    low-rank bias relative to content attention. Initialized small so the
    bias starts subdominant and the model learns to scale it up.

    """

    _attention_cls: type[_AttentionBase] = VarlenLowRankBiasAttention
    _class_attention_cls: type[_AttentionBase] = VarlenClassAttention

    def __init__(self, *args: Any, rank: int = 4, bias_gate_init: float | None = 0.1, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if bias_gate_init is not None:
            heads = self.attn.heads
            # per-head learned gate for the low-rank bias subspace: [1, H, R]
            # initialized small so pr starts subdominant to qk
            self.bias_gate: nn.Parameter | None = nn.Parameter(torch.full((1, heads, rank), bias_gate_init))
        else:
            self.bias_gate = None

    def forward(
        self,
        x: torch.Tensor,
        culens_q: torch.Tensor,
        max_len_q: int,
        p: torch.Tensor,
        r: torch.Tensor,
    ) -> torch.Tensor:
        # scale bias factors by per-head learned gate (if enabled)
        p_scaled = self.bias_gate.to(dtype=p.dtype) * p if self.bias_gate is not None else p
        attn_out = self.attn(x, culens_q, max_len_q, p_scaled, r)

        if self.residual:
            x = x + self.drop_path_attn(attn_out)
        else:
            x = attn_out

        x = x + self.drop_path_ff(self.ff.varlen_forward(x, culens_q))
        return x


class LowRankBiasParticleTransformer(ParticleTransformer):
    def __init__(
        self,
        attn_config: AttentionEncoderConfig,
        *args: Any,
        rank: int = 4,
        low_rank_bias_norm_type: str = "RMSNorm",
        bias_gate_init: float = 0.1,
        **kwargs: Any,
    ) -> None:
        super().__init__(attn_config, *args, **kwargs)

        if not self.use_varlen:
            raise ValueError("Low rank bias attention only supports variable-length input (varlen)!")

        block_config = attn_config.block

        # flash attention requires head_dim to be a multiple of 8
        # with the concatenation trick, the effective head_dim is dim_head + rank
        effective_head_dim = block_config.dim_head + rank
        if effective_head_dim % 8 != 0:
            raise ValueError(
                f"dim_head + rank must be a multiple of 8 for flash attention, "
                f"got {block_config.dim_head} + {rank} = {effective_head_dim}. "
                f"Adjust rank to {rank + (8 - effective_head_dim % 8) % 8} or "
                f"{rank - effective_head_dim % 8} (if positive)."
            )

        # derive per-type numerical feature counts from the preprocessor
        numer_feature_counts = [
            len(self.jagged_preprocessor.numer_jagged_idx[t])
            for t in range(len(self.jagged_preprocessor.numer_jagged_idx))
        ]

        self.jagged_low_rank_bias = JaggedLowRankBias(
            numer_feature_counts=numer_feature_counts,
            n_heads=block_config.heads,
            norm_type=low_rank_bias_norm_type,
            dropout_p=block_config.ff_dropout,
            rank=rank,
            hidden_dim=block_config.embedding_dim,
        )

        # replace particle blocks with low-rank bias variants
        n_blocks = len(self.particle_blocks)
        self.particle_blocks = nn.ModuleList(
            [
                VarlenLowRankBiasAttentionBlock(
                    embedding_dim=block_config.embedding_dim,
                    heads=block_config.heads,
                    dim_head=block_config.dim_head,
                    mlp_dim=block_config.mlp_dim,
                    attn_dropout=block_config.attn_dropout,
                    ff_dropout=block_config.ff_dropout,
                    ff_block_variant=block_config.ff_block_variant,
                    class_attention=False,
                    residual=not (attn_config.first_attn_no_residual and i == 0),
                    pre_norm=not (attn_config.first_attn_no_layernorm and i == 0),
                    norm_type=block_config.norm_type,
                    qk_norm_type=block_config.qk_norm_type,
                    talking_heads=block_config.talking_heads,
                    drop_path_rate=attn_config.drop_path_rates[i] if attn_config.drop_path_rates is not None else 0.0,
                    sdp_backend=block_config.sdp_backend,
                    rank=rank,
                    bias_gate_init=bias_gate_init,
                )
                for i in range(n_blocks)
            ]
        )

    def _encode_varlen(
        self,
        X_events: torch.Tensor,
        Xs: list[torch.Tensor],
        valid: list[torch.Tensor],
        culens: torch.Tensor,
        culens_perm: torch.Tensor,
        max_len: int,
    ) -> EncoderOutput:

        # compute low-rank bias factors from raw per-type numerical features
        # (before preprocessing, so each type uses its own feature space)
        p, r = self.jagged_low_rank_bias(
            Xs,
            self.jagged_preprocessor.numer_jagged_idx,
            culens_perm,
        )

        # standard preprocessing: embed + project + reorder
        x_jagged, culens = self.jagged_preprocessor(Xs, valid=valid, culens=culens, culens_perm=culens_perm)

        # filter low-rank bias factors to match preprocessor's valid filtering
        if p.shape[0] != x_jagged.shape[0]:
            valid_reordered = torch.cat([v.bool() for v in valid], dim=0)[culens_perm]
            p = p[valid_reordered]
            r = r[valid_reordered]

        # fuse flat embeddings if present
        if self.flat_embeddings is not None:
            x_flat = self.flat_embeddings(X_events)
            x_jagged = self.embeddings_fuser.varlen_forward(x_flat, x_jagged, culens)

        # particle attention blocks with low-rank bias
        for block in self.particle_blocks:
            x_jagged = block(x_jagged, culens_q=culens, max_len_q=max_len, p=p, r=r)

        return EncoderOutput(
            x_jagged=x_jagged,
            x_jagged_valid=None,
            particle_adjacency_mask=None,
            pairwise_bias=None,
            kinematics=None,
            culens=culens,
        )
