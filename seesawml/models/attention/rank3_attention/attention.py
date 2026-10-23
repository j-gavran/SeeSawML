"""Rank-3 (triplet) attention and higher-order attention blocks.

Implements:
- ``Rank3Attend``: core trilinear attention with Hadamard / ESP / Strassen / sum-of-determinants scoring.
- ``HigherOrderAttention``: combined rank-2 + rank-3 with gated residual or
  product-of-experts mixing.
- ``HigherOrderAttentionBlock``: drop-in replacement for ``AttentionBlock``.

Key design decisions
--------------------
- **Distinct-triplet masking**: Only triplets ``(i, j, k)`` with ``j < k``,
  ``i != j``, ``i != k`` receive finite scores.  Degenerate entries (any two
  indices equal) are masked to ``-inf`` before softmax.  The ``j < k``
  constraint exploits the symmetry ``A_ijk = A_ikj`` (all three scoring
  functions are symmetric in ``j, k``).

- **Marginalisation**: For "minimal" value mode, the sum
  ``sum_{j<k} a_ijk (v_j + v_k)`` is decomposed exactly as
  ``(sum_k a_ijk) * v_j + (sum_j a_ijk) * v_k`` via two marginals,
  reducing memory from ``O(N^3 d)`` to ``O(N^2)``.  The marginals are
  *asymmetric* (``a_j != a_k`` in general) because of the ``j < k`` mask,
  but the decomposition is exact.

- **Bias decomposition**: ``B_ijk = lam_2*(U_ij + U_ik + U_jk) + lam_3*B_ijk^(3)``
  with lam_2 init 0 and lam_3 init 0.1.  The pairwise bias has already been
  optimised by rank-2 layers; starting lam_2 at 0 prevents score domination
  at init.

- **Score clamping**: Scores are clamped to ``[-C, C]`` before softmax to
  prevent overflow from bias + scoring magnitude mismatches.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import torch
from einops import rearrange
from torch import Tensor, nn

from seesawml.models.attention.attend import Attend, build_adjacency_mask
from seesawml.models.attention.layers import ClassAttention
from seesawml.models.attention.rank3_attention.rank3_config import Rank3Config
from seesawml.models.attention.residual_mods import DropPath, LayerScale
from seesawml.models.components.ff_blocks import select_ff_block
from seesawml.models.components.norms import select_norm
from seesawml.models.embeddings.config import DenseTokenStream, SideTokens


def _resolve_qk_norm_type(qk_norm_type: str | None, qk_norm: bool | None) -> str | None:
    if qk_norm_type is not None:
        return qk_norm_type
    if qk_norm:
        return "RMSNorm"
    return None


def _square_mask_to_valid(mask: Tensor | None) -> Tensor | None:
    if mask is None:
        return None
    return ~mask[:, 0].diagonal(dim1=-2, dim2=-1).bool()


def _query_mask_to_valid(mask: Tensor | None) -> Tensor | None:
    if mask is None:
        return None
    return ~mask[:, 0, :, 0].bool()


# ---------------------------------------------------------------------------
# Rank-3 core attention
# ---------------------------------------------------------------------------


class Rank3Attend(nn.Module):
    """Core rank-3 (trilinear) attention mechanism.

    Computes attention scores ``A_ijk`` over all *distinct* ordered triplets
    ``(i, j, k)`` with ``j < k``, ``i != j``, ``i != k`` and aggregates
    values accordingly.

    Parameters
    ----------
    dim_head : int
        Per-head feature dimension.
    heads : int
        Number of attention heads.
    scoring : str
        ``"hadamard"`` | ``"esp"`` | ``"strassen"``.
    value_mode : str
        ``"minimal"`` (v_j + v_k with marginalisation) | ``"rich"`` (MLP).
    dropout_p : float
        Dropout on attention weights.
    learnable_temperature : bool
        Per-head learnable temperature scalar.
    score_clamp : float
        Clamp score magnitudes to ``[-C, C]`` before softmax.
        Set <= 0 to disable.

    """

    VALID_SCORING = ("hadamard", "esp", "strassen", "sum_of_dets")
    VALID_VALUE_MODES = ("minimal", "rich")

    def __init__(
        self,
        dim_head: int,
        heads: int,
        scoring: str = "esp",
        value_mode: str = "minimal",
        dropout_p: float = 0.1,
        learnable_temperature: bool = False,
        score_clamp: float = 15.0,
        qk_norm_type: str | None = None,
    ) -> None:
        super().__init__()
        if scoring not in self.VALID_SCORING:
            raise ValueError(f"Invalid scoring '{scoring}'. Choose from {self.VALID_SCORING}.")
        if value_mode not in self.VALID_VALUE_MODES:
            raise ValueError(f"Invalid value_mode '{value_mode}'. Choose from {self.VALID_VALUE_MODES}.")

        self.scoring = scoring
        self.value_mode = value_mode
        self.dropout_p = dropout_p
        self.dim_head = dim_head
        self.heads = heads
        self.score_clamp = score_clamp

        # Preserve the historical LayerNorm-on-keys default while honoring
        # configured qk norm types when provided.
        self.qk_norm_type = qk_norm_type
        self.key_norm, _ = select_norm(qk_norm_type or "LayerNorm", dim_head, allowed={"LayerNorm", "RMSNorm"})
        self.q_norm = None
        if qk_norm_type is not None:
            self.q_norm, _ = select_norm(qk_norm_type, dim_head, allowed={"LayerNorm", "RMSNorm"})

        # Scaling: 1 / d_h  (rank-3 has one more contraction than rank-2)
        # sum_of_dets produces O(d_h^3) raw variance (quartic in inputs with
        # sqrt(d) rescaling on each wedge product), so it needs 1/d_h^2 total.
        self.scale = dim_head**-1.0
        self._sum_of_dets_extra_scale = dim_head**-0.5 if scoring == "sum_of_dets" else 1.0

        # Scoring parameters
        if scoring in ("hadamard", "esp"):
            self.W_hadamard = nn.Parameter(torch.empty(heads, dim_head, dim_head))
            nn.init.xavier_normal_(self.W_hadamard, gain=1.0 / math.sqrt(dim_head))
        if scoring == "esp":
            self.W_esp = nn.Parameter(torch.empty(heads, dim_head, dim_head))
            nn.init.xavier_normal_(self.W_esp, gain=1.0 / math.sqrt(dim_head))
            # Per-head learnable scales to balance sum vs Hadamard variance.
            # The Hadamard term has d_h/2 times the variance of the sum term
            # (from the extra d_h contraction in the elementwise product), so
            # we initialise esp_had_scale = sqrt(2/d_h) to equalise them.
            self.esp_sum_scale = nn.Parameter(torch.ones(heads))
            self.esp_had_scale = nn.Parameter(torch.full((heads,), math.sqrt(2.0 / dim_head)))
        if scoring == "sum_of_dets" and dim_head % 2 != 0:
            raise ValueError(f"sum_of_dets scoring requires even dim_head, got {dim_head}")

        # Value MLP for "rich" mode (shared across heads - per-head would
        # require grouped linear layers and the additional expressivity is
        # marginal for the parameter cost)
        if value_mode == "rich":
            self.value_mlp = nn.Sequential(
                nn.Linear(3 * dim_head, dim_head),
                nn.GELU(),
                nn.Linear(dim_head, dim_head),
            )

        # Learnable per-head temperature
        if learnable_temperature:
            self.temperature = nn.Parameter(torch.ones(heads))

        if dropout_p > 0.0:
            self.dropout = nn.Dropout(dropout_p)

        # Pre-computed distinct-triplet mask (cached as buffer, sliced at runtime)
        self._mask_N: int = 0  # current cached size
        self.onnx_safe: bool = False  # bypass buffer caching for ONNX export

        self._last_alpha: Tensor | None = None

    # ---- distinct-triplet mask ----

    def _get_distinct_triplet_mask(self, N: int, device: torch.device) -> Tensor:
        """Return ``(N, N, N)`` bool mask from cache or rebuild if N changed.

        Cached as a buffer so it moves with the model and doesn't cause
        graph breaks under ``torch.compile``.
        """
        if self.onnx_safe:
            idx = torch.arange(N, device=device)
            i, j, k = idx[:, None, None], idx[None, :, None], idx[None, None, :]
            return (i == j) | (i == k) | (j >= k)
        if self._mask_N != N:
            idx = torch.arange(N, device=device)
            i = idx[:, None, None]
            j = idx[None, :, None]
            k = idx[None, None, :]
            mask = (i == j) | (i == k) | (j >= k)
            # Store as non-persistent buffer (not saved in state_dict)
            if hasattr(self, "_dt_mask_buf"):
                del self._dt_mask_buf
            self.register_buffer("_dt_mask_buf", mask, persistent=False)
            self._mask_N = N
        return self._dt_mask_buf  # type: ignore[return-value]

    # ---- scoring ----

    def _score_hadamard(self, q: Tensor, k_bar: Tensor) -> Tensor:
        """Hadamard scoring: ``q_i . W . (k_bar_j * k_bar_k * sqrt(d))``.

        Pushes W onto q first, then uses a 3-way einsum whose autograd
        decomposition avoids expensive 5D gradient einsums.
        """
        d = self.dim_head
        q_had = torch.einsum("bhid,hde->bhie", q, self.W_hadamard)  # (B,H,N,d)
        return torch.einsum("bhid,bhjd,bhkd->bhijk", q_had, k_bar, k_bar) * math.sqrt(d)

    def _score_esp(self, q: Tensor, k_bar: Tensor) -> Tensor:
        """ESP-augmented: ``q . [W1.(k_j + k_k) + W2.(k_j * k_k * sqrt(d))]``.

        Sum part is factored into 4D dot products (no 5D tensor).
        Hadamard part pushes W onto q and uses a 3-way einsum for efficient
        backward pass.
        """
        d = self.dim_head
        # --- Sum part: factored into 4D ops, O(N^2) ---
        q_esp = torch.einsum("bhid,hde->bhie", q, self.W_esp)  # (B,H,N,d)
        A = torch.einsum("bhid,bhjd->bhij", q_esp, k_bar)  # (B,H,N,N)
        sum_score = A.unsqueeze(-1) + A.unsqueeze(-2)  # (B,H,N,N,N)
        # --- Hadamard part: 3-way einsum, efficient autograd ---
        q_had = torch.einsum("bhid,hde->bhie", q, self.W_hadamard)  # (B,H,N,d)
        had_score = torch.einsum("bhid,bhjd,bhkd->bhijk", q_had, k_bar, k_bar) * math.sqrt(d)
        # Per-head learnable scales to balance sum vs Hadamard magnitude
        s_sum = self.esp_sum_scale[None, :, None, None, None]  # (1,H,1,1,1)
        s_had = self.esp_had_scale[None, :, None, None, None]
        return s_sum * sum_score + s_had * had_score

    def _score_strassen(self, q: Tensor, k_bar: Tensor) -> Tensor:
        """Strassen: ``<q_i, k_bar_j> + <k_bar_j, k_bar_k> + <q_i, k_bar_k>``."""
        # qk[b,h,i,j] = <q_i, k_bar_j>
        qk = torch.einsum("bhid,bhjd->bhij", q, k_bar)
        # kk[b,h,j,k] = <k_bar_j, k_bar_k>
        kk = torch.einsum("bhid,bhjd->bhij", k_bar, k_bar)
        # score[b,h,i,j,k] = qk[b,h,i,j] + kk[b,h,j,k] + qk[b,h,i,k]
        #   qk.unsqueeze(-1) -> (B,H,N,N,1):  broadcasts <q_i,k_bar_j> over k
        #   kk.unsqueeze(2)  -> (B,H,1,N,N):  broadcasts <k_bar_j,k_bar_k> over i
        #   qk.unsqueeze(3)  -> (B,H,N,1,N):  broadcasts <q_i,k_bar_k> over j
        return qk.unsqueeze(-1) + kk.unsqueeze(2) + qk.unsqueeze(3)

    def _score_sum_of_dets(self, q: Tensor, k_bar: Tensor) -> Tensor:
        """Sum-of-determinants: rotation-invariant scoring via 2D wedge products.

        Splits ``d_h`` into ``P = d_h / 2`` coordinate planes.  In each plane,
        the wedge product ``w_p(a, b) = a[2p]*b[2p+1] - a[2p+1]*b[2p]`` is an
        antisymmetric bilinear form invariant under SO(2) rotations of that plane
        (cf. Roy et al., 2-simplicial transformers).

        The score is a cyclic contraction of pairwise wedge products, analogous
        to Strassen scoring but with cross products providing rotation invariance::

            A_ijk = sum_p [ w_p(q_i,k_j)*w_p(k_j,k_k)
                        - w_p(k_j,k_k)*w_p(q_i,k_k)
                        - w_p(q_i,k_k)*w_p(q_i,k_j) ]

        Symmetric in ``(j, k)``, parameter-free (like Strassen).
        """
        d = self.dim_head
        P = d // 2
        B, H, N, _ = q.shape

        # Reshape to 2D planes: (B, H, N, P, 2)
        q_2d = q.reshape(B, H, N, P, 2)
        k_2d = k_bar.reshape(B, H, N, P, 2)

        # Wedge products: w(a, b) = a[...,0]*b[...,1] - a[...,1]*b[...,0]
        # w_qk[b,h,i,j,p] = wedge(q_i, k_j) in plane p     - (B, H, N, N, P)
        w_qk = (
            q_2d[:, :, :, None, :, 0] * k_2d[:, :, None, :, :, 1]
            - q_2d[:, :, :, None, :, 1] * k_2d[:, :, None, :, :, 0]
        )
        # w_kk[b,h,j,k,p] = wedge(k_j, k_k) in plane p     - (B, H, N, N, P)
        w_kk = (
            k_2d[:, :, :, None, :, 0] * k_2d[:, :, None, :, :, 1]
            - k_2d[:, :, :, None, :, 1] * k_2d[:, :, None, :, :, 0]
        )

        # Renormalise: wedge products of LayerNorm'd vectors have O(1/d) variance;
        # multiply by sqrt(d) each so pairwise products match dot-product scale.
        w_qk = w_qk * math.sqrt(d)
        w_kk = w_kk * math.sqrt(d)

        # Cyclic contraction over planes p (symmetric in j, k):
        #   term1[i,j,k] = sum_p w_qk[i,j,p] * w_kk[j,k,p]    (shared j)
        #   term2[i,j,k] = -sum_p w_kk[j,k,p] * w_qk[i,k,p]   (shared k)
        #   term3[i,j,k] = -sum_p w_qk[i,k,p] * w_qk[i,j,p]   (shared i)
        return (
            torch.einsum("bhijp,bhjkp->bhijk", w_qk, w_kk)
            - torch.einsum("bhjkp,bhikp->bhijk", w_kk, w_qk)
            - torch.einsum("bhikp,bhijp->bhijk", w_qk, w_qk)
        )

    # ---- forward ----

    def _apply_masks_and_softmax(
        self,
        score: Tensor,
        mask: Tensor | None,
    ) -> Tensor:
        """Apply distinct-triplet + padding masks, clamp, softmax."""
        B, H, N = score.shape[:3]

        # Clamp scores for numerical stability (catches bf16 overflow to inf).
        # Masking with -inf is applied AFTER the clamp, so -inf is not lost.
        if self.score_clamp > 0:
            score = score.clamp(-self.score_clamp, self.score_clamp)

        # Distinct-triplet mask: i!=j, i!=k, j<k  (cached buffer)
        dt_mask = self._get_distinct_triplet_mask(N, score.device)
        score = score.masked_fill(dt_mask[None, None], float("-inf"))

        # Padding mask
        if mask is not None:
            score = score.masked_fill(mask, float("-inf"))

        # Softmax over (j, k) pairs.
        # All-masked rows (all -inf) -> softmax gives NaN -> nan_to_num -> 0,
        # guaranteeing zero output for impossible tuples.
        score_flat = score.reshape(B, H, N, N * N)
        alpha = torch.nan_to_num(torch.softmax(score_flat, dim=-1), nan=0.0)
        return alpha.reshape(B, H, N, N, N)

    def _compute_score(self, q: Tensor, k: Tensor) -> Tensor:
        """Compute raw rank-3 scores (before bias, masking, softmax)."""
        if self.q_norm is not None:
            q = self.q_norm(q)
        k_bar = self.key_norm(k)
        if self.scoring == "hadamard":
            score = self._score_hadamard(q, k_bar)
        elif self.scoring == "esp":
            score = self._score_esp(q, k_bar)
        elif self.scoring == "strassen":
            score = self._score_strassen(q, k_bar)
        else:
            score = self._score_sum_of_dets(q, k_bar)

        score = score * self.scale * self._sum_of_dets_extra_scale
        if hasattr(self, "temperature"):
            score = score * self.temperature[None, :, None, None, None]
        return score

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        mask: Tensor | None = None,
        bias: Tensor | None = None,
    ) -> Tensor:
        """Compute rank-3 attention output.

        Parameters
        ----------
        q, k, v : Tensor
            Shape ``(B, H, N, d_h)``.
        mask : Tensor | None
            Shape ``(B, 1, N, N, N)`` bool, ``True`` = masked (padded).
        bias : Tensor | None
            Shape ``(B, H, N, N, N)`` additive physics bias.

        Returns
        -------
        Tensor
            Shape ``(B, H, N, d_h)``.

        """
        score = self._compute_score(q, k)

        # Physics bias
        if bias is not None:
            score = score + bias

        # Masks + softmax
        alpha = self._apply_masks_and_softmax(score, mask)
        if not self.onnx_safe:
            self._last_alpha = alpha

        if self.dropout_p > 0.0 and self.training:
            alpha = self.dropout(alpha)

        # Value aggregation
        if self.value_mode == "minimal":
            return self._aggregate_minimal(alpha, v)
        return self._aggregate_rich(alpha, v)

    def _aggregate_minimal(self, alpha: Tensor, v: Tensor) -> Tensor:
        """``phi(v_j, v_k) = v_j + v_k``, using marginalisation to avoid O(N^3 d).

        With the ``j < k`` distinct-triplet mask, the marginals are
        asymmetric but the decomposition is exact::

            sum_{j<k, i!=j, i!=k} a_ijk (v_j + v_k)
                = sum_n (sum_k a[i,n,k]) * v_n  +  sum_n (sum_j a[i,j,n]) * v_n

        where the sums over k and j are restricted to nonzero alpha entries.
        """
        # Marginal over k -> weight for v_j;  marginal over j -> weight for v_k
        alpha_j = alpha.sum(dim=-1)  # (B, H, N, N)
        alpha_k = alpha.sum(dim=-2)  # (B, H, N, N)
        return torch.einsum("bhin,bhnd->bhid", alpha_j, v) + torch.einsum("bhin,bhnd->bhid", alpha_k, v)

    def _aggregate_rich(self, alpha: Tensor, v: Tensor) -> Tensor:
        """``phi(v_j, v_k) = MLP([v_j + v_k; v_j * v_k; |v_j - v_k|])``.

        The MLP weights are shared across heads.
        """
        B, H, N, d = v.shape
        # Materialise all (j, k) value pairs
        v_j = v.unsqueeze(3).expand(B, H, N, N, d)
        v_k = v.unsqueeze(2).expand(B, H, N, N, d)
        phi_input = torch.cat([v_j + v_k, v_j * v_k, (v_j - v_k).abs()], dim=-1)
        phi_out = self.value_mlp(phi_input)  # (B, H, N, N, d)
        return torch.einsum("bhijk,bhjkd->bhid", alpha, phi_out)


# ---------------------------------------------------------------------------
# Combined rank-2 + rank-3 attention
# ---------------------------------------------------------------------------


class HigherOrderAttention(nn.Module):
    """Combined rank-2 and rank-3 attention with mixing.

    Physics biases are decomposed as::

        B_ijk = lam_2 * (U_ij + U_ik + U_jk) + lam_3 * B_ijk^(3)

    with per-head learned scalars.  ``lam_2`` is initialised to 0 because the
    pairwise bias was already optimised by the preceding rank-2 layers --
    starting at full strength would dominate the rank-3 scores at init and
    fight the conservative gate initialisation (sigma(-3) ~ 0.05).

    Optionally uses a **separate key projection** for rank-3 scoring
    (``separate_rank3_keys=True``) so that keys can specialise for
    Hadamard/ESP interaction rather than reusing representations trained
    for pairwise dot products.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        rank3_config: Rank3Config,
        attn_dropout: float = 0.1,
        norm_type: str = "RMSNorm",
        qk_norm_type: str | None = None,
        sdp_backend: dict[str, bool] | None = None,
        qk_norm: bool | None = None,
        talking_heads: bool = False,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.mixing = rank3_config.mixing
        self.qk_norm_type = _resolve_qk_norm_type(qk_norm_type, qk_norm)

        inner_dim = dim_head * heads

        # Pre-norm
        self.norm, self.is_masked_norm = select_norm(norm_type, dim, allowed={"LayerNorm", "RMSNorm", "SetNorm"})

        # Q/K/V projections (shared with rank-2)
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

        # Optional separate key projection for rank-3 scoring
        self._separate_rank3_keys = rank3_config.separate_rank3_keys
        if self._separate_rank3_keys:
            self.to_k_r3 = nn.Linear(dim, inner_dim, bias=False)

        # Lazy init: near-zero output at initialisation so the rank-3 block
        # contributes ~0 via the residual connection at the start of training
        if rank3_config.lazy_init_scale > 0:
            nn.init.normal_(self.to_out.weight, std=rank3_config.lazy_init_scale / math.sqrt(dim))

        self.scale_r2 = dim_head**-0.5

        # Rank-2 attention (existing Attend module)
        self.attend_rank2 = Attend(
            heads=heads,
            dim_head=dim_head,
            dropout_p=attn_dropout,
            talking_heads=talking_heads,
            qk_norm_type=self.qk_norm_type,
            sdp_backend=sdp_backend,
        )

        # Rank-3 attention
        self.attend_rank3 = Rank3Attend(
            dim_head=dim_head,
            heads=heads,
            scoring=rank3_config.scoring,
            value_mode=rank3_config.value_mode,
            dropout_p=attn_dropout,
            learnable_temperature=rank3_config.learnable_temperature,
            score_clamp=rank3_config.score_clamp,
            qk_norm_type=self.qk_norm_type,
        )

        # Bias decomposition scalars (per-head).
        # lam_2 = 0: pairwise bias lift starts inactive -- the rank-2 layers
        # already optimise against the same pairwise bias, so rank-3 should
        # start from pure scoring and learn to incorporate pairwise signal.
        # lam_3 = 0.1: triplet physics bias starts at low strength.
        # lambda_2 is only used in gated_residual mixing (PoE folds pairwise
        # bias directly into rank-2 logits, so lambda_2 would be dead).
        if self.mixing != "product_of_experts":
            self.lambda_2 = nn.Parameter(torch.zeros(heads))
        self.lambda_3 = nn.Parameter(torch.full((heads,), 0.1))

        # Gating
        self.gate_w = nn.Linear(dim, heads, bias=True)
        nn.init.constant_(self.gate_w.bias, rank3_config.gate_init_bias)

    def _dispatch_rank2(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        mask_2d: Tensor | None,
        pairwise_bias: Tensor | None,
    ) -> Tensor:
        """Dispatch rank-2 attention to SDP or manual path."""
        return self.attend_rank2(q, k, v, self.scale_r2, mask=mask_2d, bias=pairwise_bias)

    def _add_rank3_bias_(
        self,
        score: Tensor,
        pairwise_bias: Tensor | None,
        triplet_bias: Tensor | None,
    ) -> Tensor:
        """Add composite rank-3 bias directly to *score* without materialising
        the full ``(B, H, N, N, N)`` pairwise lift.

        Each pairwise term ``pw_{ij}``, ``pw_{ik}``, ``pw_{jk}`` is broadcast
        into the 5D score on-the-fly, saving one 64 MB intermediate tensor.
        """
        if pairwise_bias is not None:
            pw = pairwise_bias  # (B, H, N, N)
            lam2 = self.lambda_2[None, :, None, None, None]
            # pw[:,:,:,:,None]  -> pw_{ij} broadcast over k
            # pw[:,:,:,None,:]  -> pw_{ik} broadcast over j
            # pw[:,:,None,:,:]  -> pw_{jk} broadcast over i
            score = score + lam2 * pw[:, :, :, :, None]
            score = score + lam2 * pw[:, :, :, None, :]
            score = score + lam2 * pw[:, :, None, :, :]

        if triplet_bias is not None:
            lam3 = self.lambda_3[None, :, None, None, None]
            score = score + lam3 * triplet_bias

        return score

    def forward(
        self,
        x: Tensor,
        mask_2d: Tensor | None = None,
        pairwise_bias: Tensor | None = None,
        triplet_bias: Tensor | None = None,
        triplet_mask: Tensor | None = None,
    ) -> Tensor:
        """Forward pass.

        Parameters
        ----------
        x : Tensor
            Shape ``(B, N, D)``.
        mask_2d : Tensor | None
            Rank-2 attention mask ``(B, 1, N, N)``, ``True`` = masked.
        pairwise_bias : Tensor | None
            Rank-2 bias ``(B, H, N, N)``.
        triplet_bias : Tensor | None
            Pure rank-3 physics bias ``(B, H, N, N, N)``.
        triplet_mask : Tensor | None
            Rank-3 padding mask ``(B, 1, N, N, N)``, ``True`` = masked.

        Returns
        -------
        Tensor
            Shape ``(B, N, D)``.

        """
        x_normed = self.norm(x, mask=_square_mask_to_valid(mask_2d) if self.is_masked_norm else None)
        q = self.to_q(x_normed)
        k, v = self.to_kv(x_normed).chunk(2, dim=-1)

        # Reshape to (B, H, N, d_h)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.heads) for t in (q, k, v))

        # ---- Rank-2 output (respects SDP backend config) ----
        out_r2 = self._dispatch_rank2(q, k, v, mask_2d, pairwise_bias)

        # ---- Separate keys for rank-3 (optional) ----
        if self._separate_rank3_keys:
            k_r3 = rearrange(self.to_k_r3(x_normed), "b n (h d) -> b h n d", h=self.heads)
        else:
            k_r3 = k

        # ---- Gate ----
        gamma = torch.sigmoid(self.gate_w(x))  # (B, N, H)
        gamma = rearrange(gamma, "b n h -> b h n 1")

        # ---- Rank-3 output + Mix ----
        if self.mixing == "gated_residual":
            # Compute score, add decomposed bias (avoids 5D pairwise lift),
            # then mask + softmax + value aggregation.
            score = self.attend_rank3._compute_score(q, k_r3)
            score = self._add_rank3_bias_(score, pairwise_bias, triplet_bias)
            alpha = self.attend_rank3._apply_masks_and_softmax(score, triplet_mask)
            if not self.attend_rank3.onnx_safe:
                self.attend_rank3._last_alpha = alpha
            if self.attend_rank3.dropout_p > 0.0 and self.attend_rank3.training:
                alpha = self.attend_rank3.dropout(alpha)
            if self.attend_rank3.value_mode == "minimal":
                out_r3 = self.attend_rank3._aggregate_minimal(alpha, v)
            else:
                out_r3 = self.attend_rank3._aggregate_rich(alpha, v)
            out = out_r2 + gamma * out_r3

        elif self.mixing == "product_of_experts":
            out_r3_poe = self._product_of_experts(
                q,
                k,
                q,
                k_r3,
                v,
                mask_2d,
                pairwise_bias,
                triplet_bias,
                triplet_mask,
            )
            out = out_r2 + gamma * out_r3_poe
        else:
            raise ValueError(f"Unknown mixing mode: {self.mixing}")

        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)

    def _product_of_experts(
        self,
        q_r2: Tensor,
        k_r2: Tensor,
        q: Tensor,
        k_r3: Tensor,
        v: Tensor,
        mask_2d: Tensor | None,
        pairwise_bias: Tensor | None,
        triplet_bias: Tensor | None,
        triplet_mask: Tensor | None,
    ) -> Tensor:
        """Product-of-experts via log-space addition.

        Since ``alpha_ij * alpha_ik * alpha_ijk`` are all softmax outputs,
        their product is proportional to::

            exp(logit_r2[i,j] + logit_r2[i,k] + logit_r3[i,j,k])

        The normalisation constants cancel, so PoE reduces to a **single
        softmax** over the sum of logits.  This is numerically far more
        stable than multiplying three small probabilities and renormalising.

        Returns the rank-3 PoE output ``(B, H, N, d_h)`` (not yet gated).
        """
        # ---- Rank-2 logits (pre-softmax scores) ----
        dots_r2 = torch.einsum("bhid,bhjd->bhij", q_r2, k_r2) * self.scale_r2
        if pairwise_bias is not None:
            dots_r2 = dots_r2 + pairwise_bias
        if mask_2d is not None:
            dots_r2 = dots_r2.masked_fill(mask_2d, float("-inf"))

        # ---- Rank-3 logits ----
        score_r3 = self.attend_rank3._compute_score(q, k_r3)

        # ---- Combine logits in log-space + decomposed bias ----
        combined = dots_r2[:, :, :, :, None] + dots_r2[:, :, :, None, :] + score_r3
        # pw[i,j] and pw[i,k] are already in dots_r2 (folded at line 656-657).
        # Add the missing pw[j,k] (key-key pairwise bias) directly - in PoE
        # the pairwise bias is part of the rank-2 expert signal, not a separate
        # learned lift, so no lambda scaling is needed (symmetric with pw_ij/pw_ik).
        if pairwise_bias is not None:
            combined = combined + pairwise_bias[:, :, None, :, :]  # pw_{jk} broadcast over i
        # Add triplet bias only (pairwise already handled above)
        combined = self._add_rank3_bias_(combined, None, triplet_bias)

        # Single softmax over combined logits
        alpha = self.attend_rank3._apply_masks_and_softmax(combined, triplet_mask)
        if not self.attend_rank3.onnx_safe:
            self.attend_rank3._last_alpha = alpha

        if self.attend_rank3.dropout_p > 0.0 and self.attend_rank3.training:
            alpha = self.attend_rank3.dropout(alpha)

        if self.attend_rank3.value_mode == "minimal":
            return self.attend_rank3._aggregate_minimal(alpha, v)
        return self.attend_rank3._aggregate_rich(alpha, v)


# ---------------------------------------------------------------------------
# Block-as-layer wrapper for the AttentionEncoder
# ---------------------------------------------------------------------------


class Rank3AttentionBlock(nn.Module):
    """Encoder layer with combined rank-2 + rank-3 attention.

    Conforms to ``AttentionBlock.forward(stream, mask, bias) -> DenseTokenStream``
    so it can be installed at user-listed indices inside an
    ``AttentionEncoder`` (mirrors the per-layer MoE pattern).

    Triplet inputs (``triplet_bias`` ``(B, H, N, N, N)`` and ``triplet_mask``
    ``(B, 1, N, N, N)``) are not part of the encoder's bias slot - they live
    on the parent ``ParticleTransformer`` as ``_current_triplet_payload`` and
    are fetched here via a non-registered backbone backref.

    Parameters
    ----------
    embedding_dim, heads, dim_head, mlp_dim
        Standard block dimensions, named to match ``_AttentionBlockBase``.
    rank3_config
        Rank-3 hyperparameters (scoring, mixing, score_clamp, ...).
    backbone_ref
        Parent backbone exposing ``_current_triplet_payload``.
        Stored via ``object.__setattr__`` so it does not register as a
        sub-module.
    """

    def __init__(
        self,
        embedding_dim: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        rank3_config: Rank3Config,
        backbone_ref: nn.Module,
        attn_dropout: float = 0.1,
        ff_dropout: float = 0.1,
        ff_block_variant: str = "SwiGLU",
        norm_type: str = "RMSNorm",
        qk_norm_type: str | None = None,
        sdp_backend: dict[str, bool] | None = None,
        talking_heads: bool = False,
        drop_path_rate: float = 0.0,
        layer_scale_init: float | None = None,
    ) -> None:
        super().__init__()

        self.attn = HigherOrderAttention(
            dim=embedding_dim,
            heads=heads,
            dim_head=dim_head,
            rank3_config=rank3_config,
            attn_dropout=attn_dropout,
            norm_type=norm_type,
            qk_norm_type=qk_norm_type,
            sdp_backend=sdp_backend,
            talking_heads=talking_heads,
        )

        self.ff = select_ff_block(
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

        # Avoid registering the parent backbone as a submodule (would
        # cause infinite recursion in state_dict/named_modules).
        object.__setattr__(self, "_backbone", backbone_ref)

        # Rank-3 blocks never act as the CaiT class block in the encoder.
        # The flag exists on AttentionBlock; expose a constant False here
        # so the encoder's class-attention handling skips us.
        self.is_class_attention = False

    def __deepcopy__(self, memo: dict[int, Any]) -> Rank3AttentionBlock:
        """Deepcopy that aliases the parent backbone instead of recursing through it.

        The backref ``_backbone`` is stored via ``object.__setattr__`` so it is
        not registered as a submodule (prevents infinite recursion in
        ``state_dict`` / ``named_modules``). The same protection is required
        for ``copy.deepcopy``: without this override, ``deepcopy`` would follow
        ``__dict__["_backbone"]``, deep-copy the entire parent ``ParticleTransformer``,
        and yield a duplicate model whose rank-3 blocks point at a stale clone.

        If the parent is already being deep-copied (its new identity is in
        ``memo``), re-point at the new parent. Otherwise alias the original
        parent unchanged.
        """
        cls = self.__class__
        new = cls.__new__(cls)
        memo[id(self)] = new
        for k, v in self.__dict__.items():
            if k == "_backbone":
                new.__dict__[k] = memo.get(id(v), v)
            else:
                new.__dict__[k] = copy.deepcopy(v, memo)
        return new

    def _apply_residual_mods(
        self,
        x: torch.Tensor,
        layer_scale: nn.Module | None,
        drop_path: nn.Module | None,
    ) -> torch.Tensor:
        if layer_scale is not None:
            x = layer_scale(x)
        if drop_path is not None:
            x = drop_path(x)
        return x

    def _fetch_triplet_payload(self) -> tuple[Tensor | None, Tensor | None]:
        """Read the triplet bias and mask the backbone stashed for this forward."""
        payload = getattr(self._backbone, "_current_triplet_payload", None)
        if payload is None:
            return None, None
        return payload  # (triplet_bias, triplet_mask)

    def forward(
        self,
        stream: DenseTokenStream,
        mask: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        *,
        triplet_bias_override: Tensor | None = None,
        triplet_mask_override: Tensor | None = None,
    ) -> DenseTokenStream:
        """Combined rank-2 + rank-3 attention block.

        ``triplet_bias_override`` / ``triplet_mask_override``: when both are
        supplied, use them instead of reading the per-forward payload from
        the backbone backref. Used by ``RoutedRank3AttentionBlock`` so it
        can pass a *gathered* (B, H, k, k, k) payload for the top-k
        subset while leaving the global backbone payload untouched.
        """
        x = stream.tokens
        if mask is None:
            mask = build_adjacency_mask(stream.valid, stream.valid, x.shape[1])

        if triplet_bias_override is not None or triplet_mask_override is not None:
            triplet_bias = triplet_bias_override
            triplet_mask = triplet_mask_override
        else:
            triplet_bias, triplet_mask = self._fetch_triplet_payload()

        attn_out = self.attn(
            x,
            mask_2d=mask,
            pairwise_bias=bias,
            triplet_bias=triplet_bias,
            triplet_mask=triplet_mask,
        )

        x = x + self._apply_residual_mods(attn_out, self.layer_scale_attn, self.drop_path_attn)
        x = x + self._apply_residual_mods(self.ff(x), self.layer_scale_ff, self.drop_path_ff)

        return DenseTokenStream(
            tokens=x,
            valid=stream.valid,
            modality_ids=stream.modality_ids,
            kinematics=stream.kinematics,
            has_kin=stream.has_kin,
            side=stream.side,
            known_max_seqlen=stream.known_max_seqlen,
        )


# ---------------------------------------------------------------------------
# Rank-3 class attention - CLS queries particle pairs  (O(N^2))
# ---------------------------------------------------------------------------


class Rank3ClassAttend(nn.Module):
    """Rank-3 class attention: a single CLS token queries particle pairs.

    Computes ``A[j, k]`` for every distinct ordered pair ``(j, k)`` with
    ``j < k`` and aggregates ``v_j + v_k`` via marginalisation.

    Score shape ``(B, H, N, N)`` - O(N^2) per event, compared to O(N^3)
    for full rank-3.  Physically motivated: the readout explicitly
    learns which particle pairs matter for classification (resonance
    pairs, b-jet pairs from H->bb, top decay products, ...).

    Parameters
    ----------
    dim_head : int
        Per-head feature dimension.
    heads : int
        Number of attention heads.
    scoring : str
        ``"hadamard"`` | ``"esp"`` | ``"strassen"`` | ``"sum_of_dets"``.
    dropout_p : float
        Dropout on attention weights.
    learnable_temperature : bool
        Per-head learnable temperature scalar.
    score_clamp : float
        Clamp score magnitudes to ``[-C, C]`` before softmax.

    """

    VALID_SCORING = ("hadamard", "esp", "strassen", "sum_of_dets")

    VALID_VALUE_MODES = ("minimal", "rich")

    def __init__(
        self,
        dim_head: int,
        heads: int,
        scoring: str = "esp",
        value_mode: str = "minimal",
        dropout_p: float = 0.1,
        learnable_temperature: bool = False,
        score_clamp: float = 15.0,
        qk_norm_type: str | None = None,
    ) -> None:
        super().__init__()
        if scoring not in self.VALID_SCORING:
            raise ValueError(f"Invalid scoring '{scoring}'. Choose from {self.VALID_SCORING}.")
        if value_mode not in self.VALID_VALUE_MODES:
            raise ValueError(f"Invalid value_mode '{value_mode}'. Choose from {self.VALID_VALUE_MODES}.")

        self.scoring = scoring
        self.value_mode = value_mode
        self.dim_head = dim_head
        self.heads = heads
        self.dropout_p = dropout_p
        self.score_clamp = score_clamp

        self.qk_norm_type = qk_norm_type
        self.key_norm, _ = select_norm(qk_norm_type or "LayerNorm", dim_head, allowed={"LayerNorm", "RMSNorm"})
        self.q_norm = None
        if qk_norm_type is not None:
            self.q_norm, _ = select_norm(qk_norm_type, dim_head, allowed={"LayerNorm", "RMSNorm"})
        self.scale = dim_head**-1.0
        self._sum_of_dets_extra_scale = dim_head**-0.5 if scoring == "sum_of_dets" else 1.0

        if scoring in ("hadamard", "esp"):
            self.W_hadamard = nn.Parameter(torch.empty(heads, dim_head, dim_head))
            nn.init.xavier_normal_(self.W_hadamard, gain=1.0 / math.sqrt(dim_head))
        if scoring == "esp":
            self.W_esp = nn.Parameter(torch.empty(heads, dim_head, dim_head))
            nn.init.xavier_normal_(self.W_esp, gain=1.0 / math.sqrt(dim_head))
            self.esp_sum_scale = nn.Parameter(torch.ones(heads))
            self.esp_had_scale = nn.Parameter(torch.full((heads,), math.sqrt(2.0 / dim_head)))
        if scoring == "sum_of_dets" and dim_head % 2 != 0:
            raise ValueError(f"sum_of_dets scoring requires even dim_head, got {dim_head}")

        if value_mode == "rich":
            self.value_mlp = nn.Sequential(
                nn.Linear(3 * dim_head, dim_head),
                nn.GELU(),
                nn.Linear(dim_head, dim_head),
            )

        if learnable_temperature:
            self.temperature = nn.Parameter(torch.ones(heads))

        if dropout_p > 0.0:
            self.dropout = nn.Dropout(dropout_p)

        self._mask_N: int = 0
        self.onnx_safe: bool = False  # bypass buffer caching for ONNX export
        self._last_alpha: Tensor | None = None

    # ---- pair mask (j < k) ----

    def _get_pair_mask(self, N: int, device: torch.device) -> Tensor:
        """Return ``(N, N)`` bool mask, True where ``j >= k``."""
        if self.onnx_safe:
            idx = torch.arange(N, device=device)
            return idx[:, None] >= idx[None, :]
        if self._mask_N != N:
            idx = torch.arange(N, device=device)
            mask = idx[:, None] >= idx[None, :]
            if hasattr(self, "_pair_mask_buf"):
                del self._pair_mask_buf
            self.register_buffer("_pair_mask_buf", mask, persistent=False)
            self._mask_N = N
        return self._pair_mask_buf  # type: ignore[return-value]

    # ---- scoring (q squeezed to (B,H,d), k_bar is (B,H,N,d)) ----

    def _score_hadamard(self, q: Tensor, k_bar: Tensor) -> Tensor:
        d = self.dim_head
        q_had = torch.einsum("bhd,hde->bhe", q, self.W_hadamard)
        return torch.einsum("bhd,bhjd,bhkd->bhjk", q_had, k_bar, k_bar) * math.sqrt(d)

    def _score_esp(self, q: Tensor, k_bar: Tensor) -> Tensor:
        d = self.dim_head
        q_esp = torch.einsum("bhd,hde->bhe", q, self.W_esp)
        A = torch.einsum("bhd,bhjd->bhj", q_esp, k_bar)
        sum_score = A.unsqueeze(-1) + A.unsqueeze(-2)
        q_had = torch.einsum("bhd,hde->bhe", q, self.W_hadamard)
        had_score = torch.einsum("bhd,bhjd,bhkd->bhjk", q_had, k_bar, k_bar) * math.sqrt(d)
        s_sum = self.esp_sum_scale[None, :, None, None]  # (1,H,1,1)
        s_had = self.esp_had_scale[None, :, None, None]
        return s_sum * sum_score + s_had * had_score

    def _score_strassen(self, q: Tensor, k_bar: Tensor) -> Tensor:
        qk = torch.einsum("bhd,bhjd->bhj", q, k_bar)
        kk = torch.einsum("bhid,bhjd->bhij", k_bar, k_bar)
        return qk.unsqueeze(-1) + kk + qk.unsqueeze(-2)

    def _score_sum_of_dets(self, q: Tensor, k_bar: Tensor) -> Tensor:
        d = self.dim_head
        P = d // 2
        B, H, N, _ = k_bar.shape

        q_2d = q.reshape(B, H, P, 2)
        k_2d = k_bar.reshape(B, H, N, P, 2)

        w_qk = (
            q_2d[:, :, None, :, 0] * k_2d[:, :, :, :, 1] - q_2d[:, :, None, :, 1] * k_2d[:, :, :, :, 0]
        )  # (B, H, N, P)
        w_kk = (
            k_2d[:, :, :, None, :, 0] * k_2d[:, :, None, :, :, 1]
            - k_2d[:, :, :, None, :, 1] * k_2d[:, :, None, :, :, 0]
        )  # (B, H, N, N, P)

        w_qk = w_qk * math.sqrt(d)
        w_kk = w_kk * math.sqrt(d)

        return (
            torch.einsum("bhjp,bhjkp->bhjk", w_qk, w_kk)
            - torch.einsum("bhjkp,bhkp->bhjk", w_kk, w_qk)
            - torch.einsum("bhkp,bhjp->bhjk", w_qk, w_qk)
        )

    # ---- value aggregation ----

    def _aggregate_rich(self, alpha: Tensor, v: Tensor) -> Tensor:
        """``phi(v_j, v_k) = MLP([v_j+v_k; v_j*v_k; |v_j-v_k|])``."""
        B, H, N, d = v.shape
        v_j = v.unsqueeze(3).expand(B, H, N, N, d)
        v_k = v.unsqueeze(2).expand(B, H, N, N, d)
        phi_input = torch.cat([v_j + v_k, v_j * v_k, (v_j - v_k).abs()], dim=-1)
        phi_out = self.value_mlp(phi_input)  # (B, H, N, N, d)
        return torch.einsum("bhjk,bhjkd->bhd", alpha, phi_out)

    # ---- forward ----

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        mask: Tensor | None = None,
        pairwise_bias: Tensor | None = None,
    ) -> Tensor:
        """Compute rank-3 class attention output.

        Parameters
        ----------
        q : Tensor
            CLS query, shape ``(B, H, 1, d_h)``.
        k, v : Tensor
            Particle keys/values, shape ``(B, H, N, d_h)``.
        mask : Tensor | None
            Pair mask ``(B, 1, N, N)`` bool, ``True`` = masked.
        pairwise_bias : Tensor | None
            Additive bias ``(B, H, N, N)`` (already lambda-scaled).

        Returns
        -------
        Tensor
            Shape ``(B, H, 1, d_h)``.

        """
        N = k.shape[2]
        q_squeezed = q.squeeze(2)  # (B, H, d_h)
        if self.q_norm is not None:
            q_squeezed = self.q_norm(q_squeezed)

        k_bar = self.key_norm(k)

        if self.scoring == "hadamard":
            score = self._score_hadamard(q_squeezed, k_bar)
        elif self.scoring == "esp":
            score = self._score_esp(q_squeezed, k_bar)
        elif self.scoring == "strassen":
            score = self._score_strassen(q_squeezed, k_bar)
        else:
            score = self._score_sum_of_dets(q_squeezed, k_bar)

        score = score * self.scale * self._sum_of_dets_extra_scale

        if hasattr(self, "temperature"):
            score = score * self.temperature[None, :, None, None]

        if pairwise_bias is not None:
            score = score + pairwise_bias

        if self.score_clamp > 0:
            score = score.clamp(-self.score_clamp, self.score_clamp)

        # Pair mask: j < k only
        pair_mask = self._get_pair_mask(N, score.device)
        score = score.masked_fill(pair_mask[None, None], float("-inf"))

        if mask is not None:
            score = score.masked_fill(mask, float("-inf"))

        # Softmax over all (j, k) pairs
        B, H = score.shape[:2]
        score_flat = score.reshape(B, H, N * N)
        alpha = torch.nan_to_num(torch.softmax(score_flat, dim=-1), nan=0.0).reshape(B, H, N, N)
        if not self.onnx_safe:
            self._last_alpha = alpha

        if self.dropout_p > 0.0 and self.training:
            alpha = self.dropout(alpha)

        # Value aggregation
        if self.value_mode == "minimal":
            alpha_j = alpha.sum(dim=-1)  # (B, H, N)
            alpha_k = alpha.sum(dim=-2)  # (B, H, N)
            out = torch.einsum("bhn,bhnd->bhd", alpha_j, v) + torch.einsum("bhn,bhnd->bhd", alpha_k, v)
        else:
            out = self._aggregate_rich(alpha, v)
        return out.unsqueeze(2)  # (B, H, 1, d_h)


class Rank3ClassAttentionBlock(nn.Module):
    """Class attention block enhanced with rank-3 pair readout.

    Architecture per block::

        cls = cls + ClassAttention(cls, particles)            # rank-2
        cls = cls + gate * Rank3ClassAttn(cls, particles)     # rank-3
        cls = cls + FFN(cls)

    The rank-2 path is the standard CLS->particle cross-attention.
    The rank-3 path lets CLS query particle *pairs*, gated to start
    near-zero and gradually open during training.

    Parameters
    ----------
    dim : int
        Model dimension.
    heads : int
        Number of attention heads.
    dim_head : int
        Per-head dimension.
    mlp_dim : int
        FFN hidden dimension.
    rank3_config : Rank3Config
        Rank-3 configuration (scoring, gating, etc.).
    attn_dropout : float
        Attention dropout.
    ff_dropout : float
        FFN dropout.
    sdp_backend : dict[str, bool] | None
        SDP backend config for rank-2 class attention.

    """

    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        rank3_config: Rank3Config,
        attn_dropout: float = 0.1,
        ff_dropout: float = 0.1,
        ff_block_variant: str = "SwiGLU",
        norm_type: str = "RMSNorm",
        qk_norm_type: str | None = None,
        sdp_backend: dict[str, bool] | None = None,
        qk_norm: bool | None = None,
        talking_heads: bool = False,
        drop_path_rate: float = 0.0,
        side_group_name: str = "cls",
    ) -> None:
        super().__init__()
        self.heads = heads
        # Encoder dispatches class-attention blocks via this flag; expose it so
        # `_install_rank3_blocks_into_encoder` can route installs by layer type.
        self.is_class_attention: bool = True
        self.side_group_name: str = side_group_name
        inner_dim = dim_head * heads
        resolved_qk_norm_type = _resolve_qk_norm_type(qk_norm_type, qk_norm)

        # Rank-2 class attention (standard)
        self.attn_r2 = ClassAttention(
            dim,
            heads=heads,
            dim_head=dim_head,
            dropout=attn_dropout,
            pre_norm=True,
            norm_type=norm_type,
            sdp_backend=sdp_backend,
            qk_norm_type=resolved_qk_norm_type,
            talking_heads=talking_heads,
        )
        self.is_masked_norm = getattr(self.attn_r2, "is_masked_norm", False)

        # Rank-3 class attention - own Q/K/V projections (particles only)
        self.norm_r3, self.norm_r3_is_masked = select_norm(
            norm_type,
            dim,
            allowed={"LayerNorm", "RMSNorm", "SetNorm"},
        )
        self.to_q_r3 = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv_r3 = nn.Linear(dim, inner_dim * 2, bias=False)
        self.to_out_r3 = nn.Linear(inner_dim, dim, bias=False)

        self.attend_r3 = Rank3ClassAttend(
            dim_head=dim_head,
            heads=heads,
            scoring=rank3_config.scoring,
            value_mode=rank3_config.value_mode,
            dropout_p=attn_dropout,
            learnable_temperature=rank3_config.learnable_temperature,
            score_clamp=rank3_config.score_clamp,
            qk_norm_type=resolved_qk_norm_type,
        )

        # Pairwise bias scaling (start at 0 - let training decide)
        self.lambda_pw = nn.Parameter(torch.zeros(heads))

        # Per-head gate (sigmoid, starts near-zero)
        self.gate_w = nn.Linear(dim, heads, bias=True)
        nn.init.constant_(self.gate_w.bias, rank3_config.gate_init_bias)

        # Lazy init: near-zero output at start
        if rank3_config.lazy_init_scale > 0:
            nn.init.normal_(
                self.to_out_r3.weight,
                std=rank3_config.lazy_init_scale / math.sqrt(dim),
            )

        # DropPath - separate instances for rank-2, rank-3, and FF so drops are independent
        self.drop_path_attn = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()
        self.drop_path_r3 = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()
        self.drop_path_ff = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()

        # FFN
        self.ff = select_ff_block(
            ff_block_variant,
            dim,
            mult=mlp_dim / dim,
            dropout=ff_dropout,
            norm_type=norm_type,
            output_dropout=False,
        )

    def forward_cls(
        self,
        cls_token: Tensor,
        particles: Tensor,
        mask: Tensor | None = None,
        pairwise_bias: Tensor | None = None,
        particle_pair_mask: Tensor | None = None,
    ) -> Tensor:
        """Inner forward over raw (cls, particles) tensors.

        This is the rank-2 + rank-3 + FFN math; the block-as-layer
        [`forward`][] is a thin wrapper that extracts these tensors from
        a [`DenseTokenStream`][] and writes the result back.

        Parameters
        ----------
        cls_token : Tensor
            Shape ``(B, 1, D)``.
        particles : Tensor
            Shape ``(B, N, D)`` - already LayerNorm'd by ``final_particle_ln``.
        mask : Tensor | None
            Standard class attention mask ``(B, 1, 1, N+1)``.
        pairwise_bias : Tensor | None
            Particle pairwise bias ``(B, H, N, N)``.
        particle_pair_mask : Tensor | None
            Pair padding mask ``(B, 1, N, N)``, ``True`` = masked.

        Returns
        -------
        Tensor
            Updated ``cls_token``, shape ``(B, 1, D)``.

        """
        # ---- Rank-2 class attention (residual) ----
        cls_token = cls_token + self.drop_path_attn(self.attn_r2(cls_token, particles, mask))

        # ---- Rank-3 class attention (gated residual) ----
        query_mask = _query_mask_to_valid(mask) if self.norm_r3_is_masked else None
        cls_normed = self.norm_r3(cls_token, mask=query_mask)
        q = self.to_q_r3(cls_normed)
        k, v = self.to_kv_r3(particles).chunk(2, dim=-1)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.heads) for t in (q, k, v))

        pw = None
        if pairwise_bias is not None:
            pw = self.lambda_pw[None, :, None, None] * pairwise_bias

        out_r3 = self.attend_r3(q, k, v, mask=particle_pair_mask, pairwise_bias=pw)

        gamma = torch.sigmoid(self.gate_w(cls_token))  # (B, 1, H)
        gamma = rearrange(gamma, "b n h -> b h n 1")  # (B, H, 1, 1)
        out_r3 = gamma * out_r3  # (B, H, 1, d_h)

        out_r3 = rearrange(out_r3, "b h n d -> b n (h d)")
        cls_token = cls_token + self.drop_path_r3(self.to_out_r3(out_r3))

        # ---- FFN ----
        ff_mask = _query_mask_to_valid(mask) if self.is_masked_norm else None
        cls_token = cls_token + self.drop_path_ff(self.ff(cls_token, mask=ff_mask))
        return cls_token

    def forward(
        self,
        stream: DenseTokenStream,
        mask: Tensor | None = None,
        bias: Tensor | None = None,
    ) -> DenseTokenStream:
        """Block-as-layer entry point.

        Matches the encoder's ``AttentionBlock.forward`` contract for
        class-attention blocks: read CLS from ``stream.side[self.side_group_name]``,
        read particles from ``stream.tokens``, run [`forward_cls`][],
        write the enriched CLS back into a fresh ``DenseTokenStream``.

        Parameters
        ----------
        stream : DenseTokenStream
            Carries main tokens, ``side`` with a CLS slice, and ``valid``.
        mask : Tensor | None
            Ignored - the standard class-attention mask is rebuilt internally
            from ``stream.valid`` so the rank-2 path matches ``AttentionBlock``.
        bias : Tensor | None
            Optional rank-2 pairwise bias ``(B, H, N, N)``. Forwarded as
            ``pairwise_bias`` to [`forward_cls`][].

        Returns
        -------
        DenseTokenStream
            New stream with main tokens unchanged and the CLS slice in
            ``side.tokens`` replaced by the enriched CLS.

        """
        group = self.side_group_name
        if stream.side is None or group not in stream.side.slices:
            raise RuntimeError(
                f"Rank3ClassAttentionBlock requires stream.side with a '{group}' slice.",
            )

        start, stop = stream.side.slices[group]
        cls_tokens = stream.side.tokens[:, start:stop]
        particles = stream.tokens

        B, n_cls, _ = cls_tokens.shape
        device = cls_tokens.device
        cls_valid = torch.ones(B, n_cls, dtype=torch.bool, device=device)
        full_valid_k = torch.cat([cls_valid, stream.valid], dim=1)
        cls_mask = build_adjacency_mask(cls_valid, full_valid_k, n_cls)

        invalid = ~stream.valid  # (B, N)
        particle_pair_mask = invalid.unsqueeze(1).unsqueeze(-2) | invalid.unsqueeze(1).unsqueeze(-1)  # (B, 1, N, N)

        enriched_cls = self.forward_cls(
            cls_token=cls_tokens,
            particles=particles,
            mask=cls_mask,
            pairwise_bias=bias if isinstance(bias, Tensor) else None,
            particle_pair_mask=particle_pair_mask,
        )

        new_side_tokens = stream.side.tokens.clone()
        new_side_tokens[:, start:stop] = enriched_cls
        new_side = SideTokens(
            tokens=new_side_tokens,
            modality_ids=stream.side.modality_ids,
            slices=stream.side.slices,
        )
        return DenseTokenStream(
            tokens=stream.tokens,
            valid=stream.valid,
            modality_ids=stream.modality_ids,
            kinematics=stream.kinematics,
            has_kin=stream.has_kin,
            side=new_side,
            known_max_seqlen=stream.known_max_seqlen,
        )
