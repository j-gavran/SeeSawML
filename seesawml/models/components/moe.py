from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from seesawml.models.components.activations import SwiGLU
from seesawml.models.components.norms import select_norm
from seesawml.models.embeddings.config import DenseTokenStream, VarlenTokenStream


class RoutingMode(Enum):
    """Top-k assignment policy."""

    TOKEN_CHOICE = "token_choice"  # noqa: S105 - a routing mode, not a secret
    EXPERT_CHOICE = "expert_choice"


@dataclass
class MoEOutput:
    """Result of one MoE forward pass.

    `aux_loss` is a scalar tensor (zero in expert-choice mode). The
    caller adds it to the training loss with whatever coefficient feels
    right for the run. The module's stored `aux_loss_coef` is also
    applied internally so `aux_loss` is already weighted.
    """

    output: DenseTokenStream | VarlenTokenStream
    aux_loss: torch.Tensor


def load_balancing_loss(router_probs: torch.Tensor, expert_indices: torch.Tensor, n_experts: int) -> torch.Tensor:
    """Switch-Transformer-style load-balancing auxiliary loss.

    `router_probs`: `(N, n_experts)` softmax over expert dimension.
    `expert_indices`: `(N, top_k)` selected experts per token.

    The loss is `n_experts x sum_e f_e x P_e` where `f_e` is the
    fraction of tokens routed to expert `e` and `P_e` is the average
    router probability assigned to expert `e`. Minimizing this drives
    both quantities toward `1/n_experts` - uniform utilization.
    """
    n_tokens = router_probs.shape[0]
    if n_tokens == 0:
        return router_probs.new_zeros(())

    # f_e: fraction of tokens that selected expert e (counted across all top-k slots)
    one_hot = F.one_hot(expert_indices.reshape(-1), num_classes=n_experts).to(router_probs.dtype)
    f = one_hot.mean(dim=0)  # (n_experts,)

    # P_e: average router probability for expert e over all tokens
    P = router_probs.mean(dim=0)  # (n_experts,)

    return float(n_experts) * (f * P).sum()


class ModalityMoEFFN(nn.Module):
    """Per-modality FFN routing - no learned router.

    Each modality has its own dedicated FFN; tokens are routed to their
    modality's expert by exact `modality_ids` match. This is "MoE" only
    in name - there is no router, no top-k selection, no load-balancing
    aux loss. It's most useful in early layers where modality identity
    is the most salient signal.
    """

    def __init__(
        self,
        dim: int,
        modality_ids: list[int] | tuple[int, ...],
        expert_hidden_dim: int | None = None,
        norm_type: str | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not modality_ids:
            raise ValueError("ModalityMoEFFN requires at least one modality id.")

        self.dim = int(dim)
        hidden = expert_hidden_dim if expert_hidden_dim is not None else 4 * dim
        self.modality_ids: list[int] = sorted({int(m) for m in modality_ids})

        experts: dict[str, nn.Module] = {}
        for mid in self.modality_ids:
            layers: list[nn.Module] = [nn.Linear(self.dim, hidden * 2), SwiGLU()]
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))

            layers.append(nn.Linear(hidden, self.dim))

            experts[str(mid)] = nn.Sequential(*layers)

        self.experts_by_modality = nn.ModuleDict(experts)

        for module in self.experts_by_modality.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        self.norm, _ = select_norm(norm_type, self.dim, allowed={"LayerNorm", "RMSNorm"})

    def forward(self, x: torch.Tensor, modality_ids: torch.Tensor) -> torch.Tensor:
        """`x`: `(B, N, D)` (or `(T, D)`) and `modality_ids`: matching leading shape."""
        x = self.norm(x)
        out = torch.zeros_like(x)
        for mid_str, expert in self.experts_by_modality.items():
            mask = (modality_ids == int(mid_str)).unsqueeze(-1).to(x.dtype)
            out = out + expert(x).to(out.dtype) * mask
        return out


class MoEFFN(nn.Module):
    """Top-k mixture-of-experts FFN over a token stream.

    Two routing modes
    -----------------
    - `RoutingMode.TOKEN_CHOICE` (Switch / Mixtral style)
    Each token picks its top-k experts via softmax over router logits.
    Tokens may concentrate on a few experts; the auxiliary load-balancing
    loss in `load_balancing_loss` keeps utilization roughly uniform.
    Tokens that exceed an expert's capacity are dropped - their output
    becomes zero and the parent block's residual carries them through.

    - `RoutingMode.EXPERT_CHOICE`
    Each expert picks its top-k tokens via top-k on the transposed router
    scores. Perfect load balance by construction. Aux loss is zero. Some
    tokens may be visited by zero experts.

    Both layouts (dense `(B, N, D)` and varlen `(T, D)`) are supported via
    isinstance dispatch on the input stream - internally the MoE flattens to
    `(T, D)` and reshapes back at the end.

    Aux loss exposed two ways
    -------------------------
    1. Returned from `MoEFFN.forward` as part of `MoEOutput` so
       the caller can fold it into the training loss.
    2. Accumulated in `self._aux_loss_buffer` (detached from autograd) for
       monitoring; `MoEFFN.get_aux_loss` returns the running mean since
       the last `MoEFFN.reset_aux`.

    Parameters
    ----------
    dim : int
        Token feature width (input and output).
    n_experts : int
        Number of parallel FFN experts.
    top_k : int
        Number of experts each token (or expert each token) is routed to.
    expert_hidden_dim : int | None
        Post-gate hidden dim of each SwiGLU expert. The first linear
        projects to `2 * expert_hidden_dim` (gate + value). SwiGLU
        halves that back to `expert_hidden_dim`. Defaults to `4 * dim`.
    routing_mode : RoutingMode
        `RoutingMode.TOKEN_CHOICE` (default) or `RoutingMode.EXPERT_CHOICE`.
    capacity_factor : float
        Token-choice only. Each expert can handle at most
        `ceil(capacity_factor * n_tokens * top_k / n_experts)` tokens
        per forward; tokens beyond that are dropped (output zero,
        residual handles them). 1.25 is a common default - 25% slack.
    aux_loss_coef : float
        Weight applied to the load-balancing aux loss in token-choice
        mode. The returned [`MoEOutput.aux_loss`][] is already scaled
        by this coefficient.
    router_jitter_eps : float
        Switch-Transformer multiplicative input jitter. The router's input
        embedding is multiplied by `Uniform(1 - eps, 1 + eps)` element-wise
        during training only. Helps the router stay balanced on val/eval
        data, where dropout and DropPath upstream are disabled and the
        router input becomes deterministic.
    z_loss_coef : float
        ST-MoE router z-loss coefficient. Penalizes large router logits,
        mitigates bf16 roundoff inside the router softmax, and improves
        stability without hurting quality. Computed in fp32 on the
        (post-jitter) logits.
    norm_type : str | None
        Pre-norm applied to the input before routing.
    dropout : float
        Dropout applied inside each expert - after the SwiGLU activation
        and after the output projection - matching the standard SwiGLU
        FFN this replaces. `0.0` (default) disables it.
    """

    expert_w_in: nn.Parameter
    expert_b_in: nn.Parameter
    expert_w_out: nn.Parameter
    expert_b_out: nn.Parameter
    _aux_loss_buffer: torch.Tensor
    _aux_loss_count: torch.Tensor
    _expert_util_buffer: torch.Tensor
    _expert_util_per_source_per_modality_buffer: torch.Tensor
    _expert_util_per_source_per_modality_count: torch.Tensor

    def __init__(
        self,
        dim: int,
        n_experts: int,
        top_k: int = 2,
        expert_hidden_dim: int | None = None,
        routing_mode: RoutingMode = RoutingMode.TOKEN_CHOICE,
        capacity_factor: float = 1.25,
        aux_loss_coef: float = 0.01,
        router_jitter_eps: float = 1e-2,
        z_loss_coef: float = 1e-3,
        norm_type: str | None = None,
        dropout: float = 0.0,
        n_source_names: int = 0,
        n_modalities: int = 0,
    ) -> None:
        super().__init__()
        if n_experts < 2:
            raise ValueError(f"n_experts must be >= 2, got {n_experts}.")

        if not 1 <= top_k <= n_experts:
            raise ValueError(f"top_k must be in [1, n_experts={n_experts}], got {top_k}.")

        if capacity_factor < 1.0:
            raise ValueError(f"capacity_factor must be >= 1.0, got {capacity_factor}.")

        if router_jitter_eps < 0.0:
            raise ValueError(f"router_jitter_eps must be >= 0.0, got {router_jitter_eps}.")

        if z_loss_coef < 0.0:
            raise ValueError(f"z_loss_coef must be >= 0.0, got {z_loss_coef}.")

        if n_source_names < 0:
            raise ValueError(f"n_source_names must be >= 0, got {n_source_names}.")

        if n_modalities < 0:
            raise ValueError(f"n_modalities must be >= 0, got {n_modalities}.")

        self.dim = dim
        self.n_experts = n_experts
        self.top_k = top_k
        self.routing_mode = routing_mode
        self.capacity_factor = capacity_factor
        self.aux_loss_coef = aux_loss_coef
        self.router_jitter_eps = router_jitter_eps
        self.z_loss_coef = z_loss_coef
        # Diagnostic axis is per-source-name (not per-source-id): multiple names
        # may share an id for parameter sharing but should be plotted separately.
        self.n_source_names = int(n_source_names)
        self.n_modalities = int(n_modalities)

        hidden = expert_hidden_dim if expert_hidden_dim is not None else 4 * dim
        self.expert_hidden_dim = hidden

        # stacked expert parameters: one bmm dispatches all experts at once.
        self.expert_w_in = nn.Parameter(torch.empty(n_experts, dim, 2 * hidden))
        self.expert_b_in = nn.Parameter(torch.zeros(n_experts, 2 * hidden))
        self.expert_w_out = nn.Parameter(torch.empty(n_experts, hidden, dim))
        self.expert_b_out = nn.Parameter(torch.zeros(n_experts, dim))

        nn.init.trunc_normal_(self.expert_w_in, std=0.02)
        nn.init.trunc_normal_(self.expert_w_out, std=0.02)

        self.router = nn.Linear(dim, n_experts, bias=False)
        nn.init.trunc_normal_(self.router.weight, std=0.02)

        self.norm, _ = select_norm(norm_type, dim, allowed={"LayerNorm", "RMSNorm"})

        self.dropout_p = dropout
        self.dropout: nn.Module = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        # detached running aux-loss accumulator for monitoring.
        self.register_buffer("_aux_loss_buffer", torch.zeros(()), persistent=False)
        self.register_buffer("_aux_loss_count", torch.zeros((), dtype=torch.long), persistent=False)

        # per-expert utilization fraction, accumulated across forwards
        self.register_buffer("_expert_util_buffer", torch.zeros(n_experts), persistent=False)

        # per-(source-name, modality)-per-expert raw token-routing counts
        self.register_buffer(
            "_expert_util_per_source_per_modality_buffer",
            torch.zeros(self.n_source_names, self.n_modalities, n_experts),
            persistent=False,
        )
        self.register_buffer(
            "_expert_util_per_source_per_modality_count",
            torch.zeros(self.n_source_names, self.n_modalities, dtype=torch.long),
            persistent=False,
        )

        self._force_is_in_onnx_export = False

    def _is_in_onnx_export(self) -> bool:
        return torch.onnx.is_in_onnx_export() or self._force_is_in_onnx_export

    @torch.no_grad()
    def reset_aux(self) -> None:
        self._aux_loss_buffer.zero_()
        self._aux_loss_count.zero_()
        self._expert_util_buffer.zero_()
        self._expert_util_per_source_per_modality_buffer.zero_()
        self._expert_util_per_source_per_modality_count.zero_()

    @torch.no_grad()
    def get_aux_loss(self) -> torch.Tensor:
        """Mean aux loss accumulated since the last `reset_aux`."""
        if self._aux_loss_count.item() == 0:
            return self._aux_loss_buffer
        return self._aux_loss_buffer / self._aux_loss_count.to(self._aux_loss_buffer.dtype)

    @torch.no_grad()
    def get_expert_utilization(self) -> torch.Tensor:
        """Mean per-expert utilization fraction since the last `reset_aux`.

        Shape `(n_experts,)`. Sum across experts equals `top_k` for
        token-choice routing (each token contributes `top_k` slots) and
        `top_k` for expert-choice as well - divide by `top_k` if you
        want a [0, 1] per-expert load value.
        """
        if self._aux_loss_count.item() == 0:
            return self._expert_util_buffer
        return self._expert_util_buffer / self._aux_loss_count.to(self._expert_util_buffer.dtype)

    @torch.no_grad()
    def get_expert_utilization_per_source(self) -> torch.Tensor:
        """Per-source-name per-expert token-fraction since the last `reset_aux`.

        Shape `(n_source_names, n_experts)`. Derived by summing the
        per-(source-name, modality, expert) raw counts over the modality
        axis and dividing by the per-source-name raw token count. Each row
        sums to `top_k`. Names absent from every batch leave their row at
        zero.
        """
        per_s_counts = self._expert_util_per_source_per_modality_buffer.sum(dim=1)  # (S, E)
        per_s_tokens = self._expert_util_per_source_per_modality_count.sum(dim=1)  # (S,)
        denom = per_s_tokens.clamp_min(1).to(per_s_counts.dtype)
        return per_s_counts / denom.unsqueeze(-1)

    @torch.no_grad()
    def get_expert_utilization_per_source_per_modality(self) -> torch.Tensor:
        """Per-(source-name, modality) per-expert token-fraction since the last `reset_aux`.

        Shape `(n_source_names, n_modalities, n_experts)`. Each `(s, m, :)`
        row sums to `top_k` (token-fraction normalization). Pairs absent
        from every batch leave their row at zero.
        """
        denom = self._expert_util_per_source_per_modality_count.clamp_min(1).to(
            self._expert_util_per_source_per_modality_buffer.dtype
        )
        return self._expert_util_per_source_per_modality_buffer / denom.unsqueeze(-1)

    @torch.no_grad()
    def _accumulate_per_source_per_modality_util(
        self,
        flat_expert_idx: torch.Tensor,
        source_name_indices: torch.Tensor,
        modality_ids: torch.Tensor,
        n_tokens: int,
    ) -> None:
        """Update the per-(source-name, modality)-per-expert raw count buffers.

        `source_name_indices` is a per-token long tensor in `[0, n_source_names)`;
        all tokens in a forward share the same value since each batch comes
        from a single source name. `modality_ids` may contain reserved ids
        (CLS=255, REG=254) outside `[0, n_modalities)`; those entries are
        routed to a sentinel "trash" bin and sliced off.
        """
        # per-token validity (bool) and broadcast into the (n_tokens, top_k) slot layout
        valid_token = (modality_ids >= 0) & (modality_ids < self.n_modalities)
        valid_slot = valid_token.unsqueeze(-1).expand(n_tokens, self.top_k).reshape(-1)

        # clamp out-of-range modality ids so the combined bin index stays in [0, n_bins)
        modality_clamped = modality_ids.clamp(min=0, max=self.n_modalities - 1)

        flat_source_slot = source_name_indices.unsqueeze(-1).expand(n_tokens, self.top_k).reshape(-1)
        flat_modality_slot = modality_clamped.unsqueeze(-1).expand(n_tokens, self.top_k).reshape(-1)

        # combined (source-name, modality, expert) bin index, route invalid slots to the trash bin
        combined = (
            flat_source_slot * (self.n_modalities * self.n_experts)
            + flat_modality_slot * self.n_experts
            + flat_expert_idx
        )

        n_bins = self.n_source_names * self.n_modalities * self.n_experts
        combined_routed = torch.where(valid_slot, combined, combined.new_full((), n_bins))
        combined_counts = torch.bincount(combined_routed, minlength=n_bins + 1)[:n_bins]
        per_sm_expert_counts = combined_counts.view(self.n_source_names, self.n_modalities, self.n_experts)
        self._expert_util_per_source_per_modality_buffer += per_sm_expert_counts.to(
            self._expert_util_per_source_per_modality_buffer.dtype
        )

        # raw per-(s, m) token counts (not multiplied by top_k), invalid tokens go to a trash bin
        n_sm = self.n_source_names * self.n_modalities
        sm_token_combined = source_name_indices * self.n_modalities + modality_clamped
        sm_routed = torch.where(valid_token, sm_token_combined, sm_token_combined.new_full((), n_sm))
        sm_token_counts = torch.bincount(sm_routed, minlength=n_sm + 1)[:n_sm]
        self._expert_util_per_source_per_modality_count += sm_token_counts.view(
            self.n_source_names, self.n_modalities
        ).to(self._expert_util_per_source_per_modality_count.dtype)

    def _run_experts_packed(self, packed: torch.Tensor) -> torch.Tensor:
        """`(n_experts, capacity, D) -> (n_experts, capacity, D)` via stacked bmm."""
        # first linear: (E, C, D) @ (E, D, 2H) -> (E, C, 2H)
        gated = torch.bmm(packed, self.expert_w_in) + self.expert_b_in.unsqueeze(1)
        # SwiGLU: split last dim into (value, gate), apply silu to gate
        value, gate = gated.chunk(2, dim=-1)
        h = self.dropout(value * F.silu(gate))
        # second linear: (E, C, H) @ (E, H, D) -> (E, C, D)
        out = torch.bmm(h, self.expert_w_out) + self.expert_b_out.unsqueeze(1)
        return self.dropout(out)

    def _route_token_choice(
        self,
        x_flat: torch.Tensor,
        source_name_indices: torch.Tensor | None = None,
        modality_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Token-choice routing.

        Returns `(out_flat, aux_loss)`. Tokens beyond per-expert capacity
        are dropped (output rows are zero where dropped).
        """
        n_tokens, _ = x_flat.shape
        device = x_flat.device

        # Switch-style multiplicative input jitter on the router input
        router_in = x_flat
        if self.training and self.router_jitter_eps > 0.0:
            jitter = torch.empty_like(router_in).uniform_(1.0 - self.router_jitter_eps, 1.0 + self.router_jitter_eps)
            router_in = router_in * jitter

        router_logits = self.router(router_in)  # (N, E)

        # z-loss on the post-jitter logits in fp32: penalizes saturated
        # logits (ST-MoE "router z-loss"; reduces bf16 roundoff in softmax)
        if self.z_loss_coef > 0.0:
            logits_f32 = router_logits.to(torch.float32)
            z_loss = self.z_loss_coef * (torch.logsumexp(logits_f32, dim=-1) ** 2).mean()
        else:
            z_loss = router_logits.new_zeros((), dtype=torch.float32)

        router_probs = F.softmax(router_logits.to(torch.float32), dim=-1)  # fp32 for numerical stability

        # top-k experts per token
        top_weights, top_experts = torch.topk(router_probs, k=self.top_k, dim=-1)  # (N, k)

        # renormalize so top-k weights sum to 1 (Switch trick)
        top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        top_weights = top_weights.to(x_flat.dtype)

        capacity = max(1, int((n_tokens * self.top_k * self.capacity_factor) / self.n_experts + 0.5))

        # build per-(token, slot) entries; (n_tokens * top_k,)
        flat_token_idx = torch.arange(n_tokens, device=device).unsqueeze(-1).expand(-1, self.top_k).reshape(-1)
        flat_expert_idx = top_experts.reshape(-1)
        flat_weight = top_weights.reshape(-1)

        # within each expert, give entries a position 0..capacity-1 (later ones dropped)
        # sort by expert so we can compute per-expert running positions
        sort_perm = torch.argsort(flat_expert_idx, stable=True)
        sorted_experts = flat_expert_idx[sort_perm]

        # per-expert running count of entries (cumulative within an expert group)
        ones = torch.ones_like(sorted_experts, dtype=torch.long)
        # group offsets: (n_experts,) - position where each expert's group starts
        expert_counts = torch.bincount(sorted_experts, minlength=self.n_experts)  # (E,)

        if not self._is_in_onnx_export():
            # per-expert load fraction; sum across experts equals `top_k`
            # (each token contributes `top_k` slots)
            self._expert_util_buffer += expert_counts.detach().to(self._expert_util_buffer.dtype) / max(n_tokens, 1)

            # per-(source-name, modality)-per-expert utilization for diagnostic logging
            if (
                self.n_source_names > 0
                and self.n_modalities > 0
                and source_name_indices is not None
                and modality_ids is not None
            ):
                self._accumulate_per_source_per_modality_util(
                    flat_expert_idx, source_name_indices, modality_ids, n_tokens
                )

        group_offsets = torch.cumsum(
            torch.cat([torch.zeros(1, dtype=torch.long, device=device), expert_counts]), dim=0
        )[:-1]

        # per-entry position-within-expert
        cumulative_within = torch.cumsum(ones, dim=0) - 1  # 0..n_entries-1
        within_expert = cumulative_within - group_offsets[sorted_experts]
        kept_mask_sorted = within_expert < capacity

        # un-sort the masks/positions
        unsort = torch.empty_like(sort_perm)
        unsort[sort_perm] = torch.arange(sort_perm.numel(), device=device)
        kept_mask = kept_mask_sorted[unsort]
        within_expert_unsort = within_expert[unsort]

        kept_mask_f = kept_mask.to(x_flat.dtype)
        within_clamped = within_expert_unsort.clamp(max=max(capacity - 1, 0))

        # build the packed (E, C, D) tensor
        packed = x_flat.new_zeros(self.n_experts, capacity, self.dim)
        src = x_flat[flat_token_idx] * kept_mask_f.unsqueeze(-1)  # (n_tokens*top_k, D)
        packed.index_put_((flat_expert_idx, within_clamped), src, accumulate=True)

        expert_out = self._run_experts_packed(packed)  # (E, C, D)

        # scatter back, weighted by router prob, summed over top-k
        out = x_flat.new_zeros(x_flat.shape)
        slot_out = expert_out[flat_expert_idx, within_clamped]  # (n_tokens*top_k, D)
        weighted = slot_out * (flat_weight * kept_mask_f).unsqueeze(-1)
        out.index_add_(0, flat_token_idx, weighted)

        load_bal = self.aux_loss_coef * load_balancing_loss(router_probs, top_experts, self.n_experts)
        aux_loss = load_bal + z_loss

        return out, aux_loss.to(x_flat.dtype)

    def _route_expert_choice(self, x_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Expert-choice routing - perfect load balance, no aux loss needed."""
        n_tokens, _ = x_flat.shape
        device = x_flat.device

        router_in = x_flat
        if self.training and self.router_jitter_eps > 0.0:
            jitter = torch.empty_like(router_in).uniform_(1.0 - self.router_jitter_eps, 1.0 + self.router_jitter_eps)
            router_in = router_in * jitter

        router_logits = self.router(router_in)  # (N, E)

        # expert-choice flips the routing: each expert picks its top-k tokens
        scores = F.softmax(router_logits.to(torch.float32), dim=0)  # softmax over tokens per expert
        capacity = max(1, int((n_tokens * self.top_k) / self.n_experts + 0.5))
        capacity = min(capacity, n_tokens)

        # (E, capacity): per expert, which tokens it picks; with their weights
        topk_scores, topk_tokens = torch.topk(scores.transpose(0, 1), k=capacity, dim=-1)
        topk_scores = topk_scores.to(x_flat.dtype)

        if not self._is_in_onnx_export():
            self._expert_util_buffer += torch.full(
                (self.n_experts,),
                float(capacity) / max(n_tokens, 1),
                device=device,
                dtype=self._expert_util_buffer.dtype,
            )

        # gather tokens into packed (E, capacity, D)
        gathered = x_flat[topk_tokens.reshape(-1)].view(self.n_experts, capacity, self.dim)
        expert_out = self._run_experts_packed(gathered)  # (E, capacity, D)

        # weight by per-expert per-token score and scatter back
        weighted = expert_out * topk_scores.unsqueeze(-1)  # (E, capacity, D)
        out = x_flat.new_zeros(x_flat.shape)
        out.index_add_(0, topk_tokens.reshape(-1), weighted.reshape(-1, self.dim))

        aux_loss = x_flat.new_zeros(())
        return out, aux_loss

    def forward(self, stream: DenseTokenStream | VarlenTokenStream) -> MoEOutput:
        per_token_source_name_indices: torch.Tensor | None = None
        per_token_modality_ids: torch.Tensor | None = None

        if isinstance(stream, DenseTokenStream):
            normed = self.norm(stream.tokens)  # (B, N, D)
            B, N, D = normed.shape
            x_flat = normed.reshape(B * N, D)

            if self.n_source_names > 0 and stream.source_name_indices is not None:
                per_token_source_name_indices = stream.source_name_indices.unsqueeze(-1).expand(B, N).reshape(B * N)

            if self.n_modalities > 0 and stream.modality_ids is not None:
                per_token_modality_ids = stream.modality_ids.reshape(B * N)

        elif isinstance(stream, VarlenTokenStream):
            x_flat = self.norm(stream.tokens)  # (T, D)

            if self.n_source_names > 0 and stream.source_name_indices is not None:
                per_token_source_name_indices = stream.source_name_indices

            if self.n_modalities > 0 and stream.modality_ids is not None:
                per_token_modality_ids = stream.modality_ids

        else:
            raise TypeError(f"MoEFFN expects DenseTokenStream or VarlenTokenStream, got {type(stream).__name__}.")

        if self.routing_mode is RoutingMode.TOKEN_CHOICE:
            out_flat, aux_loss = self._route_token_choice(x_flat, per_token_source_name_indices, per_token_modality_ids)
        elif self.routing_mode is RoutingMode.EXPERT_CHOICE:
            out_flat, aux_loss = self._route_expert_choice(x_flat)
        else:
            raise ValueError(f"Unknown routing_mode {self.routing_mode!r}.")

        # accumulate detached aux loss for monitoring
        if not self._is_in_onnx_export():
            with torch.no_grad():
                self._aux_loss_buffer += aux_loss.detach().to(self._aux_loss_buffer.dtype)
                self._aux_loss_count += 1

        if isinstance(stream, DenseTokenStream):
            stream.tokens = out_flat.reshape(B, N, D)
        else:
            stream.tokens = out_flat

        return MoEOutput(output=stream, aux_loss=aux_loss)


class LearnedMoEFFNAdapter(nn.Module):
    """Drop-in FFN-shaped wrapper around `MoEFFN` (learned router).

    Plugged into `AttentionBlock.ff`'s slot so the existing
    `self.ff(x)` call sites (in dense + class-attention paths) keep
    working. Per call: lifts the `(B, N, D)` input into a fresh
    `DenseTokenStream`, runs the MoE, accumulates the aux loss
    onto the parent backbone's buffer, and returns the post-MoE
    tokens.
    """

    def __init__(self, moe: nn.Module, backbone: nn.Module) -> None:
        super().__init__()
        self.moe = moe
        # avoid registering the parent backbone as a submodule (would
        # create a parameter cycle) - store as a non-Module reference
        object.__setattr__(self, "_backbone", backbone)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        stream: DenseTokenStream | VarlenTokenStream

        # forward the per-event source ids/name-indices and per-token modality_ids stashed on the backbone
        backbone_source_ids = getattr(self._backbone, "_current_source_ids", None)
        backbone_source_name_indices = getattr(self._backbone, "_current_source_name_indices", None)
        backbone_modality_ids: torch.Tensor | None = getattr(self._backbone, "_current_modality_ids", None)

        if x.dim() == 3:
            B, N, _ = x.shape
            if backbone_modality_ids is not None and backbone_modality_ids.shape == (B, N):
                modality_ids_3d = backbone_modality_ids
            else:
                modality_ids_3d = torch.zeros(B, N, dtype=torch.long, device=device)

            stream = DenseTokenStream(
                tokens=x,
                valid=torch.ones(B, N, dtype=torch.bool, device=device),
                modality_ids=modality_ids_3d,
                known_max_seqlen=N,
                source_ids=backbone_source_ids,
                source_name_indices=backbone_source_name_indices,
            )
        elif x.dim() == 2:
            T = x.shape[0]
            if backbone_modality_ids is not None and backbone_modality_ids.shape == (T,):
                modality_ids_2d = backbone_modality_ids
            else:
                modality_ids_2d = torch.zeros(T, dtype=torch.long, device=device)

            # for varlen the MoE expects per-token name indices, broadcast from the
            # per-sample tensor (one row per sample over its segment)
            if backbone_source_name_indices is not None and backbone_source_name_indices.numel() > 0:
                token_name_indices = backbone_source_name_indices.flatten()[:1].expand(T)
            else:
                token_name_indices = None

            stream = VarlenTokenStream(
                tokens=x,
                cu_seqlens=torch.tensor([0, T], dtype=torch.int32, device=device),
                max_seqlen=T,
                modality_ids=modality_ids_2d,
                source_ids=backbone_source_ids,
                source_name_indices=token_name_indices,
            )
        else:
            raise ValueError(f"_LearnedMoEFFNAdapter expects 2D or 3D input, got shape {tuple(x.shape)}.")

        out = self.moe(stream)

        # accumulate the per-block aux loss onto the backbone's buffer
        backbone = self._backbone
        if backbone._moe_aux_buffer is None:  # type: ignore[union-attr]
            backbone._moe_aux_buffer = out.aux_loss  # type: ignore[union-attr]
        else:
            backbone._moe_aux_buffer = backbone._moe_aux_buffer + out.aux_loss  # type: ignore[union-attr]

        return out.output.tokens


class ModalityMoEFFNAdapter(nn.Module):
    """Drop-in FFN-shaped wrapper around `ModalityMoEFFN`.

    Routes each token to its modality's dedicated FFN by exact
    `modality_ids` match - no learned router, no auxiliary loss. The
    adapter looks up the per-token modality ids on the parent backbone
    (set at the top of `ParticleTransformer.forward` from the
    composed token stream) so it stays signature-compatible with the
    standard FFN call site (`self.ff(x)`).

    The first attention layer drops modality_ids inside the dense path
    of the encoder, but the parent backbone has them from step 4 of
    forward; we always read the **post-conditioning** layout (CLS,
    registers, modalities, ...) from there.
    """

    def __init__(self, modality_moe: nn.Module, backbone: nn.Module) -> None:
        super().__init__()
        self.moe = modality_moe
        object.__setattr__(self, "_backbone", backbone)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        backbone = self._backbone
        modality_ids = backbone._current_modality_ids  # type: ignore[union-attr]
        if modality_ids is None:
            raise RuntimeError(
                "ModalityMoEFFN adapter expected modality_ids on the backbone - "
                "call ParticleTransformer.forward(...) which stashes them."
            )

        if x.shape[:-1] != modality_ids.shape:
            modality_ids = modality_ids.new_zeros(x.shape[:-1])  # type: ignore[operator]

        return self.moe(x, modality_ids)


@dataclass
class MoEBlockConfig:
    """One entry under `backbone.moe.blocks`.

    Each block selects a *kind* of MoE FFN and the encoder layers it
    replaces. `kind` picks the adapter:

    * `"learned"` - `MoEFFN` (top-k learned router, emits a
      Switch-style load-balancing aux loss).
    * `"modality"` - `ModalityMoEFFN` (one FFN per modality id,
      no router, no aux loss).

    Layer-specific kwargs are forwarded to the adapter constructor;
    fields irrelevant to a given kind are ignored.
    """

    kind: str = "learned"
    layers: list[int] | None = None
    expert_hidden_dim: int | None = None
    dropout: float = 0.0

    # learned-MoE knobs (ignored for `kind='modality'`)
    n_experts: int | None = None
    top_k: int = 2
    routing_mode: RoutingMode = RoutingMode.TOKEN_CHOICE
    capacity_factor: float = 1.25
    aux_loss_coef: float = 0.01
    router_jitter_eps: float = 1e-2
    z_loss_coef: float = 1e-3

    disable_drop_path: bool = False
    disable_layer_dropout: bool = False

    # modality-MoE knobs (ignored for `kind='learned'`)
    modality_ids: list[int] | None = None

    @classmethod
    def from_yaml(cls, raw: Mapping[str, Any], default_dropout: float = 0.0) -> MoEBlockConfig:
        cfg = dict(raw)
        kind = str(cfg.pop("kind", "learned"))
        if kind not in ("learned", "modality"):
            raise ValueError(f"backbone.moe.blocks[*].kind must be 'learned' or 'modality', got {kind!r}.")

        routing_str = str(cfg.pop("routing_mode", "token_choice"))
        try:
            routing_mode = RoutingMode(routing_str)
        except ValueError as e:
            raise ValueError(
                f"learned-MoE routing_mode must be 'token_choice' or 'expert_choice', got {routing_str!r}"
            ) from e

        return cls(
            kind=kind,
            layers=list(cfg.pop("layers")) if cfg.get("layers") is not None else None,
            expert_hidden_dim=cfg.pop("expert_hidden_dim", None),
            dropout=float(cfg.pop("dropout", default_dropout)),
            n_experts=cfg.pop("n_experts", None),
            top_k=int(cfg.pop("top_k", 2)),
            routing_mode=routing_mode,
            capacity_factor=float(cfg.pop("capacity_factor", 1.25)),
            aux_loss_coef=float(cfg.pop("aux_loss_coef", 0.01)),
            router_jitter_eps=float(cfg.pop("router_jitter_eps", 1e-2)),
            z_loss_coef=float(cfg.pop("z_loss_coef", 1e-3)),
            disable_drop_path=bool(cfg.pop("disable_drop_path", True)),
            disable_layer_dropout=bool(cfg.pop("disable_layer_dropout", True)),
            modality_ids=list(cfg.pop("modality_ids")) if cfg.get("modality_ids") is not None else None,
        )


@dataclass
class MoEConfig:
    """The top-level `backbone.moe` block."""

    blocks: list[MoEBlockConfig] = field(default_factory=list)
    aux_coef: float = 1.0

    @classmethod
    def from_yaml(cls, raw: Mapping[str, Any] | None) -> MoEConfig | None:
        """Parse `backbone.moe` (or `None` when absent)."""
        if raw is None:
            return None

        cfg = dict(raw)
        aux_coef = float(cfg.pop("aux_coef", 1.0))
        default_dropout = float(cfg.pop("dropout", 0.0))

        blocks_raw = cfg.pop("blocks", None)
        if blocks_raw is None:
            blocks_raw = [{"kind": "learned", **cfg}]

        return cls(
            blocks=[MoEBlockConfig.from_yaml(b, default_dropout=default_dropout) for b in blocks_raw],
            aux_coef=aux_coef,
        )
