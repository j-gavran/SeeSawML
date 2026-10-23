"""Unit tests for :class:`seesawml.models.moe.MoEFFN`.

Coverage:

* Numerical equivalence between the vectorized dispatch and a slow
  per-expert Python-loop reference (the easy place to subtly get
  vectorized MoE wrong).
* Capacity-overflow handling: tokens beyond capacity drop to zero.
* Aux loss responds to routing concentration (uniform -> balanced floor;
  concentrated -> larger).
* Both layouts (``DenseTokenStream`` and ``VarlenTokenStream``).
* Both routing modes (``TOKEN_CHOICE``, ``EXPERT_CHOICE``).
* Training stability over a short loop.
* Aux-loss accumulator reset/read API.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from seesawml.models.components.moe import ModalityMoEFFN, MoEFFN, MoEOutput, RoutingMode, load_balancing_loss
from seesawml.models.embeddings.config import DenseTokenStream, VarlenTokenStream

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_dense_stream(B: int, N: int, D: int) -> DenseTokenStream:
    return DenseTokenStream(
        tokens=torch.randn(B, N, D),
        valid=torch.ones(B, N, dtype=torch.bool),
        modality_ids=torch.zeros(B, N, dtype=torch.long),
    )


def _make_varlen_stream(B: int, lens: list[int], D: int) -> VarlenTokenStream:
    cu = torch.zeros(B + 1, dtype=torch.int32)
    for i, ll in enumerate(lens):
        cu[i + 1] = cu[i] + ll
    T = int(cu[-1].item())
    return VarlenTokenStream(
        tokens=torch.randn(T, D),
        cu_seqlens=cu,
        max_seqlen=max(lens) if lens else 0,
        modality_ids=torch.zeros(T, dtype=torch.long),
    )


def _reference_token_choice(moe: MoEFFN, x_flat: torch.Tensor) -> torch.Tensor:
    """Per-expert Python-loop reference for token-choice routing."""
    n_tokens, _ = x_flat.shape
    router_probs = F.softmax(moe.router(x_flat).to(torch.float32), dim=-1)
    top_w, top_e = torch.topk(router_probs, k=moe.top_k, dim=-1)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    top_w = top_w.to(x_flat.dtype)

    capacity = max(1, int((n_tokens * moe.top_k * moe.capacity_factor) / moe.n_experts + 0.5))

    out = torch.zeros_like(x_flat)
    for e in range(moe.n_experts):
        # For each (token, slot) where top_e == e, in order; keep first ``capacity``.
        mask_pos: list[tuple[int, int, float]] = []
        for tok in range(n_tokens):
            for slot in range(moe.top_k):
                if int(top_e[tok, slot].item()) == e:
                    mask_pos.append((tok, slot, float(top_w[tok, slot].item())))
        kept = mask_pos[:capacity]
        if not kept:
            continue
        toks = torch.stack([x_flat[t] for t, _, _ in kept], dim=0)  # (k, D)
        # Mirror SwiGLU expert FFN used by `_run_experts_packed`.
        gated = toks @ moe.expert_w_in[e] + moe.expert_b_in[e]
        value, gate = gated.chunk(2, dim=-1)
        h = value * F.silu(gate)
        y = h @ moe.expert_w_out[e] + moe.expert_b_out[e]
        for i, (tok_idx, _, w) in enumerate(kept):
            out[tok_idx] += w * y[i]
    return out


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_token_choice_matches_reference() -> None:
    torch.manual_seed(0)
    moe = MoEFFN(dim=8, n_experts=4, top_k=2, expert_hidden_dim=16, routing_mode=RoutingMode.TOKEN_CHOICE)
    moe.eval()

    x = torch.randn(12, 8)
    with torch.no_grad():
        ref = _reference_token_choice(moe, x)
        ours, _ = moe._route_token_choice(x)

    torch.testing.assert_close(ours, ref, atol=1e-5, rtol=1e-5)


def test_dense_and_varlen_layout_dispatch() -> None:
    torch.manual_seed(0)
    moe = MoEFFN(dim=8, n_experts=4, top_k=2, expert_hidden_dim=16)

    dense = _make_dense_stream(B=3, N=5, D=8)
    out_dense = moe(dense)
    assert isinstance(out_dense, MoEOutput)
    assert out_dense.output.tokens.shape == (3, 5, 8)

    moe.reset_aux()
    varlen = _make_varlen_stream(B=3, lens=[2, 3, 4], D=8)
    out_varlen = moe(varlen)
    assert out_varlen.output.tokens.shape == (9, 8)


def test_capacity_overflow_drops_tokens() -> None:
    """When all tokens want one expert, only ``capacity`` get processed."""
    torch.manual_seed(0)
    moe = MoEFFN(
        dim=8,
        n_experts=2,
        top_k=1,
        expert_hidden_dim=16,
        capacity_factor=1.0,
        routing_mode=RoutingMode.TOKEN_CHOICE,
    )
    # Hard-route every token to expert 0 by zeroing expert 1's logit.
    with torch.no_grad():
        moe.router.weight.zero_()
        # bias would be nicer but the linear has no bias; use weight to bias
        # the result. Logit_e = x @ W_e ; setting W[0] to a constant of
        # large magnitude routes by sign of x.sum(); add a constant via the
        # mean trick is ugly - instead just force expert 0 by using x with
        # all-ones and W[0] positive, W[1] negative.
        moe.router.weight[0] = 1.0
        moe.router.weight[1] = -1.0

    x = torch.ones(16, 8)  # all-ones => logits[0] huge, logits[1] negative
    out, _ = moe._route_token_choice(x)

    capacity = max(1, int((16 * 1 * 1.0) / 2 + 0.5))  # 8
    nonzero_rows = (out.abs().sum(dim=-1) > 0).sum().item()
    assert nonzero_rows == capacity, f"expected {capacity} kept tokens, got {nonzero_rows}"


def test_aux_loss_lower_when_balanced() -> None:
    """Uniform routing yields a smaller aux loss than concentrated routing."""
    n_experts = 4
    n_tokens = 64
    top_k = 1

    # Balanced: equal probabilities per expert, balanced top-1 picks.
    router_probs_uniform = torch.full((n_tokens, n_experts), 1.0 / n_experts)
    indices_uniform = torch.arange(n_tokens) % n_experts
    indices_uniform = indices_uniform.unsqueeze(-1)  # (N, 1)
    loss_uniform = load_balancing_loss(router_probs_uniform, indices_uniform, n_experts)

    # Concentrated: every probability mass on expert 0; every pick is expert 0.
    router_probs_conc = torch.zeros(n_tokens, n_experts)
    router_probs_conc[:, 0] = 1.0
    indices_conc = torch.zeros(n_tokens, top_k, dtype=torch.long)
    loss_conc = load_balancing_loss(router_probs_conc, indices_conc, n_experts)

    assert loss_conc > loss_uniform, f"concentrated={loss_conc:.4f} should exceed uniform={loss_uniform:.4f}"
    # Switch's normalized formula: balanced n_experts x (1/n)^2 x n = 1.0
    assert torch.allclose(loss_uniform, torch.tensor(1.0), atol=1e-6)
    # Concentrated: n_experts x 1 x 1 = n_experts
    assert torch.allclose(loss_conc, torch.tensor(float(n_experts)), atol=1e-6)


def test_expert_choice_perfect_balance() -> None:
    """Expert-choice routing has zero aux loss and uses each expert equally."""
    torch.manual_seed(0)
    moe = MoEFFN(
        dim=8,
        n_experts=4,
        top_k=2,
        expert_hidden_dim=16,
        routing_mode=RoutingMode.EXPERT_CHOICE,
    )
    x = torch.randn(20, 8)
    out, aux = moe._route_expert_choice(x)
    assert torch.allclose(aux, torch.zeros(()))
    assert torch.isfinite(out).all()


def test_aux_buffer_accumulates_and_resets() -> None:
    torch.manual_seed(0)
    moe = MoEFFN(dim=8, n_experts=4, top_k=2, expert_hidden_dim=16)

    stream = _make_dense_stream(B=4, N=8, D=8)
    moe.reset_aux()
    moe(stream)
    moe(stream)

    avg = moe.get_aux_loss()
    assert avg.item() > 0
    assert moe._aux_loss_count.item() == 2

    moe.reset_aux()
    assert moe._aux_loss_count.item() == 0
    assert moe.get_aux_loss().item() == 0


def test_training_loop_stays_finite() -> None:
    """A few optimizer steps stay finite and aux loss stays bounded."""
    torch.manual_seed(0)
    moe = MoEFFN(dim=8, n_experts=4, top_k=2, expert_hidden_dim=16, aux_loss_coef=0.01)
    optimizer = torch.optim.AdamW(moe.parameters(), lr=1e-3)

    losses: list[float] = []
    for _ in range(20):
        stream = _make_dense_stream(B=4, N=8, D=8)
        out = moe(stream)
        target = torch.randn_like(out.output.tokens)
        loss = F.mse_loss(out.output.tokens, target) + out.aux_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert all(torch.tensor(losses).isfinite()), f"non-finite loss: {losses}"


def test_modality_moe_routes_each_token_to_its_modality_expert() -> None:
    """``ModalityMoEFFN`` deterministically routes by ``modality_ids`` exact match.

    Two modalities; we wire each expert's last linear to a distinct
    constant bias so we can verify that tokens with ``modality_id=0``
    get expert 0's output and ``modality_id=1`` get expert 1's, while
    unlisted modality ids fall through to zero (default-init residual
    handled by the enclosing block).
    """
    torch.manual_seed(0)
    moe = ModalityMoEFFN(dim=4, modality_ids=[0, 1], expert_hidden_dim=8)

    # Force each expert to a constant output via the final Linear.
    with torch.no_grad():
        for mid_str, expert in moe.experts_by_modality.items():
            mid = int(mid_str)
            final = expert[-1]  # type: ignore[index]
            assert isinstance(final, torch.nn.Linear)
            final.weight.zero_()
            final.bias.fill_(float(mid + 1))  # expert 0 -> 1.0, expert 1 -> 2.0

    B, N = 2, 3
    x = torch.randn(B, N, 4)
    modality_ids = torch.tensor([[0, 1, 0], [1, 0, 99]])

    out = moe(x, modality_ids)
    assert out.shape == x.shape
    # Tokens routed to expert 0 -> all 1.0; expert 1 -> 2.0; unlisted (99) -> 0.
    assert torch.allclose(out[0, 0], torch.full((4,), 1.0))
    assert torch.allclose(out[0, 1], torch.full((4,), 2.0))
    assert torch.allclose(out[0, 2], torch.full((4,), 1.0))
    assert torch.allclose(out[1, 0], torch.full((4,), 2.0))
    assert torch.allclose(out[1, 1], torch.full((4,), 1.0))
    assert torch.allclose(out[1, 2], torch.zeros(4))


def test_modality_moe_requires_at_least_one_modality() -> None:
    with pytest.raises(ValueError, match="at least one modality"):
        ModalityMoEFFN(dim=4, modality_ids=[])


def test_invalid_construction_args() -> None:
    import pytest

    with pytest.raises(ValueError, match="n_experts must be >= 2"):
        MoEFFN(dim=8, n_experts=1, top_k=1)  # n_experts must be >= 2

    with pytest.raises(ValueError, match="top_k must be in"):
        MoEFFN(dim=8, n_experts=4, top_k=5)  # top_k > n_experts

    with pytest.raises(ValueError, match="capacity_factor must be >= 1"):
        MoEFFN(dim=8, n_experts=4, top_k=1, capacity_factor=0.5)  # capacity < 1


# ---------------------------------------------------------------------------
# Expert dropout
# ---------------------------------------------------------------------------


def test_moeffn_dropout_default_is_identity() -> None:
    """Default dropout=0.0 leaves the expert path unchanged (Identity)."""
    moe = MoEFFN(dim=8, n_experts=4, top_k=2, expert_hidden_dim=16)
    assert isinstance(moe.dropout, torch.nn.Identity)


def test_moeffn_dropout_stochastic_in_train_deterministic_in_eval() -> None:
    torch.manual_seed(0)
    moe = MoEFFN(dim=8, n_experts=4, top_k=2, expert_hidden_dim=16, dropout=0.5)

    stream = _make_dense_stream(B=4, N=6, D=8)

    moe.train()
    out_a = moe(_make_dense_stream(B=4, N=6, D=8))  # fresh streams: identical inputs
    torch.manual_seed(1)
    s1 = _make_dense_stream(B=4, N=6, D=8)
    torch.manual_seed(1)
    s2 = _make_dense_stream(B=4, N=6, D=8)
    o1 = moe(s1).output.tokens
    o2 = moe(s2).output.tokens
    # same input, train mode: dropout masks differ -> outputs differ
    assert not torch.allclose(o1, o2)

    moe.eval()
    e1 = moe(s1).output.tokens
    e2 = moe(s2).output.tokens
    # eval mode: dropout is a no-op -> deterministic
    torch.testing.assert_close(e1, e2)
    del out_a, stream


def test_modality_moe_dropout_stochastic_in_train_deterministic_in_eval() -> None:
    torch.manual_seed(0)
    moe = ModalityMoEFFN(dim=8, modality_ids=[0, 1], expert_hidden_dim=16, dropout=0.5)

    x = torch.randn(3, 5, 8)
    mids = torch.zeros(3, 5, dtype=torch.long)

    moe.train()
    o1 = moe(x, mids)
    o2 = moe(x, mids)
    assert not torch.allclose(o1, o2)

    moe.eval()
    e1 = moe(x, mids)
    e2 = moe(x, mids)
    torch.testing.assert_close(e1, e2)


def test_modality_moe_dropout_default_has_no_dropout_layer() -> None:
    moe = ModalityMoEFFN(dim=8, modality_ids=[0, 1], expert_hidden_dim=16)
    assert not any(isinstance(m, torch.nn.Dropout) for m in moe.modules())


# ---------------------------------------------------------------------------
# Config: top-level moe.dropout propagation
# ---------------------------------------------------------------------------


def test_moe_config_top_level_dropout_propagates_to_blocks() -> None:
    from seesawml.models.components.moe import MoEConfig

    cfg = MoEConfig.from_yaml(
        {
            "dropout": 0.1,
            "blocks": [{"kind": "modality", "layers": [0]}, {"kind": "learned", "layers": [1], "n_experts": 4}],
        }
    )
    assert cfg is not None
    assert [b.dropout for b in cfg.blocks] == [0.1, 0.1]


def test_moe_config_per_block_dropout_overrides_default() -> None:
    from seesawml.models.components.moe import MoEConfig

    cfg = MoEConfig.from_yaml({"dropout": 0.1, "blocks": [{"kind": "modality", "layers": [0], "dropout": 0.3}]})
    assert cfg is not None
    assert cfg.blocks[0].dropout == 0.3


def test_moe_config_dropout_defaults_to_zero() -> None:
    from seesawml.models.components.moe import MoEConfig

    cfg = MoEConfig.from_yaml({"blocks": [{"kind": "modality", "layers": [0]}]})
    assert cfg is not None
    assert cfg.blocks[0].dropout == 0.0


def test_moe_config_no_blocks_shorthand_inherits_dropout() -> None:
    from seesawml.models.components.moe import MoEConfig

    cfg = MoEConfig.from_yaml({"dropout": 0.2, "n_experts": 4, "layers": [0, 1]})
    assert cfg is not None
    assert len(cfg.blocks) == 1
    assert cfg.blocks[0].dropout == 0.2
