"""Smoke tests for ``routing.py`` - pT-hard token-routing helpers.

The file is restored as a back-compat utility: ``RoutingConfig``,
``GatedScatterCombination``, and the ``gather_by_index`` /
``gather_pairwise_by_index`` / ``scatter_back`` helpers. The in-block
routing adapter that would wire these into ``Rank3AttentionBlock`` is
not yet ported to the rewrite branch, so this file only validates that
the standalone helpers still compute correctly.

Out of scope: integration with CANDY's forward (CANDY raises
``NotImplementedError`` if a ``routing_config`` is supplied; see
``test_candy.py``).
"""

from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf
from seesawml.models.attention.rank3_attention.routing import (
    GatedScatterCombination,
    RoutingConfig,
    _build_routing_config,
    gather_by_index,
    gather_pairwise_by_index,
    scatter_back,
    validate_routing_config,
)

B, N, K, D = 2, 8, 3, 16


def test_routing_config_validates() -> None:
    cfg = RoutingConfig(rank3_k=4, gate_init_bias=-2.5)
    validate_routing_config(cfg)
    assert cfg.rank3_k == 4

    with pytest.raises(ValueError, match=r"rank3_k must be >= 2"):
        validate_routing_config(RoutingConfig(rank3_k=1))


def test_build_routing_config_returns_none_when_disabled() -> None:
    cfg = OmegaConf.create({"routing": {"enabled": False, "rank3_k": 16}})
    assert _build_routing_config(cfg) is None


def test_build_routing_config_returns_none_when_absent() -> None:
    cfg = OmegaConf.create({})
    assert _build_routing_config(cfg) is None


def test_build_routing_config_constructs_when_enabled() -> None:
    cfg = OmegaConf.create({"routing": {"enabled": True, "rank3_k": 12, "gate_init_bias": -2.0}})
    out = _build_routing_config(cfg)
    assert out is not None
    assert out.rank3_k == 12
    assert out.gate_init_bias == pytest.approx(-2.0)


def test_gather_by_index() -> None:
    emb = torch.randn(B, N, D)
    idx = torch.tensor([[0, 2, 4], [1, 3, 5]])  # (B, K)
    out = gather_by_index(emb, idx)
    assert out.shape == (B, K, D)
    # Spot-check: row 0 of out should equal emb[0, idx[0, 0]].
    assert torch.equal(out[0, 0], emb[0, idx[0, 0]])
    assert torch.equal(out[1, 2], emb[1, idx[1, 2]])


def test_gather_pairwise_by_index() -> None:
    H = 4
    pw = torch.randn(B, H, N, N)
    idx = torch.tensor([[0, 2, 4], [1, 3, 5]])  # (B, K)
    out = gather_pairwise_by_index(pw, idx)
    assert out.shape == (B, H, K, K)
    # Spot-check: out[0, :, 0, 1] should equal pw[0, :, idx[0,0], idx[0,1]].
    assert torch.equal(out[0, :, 0, 1], pw[0, :, idx[0, 0], idx[0, 1]])


def test_scatter_back_zero_delta_is_identity() -> None:
    """A zero residual must leave the sequence unchanged regardless of gate."""
    emb = torch.randn(B, N, D)
    idx = torch.tensor([[0, 2, 4], [1, 3, 5]])
    delta = torch.zeros(B, K, D)
    gate = torch.ones(B, K, D)

    out = scatter_back(emb, delta, idx, gate)
    assert torch.allclose(out, emb)


def test_scatter_back_adds_gated_delta() -> None:
    """``out[idx[b,j]] = emb[idx[b,j]] + gate * delta`` at routed positions; unchanged elsewhere."""
    emb = torch.randn(B, N, D)
    idx = torch.tensor([[0, 2, 4], [1, 3, 5]])
    delta = torch.randn(B, K, D)
    gate = torch.full((B, K, D), 0.5)

    out = scatter_back(emb, delta, idx, gate)

    routed_positions: set[tuple[int, int]] = set()
    for b in range(B):
        for j in range(K):
            pos = int(idx[b, j].item())
            routed_positions.add((b, pos))
            expected = emb[b, pos] + 0.5 * delta[b, j]
            assert torch.allclose(out[b, pos], expected), f"mismatch at b={b}, pos={pos}"

    # Non-routed positions stay byte-for-byte identical to the input.
    for b in range(B):
        for pos in range(N):
            if (b, pos) in routed_positions:
                continue
            assert torch.equal(out[b, pos], emb[b, pos]), f"unrouted pos {pos} changed in batch {b}"


def test_gated_scatter_combination_init_bias_drives_sigmoid_near_zero() -> None:
    gsc = GatedScatterCombination(embed_dim=D, gate_init_bias=-3.0)
    x = torch.zeros(B, K, D)  # zero input -> output = sigma(bias) ~ sigma(-3) ~ 0.047
    gate = gsc(x)
    assert gate.shape == (B, K, D)
    assert (gate < 0.1).all(), f"sigma(-3) ~ 0.047 but max gate value is {gate.max().item():.3f}"


def test_gated_scatter_combination_gradient_flows() -> None:
    gsc = GatedScatterCombination(embed_dim=D, gate_init_bias=-3.0).train()
    x = torch.randn(B, K, D, requires_grad=True)
    gate = gsc(x)
    gate.sum().backward()
    assert x.grad is not None
    assert gsc.gate.weight.grad is not None
    assert gsc.gate.weight.grad.abs().max().item() > 0
