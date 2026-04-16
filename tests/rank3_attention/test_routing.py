"""Tests for pT-hard token routing (routing.py) and CANDY routing integration.

Unit tests (routing.py components):
    1. RoutingConfig validation
    2. gather_by_index correctness
    3. gather_pairwise_by_index correctness
    4. scatter_back correctness
    5. GatedScatterCombination gate init

Integration tests (CANDY + pT-hard routing):
    6. CANDY forward with routing — output shape, no NaN
    7. Gradient flow through scatter_combiner, rank-3 blocks
    8. CANDY without routing — backward compat
    9. Routing + triplet_bias=True — triplet features on k particles
   10. Deterministic inference — eval mode reproduces
   11. Partial participation routing

Run:
    python -m pytest tests/rank3_attention/test_routing.py -x -v
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
from seesawml.models.transformers.part.config import (
    ParticleAttentionConfig,
    ParticleFeatureSpec,
)
from seesawml.models.transformers.rank3_attention.candy import CANDY
from seesawml.models.transformers.rank3_attention.rank3_config import Rank3Config
from seesawml.models.transformers.rank3_attention.routing import (
    GatedScatterCombination,
    RoutingConfig,
    gather_by_index,
    gather_pairwise_by_index,
    scatter_back,
    validate_routing_config,
)
from torch import Tensor

# ── Shared dims ──
B = 2
N = 16
D = 32
H = 4
k = 4


# =====================================================================
# RoutingConfig validation
# =====================================================================


class TestRoutingConfig:
    def test_defaults_valid(self) -> None:
        cfg = RoutingConfig()
        validate_routing_config(cfg)

    @pytest.mark.parametrize(
        "field, value",
        [
            ("rank3_k", 1),
            ("rank3_k", 0),
            ("rank3_k", -1),
        ],
    )
    def test_validation_rejects_invalid(self, field: str, value: float) -> None:
        kwargs = {field: value}
        cfg = RoutingConfig(**kwargs)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            validate_routing_config(cfg)

    def test_frozen(self) -> None:
        cfg = RoutingConfig()
        with pytest.raises(AttributeError):
            cfg.rank3_k = 8  # type: ignore[misc]


# =====================================================================
# gather_by_index
# =====================================================================


class TestGatherByIndex:
    def test_correctness(self) -> None:
        torch.manual_seed(42)
        x = torch.randn(B, N, D)
        idx = torch.tensor([[0, 3, 7, 1], [2, 5, 0, 9]])
        result = gather_by_index(x, idx)
        assert result.shape == (B, k, D)
        for b in range(B):
            for j in range(k):
                assert torch.equal(result[b, j], x[b, idx[b, j]])

    def test_rejects_wrong_ndim(self) -> None:
        with pytest.raises(AssertionError):
            gather_by_index(torch.randn(N, D), torch.randint(0, N, (k,)))


# =====================================================================
# gather_pairwise_by_index
# =====================================================================


class TestGatherPairwiseByIndex:
    def test_correctness_multihead(self) -> None:
        torch.manual_seed(42)
        pw = torch.randn(B, H, N, N)
        idx = torch.tensor([[0, 3, 7, 1], [2, 5, 0, 9]])
        result = gather_pairwise_by_index(pw, idx)
        assert result.shape == (B, H, k, k)
        for b in range(B):
            expected = pw[b, :, idx[b]][:, :, idx[b]]
            assert torch.allclose(result[b], expected)

    def test_correctness_single_channel(self) -> None:
        torch.manual_seed(42)
        adj = torch.randn(B, 1, N, N)
        idx = torch.tensor([[0, 3, 7, 1], [2, 5, 0, 9]])
        result = gather_pairwise_by_index(adj, idx)
        assert result.shape == (B, 1, k, k)
        for b in range(B):
            expected = adj[b, :, idx[b]][:, :, idx[b]]
            assert torch.allclose(result[b], expected)


# =====================================================================
# scatter_back
# =====================================================================


class TestScatterBack:
    def test_correctness(self) -> None:
        torch.manual_seed(42)
        seq = torch.randn(B, N, D)
        r3_out = torch.randn(B, k, D)
        gate = torch.ones(B, k, D) * 0.5
        idx = torch.tensor([[0, 3, 7, 1], [2, 5, 0, 9]])
        result = scatter_back(seq, r3_out, idx, gate)
        assert result.shape == (B, N, D)
        for b in range(B):
            for j in range(k):
                i = idx[b, j].item()
                expected = seq[b, i] + gate[b, j] * r3_out[b, j]
                assert torch.allclose(result[b, i], expected)

    def test_non_selected_unchanged(self) -> None:
        torch.manual_seed(42)
        seq = torch.randn(B, N, D)
        r3_out = torch.randn(B, k, D)
        gate = torch.ones(B, k, D)
        idx = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]])
        result = scatter_back(seq, r3_out, idx, gate)
        for b in range(B):
            selected_set = set(idx[b].tolist())
            for i in range(N):
                if i not in selected_set:
                    assert torch.equal(result[b, i], seq[b, i])

    def test_no_inplace_mutation(self) -> None:
        torch.manual_seed(42)
        seq = torch.randn(B, N, D)
        seq_clone = seq.clone()
        r3_out = torch.randn(B, k, D)
        gate = torch.ones(B, k, D)
        idx = torch.randint(0, N, (B, k))
        _ = scatter_back(seq, r3_out, idx, gate)
        assert torch.equal(seq, seq_clone)


# =====================================================================
# GatedScatterCombination
# =====================================================================


class TestGatedScatterCombination:
    def test_gate_init(self) -> None:
        gsc = GatedScatterCombination(embed_dim=D, gate_init_bias=-3.0)
        x = torch.zeros(B, k, D)
        gate = gsc(x)
        expected = torch.sigmoid(torch.tensor(-3.0))
        assert gate.mean().item() == pytest.approx(expected.item(), abs=0.01)

    def test_output_shape(self) -> None:
        gsc = GatedScatterCombination(embed_dim=D)
        x = torch.randn(B, k, D)
        gate = gsc(x)
        assert gate.shape == (B, k, D)

    def test_output_range(self) -> None:
        gsc = GatedScatterCombination(embed_dim=D)
        x = torch.randn(B, k, D)
        gate = gsc(x)
        assert (gate >= 0).all() and (gate <= 1).all()


# =====================================================================
# Integration tests: CANDY + pT-hard routing
# =====================================================================

EMBED_DIM = 32
HEADS = 2
DIM_HEAD = 16
N_OBJECTS = 8
N_FEATURES = 5
N_EVENTS = 2
BATCH = 2
ROUTE_K = 4


def _build_candy_with_routing(
    routing_config: RoutingConfig | None = None,
    rank3_config: Rank3Config | None = None,
    triplet_bias: bool = False,
) -> CANDY:
    """Build a minimal CANDY model with pT-hard routing support."""
    obj = "jets"
    numer_idx = {"events": np.array([0, 1]), obj: np.arange(N_FEATURES)}
    categ_idx = {"events": np.array([], dtype=int), obj: np.array([], dtype=int)}
    categories: dict[str, np.ndarray | None] = {"events": None, obj: None}
    numer_pad = {"events": 0.0, obj: 0.0}
    categ_pad: dict[str, int | None] = {"events": 0, obj: 0}
    obj_dims = {obj: N_OBJECTS}

    pa_config = ParticleAttentionConfig(
        specs=[
            ParticleFeatureSpec(
                object_name=obj,
                pt_index=0,
                eta_index=1,
                phi_index=2,
                energy_index=3,
            ),
        ],
        participating_objects=[obj],
        embed_dims=(EMBED_DIM, HEADS),
        quantities=["delta_r", "kt", "z", "m2"],
    )

    if rank3_config is None:
        rank3_config = Rank3Config(
            enabled=True,
            num_blocks=1,
            scoring="esp",
            triplet_bias=triplet_bias,
            score_clamp=15.0,
        )

    return CANDY(
        embedding_dim=EMBED_DIM,
        numer_idx=numer_idx,
        categ_idx=categ_idx,
        categories=categories,
        numer_padding_tokens=numer_pad,
        categ_padding_tokens=categ_pad,
        object_dimensions=obj_dims,
        heads=HEADS,
        dim_head=DIM_HEAD,
        particle_blocks=1,
        class_blocks=1,
        ff_hidden_mult=2,
        dim_out=1,
        attn_dropout=0.0,
        ff_dropout=0.0,
        particle_attention=pa_config,
        rank3_config=rank3_config,
        routing_config=routing_config,
    )


def _make_inputs(
    batch: int = BATCH,
) -> tuple[Tensor, Tensor, Tensor]:
    X_events = torch.randn(batch, N_EVENTS)
    X_jets = torch.randn(batch, N_OBJECTS, N_FEATURES)
    X_jets[:, :, 0] = X_jets[:, :, 0].abs() + 0.1  # pt > 0
    X_jets[:, :, 3] = X_jets[:, :, 3].abs() + 1.0  # energy > 0
    valid_jets = torch.ones(batch, N_OBJECTS, dtype=torch.bool)
    return X_events, X_jets, valid_jets


# =====================================================================
# CANDY forward with pT-hard routing
# =====================================================================


class TestCANDYRoutingForward:
    def test_output_shape(self) -> None:
        torch.manual_seed(42)
        rc = RoutingConfig(rank3_k=ROUTE_K)
        model = _build_candy_with_routing(routing_config=rc)
        model.eval()
        X_events, X_jets, valid_jets = _make_inputs()
        out = model(X_events, [X_jets], valid=[valid_jets])
        assert out.shape == (BATCH, 1)
        assert not torch.isnan(out).any()
        assert torch.isfinite(out).all()

    def test_training_forward(self) -> None:
        torch.manual_seed(42)
        rc = RoutingConfig(rank3_k=ROUTE_K)
        model = _build_candy_with_routing(routing_config=rc)
        model.train()
        X_events, X_jets, valid_jets = _make_inputs()
        out = model(X_events, [X_jets], valid=[valid_jets])
        assert out.shape == (BATCH, 1)
        assert not torch.isnan(out).any()

    def test_rank3_k_larger_than_available_tokens_is_clamped(self) -> None:
        torch.manual_seed(42)
        rc = RoutingConfig(rank3_k=N_OBJECTS + 5)
        model = _build_candy_with_routing(routing_config=rc)
        model.eval()
        X_events, X_jets, valid_jets = _make_inputs()
        out = model(X_events, [X_jets], valid=[valid_jets])
        assert out.shape == (BATCH, 1)


# =====================================================================
# Gradient flow
# =====================================================================


class TestCANDYRoutingGradients:
    def test_scatter_combiner_grads(self) -> None:
        torch.manual_seed(42)
        rc = RoutingConfig(rank3_k=ROUTE_K)
        model = _build_candy_with_routing(routing_config=rc)
        model.train()
        X_events, X_jets, valid_jets = _make_inputs()
        out = model(X_events, [X_jets], valid=[valid_jets])
        out.sum().backward()
        w = model.scatter_combiner.gate.weight
        assert w.grad is not None, "Scatter combiner gate has no gradient"
        assert w.grad.abs().sum() > 0, "Scatter combiner gate gradient is all zeros"

    def test_rank3_block_grads(self) -> None:
        torch.manual_seed(42)
        rc = RoutingConfig(rank3_k=ROUTE_K)
        model = _build_candy_with_routing(routing_config=rc)
        model.train()
        X_events, X_jets, valid_jets = _make_inputs()
        out = model(X_events, [X_jets], valid=[valid_jets])
        out.sum().backward()
        found_grad = False
        for name, p in model.rank3_blocks[0].named_parameters():
            if p.requires_grad and p.grad is not None and p.grad.abs().sum() > 0:
                found_grad = True
                break
        assert found_grad, "No rank-3 block parameters received gradients"


# =====================================================================
# CANDY without routing — backward compat
# =====================================================================


class TestCANDYBackwardCompat:
    def test_no_routing_identical(self) -> None:
        torch.manual_seed(42)
        cfg = Rank3Config(
            enabled=True,
            num_blocks=1,
            scoring="esp",
            triplet_bias=False,
            score_clamp=15.0,
        )
        model = _build_candy_with_routing(routing_config=None, rank3_config=cfg)
        model.eval()
        X_events, X_jets, valid_jets = _make_inputs()
        out = model(X_events, [X_jets], valid=[valid_jets])
        assert out.shape == (BATCH, 1)
        assert not torch.isnan(out).any()

    def test_routing_requires_rank3(self) -> None:
        with pytest.raises(ValueError, match="rank-3"):
            _build_candy_with_routing(
                routing_config=RoutingConfig(rank3_k=ROUTE_K),
                rank3_config=Rank3Config(enabled=False),
            )


# =====================================================================
# Routing + triplet_bias
# =====================================================================


class TestRoutingTripletBias:
    def test_triplet_bias_on_k_particles(self) -> None:
        torch.manual_seed(42)
        rc = RoutingConfig(rank3_k=ROUTE_K)
        model = _build_candy_with_routing(routing_config=rc, triplet_bias=True)
        model.eval()
        X_events, X_jets, valid_jets = _make_inputs()
        out = model(X_events, [X_jets], valid=[valid_jets])
        assert out.shape == (BATCH, 1)
        assert not torch.isnan(out).any()

    def test_triplet_bias_training_grads(self) -> None:
        torch.manual_seed(42)
        rc = RoutingConfig(rank3_k=ROUTE_K)
        model = _build_candy_with_routing(routing_config=rc, triplet_bias=True)
        model.train()
        X_events, X_jets, valid_jets = _make_inputs()
        out = model(X_events, [X_jets], valid=[valid_jets])
        out.sum().backward()
        found = False
        for name, p in model.triplet_embedder.named_parameters():
            if p.requires_grad and p.grad is not None and p.grad.abs().sum() > 0:
                found = True
                break
        assert found, "Triplet embedder received no gradients through routing"


# =====================================================================
# Deterministic inference
# =====================================================================


class TestDeterministicInference:
    def test_eval_reproducible(self) -> None:
        torch.manual_seed(42)
        rc = RoutingConfig(rank3_k=ROUTE_K)
        model = _build_candy_with_routing(routing_config=rc)
        model.eval()
        X_events, X_jets, valid_jets = _make_inputs()
        out1 = model(X_events, [X_jets], valid=[valid_jets])
        out2 = model(X_events, [X_jets], valid=[valid_jets])
        assert torch.equal(out1, out2)


# =====================================================================
# Partial participation routing
# =====================================================================

_PP_N_JETS = 16
_PP_N_TRACKS = 8
_PP_N_TOTAL = _PP_N_JETS + _PP_N_TRACKS
_PP_N_JET_FEATS = 5
_PP_N_TRACK_FEATS = 6
_PP_ROUTE_K = 4


def _build_candy_partial_participation(
    routing_config: RoutingConfig | None = None,
    rank3_config: Rank3Config | None = None,
) -> CANDY:
    """Build CANDY with two object types but only jets participating."""
    numer_idx = {
        "events": np.array([0, 1]),
        "jets": np.arange(_PP_N_JET_FEATS),
        "tracks": np.arange(_PP_N_TRACK_FEATS),
    }
    categ_idx = {
        "events": np.array([], dtype=int),
        "jets": np.array([], dtype=int),
        "tracks": np.array([], dtype=int),
    }
    categories: dict[str, np.ndarray | None] = {
        "events": None,
        "jets": None,
        "tracks": None,
    }
    numer_pad = {"events": 0.0, "jets": 0.0, "tracks": 0.0}
    categ_pad: dict[str, int | None] = {"events": 0, "jets": 0, "tracks": 0}
    obj_dims = {"jets": _PP_N_JETS, "tracks": _PP_N_TRACKS}

    pa_config = ParticleAttentionConfig(
        specs=[
            ParticleFeatureSpec(
                object_name="jets",
                pt_index=0,
                eta_index=1,
                phi_index=2,
                energy_index=3,
            ),
        ],
        participating_objects=["jets"],
        embed_dims=(EMBED_DIM, HEADS),
        quantities=["delta_r", "kt", "z", "m2"],
    )

    if rank3_config is None:
        rank3_config = Rank3Config(
            enabled=True,
            num_blocks=1,
            scoring="esp",
            triplet_bias=True,
            score_clamp=15.0,
        )

    return CANDY(
        embedding_dim=EMBED_DIM,
        numer_idx=numer_idx,
        categ_idx=categ_idx,
        categories=categories,
        numer_padding_tokens=numer_pad,
        categ_padding_tokens=categ_pad,
        object_dimensions=obj_dims,
        heads=HEADS,
        dim_head=DIM_HEAD,
        particle_blocks=1,
        class_blocks=1,
        ff_hidden_mult=2,
        dim_out=1,
        attn_dropout=0.0,
        ff_dropout=0.0,
        particle_attention=pa_config,
        rank3_config=rank3_config,
        routing_config=routing_config,
    )


def _make_partial_inputs(
    batch: int = BATCH,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    X_events = torch.randn(batch, N_EVENTS)
    X_jets = torch.randn(batch, _PP_N_JETS, _PP_N_JET_FEATS)
    X_jets[:, :, 0] = X_jets[:, :, 0].abs() + 0.1
    X_jets[:, :, 3] = X_jets[:, :, 3].abs() + 1.0
    X_tracks = torch.randn(batch, _PP_N_TRACKS, _PP_N_TRACK_FEATS)
    valid_jets = torch.ones(batch, _PP_N_JETS, dtype=torch.bool)
    valid_tracks = torch.ones(batch, _PP_N_TRACKS, dtype=torch.bool)
    return X_events, X_jets, X_tracks, valid_jets, valid_tracks


class TestPartialParticipationRouting:
    def test_model_has_partial_participation(self) -> None:
        torch.manual_seed(42)
        rc = RoutingConfig(rank3_k=_PP_ROUTE_K)
        model = _build_candy_partial_participation(routing_config=rc)
        assert model._partial_participation is True

    def test_forward_with_triplet_bias(self) -> None:
        torch.manual_seed(42)
        rc = RoutingConfig(rank3_k=_PP_ROUTE_K)
        model = _build_candy_partial_participation(routing_config=rc)
        model.eval()
        X_events, X_jets, X_tracks, valid_jets, valid_tracks = _make_partial_inputs()
        out = model(X_events, [X_jets, X_tracks], valid=[valid_jets, valid_tracks])
        assert out.shape == (BATCH, 1)
        assert not torch.isnan(out).any()
        assert torch.isfinite(out).all()

    def test_training_grads_flow(self) -> None:
        torch.manual_seed(42)
        rc = RoutingConfig(rank3_k=_PP_ROUTE_K)
        model = _build_candy_partial_participation(routing_config=rc)
        model.train()
        X_events, X_jets, X_tracks, valid_jets, valid_tracks = _make_partial_inputs()
        out = model(X_events, [X_jets, X_tracks], valid=[valid_jets, valid_tracks])
        out.sum().backward()
        w = model.scatter_combiner.gate.weight
        assert w.grad is not None and w.grad.abs().sum() > 0

    def test_inverse_index_map_correctness(self) -> None:
        torch.manual_seed(42)
        rc = RoutingConfig(rank3_k=_PP_ROUTE_K)
        model = _build_candy_partial_participation(routing_config=rc)
        model.eval()

        captured: dict[str, Any] = {}
        original_fn = model._compute_routed_triplet_bias

        def spy(enc: Any, idx: Tensor, routed_valid: Tensor) -> tuple[Tensor | None, Tensor]:
            tb, tm = original_fn(enc, idx, routed_valid)
            captured["triplet_bias"] = tb
            captured["triplet_adj_mask"] = tm
            captured["idx"] = idx
            return tb, tm

        model._compute_routed_triplet_bias = spy  # type: ignore[assignment]
        X_events, X_jets, X_tracks, valid_jets, valid_tracks = _make_partial_inputs()
        _ = model(X_events, [X_jets, X_tracks], valid=[valid_jets, valid_tracks])

        tb = captured["triplet_bias"]
        tm = captured["triplet_adj_mask"]
        idx = captured["idx"]

        assert idx.shape == (BATCH, _PP_ROUTE_K)
        assert idx.max().item() < _PP_N_TOTAL
        assert tb is not None
        assert tb.shape == (BATCH, HEADS, _PP_ROUTE_K, _PP_ROUTE_K, _PP_ROUTE_K)
        assert tm.shape == (BATCH, 1, _PP_ROUTE_K, _PP_ROUTE_K, _PP_ROUTE_K)
        assert not torch.isnan(tb).any()
