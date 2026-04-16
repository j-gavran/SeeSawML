"""Integration tests for the CANDY model.

Tests cover:
- CANDY construction with rank3 config
- Forward pass (smoke tests)
- _run_rank3 path
- _classify_rank3 path
- Static helpers: _build_triplet_adjacency_mask, _scatter_triplet_mask
- Gradient flow

Run:
    python -m pytest tests/rank3_attention/test_integration.py -x -v
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from seesawml.models.transformers.part.config import (
    ParticleAttentionConfig,
    ParticleFeatureSpec,
)
from seesawml.models.transformers.rank3_attention.candy import CANDY
from seesawml.models.transformers.rank3_attention.rank3_config import Rank3Config
from torch import Tensor

# ── Shared dims ──
EMBED_DIM = 32
HEADS = 2
DIM_HEAD = 16
N_OBJECTS = 6
N_FEATURES = 5
N_EVENTS = 2
B = 2


# ── Helpers ──


def _build_candy(
    rank3_config: Rank3Config | None = None,
) -> CANDY:
    """Minimal CANDY with one jet collection."""
    obj = "jets"
    numer_idx = {"events": np.array([0, 1]), obj: np.arange(N_FEATURES)}
    categ_idx = {"events": np.array([], dtype=int), obj: np.array([], dtype=int)}
    categories = {"events": np.array([]), obj: np.empty((N_OBJECTS, 0))}
    numer_pad = {"events": None, obj: 0.0}
    categ_pad = {"events": None, obj: None}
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
        embed_dims=(32, HEADS),
        quantities=["delta_r", "kt", "z", "m2"],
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
    )


def _make_inputs() -> tuple[Tensor, Tensor, Tensor]:
    X_events = torch.randn(B, N_EVENTS)
    X_jets = torch.randn(B, N_OBJECTS, N_FEATURES)
    X_jets[:, :, 0] = X_jets[:, :, 0].abs() + 0.1  # pt > 0
    X_jets[:, :, 3] = X_jets[:, :, 3].abs() + 1.0  # energy > 0
    valid_jets = torch.ones(B, N_OBJECTS, dtype=torch.bool)
    return X_events, X_jets, valid_jets


# =====================================================================
# CANDY.__init__ block creation
# =====================================================================


class TestCANDYInit:
    def test_rank3_only(self) -> None:
        """rank3_blocks created when rank3 enabled."""
        torch.manual_seed(42)
        cfg = Rank3Config(enabled=True, num_blocks=1, scoring="esp", triplet_bias=False, score_clamp=15.0)
        model = _build_candy(rank3_config=cfg)
        assert hasattr(model, "rank3_blocks")
        assert len(model.rank3_blocks) == 1


# =====================================================================
# Forward smoke test
# =====================================================================


class TestCANDYForward:
    def test_output_shape_rank3(self) -> None:
        """CANDY forward with rank3 → (B, 1)."""
        torch.manual_seed(42)
        cfg = Rank3Config(enabled=True, num_blocks=1, scoring="esp", triplet_bias=False, score_clamp=15.0)
        model = _build_candy(rank3_config=cfg)
        model.eval()
        X_events, X_jets, valid_jets = _make_inputs()
        out = model(X_events, [X_jets], valid=[valid_jets])
        assert out.shape == (B, 1)
        assert not torch.isnan(out).any()

    def test_output_shape_no_higher_order(self) -> None:
        """CANDY with no higher-order blocks = base ParticleTransformer."""
        torch.manual_seed(42)
        model = _build_candy()
        model.eval()
        X_events, X_jets, valid_jets = _make_inputs()
        out = model(X_events, [X_jets], valid=[valid_jets])
        assert out.shape == (B, 1)
        assert not torch.isnan(out).any()


# =====================================================================
# _run_rank3
# =====================================================================


class TestRunMethods:
    def test_run_rank3_returns_encoder_output(self) -> None:
        """_run_rank3 returns EncoderOutput with updated x_jagged."""
        torch.manual_seed(42)
        cfg = Rank3Config(enabled=True, num_blocks=1, scoring="esp", triplet_bias=False, score_clamp=15.0)
        model = _build_candy(rank3_config=cfg)
        model.eval()
        X_events, X_jets, valid_jets = _make_inputs()
        with torch.no_grad():
            enc = model._encode(X_events, [X_jets], valid=[valid_jets])
            enc2 = model._run_rank3(enc)
        assert enc2.x_jagged.shape == enc.x_jagged.shape
        assert not torch.isnan(enc2.x_jagged).any()
        # x_jagged should be different after rank3 processing
        assert not torch.equal(enc.x_jagged, enc2.x_jagged)


# =====================================================================
# _classify_rank3
# =====================================================================


class TestClassifyMethods:
    def test_classify_rank3(self) -> None:
        """_classify_rank3 produces valid logits."""
        torch.manual_seed(42)
        cfg = Rank3Config(
            enabled=True,
            num_blocks=0,
            scoring="esp",
            triplet_bias=False,
            class_attention=True,
            score_clamp=15.0,
        )
        model = _build_candy(rank3_config=cfg)
        model.eval()
        X_events, X_jets, valid_jets = _make_inputs()
        with torch.no_grad():
            enc = model._encode(X_events, [X_jets], valid=[valid_jets])
            logits = model._classify_rank3(enc, X_events)
        assert logits.shape == (B, 1)
        assert not torch.isnan(logits).any()


# =====================================================================
# Triplet features with triplet_bias=True
# =====================================================================


class TestTripletBias:
    def test_triplet_bias_computation(self) -> None:
        """triplet calculator + embedder run when triplet_bias=True."""
        torch.manual_seed(42)
        cfg = Rank3Config(
            enabled=True,
            num_blocks=1,
            scoring="esp",
            triplet_bias=True,
            triplet_bias_quantities=("ln_m_ijk", "dalitz_1", "dalitz_2"),
            score_clamp=15.0,
        )
        model = _build_candy(rank3_config=cfg)
        model.eval()
        assert hasattr(model, "triplet_calculator")
        assert hasattr(model, "triplet_embedder")
        X_events, X_jets, valid_jets = _make_inputs()
        out = model(X_events, [X_jets], valid=[valid_jets])
        assert out.shape == (B, 1)
        assert not torch.isnan(out).any()


# =====================================================================
# _scatter_triplet_mask
# =====================================================================


class TestScatterTripletMask:
    def test_scatter_shape_and_values(self) -> None:
        """Scatter small mask into larger tensor."""
        torch.manual_seed(42)
        N_sub = 3
        N_total = 5
        mask_sub = torch.zeros(B, N_sub, N_sub, N_sub, dtype=torch.bool)
        mask_sub[:, 0, 1, 2] = True  # mark one triplet

        # Build a minimal CANDY to access the static method and set up _participating_idx
        cfg = Rank3Config(enabled=True, num_blocks=1, scoring="esp", triplet_bias=False, score_clamp=15.0)
        model = _build_candy(rank3_config=cfg)
        model._participating_idx = torch.arange(N_sub)

        full = model._scatter_triplet_mask(mask_sub, N_total)
        assert full.shape == (B, 1, N_total, N_total, N_total)
        # Non-participating positions should be True (masked)
        assert full[:, :, N_sub:, :, :].all()
        assert full[:, :, :, N_sub:, :].all()
        assert full[:, :, :, :, N_sub:].all()
        # The marked triplet in sub-space should be True in full
        assert full[0, 0, 0, 1, 2].item() is True


# =====================================================================
# _build_triplet_adjacency_mask
# =====================================================================


class TestBuildTripletAdjacencyMask:
    def test_shape(self) -> None:
        """Shape is (B, 1, N, N, N)."""
        N = 5
        invalid = torch.zeros(B, N, dtype=torch.bool)
        invalid[:, -1] = True
        mask = CANDY._build_triplet_adjacency_mask(invalid)
        assert mask.shape == (B, 1, N, N, N)

    def test_padded_positions_masked(self) -> None:
        """Padded positions appear in all triplet axes."""
        N = 5
        invalid = torch.zeros(B, N, dtype=torch.bool)
        invalid[:, 4] = True
        mask = CANDY._build_triplet_adjacency_mask(invalid)
        assert mask[:, :, 4, :, :].all()
        assert mask[:, :, :, 4, :].all()
        assert mask[:, :, :, :, 4].all()
        # Valid positions should not be masked (where all 3 indices are valid)
        assert not mask[0, 0, 0, 1, 2].item()

    def test_no_padding_no_mask(self) -> None:
        """All valid → no masking."""
        N = 4
        invalid = torch.zeros(B, N, dtype=torch.bool)
        mask = CANDY._build_triplet_adjacency_mask(invalid)
        assert not mask.any()


# =====================================================================
# Full forward with valid masks
# =====================================================================


class TestForwardValid:
    def test_all_valid(self) -> None:
        """Forward with all-valid mask."""
        torch.manual_seed(42)
        cfg = Rank3Config(enabled=True, num_blocks=1, scoring="esp", triplet_bias=False, score_clamp=15.0)
        model = _build_candy(rank3_config=cfg)
        model.eval()
        X_events, X_jets, valid_jets = _make_inputs()
        out = model(X_events, [X_jets], valid=[valid_jets])
        assert out.shape == (B, 1)
        assert not torch.isnan(out).any()

    def test_partial_valid(self) -> None:
        """Forward with some slots marked invalid."""
        torch.manual_seed(42)
        cfg = Rank3Config(enabled=True, num_blocks=1, scoring="esp", triplet_bias=False, score_clamp=15.0)
        model = _build_candy(rank3_config=cfg)
        model.eval()
        X_events, X_jets, valid_jets = _make_inputs()
        valid_jets[:, -1] = False  # last slot invalid
        out = model(X_events, [X_jets], valid=[valid_jets])
        assert out.shape == (B, 1)
        assert not torch.isnan(out).any()


# =====================================================================
# Gradient flow
# =====================================================================


class TestGradientFlow:
    def test_rank3_gradient_flow(self) -> None:
        """Gradient flows through rank3 path."""
        torch.manual_seed(42)
        cfg = Rank3Config(enabled=True, num_blocks=1, scoring="esp", triplet_bias=False, score_clamp=15.0)
        model = _build_candy(rank3_config=cfg)
        model.train()
        X_events, X_jets, valid_jets = _make_inputs()
        X_events.requires_grad_(True)
        X_jets.requires_grad_(True)
        out = model(X_events, [X_jets], valid=[valid_jets])
        out.sum().backward()

        # X_events has no gradient: no flat_model configured, so events are unused
        assert X_jets.grad is not None
        # Check rank3 block params got gradients (lambda_3 is dead when triplet_bias=False)
        for name, p in model.rank3_blocks.named_parameters():
            if p.requires_grad and "lambda_3" not in name:
                assert p.grad is not None, f"No gradient for rank3_blocks.{name}"


if __name__ == "__main__":
    pytest.main([__file__, "-x", "-v"])
