"""Unit tests for :class:`seesawml.models.embeddings.embedders.TokenConditioning`.

Verifies the additive and FiLM source-conditioning modes plus the varlen
sample-id expansion helper.
"""

from __future__ import annotations

import pytest
import torch
from seesawml.models.embeddings.config import DenseTokenStream, VarlenTokenStream
from seesawml.models.embeddings.embedders import TokenConditioning, _varlen_sample_id


def test_varlen_sample_id_expansion() -> None:
    cu = torch.tensor([0, 2, 5, 6], dtype=torch.int32)
    expanded = _varlen_sample_id(cu, n_tokens=6)
    assert expanded.tolist() == [0, 0, 1, 1, 1, 2]


def test_additive_changes_with_source() -> None:
    torch.manual_seed(0)
    cond = TokenConditioning(dim=8, n_modalities=4, n_sources=3, mode="additive")

    B, N = 4, 5
    base = torch.randn(B, N, 8)
    mids = torch.zeros(B, N, dtype=torch.long)

    s0 = DenseTokenStream(
        tokens=base.clone(),
        valid=torch.ones(B, N, dtype=torch.bool),
        modality_ids=mids,
        source_ids=torch.zeros(B, dtype=torch.long),
    )
    s1 = DenseTokenStream(
        tokens=base.clone(),
        valid=torch.ones(B, N, dtype=torch.bool),
        modality_ids=mids,
        source_ids=torch.full((B,), 2, dtype=torch.long),
    )
    out0 = cond(s0).tokens
    out1 = cond(s1).tokens
    assert not torch.allclose(out0, out1)


def test_film_init_is_identity() -> None:
    """FiLM gamma=1, beta=0 ⇒ at init the source contribution is identity.

    Only the modality embedding adds to tokens — but with the same modality
    IDs, the FiLM-vs-additive difference shows up after a single training
    step that breaks symmetry.
    """
    torch.manual_seed(0)
    cond = TokenConditioning(dim=8, n_modalities=4, n_sources=3, mode="film")

    B, N = 3, 4
    base = torch.randn(B, N, 8)
    mids = torch.zeros(B, N, dtype=torch.long)

    # At init, gamma=1 / beta=0, so any two source_ids produce identical tokens.
    s0 = DenseTokenStream(
        tokens=base.clone(),
        valid=torch.ones(B, N, dtype=torch.bool),
        modality_ids=mids,
        source_ids=torch.zeros(B, dtype=torch.long),
    )
    s1 = DenseTokenStream(
        tokens=base.clone(),
        valid=torch.ones(B, N, dtype=torch.bool),
        modality_ids=mids,
        source_ids=torch.full((B,), 1, dtype=torch.long),
    )
    out0 = cond(s0).tokens
    out1 = cond(s1).tokens
    assert torch.allclose(out0, out1)


def test_invalid_mode_raises() -> None:
    with pytest.raises(ValueError, match="mode must be"):
        TokenConditioning(dim=8, n_sources=2, mode="bad")


def test_no_source_means_modality_only() -> None:
    """``n_sources=0`` ⇒ only modality is added; source_table not built."""
    cond = TokenConditioning(dim=8, n_modalities=4, n_sources=0)
    assert cond.source_table is None
    assert cond.film_gamma is None
    assert cond.film_beta is None


def test_varlen_dispatch() -> None:
    torch.manual_seed(0)
    cond = TokenConditioning(dim=8, n_modalities=4, n_sources=3, mode="additive")

    cu = torch.tensor([0, 3, 5], dtype=torch.int32)
    T = int(cu[-1].item())
    base = torch.randn(T, 8)
    mids = torch.zeros(T, dtype=torch.long)

    s0 = VarlenTokenStream(
        tokens=base.clone(),
        cu_seqlens=cu,
        max_seqlen=3,
        modality_ids=mids,
        source_ids=torch.zeros(2, dtype=torch.long),
    )
    s1 = VarlenTokenStream(
        tokens=base.clone(),
        cu_seqlens=cu,
        max_seqlen=3,
        modality_ids=mids,
        source_ids=torch.full((2,), 2, dtype=torch.long),
    )
    out0 = cond(s0).tokens
    out1 = cond(s1).tokens
    assert not torch.allclose(out0, out1)
