"""Unit tests for :mod:`seesawml.models.backbone`.

Verifies the Backbone(ABC) contract, that :class:`Head` lives in
:mod:`seesawml.models.tasks` (re-exported from :mod:`seesawml.models.backbone`
for back-compat), and that ParticleTransformer correctly inherits and
exposes the Backbone API.
"""

from __future__ import annotations

import pytest
import torch
from seesawml.models.attention.particle_attention.particle_transformer import ParticleTransformer
from seesawml.models.backbone import Backbone
from seesawml.models.tasks.base import Head
from seesawml.models.tasks.classification import ClassificationTask


def test_head_lives_in_tasks_base() -> None:
    """``Head`` is defined in :mod:`seesawml.models.tasks.base`."""
    assert Head.__module__ == "seesawml.models.tasks.base"


def test_head_shapes() -> None:
    head = Head(embedding_dim=16, dim_out=4, n_layers=2, hidden_dim=32, dropout=0.1)
    x = torch.randn(8, 16)
    y = head(x)
    assert y.shape == (8, 4)
    assert torch.isfinite(y).all()


def test_head_zero_layers_is_linear_only() -> None:
    head = Head(embedding_dim=8, dim_out=2, n_layers=0)
    x = torch.randn(4, 8)
    y = head(x)
    assert y.shape == (4, 2)


def test_head_negative_n_layers_raises() -> None:
    with pytest.raises(ValueError, match="n_layers must be >= 0"):
        Head(embedding_dim=8, dim_out=2, n_layers=-1)


def test_particle_transformer_inherits_backbone() -> None:
    assert issubclass(ParticleTransformer, Backbone)


def test_backbone_is_abstract() -> None:
    """Backbone has an abstract ``forward`` and cannot be instantiated directly."""
    task = ClassificationTask(n_classes=2)
    with pytest.raises(TypeError):
        # missing concrete forward
        Backbone(  # type: ignore[abstract]
            tasks=task,
            embedding_dim=16,
            composer=None,
            stream_fuser=None,
        )


def test_pool_embedding_stream_dense_and_varlen_agree() -> None:
    from seesawml.models.backbone import Backbone
    from seesawml.models.embeddings.config import DenseTokenStream, VarlenTokenStream

    torch.manual_seed(0)
    B, N, D = 3, 5, 8
    tokens = torch.randn(B, N, D)
    valid = torch.tensor(
        [[True, True, True, False, False], [True, True, True, True, True], [True, False, False, False, False]]
    )

    dense = DenseTokenStream(tokens=tokens, valid=valid, modality_ids=torch.zeros(B, N, dtype=torch.long))

    lengths = valid.sum(1)
    packed = torch.cat([tokens[b, : lengths[b]] for b in range(B)])
    cu = torch.zeros(B + 1, dtype=torch.int32)
    cu[1:] = torch.cumsum(lengths, 0)
    varlen = VarlenTokenStream(
        tokens=packed,
        cu_seqlens=cu,
        max_seqlen=int(lengths.max()),
        modality_ids=torch.zeros(packed.shape[0], dtype=torch.long),
    )

    pool_dense = Backbone._pool_embedding_stream(dense)
    pool_varlen = Backbone._pool_embedding_stream(varlen)
    assert torch.allclose(pool_dense, pool_varlen, atol=1e-6)
    # hand check row 2: mean of the single valid token
    assert torch.allclose(pool_dense[2], tokens[2, 0], atol=1e-6)
