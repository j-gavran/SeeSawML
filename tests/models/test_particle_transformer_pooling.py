"""Pooling-mode coverage for `ParticleTransformer` (dense path).

Exercises the cross-attention pooling modes: `shared`, `per_task`, and the
`multi_query` mode that combines a small set of learned pooling queries into
one richer per-event vector decoupled from the task count.
"""

from __future__ import annotations

import pytest
import torch

from seesawml.models.attention.config import AttentionBlockConfig, AttentionEncoderConfig
from seesawml.models.attention.particle_attention.config import (
    ParticleAttentionConfig,
    ParticleFeatureSpec,
    ParticleTransformerConfig,
)
from seesawml.models.attention.particle_attention.particle_transformer import ParticleTransformer
from seesawml.models.attention.pooling import PoolingConfig
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.config import FieldSpec
from seesawml.models.embeddings.embedders import ParticleEmbedder
from seesawml.models.tasks.base import Task
from seesawml.models.tasks.classification import ClassificationTask

DIM = 32
HEADS = 2
DIM_HEAD = 16
DEPTH = 2
N_JETS = 5


def _emb() -> ParticleEmbedder:
    fields = [
        FieldSpec(name="jet_pt", kind="continuous", transform="none"),
        FieldSpec(name="jet_eta", kind="continuous", transform="none"),
        FieldSpec(name="jet_phi", kind="continuous", transform="none"),
        FieldSpec(name="jet_e", kind="continuous", transform="none"),
    ]
    return ParticleEmbedder(fields=fields, dim=DIM, modality_name="jets")


def _build_pt(pooling_config: PoolingConfig, tasks: Task | list[Task]) -> ParticleTransformer:
    composer = Composer(
        embedders={"jets": _emb()},
        dim=DIM,
        add_cls=False,  # cross pooling replaces the CLS token
        expected_max_tokens={"jets": N_JETS},
    )
    specs = [
        ParticleFeatureSpec(
            object_name="jets",
            pt="jet_pt",
            eta="jet_eta",
            phi="jet_phi",
            energy="jet_e",
            quantities=("delta_r", "kt", "z", "m2"),
        )
    ]
    particle_attn = ParticleAttentionConfig(specs=specs)
    model_config = ParticleTransformerConfig(particle_attention=particle_attn)
    block = AttentionBlockConfig(embedding_dim=DIM, heads=HEADS, dim_head=DIM_HEAD, attn_dropout=0.0, ff_dropout=0.0)
    attn_cfg = AttentionEncoderConfig(block=block, depth=DEPTH)
    model = ParticleTransformer(
        attn_config=attn_cfg,
        tasks=tasks,
        model_config=model_config,
        composer=composer,
        pooling_config=pooling_config,
        use_varlen=False,
    )
    model.eval()
    return model


def _make_batch(batch: int = 3) -> dict[str, dict[str, torch.Tensor]]:
    return {
        "jets": {
            "jet_pt": torch.rand(batch, N_JETS) * 100,
            "jet_eta": torch.randn(batch, N_JETS) * 2,
            "jet_phi": torch.rand(batch, N_JETS) * 6.28 - 3.14,
            "jet_e": torch.rand(batch, N_JETS) * 200 + 50,
            "valid": torch.ones(batch, N_JETS, dtype=torch.bool),
        }
    }


@pytest.mark.parametrize("combine", ["concat", "mean"])
def test_multi_query_forward_shape(combine: str) -> None:
    tasks: list[Task] = [
        ClassificationTask(n_classes=3, loss_name="ce", task_name="t_a"),
        ClassificationTask(n_classes=2, loss_name="bce", task_name="t_b"),
    ]
    model = _build_pt(
        PoolingConfig(kind="cross", mode="multi_query", n_queries=4, combine=combine),
        tasks,
    )

    # multi_query allocates one block of n_queries queries per task:
    # 2 tasks * 4 queries = 8 total. The combiner reduces a single block.
    assert model.query_combiner is not None
    assert model.query_combiner.n_queries == 4
    assert model.pool is not None
    assert model.pool.num_queries == 8

    B = 3
    with torch.no_grad():
        out = model(_make_batch(B))

    assert set(out.keys()) == {"t_a", "t_b"}
    assert out["t_a"].shape == (B, 3)
    assert out["t_b"].shape == (B, 1)


@pytest.mark.parametrize("combine", ["concat", "mean"])
def test_multi_query_single_task_degenerates(combine: str) -> None:
    """With one task, multi_query is one richer shared readout: num_queries == n_queries."""
    task = ClassificationTask(n_classes=3, task_name="cls")
    model = _build_pt(
        PoolingConfig(kind="cross", mode="multi_query", n_queries=4, combine=combine),
        task,
    )
    assert model.query_combiner is not None
    assert model.pool is not None and model.pool.num_queries == 4

    B = 3
    with torch.no_grad():
        out = model(_make_batch(B))
    assert out["cls"].shape == (B, 3)


def test_multi_query_per_task_isolation() -> None:
    """Each task reads only its own query block: zeroing task t_b's queries leaves t_a unchanged."""
    torch.manual_seed(0)
    tasks: list[Task] = [
        ClassificationTask(n_classes=3, loss_name="ce", task_name="t_a"),  # block 0 -> queries[0:4]
        ClassificationTask(n_classes=2, loss_name="bce", task_name="t_b"),  # block 1 -> queries[4:8]
    ]
    model = _build_pt(PoolingConfig(kind="cross", mode="multi_query", n_queries=4, combine="concat"), tasks)

    B = 3
    batch = _make_batch(B)
    with torch.no_grad():
        out0 = model(batch)
        assert model.pool is not None
        model.pool.queries[4:8] = 0.0  # wipe t_b's block only
        out1 = model(batch)

    # t_a (block 0) is untouched, t_b (block 1) changes -> confirms the task<->block mapping
    torch.testing.assert_close(out0["t_a"], out1["t_a"])
    assert not torch.allclose(out0["t_b"], out1["t_b"])


def test_shared_still_works() -> None:
    task = ClassificationTask(n_classes=3, task_name="cls")
    model = _build_pt(PoolingConfig(kind="cross", mode="shared"), task)
    assert model.query_combiner is None
    assert model.pool is not None and model.pool.num_queries == 1

    B = 3
    with torch.no_grad():
        out = model(_make_batch(B))
    assert out["cls"].shape == (B, 3)


def test_per_task_still_works() -> None:
    tasks: list[Task] = [
        ClassificationTask(n_classes=3, loss_name="ce", task_name="t_a"),
        ClassificationTask(n_classes=2, loss_name="bce", task_name="t_b"),
    ]
    model = _build_pt(PoolingConfig(kind="cross", mode="per_task"), tasks)
    assert model.query_combiner is None
    assert model.pool is not None and model.pool.num_queries == 2

    B = 3
    with torch.no_grad():
        out = model(_make_batch(B))
    assert out["t_a"].shape == (B, 3)
    assert out["t_b"].shape == (B, 1)
