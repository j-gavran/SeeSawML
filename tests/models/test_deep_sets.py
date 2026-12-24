"""Tests for the new `DeepSets` backbone (Backbone API).

Verifies:
  - Backbone-API plumbing (registered, model_config_cls, inherits Backbone).
  - End-to-end forward pass on a packed composer batch.
  - Permutation equivariance: shuffling the order of input particles inside
    each event leaves the per-event logits unchanged.
  - Pooling modes: mean / sum / max / attention.
  - Mask handling: the padding DeepSets adds inside does not reach the output of an event.
  - SetNorm option works.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise
from typing import Any

import pytest
import torch
from lightning.fabric.utilities import move_data_to_device
from omegaconf import OmegaConf
from seesawml.models.attention.config import AttentionBlockConfig, AttentionEncoderConfig, build_attention_config
from seesawml.models.attention.pooling import PoolingConfig
from seesawml.models.backbone import Backbone
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.config import FieldSpec
from seesawml.models.embeddings.embedders import (
    EventEmbedder,
    ParticleEmbedder,
    SourceConditioningConfig,
)
from seesawml.models.model_builder import compile_backbone
from seesawml.models.sets.deep_sets import DeepSets, DeepSetsBlock, DeepSetsConfig
from seesawml.models.tasks.base import HeadConfig, Task
from seesawml.models.tasks.classification import ClassificationTask
from seesawml.models.tasks.weight_regression import MeanWeightRegressionTask
from seesawml.registry import BACKBONE_REGISTRY
from seesawml.training.batch import ModalityInputs, ModelInputs

from tests.filler import FillerCollate
from tests.models.test_particle_transformer_varlen import _event_batch, _make_varlen_batch

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs require CUDA")

PARTICLE_FIELDS = {"jets": "jet", "electrons": "el", "muons": "mu"}


def _make_particle_embedder(short: str, dim: int) -> ParticleEmbedder:
    fields = [
        FieldSpec(name=f"{short}_pt", kind="continuous", transform="none"),
        FieldSpec(name=f"{short}_eta", kind="continuous", transform="none"),
        FieldSpec(name=f"{short}_phi", kind="continuous", transform="none"),
        FieldSpec(name=f"{short}_e", kind="continuous", transform="none"),
    ]
    return ParticleEmbedder(fields=fields, dim=dim, modality_name=short)


def _make_event_embedder(dim: int) -> EventEmbedder:
    fields = [FieldSpec(name="njets", kind="continuous", transform="none")]
    return EventEmbedder(fields=fields, dim=dim, n_tokens=1, modality_name="events")


def _make_composer(dim: int, with_event: bool = False) -> Composer:
    embedders: dict[str, torch.nn.Module] = {
        name: _make_particle_embedder(short, dim) for name, short in PARTICLE_FIELDS.items()
    }
    if with_event:
        embedders["events"] = _make_event_embedder(dim)

    return Composer(
        embedders=embedders,
        dim=dim,
        add_cls=False,
        n_registers=0,
    )


def _attn_config(
    dim: int = 16,
    depth: int = 2,
    norm_type: str = "LayerNorm",
    ff_block_variant: str = "SwiGLU",
) -> AttentionEncoderConfig:
    block = AttentionBlockConfig(
        embedding_dim=dim,
        heads=2,
        dim_head=8,
        attn_dropout=0.0,
        ff_hidden_mult=2,
        ff_dropout=0.0,
        ff_block_variant=ff_block_variant,
        norm_type=norm_type,
        qk_norm_type=None,
        sdp_backend=None,
    )
    return AttentionEncoderConfig(block=block, depth=depth)


def _make_model(
    *,
    dim: int = 16,
    depth: int = 2,
    set_pooling: str = "mean",
    norm_type: str = "LayerNorm",
    use_residual: bool = True,
    n_classes: int = 3,
    pooling_mode: str = "shared",
) -> DeepSets:
    composer = _make_composer(dim)
    attn = _attn_config(dim=dim, depth=depth, norm_type=norm_type)
    task = ClassificationTask(n_classes=n_classes, loss_name="ce")
    model_config = DeepSetsConfig(
        embedding_dim=dim,
        encoder_layers=depth,
        norm_type=norm_type,
        set_pooling=set_pooling,
        use_residual=use_residual,
    )
    pooling_config = PoolingConfig(
        kind="cross" if pooling_mode == "per_task" else "class",
        mode=pooling_mode,
    )

    model = DeepSets(
        attn_config=attn,
        tasks=task,
        model_config=model_config,
        composer=composer,
        stream_fuser=None,
        source_conditioning_config=SourceConditioningConfig(n_sources=0, mode="additive"),
        moe_config=None,
        pooling_config=pooling_config,
    )
    model.eval()
    return model


# -----------------------------------------------------------------------------
# Backbone-API plumbing
# -----------------------------------------------------------------------------


def test_deep_sets_inherits_backbone() -> None:
    assert issubclass(DeepSets, Backbone)


def test_deep_sets_registered() -> None:
    assert "DeepSets" in BACKBONE_REGISTRY
    assert BACKBONE_REGISTRY["DeepSets"] is DeepSets


def test_deep_sets_config_class_set() -> None:
    assert DeepSets.model_config_cls is DeepSetsConfig


def test_deep_sets_config_from_yaml_default() -> None:
    cfg = DeepSetsConfig.from_yaml({"embedding_dim": 32}, {}, _attn_config())
    assert cfg.embedding_dim == 32
    assert cfg.set_pooling == "mean"
    assert cfg.use_residual is True


def test_deep_sets_config_from_yaml_requires_embedding_dim() -> None:
    with pytest.raises(ValueError, match="embedding_dim"):
        DeepSetsConfig.from_yaml({}, {}, _attn_config())


def test_deep_sets_config_from_yaml_invalid_pool_raises() -> None:
    with pytest.raises(ValueError, match="set_pooling"):
        DeepSetsConfig.from_yaml({"embedding_dim": 32, "set_pooling": "weighted_avg"}, {}, _attn_config())


def test_deep_sets_block_residual_passthrough_at_init() -> None:
    """layer_scale_init=0 + residual on -> block is identity at init."""
    block = DeepSetsBlock(
        dim=8,
        hidden_mult=2,
        ff_block_variant="SwiGLU",
        ff_dropout=0.0,
        norm_type="LayerNorm",
        use_residual=True,
        layer_scale_init=0.0,
    )
    block.eval()
    x = torch.randn(2, 4, 8)
    y = block(x)
    torch.testing.assert_close(y, x)


# -----------------------------------------------------------------------------
# Forward pass
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("set_pooling", ["mean", "sum", "max", "attention"])
def test_forward_shape(set_pooling: str) -> None:
    model = _make_model(set_pooling=set_pooling, n_classes=3)
    B = 4
    batch = _make_varlen_batch([3, 5, 1, 2], [1, 0, 2, 1], [0, 1, 1, 2])

    with torch.no_grad():
        logits = model(batch)

    assert isinstance(logits, dict)
    assert "classification" in logits
    assert logits["classification"].shape == (B, 3)
    assert torch.isfinite(logits["classification"]).all()


def test_embedding_residual_task_forward() -> None:
    """A head declaring `embedding_residual` gets the pool DeepSets stashes pre-encoder."""
    composer = _make_composer(dim=16)
    tasks: list[Task] = [
        ClassificationTask(n_classes=3, loss_name="ce"),
        MeanWeightRegressionTask(
            n_classes=3,
            standardize_by_z=False,
            task_name="weight_reg",
            head_config=HeadConfig(embedding_residual=True),
        ),
    ]
    model = DeepSets(
        attn_config=_attn_config(dim=16),
        tasks=tasks,
        model_config=DeepSetsConfig(embedding_dim=16),
        composer=composer,
        stream_fuser=None,
        source_conditioning_config=SourceConditioningConfig(n_sources=0),
        moe_config=None,
        pooling_config=PoolingConfig(kind="class", mode="shared"),
    )
    model.eval()

    batch = _make_varlen_batch([3, 5, 1, 2], [1, 0, 2, 1], [0, 1, 1, 2])

    with torch.no_grad():
        out = model(batch)

    assert model._current_embedding_pool is not None
    assert model._current_embedding_pool.shape == (4, 16)
    assert out["weight_reg"].shape[0] == 4
    assert torch.isfinite(out["weight_reg"]).all()


def test_attention_pool_per_task_forward_shape() -> None:
    """`pooling.mode='per_task'` with `set_pooling='attention'` allocates one query per task."""
    composer = _make_composer(dim=16)
    attn = _attn_config(dim=16)
    tasks: list[Task] = [
        ClassificationTask(n_classes=3, loss_name="ce", task_name="t_a"),
        ClassificationTask(n_classes=2, loss_name="bce", task_name="t_b"),
    ]
    model = DeepSets(
        attn_config=attn,
        tasks=tasks,
        model_config=DeepSetsConfig(embedding_dim=16, set_pooling="attention"),
        composer=composer,
        stream_fuser=None,
        source_conditioning_config=SourceConditioningConfig(n_sources=0),
        moe_config=None,
        pooling_config=PoolingConfig(kind="cross", mode="per_task"),
    )
    model.eval()

    B = 3
    batch = _make_varlen_batch([2, 1, 3], [1, 0, 1], [0, 1, 1])

    with torch.no_grad():
        out = model(batch)

    assert set(out.keys()) == {"t_a", "t_b"}
    assert out["t_a"].shape == (B, 3)
    assert out["t_b"].shape == (B, 1)


def test_the_attention_pool_trains_its_talking_heads() -> None:
    """`backbone.attention.talking_heads` reaches the pool, and both of its layers get a gradient."""
    attention = {"embedding_dim": 16, "heads": 2, "dim_head": 8, "talking_heads": True}
    model = DeepSets(
        attn_config=build_attention_config(OmegaConf.create({"attention": attention}), depth=1),
        tasks=ClassificationTask(n_classes=3, loss_name="ce"),
        model_config=DeepSetsConfig(embedding_dim=16, set_pooling="attention"),
        composer=_make_composer(dim=16),
    )
    batch = _make_varlen_batch([2, 1, 0], [1, 0, 0], [0, 1, 0])

    # logsumexp, as the attention weights of a sum over the classes would cancel
    model(batch)["classification"].logsumexp(dim=-1).sum().backward()

    grads = [parameter.grad for name, parameter in model.named_parameters() if "talking" in name]
    assert len(grads) == 2
    for grad in grads:
        assert grad is not None
        assert torch.isfinite(grad).all()
        assert grad.abs().max() > 0.0


@pytest.mark.parametrize("combine", ["concat", "mean"])
def test_attention_pool_multi_query_forward_shape(combine: str) -> None:
    """`pooling.mode='multi_query'` combines n_queries views into one vector, decoupled from task count."""
    composer = _make_composer(dim=16)
    attn = _attn_config(dim=16)
    tasks: list[Task] = [
        ClassificationTask(n_classes=3, loss_name="ce", task_name="t_a"),
        ClassificationTask(n_classes=2, loss_name="bce", task_name="t_b"),
    ]
    model = DeepSets(
        attn_config=attn,
        tasks=tasks,
        model_config=DeepSetsConfig(embedding_dim=16, set_pooling="attention"),
        composer=composer,
        stream_fuser=None,
        source_conditioning_config=SourceConditioningConfig(n_sources=0),
        moe_config=None,
        pooling_config=PoolingConfig(kind="cross", mode="multi_query", n_queries=4, combine=combine),
    )
    model.eval()

    # multi_query allocates one block of n_queries queries per task:
    # 2 tasks * 4 queries = 8 total. The combiner reduces a single block.
    assert model.query_combiner is not None
    assert model.query_combiner.n_queries == 4
    assert model.pool is not None
    assert model.pool.num_queries == 8

    B = 3
    batch = _make_varlen_batch([2, 1, 3], [1, 0, 1], [0, 1, 1])

    with torch.no_grad():
        out = model(batch)

    assert set(out.keys()) == {"t_a", "t_b"}
    assert out["t_a"].shape == (B, 3)
    assert out["t_b"].shape == (B, 1)


# -----------------------------------------------------------------------------
# Permutation equivariance + masking
# -----------------------------------------------------------------------------


def _shuffle_objects(batch: ModelInputs, seed: int = 0) -> ModelInputs:
    """Permute the objects of each event within every modality of a `_make_varlen_batch` batch."""
    generator = torch.Generator().manual_seed(seed)
    shuffled = dict(batch.modalities)
    for name in PARTICLE_FIELDS:
        modality = batch.modalities[name]
        assert modality.cu_seqlens is not None
        order: list[torch.Tensor] = []
        for start, stop in pairwise(modality.cu_seqlens.tolist()):
            order.append(start + torch.randperm(stop - start, generator=generator))

        perm = torch.cat(order)
        columns = {key: column[perm] for key, column in modality.columns.items()}
        shuffled[name] = ModalityInputs(columns, modality.cu_seqlens)

    return replace(batch, modalities=shuffled)


@pytest.mark.parametrize("set_pooling", ["mean", "sum", "max"])
def test_permutation_invariance(set_pooling: str) -> None:
    """Shuffling per-event token order leaves logits unchanged (set property)."""
    model = _make_model(set_pooling=set_pooling, n_classes=3)
    batch = _make_varlen_batch([4, 2, 3], [1, 2, 0], [0, 1, 2])

    with torch.no_grad():
        out_original = model(batch)["classification"]
        out_shuffled = model(_shuffle_objects(batch))["classification"]

    torch.testing.assert_close(out_original, out_shuffled, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("set_pooling", "norm_type"), [("mean", "LayerNorm"), ("sum", "LayerNorm"), ("max", "SetNorm")]
)
def test_a_batch_gives_each_event_the_logits_it_gets_alone(set_pooling: str, norm_type: str) -> None:
    """The padding to the longest event of the batch, which DeepSets adds inside, does not reach the logits."""
    torch.manual_seed(0)
    model = _make_model(set_pooling=set_pooling, norm_type=norm_type, n_classes=3)
    batch = _make_varlen_batch([4, 1, 0], [2, 1, 0], [1, 0, 0])

    with torch.no_grad():
        logits = model(batch)["classification"]
        for b in range(3):
            alone = model(_event_batch(batch, b))["classification"]
            # an untrained model gives logits that differ by only 1e-4 between the events
            torch.testing.assert_close(alone, logits[b : b + 1], atol=1e-7, rtol=0.0)


# -----------------------------------------------------------------------------
# Norm options + grad flow
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("norm_type", ["LayerNorm", "RMSNorm", "SetNorm"])
def test_forward_with_norm_types(norm_type: str) -> None:
    model = _make_model(norm_type=norm_type, set_pooling="max", n_classes=3)
    batch = _make_varlen_batch([4, 2, 3], [1, 2, 0], [0, 1, 2])

    with torch.no_grad():
        logits = model(batch)["classification"]

    assert logits.shape == (3, 3)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("set_pooling", ["mean", "sum"])
def test_setnorm_refuses_a_mean_or_sum_pool(set_pooling: str) -> None:
    """The last norm subtracts the mean of each event, so these pools would give every event the same vector."""
    with pytest.raises(ValueError, match="SetNorm"):
        _make_model(norm_type="SetNorm", set_pooling=set_pooling)


def test_setnorm_permutation_invariance() -> None:
    """SetNorm uses set-statistics - the model must still be permutation invariant."""
    model = _make_model(norm_type="SetNorm", set_pooling="max", n_classes=3)
    batch = _make_varlen_batch([4, 2, 3], [1, 2, 0], [0, 1, 2])

    with torch.no_grad():
        out_original = model(batch)["classification"]
        out_shuffled = model(_shuffle_objects(batch))["classification"]

    torch.testing.assert_close(out_original, out_shuffled, atol=1e-5, rtol=1e-5)


def test_grad_flows_through_model() -> None:
    """A backward pass through the loss touches every parameter that participates."""
    model = _make_model(set_pooling="mean", n_classes=3)
    model.train()

    batch = _make_varlen_batch([3, 2], [1, 0], [0, 1])
    target = torch.tensor([0, 2], dtype=torch.long)

    logits = model(batch)["classification"]
    loss = torch.nn.functional.cross_entropy(logits, target)
    loss.backward()

    # at least one phi-block parameter received a gradient
    any_grad = any((p.grad is not None and p.grad.abs().sum() > 0) for p in model.phi.parameters())
    assert any_grad, "no gradient reached the phi encoder"


@pytest.mark.usefixtures("compiler_settings")
def test_compile_options_of_a_packed_model_without_attention(monkeypatch: pytest.MonkeyPatch) -> None:
    """No attention kernel turns `fullgraph` off. The packed length changes with the batch, which needs `dynamic`."""
    model = _make_model(n_classes=3)

    # record the kwargs instead of compiling
    compile_kwargs: dict[str, Any] = {}
    monkeypatch.setattr(model, "compile", lambda **kwargs: compile_kwargs.update(kwargs))

    compile_backbone(model, {"fullgraph": True, "dynamic": False}, recompile_limit=8)

    assert compile_kwargs == {"fullgraph": True, "dynamic": True}


@pytest.mark.parametrize("set_pooling", ["mean", "max"])
def test_the_model_holds_in_one_graph(set_pooling: str) -> None:
    """Compiled with `fullgraph`, it gives the eager logits on packed batches, one of them without jets."""
    model = _make_model(set_pooling=set_pooling, n_classes=3).eval()
    compiled = torch.compile(model, fullgraph=True, dynamic=True, backend="eager")

    with torch.no_grad():
        for jets in ([3, 5, 1, 2], [0, 0]):
            n = len(jets)
            batch = _make_varlen_batch(jets, [1] * n, [0] * n)
            torch.testing.assert_close(compiled(batch)["classification"], model(batch)["classification"])


@pytest.mark.usefixtures("compiler_settings")
@pytest.mark.parametrize("compiled", [False, pytest.param(True, marks=requires_cuda)], ids=["eager", "cuda-graphs"])
@pytest.mark.parametrize("set_pooling", ["mean", "sum", "max", "attention"])
def test_filler_changes_no_step(set_pooling: str, compiled: bool) -> None:
    """Batches with filler give the logits and the gradients of the batches without it."""
    device = "cuda" if compiled else "cpu"
    exact, filled = (_make_model(set_pooling=set_pooling).to(device).train() for _ in range(2))
    filled.load_state_dict(exact.state_dict())
    if compiled:
        # a model that cannot be recorded would run without CUDA graphs, only slower
        torch._inductor.config.triton.cudagraph_or_error = True
        torch._dynamo.reset()
        compile_backbone(filled, {"fullgraph": True, "dynamic": True, "mode": "reduce-overhead"}, recompile_limit=8)

    add_filler = FillerCollate()
    lengths = [
        ([3, 1, 4, 2], [1, 2, 0, 1], [0, 1, 2, 2]),
        ([2, 1, 0, 6], [0, 1, 2, 2], [1, 0, 0, 0]),  # the largest event last, which the filler follows
        ([1, 2, 2, 1], [0, 0, 1, 1], [0, 0, 0, 1]),
        ([2, 5, 1, 0], [0, 1, 2, 0], [1, 0, 0, 0]),  # no object in the last event
        ([2], [0], [1]),
    ]
    for seed, lens in enumerate(lengths):
        batch = move_data_to_device(_make_varlen_batch(*lens, seed=seed), device)
        logits = []
        for model, inputs in ((exact, batch), (filled, add_filler(batch))):
            model.zero_grad()
            logits.append(model(inputs)["classification"])
            logits[-1].square().sum().backward()

        torch.testing.assert_close(logits[1], logits[0], atol=1e-5, rtol=1e-5)
        for (name, p), q in zip(exact.named_parameters(), filled.parameters(), strict=True):
            assert (p.grad is None) == (q.grad is None), name
            if p.grad is not None:
                torch.testing.assert_close(q.grad, p.grad, atol=5e-5, rtol=1e-4)
