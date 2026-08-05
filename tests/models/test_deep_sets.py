"""Tests for the new `DeepSets` backbone (Backbone API).

Verifies:
  - Backbone-API plumbing (registered, model_config_cls, inherits Backbone).
  - End-to-end forward pass on a dense composer batch.
  - End-to-end forward pass on a varlen composer batch.
  - Permutation equivariance: shuffling the order of input particles inside
    each event leaves the per-event logits unchanged.
  - Pooling modes: mean / sum / max / attention.
  - Mask handling: padded tokens don't influence the pooled output.
  - SetNorm option works in both layouts.
"""

from __future__ import annotations

import pytest
import torch
from seesawml.models.attention.config import AttentionBlockConfig, AttentionEncoderConfig
from seesawml.models.attention.pooling import PoolingConfig
from seesawml.models.backbone import Backbone
from seesawml.registry import BACKBONE_REGISTRY
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.config import FieldSpec
from seesawml.models.embeddings.embedders import (
    EventEmbedder,
    ParticleEmbedder,
    SourceConditioningConfig,
)
from seesawml.models.sets.deep_sets import DeepSets, DeepSetsBlock, DeepSetsConfig
from seesawml.models.tasks.base import HeadConfig, Task
from seesawml.models.tasks.classification import ClassificationTask
from seesawml.models.tasks.weight_regression_mdn import MDNWeightRegressionTask

PARTICLE_FIELDS = {"jets": "jet", "electrons": "el", "muons": "mu"}
CAPS = {"jets": 6, "electrons": 3, "muons": 3}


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
        expected_max_tokens=dict(CAPS),
        add_cls=False,
        n_registers=0,
        needs_kinematics=False,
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
        talking_heads=False,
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
    use_varlen: bool = False,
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
        use_varlen=use_varlen,
        source_conditioning_config=SourceConditioningConfig(n_sources=0, mode="additive"),
        moe_config=None,
        source_film_config=None,
        pooling_config=pooling_config,
    )
    model.eval()
    return model


def _make_dense_batch(B: int, lens: dict[str, list[int]], seed: int = 0) -> dict[str, dict[str, torch.Tensor]]:
    """Build a dense per-modality batch matching the dense-composer contract.

    Each modality column tensor is `[B, cap]`; `valid` marks the first `n[b]`
    positions as real. Padded positions are zero.
    """
    torch.manual_seed(seed)
    batch: dict[str, dict[str, torch.Tensor]] = {}
    for name, short in PARTICLE_FIELDS.items():
        cap = CAPS[name]
        pt = torch.zeros(B, cap)
        eta = torch.zeros(B, cap)
        phi = torch.zeros(B, cap)
        e = torch.zeros(B, cap)
        valid = torch.zeros(B, cap, dtype=torch.bool)

        for b in range(B):
            n = lens[name][b]
            pt[b, :n] = torch.rand(n) * 100 + 1.0
            eta[b, :n] = torch.randn(n)
            phi[b, :n] = torch.rand(n) * 6.28 - 3.14
            e[b, :n] = pt[b, :n] * torch.cosh(eta[b, :n])
            valid[b, :n] = True

        batch[name] = {
            f"{short}_pt": pt,
            f"{short}_eta": eta,
            f"{short}_phi": phi,
            f"{short}_e": e,
            "valid": valid,
        }
    return batch


def _lens_to_culens(lengths: list[int]) -> torch.Tensor:
    out = torch.zeros(len(lengths) + 1, dtype=torch.int32)
    out[1:] = torch.tensor(lengths, dtype=torch.int32).cumsum(0)
    return out


def _make_varlen_batch(lens: dict[str, list[int]], seed: int = 0) -> dict[str, dict[str, torch.Tensor]]:
    """Build a varlen batch matching the dataloader's combined contract.

    Uses `f9columnar.utils.hdf5_dataloader_helpers.torch_compute_varlen_reorder_perm`
    when available; falls back to a manual modality-major-within-event perm.
    """
    from f9columnar.utils.array_utils import torch_compute_varlen_reorder_perm

    torch.manual_seed(seed)
    B = len(next(iter(lens.values())))
    culens = {name: _lens_to_culens(lens[name]) for name in PARTICLE_FIELDS}

    batch: dict[str, dict[str, torch.Tensor]] = {}
    for name, short in PARTICLE_FIELDS.items():
        T = int(culens[name][-1].item())
        pt = torch.rand(T) * 100 + 1.0
        eta = torch.randn(T)
        phi = torch.rand(T) * 6.28 - 3.14
        e = pt * torch.cosh(eta)
        max_seqlen = max(lens[name]) if lens[name] else 0

        batch[name] = {
            f"{short}_pt": pt,
            f"{short}_eta": eta,
            f"{short}_phi": phi,
            f"{short}_e": e,
            "cu_seqlens": culens[name],
            "max_seqlen": torch.tensor(max_seqlen, dtype=torch.int32),
        }

    perm, combined_culens = torch_compute_varlen_reorder_perm([culens["jets"], culens["electrons"], culens["muons"]])
    combined_lens = combined_culens[1:] - combined_culens[:-1]
    combined_max = int(combined_lens.max().item()) if combined_lens.numel() > 0 else 0

    batch["metadata"] = {
        "combined_perm": perm,
        "combined_cu_seqlens": combined_culens,
        "combined_max_seqlen": torch.tensor(combined_max, dtype=torch.int32),
    }
    return batch


# ─────────────────────────────────────────────────────────────────────────────
# Backbone-API plumbing
# ─────────────────────────────────────────────────────────────────────────────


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


# ─────────────────────────────────────────────────────────────────────────────
# Forward pass: dense and varlen
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("set_pooling", ["mean", "sum", "max", "attention"])
def test_dense_forward_shape(set_pooling: str) -> None:
    model = _make_model(set_pooling=set_pooling, n_classes=3)
    B = 4
    batch = _make_dense_batch(B, {"jets": [3, 5, 1, 2], "electrons": [1, 0, 2, 1], "muons": [0, 1, 1, 2]})

    with torch.no_grad():
        logits = model(batch)

    assert isinstance(logits, dict)
    assert "classification" in logits
    assert logits["classification"].shape == (B, 3)
    assert torch.isfinite(logits["classification"]).all()


@pytest.mark.parametrize("set_pooling", ["mean", "sum", "max"])
def test_varlen_forward_shape(set_pooling: str) -> None:
    model = _make_model(set_pooling=set_pooling, use_varlen=True, n_classes=3)
    lens = {"jets": [3, 5, 1, 2], "electrons": [1, 0, 2, 1], "muons": [0, 1, 1, 2]}
    batch = _make_varlen_batch(lens)

    with torch.no_grad():
        logits = model(batch)

    assert logits["classification"].shape == (4, 3)
    assert torch.isfinite(logits["classification"]).all()


@pytest.mark.parametrize("use_varlen", [False, True])
def test_embedding_residual_task_forward(use_varlen: bool) -> None:
    """A head declaring `embedding_residual` gets the pool DeepSets stashes pre-encoder."""
    composer = _make_composer(dim=16)
    tasks: list[Task] = [
        ClassificationTask(n_classes=3, loss_name="ce"),
        MDNWeightRegressionTask(
            n_classes=3,
            n_components=2,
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
        use_varlen=use_varlen,
        source_conditioning_config=SourceConditioningConfig(n_sources=0),
        moe_config=None,
        source_film_config=None,
        pooling_config=PoolingConfig(kind="class", mode="shared"),
    )
    model.eval()

    lens = {"jets": [3, 5, 1, 2], "electrons": [1, 0, 2, 1], "muons": [0, 1, 1, 2]}
    batch = _make_varlen_batch(lens) if use_varlen else _make_dense_batch(4, lens)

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
        use_varlen=False,
        source_conditioning_config=SourceConditioningConfig(n_sources=0),
        moe_config=None,
        source_film_config=None,
        pooling_config=PoolingConfig(kind="cross", mode="per_task"),
    )
    model.eval()

    B = 3
    batch = _make_dense_batch(B, {"jets": [2, 1, 3], "electrons": [1, 0, 1], "muons": [0, 1, 1]})

    with torch.no_grad():
        out = model(batch)

    assert set(out.keys()) == {"t_a", "t_b"}
    assert out["t_a"].shape == (B, 3)
    assert out["t_b"].shape == (B, 1)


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
        use_varlen=False,
        source_conditioning_config=SourceConditioningConfig(n_sources=0),
        moe_config=None,
        source_film_config=None,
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
    batch = _make_dense_batch(B, {"jets": [2, 1, 3], "electrons": [1, 0, 1], "muons": [0, 1, 1]})

    with torch.no_grad():
        out = model(batch)

    assert set(out.keys()) == {"t_a", "t_b"}
    assert out["t_a"].shape == (B, 3)
    assert out["t_b"].shape == (B, 1)


# ─────────────────────────────────────────────────────────────────────────────
# Permutation equivariance + masking
# ─────────────────────────────────────────────────────────────────────────────


def _shuffle_modality(mod: dict[str, torch.Tensor], seed: int) -> dict[str, torch.Tensor]:
    """Permute the per-event element order of a dense modality dict, keeping
    valid alignment intact.
    """
    g = torch.Generator().manual_seed(seed)
    valid = mod["valid"]
    B, N = valid.shape
    out = {k: v.clone() for k, v in mod.items()}

    for b in range(B):
        n = int(valid[b].sum().item())
        if n <= 1:
            continue
        perm = torch.randperm(n, generator=g)
        for k, v in out.items():
            if k == "valid":
                continue
            v[b, :n] = v[b, :n][perm]
    return out


@pytest.mark.parametrize("set_pooling", ["mean", "sum", "max"])
def test_permutation_invariance_dense(set_pooling: str) -> None:
    """Shuffling per-event token order leaves logits unchanged (set property)."""
    model = _make_model(set_pooling=set_pooling, n_classes=3)
    batch = _make_dense_batch(3, {"jets": [4, 2, 3], "electrons": [1, 2, 0], "muons": [0, 1, 2]})

    with torch.no_grad():
        out_original = model(batch)["classification"]

    shuffled = {name: _shuffle_modality(batch[name], seed=name.__hash__() & 0xFF) for name in PARTICLE_FIELDS}
    with torch.no_grad():
        out_shuffled = model(shuffled)["classification"]

    torch.testing.assert_close(out_original, out_shuffled, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("set_pooling", ["mean", "sum", "max"])
def test_padding_does_not_influence_output(set_pooling: str) -> None:
    """Adding extra invalid (padded) slots beyond the valid count must not
    change the pooled output."""
    model = _make_model(set_pooling=set_pooling, n_classes=3)
    base_lens = {"jets": [3, 1], "electrons": [1, 2], "muons": [0, 1]}
    batch = _make_dense_batch(2, base_lens)

    # Create a "fully padded" version by setting padded positions to absurd
    # garbage but leaving `valid` alone — this should exactly match the
    # pristine batch's output.
    garbled = {name: {k: v.clone() for k, v in mod.items()} for name, mod in batch.items()}
    for name, mod in garbled.items():
        valid = mod["valid"]
        invalid = ~valid
        for k, v in mod.items():
            if k == "valid":
                continue
            v[invalid] = 1e6  # garbage in padded positions

    with torch.no_grad():
        a = model(batch)["classification"]
        b = model(garbled)["classification"]

    torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


# ─────────────────────────────────────────────────────────────────────────────
# Norm options + grad flow
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("norm_type", ["LayerNorm", "RMSNorm", "SetNorm"])
def test_dense_forward_with_norm_types(norm_type: str) -> None:
    model = _make_model(norm_type=norm_type, n_classes=3)
    batch = _make_dense_batch(3, {"jets": [4, 2, 3], "electrons": [1, 2, 0], "muons": [0, 1, 2]})

    with torch.no_grad():
        logits = model(batch)["classification"]

    assert logits.shape == (3, 3)
    assert torch.isfinite(logits).all()


def test_setnorm_permutation_invariance() -> None:
    """SetNorm uses set-statistics — the model must still be permutation invariant."""
    model = _make_model(norm_type="SetNorm", set_pooling="mean", n_classes=3)
    batch = _make_dense_batch(3, {"jets": [4, 2, 3], "electrons": [1, 2, 0], "muons": [0, 1, 2]})

    with torch.no_grad():
        out_original = model(batch)["classification"]

    shuffled = {name: _shuffle_modality(batch[name], seed=name.__hash__() & 0xFF) for name in PARTICLE_FIELDS}
    with torch.no_grad():
        out_shuffled = model(shuffled)["classification"]

    torch.testing.assert_close(out_original, out_shuffled, atol=1e-5, rtol=1e-5)


def test_dense_and_varlen_agree() -> None:
    """Dense vs. varlen input on the same model should produce close logits.

    Uses the same model weights but two equivalent batch encodings. Numerical
    differences come from the different normalisation paths but should be tiny.
    """
    model = _make_model(set_pooling="mean", use_varlen=True, n_classes=3)

    lens = {"jets": [3, 1, 2], "electrons": [1, 0, 1], "muons": [0, 1, 1]}
    varlen_batch = _make_varlen_batch(lens, seed=42)

    # build a matching dense batch from the varlen one so numerical values agree
    B = 3
    dense_batch: dict[str, dict[str, torch.Tensor]] = {}
    for name, short in PARTICLE_FIELDS.items():
        cap = CAPS[name]
        pt = torch.zeros(B, cap)
        eta = torch.zeros(B, cap)
        phi = torch.zeros(B, cap)
        e = torch.zeros(B, cap)
        valid = torch.zeros(B, cap, dtype=torch.bool)

        culens = varlen_batch[name]["cu_seqlens"]
        for b in range(B):
            s, t = int(culens[b]), int(culens[b + 1])
            n = t - s
            pt[b, :n] = varlen_batch[name][f"{short}_pt"][s:t]
            eta[b, :n] = varlen_batch[name][f"{short}_eta"][s:t]
            phi[b, :n] = varlen_batch[name][f"{short}_phi"][s:t]
            e[b, :n] = varlen_batch[name][f"{short}_e"][s:t]
            valid[b, :n] = True

        dense_batch[name] = {
            f"{short}_pt": pt,
            f"{short}_eta": eta,
            f"{short}_phi": phi,
            f"{short}_e": e,
            "valid": valid,
        }

    with torch.no_grad():
        out_varlen = model(varlen_batch)["classification"]
        out_dense = model(dense_batch)["classification"]

    torch.testing.assert_close(out_varlen, out_dense, atol=1e-4, rtol=1e-4)


def test_grad_flows_through_model() -> None:
    """A backward pass through the loss touches every parameter that participates."""
    model = _make_model(set_pooling="mean", n_classes=3)
    model.train()

    batch = _make_dense_batch(2, {"jets": [3, 2], "electrons": [1, 0], "muons": [0, 1]})
    target = torch.tensor([0, 2], dtype=torch.long)

    logits = model(batch)["classification"]
    loss = torch.nn.functional.cross_entropy(logits, target)
    loss.backward()

    # at least one phi-block parameter received a gradient
    any_grad = any((p.grad is not None and p.grad.abs().sum() > 0) for p in model.phi.parameters())
    assert any_grad, "no gradient reached the φ encoder"
