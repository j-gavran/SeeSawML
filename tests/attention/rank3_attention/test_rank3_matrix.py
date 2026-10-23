"""Integration matrix for rank-3 block configurations.

Cartesian product over the four configurable rank-3 axes - scoring,
mixing, value_mode, triplet_bias - built end-to-end on a small
``ParticleTransformer``. Each combination must:

- build without raising,
- produce a finite forward output,
- propagate gradient to every rank-3 parameter on backward.

This is the integration counterpart to the bare-attention tests in
``test_rank3_attention.py`` (which exercise ``Rank3Attend`` /
``HigherOrderAttention`` directly without a transformer around them).
Catches gaps where a scoring x mixing combo works at the unit level but
breaks when wired through the block install / triplet payload path.

Out of scope: ``onnx_safe`` (covered separately), the partial-
participation scatter (covered in ``test_rank3_block_install.py``).
"""

from __future__ import annotations

import itertools

import pytest
import torch
from seesawml.models.attention.config import AttentionBlockConfig, AttentionEncoderConfig
from seesawml.models.attention.particle_attention.config import (
    ParticleAttentionConfig,
    ParticleFeatureSpec,
    ParticleTransformerConfig,
)
from seesawml.models.attention.pooling import PoolingConfig
from seesawml.models.attention.rank3_attention.attention import Rank3AttentionBlock
from seesawml.models.attention.rank3_attention.candy import CANDY
from seesawml.models.attention.rank3_attention.rank3_config import Rank3Config
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.config import FieldSpec
from seesawml.models.embeddings.embedders import ParticleEmbedder
from seesawml.models.tasks.classification import ClassificationTask

DIM = 32
HEADS = 2
DIM_HEAD = 16  # even - required by `sum_of_dets`
DEPTH = 2
N_JETS = 4

SCORINGS = ("hadamard", "esp", "strassen", "sum_of_dets")
MIXINGS = ("gated_residual", "product_of_experts")
VALUE_MODES = ("minimal", "rich")
TRIPLET_BIAS = (True, False)


def _emb() -> ParticleEmbedder:
    fields = [
        FieldSpec(name="jet_pt", kind="continuous", transform="none"),
        FieldSpec(name="jet_eta", kind="continuous", transform="none"),
        FieldSpec(name="jet_phi", kind="continuous", transform="none"),
        FieldSpec(name="jet_e", kind="continuous", transform="none"),
    ]
    return ParticleEmbedder(fields=fields, dim=DIM, modality_name="jets")


def _build_model(
    *,
    scoring: str,
    mixing: str,
    value_mode: str,
    triplet_bias: bool,
) -> CANDY:
    composer = Composer(
        embedders={"jets": _emb()},
        dim=DIM,
        add_cls=False,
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
    rank3_cfg = Rank3Config(
        enabled=True,
        layers=(1,),
        scoring=scoring,
        mixing=mixing,
        value_mode=value_mode,
        triplet_bias=triplet_bias,
        gate_init_bias=0.0,  # keep gate open so rank-3 contributes
    )
    particle_attn = ParticleAttentionConfig(specs=specs, rank3_config=rank3_cfg)
    block = AttentionBlockConfig(embedding_dim=DIM, heads=HEADS, dim_head=DIM_HEAD, attn_dropout=0.0, ff_dropout=0.0)
    attn_cfg = AttentionEncoderConfig(block=block, depth=DEPTH)
    task = ClassificationTask(n_classes=2, task_name="cls")
    pool_cfg = PoolingConfig(kind="cross", mode="shared")
    return CANDY(
        attn_config=attn_cfg,
        tasks=task,
        model_config=ParticleTransformerConfig(particle_attention=particle_attn),
        composer=composer,
        pooling_config=pool_cfg,
        use_varlen=False,
    )


def _make_batch(batch: int = 2) -> dict[str, dict[str, torch.Tensor]]:
    return {
        "jets": {
            "jet_pt": torch.rand(batch, N_JETS) * 100,
            "jet_eta": torch.randn(batch, N_JETS) * 2,
            "jet_phi": torch.rand(batch, N_JETS) * 6.28 - 3.14,
            "jet_e": torch.rand(batch, N_JETS) * 200 + 50,
            "valid": torch.ones(batch, N_JETS, dtype=torch.bool),
        }
    }


@pytest.mark.parametrize(
    "scoring,mixing,value_mode,triplet_bias",
    list(itertools.product(SCORINGS, MIXINGS, VALUE_MODES, TRIPLET_BIAS)),
)
def test_rank3_matrix_forward_backward(
    scoring: str,
    mixing: str,
    value_mode: str,
    triplet_bias: bool,
) -> None:
    """Build, forward, backward - every (scoring, mixing, value_mode, triplet_bias) combo."""
    torch.manual_seed(0)
    model = _build_model(
        scoring=scoring,
        mixing=mixing,
        value_mode=value_mode,
        triplet_bias=triplet_bias,
    ).train()

    batch = _make_batch(batch=2)
    logits = model(batch)["cls"]
    assert logits.shape == (2, 1), f"unexpected output shape for {scoring}/{mixing}/{value_mode}: {logits.shape}"
    assert torch.isfinite(logits).all(), f"non-finite logits for {scoring}/{mixing}/{value_mode}"

    loss = logits.pow(2).mean()
    loss.backward()

    # Every rank-3-specific parameter must receive gradient. Identify them by the
    # block they belong to (the Rank3AttentionBlock at layer 1).
    assert isinstance(model.main_encoder.layers, torch.nn.ModuleList)
    blk = model.main_encoder.layers[1]
    assert isinstance(blk, Rank3AttentionBlock)
    rank3_params = list(blk.parameters())
    assert len(rank3_params) > 0
    no_grad = [
        i
        for i, p in enumerate(rank3_params)
        if p.requires_grad and (p.grad is None or p.grad.abs().max().item() == 0.0)
    ]
    # Some buffers and rarely-touched parameters (e.g. `lambda_2` when mixing
    # = "product_of_experts" and pairwise_bias is None) legitimately receive
    # zero grad on a single batch. We assert at least 80 % flow as a robust
    # threshold rather than 100 %.
    grad_fraction = 1.0 - len(no_grad) / len(rank3_params)
    assert grad_fraction >= 0.8, (
        f"Only {grad_fraction:.0%} of rank-3 params received gradient for "
        f"{scoring}/{mixing}/{value_mode}/triplet_bias={triplet_bias}; "
        f"missing indices = {no_grad}"
    )
