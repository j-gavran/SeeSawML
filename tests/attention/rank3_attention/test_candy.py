"""CANDY is now a thin alias for ``ParticleTransformer``.

The legacy post-encoder rank-3 stack and CLS-readout hook are gone; the
rank-3 install path is fully unified under
``ParticleTransformer._install_rank3_blocks_into_encoder``. The tests
in this file verify the alias contract only - substantive rank-3 install
coverage lives in ``test_rank3_block_install.py``.
"""

from __future__ import annotations

import torch
from seesawml.models.attention.config import AttentionBlockConfig, AttentionEncoderConfig
from seesawml.models.attention.particle_attention.config import (
    ParticleAttentionConfig,
    ParticleFeatureSpec,
    ParticleTransformerConfig,
)
from seesawml.models.attention.particle_attention.particle_transformer import ParticleTransformer
from seesawml.models.attention.pooling import PoolingConfig
from seesawml.models.attention.rank3_attention.attention import Rank3AttentionBlock
from seesawml.models.attention.rank3_attention.candy import CANDY
from seesawml.models.attention.rank3_attention.rank3_config import Rank3Config
from seesawml.models.attention.rank3_attention.routing import RoutedRank3AttentionBlock, RoutingConfig
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.config import FieldSpec
from seesawml.models.embeddings.embedders import ParticleEmbedder
from seesawml.models.tasks.classification import ClassificationTask
from seesawml.registry import BACKBONE_REGISTRY

DIM = 32
HEADS = 2
DIM_HEAD = 16
DEPTH = 4
N_JETS = 5


def _emb() -> ParticleEmbedder:
    fields = [
        FieldSpec(name="jet_pt", kind="continuous", transform="none"),
        FieldSpec(name="jet_eta", kind="continuous", transform="none"),
        FieldSpec(name="jet_phi", kind="continuous", transform="none"),
        FieldSpec(name="jet_e", kind="continuous", transform="none"),
    ]
    return ParticleEmbedder(fields=fields, dim=DIM, modality_name="jets")


def _build_candy(
    *,
    layers: tuple[int, ...] = (2, 3),
    triplet_bias: bool = False,
    routing: RoutingConfig | None = None,
    kinematics_dtype: str = "float32",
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
        layers=layers,
        scoring="esp",
        mixing="gated_residual",
        value_mode="minimal",
        triplet_bias=triplet_bias,
        gate_init_bias=0.0,
        routing=routing,
    )
    particle_attn = ParticleAttentionConfig(specs=specs, rank3_config=rank3_cfg, kinematics_dtype=kinematics_dtype)
    model_config = ParticleTransformerConfig(particle_attention=particle_attn)
    block = AttentionBlockConfig(embedding_dim=DIM, heads=HEADS, dim_head=DIM_HEAD, attn_dropout=0.0, ff_dropout=0.0)
    attn_cfg = AttentionEncoderConfig(block=block, depth=DEPTH)
    task = ClassificationTask(n_classes=2, task_name="cls")
    pool_cfg = PoolingConfig(kind="cross", mode="shared")
    return CANDY(
        attn_config=attn_cfg,
        tasks=task,
        model_config=model_config,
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


def test_candy_is_registered() -> None:
    """``@register_backbone`` keeps CANDY in the global registry under "CANDY"."""
    assert "CANDY" in BACKBONE_REGISTRY
    assert BACKBONE_REGISTRY["CANDY"] is CANDY


def test_candy_subclasses_particle_transformer() -> None:
    """CANDY adds rank-3 install on top of ParticleTransformer without polluting the parent."""
    assert issubclass(CANDY, ParticleTransformer)
    # ParticleTransformer must have NO rank-3 / triplet attributes - that's
    # the whole point of moving rank-3 into the subclass.
    for forbidden in (
        "_setup_rank3",
        "_install_rank3_blocks_into_encoder",
        "_build_triplet_payload",
        "_scatter_triplet_bias",
        "_scatter_triplet_mask",
        "_build_triplet_adjacency_mask",
    ):
        assert not hasattr(ParticleTransformer, forbidden), (
            f"ParticleTransformer should not own `{forbidden}`; it belongs on CANDY."
        )
    # CANDY must override `_pre_main_encoder_hook` so the triplet payload gets stashed.
    # ParticleTransformer inherits the default pass-through from the Backbone ABC.
    from seesawml.models.backbone import Backbone

    assert ParticleTransformer._pre_main_encoder_hook is Backbone._pre_main_encoder_hook, (
        "ParticleTransformer should inherit the default `_pre_main_encoder_hook` from Backbone."
    )
    assert CANDY._pre_main_encoder_hook is not Backbone._pre_main_encoder_hook, (
        "CANDY must override `_pre_main_encoder_hook` to build the triplet payload."
    )


def test_candy_installs_rank3_layers() -> None:
    """``rank3.layers=(2, 3)`` replaces those two encoder slots with Rank3AttentionBlock."""
    model = _build_candy(layers=(2, 3))
    assert isinstance(model.main_encoder.layers, torch.nn.ModuleList)
    types_ = [type(layer).__name__ for layer in model.main_encoder.layers]
    assert types_ == ["AttentionBlock", "AttentionBlock", "Rank3AttentionBlock", "Rank3AttentionBlock"]
    for idx in (2, 3):
        assert isinstance(model.main_encoder.layers[idx], Rank3AttentionBlock)
        assert model.main_encoder.layers[idx]._backbone is model


def test_candy_routing_wraps_rank3_blocks() -> None:
    """``rank3.routing`` wraps every installed Rank3AttentionBlock in RoutedRank3AttentionBlock."""
    routing = RoutingConfig(rank3_k=3)
    model = _build_candy(layers=(2, 3), routing=routing)
    assert isinstance(model.main_encoder.layers, torch.nn.ModuleList)
    types_ = [type(layer).__name__ for layer in model.main_encoder.layers]
    assert types_ == ["AttentionBlock", "AttentionBlock", "RoutedRank3AttentionBlock", "RoutedRank3AttentionBlock"]
    for idx in (2, 3):
        wrapper = model.main_encoder.layers[idx]
        assert isinstance(wrapper, RoutedRank3AttentionBlock)
        assert isinstance(wrapper.inner, Rank3AttentionBlock)
        assert wrapper._backbone is model
        assert wrapper.routing_k == 3


def test_candy_forward_finite() -> None:
    """End-to-end forward returns finite logits."""
    torch.manual_seed(0)
    model = _build_candy(layers=(2, 3), triplet_bias=False).eval()
    batch = _make_batch(batch=3)
    with torch.no_grad():
        out = model(batch)["cls"]
    assert out.shape == (3, 1)
    assert torch.isfinite(out).all()


def test_candy_triplet_bias_with_float64_kinematics() -> None:
    """The triplet features take the float64 energies of `kinematics_dtype: float64` in float32."""
    torch.manual_seed(0)
    model = _build_candy(layers=(2, 3), triplet_bias=True, kinematics_dtype="float64").eval()
    with torch.no_grad():
        out = model(_make_batch(batch=3))["cls"]

    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()


def test_candy_forward_with_routing_finite() -> None:
    """End-to-end forward with routing enabled returns finite logits."""
    torch.manual_seed(0)
    model = _build_candy(
        layers=(2, 3),
        triplet_bias=True,
        routing=RoutingConfig(rank3_k=3),
    ).eval()
    batch = _make_batch(batch=2)
    with torch.no_grad():
        out = model(batch)["cls"]
    assert out.shape == (2, 1)
    assert torch.isfinite(out).all()


def test_candy_grads_flow_to_rank3_blocks() -> None:
    """Gradient flows to every installed rank-3 block."""
    torch.manual_seed(0)
    model = _build_candy(layers=(2, 3), triplet_bias=False).train()
    batch = _make_batch(batch=2)
    out = model(batch)["cls"]
    out.pow(2).mean().backward()
    assert isinstance(model.main_encoder.layers, torch.nn.ModuleList)
    for idx in (2, 3):
        blk = model.main_encoder.layers[idx]
        params = list(blk.parameters())
        with_grad = sum(1 for p in params if p.grad is not None and p.grad.abs().max().item() > 0)
        assert with_grad / max(len(params), 1) >= 0.8, (
            f"rank3 block at layer {idx}: only {with_grad}/{len(params)} params received gradient"
        )


def test_candy_routing_grads_flow() -> None:
    """Routing wrapper: gradient flows to the inner block and the scatter combiner."""
    torch.manual_seed(0)
    model = _build_candy(
        layers=(2, 3),
        triplet_bias=True,
        routing=RoutingConfig(rank3_k=3),
    ).train()
    batch = _make_batch(batch=2)
    out = model(batch)["cls"]
    out.pow(2).mean().backward()

    assert isinstance(model.main_encoder.layers, torch.nn.ModuleList)
    wrapper = model.main_encoder.layers[2]
    assert isinstance(wrapper, RoutedRank3AttentionBlock)
    inner_params = list(wrapper.inner.parameters())
    inner_with_grad = sum(1 for p in inner_params if p.grad is not None and p.grad.abs().max().item() > 0)
    assert inner_with_grad / max(len(inner_params), 1) >= 0.6, (
        f"routed inner block: only {inner_with_grad}/{len(inner_params)} params received gradient"
    )
    combiner_params = list(wrapper.scatter_combiner.parameters())
    combiner_with_grad = sum(1 for p in combiner_params if p.grad is not None and p.grad.abs().max().item() > 0)
    assert combiner_with_grad == len(combiner_params), (
        f"scatter_combiner: only {combiner_with_grad}/{len(combiner_params)} params got gradient"
    )
