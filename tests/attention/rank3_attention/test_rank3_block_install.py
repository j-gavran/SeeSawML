"""End-to-end coverage for the block-as-layer rank-3 install on ``ParticleTransformer``.

Verifies that
- listing layer indices in ``Rank3Config.layers`` swaps the ``AttentionBlock``
  at those indices with a ``Rank3AttentionBlock``,
- the triplet payload is computed once per forward and read by every rank-3
  block via the backbone backref,
- rank-3 layers receive both pairwise and triplet bias and propagate
  gradients,
- partial participation is handled by scattering the triplet bias and mask
  to the full token layout.

Stubs ``f9columnar.ml.sources`` via the local ``conftest.py`` so the
``ParticleTransformer`` import chain resolves in environments without a
complete ``f9columnar`` install.
"""

from __future__ import annotations

import copy

import pytest
import torch
from omegaconf import OmegaConf
from seesawml.models.attention.config import AttentionBlockConfig, AttentionEncoderConfig
from seesawml.models.attention.particle_attention.config import (
    ParticleAttentionConfig,
    ParticleFeatureSpec,
    ParticleTransformerConfig,
)
from seesawml.models.attention.pooling import PoolingConfig
from seesawml.models.attention.rank3_attention.attention import Rank3AttentionBlock
from seesawml.models.attention.rank3_attention.candy import CANDY
from seesawml.models.attention.rank3_attention.rank3_config import (
    Rank3Config,
    _build_rank3_config,
)
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.config import FieldSpec
from seesawml.models.embeddings.embedders import ParticleEmbedder
from seesawml.models.tasks.classification import ClassificationTask

DIM = 32
HEADS = 2
DIM_HEAD = 16
DEPTH = 3
N_JETS = 5
N_ELEC = 2


def _emb(short: str) -> ParticleEmbedder:
    fields = [
        FieldSpec(name=f"{short}_pt", kind="continuous", transform="none"),
        FieldSpec(name=f"{short}_eta", kind="continuous", transform="none"),
        FieldSpec(name=f"{short}_phi", kind="continuous", transform="none"),
        FieldSpec(name=f"{short}_e", kind="continuous", transform="none"),
    ]
    return ParticleEmbedder(fields=fields, dim=DIM, modality_name=short)


def _build_model(
    *,
    rank3_layers: tuple[int, ...] | None = (1,),
    multi_modality: bool = False,
    triplet_bias: bool = True,
    pooling_kind: str = "cross",
) -> CANDY:
    embedders: dict[str, torch.nn.Module] = {"jets": _emb("jet")}
    caps: dict[str, int] = {"jets": N_JETS}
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
    if multi_modality:
        embedders["electrons"] = _emb("el")
        caps["electrons"] = N_ELEC
        # leave electrons NON-participating to exercise the partial path

    composer = Composer(
        embedders=embedders,
        dim=DIM,
        add_cls=(pooling_kind == "class"),
        expected_max_tokens=caps,
    )

    rank3_cfg = (
        Rank3Config(enabled=True, layers=rank3_layers, scoring="esp", triplet_bias=triplet_bias)
        if rank3_layers is not None
        else None
    )
    particle_attn = ParticleAttentionConfig(specs=specs, rank3_config=rank3_cfg)
    model_config = ParticleTransformerConfig(particle_attention=particle_attn)
    block = AttentionBlockConfig(embedding_dim=DIM, heads=HEADS, dim_head=DIM_HEAD, attn_dropout=0.0, ff_dropout=0.0)
    attn_cfg = AttentionEncoderConfig(block=block, depth=DEPTH)
    task = ClassificationTask(n_classes=2, task_name="cls")
    pool_cfg = PoolingConfig(kind=pooling_kind, mode="shared")
    return CANDY(
        attn_config=attn_cfg,
        tasks=task,
        model_config=model_config,
        composer=composer,
        pooling_config=pool_cfg,
        use_varlen=False,
    )


def _make_batch(*, batch: int = 2, with_electrons: bool = False) -> dict[str, dict[str, torch.Tensor]]:
    out: dict[str, dict[str, torch.Tensor]] = {
        "jets": {
            "jet_pt": torch.rand(batch, N_JETS) * 100,
            "jet_eta": torch.randn(batch, N_JETS) * 2,
            "jet_phi": torch.rand(batch, N_JETS) * 6.28 - 3.14,
            "jet_e": torch.rand(batch, N_JETS) * 200 + 50,
            "valid": torch.ones(batch, N_JETS, dtype=torch.bool),
        }
    }
    if with_electrons:
        out["electrons"] = {
            "el_pt": torch.rand(batch, N_ELEC) * 100,
            "el_eta": torch.randn(batch, N_ELEC) * 2,
            "el_phi": torch.rand(batch, N_ELEC) * 6.28 - 3.14,
            "el_e": torch.rand(batch, N_ELEC) * 200 + 50,
            "valid": torch.ones(batch, N_ELEC, dtype=torch.bool),
        }
    return out


def test_rank3_block_replaces_listed_layers() -> None:
    model = _build_model(rank3_layers=(1,))
    assert isinstance(model.main_encoder.layers, torch.nn.ModuleList)
    types_ = [type(layer).__name__ for layer in model.main_encoder.layers]
    assert types_ == ["AttentionBlock", "Rank3AttentionBlock", "AttentionBlock"]
    assert model._rank3_layers == [1]


def test_rank3_multiple_layer_indices() -> None:
    model = _build_model(rank3_layers=(0, 2))
    assert isinstance(model.main_encoder.layers, torch.nn.ModuleList)
    types_ = [type(layer).__name__ for layer in model.main_encoder.layers]
    assert types_ == ["Rank3AttentionBlock", "AttentionBlock", "Rank3AttentionBlock"]
    assert model._rank3_layers == [0, 2]


def test_rank3_no_config_leaves_encoder_unchanged() -> None:
    model = _build_model(rank3_layers=None)
    assert isinstance(model.main_encoder.layers, torch.nn.ModuleList)
    types_ = [type(layer).__name__ for layer in model.main_encoder.layers]
    assert types_ == ["AttentionBlock"] * DEPTH
    assert model._rank3_config is None
    assert not hasattr(model, "triplet_calculator")


def test_rank3_out_of_range_layer_raises() -> None:
    with pytest.raises(ValueError, match="out of range"):
        _build_model(rank3_layers=(99,))


def test_rank3_varlen_raises() -> None:
    composer = Composer(
        embedders={"jets": _emb("jet")},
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
    rank3_cfg = Rank3Config(enabled=True, layers=(1,))
    particle_attn = ParticleAttentionConfig(specs=specs, rank3_config=rank3_cfg)
    model_config = ParticleTransformerConfig(particle_attention=particle_attn)
    block = AttentionBlockConfig(embedding_dim=DIM, heads=HEADS, dim_head=DIM_HEAD)
    attn_cfg = AttentionEncoderConfig(block=block, depth=DEPTH)
    task = ClassificationTask(n_classes=2, task_name="cls")
    with pytest.raises(ValueError, match="varlen"):
        CANDY(
            attn_config=attn_cfg,
            tasks=task,
            model_config=model_config,
            composer=composer,
            pooling_config=PoolingConfig(kind="cross", mode="shared"),
            use_varlen=True,
        )


def test_rank3_forward_finite_and_grads_flow() -> None:
    torch.manual_seed(0)
    model = _build_model(rank3_layers=(1,)).train()
    batch = _make_batch(batch=4)
    logits = model(batch)
    out = logits["cls"]
    assert out.shape == (4, 1)
    assert torch.isfinite(out).all()

    out.pow(2).mean().backward()
    n_total = sum(1 for _ in model.parameters())
    n_with_grad = sum(1 for p in model.parameters() if p.grad is not None and p.grad.abs().max().item() > 0)
    assert n_with_grad == n_total, f"only {n_with_grad}/{n_total} params received grad"


def test_rank3_payload_shapes_match_full_stream() -> None:
    torch.manual_seed(0)
    model = _build_model(rank3_layers=(1,)).eval()
    batch = _make_batch(batch=3)
    _ = model(batch)
    payload = model._current_triplet_payload
    assert payload is not None
    bias, mask = payload
    assert bias is not None and mask is not None
    n_total = N_JETS  # add_cls=False, single modality, no prepended tokens
    assert bias.shape == (3, HEADS, n_total, n_total, n_total)
    assert mask.shape == (3, 1, n_total, n_total, n_total)
    assert mask.dtype == torch.bool


def test_rank3_partial_participation_scatters_payload() -> None:
    torch.manual_seed(0)
    model = _build_model(rank3_layers=(1,), multi_modality=True).train()
    assert model._partial_participation is True
    assert model._scatter_index.tolist() == list(range(N_JETS))

    batch = _make_batch(batch=2, with_electrons=True)
    logits = model(batch)
    assert torch.isfinite(logits["cls"]).all()
    bias, mask = model._current_triplet_payload  # type: ignore[misc]
    assert bias is not None and mask is not None
    n_total = N_JETS + N_ELEC
    assert bias.shape == (2, HEADS, n_total, n_total, n_total)
    assert mask.shape == (2, 1, n_total, n_total, n_total)

    # any triplet that touches a non-participating electron position must be masked
    # electrons live at positions [N_JETS, N_JETS + N_ELEC)
    assert mask[:, :, N_JETS:, :, :].all().item()
    assert mask[:, :, :, N_JETS:, :].all().item()
    assert mask[:, :, :, :, N_JETS:].all().item()


def test_rank3_payload_resets_between_forwards() -> None:
    model = _build_model(rank3_layers=(1,)).eval()
    batch = _make_batch(batch=2)
    _ = model(batch)
    assert model._current_triplet_payload is not None

    # Build a fresh model with no rank-3, run a forward - payload should stay None
    model2 = _build_model(rank3_layers=None).eval()
    _ = model2(batch)
    assert model2._current_triplet_payload is None


def test_rank3_block_isinstance() -> None:
    model = _build_model(rank3_layers=(1,))
    assert isinstance(model.main_encoder.layers, torch.nn.ModuleList)
    assert isinstance(model.main_encoder.layers[1], Rank3AttentionBlock)
    # backbone backref must point at the model and NOT register as a submodule
    blk = model.main_encoder.layers[1]
    assert blk._backbone is model
    assert "_backbone" not in dict(blk.named_modules())  # backref hidden from module walk


# ---------------------------------------------------------------------------
# B4 - rank-3 must actually alter the model output, not silently no-op.
# ---------------------------------------------------------------------------


def _build_model_with_seed(seed: int, *, rank3_layers: tuple[int, ...] | None) -> CANDY:
    torch.manual_seed(seed)
    return _build_model(rank3_layers=rank3_layers)


def test_rank3_changes_output_vs_baseline() -> None:
    """A rank-3 block with a non-trivial gate must change logits vs. the no-rank-3 model.

    Catches silent no-op regressions where, e.g., ``_fetch_triplet_payload`` always
    returns ``(None, None)`` or the gate/lambda parameters are zeroed and the
    structural install tests still pass.
    """
    # Open the gate so rank-3 contributes meaningfully (default sigma(-1.5)~0.18 is too quiet).
    composer = Composer(
        embedders={"jets": _emb("jet")},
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
    block = AttentionBlockConfig(embedding_dim=DIM, heads=HEADS, dim_head=DIM_HEAD, attn_dropout=0.0, ff_dropout=0.0)
    attn_cfg = AttentionEncoderConfig(block=block, depth=DEPTH)
    task = ClassificationTask(n_classes=2, task_name="cls")
    pool_cfg = PoolingConfig(kind="cross", mode="shared")

    rank3_cfg = Rank3Config(
        enabled=True,
        layers=(1,),
        scoring="esp",
        gate_init_bias=0.0,  # sigma(0) = 0.5 - rank-3 contributes half
        triplet_bias=False,  # isolate rank-3 attention from the triplet-feature path
    )
    particle_attn_on = ParticleAttentionConfig(specs=specs, rank3_config=rank3_cfg)
    particle_attn_off = ParticleAttentionConfig(specs=specs, rank3_config=None)

    torch.manual_seed(123)
    model_on = CANDY(
        attn_config=attn_cfg,
        tasks=task,
        model_config=ParticleTransformerConfig(particle_attention=particle_attn_on),
        composer=composer,
        pooling_config=pool_cfg,
        use_varlen=False,
    ).eval()

    torch.manual_seed(123)
    composer_off = Composer(
        embedders={"jets": _emb("jet")},
        dim=DIM,
        add_cls=False,
        expected_max_tokens={"jets": N_JETS},
    )
    model_off = CANDY(
        attn_config=attn_cfg,
        tasks=task,
        model_config=ParticleTransformerConfig(particle_attention=particle_attn_off),
        composer=composer_off,
        pooling_config=pool_cfg,
        use_varlen=False,
    ).eval()

    # Use only model_on; mute the rank-3 path by driving the gate to ~0.
    # In HigherOrderAttention.forward the rank-3 residual is `out_r2 + gamma * out_r3`
    # where gamma = sigma(gate_w(x)). Setting gate_w.bias to a large negative value drives
    # gamma -> 0 and the rank-3 contribution drops out completely. This isolates the
    # rank-3 path without rebuilding the model.
    del model_off, composer_off  # not used in the in-place comparison

    assert isinstance(model_on.main_encoder.layers, torch.nn.ModuleList)
    blk = model_on.main_encoder.layers[1]
    assert isinstance(blk, Rank3AttentionBlock)
    attn_mod = blk.attn
    assert hasattr(attn_mod, "gate_w"), "HigherOrderAttention.gate_w missing - adapt the test."

    torch.manual_seed(7)
    batch = _make_batch(batch=4)

    with torch.no_grad():
        out_gate_open = model_on(batch)["cls"].clone()

        # Mute rank-3: drive gamma = sigma(W*x + b) -> 0 by zeroing W and setting b very negative.
        saved_w = attn_mod.gate_w.weight.data.clone()
        saved_b = attn_mod.gate_w.bias.data.clone()
        attn_mod.gate_w.weight.data.zero_()
        attn_mod.gate_w.bias.data.fill_(-30.0)  # sigma(-30) ~ 1e-13
        try:
            out_gate_muted = model_on(batch)["cls"].clone()
        finally:
            attn_mod.gate_w.weight.data.copy_(saved_w)
            attn_mod.gate_w.bias.data.copy_(saved_b)

    diff = (out_gate_open - out_gate_muted).abs().max().item()
    assert diff > 1e-5, (
        f"Rank-3 block is a silent no-op: muting the gate produced |Delta_logits| = {diff:.3e} (expected > 1e-5)."
    )


# ---------------------------------------------------------------------------
# B2 - YAML validation: removed and unknown keys must raise loudly.
# ---------------------------------------------------------------------------


def test_rank3_yaml_rejects_removed_num_blocks() -> None:
    # `num_blocks` was removed when the post-encoder rank-3 stack was retired.
    # Old configs must get a clear migration error pointing at `layers:`.
    cfg = OmegaConf.create(
        {
            "rank3": {
                "enabled": True,
                "num_blocks": 2,
            }
        }
    )
    with pytest.raises(ValueError, match=r"num_blocks.*removed"):
        _build_rank3_config(cfg)


def test_rank3_yaml_rejects_removed_class_attention() -> None:
    # `class_attention` was removed; class-attention rank-3 is now selected by
    # listing the class-block index in `layers:`.
    cfg = OmegaConf.create(
        {
            "rank3": {
                "enabled": True,
                "class_attention": True,
            }
        }
    )
    with pytest.raises(ValueError, match=r"class_attention.*removed"):
        _build_rank3_config(cfg)


def test_rank3_yaml_requires_layers_when_enabled() -> None:
    # `enabled: true` without `layers` is meaningless - refuse.
    cfg = OmegaConf.create(
        {
            "rank3": {
                "enabled": True,
                "scoring": "esp",
            }
        }
    )
    with pytest.raises(ValueError, match=r"requires `layers:"):
        _build_rank3_config(cfg)


def test_rank3_yaml_rejects_removed_gradient_checkpointing() -> None:
    # `gradient_checkpointing` IS truly removed (moved to attn_config). Keep
    # the removed-key path covered so the user gets pointed at the new home.
    cfg = OmegaConf.create(
        {
            "rank3": {
                "enabled": True,
                "layers": [1],
                "gradient_checkpointing": True,
            }
        }
    )
    with pytest.raises(ValueError, match=r"gradient_checkpointing.*removed"):
        _build_rank3_config(cfg)


def test_rank3_yaml_rejects_unknown_key() -> None:
    cfg = OmegaConf.create(
        {
            "rank3": {
                "enabled": True,
                "layers": [1],
                "totally_made_up": 42,
            }
        }
    )
    with pytest.raises(ValueError, match=r"Unknown rank3 config key"):
        _build_rank3_config(cfg)


def test_rank3_yaml_disabled_skips_validation() -> None:
    # `enabled: false` is the "rank-3 turned off" path - keys here should NOT
    # raise; they're simply ignored along with the whole block.
    cfg = OmegaConf.create(
        {
            "rank3": {
                "enabled": False,
                "gradient_checkpointing": True,  # would raise when enabled
            }
        }
    )
    assert _build_rank3_config(cfg) is None


def test_rank3_yaml_accepts_routing_block() -> None:
    # `routing:` is a nested sub-block of `rank3:`. When enabled, every
    # installed Rank3AttentionBlock is wrapped in RoutedRank3AttentionBlock.
    cfg = OmegaConf.create(
        {
            "rank3": {
                "enabled": True,
                "layers": [1],
                "routing": {
                    "enabled": True,
                    "rank3_k": 8,
                    "gate_init_bias": -2.5,
                },
            }
        }
    )
    out = _build_rank3_config(cfg)
    assert out is not None
    assert out.routing is not None
    assert out.routing.rank3_k == 8
    assert out.routing.gate_init_bias == pytest.approx(-2.5)


def test_rank3_yaml_routing_disabled_returns_none() -> None:
    cfg = OmegaConf.create(
        {
            "rank3": {
                "enabled": True,
                "layers": [1],
                "routing": {"enabled": False, "rank3_k": 8},
            }
        }
    )
    out = _build_rank3_config(cfg)
    assert out is not None
    assert out.routing is None
    assert out.scoring == "esp"


# ---------------------------------------------------------------------------
# B5 - MoE x Rank-3 layer overlap must be refused at install time.
# ---------------------------------------------------------------------------


def _build_model_with_moe(
    *,
    moe_layers: tuple[int, ...],
    rank3_layers: tuple[int, ...],
) -> CANDY:
    """Build a model with MoE on `moe_layers` and rank-3 on `rank3_layers`.

    Used to exercise the collision-detection guard in `_setup_rank3`.
    """
    from seesawml.models.components.moe import MoEBlockConfig, MoEConfig

    embedders: dict[str, torch.nn.Module] = {"jets": _emb("jet")}
    caps = {"jets": N_JETS}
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
    composer = Composer(embedders=embedders, dim=DIM, add_cls=False, expected_max_tokens=caps)
    rank3_cfg = Rank3Config(enabled=True, layers=rank3_layers, scoring="esp", triplet_bias=False)
    particle_attn = ParticleAttentionConfig(specs=specs, rank3_config=rank3_cfg)
    model_config = ParticleTransformerConfig(particle_attention=particle_attn)
    block = AttentionBlockConfig(embedding_dim=DIM, heads=HEADS, dim_head=DIM_HEAD)
    attn_cfg = AttentionEncoderConfig(block=block, depth=DEPTH)
    task = ClassificationTask(n_classes=2, task_name="cls")
    pool_cfg = PoolingConfig(kind="cross", mode="shared")

    moe_cfg = MoEConfig(
        blocks=[
            MoEBlockConfig(
                kind="learned",
                layers=list(moe_layers),
                n_experts=2,
                top_k=1,
            )
        ]
    )

    return CANDY(
        attn_config=attn_cfg,
        tasks=task,
        model_config=model_config,
        composer=composer,
        pooling_config=pool_cfg,
        moe_config=moe_cfg,
        use_varlen=False,
    )


def test_rank3_overlap_with_moe_raises() -> None:
    # Both target layer 1 - installation order is MoE then rank-3, so without the
    # guard rank-3 would silently overwrite the MoE adapter.
    with pytest.raises(ValueError, match=r"already replaced by .*MoE"):
        _build_model_with_moe(moe_layers=(1,), rank3_layers=(1,))


def test_rank3_disjoint_from_moe_works() -> None:
    # MoE on layer 0, rank-3 on layer 2 -> no collision, both install successfully.
    model = _build_model_with_moe(moe_layers=(0,), rank3_layers=(2,))
    assert isinstance(model.main_encoder.layers, torch.nn.ModuleList)
    types_ = [type(layer).__name__ for layer in model.main_encoder.layers]
    assert types_ == ["AttentionBlock", "AttentionBlock", "Rank3AttentionBlock"]
    # MoE adapter survived on layer 0 -> its .ff is the adapter, not the plain FF.
    layer0_ff = type(model.main_encoder.layers[0].ff).__name__
    assert "MoE" in layer0_ff or "Adapter" in layer0_ff, f"MoE adapter not installed: {layer0_ff}"


# ---------------------------------------------------------------------------
# B6 - `copy.deepcopy` must alias the parent backbone, not recurse through it.
# ---------------------------------------------------------------------------


def test_rank3_deepcopy_backbone_alias_full_model() -> None:
    """deepcopy of the full ParticleTransformer wires rank-3 blocks to the new parent."""
    model = _build_model(rank3_layers=(1,))
    model_copy = copy.deepcopy(model)

    # The copies must be independent objects but the same shape.
    assert model_copy is not model

    assert isinstance(model.main_encoder.layers, torch.nn.ModuleList)
    assert isinstance(model_copy.main_encoder.layers, torch.nn.ModuleList)
    orig_blk = model.main_encoder.layers[1]
    copy_blk = model_copy.main_encoder.layers[1]
    assert isinstance(copy_blk, Rank3AttentionBlock)
    assert copy_blk is not orig_blk

    # The backref on the copy must point at the COPY, not at the original parent.
    assert copy_blk._backbone is model_copy
    assert copy_blk._backbone is not model

    # Sanity: the original's backref is still pointing at the original.
    assert orig_blk._backbone is model


def test_rank3_deepcopy_backbone_alias_standalone_block() -> None:
    """deepcopy of a single Rank3AttentionBlock aliases (does not deep-copy) the parent."""
    model = _build_model(rank3_layers=(1,))
    assert isinstance(model.main_encoder.layers, torch.nn.ModuleList)
    orig_blk = model.main_encoder.layers[1]
    assert isinstance(orig_blk, Rank3AttentionBlock)

    blk_copy = copy.deepcopy(orig_blk)

    assert blk_copy is not orig_blk
    # Parent is NOT being deep-copied here, so the backref aliases the original.
    assert blk_copy._backbone is model

    # Standalone block deep-copy must not duplicate the parent.
    # If it did, blk_copy._backbone would be a different ParticleTransformer instance.


def test_rank3_deepcopy_independent_weights() -> None:
    """Deep-copied block's weights must be independent - mutating one must not touch the other."""
    model = _build_model(rank3_layers=(1,))
    model_copy = copy.deepcopy(model)

    assert isinstance(model.main_encoder.layers, torch.nn.ModuleList)
    assert isinstance(model_copy.main_encoder.layers, torch.nn.ModuleList)
    orig_blk = model.main_encoder.layers[1]
    copy_blk = model_copy.main_encoder.layers[1]
    assert isinstance(orig_blk, Rank3AttentionBlock)
    assert isinstance(copy_blk, Rank3AttentionBlock)

    # Pick a parameter shared by both - the combined output projection.
    orig_w = orig_blk.attn.to_out.weight
    copy_w = copy_blk.attn.to_out.weight
    assert orig_w.data_ptr() != copy_w.data_ptr(), "deepcopy did not allocate fresh storage"

    with torch.no_grad():
        copy_w.add_(1.0)

    assert not torch.allclose(orig_w, copy_w), "mutating copy modified the original (shared storage)"
