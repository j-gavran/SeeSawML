"""MET token-injection path: unit + integration tests.

Covers the restored `METFeatureEmbedder` and `METInjector` plus the
`ParticleTransformer._inject_met` wiring on the dense (non-varlen)
path. The pairwise-bias path is exercised separately in
`test_particle_transformer_met_varlen.py`.
"""

from __future__ import annotations

import math

import pytest
import torch
from seesawml.models.attention.config import AttentionBlockConfig, AttentionEncoderConfig
from seesawml.models.attention.particle_attention.config import (
    METConfig,
    ParticleAttentionConfig,
    ParticleFeatureSpec,
    ParticleTransformerConfig,
)
from seesawml.models.attention.particle_attention.met import (
    METFeatureEmbedder,
    METInjector,
    METParticleFeatureCalculator,
)
from seesawml.models.attention.particle_attention.particle_transformer import ParticleTransformer
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.config import FieldSpec
from seesawml.models.embeddings.embedders import EventEmbedder, ParticleEmbedder
from seesawml.models.tasks.classification import ClassificationTask

CAPS = {"jets": 4, "electrons": 2, "muons": 2}
FIELDS_PER_OBJ = {"jets": "jet", "electrons": "el", "muons": "mu"}


# ---------------------------------------------------------------------------
# Unit tests: METInjector
# ---------------------------------------------------------------------------


def test_met_injector_add_mode_math() -> None:
    """add mode: x_tilde = x + v elementwise."""
    inj = METInjector(mode="add", embed_dim=4)
    x = torch.full((2, 3, 4), 1.0)
    v = torch.full((2, 3, 4), 0.5)
    out = inj(x, v)
    expected = torch.full((2, 3, 4), 1.5)
    assert torch.allclose(out, expected)


def test_met_injector_gate_mode_constructs_and_runs() -> None:
    """gate mode: builds the gate MLP and produces same-shape output."""
    inj = METInjector(mode="gate", embed_dim=8)
    x = torch.randn(2, 5, 8)
    v = torch.randn(2, 5, 8)
    out = inj(x, v)
    assert out.shape == x.shape
    # gate output should be x + something bounded; with random init the
    # output should differ from x and from x+v
    assert not torch.allclose(out, x)
    assert not torch.allclose(out, x + v)


def test_met_injector_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="Unknown MET injection mode"):
        METInjector(mode="multiply", embed_dim=4)


def test_met_injector_gate_init_bias_shifts_sigmoid() -> None:
    """gate_init_bias=+10 → gate ≈ 1 at init → out ≈ x + v."""
    torch.manual_seed(0)
    inj = METInjector(mode="gate", embed_dim=4, gate_init_bias=10.0)
    x = torch.randn(2, 3, 4)
    v = torch.randn(2, 3, 4)
    out = inj(x, v)
    # sigmoid(10 + small_random_net_output) is close to 1 but not exactly,
    # so allow a generous tolerance against x + v.
    assert torch.allclose(out, x + v, atol=0.1)


# ---------------------------------------------------------------------------
# Unit tests: METFeatureEmbedder
# ---------------------------------------------------------------------------


def test_met_feature_embedder_shape() -> None:
    """(B, N, C) -> (B, N, output_dim) with default config."""
    emb = METFeatureEmbedder(input_dim=3, embed_dims=(8, 8), output_dim=4).eval()
    features = torch.randn(2, 5, 3)
    out = emb(features)
    assert out.shape == (2, 5, 4)
    assert torch.isfinite(out).all()


def test_met_feature_embedder_with_padding_mask() -> None:
    """Padded slots are excluded from BN statistics but the forward
    still produces valid outputs at all positions."""
    emb = METFeatureEmbedder(input_dim=3, embed_dims=(8, 8), output_dim=4).train()
    features = torch.randn(2, 5, 3)
    mask = torch.tensor(
        [
            [False, False, False, True, True],  # 3 valid, 2 padded
            [False, False, True, True, True],  # 2 valid, 3 padded
        ],
        dtype=torch.bool,
    )
    out = emb(features, mask=mask)
    assert out.shape == (2, 5, 4)
    assert torch.isfinite(out).all()


def test_met_feature_embedder_no_final_proj_when_dims_match() -> None:
    """When `embed_dims[-1] == output_dim`, final_proj is None (no extra layer)."""
    emb = METFeatureEmbedder(input_dim=3, embed_dims=(8, 8), output_dim=8)
    assert emb.final_proj is None


# ---------------------------------------------------------------------------
# Integration: ParticleTransformer with MET token injection (dense path)
# ---------------------------------------------------------------------------


def _make_particle_embedder(short: str, dim: int) -> ParticleEmbedder:
    fields = [
        FieldSpec(name=f"{short}_pt", kind="continuous", transform="none"),
        FieldSpec(name=f"{short}_eta", kind="continuous", transform="none"),
        FieldSpec(name=f"{short}_phi", kind="continuous", transform="none"),
        FieldSpec(name=f"{short}_e", kind="continuous", transform="none"),
    ]
    return ParticleEmbedder(fields=fields, dim=dim, modality_name=short)


def _make_events_embedder(dim: int) -> EventEmbedder:
    fields = [
        FieldSpec(name="met", kind="continuous", transform="none"),
        FieldSpec(name="metphi", kind="continuous", transform="none"),
    ]
    return EventEmbedder(fields=fields, dim=dim, n_tokens=1, modality_name="events")


def _make_model(*, injection_mode: str | None, dim: int = 16) -> ParticleTransformer:
    embedders: dict[str, torch.nn.Module] = {
        name: _make_particle_embedder(short, dim) for name, short in FIELDS_PER_OBJ.items()
    }
    embedders["events"] = _make_events_embedder(dim)

    composer = Composer(
        embedders=embedders,
        dim=dim,
        expected_max_tokens=dict(CAPS),
        add_cls=True,
        n_registers=0,
        needs_kinematics=False,
    )

    specs = [
        ParticleFeatureSpec(
            object_name=name,
            pt=f"{short}_pt",
            eta=f"{short}_eta",
            phi=f"{short}_phi",
            energy=f"{short}_e",
            quantities=("delta_r", "kt", "z", "m2"),
        )
        for name, short in FIELDS_PER_OBJ.items()
    ]

    met_config = METConfig(
        event_modality="events",
        pt="met",
        phi="metphi",
        quantities=("cos_dphi", "sin_dphi", "ln_m_t"),
        modalities=None,
        pairwise_symmetric=True,
        injection_mode=injection_mode,
        gate_init_bias=0.0,
    )

    particle_attention = ParticleAttentionConfig(specs=specs, met_config=met_config, per_layer_bias=False)
    model_config = ParticleTransformerConfig(particle_attention=particle_attention)

    attn_block = AttentionBlockConfig(
        embedding_dim=dim,
        heads=2,
        dim_head=8,
        attn_dropout=0.0,
        ff_hidden_mult=2,
        ff_dropout=0.0,
        ff_block_variant="SwiGLU",
        norm_type="RMSNorm",
        qk_norm_type="RMSNorm",
        talking_heads=False,
        sdp_backend={"enable_math": True},
    )
    attn_config = AttentionEncoderConfig(block=attn_block, depth=1)

    task = ClassificationTask(n_classes=3)

    return ParticleTransformer(
        attn_config=attn_config,
        tasks=[task],
        model_config=model_config,
        composer=composer,
        stream_fuser=None,
        use_varlen=False,
        modality_dropout_p=0.0,
    ).eval()


def _make_dense_batch(seed: int = 0, B: int = 2) -> dict[str, dict[str, torch.Tensor]]:
    torch.manual_seed(seed)
    batch: dict[str, dict[str, torch.Tensor]] = {}
    for name, short in FIELDS_PER_OBJ.items():
        cap = CAPS[name]
        pt = torch.rand(B, cap) * 100.0 + 1.0
        eta = torch.randn(B, cap) * 2.0
        phi = torch.rand(B, cap) * 2.0 * math.pi - math.pi
        energy = pt * torch.cosh(eta)
        # All slots valid so the test exercises real differences post-injection.
        valid = torch.ones(B, cap, dtype=torch.bool)
        batch[name] = {
            f"{short}_pt": pt,
            f"{short}_eta": eta,
            f"{short}_phi": phi,
            f"{short}_e": energy,
            "valid": valid,
        }
    batch["events"] = {
        "met": torch.rand(B) * 100.0,
        "metphi": torch.rand(B) * 2.0 * math.pi - math.pi,
    }
    return batch


def test_met_injection_disabled_constructs() -> None:
    """`injection_mode=None` keeps token-injection off; flag is set."""
    model = _make_model(injection_mode=None)
    assert model._inject_met_enabled is False
    assert not hasattr(model, "met_embedder")
    assert not hasattr(model, "met_injector")


@pytest.mark.parametrize("mode", ["add", "gate"])
def test_met_injection_enabled_constructs(mode: str) -> None:
    """`injection_mode in {add, gate}` instantiates the embedder + injector."""
    model = _make_model(injection_mode=mode)
    assert model._inject_met_enabled is True
    assert hasattr(model, "met_embedder")
    assert hasattr(model, "met_injector")
    assert model.met_injector.mode == mode


@pytest.mark.parametrize("mode", ["add", "gate"])
def test_met_injection_forward_runs_and_is_finite(mode: str) -> None:
    """Full dense forward with MET injection enabled produces finite logits."""
    model = _make_model(injection_mode=mode)
    batch = _make_dense_batch(seed=1)
    with torch.no_grad():
        out = model(batch)
    primary = next(iter(out))
    logits = out[primary]
    assert logits.shape == (2, 3)
    assert torch.isfinite(logits).all()


def test_met_injection_modifies_main_tokens_at_participating_positions() -> None:
    """`_inject_met` must replace main tokens at participating positions
    with `original + (gated) met_embedding`. Test by intercepting the
    pre/post-injection token tensors and asserting the participating
    positions change while the rest are untouched.

    This is a wiring test: it does not depend on whether CLS pooling sees
    the modified tokens (which requires a StreamFuser the test does not
    configure). The end-to-end-finite test covers the full forward.
    """
    model = _make_model(injection_mode="add")
    batch = _make_dense_batch(seed=2)

    captured: dict[str, torch.Tensor] = {}
    original_inject = model._inject_met

    def spy(stream, kin, met_features, scatter_index=None):
        captured["pre"] = stream.tokens.clone()
        new_stream = original_inject(stream, kin, met_features, scatter_index)
        captured["post"] = new_stream.tokens.clone()
        return new_stream

    model._inject_met = spy  # type: ignore[method-assign]
    with torch.no_grad():
        model(batch)

    pre, post = captured["pre"], captured["post"]
    diff = (post - pre).abs()
    # At participating positions (`_scatter_index`) tokens must change.
    idx = model._scatter_index
    assert diff[:, idx, :].max().item() > 1e-5, "MET injection did not modify participating tokens"
    # Non-participating positions (anything outside `idx`) must be unchanged.
    mask = torch.ones(pre.shape[1], dtype=torch.bool)
    mask[idx] = False
    if mask.any():
        assert diff[:, mask, :].max().item() == 0.0, "MET injection touched non-participating positions"


def test_met_injection_gradients_flow() -> None:
    """Backward through `_inject_met` populates met_embedder + met_injector grads.

    Capture the dense stream produced by `_inject_met` and compute a loss
    directly on its tokens — the default CLS pooling in this test fixture
    reads the side CLS only, which never sees the main-token injection
    (StreamFuser is unconfigured), so a loss on the final logits would
    have zero gradient through the injection path.
    """
    model = _make_model(injection_mode="gate")
    model.train()
    batch = _make_dense_batch(seed=3)

    captured: dict[str, torch.Tensor] = {}
    original_inject = model._inject_met

    def grad_spy(stream, kin, met_features, scatter_index=None):
        new_stream = original_inject(stream, kin, met_features, scatter_index)
        captured["tokens"] = new_stream.tokens
        return new_stream

    model._inject_met = grad_spy  # type: ignore[method-assign]
    model(batch)  # populates captured["tokens"] with the post-injection tokens

    loss = captured["tokens"].sum()
    loss.backward()

    for pname, p in model.met_embedder.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"no grad on met_embedder.{pname}"
            assert torch.isfinite(p.grad).all()

    for pname, p in model.met_injector.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"no grad on met_injector.{pname}"
            assert torch.isfinite(p.grad).all()


def test_met_feature_calculator_dim_matches_embedder_input() -> None:
    """Sanity: the calculator's `feature_dim` matches what the embedder expects."""
    calc = METParticleFeatureCalculator(quantities=("cos_dphi", "sin_dphi", "ln_m_t"))
    assert calc.feature_dim == 3
    emb = METFeatureEmbedder(input_dim=calc.feature_dim, embed_dims=(16, 16), output_dim=16).eval()
    pt = torch.rand(2, 5) * 100.0
    phi = torch.rand(2, 5) * 2.0 * math.pi - math.pi
    met_pt = torch.rand(2)
    met_phi = torch.rand(2) * 2.0 * math.pi - math.pi
    features = calc(pt, phi, met_pt, met_phi)
    out = emb(features)
    assert out.shape == (2, 5, 16)
    assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# YAML → METConfig round-trip
# ---------------------------------------------------------------------------


def test_build_met_config_reads_injection_fields() -> None:
    """`_build_met_config` must propagate every injection-path field from YAML."""
    from seesawml.models.attention.particle_attention.config import _build_met_config

    pa_cfg = {
        "met": {
            "event_modality": "events",
            "pt": "met",
            "phi": "metphi",
            "quantities": ["cos_dphi", "sin_dphi", "ln_m_t"],
            "injection_mode": "gate",
            "gate_init_bias": 1.5,
            "embedding_dim": 64,
            "pairwise_dim": 16,
            "pairwise_symmetric": False,
        },
    }
    out = _build_met_config(pa_cfg, modality_names=["jets"])
    assert out is not None
    assert out.injection_mode == "gate"
    assert out.gate_init_bias == 1.5
    assert out.embedding_dim == 64
    assert out.pairwise_dim == 16
    assert out.pairwise_symmetric is False


def test_build_met_config_defaults() -> None:
    """Empty injection block keeps pairwise-only defaults (`injection_mode=None`)."""
    from seesawml.models.attention.particle_attention.config import _build_met_config

    pa_cfg = {"met": {"event_modality": "events", "pt": "met", "phi": "metphi"}}
    out = _build_met_config(pa_cfg, modality_names=["jets"])
    assert out is not None
    assert out.injection_mode is None
    assert out.gate_init_bias == 0.0
    assert out.embedding_dim is None
    assert out.pairwise_dim == 32


def test_build_met_config_rejects_unknown_injection_mode() -> None:
    from seesawml.models.attention.particle_attention.config import _build_met_config

    pa_cfg = {"met": {"event_modality": "events", "pt": "met", "phi": "metphi", "injection_mode": "multiply"}}
    with pytest.raises(ValueError, match="injection_mode"):
        _build_met_config(pa_cfg, modality_names=["jets"])
