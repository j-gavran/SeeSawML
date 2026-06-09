"""Tests for the learnable flavor-tag (ftag) pairwise attention bias.

Covers the no-grad `FTagFeatureCalculator` (per-pair mass), the trainable
`PairwiseFTagEmbedder` (per-bin quantile weight, the ftag_min / ftag_prod /
ftag_mass_window quantities, masking, gradient flow), the `FTagConfig` parser,
and the `ParticleTransformer` wiring (modules, gate buffer, and the flavor column
read from the ftag config into the kinematics).
"""

from __future__ import annotations

import math

import pytest
import torch
from seesawml.models.attention.config import AttentionBlockConfig, AttentionEncoderConfig
from seesawml.models.attention.particle_attention.config import (
    FTagConfig,
    ParticleAttentionConfig,
    ParticleFeatureSpec,
    ParticleTransformerConfig,
    build_particle_attention,
)
from seesawml.models.attention.particle_attention.ftag import (
    FTAG_QUANTITIES,
    FTagFeatureCalculator,
    PairwiseFTagEmbedder,
)
from seesawml.models.attention.particle_attention.particle_transformer import ParticleTransformer
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.config import FieldSpec
from seesawml.models.embeddings.embedders import ParticleEmbedder
from seesawml.models.tasks.classification import ClassificationTask

PI = math.pi


def _set_bin_weight(emb: PairwiseFTagEmbedder, idx: int, w: float) -> None:
    """Set the per-bin weight at index `idx` to `w` (via inverse-sigmoid logit)."""
    with torch.no_grad():
        emb.bin_logit[idx] = math.log(w) - math.log1p(-w)


def _two_jet_pair(m_target: float) -> tuple:
    """Back-to-back massless di-jet with invariant mass `m_target` GeV (pt = m/2, opposite phi)."""
    half = m_target / 2.0
    pt = torch.tensor([[half, half]], dtype=torch.float64)
    eta = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    phi = torch.tensor([[0.0, PI]], dtype=torch.float64)
    energy = pt * torch.cosh(eta)
    mask = torch.zeros(1, 2, dtype=torch.bool)
    return pt, eta, phi, energy, mask


# ===================================================================
# FTagFeatureCalculator - per-pair mass
# ===================================================================
def test_calculator_pair_mass_and_symmetry() -> None:
    calc = FTagFeatureCalculator()
    pt, eta, phi, energy, mask = _two_jet_pair(m_target=110.0)
    m, pair_mask = calc(pt, eta, phi, energy, mask)
    assert m.shape == (1, 2, 2)
    assert pair_mask.shape == (1, 2, 2)
    torch.testing.assert_close(m[0, 0, 1], torch.tensor(110.0, dtype=m.dtype), atol=1e-3, rtol=0.0)
    torch.testing.assert_close(m[0, 0, 1], m[0, 1, 0], atol=1e-9, rtol=0.0)  # symmetric


def test_calculator_pair_mask_flags_padded() -> None:
    calc = FTagFeatureCalculator()
    pt, eta, phi, energy, mask = _two_jet_pair(m_target=110.0)
    mask[0, 1] = True
    _, pair_mask = calc(pt, eta, phi, energy, mask)
    assert pair_mask[0, 0, 1].item() and pair_mask[0, 1, 0].item() and pair_mask[0, 1, 1].item()
    assert not pair_mask[0, 0, 0].item()


# ===================================================================
# PairwiseFTagEmbedder - construction + per-bin weight
# ===================================================================
def _embedder(quantities, num_heads=2, learnable=True, num_ftag_bins=8) -> PairwiseFTagEmbedder:
    return PairwiseFTagEmbedder(
        quantities=quantities,
        num_heads=num_heads,
        bin_weights_learnable=learnable,
        ftag_mass_mu=110.0,
        ftag_mass_sigma=25.0,
        hidden_dim=16,
        num_ftag_bins=num_ftag_bins,
    )


def test_embedder_param_shapes_and_dtypes() -> None:
    emb = _embedder(["ftag_min", "ftag_prod", "ftag_mass_window"], num_heads=4, num_ftag_bins=8)
    assert emb.bin_logit.shape == (8,)
    assert emb.bin_logit.dtype == torch.float32
    assert emb.mu.dtype == torch.float32 and emb.log_sigma.dtype == torch.float32
    # neutral init: bin_logit = 0 -> every bin weight == sigmoid(0) == 0.5
    torch.testing.assert_close(torch.sigmoid(emb.bin_logit), torch.full((8,), 0.5), atol=1e-6, rtol=0.0)


def test_no_mu_when_mass_window_absent() -> None:
    emb = _embedder(["ftag_min", "ftag_prod"])
    assert not hasattr(emb, "mu") and not hasattr(emb, "log_sigma")


def test_quantile_weight_bin_mapping() -> None:
    """`_quantile_weight` maps bin q (incl -1) to w[q+1]; out-of-range is clamped."""
    emb = _embedder(["ftag_prod"], num_ftag_bins=8)
    for idx, w in [(0, 0.05), (4, 0.95), (7, 0.2)]:
        _set_bin_weight(emb, idx, w)
    q = torch.tensor([[-1.0, 3.0, 6.0, 99.0]])  # -> idx 0, 4, 7, clamp 7
    w = emb._quantile_weight(q)
    torch.testing.assert_close(w[0], torch.tensor([0.05, 0.95, 0.2, 0.2]), atol=1e-5, rtol=0.0)


def test_bin_weights_freeze_when_not_learnable() -> None:
    assert _embedder(["ftag_prod"], learnable=True).bin_logit.requires_grad is True
    assert _embedder(["ftag_prod"], learnable=False).bin_logit.requires_grad is False


def test_embedder_rejects_unknown_quantity() -> None:
    with pytest.raises(ValueError, match="Unknown ftag quantity"):
        _embedder(["ftag_min", "bogus"])


def test_prior_weights_warm_start_bins() -> None:
    """`prior_weights` sets w[bin+1]; bins absent from the map keep the neutral 0.5."""
    emb = PairwiseFTagEmbedder(
        quantities=["ftag_prod"],
        num_heads=1,
        prior_weights={-1: 0.1, 3: 0.9},  # idx 0 -> 0.1, idx 4 -> 0.9
        hidden_dim=8,
        num_ftag_bins=8,
    )
    w = torch.sigmoid(emb.bin_logit)
    torch.testing.assert_close(w[0], torch.tensor(0.1), atol=1e-5, rtol=0.0)
    torch.testing.assert_close(w[4], torch.tensor(0.9), atol=1e-5, rtol=0.0)
    neutral = torch.full((6,), 0.5)
    torch.testing.assert_close(w[[1, 2, 3, 5, 6, 7]], neutral, atol=1e-6, rtol=0.0)


def test_prior_weights_clamp_zero_and_one() -> None:
    """Extreme priors 0 and 1 map to finite logits (sigmoid ~ 0 / ~ 1, never +-inf)."""
    emb = PairwiseFTagEmbedder(
        quantities=["ftag_prod"],
        num_heads=1,
        prior_weights={0: 0.0, 6: 1.0},  # idx 1 -> ~0, idx 7 -> ~1
        hidden_dim=8,
        num_ftag_bins=8,
    )
    assert torch.isfinite(emb.bin_logit).all()
    w = torch.sigmoid(emb.bin_logit)
    assert w[1].item() < 1e-3 and w[7].item() > 1 - 1e-3


def test_prior_weights_out_of_range_raises() -> None:
    with pytest.raises(ValueError, match="out of range"):
        PairwiseFTagEmbedder(quantities=["ftag_prod"], num_heads=1, prior_weights={7: 0.5}, num_ftag_bins=8)


def test_prior_weights_frozen_stay_put() -> None:
    """A frozen prior is a fixed flavor map - the per-bin weights get no gradient."""
    emb = PairwiseFTagEmbedder(
        quantities=["ftag_prod"],
        num_heads=1,
        bin_weights_learnable=False,
        prior_weights={3: 0.9},
        hidden_dim=8,
        num_ftag_bins=8,
    )
    assert emb.bin_logit.requires_grad is False
    mask = torch.zeros(1, 2, dtype=torch.bool)
    emb(torch.tensor([[3.0, 3.0]]), None, mask).sum().backward()
    assert emb.bin_logit.grad is None


def test_zero_bins_force_exact_zero() -> None:
    """`zero_bins` makes those bins' weight exactly 0; other bins keep their value."""
    emb = PairwiseFTagEmbedder(
        quantities=["ftag_prod"],
        num_heads=1,
        prior_weights={3: 0.9},  # overridden by zero only if listed, kept otherwise
        zero_bins=[-1, 0],  # idx 0, 1
        hidden_dim=8,
        num_ftag_bins=8,
    )
    torch.testing.assert_close(emb.bin_active, torch.tensor([0.0, 0.0, 1, 1, 1, 1, 1, 1]), atol=0.0, rtol=0.0)
    w = emb._quantile_weight(torch.tensor([[-1.0, 0.0, 3.0]]))[0]
    assert w[0].item() == 0.0 and w[1].item() == 0.0  # zeroed bins
    torch.testing.assert_close(w[2], torch.tensor(0.9), atol=1e-5, rtol=0.0)  # bin 3 untouched


def test_zero_bins_kill_pairs_touching_them() -> None:
    """Any pair with a zeroed-bin jet contributes 0 to ftag_min / ftag_prod."""
    emb = PairwiseFTagEmbedder(
        quantities=["ftag_min", "ftag_prod"], num_heads=1, zero_bins=[-1], hidden_dim=8, num_ftag_bins=8
    )
    _set_bin_weight(emb, 4, 0.9)  # bin 3 charm
    mask = torch.zeros(1, 2, dtype=torch.bool)
    x = emb._pair_quantities(torch.tensor([[3.0, -1.0]]), None, mask)  # (1,2,2,2)
    # pair (bin3, untagged): both ftag_min and ftag_prod are 0 because w[untagged] == 0
    assert x[0, 0, 1, 0].item() == 0.0 and x[0, 0, 1, 1].item() == 0.0
    # the bin3-bin3 self pair is unaffected: ftag_min (ch0) = min(0.9, 0.9), ftag_prod (ch1) = 0.9 * 0.9
    torch.testing.assert_close(x[0, 0, 0, 0], torch.tensor(0.9), atol=1e-5, rtol=0.0)
    torch.testing.assert_close(x[0, 0, 0, 1], torch.tensor(0.81), atol=1e-5, rtol=0.0)


def test_zero_bins_frozen_no_gradient() -> None:
    """The 0 multiply blocks the gradient to a zeroed bin's logit (hard frozen)."""
    emb = PairwiseFTagEmbedder(quantities=["ftag_prod"], num_heads=1, zero_bins=[-1], hidden_dim=8, num_ftag_bins=8)
    mask = torch.zeros(1, 2, dtype=torch.bool)
    emb(torch.tensor([[-1.0, 3.0]]), None, mask).sum().backward()
    # bin_logit[0] (the zeroed bin) receives exactly zero gradient
    assert emb.bin_logit.grad[0].item() == 0.0


def test_zero_bins_out_of_range_raises() -> None:
    with pytest.raises(ValueError, match="out of range"):
        PairwiseFTagEmbedder(quantities=["ftag_prod"], num_heads=1, zero_bins=[7], num_ftag_bins=8)


def test_zero_bins_buffer_non_persistent() -> None:
    """`bin_active` is config-derived, not part of the checkpoint."""
    emb = PairwiseFTagEmbedder(quantities=["ftag_prod"], num_heads=1, zero_bins=[-1], num_ftag_bins=8)
    assert "bin_active" not in emb.state_dict()


# ===================================================================
# PairwiseFTagEmbedder - the per-pair quantities
# ===================================================================
def test_pair_quantities_min_and_prod() -> None:
    emb = _embedder(["ftag_min", "ftag_prod"], num_ftag_bins=8)
    _set_bin_weight(emb, 4, 0.9)  # bin 3
    _set_bin_weight(emb, 7, 0.2)  # bin 6
    mask = torch.zeros(1, 2, dtype=torch.bool)
    x = emb._pair_quantities(torch.tensor([[3.0, 6.0]]), None, mask)  # (1,2,2,2)
    assert x.shape == (1, 2, 2, 2)
    # ftag_min (channel 0) = min(0.9, 0.2); ftag_prod (channel 1) = 0.9*0.2
    torch.testing.assert_close(x[0, 0, 1, 0], torch.tensor(0.2), atol=1e-5, rtol=0.0)
    torch.testing.assert_close(x[0, 0, 1, 1], torch.tensor(0.9 * 0.2), atol=1e-5, rtol=0.0)


def test_pair_quantities_mass_window_peak_and_falloff() -> None:
    """ftag_mass_window = (w_i*w_j) * exp(-((m-mu)^2)/(2 sigma^2)); peak at m=mu, exp(-0.5) at m=mu+-sigma."""
    mu, sigma = 110.0, 25.0
    emb = PairwiseFTagEmbedder(
        quantities=["ftag_mass_window"],
        num_heads=1,
        ftag_mass_mu=mu,
        ftag_mass_sigma=sigma,
        hidden_dim=8,
        num_ftag_bins=8,
    )
    for idx in range(8):
        _set_bin_weight(emb, idx, 1.0 - 1e-6)  # g ~ 1
    mask = torch.zeros(1, 2, dtype=torch.bool)
    q = torch.tensor([[3.0, 3.0]])
    peak = emb._pair_quantities(q, torch.full((1, 2, 2), float(mu)), mask)[0, 0, 1, 0]
    torch.testing.assert_close(peak, torch.tensor(1.0), atol=1e-3, rtol=0.0)
    off = emb._pair_quantities(q, torch.full((1, 2, 2), float(mu + sigma)), mask)[0, 0, 1, 0]
    torch.testing.assert_close(off, torch.tensor(math.exp(-0.5)), atol=1e-3, rtol=0.0)


def test_pair_quantities_mass_window_gated_by_weight() -> None:
    """A low-weight jet suppresses the window even at the mass peak (charm gate g = w_i*w_j)."""
    emb = _embedder(["ftag_mass_window"], num_heads=1)
    _set_bin_weight(emb, 4, 0.9)  # bin 3
    _set_bin_weight(emb, 0, 0.02)  # bin -1 (untagged)
    mask = torch.zeros(1, 2, dtype=torch.bool)
    x = emb._pair_quantities(torch.tensor([[3.0, -1.0]]), torch.full((1, 2, 2), 110.0), mask)
    torch.testing.assert_close(x[0, 0, 1, 0], torch.tensor(0.9 * 0.02), atol=1e-5, rtol=0.0)


# ===================================================================
# PairwiseFTagEmbedder - forward
# ===================================================================
def test_forward_shape_and_masked_pairs_zero() -> None:
    emb = _embedder(["ftag_min", "ftag_prod", "ftag_mass_window"], num_heads=3)
    mask = torch.zeros(1, 2, dtype=torch.bool)
    mask[0, 1] = True
    bias = emb(torch.tensor([[3.0, 3.0]]), torch.full((1, 2, 2), 110.0), mask)
    assert bias.shape == (1, 3, 2, 2)
    assert torch.isfinite(bias).all()
    assert bias[0, :, 0, 1].abs().max().item() == 0.0
    assert bias[0, :, 1, 0].abs().max().item() == 0.0
    assert bias[0, :, 1, 1].abs().max().item() == 0.0


def test_forward_none_quantile_is_zero_bias() -> None:
    emb = _embedder(["ftag_min", "ftag_prod"], num_heads=2)
    mask = torch.zeros(1, 2, dtype=torch.bool)
    bias = emb(None, None, mask)
    assert bias.shape == (1, 2, 2, 2)
    assert (bias == 0.0).all()


def test_learnability_all_params_get_grads() -> None:
    emb = _embedder(["ftag_min", "ftag_prod", "ftag_mass_window"], num_heads=2)
    mask = torch.zeros(1, 2, dtype=torch.bool)
    m = torch.full((1, 2, 2), 110.0 + 25.0)  # off-peak so mu/sigma get gradient
    emb(torch.tensor([[3.0, 2.0]]), m, mask).sum().backward()
    assert emb.bin_logit.grad is not None and emb.bin_logit.grad.abs().sum().item() > 0.0
    assert emb.mu.grad is not None and emb.mu.grad.abs().item() > 0.0
    assert emb.log_sigma.grad is not None and emb.log_sigma.grad.abs().item() > 0.0
    head_w = emb.embed[-1].weight
    assert head_w.grad is not None and head_w.grad.abs().sum().item() > 0.0


# ===================================================================
# FTagConfig + parser
# ===================================================================
def _ftag_backbone_cfg(ftag: dict | None) -> dict:
    pa: dict = {
        "modalities": [
            {
                "modality": "jet",
                "pt": "jet_pt",
                "eta": "jet_eta",
                "phi": "jet_phi",
                "energy": "jet_e",
                "quantities": ["delta_r", "m2"],
            }
        ]
    }
    if ftag is not None:
        pa["ftag"] = ftag
    return {"particle_attention": pa}


def test_ftag_config_absent_by_default() -> None:
    cfg = build_particle_attention(_ftag_backbone_cfg(None), {"jet": {}})
    assert cfg is not None
    assert cfg.ftag_config is None


def test_ftag_config_requires_flavor() -> None:
    with pytest.raises(ValueError, match="requires a `flavor` column"):
        build_particle_attention(_ftag_backbone_cfg({"modalities": ["jet"]}), {"jet": {}})


def test_ftag_config_parsed() -> None:
    cfg = build_particle_attention(
        _ftag_backbone_cfg(
            {
                "flavor": "jet_ftag_quantile",
                "ftag_mass_mu": 125.0,
                "ftag_mass_sigma": 15.0,
                "quantities": ["ftag_min", "ftag_mass_window"],
                "modalities": ["jet"],
                "bin_weights_learnable": False,
                "hidden_dim": 64,
                "ftag_num_bins": 7,
            }
        ),
        {"jet": {}},
    )
    assert cfg is not None
    ft = cfg.ftag_config
    assert ft is not None
    assert ft.flavor == "jet_ftag_quantile"
    assert ft.ftag_mass_mu == 125.0 and ft.ftag_mass_sigma == 15.0
    assert ft.quantities == ("ftag_min", "ftag_mass_window")
    assert ft.modalities == ("jet",)
    assert ft.bin_weights_learnable is False
    assert ft.hidden_dim == 64 and ft.ftag_num_bins == 7
    # flavor lives only on the ftag config - not on the modality spec
    assert not hasattr(cfg.as_dict()["jet"], "flavor")


def test_ftag_config_defaults() -> None:
    cfg = build_particle_attention(_ftag_backbone_cfg({"flavor": "jet_ftag_quantile"}), {"jet": {}})
    assert cfg is not None
    ft = cfg.ftag_config
    assert ft is not None
    assert ft.quantities == FTAG_QUANTITIES
    assert ft.ftag_mass_mu == 110.0 and ft.ftag_mass_sigma == 25.0
    assert ft.bin_weights_learnable is True and ft.ftag_num_bins == 8 and ft.modalities is None


def test_ftag_config_unknown_quantity_raises() -> None:
    with pytest.raises(ValueError, match="unknown quantities"):
        build_particle_attention(
            _ftag_backbone_cfg({"flavor": "jet_ftag_quantile", "quantities": ["bogus"]}), {"jet": {}}
        )


def test_ftag_config_unknown_modality_raises() -> None:
    with pytest.raises(ValueError, match="references unknown modalities"):
        build_particle_attention(
            _ftag_backbone_cfg({"flavor": "jet_ftag_quantile", "modalities": ["nope"]}), {"jet": {}}
        )


def test_ftag_config_parses_prior_weights() -> None:
    cfg = build_particle_attention(
        _ftag_backbone_cfg({"flavor": "jet_ftag_quantile", "prior_weights": {-1: 0.05, 3: 0.9, 6: 0.1}}),
        {"jet": {}},
    )
    assert cfg is not None and cfg.ftag_config is not None
    assert cfg.ftag_config.prior_weights == {-1: 0.05, 3: 0.9, 6: 0.1}


def test_ftag_config_prior_weights_default_none() -> None:
    cfg = build_particle_attention(_ftag_backbone_cfg({"flavor": "jet_ftag_quantile"}), {"jet": {}})
    assert cfg is not None and cfg.ftag_config is not None
    assert cfg.ftag_config.prior_weights is None


def test_ftag_config_prior_weights_bad_bin_raises() -> None:
    with pytest.raises(ValueError, match="out of range"):
        build_particle_attention(
            _ftag_backbone_cfg({"flavor": "jet_ftag_quantile", "prior_weights": {9: 0.5}}), {"jet": {}}
        )


def test_ftag_config_prior_weights_bad_weight_raises() -> None:
    with pytest.raises(ValueError, match=r"must be in \[0, 1\]"):
        build_particle_attention(
            _ftag_backbone_cfg({"flavor": "jet_ftag_quantile", "prior_weights": {3: 1.5}}), {"jet": {}}
        )


def test_ftag_config_parses_zero_bins() -> None:
    cfg = build_particle_attention(
        _ftag_backbone_cfg({"flavor": "jet_ftag_quantile", "zero_bins": [-1, 0]}), {"jet": {}}
    )
    assert cfg is not None and cfg.ftag_config is not None
    assert cfg.ftag_config.zero_bins == (-1, 0)


def test_ftag_config_zero_bins_default_none() -> None:
    cfg = build_particle_attention(_ftag_backbone_cfg({"flavor": "jet_ftag_quantile"}), {"jet": {}})
    assert cfg is not None and cfg.ftag_config is not None
    assert cfg.ftag_config.zero_bins is None


def test_ftag_config_zero_bins_bad_bin_raises() -> None:
    with pytest.raises(ValueError, match="out of range"):
        build_particle_attention(_ftag_backbone_cfg({"flavor": "jet_ftag_quantile", "zero_bins": [9]}), {"jet": {}})


# ===================================================================
# ParticleTransformer wiring + flavor extraction
# ===================================================================
_CAPS = {"jets": 5, "electrons": 2, "muons": 2}
_FIELDS = {"jets": "jet", "electrons": "el", "muons": "mu"}


def _make_particle_embedder(short: str, dim: int) -> ParticleEmbedder:
    fields = [FieldSpec(name=f"{short}_{f}", kind="continuous", transform="none") for f in ("pt", "eta", "phi", "e")]
    return ParticleEmbedder(fields=fields, dim=dim, modality_name=short)


def _make_model(*, with_ftag: bool, ftag_flavor: str | None = "jet_ftag_quantile", dim: int = 16, heads: int = 2):
    embedders = {name: _make_particle_embedder(short, dim) for name, short in _FIELDS.items()}
    composer = Composer(
        embedders=embedders,
        dim=dim,
        expected_max_tokens=dict(_CAPS),
        add_cls=True,
        n_registers=0,
        needs_kinematics=False,
    )
    specs = [
        ParticleFeatureSpec(
            object_name=n,
            pt=f"{s}_pt",
            eta=f"{s}_eta",
            phi=f"{s}_phi",
            energy=f"{s}_e",
            quantities=("delta_r", "kt", "z", "m2"),
        )
        for n, s in _FIELDS.items()
    ]
    ftag_config = FTagConfig(flavor=ftag_flavor, modalities=("jets",)) if with_ftag else None
    pa = ParticleAttentionConfig(specs=specs, ftag_config=ftag_config, per_layer_bias=False)
    blk = AttentionBlockConfig(
        embedding_dim=dim,
        heads=heads,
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
    model = ParticleTransformer(
        attn_config=AttentionEncoderConfig(block=blk, depth=1),
        tasks=[ClassificationTask(n_classes=3)],
        model_config=ParticleTransformerConfig(particle_attention=pa),
        composer=composer,
        stream_fuser=None,
        use_varlen=False,
        modality_dropout_p=0.0,
    )
    model.eval()
    return model


def test_model_builds_ftag_modules_and_gate() -> None:
    model = _make_model(with_ftag=True, heads=2)
    assert model._has_ftag is True
    assert hasattr(model, "ftag_pairwise_bias") and hasattr(model, "ftag_calculator")
    assert model._ftag_flavor_col == "jet_ftag_quantile"
    assert model._ftag_flavor_modalities == {"jets"}
    names = [s.object_name for s in model._particle_attention_specs]
    expected = torch.zeros(len(names), dtype=torch.bool)
    expected[names.index("jets")] = True
    assert torch.equal(model._ftag_modality_mask, expected)
    assert any("ftag_pairwise_bias.bin_logit" in n for n, _ in model.named_parameters())


def test_model_ftag_absent_when_unconfigured() -> None:
    model = _make_model(with_ftag=False)
    assert model._has_ftag is False
    assert not hasattr(model, "ftag_pairwise_bias")
    assert model._ftag_flavor_col is None


def test_model_ftag_requires_flavor_in_config() -> None:
    with pytest.raises(ValueError, match="requires a `flavor` column"):
        _make_model(with_ftag=True, ftag_flavor=None)


def test_extraction_reads_flavor_from_ftag_config() -> None:
    """kin[6] carries the ftag flavor column for the gated jet modality, untagged sentinel -1 elsewhere."""
    model = _make_model(with_ftag=True)
    B = 2
    batch: dict[str, dict[str, torch.Tensor]] = {}
    for name, short in _FIELDS.items():
        cap = _CAPS[name]
        batch[name] = {
            f"{short}_pt": torch.rand(B, cap) * 100 + 1.0,
            f"{short}_eta": torch.randn(B, cap),
            f"{short}_phi": torch.rand(B, cap) * 2 * PI - PI,
            f"{short}_e": torch.rand(B, cap) * 100 + 1.0,
            "valid": torch.ones(B, cap, dtype=torch.bool),
        }
    batch["jets"]["jet_ftag_quantile"] = torch.full((B, _CAPS["jets"]), 3.0)  # gated -> read

    _, _, _, _, invalid, modality_ids, flavor = model._extract_kinematics(batch)
    assert flavor is not None
    jet_idx = model._modality_index["jets"]
    is_jet = modality_ids == jet_idx
    # jet positions carry the quantile (3.0). Non-jet positions carry the untagged sentinel -1.
    torch.testing.assert_close(flavor[is_jet], torch.full_like(flavor[is_jet], 3.0))
    assert (flavor[~is_jet] == -1.0).all()
