"""Tests for the static flavor-tag (ftag) pairwise channels.

Covers the static `build_ftag_bin_weights` table, the `FTagPairwiseFeatures`
channel builder (per-bin quantile weight, the ftag_min / ftag_prod /
ftag_mass_window channels), their integration into the no-grad
`PairwiseFeaturesCalculator`, the per-modality `FTagConfig` parser, and the
`ParticleTransformer` wiring (shared embedder channels, gate buffer, and the
flavor column read from the per-modality spec into the kinematics).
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
    FTagPairwiseFeatures,
    build_ftag_bin_weights,
)
from seesawml.models.attention.particle_attention.pairwise_features import PairwiseFeaturesCalculator
from seesawml.models.attention.particle_attention.particle_transformer import ParticleTransformer
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.config import FieldSpec
from seesawml.models.embeddings.embedders import ParticleEmbedder
from seesawml.models.tasks.classification import ClassificationTask

PI = math.pi


def _two_jet_pair(m_target: float) -> tuple:
    """Back-to-back massless di-jet with invariant mass `m_target` GeV (pt = m/2, opposite phi)."""
    half = m_target / 2.0
    pt = torch.tensor([[half, half]])
    eta = torch.tensor([[0.0, 0.0]])
    phi = torch.tensor([[0.0, PI]])
    energy = pt * torch.cosh(eta)
    mask = torch.zeros(1, 2, dtype=torch.bool)
    return pt, eta, phi, energy, mask


# ===================================================================
# build_ftag_bin_weights - the static per-bin table
# ===================================================================
def test_bin_weights_default_neutral() -> None:
    w = build_ftag_bin_weights(8)
    torch.testing.assert_close(w, torch.full((8,), 0.5), atol=0.0, rtol=0.0)


def test_bin_weights_prior_overrides_bins() -> None:
    """`prior_weights` sets w[bin+1]; bins absent from the map keep the neutral 0.5."""
    w = build_ftag_bin_weights(8, prior_weights={-1: 0.1, 3: 0.9})  # idx 0 -> 0.1, idx 4 -> 0.9
    torch.testing.assert_close(w[0], torch.tensor(0.1), atol=1e-6, rtol=0.0)
    torch.testing.assert_close(w[4], torch.tensor(0.9), atol=1e-6, rtol=0.0)
    neutral = torch.full((6,), 0.5)
    torch.testing.assert_close(w[[1, 2, 3, 5, 6, 7]], neutral, atol=0.0, rtol=0.0)


def test_bin_weights_extreme_priors_exact() -> None:
    """Static weights take 0 and 1 exactly - no logit clamping involved."""
    w = build_ftag_bin_weights(8, prior_weights={0: 0.0, 6: 1.0})  # idx 1, idx 7
    assert w[1].item() == 0.0 and w[7].item() == 1.0


def test_bin_weights_zero_bins_force_exact_zero() -> None:
    """`zero_bins` makes those bins' weight exactly 0; other bins keep their value."""
    w = build_ftag_bin_weights(8, prior_weights={3: 0.9}, zero_bins=[-1, 0])  # zero idx 0, 1
    assert w[0].item() == 0.0 and w[1].item() == 0.0
    torch.testing.assert_close(w[4], torch.tensor(0.9), atol=1e-6, rtol=0.0)


def test_bin_weights_zero_bins_win_over_prior() -> None:
    w = build_ftag_bin_weights(8, prior_weights={3: 0.9}, zero_bins=[3])
    assert w[4].item() == 0.0


def test_bin_weights_prior_out_of_range_raises() -> None:
    with pytest.raises(ValueError, match="out of range"):
        build_ftag_bin_weights(8, prior_weights={7: 0.5})


def test_bin_weights_prior_bad_weight_raises() -> None:
    with pytest.raises(ValueError, match=r"must be in \[0, 1\]"):
        build_ftag_bin_weights(8, prior_weights={3: 1.5})


def test_bin_weights_zero_bins_out_of_range_raises() -> None:
    with pytest.raises(ValueError, match="out of range"):
        build_ftag_bin_weights(8, zero_bins=[7])


# ===================================================================
# FTagPairwiseFeatures - construction + per-bin weight
# ===================================================================
def _features(quantities, num_bins=8, prior_weights=None, zero_bins=None) -> FTagPairwiseFeatures:
    return FTagPairwiseFeatures(
        quantities=quantities,
        num_bins=num_bins,
        prior_weights=prior_weights,
        zero_bins=zero_bins,
        mass_mu=110.0,
        mass_sigma=25.0,
    )


def test_features_have_no_learnable_parameters() -> None:
    ft = _features(["ftag_min", "ftag_prod", "ftag_mass_window"])
    assert sum(p.numel() for p in ft.parameters()) == 0


def test_features_channel_names_and_needs_mass() -> None:
    ft = _features(["ftag_min", "ftag_mass_window"])
    assert ft.channel_names == ("ftag_min", "ftag_mass_window")
    assert ft.needs_mass is True
    assert _features(["ftag_min", "ftag_prod"]).needs_mass is False


def test_features_rejects_unknown_quantity() -> None:
    with pytest.raises(ValueError, match="Unknown ftag quantity"):
        _features(["ftag_min", "bogus"])


def test_features_rejects_empty_quantities() -> None:
    with pytest.raises(ValueError, match="must be non-empty"):
        _features([])


def test_features_rejects_bad_sigma() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        FTagPairwiseFeatures(quantities=["ftag_mass_window"], mass_sigma=0.0)


def test_quantile_weight_bin_mapping() -> None:
    """`quantile_weight` maps bin q (incl -1) to w[q+1]; out-of-range is clamped."""
    ft = _features(["ftag_prod"], prior_weights={-1: 0.05, 3: 0.95, 6: 0.2})
    q = torch.tensor([[-1.0, 3.0, 6.0, 99.0]])  # -> idx 0, 4, 7, clamp 7
    w = ft.quantile_weight(q)
    torch.testing.assert_close(w[0], torch.tensor([0.05, 0.95, 0.2, 0.2]), atol=1e-6, rtol=0.0)


def test_bin_weights_buffer_non_persistent() -> None:
    """`bin_weights` is config-derived, not part of the checkpoint."""
    ft = _features(["ftag_prod"], zero_bins=[-1])
    assert "bin_weights" not in ft.state_dict()


# ===================================================================
# FTagPairwiseFeatures - the per-pair channels
# ===================================================================
def test_pair_channels_min_and_prod() -> None:
    ft = _features(["ftag_min", "ftag_prod"], prior_weights={3: 0.9, 6: 0.2})
    w = ft.quantile_weight(torch.tensor([[3.0, 6.0]]))
    w_i, w_j = w.unsqueeze(2), w.unsqueeze(1)
    ch = ft.pair_channels(w_i, w_j)
    assert len(ch) == 2
    # ftag_min (channel 0) = min(0.9, 0.2); ftag_prod (channel 1) = 0.9*0.2
    torch.testing.assert_close(ch[0][0, 0, 1], torch.tensor(0.2), atol=1e-6, rtol=0.0)
    torch.testing.assert_close(ch[1][0, 0, 1], torch.tensor(0.9 * 0.2), atol=1e-6, rtol=0.0)


def test_pair_channels_mass_window_peak_and_falloff() -> None:
    """ftag_mass_window = (w_i*w_j) * exp(-((m-mu)^2)/(2 sigma^2)); peak at m=mu, exp(-0.5) at m=mu+-sigma."""
    mu, sigma = 110.0, 25.0
    ft = FTagPairwiseFeatures(
        quantities=["ftag_mass_window"],
        prior_weights={b: 1.0 for b in range(-1, 7)},  # g = 1 everywhere
        mass_mu=mu,
        mass_sigma=sigma,
    )
    w = ft.quantile_weight(torch.tensor([[3.0, 3.0]]))
    w_i, w_j = w.unsqueeze(2), w.unsqueeze(1)
    peak = ft.pair_channels(w_i, w_j, torch.full((1, 2, 2), mu))[0][0, 0, 1]
    torch.testing.assert_close(peak, torch.tensor(1.0), atol=1e-5, rtol=0.0)
    off = ft.pair_channels(w_i, w_j, torch.full((1, 2, 2), mu + sigma))[0][0, 0, 1]
    torch.testing.assert_close(off, torch.tensor(math.exp(-0.5)), atol=1e-5, rtol=0.0)


def test_pair_channels_mass_window_gated_by_weight() -> None:
    """A low-weight jet suppresses the window even at the mass peak (charm gate g = w_i*w_j)."""
    ft = _features(["ftag_mass_window"], prior_weights={3: 0.9, -1: 0.02})
    w = ft.quantile_weight(torch.tensor([[3.0, -1.0]]))
    w_i, w_j = w.unsqueeze(2), w.unsqueeze(1)
    ch = ft.pair_channels(w_i, w_j, torch.full((1, 2, 2), 110.0))[0]
    torch.testing.assert_close(ch[0, 0, 1], torch.tensor(0.9 * 0.02), atol=1e-6, rtol=0.0)


def test_pair_channels_mass_window_without_mass_raises() -> None:
    ft = _features(["ftag_mass_window"])
    w = ft.quantile_weight(torch.tensor([[3.0, 3.0]]))
    with pytest.raises(RuntimeError, match="requires the linear pair mass"):
        ft.pair_channels(w.unsqueeze(2), w.unsqueeze(1), None)


# ===================================================================
# PairwiseFeaturesCalculator integration
# ===================================================================
def _calculator(ftag: FTagPairwiseFeatures) -> PairwiseFeaturesCalculator:
    return PairwiseFeaturesCalculator(quantities=["delta_r"], ftag=ftag)


def test_calculator_appends_ftag_channels_in_order() -> None:
    ft = _features(["ftag_min", "ftag_prod", "ftag_mass_window"])
    calc = _calculator(ft)
    assert calc.active_quantities == ("delta_r", "ftag_min", "ftag_prod", "ftag_mass_window")


def test_calculator_requires_flavor_when_ftag_configured() -> None:
    calc = _calculator(_features(["ftag_min"]))
    pt, eta, phi, energy, mask = _two_jet_pair(110.0)
    with pytest.raises(RuntimeError, match="`flavor` was not passed"):
        calc(pt, eta, phi, energy, mask)


def test_calculator_mass_window_uses_pair_mass() -> None:
    """The mass-window channel peaks for a di-jet at m = mu, computed from the pair kinematics."""
    ft = FTagPairwiseFeatures(
        quantities=["ftag_mass_window"],
        prior_weights={3: 0.9},
        mass_mu=110.0,
        mass_sigma=25.0,
    )
    calc = _calculator(ft)
    pt, eta, phi, energy, mask = _two_jet_pair(m_target=110.0)
    flavor = torch.tensor([[3.0, 3.0]])
    features, _ = calc(pt, eta, phi, energy, mask, flavor=flavor)
    # channel 1 is the mass window: g * exp(0) = 0.9 * 0.9 at the peak
    torch.testing.assert_close(features[0, 0, 1, 1], torch.tensor(0.81), atol=1e-3, rtol=0.0)
    # symmetric
    torch.testing.assert_close(features[0, 0, 1, 1], features[0, 1, 0, 1], atol=1e-6, rtol=0.0)


def test_calculator_zero_bins_kill_pairs_touching_them() -> None:
    """Any pair with a zeroed-bin jet contributes 0 to ftag_min / ftag_prod."""
    ft = _features(["ftag_min", "ftag_prod"], prior_weights={3: 0.9}, zero_bins=[-1])
    calc = _calculator(ft)
    pt, eta, phi, energy, mask = _two_jet_pair(110.0)
    features, _ = calc(pt, eta, phi, energy, mask, flavor=torch.tensor([[3.0, -1.0]]))
    # pair (bin3, untagged): both ftag channels are 0 because w[untagged] == 0
    assert features[0, 0, 1, 1].item() == 0.0 and features[0, 0, 1, 2].item() == 0.0
    # the bin3-bin3 self pair is unaffected: ftag_min = 0.9, ftag_prod = 0.81
    torch.testing.assert_close(features[0, 0, 0, 1], torch.tensor(0.9), atol=1e-6, rtol=0.0)
    torch.testing.assert_close(features[0, 0, 0, 2], torch.tensor(0.81), atol=1e-6, rtol=0.0)


def test_calculator_masked_pairs_zero_ftag_channels() -> None:
    ft = _features(["ftag_min", "ftag_prod"], prior_weights={3: 0.9})
    calc = _calculator(ft)
    pt, eta, phi, energy, mask = _two_jet_pair(110.0)
    mask[0, 1] = True
    features, pair_mask = calc(pt, eta, phi, energy, mask, flavor=torch.tensor([[3.0, 3.0]]))
    assert pair_mask[0, 0, 1].item() and pair_mask[0, 1, 0].item() and pair_mask[0, 1, 1].item()
    assert (features[0, 0, 1, :] == 0.0).all() and (features[0, 1, :, :] == 0.0).all()


def test_calculator_triangular_matches_full_matrix() -> None:
    ft = _features(["ftag_min", "ftag_prod", "ftag_mass_window"], prior_weights={2: 0.85, 3: 0.95})
    calc = PairwiseFeaturesCalculator(quantities=["delta_r", "kt", "z", "m2"], ftag=ft)
    torch.manual_seed(0)
    B, N = 3, 5
    pt = torch.rand(B, N) * 100 + 20
    eta = torch.randn(B, N)
    phi = torch.rand(B, N) * 2 * PI - PI
    energy = pt * torch.cosh(eta) * 1.05
    mask = torch.zeros(B, N, dtype=torch.bool)
    mask[:, -1] = True
    flavor = torch.randint(-1, 7, (B, N)).float()

    f_tri, _ = calc(pt, eta, phi, energy, mask, flavor=flavor)
    calc._force_is_in_onnx_export = True
    f_full, _ = calc(pt, eta, phi, energy, mask, flavor=flavor)
    torch.testing.assert_close(f_tri, f_full, atol=1e-5, rtol=1e-5)


# ===================================================================
# FTagConfig + parser (per-modality block)
# ===================================================================
def _ftag_backbone_cfg(ftag: dict | None) -> dict:
    jet_entry: dict = {
        "modality": "jet",
        "pt": "jet_pt",
        "eta": "jet_eta",
        "phi": "jet_phi",
        "energy": "jet_e",
        "quantities": ["delta_r", "m2"],
    }
    if ftag is not None:
        jet_entry["ftag"] = ftag
    return {"particle_attention": {"modalities": [jet_entry]}}


def test_ftag_config_absent_by_default() -> None:
    cfg = build_particle_attention(_ftag_backbone_cfg(None), {"jet": {}})
    assert cfg is not None
    assert cfg.ftag_config is None


def test_ftag_config_requires_flavor() -> None:
    with pytest.raises(ValueError, match="requires a `flavor`"):
        build_particle_attention(_ftag_backbone_cfg({"quantities": ["ftag_min"]}), {"jet": {}})


def test_ftag_config_parsed() -> None:
    cfg = build_particle_attention(
        _ftag_backbone_cfg(
            {
                "flavor": "jet_ftag_quantile",
                "ftag_mass_mu": 125.0,
                "ftag_mass_sigma": 15.0,
                "quantities": ["ftag_min", "ftag_mass_window"],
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
    assert ft.ftag_num_bins == 7
    # the block lives on the modality spec
    assert cfg.as_dict()["jet"].ftag is ft


def test_ftag_mass_window_follows_the_momentum_unit() -> None:
    """The window is given in GeV and compared with pair masses in the units of the fields."""
    backbone = _ftag_backbone_cfg({"flavor": "jet_ftag_quantile", "ftag_mass_mu": 125.0, "ftag_mass_sigma": 15.0})
    backbone["particle_attention"]["momentum_unit"] = "MeV"
    cfg = build_particle_attention(backbone, {"jet": {}})
    assert cfg is not None
    ft = cfg.ftag_config
    assert ft is not None
    assert ft.ftag_mass_mu == pytest.approx(125.0e3) and ft.ftag_mass_sigma == pytest.approx(15.0e3)


def test_ftag_config_defaults() -> None:
    cfg = build_particle_attention(_ftag_backbone_cfg({"flavor": "jet_ftag_quantile"}), {"jet": {}})
    assert cfg is not None
    ft = cfg.ftag_config
    assert ft is not None
    assert ft.quantities == FTAG_QUANTITIES
    assert ft.ftag_mass_mu == 110.0 and ft.ftag_mass_sigma == 25.0
    assert ft.ftag_num_bins == 8 and ft.prior_weights is None and ft.zero_bins is None


def test_ftag_config_unknown_quantity_raises() -> None:
    with pytest.raises(ValueError, match="unknown quantities"):
        build_particle_attention(
            _ftag_backbone_cfg({"flavor": "jet_ftag_quantile", "quantities": ["bogus"]}), {"jet": {}}
        )


def test_ftag_config_parses_prior_weights() -> None:
    cfg = build_particle_attention(
        _ftag_backbone_cfg({"flavor": "jet_ftag_quantile", "prior_weights": {-1: 0.05, 3: 0.9, 6: 0.1}}),
        {"jet": {}},
    )
    assert cfg is not None and cfg.ftag_config is not None
    assert cfg.ftag_config.prior_weights == {-1: 0.05, 3: 0.9, 6: 0.1}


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


def test_ftag_config_zero_bins_bad_bin_raises() -> None:
    with pytest.raises(ValueError, match="out of range"):
        build_particle_attention(_ftag_backbone_cfg({"flavor": "jet_ftag_quantile", "zero_bins": [9]}), {"jet": {}})


def test_mismatched_ftag_blocks_raise() -> None:
    """Two modalities declaring different ftag settings (beyond `flavor`) is an error."""
    specs = [
        ParticleFeatureSpec(
            object_name="jets",
            pt="jet_pt",
            eta="jet_eta",
            phi="jet_phi",
            energy="jet_e",
            quantities=("delta_r",),
            ftag=FTagConfig(flavor="jet_ftag_quantile", ftag_mass_mu=110.0),
        ),
        ParticleFeatureSpec(
            object_name="fatjets",
            pt="fj_pt",
            eta="fj_eta",
            phi="fj_phi",
            energy="fj_e",
            quantities=("delta_r",),
            ftag=FTagConfig(flavor="fj_ftag_quantile", ftag_mass_mu=125.0),
        ),
    ]
    with pytest.raises(ValueError, match="identically"):
        ParticleAttentionConfig(specs=specs)


def test_ftag_blocks_may_differ_in_flavor_only() -> None:
    specs = [
        ParticleFeatureSpec(
            object_name="jets",
            pt="jet_pt",
            eta="jet_eta",
            phi="jet_phi",
            energy="jet_e",
            quantities=("delta_r",),
            ftag=FTagConfig(flavor="jet_ftag_quantile"),
        ),
        ParticleFeatureSpec(
            object_name="fatjets",
            pt="fj_pt",
            eta="fj_eta",
            phi="fj_phi",
            energy="fj_e",
            quantities=("delta_r",),
            ftag=FTagConfig(flavor="fj_ftag_quantile"),
        ),
    ]
    cfg = ParticleAttentionConfig(specs=specs)
    assert cfg.ftag_config is not None


def test_all_quantities_appends_ftag_channels() -> None:
    cfg = build_particle_attention(
        _ftag_backbone_cfg({"flavor": "jet_ftag_quantile", "quantities": ["ftag_min", "ftag_prod"]}),
        {"jet": {}},
    )
    assert cfg is not None
    assert cfg.kinematic_quantities == ("delta_r", "m2")
    assert cfg.all_quantities == ("delta_r", "m2", "ftag_min", "ftag_prod")
    assert cfg.feature_dim == 4


# ===================================================================
# ParticleTransformer wiring + flavor extraction
# ===================================================================
_CAPS = {"jets": 5, "electrons": 2, "muons": 2}
_FIELDS = {"jets": "jet", "electrons": "el", "muons": "mu"}


def _make_particle_embedder(short: str, dim: int) -> ParticleEmbedder:
    fields = [FieldSpec(name=f"{short}_{f}", kind="continuous", transform="none") for f in ("pt", "eta", "phi", "e")]
    return ParticleEmbedder(fields=fields, dim=dim, modality_name=short)


def _make_model(*, with_ftag: bool, dim: int = 16, heads: int = 2):
    embedders: dict[str, torch.nn.Module] = {
        name: _make_particle_embedder(short, dim) for name, short in _FIELDS.items()
    }
    composer = Composer(
        embedders=embedders,
        dim=dim,
        expected_max_tokens=dict(_CAPS),
        add_cls=True,
        n_registers=0,
        needs_kinematics=False,
    )
    ftag_config = FTagConfig(flavor="jet_ftag_quantile") if with_ftag else None
    specs = [
        ParticleFeatureSpec(
            object_name=n,
            pt=f"{s}_pt",
            eta=f"{s}_eta",
            phi=f"{s}_phi",
            energy=f"{s}_e",
            quantities=("delta_r", "kt", "z", "m2"),
            ftag=ftag_config if n == "jets" else None,
        )
        for n, s in _FIELDS.items()
    ]
    pa = ParticleAttentionConfig(specs=specs)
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
    )
    model.eval()
    return model


def test_model_builds_ftag_channels_and_gate() -> None:
    model = _make_model(with_ftag=True, heads=2)
    assert model._has_ftag is True
    assert model.pairwise_calculator.ftag is not None
    # ftag channels live in the shared embedder - no dedicated ftag parameters anywhere
    assert not any("ftag" in n for n, _ in model.named_parameters())
    # shared embedder consumes kinematic + ftag channels
    expected_channels = ("delta_r", "kt", "z", "m2", *FTAG_QUANTITIES)
    assert model.pairwise_calculator.active_quantities == expected_channels
    # the gate enables ftag channels only for the jet modality
    names = [s.object_name for s in model._particle_attention_specs]
    jet_row = model._quantity_modality_mask[names.index("jets")]
    el_row = model._quantity_modality_mask[names.index("electrons")]
    assert jet_row[4:].all().item() is True
    assert el_row[4:].any().item() is False
    assert el_row[:4].all().item() is True


def test_model_ftag_absent_when_unconfigured() -> None:
    model = _make_model(with_ftag=False)
    assert model._has_ftag is False
    assert model.pairwise_calculator.ftag is None
    assert model.pairwise_calculator.active_quantities == ("delta_r", "kt", "z", "m2")


def test_extraction_reads_flavor_from_modality_spec() -> None:
    """kin[6] carries the ftag flavor column for the jet modality, untagged sentinel -1 elsewhere."""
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

    _, _, _, _, _invalid, modality_ids, flavor = model._extract_kinematics(batch)
    assert flavor is not None
    jet_idx = model._modality_index["jets"]
    is_jet = modality_ids == jet_idx
    # jet positions carry the quantile (3.0). Non-jet positions carry the untagged sentinel -1.
    torch.testing.assert_close(flavor[is_jet], torch.full_like(flavor[is_jet], 3.0))
    assert (flavor[~is_jet] == -1.0).all()


def test_model_forward_with_ftag_runs() -> None:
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
    batch["jets"]["jet_ftag_quantile"] = torch.randint(-1, 7, (B, _CAPS["jets"])).float()

    out = model(batch)
    logits = next(iter(out.values()))
    assert logits.shape == (B, 3)
    assert torch.isfinite(logits).all()
