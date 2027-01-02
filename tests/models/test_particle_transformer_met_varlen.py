"""Unit test: MET pairwise channels work on packed batches.

MET contributes static symmetric channels to the shared pairwise
embedder (declared per-modality via ``ParticleFeatureSpec.met``).
Construction with configured MET blocks must succeed. The channel
computation runs on the `(B, N)` layout of the packed particles that
``ParticleTransformer._extract_kinematics`` builds.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import torch
from lightning.fabric.utilities import move_data_to_device
from seesawml.models.attention.config import AttentionBlockConfig, AttentionEncoderConfig
from seesawml.models.attention.particle_attention.config import (
    METConfig,
    ParticleAttentionConfig,
    ParticleFeatureSpec,
    ParticleTransformerConfig,
)
from seesawml.models.attention.particle_attention.particle_transformer import ParticleTransformer
from seesawml.models.attention.pooling import PoolingConfig
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.config import FieldSpec
from seesawml.models.embeddings.embedders import EventEmbedder, ParticleEmbedder
from seesawml.models.tasks.classification import ClassificationTask
from seesawml.training.batch import ModalityInputs, SourceBatchView

from tests.models.test_pairwise_features import all_pairs, pair_matrix
from tests.models.test_particle_transformer_varlen import _make_varlen_batch

FIELDS_PER_OBJ = {"jets": "jet", "electrons": "el", "muons": "mu"}


# ---------------------------------------------------------------------------
# Construction helpers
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


def _make_specs(
    *,
    with_met: bool,
    only_modalities: list[str] | None = None,
    **attention: Any,
) -> ParticleAttentionConfig:
    """Build a ParticleAttentionConfig.

    ``only_modalities``: when set, only those modality names get a
    spec - the others become non-participating. Used to exercise
    partial-participation tests.
    """
    if only_modalities is None:
        only_modalities = list(FIELDS_PER_OBJ.keys())

    met_config = (
        METConfig(
            event_modality="events",
            pt="met",
            phi="metphi",
            quantities=("cos_dphi", "sin_dphi", "ln_m_t"),
        )
        if with_met
        else None
    )

    specs = [
        ParticleFeatureSpec(
            object_name=name,
            pt=f"{short}_pt",
            eta=f"{short}_eta",
            phi=f"{short}_phi",
            energy=f"{short}_e",
            quantities=("delta_r", "kt", "z", "m2"),
            met=met_config,  # every participating modality contributes MET pairwise channels
        )
        for name, short in FIELDS_PER_OBJ.items()
        if name in only_modalities
    ]

    return ParticleAttentionConfig(specs=specs, **attention)


def _make_model(
    *,
    with_met: bool,
    only_modalities: list[str] | None = None,
    dim: int = 16,
    heads: int = 2,
    dim_head: int = 8,
    **attention: Any,
) -> ParticleTransformer:
    embedders: dict[str, torch.nn.Module] = {
        name: _make_particle_embedder(short, dim) for name, short in FIELDS_PER_OBJ.items()
    }
    embedders["events"] = _make_events_embedder(dim)

    composer = Composer(embedders=embedders, dim=dim, add_cls=False)

    particle_attention = _make_specs(with_met=with_met, only_modalities=only_modalities, **attention)
    model_config = ParticleTransformerConfig(particle_attention=particle_attention)

    attn_block = AttentionBlockConfig(
        embedding_dim=dim,
        heads=heads,
        dim_head=dim_head,
        attn_dropout=0.0,
        ff_hidden_mult=2,
        ff_dropout=0.0,
        ff_block_variant="SwiGLU",
        norm_type="RMSNorm",
        qk_norm_type="RMSNorm",
    )
    attn_config = AttentionEncoderConfig(block=attn_block, depth=1)

    task = ClassificationTask(n_classes=3)

    model = ParticleTransformer(
        attn_config=attn_config,
        tasks=[task],
        model_config=model_config,
        composer=composer,
        pooling_config=PoolingConfig(kind="cross"),  # its logits read the particles
    )
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_met_varlen_constructs_without_raising() -> None:
    """Construction with MET blocks is allowed.

    The backbone builds the per-particle MET calculator and wires the
    static MET channels into the shared pairwise calculator.
    """
    model = _make_model(with_met=True)
    assert hasattr(model, "met_calculator")
    assert model.pairwise_calculator.met is not None


def test_met_varlen_forward_runs_and_is_finite() -> None:
    """End-to-end varlen forward with MET produces finite logits.

    Drives a 4-event batch through the full packed pipeline: composer ->
    kinematics + varlen MET injection -> encoder with the pair bias -> pool -> head.
    The injection gathers each packed token's MET embedding from the
    per-batch ``max_combined``-wide local layout.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _make_model(with_met=True).to(device)
    batch = _make_varlen_batch(
        jet_lens=[3, 4, 1, 5],
        el_lens=[1, 2, 0, 1],
        mu_lens=[0, 1, 2, 1],
        seed=42,
        with_events=True,
    )
    batch = move_data_to_device(batch, device)

    with torch.no_grad():
        out = model(batch)

    primary = next(iter(out))
    logits = out[primary]
    assert logits.shape == (4, 3)
    assert torch.isfinite(logits).all()


def test_met_varlen_pairwise_channels_run_and_are_finite() -> None:
    """Direct unit test for the MET pairwise channels on varlen (CPU-safe).

    Drives the methods that compute the MET contribution without going
    through the JIT-compiled varlen attention kernel:

      1. ``_extract_kinematics`` lays the packed particles out per event.
      2. ``_compute_met_features`` reads `events['met']/['metphi']`
         and combines with kinematic ``(pt, phi)``.
      3. ``pairwise_calculator`` appends the static MET pair channels
         after the kinematic ones.
    """
    model = _make_model(with_met=True)
    batch = _make_varlen_batch(
        jet_lens=[3, 4, 1, 5],
        el_lens=[1, 2, 0, 1],
        mu_lens=[0, 1, 2, 1],
        seed=42,
        with_events=True,
    )

    kin = model._extract_kinematics([batch])
    B, N = kin.pt.shape
    assert B == 4
    assert N >= 1

    pa = model.particle_attention
    assert pa is not None and pa.met_config is not None
    met_features = model._compute_met_features([batch], kin, pa.met_config, model.met_calculator)
    assert met_features.shape == (B, N, model.met_calculator.feature_dim)
    assert torch.isfinite(met_features).all()

    pairs = all_pairs(B, N)
    pair_features, pair_mask = model.pairwise_calculator(
        kin.pt, kin.eta, kin.phi, kin.energy, kin.invalid, *pairs, met_features=met_features
    )
    # 4 kinematic channels + 2 channels per MET quantity
    assert pair_features.shape == (B * N * (N + 1) // 2, 4 + 2 * model.met_calculator.feature_dim)
    assert torch.isfinite(pair_features).all()
    # masked pairs contribute zero MET channels
    assert (pair_features.masked_fill(pair_mask.unsqueeze(-1), 0.0) == pair_features).all()


def test_one_pass_over_all_sources_reads_the_met_of_each_event() -> None:
    """With the MET pair channels, one pass over sources of different widths gives the logits of a pass per source."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _make_model(with_met=True).to(device)

    views: list[SourceBatchView] = []
    for seed, lens in enumerate([([3, 1, 0], [1, 0, 2], [0, 2, 1]), ([2, 7], [0, 1], [1, 2])]):
        batch = move_data_to_device(_make_varlen_batch(*lens, seed=seed, with_events=True), device)
        y = torch.zeros(len(lens[0]), dtype=torch.long, device=device)
        views.append(SourceBatchView(batch, {"y": y}, seed))

    with torch.no_grad():
        joint = model.forward_sources(views)
        for view, got in zip(views, joint, strict=True):
            for name, want in model(view.inputs).items():
                torch.testing.assert_close(got[name], want, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
@pytest.mark.parametrize("field", ["met", "metphi"])
def test_an_event_without_a_finite_met_does_not_change_the_others(field: str, value: float) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _make_model(with_met=True).to(device)
    lens = [3, 4, 1], [1, 0, 2], [0, 2, 1]
    batch, broken = (move_data_to_device(_make_varlen_batch(*lens, seed=3, with_events=True), device) for _ in range(2))
    broken.modalities["events"].columns[field][1] = value

    with torch.no_grad():
        (logits,), (expected,) = model(broken).values(), model(batch).values()
    torch.testing.assert_close(logits[[0, 2]], expected[[0, 2]], atol=1e-6, rtol=1e-6)
    assert logits.isfinite().all()

    # in training, the batch norm of the pair features mixes the events
    (logits,) = model.train()(broken).values()
    logits.square().sum().backward()
    assert logits.isfinite().all()
    for name, parameter in model.named_parameters():
        assert parameter.grad is None or parameter.grad.isfinite().all(), name


def test_met_unit_scales_the_met_column_into_the_momentum_unit() -> None:
    """A GeV MET with `met_unit: GeV` next to MeV momenta gives the MET features of the same MET in MeV."""
    batch = _make_varlen_batch(jet_lens=[3, 4, 1], el_lens=[1, 0, 2], mu_lens=[0, 2, 1], seed=7, with_events=True)
    events = batch.modalities["events"].columns
    events_mev = ModalityInputs({**events, "met": events["met"] * 1.0e3})
    batch_mev = replace(batch, modalities={**batch.modalities, "events": events_mev})

    in_mev = _make_model(with_met=True, momentum_unit="mev")
    in_gev = _make_model(with_met=True, momentum_unit="mev", met_unit="gev")

    features = []
    for model, model_batch in ((in_mev, batch_mev), (in_gev, batch)):
        pa = model.particle_attention
        assert pa is not None and pa.met_config is not None
        kin = model._extract_kinematics([model_batch])
        features.append(model._compute_met_features([model_batch], kin, pa.met_config, model.met_calculator))

    torch.testing.assert_close(features[1], features[0])

    # without `met_unit` the GeV column would give a smaller m_T, by sqrt(1000)
    kin = in_mev._extract_kinematics([batch])
    assert in_mev.particle_attention is not None and in_mev.particle_attention.met_config is not None
    unscaled = in_mev._compute_met_features([batch], kin, in_mev.particle_attention.met_config, in_mev.met_calculator)
    assert not torch.allclose(unscaled[..., -1], features[0][..., -1])


def test_met_calculator_takes_log_kind_and_kinematics_dtype() -> None:
    """The MET features follow `log_kind` and `kinematics_dtype` of the particle attention, and stay float32."""
    model = _make_model(with_met=True, log_kind="log", kinematics_dtype="float64")
    assert model.met_calculator.log_kind == "log"
    assert model.met_calculator.kinematics_dtype == torch.float64

    batch = _make_varlen_batch(jet_lens=[3, 4], el_lens=[1, 0], mu_lens=[0, 2], seed=3, with_events=True)
    kin = model._extract_kinematics([batch])
    assert model.particle_attention is not None and model.particle_attention.met_config is not None
    features = model._compute_met_features([batch], kin, model.particle_attention.met_config, model.met_calculator)
    assert features.dtype == torch.float32
    assert torch.isfinite(features).all()


def test_partial_participation_varlen_constructs() -> None:
    """Partial participation constructs.

    The kinematics extractor iterates *all* modalities of the combined
    layout, zero-fills non-participating positions,
    and marks them invalid so they contribute zero to the pairwise bias
    and receive no MET injection.
    """
    model = _make_model(with_met=False, only_modalities=["jets"])
    assert [s.object_name for s in model._particle_attention_specs] == ["jets"]


def test_partial_participation_varlen_kinematics_zeroes_non_participating() -> None:
    """Non-participating modalities (no spec) get zero kinematics + invalid=True
    everywhere they appear in the `(B, N)` layout. Participating modalities
    keep their real kinematics.

    This is what zeroes the pairwise bias (the calculator's `pair_mask`
    excludes invalid pairs) and the MET injection (the injector's
    `valid` mask zeros invalid positions). Self-attention QKV still
    sees their tokens via the encoder's normal valid mask, derived
    upstream from the composer - so they still participate in attention,
    just not in particle-specific bias / MET pathways.
    """
    model = _make_model(with_met=False, only_modalities=["jets"])
    batch = _make_varlen_batch(
        jet_lens=[3, 4, 1, 5],
        el_lens=[1, 2, 0, 1],
        mu_lens=[0, 1, 2, 1],
        seed=99,
        with_events=True,
    )

    kin = model._extract_kinematics([batch])
    B, _N = kin.pt.shape
    assert B == 4

    # Participating modality (jets) has index 0 in `_modality_index`;
    # non-participating modalities use a placeholder id that's irrelevant
    # because `invalid=True` zeros their downstream effect.
    jet_idx = model._modality_index["jets"]

    # Every non-invalid position must correspond to a jet - partial
    # participation should only have jet kinematics show up.
    valid_mask = ~kin.invalid
    valid_modalities = kin.modality_ids[valid_mask]
    assert (valid_modalities == jet_idx).all(), "non-jet positions leaked into the kinematics with valid=True"

    # And every event has at least one valid jet position (matching
    # the input jet_lens which are all >0).
    n_valid_per_event = valid_mask.sum(dim=1)
    expected_jets = torch.tensor([3, 4, 1, 5])
    assert torch.equal(n_valid_per_event, expected_jets)


def test_partial_participation_varlen_pair_bias_zero_for_non_participating() -> None:
    """The pairwise calculator returns zero bias for any pair involving a
    non-participating particle (because they're flagged ``invalid=True``).

    Drives the calculator directly with the kinematics tensor produced
    by the extractor and asserts the per-pair mask zeroes mixed and
    non-participating-only pairs.
    """
    model = _make_model(with_met=False, only_modalities=["jets"])
    batch = _make_varlen_batch(
        jet_lens=[2, 3],
        el_lens=[1, 0],
        mu_lens=[0, 2],
        seed=7,
        with_events=True,
    )
    kin = model._extract_kinematics([batch])

    pair_features, pair_mask = pair_matrix(model.pairwise_calculator, kin.pt, kin.eta, kin.phi, kin.energy, kin.invalid)

    # pair_mask is True where either token in the pair is invalid -
    # those pairs must produce zero pair features.
    masked_features = pair_features.masked_fill(pair_mask.unsqueeze(-1), 0.0)
    assert torch.equal(pair_features, masked_features), (
        "pair calculator did not zero invalid pairs - partial participation gating broken"
    )

    # Sanity: at least one pair is masked (we have non-participating
    # particles in the batch); otherwise this test would be vacuous.
    assert pair_mask.any().item()
