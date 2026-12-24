"""Unit tests for :class:`seesawml.models.tasks.auxiliary.EnergyMomentumTask`.

The head is a Gaussian-NLL head over the per-component sum of visible
4-momentum: it emits ``2 * C`` scalars per event, where the first ``C``
are component means ``mu`` and the next ``C`` are pre-softplus widths
``rho``. ``C = 4`` by default (E, px, py, pz) and ``C = 3`` when
``phi_invariant=True`` (E, |pT|, pz).

The targets are computed from the packed per-particle inputs via
``_sum_visible_4momentum`` and compressed via ``_signed_log1p`` before
the loss compares ``mu`` to the log-target.
"""

from __future__ import annotations

import math

import pytest
import torch
from seesawml.models.tasks.auxiliary import (
    EnergyMomentumTask,
    ModalityKinematicSpec,
    _segment_sum,
    _signed_expm1,
    _signed_log1p,
    _sum_visible_4momentum,
)
from seesawml.models.tasks.base import TasksBuilder
from seesawml.registry import TASK_REGISTRY
from seesawml.training.batch import ModalityInputs, ModelInputs

from tests.views import make_view

# Reusable specs for the standard ttHcc layout.
JET_SPEC = ModalityKinematicSpec(modality="jet", pt="jet_pt", eta="jet_eta", phi="jet_phi", energy="jet_e")
EL_MASSLESS_SPEC = ModalityKinematicSpec(modality="el", pt="el_pt", eta="el_eta", phi="el_phi")
EL_SPEC = ModalityKinematicSpec(modality="el", pt="el_pt", eta="el_eta", phi="el_phi", rest_mass=0.000511)


def _one_event(objects: dict[str, dict[str, float]]) -> ModelInputs:
    """One event with one object of each modality in `objects`."""
    modalities: dict[str, ModalityInputs] = {}
    for name, fields in objects.items():
        columns = {field: torch.tensor([value]) for field, value in fields.items()}
        modalities[name] = ModalityInputs(columns, cu_seqlens=torch.tensor([0, 1], dtype=torch.int32))

    return ModelInputs(modalities)


def _single_jet_inputs(pt: float, eta: float, phi: float, energy: float) -> ModelInputs:
    """One event, one jet - easy to hand-check against the analytical 4-momentum."""
    return _one_event({"jet": {"jet_pt": pt, "jet_eta": eta, "jet_phi": phi, "jet_e": energy}})


def _gaussian_pred(mu: torch.Tensor, sigma: float) -> torch.Tensor:
    """Build a `(B, 2*C)` logits tensor with mean=`mu` and width=`sigma` (post-softplus)."""
    # softplus(rho) + sigma_min ~ sigma  =>  rho ~ log(exp(sigma - sigma_min) - 1)
    sigma_min = 1.0e-3
    target_softplus = max(sigma - sigma_min, 1.0e-6)
    rho_value = math.log(math.expm1(target_softplus))
    rho = torch.full_like(mu, rho_value)
    return torch.cat([mu, rho], dim=-1)


def test_energy_momentum_registered() -> None:
    assert "energy_momentum" in TASK_REGISTRY
    assert TASK_REGISTRY["energy_momentum"] is EnergyMomentumTask


def test_output_dim_matches_2c_default() -> None:
    """Default head emits `2 * C` (mu + rho per component); C=4 here."""
    task = EnergyMomentumTask()
    assert task.output_dim == 8


def test_output_dim_phi_invariant_drops_one_component() -> None:
    """`phi_invariant=True` collapses (px, py) -> |pT|, so C=3 -> output_dim=6."""
    task = EnergyMomentumTask(phi_invariant=True)
    assert task.output_dim == 6


def test_head_emits_2c_scalars() -> None:
    task = EnergyMomentumTask()
    head = task.build_head(embedding_dim=8)
    out = head(torch.randn(3, 8))
    assert out.shape == (3, 8)


def test_target_matches_hand_computed_4momentum() -> None:
    pt, eta, phi, e = 100.0, 1.2, 0.5, 200.0
    inputs = _single_jet_inputs(pt, eta, phi, e)

    target = _sum_visible_4momentum(inputs, [JET_SPEC])

    px = pt * math.cos(phi)
    py = pt * math.sin(phi)
    pz = pt * math.sinh(eta)
    expected = torch.tensor([[e, px, py, pz]], dtype=torch.float32)

    assert torch.allclose(target, expected, atol=1e-5)


def test_massless_lepton_uses_pt_cosh_eta_for_energy() -> None:
    """When a modality has no `energy` field and no rest mass, energy is pt*cosh(eta)."""
    pt, eta, phi = 30.0, 0.7, 1.0
    inputs = _one_event({"el": {"el_pt": pt, "el_eta": eta, "el_phi": phi}})
    target = _sum_visible_4momentum(inputs, [EL_MASSLESS_SPEC])
    expected_e = pt * math.cosh(eta)
    assert torch.isclose(target[0, 0], torch.tensor(expected_e), atol=1e-4)


def test_loss_is_log_sigma_when_mu_matches_target() -> None:
    """Gaussian NLL = 0.5 * z^2 + log(sigma). With mu = target_log and sigma=1
    the loss collapses to log(sigma) = 0 (per-component; the mean over
    components is still 0)."""
    inputs = _single_jet_inputs(100.0, 1.2, 0.5, 200.0)
    view = make_view(torch.zeros(1), inputs=inputs)

    task = EnergyMomentumTask(modalities=[JET_SPEC])
    target = _sum_visible_4momentum(inputs, [JET_SPEC])
    target_log = _signed_log1p(target)

    pred = _gaussian_pred(target_log, sigma=1.0)
    loss = task.loss(pred, view)
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-3)


def test_loss_is_positive_when_pred_differs() -> None:
    inputs = _single_jet_inputs(100.0, 1.2, 0.5, 200.0)
    view = make_view(torch.zeros(1), inputs=inputs)
    task = EnergyMomentumTask(modalities=[JET_SPEC])

    bad_pred = torch.zeros(1, 8)  # mu=0 (wrong), rho=0 -> sigma~softplus(0)+eps
    loss = task.loss(bad_pred, view)
    assert loss.item() > 0.0


def test_gradient_flows_through_head() -> None:
    inputs = _single_jet_inputs(100.0, 1.2, 0.5, 200.0)
    view = make_view(torch.zeros(1), inputs=inputs)

    task = EnergyMomentumTask(modalities=[JET_SPEC])
    head = task.build_head(embedding_dim=8)

    repr_ = torch.randn(1, 8, requires_grad=True)
    pred = head(repr_)
    loss = task.loss(pred, view)
    loss.backward()
    assert repr_.grad is not None
    assert repr_.grad.abs().sum().item() > 0.0


def test_metrics_reports_per_component_mae() -> None:
    inputs = _single_jet_inputs(100.0, 1.2, 0.5, 200.0)
    view = make_view(torch.zeros(1), inputs=inputs)
    task = EnergyMomentumTask(modalities=[JET_SPEC])

    pred = torch.zeros(1, 8)
    metrics = task.metrics(pred, view)
    assert {"mae_E", "mae_px", "mae_py", "mae_pz"} <= set(metrics)
    assert {"sigma_E", "sigma_px", "sigma_py", "sigma_pz"} <= set(metrics)
    for v in metrics.values():
        assert v.item() >= 0.0


def test_from_config_parses_lambda() -> None:
    cfg = {
        "kind": "energy_momentum",
        "lambda": 0.3,
        "head": {"n_layers": 2, "hidden_dim": 64, "dropout": 0.1},
    }
    task = EnergyMomentumTask.from_config(cfg)
    assert task.loss_lambda == 0.3


def test_from_config_modalities_explicit_field_names() -> None:
    """``modalities`` entries must spell out pt/eta/phi (and optional energy/rest_mass)."""
    cfg = {
        "kind": "energy_momentum",
        "modalities": [
            {"modality": "jet", "pt": "jet_pt", "eta": "jet_eta", "phi": "jet_phi", "energy": "jet_e"},
            {"modality": "el", "pt": "el_pt", "eta": "el_eta", "phi": "el_phi", "rest_mass": 0.000511},
        ],
    }
    task = EnergyMomentumTask.from_config(cfg)
    assert len(task.modalities) == 2
    assert task.modalities[0] == JET_SPEC
    assert task.modalities[1].rest_mass == 0.000511
    assert task.modalities[1].energy is None


def test_momentum_unit_converts_the_rest_masses_of_the_task() -> None:
    """The default and the configured lepton masses are in GeV, taken to the MeV of the fields with `momentum_unit`."""
    assert EnergyMomentumTask().modalities[1].rest_mass == pytest.approx(0.000511)
    assert EnergyMomentumTask(momentum_unit="MeV").modalities[2].rest_mass == pytest.approx(105.658)
    assert EnergyMomentumTask(momentum_unit="mev").modalities[2].rest_mass == pytest.approx(105.658)

    cfg = {
        "kind": "energy_momentum",
        "momentum_unit": "MeV",
        "modalities": [{"modality": "el", "pt": "el_pt", "eta": "el_eta", "phi": "el_phi", "rest_mass": "default"}],
    }
    assert EnergyMomentumTask.from_config(cfg).modalities[0].rest_mass == pytest.approx(0.511)

    with pytest.raises(ValueError, match="momentum_unit must be one of"):
        EnergyMomentumTask(momentum_unit="keV")


def test_momentum_unit_falls_back_to_the_particle_attention_unit(caplog: pytest.LogCaptureFixture) -> None:
    """The backbone's unit arrives through `shared`, the task's own unit must agree with it."""
    task = EnergyMomentumTask.from_config({"kind": "energy_momentum"}, momentum_unit="MeV")
    assert task.modalities[2].rest_mass == pytest.approx(105.658)
    assert "momentum_unit is not set" not in caplog.text

    same = EnergyMomentumTask.from_config({"kind": "energy_momentum", "momentum_unit": "mev"}, momentum_unit="MeV")
    assert same.modalities[2].rest_mass == pytest.approx(105.658)

    with pytest.raises(ValueError, match=r"differs from particle_attention.momentum_unit"):
        EnergyMomentumTask.from_config({"kind": "energy_momentum", "momentum_unit": "GeV"}, momentum_unit="MeV")


def test_momentum_unit_set_nowhere_is_gev_and_warns(caplog: pytest.LogCaptureFixture) -> None:
    """A null unit counts as not set, as it does in `particle_attention`."""
    task = EnergyMomentumTask.from_config({"kind": "energy_momentum", "momentum_unit": None})
    assert task.modalities[2].rest_mass == pytest.approx(0.105658)
    assert "momentum_unit is not set" in caplog.text


def test_from_config_rejects_unknown_keys() -> None:
    """A misspelled key, here `momentum_units`, must not be dropped silently."""
    with pytest.raises(ValueError, match=r"unknown config keys \['momentum_units'\]"):
        EnergyMomentumTask.from_config({"kind": "energy_momentum", "momentum_units": "MeV"})


def test_from_config_modalities_missing_required_key_raises() -> None:
    """Bad config (missing ``pt``) must fail loudly with an actionable message."""
    cfg = {
        "kind": "energy_momentum",
        "modalities": [{"modality": "jet", "eta": "jet_eta", "phi": "jet_phi"}],
    }
    with pytest.raises(ValueError, match="missing required keys"):
        EnergyMomentumTask.from_config(cfg)


def test_default_modalities_include_jets_and_leptons() -> None:
    """Default specs cover jets + electrons + muons. Lepton specs use the
    ``"default"`` rest-mass sentinel which resolves to the value in
    :data:`DEFAULT_PARTICLE_MASSES` at construction time.
    """
    task = EnergyMomentumTask()
    names = [m.modality for m in task.modalities]
    assert names == ["jet", "el", "mu"]
    el_spec = task.modalities[1]
    mu_spec = task.modalities[2]
    assert el_spec.rest_mass == pytest.approx(0.000511)
    assert mu_spec.rest_mass == pytest.approx(0.105658)


def test_modality_kinematic_spec_uses_custom_field_names() -> None:
    """Field names are taken verbatim - no `f"{short}_pt"` inference."""
    spec = ModalityKinematicSpec(modality="myobj", pt="my_pT", eta="my_ETA", phi="my_PHI", energy="my_E")
    inputs = _one_event({"myobj": {"my_pT": 50.0, "my_ETA": 0.0, "my_PHI": 0.0, "my_E": 60.0}})
    target = _sum_visible_4momentum(inputs, [spec])
    assert target[0, 0].item() == pytest.approx(60.0)
    assert target[0, 1].item() == pytest.approx(50.0)


def test_builder_via_registry() -> None:
    task = TasksBuilder([{"name": "energy_momentum"}]).build()[0]
    assert isinstance(task, EnergyMomentumTask)


def test_signed_log1p_inverts_with_signed_expm1() -> None:
    """Round-trip the log compression to confirm the metrics inversion."""
    x = torch.tensor([0.0, 1.5, -1.5, 100.0, -100.0, 0.001, -0.001])
    assert torch.allclose(_signed_expm1(_signed_log1p(x)), x, atol=1e-5)


def test_metrics_report_zero_mae_when_mu_matches_log_target() -> None:
    """Metrics MAE on each physical component is zero when ``mu == signed_log1p(target)``
    (regardless of rho)."""
    inputs = _single_jet_inputs(100.0, 1.2, 0.5, 200.0)
    view = make_view(torch.zeros(1), inputs=inputs)
    task = EnergyMomentumTask(modalities=[JET_SPEC])

    target = _sum_visible_4momentum(inputs, [JET_SPEC])
    mu = _signed_log1p(target)
    pred = _gaussian_pred(mu, sigma=1.0)

    metrics = task.metrics(pred, view)
    for k in ("mae_E", "mae_px", "mae_py", "mae_pz"):
        assert metrics[k].item() == pytest.approx(0.0, abs=1e-3)


def test_multiple_modalities_summed_correctly() -> None:
    """Jets + leptons sum independently, then add."""
    inputs = _one_event(
        {
            "jet": {"jet_pt": 100.0, "jet_eta": 0.0, "jet_phi": 0.0, "jet_e": 100.0},
            "el": {"el_pt": 30.0, "el_eta": 0.0, "el_phi": math.pi},
        }
    )
    target = _sum_visible_4momentum(inputs, [JET_SPEC, EL_SPEC])
    # E = 100 + sqrt(30^2 + 0.000511^2) ~= 130
    # px = 100 - 30 = 70 (electron at phi=pi has px=-30, jet at phi=0 has px=100)
    # py = 0
    # pz = 0
    assert target[0, 0].item() == pytest.approx(130.0, abs=1e-3)
    assert target[0, 1].item() == pytest.approx(70.0, abs=1e-3)
    assert target[0, 2].item() == pytest.approx(0.0, abs=1e-4)
    assert target[0, 3].item() == pytest.approx(0.0, abs=1e-4)


def test_sum_visible_4momentum_missing_cu_seqlens_raises() -> None:
    """Inputs without cu_seqlens cannot be reduced per event - must raise."""
    columns = {
        "jet_pt": torch.tensor([100.0, 50.0]),
        "jet_eta": torch.tensor([0.0, 1.0]),
        "jet_phi": torch.tensor([0.0, math.pi / 2]),
        "jet_e": torch.tensor([120.0, 80.0]),
    }
    inputs = ModelInputs({"jet": ModalityInputs(columns)})
    with pytest.raises(RuntimeError, match="cu_seqlens"):
        _sum_visible_4momentum(inputs, [JET_SPEC])


def test_the_target_is_the_sum_over_the_objects_of_each_event() -> None:
    """Against a loop over the objects, with events that have no jets, no electrons, or neither."""
    torch.manual_seed(0)
    lengths = {"jet": [2, 0, 3, 0], "el": [1, 2, 0, 0]}
    modalities: dict[str, ModalityInputs] = {}
    for name, counts in lengths.items():
        n = sum(counts)
        columns = {
            f"{name}_pt": torch.rand(n) * 100 + 10,
            f"{name}_eta": torch.randn(n),
            f"{name}_phi": torch.rand(n) * 6.28 - 3.14,
        }
        modalities[name] = ModalityInputs(columns, torch.tensor([0, *counts], dtype=torch.int32).cumsum(0))

    modalities["jet"].columns["jet_e"] = torch.rand(5) * 200 + 20

    expected = torch.zeros(4, 4, dtype=torch.float64)
    for name, spec in (("jet", JET_SPEC), ("el", EL_SPEC)):
        columns = modalities[name].columns
        culens = modalities[name].cu_seqlens
        assert culens is not None
        cu = culens.tolist()
        for event in range(4):
            for i in range(cu[event], cu[event + 1]):
                pt, eta, phi = (float(columns[field][i]) for field in (spec.pt, spec.eta, spec.phi))
                if spec.energy is not None:
                    energy = float(columns[spec.energy][i])
                else:
                    energy = math.hypot(pt * math.cosh(eta), spec.rest_mass or 0.0)

                momentum = [energy, pt * math.cos(phi), pt * math.sin(phi), pt * math.sinh(eta)]
                expected[event] += torch.tensor(momentum, dtype=torch.float64)

    target = _sum_visible_4momentum(ModelInputs(modalities), [JET_SPEC, EL_SPEC])
    torch.testing.assert_close(target, expected.float())


def test_segment_sum_gives_each_event_the_sum_of_its_values() -> None:
    """The second event has no values, so its sum is 0. The last row is filler, which no event gets."""
    cu_seqlens = torch.tensor([0, 2, 2, 4], dtype=torch.int32)

    out = _segment_sum(torch.tensor([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0], [5.0, 50.0]]), cu_seqlens)

    torch.testing.assert_close(out, torch.tensor([[3.0, 30.0], [0.0, 0.0], [7.0, 70.0]]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_segment_sum_does_not_sync_the_host() -> None:
    """The target is built on every training step, where a host sync stalls the GPU."""
    values = torch.arange(4.0, device="cuda").unsqueeze(1)
    cu_seqlens = torch.tensor([0, 2, 2, 4], dtype=torch.int32, device="cuda")

    torch.cuda.set_sync_debug_mode("error")
    try:
        out = _segment_sum(values, cu_seqlens)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    torch.testing.assert_close(out.cpu(), torch.tensor([[1.0], [0.0], [5.0]]))
