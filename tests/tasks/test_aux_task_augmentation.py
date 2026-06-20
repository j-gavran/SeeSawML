"""Unit tests for tier-5 augmentation-consistency tasks.

Covers :class:`PtSmearingConsistencyTask` and
:class:`ParticleDropoutConsistencyTask`.
"""

from __future__ import annotations

import math

import pytest
import torch
from seesawml.models.tasks.auxiliary import ParticleDropoutConsistencyTask, PtSmearingConsistencyTask
from seesawml.models.tasks.base import build_task
from seesawml.registry import TASK_REGISTRY


class _View:
    def __init__(self, inputs):
        self.inputs = inputs
        any_field = next(iter(next(iter(inputs.values())).values()))
        B = any_field.shape[0]
        self.y = torch.zeros(B, dtype=torch.long)
        self.w = torch.ones(B)
        self.source_ids = torch.zeros(B, dtype=torch.long)


def _make_inputs(B: int = 4, N_jet: int = 5) -> dict:
    torch.manual_seed(123)
    return {
        "jet": {
            "jet_pt": torch.rand(B, N_jet) * 100.0 + 30.0,
            "jet_eta": torch.rand(B, N_jet) * 4.0 - 2.0,
            "jet_phi": torch.rand(B, N_jet) * 2 * math.pi - math.pi,
            "jet_e": torch.rand(B, N_jet) * 200.0 + 50.0,
            "valid": torch.ones(B, N_jet, dtype=torch.bool),
        },
        "el": {
            "el_pt": torch.rand(B, 2) * 50.0 + 15.0,
            "el_eta": torch.rand(B, 2) * 3.0 - 1.5,
            "el_phi": torch.rand(B, 2) * 2 * math.pi - math.pi,
            "valid": torch.ones(B, 2, dtype=torch.bool),
        },
        "mu": {
            "mu_pt": torch.rand(B, 2) * 50.0 + 15.0,
            "mu_eta": torch.rand(B, 2) * 3.0 - 1.5,
            "mu_phi": torch.rand(B, 2) * 2 * math.pi - math.pi,
            "valid": torch.ones(B, 2, dtype=torch.bool),
        },
    }


# ---------------------------------------------------------------------------
# PtSmearingConsistencyTask
# ---------------------------------------------------------------------------


def test_pt_smearing_registered() -> None:
    assert "pt_smearing_consistency" in TASK_REGISTRY


def test_pt_smearing_requires_aux_pass() -> None:
    task = PtSmearingConsistencyTask()
    assert task.requires_aux_pass is True


def test_pt_smearing_changes_pt_only() -> None:
    """Eta and phi must be untouched; pt shifts within ~5 sigma_pt range."""
    torch.manual_seed(0)
    task = PtSmearingConsistencyTask(sigma_pt=0.1)
    inputs = _make_inputs()
    aug = task.augment_inputs(inputs)

    assert torch.allclose(aug["jet"]["jet_eta"], inputs["jet"]["jet_eta"])
    assert torch.allclose(aug["jet"]["jet_phi"], inputs["jet"]["jet_phi"])
    assert torch.allclose(aug["el"]["el_eta"], inputs["el"]["el_eta"])
    # pt should differ
    assert not torch.allclose(aug["jet"]["jet_pt"], inputs["jet"]["jet_pt"])


def test_pt_smearing_scales_jet_energy_consistently() -> None:
    """When `jet_e` exists, it scales by the same multiplier as `jet_pt`."""
    torch.manual_seed(7)
    task = PtSmearingConsistencyTask(sigma_pt=0.05)
    inputs = _make_inputs()
    aug = task.augment_inputs(inputs)

    pt_ratio = aug["jet"]["jet_pt"] / inputs["jet"]["jet_pt"]
    e_ratio = aug["jet"]["jet_e"] / inputs["jet"]["jet_e"]
    assert torch.allclose(pt_ratio, e_ratio, atol=1e-5)


def test_pt_smearing_does_not_go_negative() -> None:
    """Even with extreme draws, pT stays positive (clamp)."""
    task = PtSmearingConsistencyTask(sigma_pt=10.0)  # absurdly large
    inputs = _make_inputs()
    for _ in range(5):
        aug = task.augment_inputs(inputs)
        assert (aug["jet"]["jet_pt"] >= 0.0).all()


def test_pt_smearing_zero_sigma_is_identity() -> None:
    """sigma_pt=0 -> noise multiplier is 1 -> pt unchanged."""
    task = PtSmearingConsistencyTask(sigma_pt=0.0)
    inputs = _make_inputs()
    aug = task.augment_inputs(inputs)
    assert torch.allclose(aug["jet"]["jet_pt"], inputs["jet"]["jet_pt"], atol=1e-6)
    assert torch.allclose(aug["jet"]["jet_e"], inputs["jet"]["jet_e"], atol=1e-6)


def test_pt_smearing_does_not_mutate_input() -> None:
    task = PtSmearingConsistencyTask(sigma_pt=0.05)
    inputs = _make_inputs()
    orig_jet_pt = inputs["jet"]["jet_pt"].clone()
    _ = task.augment_inputs(inputs)
    assert torch.allclose(inputs["jet"]["jet_pt"], orig_jet_pt)


def test_pt_smearing_consistency_loss_finite_and_grads() -> None:
    task = PtSmearingConsistencyTask(projection_dim=16, temperature=0.1)
    torch.manual_seed(0)
    orig = torch.randn(8, 16, requires_grad=True)
    aug = torch.randn(8, 16, requires_grad=True)
    loss = task.consistency_loss(orig, aug, view=None)
    assert torch.isfinite(loss)
    loss.backward()
    assert orig.grad is not None


def test_pt_smearing_invalid_sigma_raises() -> None:
    with pytest.raises(ValueError, match="sigma_pt"):
        PtSmearingConsistencyTask(sigma_pt=-0.1)


def test_pt_smearing_from_config() -> None:
    cfg = {
        "kind": "pt_smearing_consistency",
        "lambda": 0.05,
        "sigma_pt": 0.08,
        "projection_dim": 32,
    }
    task = PtSmearingConsistencyTask.from_config(cfg)
    assert task.sigma_pt == 0.08
    assert task.projection_dim == 32
    assert task.loss_lambda == 0.05


# ---------------------------------------------------------------------------
# ParticleDropoutConsistencyTask
# ---------------------------------------------------------------------------


def test_particle_dropout_registered() -> None:
    assert "particle_dropout_consistency" in TASK_REGISTRY


def test_particle_dropout_requires_aux_pass() -> None:
    task = ParticleDropoutConsistencyTask()
    assert task.requires_aux_pass is True


def test_particle_dropout_only_touches_valid_mask() -> None:
    """Kinematics unchanged; only valid mask flips some entries to False."""
    torch.manual_seed(11)
    task = ParticleDropoutConsistencyTask(dropout_p=0.3)
    inputs = _make_inputs()
    aug = task.augment_inputs(inputs)

    for mod_key in ("jet", "el", "mu"):
        for field, val in inputs[mod_key].items():
            if field == "valid":
                continue
            assert torch.allclose(aug[mod_key][field], val), f"{mod_key}.{field} mutated"

    # at least some jet validity flips False
    assert (aug["jet"]["valid"] != inputs["jet"]["valid"]).any().item()


def test_particle_dropout_never_drops_all_in_an_event() -> None:
    """Rescue clause: every event keeps at least one valid jet."""
    task = ParticleDropoutConsistencyTask(dropout_p=0.99)  # almost-always drop
    inputs = _make_inputs(B=8)
    for _ in range(10):
        aug = task.augment_inputs(inputs)
        # rescue: every event has at least one valid particle in at least
        # one of the listed modalities
        has_any = aug["jet"]["valid"].any(dim=1)
        assert has_any.all(), f"event with no valid jets: {has_any}"


def test_particle_dropout_zero_p_is_identity() -> None:
    """dropout_p=0 -> mask unchanged."""
    task = ParticleDropoutConsistencyTask(dropout_p=0.0)
    inputs = _make_inputs()
    aug = task.augment_inputs(inputs)
    assert torch.equal(aug["jet"]["valid"], inputs["jet"]["valid"])


def test_particle_dropout_does_not_mutate_input() -> None:
    task = ParticleDropoutConsistencyTask(dropout_p=0.5)
    inputs = _make_inputs()
    orig_valid = inputs["jet"]["valid"].clone()
    _ = task.augment_inputs(inputs)
    assert torch.equal(inputs["jet"]["valid"], orig_valid)


def test_particle_dropout_skips_modality_without_valid() -> None:
    """Modalities with no `valid` field are silently skipped (no error)."""
    task = ParticleDropoutConsistencyTask(dropout_p=0.5, modalities=["jet"])
    inputs = {
        "jet": {
            "jet_pt": torch.ones(2, 3),
            # no valid -> task should leave the modality alone
        }
    }
    aug = task.augment_inputs(inputs)
    assert "valid" not in aug["jet"]


def test_particle_dropout_consistency_loss_finite_and_grads() -> None:
    task = ParticleDropoutConsistencyTask(projection_dim=16, temperature=0.1)
    torch.manual_seed(0)
    orig = torch.randn(8, 16, requires_grad=True)
    aug = torch.randn(8, 16, requires_grad=True)
    loss = task.consistency_loss(orig, aug, view=None)
    assert torch.isfinite(loss)
    loss.backward()
    assert orig.grad is not None


def test_particle_dropout_invalid_p_raises() -> None:
    with pytest.raises(ValueError, match="dropout_p"):
        ParticleDropoutConsistencyTask(dropout_p=1.0)
    with pytest.raises(ValueError, match="dropout_p"):
        ParticleDropoutConsistencyTask(dropout_p=-0.1)


def test_particle_dropout_from_config() -> None:
    cfg = {
        "kind": "particle_dropout_consistency",
        "lambda": 0.1,
        "dropout_p": 0.2,
        "modalities": ["jet"],
    }
    task = ParticleDropoutConsistencyTask.from_config(cfg)
    assert task.dropout_p == 0.2
    assert task.modalities == ["jet"]


def test_build_tasks_via_registry() -> None:
    pt_task = build_task({"name": "pt_smearing_consistency"})
    drop_task = build_task({"name": "particle_dropout_consistency"})
    assert isinstance(pt_task, PtSmearingConsistencyTask)
    assert isinstance(drop_task, ParticleDropoutConsistencyTask)


def test_pt_smearing_consistency_metrics_perfect_invariance() -> None:
    task = PtSmearingConsistencyTask(projection_dim=8)
    z = torch.randn(4, task.projection_dim)
    metrics = task.consistency_metrics(z, z, view=_View(_make_inputs(B=4)))
    assert torch.isclose(metrics["align_cos_sim"], torch.tensor(1.0), atol=1e-5)
    assert torch.isclose(metrics["top1_align_acc"], torch.tensor(1.0), atol=1e-5)


def test_particle_dropout_consistency_metrics_perfect_invariance() -> None:
    task = ParticleDropoutConsistencyTask(projection_dim=8)
    z = torch.randn(4, task.projection_dim)
    metrics = task.consistency_metrics(z, z, view=_View(_make_inputs(B=4)))
    assert torch.isclose(metrics["align_cos_sim"], torch.tensor(1.0), atol=1e-5)
    assert torch.isclose(metrics["top1_align_acc"], torch.tensor(1.0), atol=1e-5)
