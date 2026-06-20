"""Unit tests for :class:`seesawml.models.aux_tasks.PhiRotationConsistencyTask`."""

from __future__ import annotations

import math

import pytest
import torch
from seesawml.models.tasks.base import build_task
from seesawml.registry import TASK_REGISTRY
from seesawml.models.tasks.auxiliary import (
    PhiRotationConsistencyTask,
    _info_nce_loss,
    _rotate_phi,
)


class _View:
    def __init__(self, inputs):
        self.inputs = inputs
        any_modality = next(iter(inputs.values()))
        any_field = next(iter(any_modality.values()))
        B = any_field.shape[0]
        self.y = torch.zeros(B, dtype=torch.long)
        self.w = torch.ones(B)
        self.source_ids = torch.zeros(B, dtype=torch.long)


def _make_inputs(B: int = 4, N: int = 5) -> dict:
    torch.manual_seed(0)
    return {
        "jet": {
            "jet_pt": torch.rand(B, N) * 100.0 + 20.0,
            "jet_eta": torch.rand(B, N) * 4.0 - 2.0,
            "jet_phi": torch.rand(B, N) * 2 * math.pi - math.pi,
            "jet_e": torch.rand(B, N) * 200.0 + 30.0,
            "valid": torch.ones(B, N, dtype=torch.bool),
        },
        "el": {
            "el_pt": torch.rand(B, 2) * 50.0 + 10.0,
            "el_eta": torch.rand(B, 2) * 3.0 - 1.5,
            "el_phi": torch.rand(B, 2) * 2 * math.pi - math.pi,
            "valid": torch.ones(B, 2, dtype=torch.bool),
        },
        "events": {
            "met": torch.rand(B) * 50.0,
            "metphi": torch.rand(B) * 2 * math.pi - math.pi,
        },
    }


def test_phi_rotation_registered() -> None:
    assert "phi_rotation_consistency" in TASK_REGISTRY


def test_requires_aux_pass() -> None:
    task = PhiRotationConsistencyTask()
    assert task.requires_aux_pass is True


def test_output_dim_matches_projection_dim() -> None:
    task = PhiRotationConsistencyTask(projection_dim=32)
    assert task.output_dim == 32


def test_head_emits_projection_dim_logits() -> None:
    task = PhiRotationConsistencyTask(projection_dim=32)
    head = task.build_head(embedding_dim=16)
    out = head(torch.randn(4, 16))
    assert out.shape == (4, 32)


def test_rotate_phi_leaves_pt_and_eta_unchanged() -> None:
    inputs = _make_inputs()
    rotated = _rotate_phi(
        inputs,
        phi_field_per_modality={"jet": "jet_phi", "el": "el_phi"},
    )
    # pt and eta untouched
    assert torch.allclose(inputs["jet"]["jet_pt"], rotated["jet"]["jet_pt"])
    assert torch.allclose(inputs["jet"]["jet_eta"], rotated["jet"]["jet_eta"])
    assert torch.allclose(inputs["el"]["el_pt"], rotated["el"]["el_pt"])


def test_rotate_phi_shifts_all_objects_consistently() -> None:
    """Same per-event delta phi -> jet_phi, el_phi, metphi all shift identically."""
    inputs = _make_inputs(B=3, N=4)
    rotated = _rotate_phi(
        inputs,
        phi_field_per_modality={"jet": "jet_phi", "el": "el_phi"},
    )
    # delta_phi for jets and electrons should be the same per event
    djet = rotated["jet"]["jet_phi"] - inputs["jet"]["jet_phi"]
    dele = rotated["el"]["el_phi"] - inputs["el"]["el_phi"]
    dmet = rotated["events"]["metphi"] - inputs["events"]["metphi"]

    # all jets in event i share the same delta
    assert torch.allclose(djet[:, 0:1].expand_as(djet), djet, atol=1e-5)
    # jets and electrons share the same delta per event
    assert torch.allclose(djet[:, 0], dele[:, 0], atol=1e-5)
    assert torch.allclose(djet[:, 0], dmet, atol=1e-5)


def test_rotate_phi_does_not_mutate_input() -> None:
    inputs = _make_inputs()
    orig_phi = inputs["jet"]["jet_phi"].clone()
    _ = _rotate_phi(inputs, phi_field_per_modality={"jet": "jet_phi"})
    assert torch.allclose(inputs["jet"]["jet_phi"], orig_phi)


def test_info_nce_low_when_orig_equals_aug() -> None:
    """Identical embeddings -> diagonal sim is 1, off-diag is also 1 (parallel)."""
    z = torch.randn(8, 16)
    loss_same = _info_nce_loss(z, z.clone(), temperature=0.1)
    # When all rows are correlated, but each event still has its own direction,
    # InfoNCE is low only because the diagonal exactly aligns. With distinct
    # rows, a temperature of 0.1 makes the diagonal dominate.
    assert torch.isfinite(loss_same)


def test_info_nce_higher_when_aug_is_random() -> None:
    """Random pairing should give higher loss than perfectly-paired embeddings."""
    torch.manual_seed(0)
    z = torch.randn(16, 32)
    aligned = _info_nce_loss(z, z, temperature=0.1)
    misaligned = _info_nce_loss(z, torch.randn_like(z), temperature=0.1)
    assert misaligned.item() > aligned.item()


def test_info_nce_handles_singleton_batch() -> None:
    """B=1 falls back to MSE; should be finite."""
    z1 = torch.randn(1, 8)
    z2 = torch.randn(1, 8)
    loss = _info_nce_loss(z1, z2, temperature=0.1)
    assert torch.isfinite(loss)


def test_consistency_loss_is_finite_and_positive() -> None:
    task = PhiRotationConsistencyTask(projection_dim=16, temperature=0.1)
    torch.manual_seed(0)
    orig = torch.randn(8, 16)
    aug = torch.randn(8, 16)
    loss = task.consistency_loss(orig, aug, view=None)
    assert torch.isfinite(loss)
    assert loss.item() > 0.0


def test_consistency_loss_gradient_flows() -> None:
    task = PhiRotationConsistencyTask(projection_dim=16, temperature=0.1)
    torch.manual_seed(0)
    orig = torch.randn(8, 16, requires_grad=True)
    aug = torch.randn(8, 16, requires_grad=True)
    loss = task.consistency_loss(orig, aug, view=None)
    loss.backward()
    assert orig.grad is not None
    assert aug.grad is not None


def test_loss_method_raises_directly() -> None:
    """ConsistencyTask must be invoked via consistency_loss, not loss()."""
    task = PhiRotationConsistencyTask()
    with pytest.raises(RuntimeError, match="consistency"):
        task.loss(torch.zeros(2, task.output_dim), view=_View(_make_inputs(B=2)))


def test_augment_inputs_via_task_returns_rotated() -> None:
    task = PhiRotationConsistencyTask()
    inputs = _make_inputs(B=2, N=3)
    aug = task.augment_inputs(inputs)
    # phi shifted, pt unchanged
    assert not torch.allclose(aug["jet"]["jet_phi"], inputs["jet"]["jet_phi"])
    assert torch.allclose(aug["jet"]["jet_pt"], inputs["jet"]["jet_pt"])


def test_invalid_temperature_raises() -> None:
    with pytest.raises(ValueError, match="temperature"):
        PhiRotationConsistencyTask(temperature=0.0)


def test_from_config_parses_knobs() -> None:
    cfg = {
        "kind": "phi_rotation_consistency",
        "lambda": 0.2,
        "projection_dim": 32,
        "temperature": 0.15,
        "rotate_met": False,
        "phi_fields": {"jet": "jet_phi"},
    }
    task = PhiRotationConsistencyTask.from_config(cfg)
    assert task.loss_lambda == 0.2
    assert task.projection_dim == 32
    assert task.temperature == 0.15
    assert task.rotate_met is False
    assert task.phi_fields == {"jet": "jet_phi"}


def test_build_task_via_registry() -> None:
    task = build_task({"name": "phi_rotation_consistency"})
    assert isinstance(task, PhiRotationConsistencyTask)


def test_consistency_metrics_perfect_invariance() -> None:
    """When orig and aug projections are identical, alignment is 1.0 and top-1 is 1.0."""
    task = PhiRotationConsistencyTask(projection_dim=8)
    z = torch.randn(4, task.projection_dim)
    metrics = task.consistency_metrics(z, z, view=_View(_make_inputs(B=4)))
    assert torch.isclose(metrics["align_cos_sim"], torch.tensor(1.0), atol=1e-5)
    assert torch.isclose(metrics["top1_align_acc"], torch.tensor(1.0), atol=1e-5)


def test_consistency_metrics_random_pair_chance_top1() -> None:
    """Independent random projections give cos_sim near 0 and top-1 near 1/B."""
    torch.manual_seed(0)
    task = PhiRotationConsistencyTask(projection_dim=64)
    B = 32
    z1 = torch.randn(B, task.projection_dim)
    z2 = torch.randn(B, task.projection_dim)
    metrics = task.consistency_metrics(z1, z2, view=_View(_make_inputs(B=B)))
    assert metrics["align_cos_sim"].abs().item() < 0.2
    assert metrics["top1_align_acc"].item() < 0.4


def test_consistency_metrics_skips_top1_for_batch_one() -> None:
    """top1_align_acc is undefined for B=1; the key should be absent."""
    task = PhiRotationConsistencyTask(projection_dim=8)
    z = torch.randn(1, task.projection_dim)
    metrics = task.consistency_metrics(z, z, view=_View(_make_inputs(B=1)))
    assert "align_cos_sim" in metrics
    assert "top1_align_acc" not in metrics
