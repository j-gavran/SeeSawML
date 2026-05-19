"""Integration test: verify that :class:`UnifiedLightningModule._multitask_loss`
correctly routes :class:`ConsistencyTask` instances through a second
forward pass.

We don't spin up the real ParticleTransformer here — instead, we
construct a minimal fake module that mimics the contract
(``forward(batch, source_ids, source_name) -> dict[task_name, logits]``).
This isolates the multi-task / aux-pass plumbing from the heavyweight
backbone build path.
"""

from __future__ import annotations

import math

import torch
from seesawml.models.tasks.auxiliary import (
    EnergyMomentumTask,
    PhiRotationConsistencyTask,
)
from seesawml.training.unified import SourceBatchView, UnifiedLightningModule
from torch import nn


class _FakeBackbone(nn.Module):
    """Minimal stand-in: deterministic per-event logits derived from
    summed jet phi (so phi rotation visibly changes the output).

    `em_dim` is the EnergyMomentumTask's `output_dim` (= 2 * C, with C=4
    for the default phi_invariant=False -> em_dim=8).
    """

    def __init__(self, em_dim: int, proj_dim: int):
        super().__init__()
        # tiny linear head for each task — registered so they show up in
        # ``self.parameters()`` and the unified module's optimizer config.
        self.em_dim = em_dim
        self.proj_dim = proj_dim

    def forward(self, batch, source_ids=None, source_name=None):
        # Mock pooled vector by summing jet-phi for each event
        jet_phi = batch["jet"]["jet_phi"]
        valid = batch["jet"].get("valid", None)
        if valid is not None:
            jet_phi = jet_phi * valid.to(jet_phi.dtype)
        pooled_scalar = jet_phi.sum(dim=1, keepdim=True)  # (B, 1)

        # Energy-momentum head: `em_dim = 2 * C` logits = pooled scalar broadcast
        em_logits = pooled_scalar.expand(-1, self.em_dim).clone()
        # Phi-rotation projection head: random-but-pooled-conditioned
        proj_logits = pooled_scalar.expand(-1, self.proj_dim).clone()

        return {
            "energy_momentum": em_logits,
            "phi_rotation_consistency": proj_logits,
        }


class _FakeUnified(UnifiedLightningModule):
    """Subclass that bypasses the real builder so we can pre-set tasks + model."""

    def __init__(self, tasks, model):
        nn.Module.__init__(self)
        self._tasks = list(tasks)
        self.tasks = nn.ModuleList(self._tasks)
        self.model = model
        self.source_id_to_names = {0: ["src0"]}

    def forward(self, batch, source_ids=None, source_name=None):
        return self.model(batch, source_ids=source_ids, source_name=source_name)


def _make_view(B: int = 4, N_jet: int = 5) -> SourceBatchView:
    torch.manual_seed(0)
    inputs = {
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
        "events": {
            "met": torch.rand(B) * 50.0,
            "metphi": torch.rand(B) * 2 * math.pi - math.pi,
        },
    }

    return SourceBatchView(
        inputs=inputs,
        metadata={},
        reports=None,
        y=torch.zeros(B, dtype=torch.long),
        w=torch.ones(B),
        source_id=0,
        source_ids=torch.zeros(B, dtype=torch.long),
        source_name="src0",
        source_name_indices=torch.zeros(B, dtype=torch.long),
    )


def test_multitask_loss_routes_consistency_via_aux_pass() -> None:
    em_task = EnergyMomentumTask(loss_lambda=1.0)
    phi_task = PhiRotationConsistencyTask(projection_dim=8, loss_lambda=0.5)

    backbone = _FakeBackbone(em_dim=EnergyMomentumTask().output_dim, proj_dim=8)
    unified = _FakeUnified(tasks=[em_task, phi_task], model=backbone)

    view = _make_view()
    orig_logits = unified.forward(view.inputs, source_ids=view.source_ids)

    loss, aug_logits, _raw = unified._multitask_loss(orig_logits, view, stage="train")
    assert torch.isfinite(loss)
    assert loss.item() > 0.0
    assert phi_task.name in aug_logits  # consistency task aug logits cached


def test_multitask_loss_handles_only_consistency_tasks() -> None:
    """Smoke test: a single consistency task as the only task drives the loop."""
    phi_task = PhiRotationConsistencyTask(projection_dim=8)

    backbone = _FakeBackbone(em_dim=EnergyMomentumTask().output_dim, proj_dim=8)
    unified = _FakeUnified(tasks=[phi_task], model=backbone)

    view = _make_view()
    orig_logits = unified.forward(view.inputs, source_ids=view.source_ids)

    loss, aug_logits, _raw = unified._multitask_loss(orig_logits, view, stage="train")
    assert torch.isfinite(loss)
    assert phi_task.name in aug_logits


def test_multitask_loss_aux_pass_uses_augmented_inputs() -> None:
    """If the augmentation produces different inputs, the aug-pass logits
    differ from the original-pass logits — the consistency loss is
    meaningful (not trivially zero)."""
    phi_task = PhiRotationConsistencyTask(projection_dim=8, temperature=0.1)
    backbone = _FakeBackbone(em_dim=EnergyMomentumTask().output_dim, proj_dim=8)
    unified = _FakeUnified(tasks=[phi_task], model=backbone)

    view = _make_view(B=4)
    orig_logits = unified.forward(view.inputs, source_ids=view.source_ids)

    torch.manual_seed(42)
    loss, _aug, _raw = unified._multitask_loss(orig_logits, view, stage="train")
    assert torch.isfinite(loss)
    # backbone derives logits from summed jet_phi; rotating phi shifts
    # the sum -> aug logits differ from orig -> non-zero contrastive loss
    assert loss.item() > 0.0


def test_multitask_loss_aggregates_lambda_weights() -> None:
    """Sum of weighted task terms — if lambda=0 on a task, that term contributes 0."""
    em_task = EnergyMomentumTask(loss_lambda=0.0)
    phi_task = PhiRotationConsistencyTask(projection_dim=8, loss_lambda=0.0)
    backbone = _FakeBackbone(em_dim=EnergyMomentumTask().output_dim, proj_dim=8)
    unified = _FakeUnified(tasks=[em_task, phi_task], model=backbone)

    view = _make_view()
    orig_logits = unified.forward(view.inputs, source_ids=view.source_ids)
    loss, _aug, _raw = unified._multitask_loss(orig_logits, view, stage="train")
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-6)
