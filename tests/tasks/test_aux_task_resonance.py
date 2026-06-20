"""Unit tests for :class:`seesawml.models.tasks.auxiliary.ResonanceRegressionTask`.

The head is a Gaussian-NLL head: it emits two scalars per event, ``mu``
and ``rho``, with ``sigma = softplus(rho) + sigma_min``. ``mu`` is
interpreted in log1p-mass space, so it is compared against
``log1p(target_mass_gev)`` for the signal-anchor branch and against
``log1p(consistency_field)`` for the consistency branch. Metrics invert
``mu`` via ``expm1`` to report physical (GeV) magnitudes.

The loss path is branch-free under torch.compile: the signal and
consistency terms are computed unconditionally and gated through masks
+ ``clamp_min(1.0)`` denominators, so empty-mask cases naturally
contribute 0 without any ``.item()`` call.
"""

from __future__ import annotations

import math

import pytest
import torch
from seesawml.models.tasks.auxiliary import ResonanceRegressionTask
from seesawml.models.tasks.base import build_task
from seesawml.registry import TASK_REGISTRY
from seesawml.utils.constants import DEFAULT_HIGGS_MASS_GEV

_DEFAULT_Z_MASS_GEV = 91.1876  # PDG Z boson


class _View:
    def __init__(self, y, w=None, consistency_field_name=None, consistency_values=None, source_ids=None):
        self.y = y
        self.w = torch.ones(y.shape[0]) if w is None else w
        self.source_ids = torch.zeros_like(y) if source_ids is None else source_ids
        self.inputs = {}
        if consistency_field_name is not None and consistency_values is not None:
            self.inputs["events"] = {consistency_field_name: consistency_values}


def _gaussian_pred(mu: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """Build a `(B, 2)` logits tensor with mean=`mu` and width=`sigma` (post-softplus)."""
    sigma_min = 1.0e-3
    target_softplus = max(sigma - sigma_min, 1.0e-6)
    rho_value = math.log(math.expm1(target_softplus))
    rho = torch.full_like(mu, rho_value)
    return torch.stack([mu, rho], dim=-1)


def test_resonance_regression_registered() -> None:
    assert "resonance_regression" in TASK_REGISTRY
    assert TASK_REGISTRY["resonance_regression"] is ResonanceRegressionTask


def test_output_dim_is_two() -> None:
    """Two heads: mu and rho (Gaussian NLL parameterisation)."""
    task = ResonanceRegressionTask(target_mass_gev=DEFAULT_HIGGS_MASS_GEV)
    assert task.output_dim == 2


def test_signal_mask_picks_listed_indices() -> None:
    task = ResonanceRegressionTask(target_mass_gev=DEFAULT_HIGGS_MASS_GEV, signal_class_indices=[0, 2])
    y = torch.tensor([0, 1, 2, 3, 0])
    mask = task._signal_mask(y)
    assert mask.tolist() == [True, False, True, False, True]


def test_signal_term_zero_when_mu_matches_log_target_and_sigma_one() -> None:
    """All-signal batch with mu = log1p(target_mass) and sigma = 1
    drives the signal Gaussian-NLL term to zero."""
    task = ResonanceRegressionTask(
        target_mass_gev=DEFAULT_HIGGS_MASS_GEV,
        signal_class_indices=[0],
        consistency_weight=0.0,
    )
    y = torch.zeros(4, dtype=torch.long)
    mu = torch.full((4,), math.log1p(DEFAULT_HIGGS_MASS_GEV))
    pred = _gaussian_pred(mu, sigma=1.0)
    view = _View(y=y)

    loss = task.loss(pred, view)
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-3)


def test_signal_term_positive_when_pred_far_from_target_mass() -> None:
    task = ResonanceRegressionTask(
        target_mass_gev=DEFAULT_HIGGS_MASS_GEV,
        signal_class_indices=[0],
        consistency_weight=0.0,
    )
    y = torch.zeros(4, dtype=torch.long)
    pred = torch.zeros(4, 2)  # mu=0, rho=0; way off from log1p(125)
    view = _View(y=y)

    loss = task.loss(pred, view)
    assert loss.item() > 0.0


def test_no_signal_in_batch_does_not_raise() -> None:
    """Pure-background batch + no consistency target -> finite loss with zero
    signal contribution (compile-friendly: no `.item()` Python branch)."""
    task = ResonanceRegressionTask(
        target_mass_gev=DEFAULT_HIGGS_MASS_GEV,
        signal_class_indices=[0],
        consistency_weight=0.0,
    )
    y = torch.tensor([1, 2, 3])
    pred = torch.randn(3, 2, requires_grad=True)
    view = _View(y=y)

    loss = task.loss(pred, view)
    assert torch.isfinite(loss)
    loss.backward()
    assert pred.grad is not None


def test_consistency_term_uses_named_field_for_higgs_cc() -> None:
    """When ``consistency_field='mcc'`` is in events, the consistency term tracks log1p(mcc)."""
    task = ResonanceRegressionTask(
        target_mass_gev=DEFAULT_HIGGS_MASS_GEV,
        signal_class_indices=[0],
        signal_weight=0.0,
        consistency_weight=1.0,
        consistency_field="mcc",
    )
    # Consistency term is restricted to signal events (class index 0) by design —
    # background events have no physical resonance interpretation for the mcc
    # mass field. Use all-signal y so the consistency NLL actually engages.
    y = torch.tensor([0, 0, 0, 0])
    mcc = torch.tensor([100.0, 110.0, 120.0, 130.0])
    mu = torch.log1p(mcc)
    pred = _gaussian_pred(mu, sigma=1.0)
    view = _View(y=y, consistency_field_name="mcc", consistency_values=mcc)

    loss = task.loss(pred, view)
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-3)

    bad_pred = torch.zeros(4, 2)
    loss_bad = task.loss(bad_pred, view)
    assert loss_bad.item() > 0.0


def test_generalizes_to_z_to_ll_with_mll_field() -> None:
    """Same task class, different resonance: Z -> ll with ``consistency_field='mll'``
    and ``target_mass_gev=91.1876`` should anchor on log1p(m_Z) for both terms.
    """
    task = ResonanceRegressionTask(
        target_mass_gev=_DEFAULT_Z_MASS_GEV,
        signal_class_indices=[0],
        signal_weight=1.0,
        consistency_weight=1.0,
        consistency_field="mll",
    )
    y = torch.zeros(3, dtype=torch.long)
    mll = torch.full((3,), _DEFAULT_Z_MASS_GEV)
    mu = torch.log1p(mll)
    pred = _gaussian_pred(mu, sigma=1.0)
    view = _View(y=y, consistency_field_name="mll", consistency_values=mll)

    loss = task.loss(pred, view)
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-3)


def test_consistency_term_skipped_when_field_is_none() -> None:
    """Default ``consistency_field=None`` disables the consistency branch entirely."""
    task = ResonanceRegressionTask(
        target_mass_gev=DEFAULT_HIGGS_MASS_GEV,
        signal_class_indices=[0],
        signal_weight=1.0,
        consistency_weight=1.0,
        # consistency_field omitted -> defaults to None
    )
    assert task.consistency_field is None

    y = torch.zeros(2, dtype=torch.long)
    mu = torch.full((2,), math.log1p(DEFAULT_HIGGS_MASS_GEV))
    pred = _gaussian_pred(mu, sigma=1.0)
    # mcc present in inputs, but ignored since consistency_field is None.
    view = _View(y=y, consistency_field_name="mcc", consistency_values=torch.tensor([1.0, 2.0]))

    loss = task.loss(pred, view)
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-3)


def test_consistency_term_invalid_targets_contribute_zero() -> None:
    """NaN / non-positive `mcc` entries are masked out before log1p (kills the
    NaN at the source) and contribute nothing to the consistency term."""
    task = ResonanceRegressionTask(
        target_mass_gev=DEFAULT_HIGGS_MASS_GEV,
        signal_class_indices=[0],
        signal_weight=0.0,
        consistency_weight=1.0,
        consistency_field="mcc",
    )
    y = torch.tensor([1, 2, 3, 4])
    mcc = torch.tensor([float("nan"), -1.0, 0.0, 120.0])  # only the 4th is valid
    mu = torch.full((4,), math.log1p(120.0))
    pred = _gaussian_pred(mu, sigma=1.0)
    view = _View(y=y, consistency_field_name="mcc", consistency_values=mcc)

    loss = task.loss(pred, view)
    # only 1 valid entry, mu matches its log1p -> term ~ 0
    assert torch.isfinite(loss)
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-3)


def test_loss_is_compile_clean() -> None:
    """`torch.compile`d loss must produce the same value as eager (no graph
    breaks from `.item()` branches)."""
    task = ResonanceRegressionTask(
        target_mass_gev=DEFAULT_HIGGS_MASS_GEV,
        signal_class_indices=[0],
        signal_weight=1.0,
        consistency_weight=0.5,
        consistency_field="mcc",
    )
    y = torch.tensor([0, 0, 1, 2])
    mcc = torch.rand(4) * 200 + 50
    pred = torch.randn(4, 2)
    view = _View(y=y, consistency_field_name="mcc", consistency_values=mcc)

    eager = task.loss(pred, view)
    compiled = torch.compile(task.loss)(pred, view)
    torch.testing.assert_close(eager, compiled)


def test_gradient_flows_through_signal_term() -> None:
    task = ResonanceRegressionTask(
        target_mass_gev=DEFAULT_HIGGS_MASS_GEV,
        signal_class_indices=[0],
        consistency_weight=0.0,
    )
    y = torch.tensor([0, 0, 0])
    pred = torch.zeros(3, 2, requires_grad=True)
    view = _View(y=y)

    loss = task.loss(pred, view)
    loss.backward()
    assert pred.grad is not None
    assert pred.grad.abs().sum().item() > 0.0


def test_metrics_invert_log_to_report_physical_mass() -> None:
    """Metrics report ``expm1(mu)`` so values are in physical (GeV) units."""
    task = ResonanceRegressionTask(target_mass_gev=DEFAULT_HIGGS_MASS_GEV, signal_class_indices=[0])
    y = torch.tensor([0, 0, 1])
    mu = torch.tensor([math.log1p(120.0), math.log1p(130.0), math.log1p(50.0)])
    pred = _gaussian_pred(mu, sigma=1.0)
    view = _View(y=y)

    metrics = task.metrics(pred, view)
    assert "pred_mass_mean" in metrics
    assert "pred_mass_mean_signal" in metrics
    assert metrics["pred_mass_mean_signal"].item() == pytest.approx(125.0, abs=1e-3)


def test_metrics_skip_signal_stats_when_no_signal() -> None:
    task = ResonanceRegressionTask(target_mass_gev=DEFAULT_HIGGS_MASS_GEV, signal_class_indices=[0])
    y = torch.tensor([1, 2, 3])
    pred = torch.randn(3, 2)
    view = _View(y=y)

    metrics = task.metrics(pred, view)
    assert "pred_mass_mean" in metrics
    assert "pred_mass_mean_signal" not in metrics


def test_from_config_resolves_signal_class_names_against_shared_classes() -> None:
    classes = ["ttH_cc", "ttH_bb", "ttZ_cc", "background"]
    cfg = {
        "kind": "resonance_regression",
        "signal_class_names": ["ttH_cc"],
        "target_mass_gev": DEFAULT_HIGGS_MASS_GEV,
        "lambda": 0.5,
    }
    task = ResonanceRegressionTask.from_config(cfg, classes=classes)
    assert task.signal_class_indices == [0]
    assert task.loss_lambda == 0.5


def test_from_config_unknown_signal_name_raises() -> None:
    with pytest.raises(ValueError, match="not in"):
        ResonanceRegressionTask.from_config(
            {
                "kind": "resonance_regression",
                "target_mass_gev": DEFAULT_HIGGS_MASS_GEV,
                "signal_class_names": ["nope"],
            },
            classes=["ttH_cc", "ttH_bb"],
        )


def test_from_config_signal_names_without_classes_raises() -> None:
    with pytest.raises(ValueError, match="classes"):
        ResonanceRegressionTask.from_config(
            {
                "kind": "resonance_regression",
                "target_mass_gev": DEFAULT_HIGGS_MASS_GEV,
                "signal_class_names": ["ttH_cc"],
            },
        )


def test_from_config_missing_target_mass_raises() -> None:
    """``target_mass_gev`` is required (no implicit default per resonance)."""
    with pytest.raises(ValueError, match="target_mass_gev"):
        ResonanceRegressionTask.from_config({"kind": "resonance_regression"})


def test_build_task_via_registry() -> None:
    task = build_task(
        {
            "name": "resonance_regression",
            "target_mass_gev": DEFAULT_HIGGS_MASS_GEV,
            "signal_class_indices": [0, 1],
        }
    )
    assert isinstance(task, ResonanceRegressionTask)
    assert task.signal_class_indices == [0, 1]


def test_combined_signal_plus_consistency_loss() -> None:
    """Both terms active, perfect log-space prediction matching both anchors,
    sigma=1 -> total loss ≈ 0."""
    task = ResonanceRegressionTask(
        target_mass_gev=DEFAULT_HIGGS_MASS_GEV,
        signal_class_indices=[0],
        signal_weight=1.0,
        consistency_weight=1.0,
        consistency_field="mcc",
    )
    y = torch.tensor([0, 1])  # one signal, one bg
    mcc = torch.tensor([DEFAULT_HIGGS_MASS_GEV, 100.0])
    mu = torch.tensor([math.log1p(DEFAULT_HIGGS_MASS_GEV), math.log1p(100.0)])
    pred = _gaussian_pred(mu, sigma=1.0)
    view = _View(y=y, consistency_field_name="mcc", consistency_values=mcc)

    loss = task.loss(pred, view)
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-3)
