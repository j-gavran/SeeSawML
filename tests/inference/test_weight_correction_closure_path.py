r"""Tests for the closure-path factorized MC-weight correction wiring.

Mirrors ``tests/inference/test_focal_closure_path.py``. The closure event loop
runs the inference module with ``num_classes: null`` (raw per-task logits out)
because F9Columnar's ``MLScoreProcessor`` applies its own softmax. The
composition therefore cannot activate inside the wrapper; instead the assembled
module is wrapped in ``FactorizedPosteriorWrapper(output_log=True)``, which emits
``log pi``. Since the composed posterior lies on the simplex, the downstream
``softmax(log pi) = pi`` is the exact identity.

These tests exercise ``resolve_weight_correction`` / ``apply_weight_correction``
/ ``build_weight_correction_inner`` with a FAKE blob and a FAKE inner -- they do
NOT require a real backbone or the ``MultiTaskInferenceWrapper``.
"""

import logging

import pytest
import torch
from seesawml.calibration.weight_composition import FactorizedPosteriorWrapper, compose_physical_posterior
from seesawml.inference import wrapper as wrapper_module
from seesawml.inference.weight_correction import (
    apply_weight_correction,
    build_weight_correction_inner,
    resolve_weight_correction,
    WeightCorrectionPlan,
)
from seesawml.inference.wrapper import InferenceConfig
from torch import nn


# ---------------------------------------------------------------------------
# fixtures / fakes
# ---------------------------------------------------------------------------


def _icfg(num_classes: int | None = None, focal_gamma: float | None = None) -> InferenceConfig:
    return InferenceConfig(source_name="src", task="cls", num_classes=num_classes, focal_gamma=focal_gamma)


def _blob(
    *,
    cls_task: dict | None = None,
    weight_task: dict | None = None,
) -> dict:
    """A checkpoint-blob stub with a classifier and a weight-regression task."""
    tasks: list[dict] = []
    if cls_task is not None:
        tasks.append({"task_name": "cls", **cls_task})
    if weight_task is not None:
        tasks.append({"task_name": "wreg", **weight_task})
    return {"hyper_parameters": {"model_conf": {"tasks": tasks}}}


def _wc(**overrides: object) -> dict:
    block: dict = {
        "mode": "full",
        "classifier_task": "cls",
        "weight_task": "wreg",
        "eps": 1e-4,
        "standardize_by_z": True,
    }
    block.update(overrides)
    return block


# ---------------------------------------------------------------------------
# disabled / absent
# ---------------------------------------------------------------------------


def test_absent_block_returns_none() -> None:
    assert resolve_weight_correction(None, _blob(), _icfg(), None) is None


def test_non_mapping_block_raises() -> None:
    with pytest.raises(RuntimeError, match="must be a mapping"):
        resolve_weight_correction(["not", "a", "dict"], _blob(), _icfg(), None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# z_per_class resolution + precedence
# ---------------------------------------------------------------------------


def test_z_from_config_wins_over_blob() -> None:
    blob = _blob(weight_task={"z_per_class": [9.0, 9.0, 9.0]})
    plan = resolve_weight_correction(_wc(z_per_class=[1.0, 2.0, 4.0]), blob, _icfg(), None)
    assert plan is not None
    assert plan.z_per_class == [1.0, 2.0, 4.0]


def test_z_resolved_from_blob_when_config_omits() -> None:
    blob = _blob(weight_task={"z_per_class": [1.0, 2.0, 4.0]})
    plan = resolve_weight_correction(_wc(), blob, _icfg(), None)
    assert plan is not None
    assert plan.z_per_class == [1.0, 2.0, 4.0]


def test_z_resolved_for_active_source_name() -> None:
    blob = _blob(
        weight_task={
            "z_per_class": [9.0, 9.0, 9.0],
            "z_source_names": ["src", "other"],
            "z_per_source_class": [[1.0, 2.0, 4.0], [3.0, 5.0, 7.0]],
            "z_per_source_class_valid": [[True, True, True], [True, True, True]],
        }
    )
    plan = resolve_weight_correction(_wc(), blob, _icfg(), None)
    assert plan is not None
    assert plan.z_per_class == [1.0, 2.0, 4.0]


def test_missing_z_full_mode_raises() -> None:
    blob = _blob(weight_task={})  # no baked z_per_class
    with pytest.raises(RuntimeError, match="needs z_per_class"):
        resolve_weight_correction(_wc(mode="full"), blob, _icfg(), None)


def test_missing_z_const_z_mode_also_raises() -> None:
    """const_z IS softmax(z + log Z) -- it needs Z too (stricter than full-only)."""
    blob = _blob(weight_task={})
    with pytest.raises(RuntimeError, match="needs z_per_class"):
        resolve_weight_correction(_wc(mode="const_z"), blob, _icfg(), None)


def test_bad_z_config_type_raises() -> None:
    with pytest.raises(RuntimeError, match="list of floats"):
        resolve_weight_correction(_wc(z_per_class="oops"), _blob(), _icfg(), None)


def test_near_zero_Z_warns(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        plan = resolve_weight_correction(_wc(z_per_class=[1.0, 1.0, 1e-12]), _blob(), _icfg(), None)
    assert plan is not None
    assert any("near zero" in r.message for r in caplog.records)


def test_normal_Z_no_near_zero_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        resolve_weight_correction(_wc(z_per_class=[1.0, 2.0, 4.0]), _blob(), _icfg(), None)
    assert not any("near zero" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# weighted-classifier warning (double-counting trap)
# ---------------------------------------------------------------------------


def test_weighted_classifier_warns_loudly(caplog: pytest.LogCaptureFixture) -> None:
    blob = _blob(
        cls_task={"use_mc_weights": True, "class_weights": "resolved"},
        weight_task={"z_per_class": [1.0, 2.0, 4.0]},
    )
    with caplog.at_level(logging.WARNING):
        plan = resolve_weight_correction(_wc(), blob, _icfg(), None)

    assert plan is not None  # warns but does NOT suppress the correction
    messages = [r.message for r in caplog.records]
    assert any("double-count" in m for m in messages)
    assert any("use_mc_weights" in m for m in messages)
    assert any("class_weights" in m for m in messages)


def test_unweighted_classifier_no_double_count_warning(caplog: pytest.LogCaptureFixture) -> None:
    blob = _blob(
        cls_task={"use_mc_weights": False, "loss": {"loss_name": "ce"}},
        weight_task={"z_per_class": [1.0, 2.0, 4.0]},
    )
    with caplog.at_level(logging.WARNING):
        resolve_weight_correction(_wc(), blob, _icfg(), None)
    assert not any("double-count" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# mode handling
# ---------------------------------------------------------------------------


def test_mode_full_default() -> None:
    blob = _blob(weight_task={"z_per_class": [1.0, 2.0, 4.0]})
    block = _wc()
    del block["mode"]  # omit -> defaults to "full"
    plan = resolve_weight_correction(block, blob, _icfg(), None)
    assert plan is not None
    assert plan.mode == "full"


def test_mode_const_z() -> None:
    blob = _blob(weight_task={"z_per_class": [1.0, 2.0, 4.0]})
    plan = resolve_weight_correction(_wc(mode="const_z"), blob, _icfg(), None)
    assert plan is not None
    assert plan.mode == "const_z"


def test_bad_mode_raises() -> None:
    blob = _blob(weight_task={"z_per_class": [1.0, 2.0, 4.0]})
    with pytest.raises(RuntimeError, match="mode must be"):
        resolve_weight_correction(_wc(mode="bogus"), blob, _icfg(), None)


def test_missing_classifier_task_raises() -> None:
    block = _wc()
    del block["classifier_task"]
    with pytest.raises(RuntimeError, match="classifier_task is required"):
        resolve_weight_correction(block, _blob(), _icfg(), None)


def test_missing_weight_task_raises() -> None:
    block = _wc()
    del block["weight_task"]
    with pytest.raises(RuntimeError, match="weight_task is required"):
        resolve_weight_correction(block, _blob(), _icfg(), None)


def test_non_positive_eps_raises() -> None:
    blob = _blob(weight_task={"z_per_class": [1.0, 2.0, 4.0]})
    with pytest.raises(RuntimeError, match="eps must be > 0"):
        resolve_weight_correction(_wc(eps=0.0), blob, _icfg(), None)


# ---------------------------------------------------------------------------
# mutual exclusion with the focal correction
# ---------------------------------------------------------------------------


def test_mutual_exclusion_with_focal_raises() -> None:
    blob = _blob(weight_task={"z_per_class": [1.0, 2.0, 4.0]})
    with pytest.raises(RuntimeError, match="mutually exclusive"):
        resolve_weight_correction(_wc(), blob, _icfg(), focal_gamma=2.0)


def test_focal_gamma_none_does_not_trip_exclusion() -> None:
    blob = _blob(weight_task={"z_per_class": [1.0, 2.0, 4.0]})
    plan = resolve_weight_correction(_wc(), blob, _icfg(), focal_gamma=None)
    assert plan is not None


def test_focal_gamma_zero_does_not_trip_exclusion() -> None:
    """focal_gamma resolves to None when disabled, but a defensive 0.0 must also be allowed."""
    blob = _blob(weight_task={"z_per_class": [1.0, 2.0, 4.0]})
    plan = resolve_weight_correction(_wc(), blob, _icfg(), focal_gamma=0.0)
    assert plan is not None


# ---------------------------------------------------------------------------
# num_classes:null forcing (the simplex-identity contract)
# ---------------------------------------------------------------------------


def test_num_classes_forced_to_null(caplog: pytest.LogCaptureFixture) -> None:
    blob = _blob(weight_task={"z_per_class": [1.0, 2.0, 4.0]})
    cfg = _icfg(num_classes=9)
    with caplog.at_level(logging.WARNING):
        plan = resolve_weight_correction(_wc(), blob, cfg, None)
    assert plan is not None
    assert cfg.num_classes is None  # forced
    assert any("forcing inference num_classes" in r.message for r in caplog.records)


def test_num_classes_already_null_no_warning(caplog: pytest.LogCaptureFixture) -> None:
    blob = _blob(weight_task={"z_per_class": [1.0, 2.0, 4.0]})
    cfg = _icfg(num_classes=None)
    with caplog.at_level(logging.WARNING):
        resolve_weight_correction(_wc(), blob, cfg, None)
    assert cfg.num_classes is None
    assert not any("forcing inference num_classes" in r.message for r in caplog.records)


def test_focal_gamma_on_cfg_forced_none() -> None:
    """A stray cfg.focal_gamma is cleared so no probability-space activation leaks in."""
    blob = _blob(weight_task={"z_per_class": [1.0, 2.0, 4.0]})
    cfg = _icfg(num_classes=None, focal_gamma=1.5)
    # focal_gamma argument is the *resolved* correction (None here); the cfg field is separate
    resolve_weight_correction(_wc(), blob, cfg, None)
    assert cfg.focal_gamma is None


# ---------------------------------------------------------------------------
# plan fields round-trip
# ---------------------------------------------------------------------------


def test_plan_carries_all_fields() -> None:
    blob = _blob(weight_task={"z_per_class": [1.0, 2.0, 4.0]})
    plan = resolve_weight_correction(_wc(mode="full", eps=1e-3, standardize_by_z=False), blob, _icfg(), None)
    assert plan == WeightCorrectionPlan(
        mode="full",
        classifier_task="cls",
        weight_task="wreg",
        eps=1e-3,
        standardize_by_z=False,
        z_per_class=[1.0, 2.0, 4.0],
    )


# ---------------------------------------------------------------------------
# apply_weight_correction: wraps a fake inner in FactorizedPosteriorWrapper
# ---------------------------------------------------------------------------


class _FakeInner(nn.Module):
    def __init__(self, out: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self._out = out

    def forward(self, *tensors: torch.Tensor) -> dict[str, torch.Tensor]:
        return self._out


def testapply_weight_correction_builds_output_log_wrapper() -> None:
    plan = WeightCorrectionPlan(
        mode="full",
        classifier_task="cls",
        weight_task="wreg",
        eps=1e-4,
        standardize_by_z=False,
        z_per_class=[1.0, 2.0, 4.0],
    )
    out = {"cls": torch.tensor([[1.0, 0.0, -1.0]]), "wreg": torch.tensor([[1.0, 2.0, 0.5]])}
    module = apply_weight_correction(_FakeInner(out), plan)

    assert isinstance(module, FactorizedPosteriorWrapper)
    assert module.output_log is True  # closure path emits log pi
    assert module.mode == "full"
    assert module.standardize_by_z is False

    log_pi = module(torch.zeros(1, 1))
    q = torch.softmax(out["cls"], dim=-1)
    pi = compose_physical_posterior(q, out["wreg"], torch.tensor([1.0, 2.0, 4.0]), eps=1e-4)
    # downstream MLScoreProcessor softmax is the identity on the simplex vector
    torch.testing.assert_close(torch.softmax(log_pi, dim=-1), pi, atol=1e-6, rtol=1e-5)


# ---------------------------------------------------------------------------
# build_weight_correction_inner: lazy import of MultiTaskInferenceWrapper
# ---------------------------------------------------------------------------


def test_build_inner_lazy_imports_multitask_wrapper(monkeypatch: pytest.MonkeyPatch) -> None:
    """The builder must lazily pull `MultiTaskInferenceWrapper` from seesawml.inference.wrapper.

    The wrapper module owns that symbol; here we inject a fake so the wiring is testable independently.
    """
    captured: dict[str, object] = {}

    class _FakeMultiTask(nn.Module):
        def __init__(self, backbone: object, cfg: object) -> None:
            super().__init__()
            captured["backbone"] = backbone
            captured["cfg"] = cfg

        def forward(self, *t: torch.Tensor) -> dict[str, torch.Tensor]:
            return {}

    monkeypatch.setattr(wrapper_module, "MultiTaskInferenceWrapper", _FakeMultiTask, raising=False)

    sentinel_backbone = nn.Linear(2, 2)
    cfg = _icfg()
    inner = build_weight_correction_inner(backbone=sentinel_backbone, inference_cfg=cfg)

    assert isinstance(inner, _FakeMultiTask)
    assert captured["backbone"] is sentinel_backbone
    assert captured["cfg"] is cfg


def test_build_inner_clear_error_when_symbol_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """If the wrapper symbol is genuinely absent, the lazy import fails with ImportError."""
    monkeypatch.delattr(wrapper_module, "MultiTaskInferenceWrapper", raising=False)
    with pytest.raises(ImportError):
        build_weight_correction_inner(backbone=nn.Linear(2, 2), inference_cfg=_icfg())
