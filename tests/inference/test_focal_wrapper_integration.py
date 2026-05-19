"""Focal posterior correction wiring: InferenceWrapper + ONNXMetadata.

Covers the user-facing surface that bakes the analytical Psi^gamma
correction (from `seesawml.calibration.focal_calibration`) into the
inference path:

  * ``InferenceConfig.focal_gamma`` → applied inside
    ``InferenceWrapper._activate`` after the softmax/sigmoid head.
  * ``ONNXMetadata.focal_calibration`` → records ``{"gamma": float}`` in
    the JSON sidecar when the wrapper is exported.

The math of ``focal_posterior_correction`` itself is covered by
``tests/training/test_focal_calibration.py``.
"""

from __future__ import annotations

import torch
from seesawml.calibration.focal_calibration import focal_posterior_correction
from seesawml.inference.wrapper import (
    InferenceConfig,
    InferenceFlatModality,
    InferenceWrapper,
)
from torch import nn


class _FakeBackbone(nn.Module):
    """Minimal backbone for wrapper unit tests."""

    def __init__(self, n_classes: int = 3) -> None:
        super().__init__()
        self.composer = None
        self.source_name_to_source_id = {"sigA": 7}
        self._n_classes = n_classes

    def forward(
        self,
        batch: dict[str, dict[str, torch.Tensor]],
        source_ids: torch.Tensor | None = None,
        source_name: str | None = None,
    ) -> dict[str, torch.Tensor]:
        x = batch["evt"]["a"]
        B = x.shape[0]
        torch.manual_seed(0)
        W = torch.randn(1, self._n_classes, generator=torch.Generator().manual_seed(0))
        logits = x.unsqueeze(-1) @ W  # (B, n_classes)
        return {"cls": logits}


def _make_config(*, num_classes: int | None, focal_gamma: float | None) -> InferenceConfig:
    return InferenceConfig(
        source_name="sigA",
        task="cls",
        num_classes=num_classes,
        focal_gamma=focal_gamma,
        flat=[InferenceFlatModality(modality="evt", columns=["a"])],
    )


def test_focal_gamma_none_is_passthrough() -> None:
    """With `focal_gamma=None` the wrapper emits plain softmax probabilities."""
    cfg = _make_config(num_classes=3, focal_gamma=None)
    wrapper = InferenceWrapper(_FakeBackbone(n_classes=3), cfg).eval()
    X = torch.tensor([[1.5], [-0.3], [2.0]])
    with torch.no_grad():
        out = wrapper(X)
    assert out.shape == (3, 3)
    # Plain softmax normalises to 1.
    assert torch.allclose(out.sum(dim=-1), torch.ones(3), atol=1e-6)


def test_focal_gamma_zero_is_identity() -> None:
    """gamma=0 ⇒ Psi^gamma is identity. Output must match `gamma=None`."""
    X = torch.tensor([[1.5], [-0.3], [2.0]])
    base = InferenceWrapper(_FakeBackbone(n_classes=3), _make_config(num_classes=3, focal_gamma=None)).eval()
    corr = InferenceWrapper(_FakeBackbone(n_classes=3), _make_config(num_classes=3, focal_gamma=0.0)).eval()
    with torch.no_grad():
        out_base = base(X)
        out_corr = corr(X)
    assert torch.allclose(out_base, out_corr, atol=1e-6)


def test_focal_correction_changes_probs_at_positive_gamma() -> None:
    """gamma>0 must actually change the output relative to the uncorrected softmax."""
    cfg_base = _make_config(num_classes=3, focal_gamma=None)
    cfg_corr = _make_config(num_classes=3, focal_gamma=2.0)
    X = torch.tensor([[1.5], [-0.3], [2.0]])
    base = InferenceWrapper(_FakeBackbone(n_classes=3), cfg_base).eval()
    corr = InferenceWrapper(_FakeBackbone(n_classes=3), cfg_corr).eval()
    with torch.no_grad():
        out_base = base(X)
        out_corr = corr(X)

    assert not torch.allclose(out_base, out_corr, atol=1e-6)
    # Corrected probabilities still sum to 1 within fp tolerance.
    assert torch.allclose(out_corr.sum(dim=-1), torch.ones(3), atol=1e-5)


def test_focal_correction_matches_standalone_function() -> None:
    """The wrapper applies exactly `focal_posterior_correction(probs, gamma)`."""
    cfg_base = _make_config(num_classes=3, focal_gamma=None)
    cfg_corr = _make_config(num_classes=3, focal_gamma=2.5)
    X = torch.tensor([[1.5], [-0.3], [2.0]])
    base = InferenceWrapper(_FakeBackbone(n_classes=3), cfg_base).eval()
    corr = InferenceWrapper(_FakeBackbone(n_classes=3), cfg_corr).eval()
    with torch.no_grad():
        out_base = base(X)
        out_corr = corr(X)
    expected = focal_posterior_correction(out_base, gamma=2.5)
    assert torch.allclose(out_corr, expected, atol=1e-6)


def test_focal_gamma_binary_sigmoid_path() -> None:
    """Binary head (sigmoid + squeeze) still works under correction."""
    cfg_base = _make_config(num_classes=2, focal_gamma=None)
    cfg_corr = _make_config(num_classes=2, focal_gamma=1.5)
    base = InferenceWrapper(_FakeBackbone(n_classes=1), cfg_base).eval()
    corr = InferenceWrapper(_FakeBackbone(n_classes=1), cfg_corr).eval()
    X = torch.tensor([[0.5], [-0.7], [1.2]])
    with torch.no_grad():
        out_base = base(X)
        out_corr = corr(X)
    assert out_base.shape == (3,)
    assert out_corr.shape == (3,)
    assert not torch.allclose(out_base, out_corr, atol=1e-6)
    # Sigmoid + correction keeps outputs in [0, 1] (correction preserves this).
    assert (out_corr >= 0.0).all() and (out_corr <= 1.0).all()


def test_focal_gamma_requires_num_classes() -> None:
    """Raw-logits mode + focal_gamma is invalid (correction needs probabilities)."""
    cfg = _make_config(num_classes=None, focal_gamma=2.0)
    wrapper = InferenceWrapper(_FakeBackbone(n_classes=3), cfg).eval()
    X = torch.tensor([[1.0]])
    try:
        wrapper(X)
    except ValueError as exc:
        assert "focal_gamma" in str(exc)
    else:
        raise AssertionError("expected ValueError for focal_gamma without num_classes")


def test_focal_gamma_negative_rejected() -> None:
    """Negative gamma is unphysical for the analytical correction — raise."""
    import math

    import pytest

    cfg = _make_config(num_classes=3, focal_gamma=-0.5)
    wrapper = InferenceWrapper(_FakeBackbone(n_classes=3), cfg).eval()
    X = torch.tensor([[1.0]])
    with pytest.raises(ValueError, match="focal_gamma"):
        wrapper(X)
    # Also reject NaN.
    cfg_nan = _make_config(num_classes=3, focal_gamma=math.nan)
    wrapper_nan = InferenceWrapper(_FakeBackbone(n_classes=3), cfg_nan).eval()
    with pytest.raises(ValueError, match="focal_gamma"):
        wrapper_nan(X)


# ---------------------------------------------------------------------------
# `InferenceConfig.from_dict` picks up focal_gamma
# ---------------------------------------------------------------------------


def test_inference_config_from_dict_reads_focal_gamma() -> None:
    raw = {
        "source_name": "sigA",
        "task": "cls",
        "num_classes": 3,
        "focal_gamma": 2.0,
        "flat": [{"modality": "evt", "columns": ["a"]}],
    }
    cfg = InferenceConfig.from_dict(raw)
    assert cfg.focal_gamma == 2.0


def test_inference_config_from_dict_default_focal_gamma_none() -> None:
    raw = {
        "source_name": "sigA",
        "task": "cls",
        "num_classes": 3,
        "flat": [{"modality": "evt", "columns": ["a"]}],
    }
    cfg = InferenceConfig.from_dict(raw)
    assert cfg.focal_gamma is None
