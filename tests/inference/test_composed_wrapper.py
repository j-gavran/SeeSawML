r"""InferenceWrapper composed-posterior mode.

With `weight_task` set the wrapper builds `z - log(c_ks) + log(max(w_bar, eps*lambda))`
for the pinned source, so its softmax is the physical posterior
`pi(k|x) ~ w_bar_k(x) q(k|x)` with the classifier's per-(source, class) class-weight
tilt removed. These tests drive a toy two-head backbone through the real wrapper.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from seesawml.inference.topk_model_average import CheckpointEnsemble
from seesawml.inference.wrapper import (
    InferenceConfig,
    InferenceFlatModality,
    InferenceWrapper,
)
from seesawml.models.tasks.classification import ClassificationTask
from seesawml.models.tasks.weight_regression_mdn import MDNWeightRegressionTask
from torch import nn

_K = 3
_M = 2
_PSCW = [[2.0, 0.5, 1.0], [4.0, 0.25, 1.0]]  # per-(source, class) c_ks
_LAMBDA = [[0.5, 1.0, 2.0], [0.6, 1.2, 2.4]]


def _softplus_inv(x: float) -> float:
    return math.log(math.expm1(x))


class _TwoHeadBackbone(nn.Module):
    """Toy backbone with classification + MDN weight heads and real task objects."""

    def __init__(self) -> None:
        super().__init__()
        self.composer = None
        self.source_name_to_source_id = {"srcA": 0, "srcB": 1}
        self.source_name_to_index = {"srcA": 0, "srcB": 1}
        self.tasks = [
            ClassificationTask(n_classes=_K, per_source_class_weight=_PSCW),
            MDNWeightRegressionTask(
                n_classes=_K,
                n_components=_M,
                sigma_eps=1e-6,
                task_name="weight_reg",
                lambda_per_source_class=_LAMBDA,
            ),
        ]

        gen = torch.Generator().manual_seed(0)
        self.w_cls = torch.randn(1, _K, generator=gen)
        self.w_reg = torch.randn(1, _K * _M * 3, generator=gen) * 0.3

    def forward(
        self,
        batch: dict[str, dict[str, torch.Tensor]],
        source_ids: torch.Tensor | None = None,
        source_name: str | None = None,
    ) -> dict[str, torch.Tensor]:
        x = batch["evt"]["a"]
        return {
            "classification": x.unsqueeze(-1) @ self.w_cls,
            "weight_reg": x.unsqueeze(-1) @ self.w_reg,
        }


def _config(**overrides) -> InferenceConfig:
    kwargs: dict[str, Any] = dict(
        source_name="srcA",
        task="classification",
        num_classes=_K,
        weight_task="weight_reg",
        composition_eps=1.0e-4,
        flat=[InferenceFlatModality(modality="evt", columns=["a"])],
    )
    kwargs.update(overrides)
    return InferenceConfig(**kwargs)


def test_composed_softmax_equals_manual_composition() -> None:
    backbone = _TwoHeadBackbone()
    wrapper = InferenceWrapper(backbone, _config()).eval()

    X = torch.tensor([[1.5], [-0.3], [2.0]])
    with torch.no_grad():
        out = wrapper(X)

        per_task = backbone({"evt": {"a": X[:, 0]}})
        weight_task = backbone.tasks[1]
        assert isinstance(weight_task, MDNWeightRegressionTask)
        q = torch.softmax(per_task["classification"] - torch.log(torch.tensor(_PSCW[0])), dim=-1)
        w_bar = weight_task.predicted_weight_all(per_task["weight_reg"], 0)
        w_bar = torch.clamp(w_bar, min=1.0e-4 * torch.tensor(_LAMBDA[0]))
        expected = (w_bar * q) / (w_bar * q).sum(dim=-1, keepdim=True)

    assert out.shape == (3, _K)
    assert torch.allclose(out.sum(dim=-1), torch.ones(3), atol=1e-6)
    assert torch.allclose(out, expected, atol=1e-6)


def test_composed_uses_pinned_source_row() -> None:
    backbone = _TwoHeadBackbone()
    w_a = InferenceWrapper(backbone, _config(source_name="srcA")).eval()
    w_b = InferenceWrapper(backbone, _config(source_name="srcB")).eval()

    assert w_a._source_name_index == 0
    assert w_b._source_name_index == 1

    X = torch.tensor([[1.0]])
    with torch.no_grad():
        # different c_ks and lambda rows -> different posteriors for the same input.
        # (source conditioning inside a real backbone would differ too; the toy
        # isolates the composition constants.)
        assert not torch.allclose(w_a(X), w_b(X), atol=1e-6)


def test_raw_logits_mode_emits_composable_logits() -> None:
    """num_classes=null: softmax of the returned logits equals the composed posterior."""
    backbone = _TwoHeadBackbone()
    w_probs = InferenceWrapper(backbone, _config()).eval()
    w_logits = InferenceWrapper(backbone, _config(num_classes=None)).eval()

    X = torch.tensor([[0.7], [-1.2]])
    with torch.no_grad():
        assert torch.allclose(torch.softmax(w_logits(X), dim=-1), w_probs(X), atol=1e-6)


def test_floor_engages_on_negative_means() -> None:
    backbone = _TwoHeadBackbone()
    # push every class-0 component mean strongly negative -> negative w_bar -> floored
    with torch.no_grad():
        params = backbone.w_reg.view(1, _K, _M, 3)
        params[0, 0, :, 1] = -3.0

    wrapper = InferenceWrapper(backbone, _config()).eval()
    X = torch.tensor([[1.0]])
    with torch.no_grad():
        out = wrapper(X)
        per_task = backbone({"evt": {"a": X[:, 0]}})
        assert isinstance(backbone.tasks[1], MDNWeightRegressionTask)
        w_bar = backbone.tasks[1].predicted_weight_all(per_task["weight_reg"], 0)
    assert w_bar[0, 0] < 0  # genuinely negative mean
    assert torch.isfinite(out).all()  # the floor kept the log defined
    assert (out > 0).all()


def test_missing_weight_task_raises() -> None:
    with pytest.raises(ValueError, match="'nope' is not on this model"):
        InferenceWrapper(_TwoHeadBackbone(), _config(weight_task="nope"))


def test_non_weight_head_task_is_rejected_by_the_protocol() -> None:
    """A task that exists but is not a `WeightHead` must fail naming the real problem."""
    backbone = _TwoHeadBackbone()
    backbone.tasks[1] = ClassificationTask(n_classes=_K)
    backbone.tasks[1].name = "weight_reg"
    with pytest.raises(ValueError, match="is a ClassificationTask, not a WeightHead"):
        InferenceWrapper(backbone, _config())


def test_classifier_without_auto_weights_composes_without_log_c() -> None:
    """No `per_source_class_weight` means no tilt to remove, so log c drops out."""
    backbone = _TwoHeadBackbone()
    backbone.tasks[0] = ClassificationTask(n_classes=_K)  # no per_source_class_weight
    wrapper = InferenceWrapper(backbone, _config()).eval()

    X = torch.tensor([[1.5], [-0.3]])
    with torch.no_grad():
        out = wrapper(X)

        per_task = backbone({"evt": {"a": X[:, 0]}})
        q = torch.softmax(per_task["classification"], dim=-1)
        assert isinstance(backbone.tasks[1], MDNWeightRegressionTask)
        w_bar = backbone.tasks[1].predicted_weight_all(per_task["weight_reg"], 0)
        w_bar = torch.clamp(w_bar, min=1.0e-4 * torch.tensor(_LAMBDA[0]))
        expected = (w_bar * q) / (w_bar * q).sum(dim=-1, keepdim=True)

    assert wrapper.wbar_manager is not None
    assert torch.equal(wrapper.wbar_manager.log_class_weight, torch.zeros(1, _K))
    assert torch.allclose(out, expected, atol=1e-6)


def test_auto_class_weight_tilt_is_accepted() -> None:
    """Stored `per_source_class_weight` is supported because `_log_c` removes it exactly."""
    InferenceWrapper(_TwoHeadBackbone(), _config())


def test_zero_class_weight_for_the_pinned_source_raises() -> None:
    """`class_weights: auto` writes 0 for a class the source has no events of, and `log 0` breaks the posterior.

    Only the pinned source counts: a zero in another source must not block its export.
    """
    backbone = _TwoHeadBackbone()
    backbone.tasks[0] = ClassificationTask(n_classes=_K, per_source_class_weight=[[2.0, 0.0, 1.0], [4.0, 0.25, 1.0]])
    X = torch.tensor([[1.0]])
    with torch.no_grad():
        with pytest.raises(ValueError, match="undefined"):
            InferenceWrapper(backbone, _config(source_name="srcA")).eval()(X)

        assert torch.isfinite(InferenceWrapper(backbone, _config(source_name="srcB")).eval()(X)).all()


def test_event_weighted_classifier_raises() -> None:
    backbone = _TwoHeadBackbone()
    backbone.tasks[0] = ClassificationTask(
        n_classes=_K,
        per_source_class_weight=_PSCW,
        use_2d_weights=True,
    )
    with pytest.raises(ValueError, match="must be trained unweighted"):
        InferenceWrapper(backbone, _config())


def test_no_weight_task_is_plain_wrapper() -> None:
    backbone = _TwoHeadBackbone()
    wrapper = InferenceWrapper(backbone, _config(weight_task=None)).eval()
    X = torch.tensor([[1.5], [-0.3]])
    with torch.no_grad():
        out = wrapper(X)
        per_task = backbone({"evt": {"a": X[:, 0]}})
        expected = torch.softmax(per_task["classification"], dim=-1)
    assert torch.allclose(out, expected, atol=1e-6)


@pytest.mark.parametrize("mode", CheckpointEnsemble.MODES)
def test_composed_checkpoint_ensemble_is_rejected(mode: str) -> None:
    """Task-wise ensemble reduction cannot preserve a composed posterior."""
    ensemble = CheckpointEnsemble([_TwoHeadBackbone(), _TwoHeadBackbone()], mode=mode)

    with pytest.raises(ValueError, match="Composed posterior is not supported for CheckpointEnsemble"):
        InferenceWrapper(ensemble, _config())


@pytest.mark.parametrize("bad_eps", [0.0, -1.0e-4, float("nan"), float("inf")])
def test_non_positive_or_non_finite_composition_eps_raises(bad_eps: float) -> None:
    """`nan <= 0` is False -- the guard must demand finite AND positive."""
    with pytest.raises(ValueError, match="composition_eps must be finite and > 0"):
        InferenceWrapper(_TwoHeadBackbone(), _config(composition_eps=bad_eps))


def test_config_from_dict_reads_composition_keys() -> None:
    raw = {
        "source_name": "srcA",
        "task": "classification",
        "num_classes": _K,
        "weight_task": "weight_reg",
        "composition_eps": 1.0e-3,
        "flat": [{"modality": "evt", "columns": ["a"]}],
    }
    cfg = InferenceConfig.from_dict(raw)
    assert cfg.weight_task == "weight_reg"
    assert cfg.composition_eps == pytest.approx(1.0e-3)
    # default: composition off
    raw.pop("weight_task")
    raw.pop("composition_eps")
    assert InferenceConfig.from_dict(raw).weight_task is None


def test_composed_wrapper_rejects_checkpoint_ensembles() -> None:
    """The ensemble combines the weight head's raw output like classifier logits
    (softmax-average by default), so a composed posterior over it is undefined --
    pre-guard it constructed cleanly and silently degenerated to the floored
    tilt-removed classifier."""
    from seesawml.inference.topk_model_average import CheckpointEnsemble

    ensemble = CheckpointEnsemble([_TwoHeadBackbone(), _TwoHeadBackbone()], mode="mean_prob")
    with pytest.raises(ValueError, match="CheckpointEnsemble"):
        InferenceWrapper(ensemble, _config())

    # a plain (uncomposed) wrapper over the same ensemble stays supported
    plain = _config(weight_task=None)
    InferenceWrapper(ensemble, plain)
