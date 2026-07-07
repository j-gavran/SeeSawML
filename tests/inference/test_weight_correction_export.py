"""Tests for the factorized MC-weight correction inference wrapper + ONNX deploy.

Covers the inference-wrapper / export slice of the factorized correction (guide
``docs/evaluation/weight_correction.md``):

* :class:`InferenceConfig` parses the `weight_correction` block in both `from_dict`
  and `from_embedders`, validates it, and enforces mutual exclusion with `focal_gamma`.
* :class:`MultiTaskInferenceWrapper` reuses :class:`InferenceWrapper`'s input slicing
  and pinned-source machinery but returns the **full** per-task dict (raw, no activation).
* :class:`DeployPhysicalPosterior` composes the physical posterior pi(k|x) and equals a
  hand-composition of the two heads; rows sum to 1; const_z equals softmax(logits+logZ).
* :class:`DeploySignalScore` reduces pi to a 1-D score summing the signal columns.
* The ONNX export takes **features-only** inputs (no MC weight, no label), the output is
  the composed posterior, onnxruntime matches torch, and the metadata sidecar records the
  `weight_correction` provenance (closing the provenance gap).

The weight head is exercised with a minimal local `_MeanWeightRegressionTaskStub` (a raw
K-column head, `act_out=None`) rather than the real `mean_weight_regression` task, so these
tests do not hard-depend on the timing of the task's implementation. What matters
for this slice is a real multi-task backbone whose `forward` returns `{classifier, weight}`.
"""

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from seesawml.calibration.weight_composition import (
    compose_physical_posterior,
    constant_z_posterior,
)
from seesawml.inference.onnx_export import ONNXExporter
from seesawml.inference.weight_correction import (
    DeployPhysicalPosterior,
    DeploySignalScore,
    resolve_export_weight_correction,
    weight_correction_metadata,
)
from seesawml.inference.wrapper import (
    InferenceConfig,
    InferenceJaggedModality,
    MultiTaskInferenceWrapper,
    WeightCorrectionConfig,
)
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.config import FieldSpec
from seesawml.models.embeddings.embedders import ParticleEmbedder, SourceConditioningConfig
from seesawml.models.sets.deep_sets import DeepSets, DeepSetsConfig
from seesawml.models.attention.pooling import PoolingConfig
from seesawml.models.tasks.base import HeadConfig, Task, make_head
from seesawml.models.tasks.classification import ClassificationTask
from torch import nn

_CLS_TASK = "cls"
_WREG_TASK = "wreg"
_K = 3
_DIM = 16
_MAX_OBJECTS = 4
_JET_COLS = ["jet_pt", "jet_eta", "jet_phi", "jet_e"]
_Z = [0.5, 1.0, 2.0]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _onnxruntime_or_skip() -> Any:
    try:
        import onnxruntime as ort
    except ImportError:
        pytest.skip("onnxruntime not installed; skipping numerical-equivalence check")
    return ort


class _MeanWeightRegressionTaskStub(Task):
    """Minimal stand-in for the `mean_weight_regression` task: a raw K-column head.

    Mirrors the contract's head spec (``output_dim=K``, ``act_out=None`` -> raw outputs)
    without depending on `weight_regression.py`. Not registered (the backbone
    accepts `Task` instances directly), so it can never collide with the real task.
    """

    name = _WREG_TASK

    def __init__(self, n_classes: int) -> None:
        super().__init__(task_name=_WREG_TASK)
        self.n_classes = int(n_classes)

    @property
    def output_dim(self) -> int:
        return self.n_classes

    def loss(self, logits: torch.Tensor, view: Any, stage: str | None = None) -> torch.Tensor:
        return logits.sum() * 0.0  # unused in inference tests

    def build_head(self, embedding_dim: int, head_config: HeadConfig | None = None) -> nn.Module:
        return make_head(embedding_dim, self.n_classes, HeadConfig(n_layers=1, act_out=None))


def _make_multitask_backbone(seed: int = 0) -> DeepSets:
    """Real `DeepSets` with a classifier head + a K-column weight-regression head."""
    torch.manual_seed(seed)
    emb = ParticleEmbedder(
        fields=[FieldSpec(name=c, kind="continuous", transform="none") for c in _JET_COLS],
        dim=_DIM,
        modality_name="jets",
    )
    composer = Composer(
        embedders={"jets": emb},
        dim=_DIM,
        expected_max_tokens={"jets": _MAX_OBJECTS},
        add_cls=False,
        n_registers=0,
        needs_kinematics=False,
    )
    tasks = [
        ClassificationTask(n_classes=_K, loss_name="ce", task_name=_CLS_TASK),
        _MeanWeightRegressionTaskStub(_K),
    ]
    model = DeepSets(
        attn_config=None,
        tasks=tasks,
        model_config=DeepSetsConfig(
            embedding_dim=_DIM,
            encoder_layers=1,
            decoder_layers=1,
            norm_type="LayerNorm",
            set_pooling="mean",
            use_residual=True,
        ),
        composer=composer,
        stream_fuser=None,
        use_varlen=False,
        modality_dropout_p=0.0,
        source_conditioning_config=SourceConditioningConfig(n_sources=0, mode="additive"),
        moe_config=None,
        source_film_config=None,
        pooling_config=PoolingConfig(kind="class", mode="shared"),
    )
    model.eval()
    return model


def _wc(mode: str = "full", z: list[float] | None = None, standardize_by_z: bool = True) -> WeightCorrectionConfig:
    return WeightCorrectionConfig(
        mode=mode,
        classifier_task=_CLS_TASK,
        weight_task=_WREG_TASK,
        eps=1e-4,
        standardize_by_z=standardize_by_z,
        z_per_class=z,
    )


def _cfg(mode: str = "full", z: list[float] | None = None, standardize_by_z: bool = True) -> InferenceConfig:
    return InferenceConfig(
        source_id=0,
        source_name="2L_Run2",
        task=_CLS_TASK,
        num_classes=_K,
        flat=[],
        jagged=[
            InferenceJaggedModality(
                modality="jets",
                columns=list(_JET_COLS),
                valid_type_field="jet_type",
                valid_type_values=[2],
                onnx_input="X_jets",
            ),
        ],
        weight_correction=_wc(mode=mode, z=z, standardize_by_z=standardize_by_z),
    )


def _jet_input(b: int, seed: int = 1) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((b, _MAX_OBJECTS, len(_JET_COLS) + 1)).astype(np.float32)
    x[..., -1] = 2.0  # jet_type == keep value -> valid
    x[0, -1, -1] = 0.0  # mark one slot invalid
    return torch.from_numpy(x)


# ---------------------------------------------------------------------------
# InferenceConfig.weight_correction parsing
# ---------------------------------------------------------------------------


class TestWeightCorrectionConfigParsing:
    def test_from_dict_full(self) -> None:
        raw = {
            "source_name": "s",
            "task": _CLS_TASK,
            "num_classes": _K,
            "weight_correction": {
                "mode": "full",
                "classifier_task": _CLS_TASK,
                "weight_task": _WREG_TASK,
                "eps": 1e-3,
                "standardize_by_z": False,
                "z_per_class": [1.0, 2.0, 3.0],
            },
        }
        cfg = InferenceConfig.from_dict(raw)
        wc = cfg.weight_correction
        assert wc is not None
        assert wc.mode == "full"
        assert wc.classifier_task == _CLS_TASK
        assert wc.weight_task == _WREG_TASK
        assert wc.eps == pytest.approx(1e-3)
        assert wc.standardize_by_z is False
        assert wc.z_per_class == [1.0, 2.0, 3.0]

    def test_from_embedders_full(self) -> None:
        embedders = {
            "jet": {"kind": "particle", "fields": [{"name": c} for c in _JET_COLS]},
        }
        inference_raw = {
            "source_id": 0,
            "source_name": "2L_Run2",
            "task": _CLS_TASK,
            "num_classes": _K,
            "modality_overrides": {
                "jet": {"valid_type_field": "jet_type", "valid_type_values": [2], "onnx_input": "X_jets"},
            },
            "weight_correction": {
                "mode": "const_z",
                "classifier_task": _CLS_TASK,
                "z_per_class": [0.5, 1.0, 2.0],
            },
        }
        cfg = InferenceConfig.from_embedders(embedders, inference_raw)
        wc = cfg.weight_correction
        assert wc is not None
        assert wc.mode == "const_z"
        assert wc.classifier_task == _CLS_TASK
        assert wc.weight_task is None  # not needed in const_z
        assert wc.z_per_class == [0.5, 1.0, 2.0]

    def test_absent_parses_to_none(self) -> None:
        # no `weight_correction` block -> disabled (there is no enabled flag)
        base = {"source_name": "s", "task": _CLS_TASK}
        assert InferenceConfig.from_dict(base).weight_correction is None

    def test_full_requires_weight_task(self) -> None:
        with pytest.raises(ValueError, match="weight_task is required for mode='full'"):
            WeightCorrectionConfig(mode="full", classifier_task=_CLS_TASK)

    def test_requires_classifier_task(self) -> None:
        with pytest.raises(ValueError, match="classifier_task is required"):
            WeightCorrectionConfig(mode="const_z", classifier_task=None)

    def test_bad_mode_rejected(self) -> None:
        with pytest.raises(ValueError, match="mode must be one of"):
            WeightCorrectionConfig(mode="weird", classifier_task=_CLS_TASK, weight_task=_WREG_TASK)

    def test_nonpositive_eps_rejected(self) -> None:
        with pytest.raises(ValueError, match="eps must be > 0"):
            WeightCorrectionConfig(mode="full", classifier_task=_CLS_TASK, weight_task=_WREG_TASK, eps=0.0)

    def test_z_per_class_min_two_classes(self) -> None:
        with pytest.raises(ValueError, match="K >= 2"):
            WeightCorrectionConfig(mode="const_z", classifier_task=_CLS_TASK, z_per_class=[1.0])

    def test_focal_and_weight_correction_mutually_exclusive(self) -> None:
        with pytest.raises(ValueError, match="mutually exclusive"):
            InferenceConfig(
                source_name="s",
                task=_CLS_TASK,
                num_classes=_K,
                focal_gamma=2.0,
                weight_correction=_wc(z=_Z),
            )

    @pytest.mark.parametrize("gamma", [None, 0, 0.0])
    def test_focal_gamma_off_coexists_with_weight_correction(self, gamma: float | None) -> None:
        # focal_gamma is the identity at 0 (the documented "off" idiom, also what the
        # closure config uses), so it must NOT trip the mutual-exclusion guard - only a
        # strictly-positive gamma rewrites the posterior. Regression for the closure
        # crash where `focal_gamma: 0` raised at InferenceConfig construction.
        cfg = InferenceConfig(
            source_name="s",
            task=_CLS_TASK,
            num_classes=_K,
            focal_gamma=gamma,
            weight_correction=_wc(z=_Z),
        )
        assert cfg.focal_gamma == gamma


# ---------------------------------------------------------------------------
# MultiTaskInferenceWrapper
# ---------------------------------------------------------------------------


class TestMultiTaskInferenceWrapper:
    def test_returns_full_dict_with_both_keys_and_shapes(self) -> None:
        bb = _make_multitask_backbone()
        mtw = MultiTaskInferenceWrapper(backbone=bb, cfg=_cfg("full", _Z))
        b = 5
        out = mtw(_jet_input(b))
        assert isinstance(out, dict)
        assert set(out) == {_CLS_TASK, _WREG_TASK}
        assert out[_CLS_TASK].shape == (b, _K)
        assert out[_WREG_TASK].shape == (b, _K)

    def test_reuses_slicing_matches_single_task_logits(self) -> None:
        """The shared `_run_backbone` path means the multitask dict's classifier column is
        bit-identical to what the single-task wrapper would select before activation."""
        from seesawml.inference.wrapper import InferenceWrapper

        bb = _make_multitask_backbone()
        single_cfg = InferenceConfig(
            source_id=0,
            source_name="2L_Run2",
            task=_CLS_TASK,
            num_classes=None,  # raw logits
            flat=[],
            jagged=[
                InferenceJaggedModality(
                    modality="jets",
                    columns=list(_JET_COLS),
                    valid_type_field="jet_type",
                    valid_type_values=[2],
                    onnx_input="X_jets",
                ),
            ],
        )
        single = InferenceWrapper(backbone=bb, cfg=single_cfg)
        multi = MultiTaskInferenceWrapper(backbone=bb, cfg=_cfg("full", _Z))
        x = _jet_input(4)
        with torch.inference_mode():
            single_logits = single(x)  # raw logits (num_classes=None)
            multi_logits = multi(x)[_CLS_TASK]
        assert torch.equal(single_logits, multi_logits)


# ---------------------------------------------------------------------------
# DeployPhysicalPosterior / DeploySignalScore (torch-side)
# ---------------------------------------------------------------------------


class TestDeployModulesTorch:
    def test_physical_posterior_equals_hand_composition_full(self) -> None:
        bb = _make_multitask_backbone()
        mtw = MultiTaskInferenceWrapper(backbone=bb, cfg=_cfg("full", _Z))
        dep = DeployPhysicalPosterior(mtw, _wc(z=_Z), _Z).eval()

        x = _jet_input(6)
        with torch.inference_mode():
            pi = dep(x)
            raw = mtw(x)
            q = torch.softmax(raw[_CLS_TASK], dim=-1)
            g = raw[_WREG_TASK] * torch.tensor(_Z)  # standardize_by_z=True -> de-standardize
            pi_hand = compose_physical_posterior(q, g, torch.tensor(_Z), eps=1e-4)

        assert pi.shape == (6, _K)
        torch.testing.assert_close(pi, pi_hand, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(pi.sum(dim=-1), torch.ones(6), atol=1e-6, rtol=0.0)

    def test_physical_posterior_standardize_false(self) -> None:
        bb = _make_multitask_backbone()
        mtw = MultiTaskInferenceWrapper(backbone=bb, cfg=_cfg("full", _Z, standardize_by_z=False))
        dep = DeployPhysicalPosterior(mtw, _wc(z=_Z, standardize_by_z=False), _Z).eval()

        x = _jet_input(4)
        with torch.inference_mode():
            pi = dep(x)
            raw = mtw(x)
            q = torch.softmax(raw[_CLS_TASK], dim=-1)
            g = raw[_WREG_TASK]  # standardize_by_z=False -> head IS bar_w_k directly
            pi_hand = compose_physical_posterior(q, g, torch.tensor(_Z), eps=1e-4)
        torch.testing.assert_close(pi, pi_hand, atol=1e-6, rtol=1e-5)

    def test_negative_weight_head_gets_floored(self) -> None:
        """A weight head that emits a strongly negative column must be floored at eps*Z so
        the posterior stays a valid simplex point (derivation L4)."""
        bb = _make_multitask_backbone()
        mtw = MultiTaskInferenceWrapper(backbone=bb, cfg=_cfg("full", _Z))
        # force the weight head to emit a large-negative constant in every column
        with torch.no_grad():
            wreg_head = bb.heads[_WREG_TASK]
            for p in wreg_head.parameters():
                p.zero_()
            wreg_head.fc_out.bias.fill_(-10.0)  # head output ~ -10 everywhere
        dep = DeployPhysicalPosterior(mtw, _wc(z=_Z), _Z).eval()
        x = _jet_input(5)
        with torch.inference_mode():
            pi = dep(x)
        assert torch.isfinite(pi).all()
        torch.testing.assert_close(pi.sum(dim=-1), torch.ones(5), atol=1e-6, rtol=0.0)
        assert (pi >= 0).all()

    def test_const_z_equals_softmax_logits_plus_logz(self) -> None:
        bb = _make_multitask_backbone()
        mtw = MultiTaskInferenceWrapper(backbone=bb, cfg=_cfg("const_z", _Z))
        dep = DeployPhysicalPosterior(mtw, _wc(mode="const_z", z=_Z), _Z).eval()

        x = _jet_input(5)
        with torch.inference_mode():
            pi = dep(x)
            logits = mtw(x)[_CLS_TASK]
            pi_hand = constant_z_posterior(logits, torch.tensor(_Z))
        torch.testing.assert_close(pi, pi_hand, atol=1e-6, rtol=1e-5)

    def test_signal_score_sums_right_columns(self) -> None:
        bb = _make_multitask_backbone()
        mtw = MultiTaskInferenceWrapper(backbone=bb, cfg=_cfg("full", _Z))
        wc = _wc(z=_Z)
        dep = DeployPhysicalPosterior(mtw, wc, _Z).eval()
        mask = [False, True, True]
        score_mod = DeploySignalScore(mtw, wc, _Z, mask).eval()

        x = _jet_input(6)
        with torch.inference_mode():
            pi = dep(x)
            score = score_mod(x)
        assert score.shape == (6, 1)
        torch.testing.assert_close(score, pi[:, [1, 2]].sum(dim=-1, keepdim=True), atol=1e-6, rtol=1e-5)

    def test_signal_score_rejects_wrong_length_mask(self) -> None:
        bb = _make_multitask_backbone()
        mtw = MultiTaskInferenceWrapper(backbone=bb, cfg=_cfg("full", _Z))
        with pytest.raises(ValueError, match="length"):
            DeploySignalScore(mtw, _wc(z=_Z), _Z, [True, False])  # len 2 != K=3

    def test_signal_score_rejects_empty_mask(self) -> None:
        bb = _make_multitask_backbone()
        mtw = MultiTaskInferenceWrapper(backbone=bb, cfg=_cfg("full", _Z))
        with pytest.raises(ValueError, match="selects no classes"):
            DeploySignalScore(mtw, _wc(z=_Z), _Z, [False, False, False])


# ---------------------------------------------------------------------------
# ONNX export: features-only input, onnxruntime parity, provenance metadata
# ---------------------------------------------------------------------------


class TestONNXExport:
    def test_exporter_uses_multitask_wrapper_and_deploy_module(self) -> None:
        bb = _make_multitask_backbone()
        exp = ONNXExporter(
            backbone=bb,
            inference_cfg=_cfg("full", _Z),
            output_dir="/tmp",
            composer_max_tokens={"jets": _MAX_OBJECTS},
        )
        assert isinstance(exp.wrapper, MultiTaskInferenceWrapper)
        assert isinstance(exp._deploy_module, DeployPhysicalPosterior)
        assert exp._output_kind == "physical_posterior"
        assert exp._output_name() == "probs"

    def test_exporter_unresolved_z_raises(self) -> None:
        bb = _make_multitask_backbone()
        with pytest.raises(ValueError, match="z_per_class.*unresolved"):
            ONNXExporter(
                backbone=bb,
                inference_cfg=_cfg("full", z=None),  # z omitted, not resolved
                output_dir="/tmp",
                composer_max_tokens={"jets": _MAX_OBJECTS},
            )

    def test_exporter_rejects_ml_mass_with_weight_correction(self) -> None:
        bb = _make_multitask_backbone()
        cfg = _cfg("full", _Z)
        # add a flat modality with an mlmass column + set ml_mass
        from seesawml.inference.wrapper import InferenceFlatModality

        cfg.flat = [InferenceFlatModality(modality="events", columns=["mlmass", "mbb"])]
        cfg.ml_mass = 125.0
        with pytest.raises(ValueError, match="ml_mass.*together with .weight_correction"):
            ONNXExporter(backbone=bb, inference_cfg=cfg, output_dir="/tmp", composer_max_tokens={"jets": _MAX_OBJECTS})

    def test_export_writes_onnx_and_provenance_metadata(self, tmp_path: Path) -> None:
        bb = _make_multitask_backbone()
        exp = ONNXExporter(
            backbone=bb,
            inference_cfg=_cfg("full", _Z),
            output_dir=tmp_path,
            composer_max_tokens={"jets": _MAX_OBJECTS},
            class_labels={"c0": 0, "c1": 1, "c2": 2},
        )
        onnx_path = exp.export("wc_full")
        assert onnx_path.is_file()

        # export() writes into a timestamped bundle dir under output_dir
        md = json.loads((onnx_path.parent / "wc_full_metadata.json").read_text())
        assert md["output"] == "physical_posterior"
        wc_md = md["weight_correction"]
        assert wc_md["method"] == "factorized_mc_weight"
        assert wc_md["mode"] == "full"
        assert wc_md["classifier_task"] == _CLS_TASK
        assert wc_md["weight_task"] == _WREG_TASK
        assert wc_md["eps"] == pytest.approx(1e-4)
        assert wc_md["standardize_by_z"] is True
        assert wc_md["z_per_class"] == _Z
        # the composed export records the classifier classes as the K output columns
        assert md["class_labels"] == {"c0": 0, "c1": 1, "c2": 2}

    def test_export_inputs_are_features_only(self, tmp_path: Path) -> None:
        """The ONNX graph must take features only: no MC-weight input, no label input."""
        ort = _onnxruntime_or_skip()
        bb = _make_multitask_backbone()
        exp = ONNXExporter(
            backbone=bb,
            inference_cfg=_cfg("full", _Z),
            output_dir=tmp_path,
            composer_max_tokens={"jets": _MAX_OBJECTS},
        )
        onnx_path = exp.export("wc_feat_only")

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        input_names = [i.name for i in sess.get_inputs()]
        assert input_names == ["X_jets"], f"expected features-only input, got {input_names}"
        # no input is named like a weight / label / target
        for n in input_names:
            assert not any(tok in n.lower() for tok in ("weight", "label", "target", "_w", "truth"))
        # output is a single probability vector, batch dim dynamic
        outputs = sess.get_outputs()
        assert [o.name for o in outputs] == ["probs"]
        assert outputs[0].shape[0] in ("batch", None) or isinstance(outputs[0].shape[0], str)

    def test_onnxruntime_matches_torch_full(self, tmp_path: Path) -> None:
        ort = _onnxruntime_or_skip()
        bb = _make_multitask_backbone()
        exp = ONNXExporter(
            backbone=bb,
            inference_cfg=_cfg("full", _Z),
            output_dir=tmp_path,
            composer_max_tokens={"jets": _MAX_OBJECTS},
        )
        onnx_path = exp.export("wc_full_parity")

        x = _jet_input(7, seed=3)
        # torch reference: a fresh deploy module over the SAME (post-export, dense) wrapper
        ref = DeployPhysicalPosterior(exp.wrapper, _wc(z=_Z), _Z).eval()
        with torch.inference_mode():
            torch_out = ref(x).cpu().numpy()

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(["probs"], {"X_jets": x.cpu().numpy()})[0]
        np.testing.assert_allclose(torch_out, ort_out, atol=1e-4, rtol=1e-3)
        # rows sum to 1 in the exported graph too
        np.testing.assert_allclose(ort_out.sum(axis=-1), np.ones(7), atol=1e-4)

    def test_onnxruntime_matches_torch_const_z(self, tmp_path: Path) -> None:
        ort = _onnxruntime_or_skip()
        bb = _make_multitask_backbone()
        exp = ONNXExporter(
            backbone=bb,
            inference_cfg=_cfg("const_z", _Z),
            output_dir=tmp_path,
            composer_max_tokens={"jets": _MAX_OBJECTS},
        )
        onnx_path = exp.export("wc_constz_parity")

        x = _jet_input(5, seed=4)
        ref = DeployPhysicalPosterior(exp.wrapper, _wc(mode="const_z", z=_Z), _Z).eval()
        with torch.inference_mode():
            torch_out = ref(x).cpu().numpy()
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(["probs"], {"X_jets": x.cpu().numpy()})[0]
        np.testing.assert_allclose(torch_out, ort_out, atol=1e-4, rtol=1e-3)

    def test_export_signal_score_one_d_output(self, tmp_path: Path) -> None:
        ort = _onnxruntime_or_skip()
        bb = _make_multitask_backbone()
        exp = ONNXExporter(
            backbone=bb,
            inference_cfg=_cfg("full", _Z),
            output_dir=tmp_path,
            composer_max_tokens={"jets": _MAX_OBJECTS},
            signal_mask=[False, True, True],
        )
        assert isinstance(exp._deploy_module, DeploySignalScore)
        assert exp._output_kind == "signal_score"
        assert exp._output_name() == "score"

        onnx_path = exp.export("wc_score")
        md = json.loads((onnx_path.parent / "wc_score_metadata.json").read_text())
        assert md["output"] == "signal_score"

        x = _jet_input(4, seed=5)
        ref = DeploySignalScore(exp.wrapper, _wc(z=_Z), _Z, [False, True, True]).eval()
        with torch.inference_mode():
            torch_out = ref(x).cpu().numpy()
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(["score"], {"X_jets": x.cpu().numpy()})[0]
        assert ort_out.shape == (4, 1)
        np.testing.assert_allclose(torch_out, ort_out, atol=1e-4, rtol=1e-3)


# ---------------------------------------------------------------------------
# `weight_correction_metadata` + `resolve_export_weight_correction` (CLI resolver hook)
# ---------------------------------------------------------------------------


class TestProvenanceAndResolver:
    def testweight_correction_metadata_const_z_drops_weight_task(self) -> None:
        # const_z never reads the weight head; provenance must reflect that
        wc = WeightCorrectionConfig(mode="const_z", classifier_task=_CLS_TASK, weight_task=_WREG_TASK, z_per_class=_Z)
        md = weight_correction_metadata(wc, _Z)
        assert md["mode"] == "const_z"
        assert md["weight_task"] is None
        assert md["z_per_class"] == _Z

    def test_resolver_recovers_z_from_blob(self) -> None:
        cfg = _cfg("full", z=None)  # z omitted
        blob = {
            "hyper_parameters": {
                "model_conf": {
                    "tasks": [
                        {"task_name": _CLS_TASK, "kind": "classification"},
                        {"task_name": _WREG_TASK, "kind": "mean_weight_regression", "z_per_class": [0.5, 1.0, 2.0]},
                    ]
                }
            }
        }
        resolve_export_weight_correction(cfg, blob)
        assert cfg.weight_correction is not None
        assert cfg.weight_correction.z_per_class == [0.5, 1.0, 2.0]

    def test_resolver_explicit_z_wins(self) -> None:
        cfg = _cfg("full", z=[9.0, 9.0, 9.0])
        blob = {
            "hyper_parameters": {"model_conf": {"tasks": [{"task_name": _WREG_TASK, "z_per_class": [1.0, 1.0, 1.0]}]}}
        }
        resolve_export_weight_correction(cfg, blob)
        assert cfg.weight_correction is not None
        assert cfg.weight_correction.z_per_class == [9.0, 9.0, 9.0]  # config value untouched

    def test_resolver_missing_z_raises(self) -> None:
        cfg = _cfg("full", z=None)
        blob = {"hyper_parameters": {"model_conf": {"tasks": [{"task_name": _WREG_TASK}]}}}  # no z baked
        with pytest.raises(RuntimeError, match="could not resolve `z_per_class`"):
            resolve_export_weight_correction(cfg, blob)

    def test_resolver_warns_on_weighted_classifier(self, caplog: pytest.LogCaptureFixture) -> None:
        cfg = _cfg("full", z=_Z)
        blob = {"hyper_parameters": {"model_conf": {"tasks": [{"task_name": _CLS_TASK, "use_mc_weights": True}]}}}
        with caplog.at_level(logging.WARNING):
            resolve_export_weight_correction(cfg, blob)
        assert any("WEIGHTED" in r.message for r in caplog.records)
        assert any("use_mc_weights" in r.message for r in caplog.records)

    def test_resolver_warns_on_near_zero_z(self, caplog: pytest.LogCaptureFixture) -> None:
        cfg = _cfg("const_z", z=[1e-9, 1.0, 2.0])
        with caplog.at_level(logging.WARNING):
            resolve_export_weight_correction(cfg, {})
        assert any("near-zero" in r.message for r in caplog.records)

    def test_resolver_noop_when_disabled(self) -> None:
        cfg = InferenceConfig(source_name="s", task=_CLS_TASK, num_classes=_K, weight_correction=None)
        resolve_export_weight_correction(cfg, {})  # must not raise
        assert cfg.weight_correction is None
