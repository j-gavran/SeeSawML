import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
import torch
from omegaconf import OmegaConf
from seesawml.inference.onnx_export import (
    ONNXExporter,
    _force_math_sdp_backend,
    _is_varlen_backbone,
    dense_backbone,
    resolve_checkpoints,
    resolve_source_training_yields,
)
from seesawml.inference.wrapper import (
    InferenceConfig,
    InferenceFlatModality,
    InferenceJaggedModality,
)
from seesawml.models.attention.attend import Attend, VarlenAttend
from seesawml.models.attention.config import AttentionBlockConfig, AttentionEncoderConfig
from seesawml.models.attention.particle_attention.config import (
    METConfig,
    ParticleAttentionConfig,
    ParticleFeatureSpec,
    ParticleTransformerConfig,
)
from seesawml.models.attention.particle_attention.particle_transformer import ParticleTransformer
from seesawml.models.attention.pooling import PoolingConfig
from seesawml.models.components.stream_fuser import ClassAttentionConfig, StreamFuser
from seesawml.models.dnn import DNN, DNNConfig
from seesawml.models.embeddings.composer import Composer, ComposerAux
from seesawml.models.embeddings.config import FieldSpec
from seesawml.models.embeddings.embedders import EventEmbedder, ParticleEmbedder, SourceConditioningConfig
from seesawml.models.sets.deep_sets import DeepSets, DeepSetsConfig
from seesawml.models.tasks.classification import ClassificationTask
from seesawml.models.tasks.weight_regression import MeanWeightRegressionTask
from seesawml.models.tasks.weight_regression_mdn import MDNWeightRegressionTask
from seesawml.training.train import load_checkpoint
from torch import nn

_TASK_NAME = "classification"
_N_CLASSES = 3
_DIM = 16
_MAX_OBJECTS = 4
_FLAT_COLS = ["mbb", "mcc"]


def test_inference_checkpoint_load_can_skip_retired_trackers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Old training trackers must not prevent an inference-only checkpoint load."""
    model_conf = OmegaConf.create(
        {
            "backbone": {"compile": False},
            "trackers": {"legacy": {"kind": "retired_tracker"}},
        }
    )
    checkpoint = tmp_path / "legacy-trackers.ckpt"
    torch.save(
        {
            "hyper_parameters": {
                "model_conf": model_conf,
                "sources_conf": {},
                "dataset_conf": {},
            },
            "composer_aux": ComposerAux(),
            "state_dict": {},
        },
        checkpoint,
    )

    captured: dict[str, Any] = {}

    def _build_stub(**kwargs: Any) -> nn.Module:
        captured["model_conf"] = kwargs["model_conf"]
        return nn.Module()

    monkeypatch.setattr("seesawml.training.train.build_unified_module", _build_stub)

    load_checkpoint(str(checkpoint), disable_trackers=True)

    assert OmegaConf.to_container(captured["model_conf"].trackers, resolve=True) == {}


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _onnxruntime_or_skip() -> Any:
    try:
        import onnxruntime as ort
    except ImportError:
        pytest.skip("onnxruntime not installed; skipping numerical-equivalence check")
    return ort


def _verify_metadata_common(metadata_path: Path, expected_inputs: list[str], n_classes: int) -> dict[str, Any]:
    assert metadata_path.is_file(), f"missing sidecar: {metadata_path}"
    with metadata_path.open() as f:
        md: dict[str, Any] = json.load(f)

    assert md["output"] == "probabilities"
    for name in expected_inputs:
        assert name in md["feature_names"], f"missing feature_names[{name!r}]: {md['feature_names']}"

    assert md["class_labels"] == {f"c{i}": i for i in range(n_classes)}

    return md


# ---------------------------------------------------------------------------
# Real-backbone factories
# ---------------------------------------------------------------------------


def _make_jet_embedder(dim: int) -> ParticleEmbedder:
    fields = [
        FieldSpec(name="jet_pt", kind="continuous", transform="none"),
        FieldSpec(name="jet_eta", kind="continuous", transform="none"),
        FieldSpec(name="jet_phi", kind="continuous", transform="none"),
        FieldSpec(name="jet_e", kind="continuous", transform="none"),
    ]
    return ParticleEmbedder(fields=fields, dim=dim, modality_name="jets")


def _make_jagged_only_composer(dim: int, *, add_cls: bool) -> Composer:
    return Composer(
        embedders={"jets": _make_jet_embedder(dim)},
        dim=dim,
        expected_max_tokens={"jets": _MAX_OBJECTS},
        add_cls=add_cls,
        n_registers=0,
        needs_kinematics=False,
    )


def _classification_task() -> ClassificationTask:
    return ClassificationTask(n_classes=_N_CLASSES, loss_name="ce", task_name=_TASK_NAME)


def _make_real_deep_sets() -> DeepSets:
    composer = _make_jagged_only_composer(_DIM, add_cls=False)
    model = DeepSets(
        attn_config=None,
        tasks=_classification_task(),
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
        source_conditioning_config=SourceConditioningConfig(n_sources=0, mode="additive"),
        moe_config=None,
        pooling_config=PoolingConfig(kind="class", mode="shared"),
    )
    model.eval()
    return model


def _make_real_particle_transformer() -> ParticleTransformer:
    composer = _make_jagged_only_composer(_DIM, add_cls=True)
    block = AttentionBlockConfig(
        embedding_dim=_DIM,
        heads=2,
        dim_head=8,
        attn_dropout=0.0,
        ff_hidden_mult=2,
        ff_dropout=0.0,
        ff_block_variant="SwiGLU",
        norm_type="LayerNorm",
        qk_norm_type=None,
        talking_heads=False,
        sdp_backend=None,
    )
    attn = AttentionEncoderConfig(block=block, depth=1)
    particle_attention = ParticleAttentionConfig(
        specs=[
            ParticleFeatureSpec(
                object_name="jets",
                pt="jet_pt",
                eta="jet_eta",
                phi="jet_phi",
                energy="jet_e",
                quantities=("delta_r", "kt", "z", "m2"),
            ),
        ],
    )
    model = ParticleTransformer(
        attn_config=attn,
        tasks=_classification_task(),
        model_config=ParticleTransformerConfig(particle_attention=particle_attention),
        composer=composer,
        stream_fuser=None,
        use_varlen=False,
        source_conditioning_config=SourceConditioningConfig(n_sources=0, mode="additive"),
        moe_config=None,
        pooling_config=PoolingConfig(kind="class", mode="shared"),
    )
    model.eval()
    return model


def _real_jagged_only_cfg() -> InferenceConfig:
    return InferenceConfig(
        source_id=0,
        source_name="2L_Run2",
        task=_TASK_NAME,
        num_classes=_N_CLASSES,
        flat=[],
        jagged=[
            InferenceJaggedModality(
                modality="jets",
                columns=["jet_pt", "jet_eta", "jet_phi", "jet_e"],
                valid_type_field="jet_type",
                valid_type_values=[2],
                onnx_input="X_jets",
            ),
        ],
    )


def _make_real_flat_only_deep_sets() -> DeepSets:
    """Flat-only DeepSets: events-only composer + StreamFuser prepending events onto an empty main."""
    events = EventEmbedder(
        fields=[FieldSpec(name=c, kind="continuous", transform="none") for c in _FLAT_COLS],
        dim=_DIM,
        n_tokens=1,
        modality_name="events",
    )
    composer = Composer(
        embedders={"events": events},
        dim=_DIM,
        add_cls=False,
        n_registers=0,
        needs_kinematics=False,
    )
    fuser = StreamFuser(
        dim=_DIM,
        pre_backbone_groups=["events"],
        class_attn_groups=None,
        pass_through_groups=(),
    )
    model = DeepSets(
        attn_config=None,
        tasks=_classification_task(),
        model_config=DeepSetsConfig(
            embedding_dim=_DIM,
            encoder_layers=1,
            decoder_layers=1,
            norm_type="LayerNorm",
            set_pooling="mean",
            use_residual=True,
        ),
        composer=composer,
        stream_fuser=fuser,
        use_varlen=False,
        source_conditioning_config=SourceConditioningConfig(n_sources=0, mode="additive"),
        moe_config=None,
        pooling_config=PoolingConfig(kind="class", mode="shared"),
    )
    model.eval()
    return model


def _make_real_dnn() -> DNN:
    """Flat-only DNN: the standardized events fields go straight into the feed-forward body."""
    events = EventEmbedder(
        fields=[FieldSpec(name=c, kind="continuous", transform="none") for c in _FLAT_COLS],
        dim=_DIM,
        modality_name="events",
        skip_embedder=True,
    )
    composer = Composer(embedders={"events": events}, dim=_DIM, add_cls=False)
    model = DNN(
        tasks=_classification_task(),
        model_config=DNNConfig(depth=2, ff_block_variant="SwiGLU", standardize_continuous=True),
        composer=composer,
    )
    model.eval()
    return model


def _make_real_particle_transformer_prepended_events(
    kinematics_dtype: str = "float32", with_met: bool = False
) -> ParticleTransformer:
    """ParticleTransformer whose stream carries a prepended event token.

    The pairwise bias then covers fewer tokens than the stream, so it has to be
    scattered onto the full token axis (`_finalize_bias`). Every other real
    variant has `stream_fuser=None`, where the bias already spans the stream and
    the scatter is skipped, so this is the only export that exercises it.

    `with_met` adds the MET pair channels, with the two event columns standing
    in for the MET `pt` and `phi`.
    """
    met = METConfig(event_modality="events", pt=_FLAT_COLS[0], phi=_FLAT_COLS[1]) if with_met else None
    events = EventEmbedder(
        fields=[FieldSpec(name=c, kind="continuous", transform="none") for c in _FLAT_COLS],
        dim=_DIM,
        n_tokens=1,
        modality_name="events",
    )
    composer = Composer(
        embedders={"jets": _make_jet_embedder(_DIM), "events": events},
        dim=_DIM,
        expected_max_tokens={"jets": _MAX_OBJECTS},
        add_cls=False,  # cross pooling replaces the CLS token
        n_registers=0,
        needs_kinematics=False,
    )
    fuser = StreamFuser(
        dim=_DIM,
        pre_backbone_groups=["events"],
        class_attn_groups=None,
        pass_through_groups=(),
    )
    block = AttentionBlockConfig(
        embedding_dim=_DIM,
        heads=2,
        dim_head=8,
        attn_dropout=0.0,
        ff_hidden_mult=2,
        ff_dropout=0.0,
        ff_block_variant="SwiGLU",
        norm_type="LayerNorm",
        qk_norm_type=None,
        talking_heads=False,
        sdp_backend=None,
    )
    particle_attention = ParticleAttentionConfig(
        specs=[
            ParticleFeatureSpec(
                object_name="jets",
                pt="jet_pt",
                eta="jet_eta",
                phi="jet_phi",
                energy="jet_e",
                quantities=("delta_r", "kt", "z", "m2"),
                met=met,
            ),
        ],
        kinematics_dtype=kinematics_dtype,
    )
    model = ParticleTransformer(
        attn_config=AttentionEncoderConfig(block=block, depth=1),
        tasks=_classification_task(),
        model_config=ParticleTransformerConfig(particle_attention=particle_attention),
        composer=composer,
        stream_fuser=fuser,
        use_varlen=False,
        source_conditioning_config=SourceConditioningConfig(n_sources=0, mode="additive"),
        moe_config=None,
        pooling_config=PoolingConfig(kind="cross", mode="shared"),
    )
    model.eval()
    return model


def _real_flat_plus_jagged_cfg() -> InferenceConfig:
    return InferenceConfig(
        source_id=0,
        source_name="2L_Run2",
        task=_TASK_NAME,
        num_classes=_N_CLASSES,
        flat=[InferenceFlatModality(modality="events", columns=list(_FLAT_COLS))],
        jagged=[
            InferenceJaggedModality(
                modality="jets",
                columns=["jet_pt", "jet_eta", "jet_phi", "jet_e"],
                valid_type_field="jet_type",
                valid_type_values=[2],
                onnx_input="X_jets",
            ),
        ],
    )


def _real_flat_only_cfg() -> InferenceConfig:
    return InferenceConfig(
        source_id=0,
        source_name="2L_Run2",
        task=_TASK_NAME,
        num_classes=_N_CLASSES,
        flat=[InferenceFlatModality(modality="events", columns=list(_FLAT_COLS))],
        jagged=[],
    )


# ---------------------------------------------------------------------------
# Real-backbone tests (jagged-only, the architecturally sound shape)
# ---------------------------------------------------------------------------


_REAL_VARIANTS: list[tuple[str, Callable[[], nn.Module], Callable[[], InferenceConfig]]] = [
    ("deep_sets_jagged_only", _make_real_deep_sets, _real_jagged_only_cfg),
    ("particle_transformer_jagged_only", _make_real_particle_transformer, _real_jagged_only_cfg),
    ("deep_sets_flat_only", _make_real_flat_only_deep_sets, _real_flat_only_cfg),
    ("dnn_flat_only", _make_real_dnn, _real_flat_only_cfg),
]


class TestRealBackboneExport:
    @pytest.mark.parametrize(
        "name,backbone_factory,cfg_factory",
        _REAL_VARIANTS,
        ids=lambda v: v if isinstance(v, str) else "",
    )
    def test_export_runs_and_writes_metadata(
        self,
        tmp_path: Path,
        name: str,
        backbone_factory: Callable[[], nn.Module],
        cfg_factory: Callable[[], InferenceConfig],
    ) -> None:
        backbone = backbone_factory()
        cfg = cfg_factory()
        is_jagged = bool(cfg.jagged)

        exporter = ONNXExporter(
            backbone=backbone,
            inference_cfg=cfg,
            output_dir=tmp_path,
            composer_max_tokens={"jets": _MAX_OBJECTS},
            class_labels={f"c{i}": i for i in range(_N_CLASSES)},
        )

        onnx_path = exporter.export(name)
        assert onnx_path.is_file(), f"no .onnx written at {onnx_path}"

        # Metadata keys use bare modality names (`jets`), matching what TNAnalysis
        # C++ reads after stripping the `X_` prefix from the ONNX input tensor name.
        expected_inputs = ["jets"] if is_jagged else ["events"]
        md = _verify_metadata_common(onnx_path.parent / f"{name}_metadata.json", expected_inputs, n_classes=_N_CLASSES)

        assert md["model_type"] == "jagged"

        if is_jagged:
            assert md["feature_names"]["jets"] == ["jet_pt", "jet_eta", "jet_phi", "jet_e", "jet_type"]
            assert md["max_objects"] == {"jets": _MAX_OBJECTS}
        else:
            assert md["feature_names"]["events"] == list(_FLAT_COLS)
            assert "max_objects" not in md, f"flat-only export must not carry max_objects: {md}"

    def test_export_writes_source_task_and_filtered_yields(self, tmp_path: Path) -> None:
        """source_name/source_id/task_name land in the sidecar and training_yields is
        flattened to the single user-selected source's `{class: sum_w}` map."""
        backbone = _make_real_particle_transformer()
        cfg = _real_jagged_only_cfg()  # source_name="2L_Run2", source_id=0

        # `event_yields` is a frozen per-source-class map; the export must keep only
        # the selected source and drop the source nesting.
        all_yields = {
            "2L_Run2": {f"c{i}": float(i + 1) for i in range(_N_CLASSES)},
            "2L_Run3": {f"c{i}": float(100 + i) for i in range(_N_CLASSES)},
        }
        assert isinstance(backbone.tasks[0], ClassificationTask)
        backbone.tasks[0]._per_source_mc_weight_yields = all_yields

        exporter = ONNXExporter(
            backbone=backbone,
            inference_cfg=cfg,
            output_dir=tmp_path,
            composer_max_tokens={"jets": _MAX_OBJECTS},
            class_labels={f"c{i}": i for i in range(_N_CLASSES)},
            training_yields=resolve_source_training_yields(backbone, cfg.task, cfg.source_name),
        )

        name = "yields_export"
        onnx_path = exporter.export(name)
        with (onnx_path.parent / f"{name}_metadata.json").open() as f:
            md = json.load(f)

        assert md["source_name"] == "2L_Run2"
        assert md["source_id"] == 0
        assert md["task_name"] == _TASK_NAME
        assert md["training_yields"] == all_yields["2L_Run2"]

    def test_export_writes_the_fold_it_was_trained_on(self, tmp_path: Path) -> None:
        """A fold model is only valid on its held-out fold, and the graph alone cannot say which."""
        backbone = _make_real_particle_transformer()
        cfg = _real_jagged_only_cfg()

        exporter = ONNXExporter(
            backbone=backbone,
            inference_cfg=cfg,
            output_dir=tmp_path,
            composer_max_tokens={"jets": _MAX_OBJECTS},
            class_labels={f"c{i}": i for i in range(_N_CLASSES)},
            fold=2,
            n_folds=5,
        )

        name = "fold_export"
        onnx_path = exporter.export(name)
        with (onnx_path.parent / f"{name}_metadata.json").open() as f:
            md = json.load(f)

        assert md["fold"] == 2
        assert md["n_folds"] == 5

    def test_export_without_folds_writes_no_fold_keys(self, tmp_path: Path) -> None:
        backbone = _make_real_particle_transformer()
        cfg = _real_jagged_only_cfg()

        exporter = ONNXExporter(
            backbone=backbone,
            inference_cfg=cfg,
            output_dir=tmp_path,
            composer_max_tokens={"jets": _MAX_OBJECTS},
            class_labels={f"c{i}": i for i in range(_N_CLASSES)},
        )

        name = "plain_export"
        onnx_path = exporter.export(name)
        with (onnx_path.parent / f"{name}_metadata.json").open() as f:
            md = json.load(f)

        assert "fold" not in md
        assert "n_folds" not in md

    def test_untimestamped_export_lands_in_output_dir(self, tmp_path: Path) -> None:
        """`timestamped=False` moves the checked files into `output_dir` itself and leaves no other directory."""
        exporter = ONNXExporter(
            backbone=_make_real_particle_transformer(),
            inference_cfg=_real_jagged_only_cfg(),
            output_dir=tmp_path,
            composer_max_tokens={"jets": _MAX_OBJECTS},
        )

        onnx_path = exporter.export("live", timestamped=False)

        assert onnx_path == tmp_path / "live.onnx"
        assert sorted(path.name for path in tmp_path.iterdir()) == ["live.onnx", "live_metadata.json"]

    def test_a_failed_check_keeps_the_previous_untimestamped_export(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An export that fails the torch/onnxruntime check never replaces the model in `output_dir`."""
        (tmp_path / "live.onnx").write_bytes(b"previous model")
        exporter = ONNXExporter(
            backbone=_make_real_particle_transformer(),
            inference_cfg=_real_jagged_only_cfg(),
            output_dir=tmp_path,
            composer_max_tokens={"jets": _MAX_OBJECTS},
        )

        def failed_check(**kwargs: Any) -> None:
            raise AssertionError("torch and onnxruntime disagree")

        monkeypatch.setattr(exporter, "_verify_onnx_match", failed_check)
        with pytest.raises(AssertionError, match="disagree"):
            exporter.export("live", timestamped=False)

        assert (tmp_path / "live.onnx").read_bytes() == b"previous model"

    def test_resolve_source_training_yields_unknown_source_raises(self) -> None:
        backbone = _make_real_particle_transformer()
        assert isinstance(backbone.tasks[0], ClassificationTask)
        backbone.tasks[0]._per_source_mc_weight_yields = {"2L_Run2": {"c0": 1.0}}

        with pytest.raises(KeyError, match="no training yields"):
            resolve_source_training_yields(backbone, _TASK_NAME, "does_not_exist")

    @pytest.mark.parametrize(
        "name,backbone_factory,cfg_factory",
        _REAL_VARIANTS,
        ids=lambda v: v if isinstance(v, str) else "",
    )
    def test_onnx_runtime_matches_torch(
        self,
        tmp_path: Path,
        name: str,
        backbone_factory: Callable[[], nn.Module],
        cfg_factory: Callable[[], InferenceConfig],
    ) -> None:
        ort = _onnxruntime_or_skip()
        backbone = backbone_factory()
        cfg = cfg_factory()
        is_jagged = bool(cfg.jagged)

        exporter = ONNXExporter(
            backbone=backbone,
            inference_cfg=cfg,
            output_dir=tmp_path,
            composer_max_tokens={"jets": _MAX_OBJECTS},
        )
        onnx_path = exporter.export(name)

        rng = np.random.default_rng(0)
        B = 3

        if not is_jagged:
            X = rng.standard_normal((B, len(_FLAT_COLS))).astype(np.float32)
            with torch.inference_mode():
                torch_out = exporter.wrapper(torch.from_numpy(X)).cpu().numpy()
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            ort_out = sess.run(["probs"], {"X_events": X})[0]
            np.testing.assert_allclose(torch_out, ort_out, atol=1e-4, rtol=1e-3)
            return

        X_jets = rng.standard_normal((B, _MAX_OBJECTS, 5)).astype(np.float32)
        X_jets[..., -1] = 2.0
        # mark a few slots as invalid (jet_type != 2)
        X_jets[0, -1, -1] = 0.0
        X_jets[1, -2:, -1] = 0.0

        with torch.inference_mode():
            torch_out = exporter.wrapper(torch.from_numpy(X_jets)).cpu().numpy()

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(["probs"], {"X_jets": X_jets})[0]

        np.testing.assert_allclose(torch_out, ort_out, atol=1e-4, rtol=1e-3)


def test_prepended_event_token_onnx_matches_torch(tmp_path: Path) -> None:
    """Training and the exported graph agree when the pairwise bias has to be scattered.

    A prepended event token makes the bias narrower than the token stream, so
    `_finalize_bias` scatters it onto the full axis. That scatter takes a different
    route under export - the exporter cannot lower an `index_put` with two index
    tensors - so the two routes have to produce the same logits. Every variant in
    `_REAL_VARIANTS` has `stream_fuser=None` and skips the scatter entirely.
    """
    ort = _onnxruntime_or_skip()
    backbone = _make_real_particle_transformer_prepended_events()

    exporter = ONNXExporter(
        backbone=backbone,
        inference_cfg=_real_flat_plus_jagged_cfg(),
        output_dir=tmp_path,
        composer_max_tokens={"jets": _MAX_OBJECTS},
    )
    onnx_path = exporter.export("particle_transformer_prepended_events")

    rng = np.random.default_rng(0)
    torch_args, ort_inputs = _shape_inputs(rng, B=3, flat=True, jagged=True)

    with torch.inference_mode():
        torch_out = exporter.wrapper(*torch_args).cpu().numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["probs"], ort_inputs)[0]

    np.testing.assert_allclose(torch_out, ort_out, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("with_met", [False, True])
def test_float64_kinematics_export_matches_torch_without_float64_cos(tmp_path: Path, with_met: bool) -> None:
    """A `kinematics_dtype: float64` model exports, matches torch in onnxruntime and has no float64 `Cos`."""
    exporter = ONNXExporter(
        backbone=_make_real_particle_transformer_prepended_events(kinematics_dtype="float64", with_met=with_met),
        inference_cfg=_real_flat_plus_jagged_cfg(),
        output_dir=tmp_path,
        composer_max_tokens={"jets": _MAX_OBJECTS},
    )

    # `export` runs torch and onnxruntime on the same batch and raises when they disagree
    onnx_path = exporter.export("float64")

    graph = onnx.shape_inference.infer_shapes(onnx.load(str(onnx_path))).graph
    dtypes: dict[str, int] = {}
    for value in [*graph.input, *graph.value_info]:
        dtypes[value.name] = value.type.tensor_type.elem_type

    float64_ops: set[str] = set()
    for node in graph.node:
        for name in node.input:
            if dtypes.get(name) == onnx.TensorProto.DOUBLE:
                float64_ops.add(node.op_type)

    # the pair kinematics run in float64, and onnxruntime 1.20 has no float64 `Cos`
    assert "Exp" in float64_ops
    assert "Cos" not in float64_ops
    # the MET features keep their trigonometry in float32
    assert "Sin" not in float64_ops


# ---------------------------------------------------------------------------
# Wrapper-shape tests (flat-only, jagged-only, flat+jagged) using a dummy
# backbone that consumes whatever per-modality dict the wrapper produces
# ---------------------------------------------------------------------------


class DummyBackbone(nn.Module):
    """Per-modality masked-mean -> per-task linear head, agnostic to the modality split."""

    def __init__(self, n_classes: int) -> None:
        super().__init__()
        self.proj = nn.LazyLinear(16)
        self.head = nn.Linear(16, n_classes)

    def forward(
        self,
        batch: dict[str, dict[str, torch.Tensor]],
        source_ids: torch.Tensor | None = None,
        source_name: str | None = None,
    ) -> dict[str, torch.Tensor]:
        per_modality: list[torch.Tensor] = []

        for modality_dct in batch.values():
            valid = modality_dct.get("valid")
            cols: list[torch.Tensor] = []
            for col_name, col in modality_dct.items():
                if col_name == "valid":
                    continue
                cols.append(col)

            if not cols:
                continue

            if cols[0].dim() == 2:
                # jagged: stack into (B, N, F), masked mean
                stacked = torch.stack(cols, dim=-1)
                if valid is not None:
                    mask = valid.to(stacked.dtype).unsqueeze(-1)
                    summed = (stacked * mask).sum(dim=1)
                    denom = mask.sum(dim=1).clamp_min(1.0)
                    pooled = summed / denom
                else:
                    pooled = stacked.mean(dim=1)
                per_modality.append(pooled)
            else:
                # flat: stack into (B, F)
                per_modality.append(torch.stack(cols, dim=-1))

        x = torch.cat(per_modality, dim=-1)
        return {_TASK_NAME: self.head(torch.relu(self.proj(x)))}


_COMPOSED_CLASS_WEIGHTS = [[1.0, 1.0, 1.0], [1.5, 0.7, 2.2]]
_COMPOSED_Z_ROWS = [[0.25, 0.5, 1.0], [0.4, 1.1, 3.0]]
_COMPOSITION_EPS = 2.0e-2
_COMPOSED_SOURCE_NAME = "src1"
_COMPOSED_SOURCE_ID = 17
_COMPOSED_SOURCE_NAME_INDEX = 1
_COMPOSED_CLS_TASK = "cls"
_COMPOSED_WEIGHT_TASK = "wreg"


class ComposedExportBackbone(nn.Module):
    """Small two-head backbone with real task objects and source-aware constants."""

    def __init__(self) -> None:
        super().__init__()
        classifier = ClassificationTask(
            n_classes=_N_CLASSES,
            task_name=_COMPOSED_CLS_TASK,
            per_source_class_weight=_COMPOSED_CLASS_WEIGHTS,
        )
        weight = MeanWeightRegressionTask(
            n_classes=_N_CLASSES,
            task_name=_COMPOSED_WEIGHT_TASK,
            standardize_by_z=True,
            z_per_source_class=_COMPOSED_Z_ROWS,
            z_per_source_class_valid=[[True] * _N_CLASSES, [True] * _N_CLASSES],
            z_source_names=["src0", _COMPOSED_SOURCE_NAME],
        )
        self.tasks = nn.ModuleList([classifier, weight])
        self.source_name_to_source_id = {"src0": 3, _COMPOSED_SOURCE_NAME: _COMPOSED_SOURCE_ID}
        self.source_name_to_index = {"src0": 0, _COMPOSED_SOURCE_NAME: _COMPOSED_SOURCE_NAME_INDEX}

        self.classifier = nn.Linear(2, _N_CLASSES)
        self.weight = nn.Linear(2, _N_CLASSES)
        with torch.no_grad():
            self.classifier.weight.copy_(torch.tensor([[0.4, -0.2], [-0.1, 0.3], [0.2, 0.5]]))
            self.classifier.bias.copy_(torch.tensor([0.1, -0.2, 0.3]))
            # Signed outputs deliberately exercise both the learned mean and its
            # positive composition floor in the exported graph.
            self.weight.weight.copy_(torch.tensor([[0.3, 0.1], [-0.4, 0.2], [0.1, -0.3]]))
            self.weight.bias.copy_(torch.tensor([0.2, 0.5, -0.1]))

    def forward(
        self,
        batch: dict[str, dict[str, torch.Tensor]],
        source_ids: torch.Tensor | None = None,
        source_name: str | None = None,
    ) -> dict[str, torch.Tensor]:
        del source_ids, source_name
        events = batch["events"]
        features = torch.stack([events["x0"], events["x1"]], dim=-1)
        return {
            _COMPOSED_CLS_TASK: self.classifier(features),
            _COMPOSED_WEIGHT_TASK: self.weight(features),
        }


_MDN_COMPONENTS = 2
_MDN_LAMBDA = [[0.5, 1.0, 2.0], [0.6, 1.2, 2.4]]


class MDNComposedExportBackbone(nn.Module):
    """`ComposedExportBackbone` with the mixture-density weight head instead of the mean head."""

    def __init__(self) -> None:
        super().__init__()
        classifier = ClassificationTask(
            n_classes=_N_CLASSES,
            task_name=_COMPOSED_CLS_TASK,
            per_source_class_weight=_COMPOSED_CLASS_WEIGHTS,
        )
        weight = MDNWeightRegressionTask(
            n_classes=_N_CLASSES,
            n_components=_MDN_COMPONENTS,
            sigma_eps=1e-6,
            task_name=_COMPOSED_WEIGHT_TASK,
            lambda_per_source_class=_MDN_LAMBDA,
        )
        self.tasks = nn.ModuleList([classifier, weight])
        self.source_name_to_source_id = {"src0": 3, _COMPOSED_SOURCE_NAME: _COMPOSED_SOURCE_ID}
        self.source_name_to_index = {"src0": 0, _COMPOSED_SOURCE_NAME: _COMPOSED_SOURCE_NAME_INDEX}

        self.classifier = nn.Linear(2, _N_CLASSES)
        # the MDN emits (mixing_logit, mean, raw_scale) per class per component
        self.weight = nn.Linear(2, _N_CLASSES * _MDN_COMPONENTS * 3)
        gen = torch.Generator().manual_seed(0)
        with torch.no_grad():
            self.classifier.weight.copy_(torch.tensor([[0.4, -0.2], [-0.1, 0.3], [0.2, 0.5]]))
            self.classifier.bias.copy_(torch.tensor([0.1, -0.2, 0.3]))
            # Small spread keeps every mixture component in range while still putting both
            # signs of `mu` through the `log|sinh mu|` path the export has to lower.
            self.weight.weight.copy_(torch.randn(self.weight.weight.shape, generator=gen) * 0.3)
            self.weight.bias.copy_(torch.randn(self.weight.bias.shape, generator=gen) * 0.3)

    def forward(
        self,
        batch: dict[str, dict[str, torch.Tensor]],
        source_ids: torch.Tensor | None = None,
        source_name: str | None = None,
    ) -> dict[str, torch.Tensor]:
        del source_ids, source_name
        events = batch["events"]
        features = torch.stack([events["x0"], events["x1"]], dim=-1)
        return {
            _COMPOSED_CLS_TASK: self.classifier(features),
            _COMPOSED_WEIGHT_TASK: self.weight(features),
        }


def _mdn_export_cfg() -> InferenceConfig:
    return InferenceConfig(
        source_id=_COMPOSED_SOURCE_ID,
        source_name=_COMPOSED_SOURCE_NAME,
        task=_COMPOSED_CLS_TASK,
        num_classes=_N_CLASSES,
        flat=[InferenceFlatModality(modality="events", columns=["x0", "x1"])],
        weight_task=_COMPOSED_WEIGHT_TASK,
        composition_eps=_COMPOSITION_EPS,
    )


def _composed_export_cfg() -> InferenceConfig:
    return InferenceConfig(
        source_id=_COMPOSED_SOURCE_ID,
        source_name=_COMPOSED_SOURCE_NAME,
        task=_COMPOSED_CLS_TASK,
        num_classes=_N_CLASSES,
        flat=[InferenceFlatModality(modality="events", columns=["x0", "x1"])],
        weight_task=_COMPOSED_WEIGHT_TASK,
        composition_eps=_COMPOSITION_EPS,
    )


class TestComposedPosteriorExport:
    def test_torch_ort_parity_and_provenance(self, tmp_path: Path) -> None:
        ort = _onnxruntime_or_skip()
        cfg = _composed_export_cfg()
        exporter = ONNXExporter(
            backbone=ComposedExportBackbone().eval(),
            inference_cfg=cfg,
            output_dir=tmp_path,
            composer_max_tokens={},
            class_labels={f"c{i}": i for i in range(_N_CLASSES)},
        )

        name = "composed_learned"
        onnx_path = exporter.export(name)
        x = np.asarray(
            [
                [0.2, -0.4],
                [1.5, 0.7],
                [-2.0, 1.0],
                [0.0, 0.0],
            ],
            dtype=np.float32,
        )

        with torch.inference_mode():
            torch_out = exporter.wrapper(torch.from_numpy(x)).cpu().numpy()

        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        assert [value.name for value in session.get_inputs()] == ["X_events"]
        assert [value.name for value in session.get_outputs()] == ["probs"]
        ort_out = session.run(["probs"], {"X_events": x})[0]
        np.testing.assert_allclose(torch_out, ort_out, atol=1e-5, rtol=1e-4)
        np.testing.assert_allclose(ort_out.sum(axis=-1), np.ones(x.shape[0]), atol=1e-6)

        with (onnx_path.parent / f"{name}_metadata.json").open() as stream:
            metadata = json.load(stream)
        assert metadata["output"] == "physical_posterior"
        correction = metadata["weight_correction"]
        assert correction["classifier_task"] == _COMPOSED_CLS_TASK
        assert correction["weight_task"] == _COMPOSED_WEIGHT_TASK
        assert correction["composition_eps"] == pytest.approx(_COMPOSITION_EPS)
        # the Z row of the exported source, the one the graph multiplies into the weight head
        assert correction["z_per_class"] == pytest.approx(_COMPOSED_Z_ROWS[_COMPOSED_SOURCE_NAME_INDEX])

    def test_mdn_weight_head_exports_and_matches_torch(self, tmp_path: Path) -> None:
        """The MDN head's conditional mean must survive the export, `expm1` and all.

        The head computes `log|sinh mu|` via `expm1`, which the TorchScript exporter has no
        symbolic for, so this export used to fail with `UnsupportedOperatorError`. The
        composition tests cover the same head in torch only and cannot catch that.
        """
        ort = _onnxruntime_or_skip()
        cfg = _mdn_export_cfg()
        exporter = ONNXExporter(
            backbone=MDNComposedExportBackbone().eval(),
            inference_cfg=cfg,
            output_dir=tmp_path,
            composer_max_tokens={},
            class_labels={f"c{i}": i for i in range(_N_CLASSES)},
        )

        onnx_path = exporter.export("composed_mdn")
        x = np.asarray([[0.2, -0.4], [1.5, 0.7], [-2.0, 1.0], [0.0, 0.0]], dtype=np.float32)

        with torch.inference_mode():
            torch_out = exporter.wrapper(torch.from_numpy(x)).cpu().numpy()

        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_out = session.run(["probs"], {"X_events": x})[0]
        np.testing.assert_allclose(torch_out, ort_out, atol=1e-5, rtol=1e-4)
        np.testing.assert_allclose(ort_out.sum(axis=-1), np.ones(x.shape[0]), atol=1e-6)

    def test_mdn_export_writes_no_class_means(self, tmp_path: Path) -> None:
        """The MDN scale is `median|W|` and not the class mean, so the metadata holds no `z_per_class`."""
        _onnxruntime_or_skip()
        exporter = ONNXExporter(
            backbone=MDNComposedExportBackbone().eval(),
            inference_cfg=_mdn_export_cfg(),
            output_dir=tmp_path,
            composer_max_tokens={},
            class_labels={f"c{i}": i for i in range(_N_CLASSES)},
        )

        onnx_path = exporter.export("composed_mdn")
        with (onnx_path.parent / "composed_mdn_metadata.json").open() as stream:
            metadata = json.load(stream)

        assert "z_per_class" not in metadata["weight_correction"]

    def test_composed_export_with_raw_logits_is_rejected(self) -> None:
        """`num_classes: null` + composition -> a graph the C++ loader refuses. Fail at export."""
        cfg = _composed_export_cfg()
        cfg.num_classes = None
        with pytest.raises(ValueError, match="A composed export needs"):
            ONNXExporter(
                backbone=ComposedExportBackbone().eval(),
                inference_cfg=cfg,
                output_dir="/tmp",
                composer_max_tokens={},
            )


def _wrapper_shape_cfg(*, flat: bool, jagged: bool) -> InferenceConfig:
    return InferenceConfig(
        source_id=0,
        source_name="2L_Run2",
        task=_TASK_NAME,
        num_classes=_N_CLASSES,
        flat=([InferenceFlatModality(modality="events", columns=list(_FLAT_COLS))] if flat else []),
        jagged=(
            [
                InferenceJaggedModality(
                    modality="jets",
                    columns=["jet_pt", "jet_eta", "jet_phi", "jet_e"],
                    valid_type_field="jet_type",
                    valid_type_values=[2],
                    onnx_input="X_jets",
                ),
            ]
            if jagged
            else []
        ),
    )


def _shape_inputs(
    rng: np.random.Generator, B: int, *, flat: bool, jagged: bool
) -> tuple[list[torch.Tensor], dict[str, np.ndarray]]:
    torch_args: list[torch.Tensor] = []
    ort_inputs: dict[str, np.ndarray] = {}

    if flat:
        X = rng.standard_normal((B, len(_FLAT_COLS))).astype(np.float32)
        torch_args.append(torch.from_numpy(X))
        ort_inputs["X_events"] = X

    if jagged:
        X_jets = rng.standard_normal((B, _MAX_OBJECTS, 5)).astype(np.float32)
        X_jets[..., -1] = 2.0
        X_jets[0, -1, -1] = 0.0
        X_jets[1, -2:, -1] = 0.0
        torch_args.append(torch.from_numpy(X_jets))
        ort_inputs["X_jets"] = X_jets

    return torch_args, ort_inputs


def _warm_up_lazy(backbone: DummyBackbone, cfg: InferenceConfig) -> None:
    """Materialize LazyLinear's weights before tracing."""
    from seesawml.inference.onnx_export import _build_dummy_inputs, _resolve_max_objects
    from seesawml.inference.wrapper import InferenceWrapper

    composer_max_tokens = {jm.modality: _MAX_OBJECTS for jm in cfg.jagged}
    max_objects = _resolve_max_objects(cfg, composer_max_tokens)
    dummy = _build_dummy_inputs(cfg, max_objects, batch_size=2, device=torch.device("cpu"))
    wrapper = InferenceWrapper(backbone=backbone, cfg=cfg)
    with torch.inference_mode():
        wrapper(*dummy)


class TestWrapperShapes:
    # `expected_inputs` lists the bare modality keys used in the metadata sidecar
    # (TNAnalysis C++ strips the `X_` prefix). The flat input is always `X_events`, also
    # without jagged inputs, because TNAnalysis reads only an `event*` input as flat.
    @pytest.mark.parametrize(
        "flat,jagged,expected_inputs",
        [
            (False, True, ["jets"]),
            (True, False, ["events"]),
            (True, True, ["events", "jets"]),
        ],
        ids=["jagged_only", "flat_only", "flat_plus_jagged"],
    )
    def test_export_runs_and_writes_metadata(
        self,
        tmp_path: Path,
        flat: bool,
        jagged: bool,
        expected_inputs: list[str],
    ) -> None:
        cfg = _wrapper_shape_cfg(flat=flat, jagged=jagged)
        backbone = DummyBackbone(n_classes=_N_CLASSES).eval()
        _warm_up_lazy(backbone, cfg)

        exporter = ONNXExporter(
            backbone=backbone,
            inference_cfg=cfg,
            output_dir=tmp_path,
            composer_max_tokens={"jets": _MAX_OBJECTS},
            class_labels={f"c{i}": i for i in range(_N_CLASSES)},
        )

        name = "_".join(expected_inputs)
        onnx_path = exporter.export(name)
        assert onnx_path.is_file()

        md = _verify_metadata_common(onnx_path.parent / f"{name}_metadata.json", expected_inputs, n_classes=_N_CLASSES)
        assert md["model_type"] == "jagged"

        if jagged:
            assert md["feature_names"]["jets"] == ["jet_pt", "jet_eta", "jet_phi", "jet_e", "jet_type"]
            assert md["max_objects"] == {"jets": _MAX_OBJECTS}
        else:
            assert "max_objects" not in md, f"pure-flat exports must not carry max_objects: {md}"

        if flat:
            assert md["feature_names"]["events"] == list(_FLAT_COLS)

    @pytest.mark.parametrize(
        "flat,jagged",
        [
            (False, True),
            (True, False),
            (True, True),
        ],
        ids=["jagged_only", "flat_only", "flat_plus_jagged"],
    )
    def test_onnx_runtime_matches_torch(
        self,
        tmp_path: Path,
        flat: bool,
        jagged: bool,
    ) -> None:
        ort = _onnxruntime_or_skip()

        cfg = _wrapper_shape_cfg(flat=flat, jagged=jagged)
        backbone = DummyBackbone(n_classes=_N_CLASSES).eval()
        _warm_up_lazy(backbone, cfg)

        exporter = ONNXExporter(
            backbone=backbone,
            inference_cfg=cfg,
            output_dir=tmp_path,
            composer_max_tokens={"jets": _MAX_OBJECTS},
        )
        onnx_path = exporter.export("dummy")

        rng = np.random.default_rng(0)
        torch_args, ort_inputs = _shape_inputs(rng, B=3, flat=flat, jagged=jagged)

        with torch.inference_mode():
            torch_out = exporter.wrapper(*torch_args).cpu().numpy()

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(["probs"], ort_inputs)[0]

        np.testing.assert_allclose(torch_out, ort_out, atol=1e-4, rtol=1e-3)

    def test_export_creates_bundle_dir_with_config(self, tmp_path: Path) -> None:
        """Each export writes a fresh subdir holding the .onnx, _metadata.json and a copied config.yaml."""
        cfg = _wrapper_shape_cfg(flat=False, jagged=True)
        backbone = DummyBackbone(n_classes=_N_CLASSES).eval()
        _warm_up_lazy(backbone, cfg)

        # stand-in for the resolved config `seesawml train` writes next to the checkpoint
        config_yaml = tmp_path / "config.yaml"
        config_yaml.write_text("experiment_config:\n  run_name: unit_test\n")

        exporter = ONNXExporter(
            backbone=backbone,
            inference_cfg=cfg,
            output_dir=tmp_path,
            composer_max_tokens={"jets": _MAX_OBJECTS},
            class_labels={f"c{i}": i for i in range(_N_CLASSES)},
            config_yaml=config_yaml,
        )

        name = "bundle"
        onnx_path = exporter.export(name)
        bundle_dir = onnx_path.parent

        # the bundle is a fresh subdirectory of output_dir, not output_dir itself
        assert bundle_dir.is_dir()
        assert bundle_dir != tmp_path
        assert bundle_dir.parent == tmp_path

        # all three artifacts live inside the bundle and share the export-name stem
        assert (bundle_dir / f"{name}.onnx").is_file()
        assert (bundle_dir / f"{name}_metadata.json").is_file()
        copied = bundle_dir / f"{name}.yaml"
        assert copied.is_file()
        assert copied.read_text() == config_yaml.read_text()

    def test_export_without_config_yaml_yields_two_file_bundle(self, tmp_path: Path) -> None:
        """A missing config.yaml leaves a 2-file bundle (onnx + metadata) and does not crash."""
        cfg = _wrapper_shape_cfg(flat=False, jagged=True)
        backbone = DummyBackbone(n_classes=_N_CLASSES).eval()
        _warm_up_lazy(backbone, cfg)

        exporter = ONNXExporter(
            backbone=backbone,
            inference_cfg=cfg,
            output_dir=tmp_path,
            composer_max_tokens={"jets": _MAX_OBJECTS},
            class_labels={f"c{i}": i for i in range(_N_CLASSES)},
            config_yaml=tmp_path / "does_not_exist.yaml",
        )

        name = "no_cfg"
        onnx_path = exporter.export(name)
        bundle_dir = onnx_path.parent

        assert (bundle_dir / f"{name}.onnx").is_file()
        assert (bundle_dir / f"{name}_metadata.json").is_file()
        assert not (bundle_dir / f"{name}.yaml").exists()


class TestMultiFlatExport:
    """Multiple flat modalities (events + met) collapse into a single ONNX input.

    Mirrors the production `features_config/ttHcc_2L_features.yaml` shape: two
    `kind: event` embedders (events + met) plus a `kind: particle` embedder
    (jet). The wrapper concatenates the two flat modalities row-wise into one
    `X_events` tensor; the metadata's `feature_names["events"]` records the
    declaration-order column layout so a metadata-driven C++ filler can route
    branches into the correct slots.
    """

    @staticmethod
    def _multi_flat_cfg() -> tuple[InferenceConfig, list[str]]:
        events_cols = ["nbjets", "ncjets", "nlightjets"]
        met_cols = ["met", "metphi", "metsig"]
        jet_cols = ["jet_pt", "jet_eta", "jet_phi", "jet_e"]

        cfg = InferenceConfig(
            source_id=0,
            source_name="2L_Run2",
            task=_TASK_NAME,
            num_classes=_N_CLASSES,
            flat=[
                InferenceFlatModality(modality="events", columns=events_cols),
                InferenceFlatModality(modality="met", columns=met_cols),
            ],
            jagged=[
                InferenceJaggedModality(
                    modality="jet",
                    columns=jet_cols,
                    valid_type_field="jet_type",
                    valid_type_values=[2],
                    onnx_input="X_jets",
                ),
            ],
        )
        expected_x_events_cols = events_cols + met_cols
        return cfg, expected_x_events_cols

    def test_export_collapses_multi_flat_into_one_input(self, tmp_path: Path) -> None:
        cfg, expected_x_events_cols = self._multi_flat_cfg()

        backbone = DummyBackbone(n_classes=_N_CLASSES).eval()
        _warm_up_lazy(backbone, cfg)

        exporter = ONNXExporter(
            backbone=backbone,
            inference_cfg=cfg,
            output_dir=tmp_path,
            composer_max_tokens={"jet": _MAX_OBJECTS},
            class_labels={f"c{i}": i for i in range(_N_CLASSES)},
        )
        onnx_path = exporter.export("multi_flat")
        assert onnx_path.is_file()

        md = _verify_metadata_common(
            onnx_path.parent / "multi_flat_metadata.json",
            expected_inputs=["events", "jets"],
            n_classes=_N_CLASSES,
        )
        assert md["model_type"] == "jagged"
        # row-wise concat in declaration order
        assert md["feature_names"]["events"] == expected_x_events_cols
        assert md["feature_names"]["jets"] == ["jet_pt", "jet_eta", "jet_phi", "jet_e", "jet_type"]
        assert md["max_objects"] == {"jets": _MAX_OBJECTS}

    def test_onnx_runtime_matches_torch_multi_flat(self, tmp_path: Path) -> None:
        ort = _onnxruntime_or_skip()
        cfg, expected_x_events_cols = self._multi_flat_cfg()

        backbone = DummyBackbone(n_classes=_N_CLASSES).eval()
        _warm_up_lazy(backbone, cfg)

        exporter = ONNXExporter(
            backbone=backbone,
            inference_cfg=cfg,
            output_dir=tmp_path,
            composer_max_tokens={"jet": _MAX_OBJECTS},
        )
        onnx_path = exporter.export("multi_flat")

        rng = np.random.default_rng(0)
        B = 3
        n_flat = len(expected_x_events_cols)
        X_events = rng.standard_normal((B, n_flat)).astype(np.float32)
        X_jets = rng.standard_normal((B, _MAX_OBJECTS, 5)).astype(np.float32)
        X_jets[..., -1] = 2.0
        X_jets[0, -1, -1] = 0.0

        with torch.inference_mode():
            torch_out = exporter.wrapper(torch.from_numpy(X_events), torch.from_numpy(X_jets)).cpu().numpy()

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(["probs"], {"X_events": X_events, "X_jets": X_jets})[0]

        np.testing.assert_allclose(torch_out, ort_out, atol=1e-4, rtol=1e-3)


# ---------------------------------------------------------------------------
# SDP-backend math swap: flash / mem-efficient kernels aren't ONNX-traceable,
# so the exporter swaps them to MATH right before tracing. Mirrors the legacy
# `_force_math_sdp_backend` helper.
# ---------------------------------------------------------------------------


def _make_flash_sdp_particle_transformer() -> ParticleTransformer:
    """Real ParticleTransformer with flash-SDP active so the swap has work to do."""
    composer = _make_jagged_only_composer(_DIM, add_cls=True)
    block = AttentionBlockConfig(
        embedding_dim=_DIM,
        heads=2,
        dim_head=8,
        attn_dropout=0.0,
        ff_hidden_mult=2,
        ff_dropout=0.0,
        ff_block_variant="SwiGLU",
        norm_type="LayerNorm",
        qk_norm_type=None,
        talking_heads=False,
        sdp_backend={"enable_flash": True, "enable_mem_efficient": True, "enable_math": False},
    )
    attn = AttentionEncoderConfig(block=block, depth=1)
    particle_attention = ParticleAttentionConfig(
        specs=[
            ParticleFeatureSpec(
                object_name="jets",
                pt="jet_pt",
                eta="jet_eta",
                phi="jet_phi",
                energy="jet_e",
                quantities=("delta_r", "kt", "z", "m2"),
            ),
        ],
    )
    model = ParticleTransformer(
        attn_config=attn,
        tasks=_classification_task(),
        model_config=ParticleTransformerConfig(particle_attention=particle_attention),
        composer=composer,
        stream_fuser=None,
        use_varlen=False,
        source_conditioning_config=SourceConditioningConfig(n_sources=0, mode="additive"),
        moe_config=None,
        pooling_config=PoolingConfig(kind="class", mode="shared"),
    )
    model.eval()
    return model


class TestForceMathSDP:
    def test_force_math_sdp_swaps_flash_to_math(self) -> None:
        backbone = _make_flash_sdp_particle_transformer()

        attends = [m for m in backbone.modules() if isinstance(m, Attend)]
        assert attends, "expected at least one Attend module in the test fixture"
        for a in attends:
            assert a.use_sdp is True
            # pre-swap: at least one CUDA-only kernel is active (the order of
            # `_sdp_backend_keys` follows dict-iteration on the backend table,
            # so compare as a set)
            assert "enable_math" not in a._sdp_backend_keys
            assert set(a._sdp_backend_keys) <= {"enable_flash", "enable_mem_efficient"}

        swapped = _force_math_sdp_backend(backbone)
        assert swapped == len(attends)
        for a in attends:
            assert a.use_sdp is True
            assert a._sdp_backend_keys == ["enable_math"]

    def test_export_runs_after_math_sdp_swap(self, tmp_path: Path) -> None:
        backbone = _make_flash_sdp_particle_transformer()
        cfg = _real_jagged_only_cfg()

        exporter = ONNXExporter(
            backbone=backbone,
            inference_cfg=cfg,
            output_dir=tmp_path,
            composer_max_tokens={"jets": _MAX_OBJECTS},
        )
        onnx_path = exporter.export("flash_to_math")
        assert onnx_path.is_file()

        # Post-export, every wrapped Attend module must be on the math backend.
        for a in (m for m in exporter.wrapper.modules() if isinstance(m, Attend)):
            assert a._sdp_backend_keys == ["enable_math"]


# ---------------------------------------------------------------------------
# Varlen-to-dense rebuild: flex_attention isn't ONNX-traceable, so the
# exporter rebuilds the backbone with `use_varlen=False` and copies weights
# over before tracing. Same trained params, dense forward routing.
# ---------------------------------------------------------------------------


def _make_varlen_particle_transformer(class_attention: bool = False) -> ParticleTransformer:
    """Real ParticleTransformer with `use_varlen=True` so the rebuild kicks in.

    With `class_attention` a class-attention tail reads the encoder output into the CLS token.
    """
    composer = _make_jagged_only_composer(_DIM, add_cls=True)
    block = AttentionBlockConfig(
        embedding_dim=_DIM,
        heads=2,
        dim_head=8,
        attn_dropout=0.0,
        ff_hidden_mult=2,
        ff_dropout=0.0,
        ff_block_variant="SwiGLU",
        norm_type="LayerNorm",
        qk_norm_type=None,
        talking_heads=False,
        sdp_backend=None,
    )
    attn = AttentionEncoderConfig(block=block, depth=1)
    particle_attention = ParticleAttentionConfig(
        specs=[
            ParticleFeatureSpec(
                object_name="jets",
                pt="jet_pt",
                eta="jet_eta",
                phi="jet_phi",
                energy="jet_e",
                quantities=("delta_r", "kt", "z", "m2"),
            ),
        ],
    )
    stream_fuser: StreamFuser | None = None
    if class_attention:
        stream_fuser = StreamFuser(
            dim=_DIM,
            pre_backbone_groups=(),
            class_attn_groups=["cls"],
            class_attention=ClassAttentionConfig(heads=2, dim_head=8, attn_dropout=0.0, ff_dropout=0.0),
        )

    model = ParticleTransformer(
        attn_config=attn,
        tasks=_classification_task(),
        model_config=ParticleTransformerConfig(particle_attention=particle_attention),
        composer=composer,
        stream_fuser=stream_fuser,
        use_varlen=True,
        source_conditioning_config=SourceConditioningConfig(n_sources=0, mode="additive"),
        moe_config=None,
        pooling_config=PoolingConfig(kind="class", mode="shared"),
    )
    model.eval()
    return model


class TestVarlenToDenseRebuild:
    def test_is_varlen_backbone_detects_flag_and_modules(self) -> None:
        varlen_bb = _make_varlen_particle_transformer()
        assert _is_varlen_backbone(varlen_bb) is True
        assert any(isinstance(m, VarlenAttend) for m in varlen_bb.modules())

        dense_bb = _make_real_particle_transformer()
        assert _is_varlen_backbone(dense_bb) is False
        assert not any(isinstance(m, VarlenAttend) for m in dense_bb.modules())

    @pytest.mark.parametrize("class_attention", [False, True], ids=["cls-token", "class-attention-tail"])
    def test_export_auto_swaps_varlen_to_dense(self, tmp_path: Path, class_attention: bool) -> None:
        backbone = _make_varlen_particle_transformer(class_attention)
        cfg = _real_jagged_only_cfg()

        exporter = ONNXExporter(
            backbone=backbone,
            inference_cfg=cfg,
            output_dir=tmp_path,
            composer_max_tokens={"jets": _MAX_OBJECTS},
        )
        onnx_path = exporter.export("varlen_to_dense")
        assert onnx_path.is_file()

        # Post-export, the wrapper holds a dense rebuild: no VarlenAttend modules
        # remain, and `use_varlen` is off on the backbone itself.
        rebuilt = exporter.wrapper.backbone
        assert getattr(rebuilt, "use_varlen", False) is False
        assert not any(isinstance(m, VarlenAttend) for m in rebuilt.modules())

    def test_dense_backbone_rebuilds_a_varlen_backbone_with_its_weights(self) -> None:
        varlen_bb = _make_varlen_particle_transformer()

        dense = dense_backbone(varlen_bb)

        assert dense is not varlen_bb
        assert type(dense) is type(varlen_bb)
        assert not _is_varlen_backbone(dense)
        assert not dense.training
        trained = varlen_bb.state_dict()
        for name, weight in dense.state_dict().items():
            assert torch.equal(weight, trained[name]), name

    def test_dense_backbone_returns_a_dense_backbone_as_it_is(self) -> None:
        dense_bb = _make_real_particle_transformer()

        assert dense_backbone(dense_bb) is dense_bb


# ---------------------------------------------------------------------------
# Fixed mlmass: parametric models can pin the `mlmass` column to a constant
# inside the ONNX graph so downstream code doesn't have to fill it.
# ---------------------------------------------------------------------------


class TestFixedMlMass:
    @staticmethod
    def _ml_mass_cfg(ml_mass: float) -> InferenceConfig:
        return InferenceConfig(
            source_id=0,
            source_name="2L_Run2",
            task=_TASK_NAME,
            num_classes=_N_CLASSES,
            ml_mass=ml_mass,
            flat=[
                InferenceFlatModality(
                    modality="events",
                    columns=["mlmass", "mbb", "mcc"],
                ),
            ],
            jagged=[
                InferenceJaggedModality(
                    modality="jets",
                    columns=["jet_pt", "jet_eta", "jet_phi", "jet_e"],
                    valid_type_field="jet_type",
                    valid_type_values=[2],
                    onnx_input="X_jets",
                ),
            ],
        )

    def test_export_pins_mlmass_column(self, tmp_path: Path) -> None:
        ort = _onnxruntime_or_skip()

        cfg = self._ml_mass_cfg(ml_mass=125.0)
        backbone = DummyBackbone(n_classes=_N_CLASSES).eval()
        _warm_up_lazy(backbone, cfg)

        exporter = ONNXExporter(
            backbone=backbone,
            inference_cfg=cfg,
            output_dir=tmp_path,
            composer_max_tokens={"jets": _MAX_OBJECTS},
        )
        onnx_path = exporter.export("ml_mass")
        assert onnx_path.is_file()

        # The exported ONNX should produce identical outputs no matter what value the
        # caller writes into the `mlmass` column - the FixedMlMass wrapper overrides it
        # to 125.0 inside the graph before the inner wrapper consumes it.
        rng = np.random.default_rng(0)
        B = 3
        X_a = rng.standard_normal((B, 3)).astype(np.float32)
        X_b = X_a.copy()
        # pour very different mlmass values into column 0 of the two batches
        X_a[:, 0] = 50.0
        X_b[:, 0] = 5000.0
        X_jets = rng.standard_normal((B, _MAX_OBJECTS, 5)).astype(np.float32)
        X_jets[..., -1] = 2.0

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        out_a = sess.run(["probs"], {"X_events": X_a, "X_jets": X_jets})[0]
        out_b = sess.run(["probs"], {"X_events": X_b, "X_jets": X_jets})[0]
        np.testing.assert_allclose(out_a, out_b, atol=1e-5, rtol=1e-4)

        # And the override actually fires: feeding X with mlmass already at 125 gives
        # the same result as feeding any other value.
        X_c = X_a.copy()
        X_c[:, 0] = 125.0
        out_c = sess.run(["probs"], {"X_events": X_c, "X_jets": X_jets})[0]
        np.testing.assert_allclose(out_a, out_c, atol=1e-5, rtol=1e-4)

    def test_no_flat_raises(self) -> None:
        cfg = InferenceConfig(
            source_id=0,
            source_name="2L_Run2",
            task=_TASK_NAME,
            num_classes=_N_CLASSES,
            ml_mass=125.0,
            flat=[],
            jagged=[
                InferenceJaggedModality(
                    modality="jets",
                    columns=["jet_pt", "jet_eta", "jet_phi", "jet_e"],
                    valid_type_field="jet_type",
                    valid_type_values=[2],
                    onnx_input="X_jets",
                ),
            ],
        )
        backbone = DummyBackbone(n_classes=_N_CLASSES).eval()

        with pytest.raises(ValueError, match="no flat modalities"):
            ONNXExporter(backbone, cfg, output_dir="/tmp", composer_max_tokens={"jets": _MAX_OBJECTS})

    def test_missing_mlmass_column_raises(self) -> None:
        cfg = InferenceConfig(
            source_id=0,
            source_name="2L_Run2",
            task=_TASK_NAME,
            num_classes=_N_CLASSES,
            ml_mass=125.0,
            flat=[
                InferenceFlatModality(modality="events", columns=["mbb", "mcc"]),  # no mlmass
            ],
            jagged=[],
        )
        backbone = DummyBackbone(n_classes=_N_CLASSES).eval()

        with pytest.raises(ValueError, match="no flat column named"):
            ONNXExporter(backbone, cfg, output_dir="/tmp", composer_max_tokens={})


class BinaryComposedExportBackbone(nn.Module):
    """A binary BCE classifier with one logit and a mean weight head, the Type-II layout."""

    def __init__(self) -> None:
        super().__init__()
        classifier = ClassificationTask(
            n_classes=2,
            task_name=_COMPOSED_CLS_TASK,
            loss_name="bce",
            per_source_class_weight=[[1.0, 1.0], [1.5, 0.7]],
        )
        weight = MeanWeightRegressionTask(
            n_classes=2,
            task_name=_COMPOSED_WEIGHT_TASK,
            standardize_by_z=True,
            z_per_source_class=[[0.25, 0.5], [0.4, 1.1]],
            z_per_source_class_valid=[[True, True], [True, True]],
            z_source_names=["src0", _COMPOSED_SOURCE_NAME],
        )
        self.tasks = nn.ModuleList([classifier, weight])
        self.source_name_to_source_id = {"src0": 3, _COMPOSED_SOURCE_NAME: _COMPOSED_SOURCE_ID}
        self.source_name_to_index = {"src0": 0, _COMPOSED_SOURCE_NAME: _COMPOSED_SOURCE_NAME_INDEX}

        self.classifier = nn.Linear(2, 1)
        self.weight = nn.Linear(2, 2)
        with torch.no_grad():
            self.classifier.weight.copy_(torch.tensor([[0.4, -0.2]]))
            self.classifier.bias.copy_(torch.tensor([0.1]))
            self.weight.weight.copy_(torch.tensor([[0.3, 0.1], [-0.4, 0.2]]))
            self.weight.bias.copy_(torch.tensor([0.2, 0.5]))

    def forward(
        self,
        batch: dict[str, dict[str, torch.Tensor]],
        source_ids: torch.Tensor | None = None,
        source_name: str | None = None,
    ) -> dict[str, torch.Tensor]:
        del source_ids, source_name
        events = batch["events"]
        features = torch.stack([events["x0"], events["x1"]], dim=-1)
        return {
            _COMPOSED_CLS_TASK: self.classifier(features),
            _COMPOSED_WEIGHT_TASK: self.weight(features),
        }


def test_binary_classifier_composed_export_matches_the_composition(tmp_path: Path) -> None:
    """One BCE logit `z` composes as the two logits `[0, z]`, in torch and in the exported graph."""
    ort = _onnxruntime_or_skip()
    backbone = BinaryComposedExportBackbone().eval()
    cfg = InferenceConfig(
        source_id=_COMPOSED_SOURCE_ID,
        source_name=_COMPOSED_SOURCE_NAME,
        task=_COMPOSED_CLS_TASK,
        num_classes=2,
        flat=[InferenceFlatModality(modality="events", columns=["x0", "x1"])],
        weight_task=_COMPOSED_WEIGHT_TASK,
        composition_eps=_COMPOSITION_EPS,
    )
    exporter = ONNXExporter(
        backbone=backbone,
        inference_cfg=cfg,
        output_dir=tmp_path,
        composer_max_tokens={},
        class_labels={"signal": 0, "background": 1},
    )
    onnx_path = exporter.export("composed_binary")
    x = np.asarray([[0.2, -0.4], [1.5, 0.7], [-2.0, 1.0], [0.0, 0.0]], dtype=np.float32)

    with torch.inference_mode():
        torch_out = exporter.wrapper(torch.from_numpy(x)).cpu().numpy()

        # the composition by hand, for source row 1
        features = torch.from_numpy(x)
        z = backbone.classifier(features)
        logits = torch.cat([torch.zeros_like(z), z], dim=-1)
        z_row = torch.tensor([0.4, 1.1])
        w_bar = torch.clamp(backbone.weight(features) * z_row, min=_COMPOSITION_EPS * z_row)
        expected = torch.softmax(logits - torch.log(torch.tensor([1.5, 0.7])) + torch.log(w_bar), dim=-1).numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(["probs"], {"X_events": x})[0]

    assert torch_out.shape == (4, 2)
    np.testing.assert_allclose(torch_out, expected, atol=1e-6)
    np.testing.assert_allclose(ort_out, torch_out, atol=1e-5, rtol=1e-4)


def _write_run(run_dir: Path, values: list[float], monitor_mode: str = "min") -> None:
    """Write a run directory with its `config.yaml`, a `last.ckpt` and one top-k checkpoint per monitor value."""
    run_dir.mkdir()
    training = {"monitor": "val_metrics/loss", "monitor_mode": monitor_mode}
    OmegaConf.save({"training_config": {"training": training}}, run_dir / "config.yaml")
    (run_dir / "last.ckpt").touch()
    for step, value in enumerate(values):
        (run_dir / f"{run_dir.name}_epoch={step}_step={step * 10}_val_metrics_loss={value:.5f}.ckpt").touch()


def test_resolve_checkpoints_globs_run_directories(tmp_path: Path) -> None:
    """A glob gives every run directory, with its best or its last checkpoint."""
    _write_run(tmp_path / "run_fold0", [0.3, 0.1, 0.2])
    _write_run(tmp_path / "run_fold1", [0.2, 0.4])
    pattern = str(tmp_path / "run_fold*")

    best = resolve_checkpoints([pattern], "best")
    assert [path.name for path in best] == [
        "run_fold0_epoch=1_step=10_val_metrics_loss=0.10000.ckpt",
        "run_fold1_epoch=0_step=0_val_metrics_loss=0.20000.ckpt",
    ]

    last = resolve_checkpoints([pattern], "last")
    assert last == [tmp_path / "run_fold0" / "last.ckpt", tmp_path / "run_fold1" / "last.ckpt"]


def test_resolve_checkpoints_best_follows_the_monitor_mode(tmp_path: Path) -> None:
    """The best checkpoint is the highest value for `max`, and the earliest step of a tie."""
    _write_run(tmp_path / "max_run", [0.3, 0.1, 0.3], monitor_mode="max")
    _write_run(tmp_path / "tie_run", [0.2, 0.2])

    (best_max,) = resolve_checkpoints([str(tmp_path / "max_run")], "best")
    assert best_max.name == "max_run_epoch=0_step=0_val_metrics_loss=0.30000.ckpt"

    (best_tie,) = resolve_checkpoints([str(tmp_path / "tie_run")], "best")
    assert best_tie.name == "tie_run_epoch=0_step=0_val_metrics_loss=0.20000.ckpt"


def test_resolve_checkpoints_keeps_a_checkpoint_file(tmp_path: Path) -> None:
    """A .ckpt file is exported as given, whatever the `best` or `last` choice."""
    _write_run(tmp_path / "run", [0.3, 0.1])
    ckpt = tmp_path / "run" / "run_epoch=0_step=0_val_metrics_loss=0.30000.ckpt"

    assert resolve_checkpoints([str(ckpt)], "last") == [ckpt]


def test_resolve_checkpoints_rejects_bad_paths(tmp_path: Path) -> None:
    """A pattern without a match, a run without top-k checkpoints and a file that is not a .ckpt raise."""
    _write_run(tmp_path / "run", [])

    with pytest.raises(FileNotFoundError, match="matches"):
        resolve_checkpoints([str(tmp_path / "missing_*")], "best")

    with pytest.raises(FileNotFoundError, match="val_metrics/loss"):
        resolve_checkpoints([str(tmp_path / "run")], "best")

    with pytest.raises(ValueError, match="not a run directory"):
        resolve_checkpoints([str(tmp_path / "run" / "config.yaml")], "best")
