import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
import torch
from seesawml.inference.onnx_export import (
    ONNXExporter,
    _force_math_sdp_backend,
    _is_varlen_backbone,
)
from seesawml.inference.wrapper import (
    InferenceConfig,
    InferenceFlatModality,
    InferenceJaggedModality,
)
from seesawml.models.attention.attend import Attend, VarlenAttend
from seesawml.models.attention.config import AttentionBlockConfig, AttentionEncoderConfig
from seesawml.models.attention.particle_attention.config import (
    ParticleAttentionConfig,
    ParticleFeatureSpec,
    ParticleTransformerConfig,
)
from seesawml.models.attention.particle_attention.particle_transformer import ParticleTransformer
from seesawml.models.attention.pooling import PoolingConfig
from seesawml.models.components.stream_fuser import StreamFuser
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.config import FieldSpec
from seesawml.models.embeddings.embedders import EventEmbedder, ParticleEmbedder, SourceConditioningConfig
from seesawml.models.sets.deep_sets import DeepSets, DeepSetsConfig
from seesawml.models.tasks.classification import ClassificationTask
from torch import nn

_TASK_NAME = "classification"
_N_CLASSES = 3
_DIM = 16
_MAX_OBJECTS = 4
_FLAT_COLS = ["mbb", "mcc"]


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
        modality_dropout_p=0.0,
        source_conditioning_config=SourceConditioningConfig(n_sources=0, mode="additive"),
        moe_config=None,
        source_film_config=None,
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
        met_config=None,
        per_layer_bias=False,
    )
    model = ParticleTransformer(
        attn_config=attn,
        tasks=_classification_task(),
        model_config=ParticleTransformerConfig(particle_attention=particle_attention),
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
        modality_dropout_p=0.0,
        source_conditioning_config=SourceConditioningConfig(n_sources=0, mode="additive"),
        moe_config=None,
        source_film_config=None,
        pooling_config=PoolingConfig(kind="class", mode="shared"),
    )
    model.eval()
    return model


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
        expected_inputs = ["jets"] if is_jagged else ["X"]
        md = _verify_metadata_common(tmp_path / f"{name}_metadata.json", expected_inputs, n_classes=_N_CLASSES)

        assert md["model_type"] == "jagged"

        if is_jagged:
            assert md["feature_names"]["jets"] == ["jet_pt", "jet_eta", "jet_phi", "jet_e", "jet_type"]
            assert md["max_objects"] == {"jets": _MAX_OBJECTS}
        else:
            assert md["feature_names"]["X"] == list(_FLAT_COLS)
            assert "max_objects" not in md, f"flat-only export must not carry max_objects: {md}"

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
            ort_out = sess.run(["probs"], {"X": X})[0]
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
        ort_inputs["X_events" if jagged else "X"] = X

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
    # (TNAnalysis C++ strips the `X_` prefix). Flat-only exports keep the literal
    # `X` because there's no prefix to strip.
    @pytest.mark.parametrize(
        "flat,jagged,expected_inputs",
        [
            (False, True, ["jets"]),
            (True, False, ["X"]),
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

        md = _verify_metadata_common(tmp_path / f"{name}_metadata.json", expected_inputs, n_classes=_N_CLASSES)
        assert md["model_type"] == "jagged"

        if jagged:
            assert md["feature_names"]["jets"] == ["jet_pt", "jet_eta", "jet_phi", "jet_e", "jet_type"]
            assert md["max_objects"] == {"jets": _MAX_OBJECTS}
        else:
            assert "max_objects" not in md, f"pure-flat exports must not carry max_objects: {md}"

        if flat:
            flat_input = "events" if jagged else "X"
            assert md["feature_names"][flat_input] == list(_FLAT_COLS)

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
            tmp_path / "multi_flat_metadata.json",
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
        met_config=None,
        per_layer_bias=False,
    )
    model = ParticleTransformer(
        attn_config=attn,
        tasks=_classification_task(),
        model_config=ParticleTransformerConfig(particle_attention=particle_attention),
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


def _make_varlen_particle_transformer() -> ParticleTransformer:
    """Real ParticleTransformer with `use_varlen=True` so the rebuild kicks in."""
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
        met_config=None,
        per_layer_bias=False,
    )
    model = ParticleTransformer(
        attn_config=attn,
        tasks=_classification_task(),
        model_config=ParticleTransformerConfig(particle_attention=particle_attention),
        composer=composer,
        stream_fuser=None,
        use_varlen=True,
        modality_dropout_p=0.0,
        source_conditioning_config=SourceConditioningConfig(n_sources=0, mode="additive"),
        moe_config=None,
        source_film_config=None,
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

    def test_export_auto_swaps_varlen_to_dense(self, tmp_path: Path) -> None:
        backbone = _make_varlen_particle_transformer()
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
        # caller writes into the `mlmass` column — the FixedMlMass wrapper overrides it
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
