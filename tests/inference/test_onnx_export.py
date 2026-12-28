import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import awkward as ak
import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from f9columnar.ml.collate import AwkwardCollate
from omegaconf import OmegaConf
from seesawml.analysis.plot import BatchModel
from seesawml.inference.onnx_export import (
    EVENT_INPUT,
    ONNXExporter,
    _force_math_sdp_backend,
    object_input_name,
    resolve_checkpoints,
    resolve_source_training_yields,
)
from seesawml.inference.topk_model_average import CheckpointEnsemble
from seesawml.inference.wrapper import InferenceConfig, InferenceModality
from seesawml.models.attention.attend import Attend
from seesawml.models.attention.config import AttentionBlockConfig, AttentionEncoderConfig
from seesawml.models.attention.particle_attention.config import (
    METConfig,
    METInjectionConfig,
    ParticleAttentionConfig,
    ParticleFeatureSpec,
    ParticleTransformerConfig,
)
from seesawml.models.attention.particle_attention.particle_transformer import ParticleTransformer
from seesawml.models.attention.pooling import FieldAttentionPool, PoolingConfig
from seesawml.models.components.moe import MoEConfig
from seesawml.models.components.stream_fuser import ClassAttentionConfig, StreamFuser
from seesawml.models.dnn import DNN, DNNConfig
from seesawml.models.embeddings.composer import Composer, ComposerAux
from seesawml.models.embeddings.config import FieldSpec
from seesawml.models.embeddings.embedders import EventEmbedder, ParticleEmbedder, SourceConditioningConfig
from seesawml.models.sets.deep_sets import DeepSets, DeepSetsConfig
from seesawml.models.tasks.base import Task
from seesawml.models.tasks.classification import ClassificationTask
from seesawml.models.tasks.hidden_objects import HiddenObjectsTask
from seesawml.models.tasks.weight_head import WeightRegressionManager
from seesawml.models.tasks.weight_regression import MeanWeightRegressionTask
from seesawml.training.batch import ModalityInputs, ModelInputs
from seesawml.training.train import load_checkpoint
from torch import nn

_TASK = "classification"
_SOURCE = "src1"  # the exported source, the second of the two sources of the models
_DIM = 16
_CLASSES = ["signal", "diboson", "top"]
_Z_ROWS = [[0.25, 0.5, 1.0], [0.4, 1.1, 3.0]]

# the modalities of the Type-II configs, two event tokens and four kinds of objects, with small caps
_EVENT_COLUMNS = {"count_token": ["nleptons", "njets"], "met_token": ["met", "metphi"]}
_OBJECT_COLUMNS = {
    "jet": ["jet_pt", "jet_eta", "jet_phi", "jet_e"],
    "el": ["el_pt", "el_eta", "el_phi", "el_charge"],
    "mu": ["mu_pt", "mu_eta", "mu_phi", "mu_charge"],
    "tau": ["tau_pt", "tau_eta", "tau_phi", "tau_charge"],
}
_CAPS = {"jet": 4, "el": 2, "mu": 2, "tau": 1}
_KINEMATICS = ("delta_r", "kt", "z", "m2", "m_t")

_JETS = {"jet": _OBJECT_COLUMNS["jet"]}
_MET = {"met_token": _EVENT_COLUMNS["met_token"]}


def _fields(columns: list[str]) -> list[FieldSpec]:
    return [FieldSpec(name=column, kind="continuous", transform="none") for column in columns]


def _block(sdp_backend: dict[str, bool] | None = None, talking_heads: bool = False) -> AttentionBlockConfig:
    return AttentionBlockConfig(
        embedding_dim=_DIM,
        heads=2,
        dim_head=8,
        attn_dropout=0.0,
        ff_hidden_mult=2,
        ff_dropout=0.0,
        ff_block_variant="SwiGLU",
        norm_type="RMSNorm",
        qk_norm_type="RMSNorm",
        talking_heads=talking_heads,
        sdp_backend=sdp_backend,
    )


def _classifier(n_classes: int) -> list[Task]:
    return [ClassificationTask(n_classes=n_classes, task_name=_TASK)]


def _composed(diboson_events: bool = True) -> list[Task]:
    """Return a classifier with the class weights of each source, and the mean weight head that corrects it.

    Without `diboson_events`, the exported source has no training events of this class.
    """
    classifier = ClassificationTask(
        n_classes=3,
        task_name=_TASK,
        per_source_class_weight=[[1.0, 1.0, 1.0], [1.5, 0.7 if diboson_events else 0.0, 2.2]],
    )
    weight = MeanWeightRegressionTask(
        n_classes=3,
        task_name="weight_reg",
        standardize_by_z=True,
        z_per_source_class=_Z_ROWS,
        z_per_source_class_valid=[[True] * 3, [True, diboson_events, True]],
        z_source_names=["src0", _SOURCE],
    )
    return [classifier, weight]


def _type_ii_model(
    tasks: list[Task],
    *,
    moe: bool = False,
    met_injection: bool = False,
    field_pool: bool = False,
    talking_heads: bool = False,
    cross_pool: bool = False,
) -> ParticleTransformer:
    """Build a small `ParticleTransformer` laid out as the Type-II configs.

    The count and the MET tokens are prepended onto the objects, the CLS token reads the stream in a class-attention
    tail, and the jets, electrons and muons have float64 pair features with the MET channels. The taus are a modality
    without kinematics: they take no part in the pair features. `talking_heads` is the option of the `field_pool`.
    With `cross_pool` a cross-attention pool reads the stream, instead of the CLS token.
    """
    embedders: dict[str, nn.Module] = {}
    for name, columns in _EVENT_COLUMNS.items():
        embedders[name] = EventEmbedder(fields=_fields(columns), dim=_DIM, n_tokens=1, modality_name=name)

    for name, columns in _OBJECT_COLUMNS.items():
        embedders[name] = ParticleEmbedder(fields=_fields(columns), dim=_DIM, modality_name=name)

    pool = None
    if field_pool:
        pool = FieldAttentionPool(
            _DIM,
            heads=2,
            dim_head=8,
            modality_names=list(embedders),
            ff_block="SwiGLU",
            talking_heads=talking_heads,
        )

    met = METConfig(event_modality="met_token", pt="met", phi="metphi")
    specs = [
        ParticleFeatureSpec("jet", "jet_pt", "jet_eta", "jet_phi", energy="jet_e", quantities=_KINEMATICS, met=met),
        ParticleFeatureSpec("el", "el_pt", "el_eta", "el_phi", rest_mass=0.000511, quantities=_KINEMATICS, met=met),
        ParticleFeatureSpec("mu", "mu_pt", "mu_eta", "mu_phi", rest_mass=0.106, quantities=_KINEMATICS, met=met),
    ]
    injection = METInjectionConfig(event_modality="met_token") if met_injection else None
    particle_attention = ParticleAttentionConfig(specs=specs, met_injection=injection, kinematics_dtype="float64")

    tail = None
    if not cross_pool:
        tail = ClassAttentionConfig(heads=2, dim_head=8, attn_dropout=0.0, ff_dropout=0.0)

    model = ParticleTransformer(
        attn_config=AttentionEncoderConfig(block=_block(), depth=2),
        tasks=tasks,
        model_config=ParticleTransformerConfig(particle_attention=particle_attention),
        composer=Composer(embedders=embedders, dim=_DIM, add_cls=not cross_pool, field_attention_pool=pool),
        stream_fuser=StreamFuser(
            dim=_DIM,
            pre_backbone_groups=list(_EVENT_COLUMNS),
            class_attn_groups=["cls"] if tail else [],
            pass_through_groups=(),
            class_attention=tail,
        ),
        source_conditioning_config=SourceConditioningConfig(
            n_sources=2, mode="additive", source_names=("src0", _SOURCE), source_ids=(0, 1)
        ),
        moe_config=MoEConfig(layers=[0]) if moe else None,
        pooling_config=PoolingConfig(kind="class" if tail else "cross", mode="shared"),
    )
    return model.eval()


def _deep_sets(set_pooling: str, sdp_backend: dict[str, bool] | None = None, talking_heads: bool = False) -> DeepSets:
    """Build a `DeepSets` of the jets. `sdp_backend` and `talking_heads` are options of `set_pooling="attention"`."""
    attn_config = None
    if set_pooling == "attention":
        attn_config = AttentionEncoderConfig(block=_block(sdp_backend, talking_heads), depth=1)

    embedder = ParticleEmbedder(fields=_fields(_JETS["jet"]), dim=_DIM, modality_name="jet")
    model = DeepSets(
        attn_config=attn_config,
        tasks=_classifier(3),
        model_config=DeepSetsConfig(
            embedding_dim=_DIM,
            encoder_layers=1,
            decoder_layers=1,
            norm_type="LayerNorm",
            set_pooling=set_pooling,
            use_residual=True,
        ),
        composer=Composer(embedders={"jet": embedder}, dim=_DIM, add_cls=False),
        stream_fuser=None,
        moe_config=None,
        pooling_config=PoolingConfig(kind="cross" if set_pooling == "attention" else "class", mode="shared"),
    )
    return model.eval()


def _flat_deep_sets() -> DeepSets:
    """Build a `DeepSets` of the MET token alone, which the `StreamFuser` prepends onto an empty main stream."""
    embedder = EventEmbedder(fields=_fields(_MET["met_token"]), dim=_DIM, n_tokens=1, modality_name="met_token")
    model = DeepSets(
        attn_config=None,
        tasks=_classifier(3),
        model_config=DeepSetsConfig(
            embedding_dim=_DIM,
            encoder_layers=1,
            decoder_layers=1,
            norm_type="LayerNorm",
            set_pooling="mean",
            use_residual=True,
        ),
        composer=Composer(embedders={"met_token": embedder}, dim=_DIM, add_cls=False),
        stream_fuser=StreamFuser(
            dim=_DIM, pre_backbone_groups=["met_token"], class_attn_groups=None, pass_through_groups=()
        ),
        moe_config=None,
        pooling_config=PoolingConfig(kind="class", mode="shared"),
    )
    return model.eval()


def _dnn(columns: list[str] | None = None, n_classes: int = 3) -> DNN:
    """Build a `DNN` of the event columns `columns`, the MET ones by default."""
    modality = "events" if columns is not None else "met_token"
    embedder = EventEmbedder(
        fields=_fields(columns or _MET["met_token"]), dim=_DIM, modality_name=modality, skip_embedder=True
    )
    model = DNN(
        tasks=_classifier(n_classes),
        model_config=DNNConfig(depth=2, ff_block_variant="SwiGLU", standardize_continuous=True),
        composer=Composer(embedders={modality: embedder}, dim=_DIM, add_cls=False),
    )
    return model.eval()


class _MetOnlyBackbone(nn.Module):
    """Give every class the logit `log(met - shift)`, which is NaN for a MET below `shift`."""

    def __init__(self, shift: float) -> None:
        super().__init__()
        self.shift = shift

    def forward(self, batch: ModelInputs) -> dict[str, torch.Tensor]:
        logit = torch.log(batch.modalities["met_token"].columns["met"] - self.shift)
        return {_TASK: logit[:, None].expand(-1, 3)}


def _cfg(
    event_columns: dict[str, list[str]],
    object_columns: dict[str, list[str]],
    n_classes: int = 3,
    weight_task: str | None = None,
) -> InferenceConfig:
    """Return the export of `_SOURCE`, with `event_columns` in the event input and one input per `object_columns`."""
    flat: list[InferenceModality] = []
    for name, columns in event_columns.items():
        flat.append(InferenceModality(name, columns))

    jagged: list[InferenceModality] = []
    for name, columns in object_columns.items():
        jagged.append(InferenceModality(name, columns))

    return InferenceConfig(
        source_name=_SOURCE,
        source_id=1,
        task=_TASK,
        num_classes=n_classes,
        flat=flat,
        jagged=jagged,
        weight_task=weight_task,
    )


def _labels(n_classes: int) -> dict[str, int]:
    return {name: index for index, name in enumerate(_CLASSES[:n_classes])}


# ---------------------------------------------------------------------------
# The graph of one event against the model on a batch of the varlen collate
# ---------------------------------------------------------------------------


def _event_counts(cfg: InferenceConfig) -> list[dict[str, int]]:
    """Return the object counts of the events of `_assert_parity`, see there."""
    names: list[str] = []
    for modality in cfg.jagged:
        names.append(modality.modality)

    counts: list[dict[str, int]] = []
    for name in names:
        for n in range(_CAPS[name] + 3):
            event = dict.fromkeys(names, 1)
            event[name] = n
            counts.append(event)

    counts.append(dict.fromkeys(names, 0))
    beyond: dict[str, int] = {}
    for name in names:
        event = {}
        for other in names:
            event[other] = _CAPS[other]

        event[name] = 0
        counts.append(event)
        beyond[name] = _CAPS[name] + 2

    counts.append(beyond)

    return counts


def _random_columns(cfg: InferenceConfig, counts: list[dict[str, int]]) -> dict[str, list[np.ndarray]]:
    """Return random float32 columns of events with `counts[b][modality]` objects of each modality in event `b`.

    A column holds one array per event, with one value for an event column. The momenta are in GeV, and the energy of
    each object is above its momentum, so that the pair masses are real.
    """
    rng = np.random.default_rng(0)
    columns: dict[str, list[np.ndarray]] = {}
    for event in counts:
        values = {
            "nleptons": rng.integers(0, 5, 1).astype(np.float64),
            "njets": rng.integers(0, 12, 1).astype(np.float64),
            "met": rng.uniform(10.0, 300.0, 1),
            "metphi": rng.uniform(-np.pi, np.pi, 1),
        }
        for name, n in event.items():
            pt = rng.uniform(20.0, 200.0, n)
            eta = rng.uniform(-2.5, 2.5, n)
            values[f"{name}_pt"] = pt
            values[f"{name}_eta"] = eta
            values[f"{name}_phi"] = rng.uniform(-np.pi, np.pi, n)
            values[f"{name}_e"] = 1.1 * pt * np.cosh(eta)
            values[f"{name}_charge"] = rng.choice([-1.0, 1.0], n)

        for modality in [*cfg.flat, *cfg.jagged]:
            for column in modality.columns:
                columns.setdefault(column, []).append(values[column].astype(np.float32))

    return columns


def _batch_scores(
    backbone: nn.Module, cfg: InferenceConfig, columns: dict[str, list[np.ndarray]], counts: list[dict[str, int]]
) -> np.ndarray:
    """Return the `(B, K)` scores of the events in one batch of the varlen collate, as the analysis gives them."""
    # the training collate lists the objects before the event tokens, see the Type-II dataset configs
    fields: dict[str, Any] = {}
    modalities: dict[str, list[str]] = {}
    for modality in cfg.jagged:
        lengths: list[int] = []
        for event in counts:
            lengths.append(event[modality.modality])

        for column in modality.columns:
            fields[column] = ak.unflatten(np.concatenate(columns[column]), lengths)

        modalities[modality.modality] = modality.columns

    for modality in cfg.flat:
        for column in modality.columns:
            fields[column] = np.concatenate(columns[column])

        modalities[modality.modality] = modality.columns

    collate = AwkwardCollate(modalities)
    batch, _ = collate((ak.Array(fields), {}))

    composition = None
    if cfg.weight_task is not None:
        composition = WeightRegressionManager(getattr(backbone, "tasks"), cfg.task, cfg.weight_task, 1.0e-4)

    with torch.inference_mode():
        outputs = BatchModel(backbone, cfg.task, composition)(batch, source_name=cfg.source_name)  # type: ignore[arg-type]

    if composition is not None:
        return torch.softmax(outputs[f"{cfg.task}_corrected"], dim=-1).numpy()

    logits = outputs[cfg.task]
    if logits.shape[-1] == 1:
        # the one logit of a binary head is the one of class 1
        signal = torch.sigmoid(logits)
        return torch.cat([1.0 - signal, signal], dim=-1).numpy()

    return torch.softmax(logits, dim=-1).numpy()


def _graph_feed(cfg: InferenceConfig, columns: dict[str, list[np.ndarray]], event: int) -> dict[str, np.ndarray]:
    """Return the inputs of the graph for event `event`, as TNAnalysis feeds them."""
    feed: dict[str, np.ndarray] = {}
    if cfg.flat:
        values: list[np.ndarray] = []
        for modality in cfg.flat:
            for column in modality.columns:
                values.append(columns[column][event])

        feed[EVENT_INPUT] = np.concatenate(values)[None]  # (1, F)

    for modality in cfg.jagged:
        objects: list[np.ndarray] = []
        for column in modality.columns:
            objects.append(columns[column][event])

        feed[object_input_name(modality.modality)] = np.stack(objects, axis=-1)  # (n, F)

    return feed


def _assert_parity(
    tmp_path: Path, backbone: nn.Module, cfg: InferenceConfig, caps: dict[str, int] | None = None
) -> np.ndarray:
    """Check that the graph gives each event the score that the model gives it inside a batch, as in training.

    The batch comes from the F9Columnar varlen collate, and the model scores it as the analysis does, see `BatchModel`.
    Each object count runs from 0 to two beyond its cap with one object of each other modality, then come an event
    without objects, one without the objects of each modality with the others at their caps, and one beyond every cap.
    Returns the scores of the graph, one row per event.
    """
    exporter = ONNXExporter(
        backbone,
        cfg,
        tmp_path,
        composer_max_tokens=_CAPS if caps is None else caps,
        class_labels=_labels(int(cfg.num_classes or 0)),
    )
    session = ort.InferenceSession(str(exporter.export("model")), providers=["CPUExecutionProvider"])

    counts = _event_counts(cfg)
    columns = _random_columns(cfg, counts)
    expected = _batch_scores(backbone, cfg, columns, counts)
    scores = []
    for event, objects in enumerate(counts):
        served = np.stack(session.run(None, _graph_feed(cfg, columns, event)))
        np.testing.assert_allclose(served, expected[event], rtol=0.0, atol=1e-6, err_msg=f"objects {objects}")
        scores.append(served)

    return np.stack(scores)


_MODELS: dict[str, tuple[Callable[[], nn.Module], InferenceConfig]] = {
    "particle_transformer_multiclass": (lambda: _type_ii_model(_classifier(3)), _cfg(_EVENT_COLUMNS, _OBJECT_COLUMNS)),
    "particle_transformer_binary": (lambda: _type_ii_model(_classifier(2)), _cfg(_EVENT_COLUMNS, _OBJECT_COLUMNS, 2)),
    "particle_transformer_composed": (
        lambda: _type_ii_model(_composed()),
        _cfg(_EVENT_COLUMNS, _OBJECT_COLUMNS, weight_task="weight_reg"),
    ),
    "particle_transformer_cross_pool": (
        lambda: _type_ii_model(_classifier(3), cross_pool=True),
        _cfg(_EVENT_COLUMNS, _OBJECT_COLUMNS),
    ),
    "particle_transformer_hidden_objects": (
        lambda: _type_ii_model([*_classifier(3), HiddenObjectsTask()]),
        _cfg(_EVENT_COLUMNS, _OBJECT_COLUMNS),
    ),
    "particle_transformer_moe_met_injection": (
        lambda: _type_ii_model(_classifier(3), moe=True, met_injection=True),
        _cfg(_EVENT_COLUMNS, _OBJECT_COLUMNS),
    ),
    "particle_transformer_field_pool": (
        lambda: _type_ii_model(_classifier(3), field_pool=True),
        _cfg(_EVENT_COLUMNS, _OBJECT_COLUMNS),
    ),
    "particle_transformer_field_pool_talking_heads": (
        lambda: _type_ii_model(_classifier(3), field_pool=True, talking_heads=True),
        _cfg(_EVENT_COLUMNS, _OBJECT_COLUMNS),
    ),
    "deep_sets_mean_pool": (lambda: _deep_sets("mean"), _cfg({}, _JETS)),
    "deep_sets_attention_pool": (lambda: _deep_sets("attention"), _cfg({}, _JETS)),
    "deep_sets_attention_pool_talking_heads": (lambda: _deep_sets("attention", talking_heads=True), _cfg({}, _JETS)),
    "deep_sets_max_pool": (lambda: _deep_sets("max"), _cfg({}, _JETS)),
    "deep_sets_flat_only": (_flat_deep_sets, _cfg(_MET, {})),
    "dnn_flat_only": (_dnn, _cfg(_MET, {})),
}


@pytest.mark.parametrize("name", list(_MODELS))
def test_the_graph_gives_each_event_its_score_in_a_collated_batch(tmp_path: Path, name: str) -> None:
    # some random weight heads predict means near 0, where the composition magnifies the rounding beyond the tolerance
    torch.manual_seed(1)
    factory, cfg = _MODELS[name]
    _assert_parity(tmp_path, factory(), cfg)


def test_a_class_without_events_in_the_source_has_the_score_zero(tmp_path: Path) -> None:
    """Another source of the training has the class. The metadata holds no mean weight for it."""
    torch.manual_seed(1)
    backbone = _type_ii_model(_composed(diboson_events=False))
    scores = _assert_parity(tmp_path, backbone, _cfg(_EVENT_COLUMNS, _OBJECT_COLUMNS, weight_task="weight_reg"))
    assert (scores[:, 1] == 0.0).all()
    np.testing.assert_allclose(scores.sum(axis=1), 1.0, rtol=1e-6)

    metadata = json.loads((tmp_path / "model_metadata.json").read_text())
    assert metadata["z_per_class"] == pytest.approx({"signal": 0.4, "top": 3.0})


@pytest.mark.parametrize("mode", CheckpointEnsemble.MODES)
def test_an_ensemble_exports_as_its_members(tmp_path: Path, mode: str) -> None:
    """An ensemble runs each of its members on the one event, so it exports with nothing of its own."""
    members = [_type_ii_model(_classifier(3)), _type_ii_model(_classifier(3), moe=True)]
    _assert_parity(tmp_path, CheckpointEnsemble(members, mode=mode).eval(), _cfg(_EVENT_COLUMNS, _OBJECT_COLUMNS))


def test_the_graph_has_the_interface_of_a_salt_graph(tmp_path: Path) -> None:
    """One event: a `(1, F)` event input, one `(n, F)` input per kind of objects, one 0-d output per class.

    The graph has no data-dependent `NonZero`, and its pair kinematics run in float64 with their trigonometry in
    float32. The metadata keys its columns and caps by the name of the input, as TNAnalysis looks them up.
    """
    backbone = _type_ii_model(_composed())
    classifier = backbone.tasks[0]
    assert isinstance(classifier, ClassificationTask)
    yields = {"src0": {"signal": 1.0, "diboson": 2.0, "top": 3.0}, _SOURCE: {"signal": 4.0, "diboson": 5.0, "top": 6.0}}
    classifier._per_source_mc_weight_yields = yields

    ONNXExporter(
        backbone,
        _cfg(_EVENT_COLUMNS, _OBJECT_COLUMNS, weight_task="weight_reg"),
        tmp_path,
        composer_max_tokens=_CAPS,
        class_labels=_labels(3),
        training_yields=resolve_source_training_yields(backbone, _TASK, _SOURCE),
        fold=2,
        n_folds=5,
    ).export("model")

    model = onnx.shape_inference.infer_shapes(onnx.load(str(tmp_path / "model.onnx")))
    shapes: list[tuple[str, list[int | str]]] = []
    for value in [*model.graph.input, *model.graph.output]:
        dims: list[int | str] = []
        for dim in value.type.tensor_type.shape.dim:
            dims.append(dim.dim_param or dim.dim_value)

        shapes.append((value.name, dims))

    assert shapes == [
        ("event_features", [1, 4]),
        ("jet_features", ["n_jet", 4]),
        ("el_features", ["n_el", 4]),
        ("mu_features", ["n_mu", 4]),
        ("tau_features", ["n_tau", 4]),
        ("signal", []),
        ("diboson", []),
        ("top", []),
    ]

    dtypes: dict[str, int] = {}
    for value in [*model.graph.input, *model.graph.value_info]:
        dtypes[value.name] = value.type.tensor_type.elem_type

    ops: set[str] = set()
    float64_ops: set[str] = set()
    for node in model.graph.node:
        ops.add(node.op_type)
        for name in node.input:
            if dtypes.get(name) == onnx.TensorProto.DOUBLE:
                float64_ops.add(node.op_type)

    assert "NonZero" not in ops
    assert "Exp" in float64_ops
    assert not float64_ops & {"Cos", "Sin"}

    metadata = json.loads((tmp_path / "model_metadata.json").read_text())
    assert sorted(set(metadata) - {"commit_hash"}) == [
        "class_labels",
        "feature_names",
        "fold",
        "framework",
        "max_objects",
        "model_type",
        "n_folds",
        "output",
        "source_id",
        "source_name",
        "task_name",
        "training_yields",
        "z_per_class",
    ]
    assert metadata["feature_names"] == {
        "event_features": ["nleptons", "njets", "met", "metphi"],
        "jet_features": _OBJECT_COLUMNS["jet"],
        "el_features": _OBJECT_COLUMNS["el"],
        "mu_features": _OBJECT_COLUMNS["mu"],
        "tau_features": _OBJECT_COLUMNS["tau"],
    }
    assert metadata["max_objects"] == {"jet_features": 4, "el_features": 2, "mu_features": 2, "tau_features": 1}
    assert metadata["class_labels"] == {"signal": 0, "diboson": 1, "top": 2}
    assert (metadata["framework"], metadata["model_type"], metadata["output"]) == (
        "SeeSawML",
        "jagged",
        "physical_posterior",
    )
    assert (metadata["source_name"], metadata["source_id"], metadata["task_name"]) == (_SOURCE, 1, _TASK)
    assert (metadata["fold"], metadata["n_folds"]) == (2, 5)
    assert metadata["training_yields"] == yields[_SOURCE]
    # the Z row of the exported source, the one the graph multiplies into the weight head
    assert metadata["z_per_class"] == pytest.approx({"signal": 0.4, "diboson": 1.1, "top": 3.0})


def test_an_export_without_caps_takes_any_number_of_objects(tmp_path: Path) -> None:
    """The metadata has no `max_objects`, and the graph agrees with the model for more objects than it was traced with."""
    _assert_parity(tmp_path, _type_ii_model(_classifier(3)), _cfg(_EVENT_COLUMNS, _OBJECT_COLUMNS), caps={})
    assert "max_objects" not in json.loads((tmp_path / "model_metadata.json").read_text())


def test_a_plain_export_lands_in_output_dir_with_only_its_own_metadata(tmp_path: Path) -> None:
    """Without objects, folds, yields or a weight head, the metadata has no keys for them, and no temporary file stays."""
    onnx_path = ONNXExporter(_dnn(), _cfg(_MET, {}), tmp_path, composer_max_tokens={}, class_labels=_labels(3)).export(
        "live"
    )

    assert onnx_path == tmp_path / "live.onnx"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["live.onnx", "live_metadata.json"]
    metadata = json.loads((tmp_path / "live_metadata.json").read_text())
    assert sorted(set(metadata) - {"commit_hash"}) == [
        "class_labels",
        "feature_names",
        "framework",
        "model_type",
        "output",
        "source_id",
        "source_name",
        "task_name",
    ]
    assert metadata["feature_names"] == {"event_features": ["met", "metphi"]}


@pytest.mark.parametrize("n_classes", [2, 3])
def test_a_graph_without_num_classes_gives_the_logit_of_each_class(tmp_path: Path, n_classes: int) -> None:
    """The one logit `z` of a binary head gives two outputs too, `[0, z]`, whose softmax is the probability."""
    backbone = _dnn(n_classes=n_classes)
    cfg = _cfg(_MET, {})
    cfg.num_classes = None
    exporter = ONNXExporter(backbone, cfg, tmp_path, composer_max_tokens={}, class_labels=_labels(n_classes))
    session = ort.InferenceSession(str(exporter.export("logits")), providers=["CPUExecutionProvider"])
    served = np.stack(session.run(None, {EVENT_INPUT: np.array([[0.7, 0.2]], dtype=np.float32)}))

    columns = {"met": torch.tensor([0.7]), "metphi": torch.tensor([0.2])}
    batch = ModelInputs({"met_token": ModalityInputs(columns)})
    with torch.inference_mode():
        logits = backbone(batch)[_TASK][0].tolist()

    expected = logits if n_classes > 2 else [0.0, *logits]
    np.testing.assert_allclose(served, expected, rtol=0.0, atol=1e-5)
    assert json.loads((tmp_path / "logits_metadata.json").read_text())["output"] == "logits"


def test_a_failed_check_keeps_the_previous_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An export that fails the torch/onnxruntime check never replaces the model in `output_dir`."""
    (tmp_path / "live.onnx").write_bytes(b"previous model")
    exporter = ONNXExporter(_dnn(), _cfg(_MET, {}), tmp_path, composer_max_tokens={}, class_labels=_labels(3))

    def failed_check(onnx_path: Path) -> None:
        raise RuntimeError("torch and onnxruntime disagree")

    monkeypatch.setattr(exporter, "_check_onnx", failed_check)
    with pytest.raises(RuntimeError, match="disagree"):
        exporter.export("live")

    assert (tmp_path / "live.onnx").read_bytes() == b"previous model"


def test_the_check_rejects_a_graph_with_other_scores_than_torch(tmp_path: Path) -> None:
    """The weights change after the export, so the graph no longer gives the scores of the model."""
    backbone = _dnn()
    exporter = ONNXExporter(backbone, _cfg(_MET, {}), tmp_path, composer_max_tokens={}, class_labels=_labels(3))
    onnx_path = exporter.export("model")
    with torch.no_grad():
        for parameter in backbone.parameters():
            parameter.mul_(2.0)

    with pytest.raises(RuntimeError, match="Torch and onnxruntime differ"):
        exporter._check_onnx(onnx_path)


def test_the_check_rejects_a_non_finite_output(tmp_path: Path) -> None:
    """A graph that gives NaN fails the check, though torch gives the same NaN, and the previous export stays."""
    (tmp_path / "live.onnx").write_bytes(b"previous model")
    exporter = ONNXExporter(
        _MetOnlyBackbone(shift=2.0), _cfg(_MET, {}), tmp_path, composer_max_tokens={}, class_labels=_labels(3)
    )

    with pytest.raises(RuntimeError, match="non-finite"):
        exporter.export("live")

    assert (tmp_path / "live.onnx").read_bytes() == b"previous model"


def test_the_check_rejects_a_graph_that_ignores_an_input(tmp_path: Path) -> None:
    """A model whose output never depends on the jets gives a graph without `jet_features`, which TNAnalysis feeds."""
    exporter = ONNXExporter(
        _MetOnlyBackbone(shift=-1.0), _cfg(_MET, _JETS), tmp_path, composer_max_tokens=_CAPS, class_labels=_labels(3)
    )

    with pytest.raises(RuntimeError, match="do not depend on jet_features"):
        exporter.export("live")

    assert not (tmp_path / "live.onnx").exists()


def test_the_export_needs_the_class_labels() -> None:
    """The class labels name the outputs of the graph."""
    with pytest.raises(ValueError, match="needs the class labels"):
        ONNXExporter(_dnn(), _cfg(_MET, {}), "/tmp", composer_max_tokens={})


def test_a_composed_export_with_raw_logits_is_rejected() -> None:
    """`num_classes: null` with a weight head gives a graph that TNAnalysis refuses, so the export refuses it first."""
    cfg = _cfg(_MET, {}, weight_task="weight_reg")
    cfg.num_classes = None
    with pytest.raises(ValueError, match="A composed export needs"):
        ONNXExporter(_dnn(), cfg, "/tmp", composer_max_tokens={}, class_labels=_labels(3))


def test_resolve_source_training_yields_unknown_source_raises() -> None:
    backbone = _dnn()
    assert isinstance(backbone.tasks[0], ClassificationTask)
    backbone.tasks[0]._per_source_mc_weight_yields = {_SOURCE: {"signal": 1.0}}

    with pytest.raises(KeyError, match="no training yields"):
        resolve_source_training_yields(backbone, _TASK, "does_not_exist")


# ---------------------------------------------------------------------------
# Fixed mlmass: a parametric model can pin its `mlmass` column inside the graph
# ---------------------------------------------------------------------------


def test_a_fixed_mlmass_overrides_the_fed_column(tmp_path: Path) -> None:
    """The graph sets the `mlmass` column itself, so its output does not depend on the value TNAnalysis feeds."""
    columns = ["mlmass", "met", "metphi"]
    cfg = _cfg({"events": columns}, {})
    cfg.ml_mass = 125.0
    onnx_path = ONNXExporter(_dnn(columns), cfg, tmp_path, composer_max_tokens={}, class_labels=_labels(3)).export(
        "ml_mass"
    )

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    event = np.random.default_rng(0).random((1, 3), dtype=np.float32)
    outputs: list[np.ndarray] = []
    for ml_mass in (50.0, 5000.0, 125.0):
        event[0, 0] = ml_mass
        outputs.append(np.stack(session.run(None, {EVENT_INPUT: event})))

    np.testing.assert_allclose(outputs[0], outputs[1], atol=1e-5, rtol=1e-4)
    np.testing.assert_allclose(outputs[0], outputs[2], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("flat", [{}, _MET], ids=["no-event-input", "no-mlmass-column"])
def test_a_fixed_mlmass_without_an_mlmass_column_raises(flat: dict[str, list[str]]) -> None:
    cfg = _cfg(flat, _JETS)
    cfg.ml_mass = 125.0
    with pytest.raises(ValueError, match="needs an event column with `mlmass`"):
        ONNXExporter(_MetOnlyBackbone(shift=0.0), cfg, "/tmp", composer_max_tokens=_CAPS, class_labels=_labels(3))


# ---------------------------------------------------------------------------
# SDP-backend math swap: the dense attention of a pooling layer may pin the
# flash or mem-efficient kernel, which the CPU trace cannot run, so the
# exporter swaps it to MATH right before tracing.
# ---------------------------------------------------------------------------


_FLASH = {"enable_flash": True, "enable_mem_efficient": True, "enable_math": False}


def test_force_math_sdp_swaps_flash_to_math() -> None:
    backbone = _deep_sets("attention", _FLASH)

    attends = [m for m in backbone.modules() if isinstance(m, Attend)]
    assert attends, "expected at least one Attend module in the test fixture"
    for a in attends:
        assert a.use_sdp is True
        # the order of `_sdp_backend_keys` follows the backend table, so compare as a set
        assert set(a._sdp_backend_keys) <= {"enable_flash", "enable_mem_efficient"}

    assert _force_math_sdp_backend(backbone) == len(attends)
    for a in attends:
        assert a.use_sdp is True
        assert a._sdp_backend_keys == ["enable_math"]


def test_export_runs_after_math_sdp_swap(tmp_path: Path) -> None:
    exporter = ONNXExporter(
        _deep_sets("attention", _FLASH), _cfg({}, _JETS), tmp_path, composer_max_tokens=_CAPS, class_labels=_labels(3)
    )
    assert exporter.export("flash_to_math").is_file()

    for a in (m for m in exporter.wrapper.modules() if isinstance(m, Attend)):
        assert a._sdp_backend_keys == ["enable_math"]


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------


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
