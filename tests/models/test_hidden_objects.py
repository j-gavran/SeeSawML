"""Tests of the `hidden_objects` task: a second pass of the `ParticleTransformer` that guesses objects it does not see."""

import itertools
import math
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from lightning.fabric.utilities import move_data_to_device
from seesawml.models.attention.attend import PairBias
from seesawml.models.attention.config import AttentionBlockConfig, AttentionEncoderConfig
from seesawml.models.attention.particle_attention.config import (
    FTagConfig,
    METConfig,
    METInjectionConfig,
    PairwiseEmbedderConfig,
    ParticleAttentionConfig,
    ParticleFeatureSpec,
    ParticleTransformerConfig,
)
from seesawml.models.attention.particle_attention.particle_transformer import ParticleTransformer
from seesawml.models.attention.pooling import PoolingConfig
from seesawml.models.components.stream_fuser import ClassAttentionConfig, StreamFuser
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.config import FieldSpec, VarlenTokenStream
from seesawml.models.embeddings.embedders import EventEmbedder
from seesawml.models.model_builder import compile_backbone
from seesawml.models.tasks.classification import ClassificationTask
from seesawml.models.tasks.hidden_objects import DEFAULT_BINS, Binning, HiddenObjectsTask
from seesawml.training.batch import ModalityInputs, ModelInputs, SourceBatchView

from tests.filler import FillerCollate
from tests.models.test_particle_transformer_varlen import (
    FIELDS_PER_OBJ,
    _make_particle_embedder,
    _make_varlen_batch,
    requires_cuda,
)
from tests.pair_bias import full_table

LENGTHS = ([3, 1, 0, 9, 2], [1, 0, 0, 1, 2], [0, 2, 0, 1, 1])  # jets, electrons and muons of five events

# no guess of eta, and one more for the electrons and for the jets, which do not have the one before it
INPUT_FEATURES = {"eta": None, "el_phi": Binning(8, -3.2, 3.2), "jet_e": Binning(16, 1.0, 500.0, log=True)}


def _make_model(
    tasks: list[Any],
    met_injection: bool = False,
    input_norm: bool = True,
    per_layer_bias: bool = True,
    only_modalities: tuple[str, ...] = ("jets", "electrons", "muons"),
) -> ParticleTransformer:
    """Build a small model with an `events` token in front of the objects, and MET and b-tag pair channels."""
    dim = 32
    met = METConfig(event_modality="events", pt="met", phi="metphi", quantities=("cos_dphi", "sin_dphi", "ln_m_t"))
    specs: list[ParticleFeatureSpec] = []
    for name in only_modalities:
        short = FIELDS_PER_OBJ[name]
        is_jet = name == "jets"
        specs.append(
            ParticleFeatureSpec(
                object_name=name,
                pt=f"{short}_pt",
                eta=f"{short}_eta",
                phi=f"{short}_phi",
                energy="jet_e" if is_jet else None,
                rest_mass=None if is_jet else 0.1,
                quantities=("delta_r", "kt", "z", "m2"),
                met=met,
                ftag=FTagConfig(flavor="jet_ftag") if is_jet else None,
            )
        )

    attention = ParticleAttentionConfig(
        specs=specs,
        kinematics_dtype="float64",
        pairwise_embedder=PairwiseEmbedderConfig(per_layer_bias=per_layer_bias, input_norm=input_norm),
    )
    if met_injection:
        attention.met_injection = METInjectionConfig(
            event_modality="events", pt="met", phi="metphi", quantities=("cos_dphi", "ln_m_t"), mode="add"
        )

    embedders: dict[str, torch.nn.Module] = {
        name: _make_particle_embedder(short, dim) for name, short in FIELDS_PER_OBJ.items()
    }
    met_fields = [FieldSpec(name=name, kind="continuous", transform="none") for name in ("met", "metphi")]
    embedders["events"] = EventEmbedder(fields=met_fields, dim=dim, n_tokens=1, modality_name="events")

    block = AttentionBlockConfig(
        embedding_dim=dim, heads=2, dim_head=16, attn_dropout=0.0, ff_hidden_mult=2, ff_dropout=0.0
    )
    tail = ClassAttentionConfig(heads=2, dim_head=16, attn_dropout=0.0, ff_dropout=0.0)
    return ParticleTransformer(
        attn_config=AttentionEncoderConfig(block=block, depth=2),
        tasks=tasks,
        model_config=ParticleTransformerConfig(particle_attention=attention),
        composer=Composer(embedders=embedders, dim=dim, add_cls=True),
        stream_fuser=StreamFuser(
            dim=dim,
            pre_backbone_groups=("events",),
            class_attn_groups=["cls"],
            class_attn_depths=1,
            class_attention=tail,
        ),
        pooling_config=PoolingConfig(kind="class"),
    )


def _make_batch(lengths: tuple[list[int], list[int], list[int]], seed: int = 0) -> ModelInputs:
    """Return a packed batch whose jets have a mass and a b-tag from -1 to 6."""
    batch = _make_varlen_batch(*lengths, seed=seed, with_events=True)
    jets = batch.modalities["jets"].columns
    jets["jet_e"] = jets["jet_e"] * 1.05
    jets["jet_ftag"] = torch.randint(-1, 7, jets["jet_pt"].shape).float()
    return batch


def _hide_every_third(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide the objects 1, 4, 7, ... of every event instead of drawing them. Call it after the batches are made."""

    def rand(size: torch.Size, device: torch.device) -> torch.Tensor:
        return (torch.arange(size[-1], device=device) % 3 != 1).float().expand(size)

    monkeypatch.setattr(torch, "rand", rand)


def _encoder_calls(model: ParticleTransformer) -> list[tuple[VarlenTokenStream, list[PairBias]]]:
    """Return the list to which every call of the main encoder adds its stream and its pair bias."""
    calls: list[tuple[VarlenTokenStream, list[PairBias]]] = []
    model.main_encoder.register_forward_pre_hook(
        lambda _, args, kwargs: calls.append((args[0], kwargs["bias"])), with_kwargs=True
    )
    return calls


def _objects(batch: ModelInputs) -> list[list[dict[str, float]]]:
    """Return the raw columns of the objects of every event, in the order of the stream, also without their prefix."""
    n_events = len(batch.modalities["events"].columns["met"])
    events: list[list[dict[str, float]]] = [[] for _ in range(n_events)]
    for name, short in FIELDS_PER_OBJ.items():
        modality = batch.modalities[name]
        assert modality.cu_seqlens is not None
        for i in range(n_events):
            for row in range(int(modality.cu_seqlens[i]), int(modality.cu_seqlens[i + 1])):
                raw = {key: float(column[row]) for key, column in modality.columns.items()}
                columns = {key.removeprefix(f"{short}_"): value for key, value in raw.items()}
                events[i].append({"is_jet": float(name == "jets"), **raw, **columns})

    return events


def test_binning() -> None:
    linear = Binning(4, -2.0, 2.0)
    values = torch.tensor([-9.0, -2.0, -1.01, -0.99, 0.0, 1.99, 2.0, 9.0])
    assert linear(values).tolist() == [0, 0, 0, 1, 2, 3, 3, 3]

    # every bin of a log binning covers the same ratio: 1 to 10, 10 to 100, 100 to 1000
    log = Binning(3, 1.0, 1000.0, log=True)
    assert log(torch.tensor([-1.0, 0.0, 0.5, 1.0, 9.9, 10.1, 99.0, 101.0, 1.0e6])).tolist() == [0] * 5 + [1, 1, 2, 2]

    # the cast to an integer is not defined for these
    for binning, last in ((linear, 3), (log, 2)):
        assert binning(torch.tensor([math.nan, -math.inf, math.inf])).tolist() == [0, 0, last]

    edges = np.geomspace(5.0, 3000.0, 65)
    pt = torch.as_tensor(np.random.default_rng(0).uniform(5.0, 3000.0, 1000))
    assert DEFAULT_BINS["pt"](pt).tolist() == (np.digitize(pt.numpy(), edges) - 1).tolist()


@pytest.mark.parametrize(
    ("n_bins", "start", "stop", "log"), [(0, 0.0, 1.0, False), (8, 1.0, 1.0, False), (8, 0.0, 1.0, True)]
)
def test_a_binning_without_a_range_raises(n_bins: int, start: float, stop: float, log: bool) -> None:
    with pytest.raises(ValueError, match="A binning"):
        Binning(n_bins, start, stop, log)


def test_the_config_sets_the_task() -> None:
    energy = {"n_bins": 8, "start": 0, "stop": 100}
    bins = {"jet_e": energy, "pt": {"n_bins": 32, "log": False}, "eta": None}
    task = HiddenObjectsTask.from_config(
        {"kind": "hidden_objects", "share": 0.2, "hidden_dim": 64, "lambda": 0.5, "bins": bins}
    )
    assert (task.name, task.share, task.hidden_dim, task.loss_lambda) == ("hidden_objects", 0.2, 64, 0.5)
    assert list(task.bins.items()) == [
        ("pt", Binning(32, 5.0, 3000.0, log=False)),
        ("phi", DEFAULT_BINS["phi"]),
        ("mass", DEFAULT_BINS["mass"]),
        ("jet_e", Binning(8, 0.0, 100.0)),
    ]
    assert HiddenObjectsTask.from_config({}).bins == DEFAULT_BINS


@pytest.mark.parametrize(
    ("cfg", "match"),
    [
        ({"share": 0.0}, "share"),
        ({"share": 0.6}, "share"),
        ({"head": {}}, "unknown config keys"),
        ({"bins": {"jet_e": {"n_bins": 8}}}, "A binning takes"),
        ({"bins": {"pt": {"bins": 3}}}, "A binning takes"),
        ({"bins": {"jet_eta": None}}, "not 'jet_eta'"),
        ({"bins": dict.fromkeys(DEFAULT_BINS)}, "nothing to guess"),
    ],
)
def test_wrong_keys_raise(cfg: Mapping[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        HiddenObjectsTask.from_config(cfg)


def test_the_task_needs_a_transformer_with_particle_attention() -> None:
    with pytest.raises(ValueError, match="needs the ParticleTransformer"):
        HiddenObjectsTask().build_head(8)

    with pytest.raises(ValueError, match="takes one hidden_objects task"):
        _make_model([ClassificationTask(n_classes=3), HiddenObjectsTask(), HiddenObjectsTask()])

    with pytest.raises(ValueError, match=r"'jet_charge'\] are no input features"):
        _make_model([ClassificationTask(n_classes=3), HiddenObjectsTask(bins={"jet_charge": Binning(3, -1.5, 1.5)})])

    with pytest.raises(ValueError, match="only with `particle_attention`"):
        ParticleTransformer(
            attn_config=AttentionEncoderConfig(
                block=AttentionBlockConfig(embedding_dim=32, heads=2, dim_head=16), depth=1
            ),
            tasks=[ClassificationTask(n_classes=3), HiddenObjectsTask()],
            model_config=ParticleTransformerConfig(),
            composer=Composer(embedders={"jets": _make_particle_embedder("jet", 32)}, dim=32, add_cls=False),
            pooling_config=PoolingConfig(kind="cross"),
        )


def test_the_other_tasks_do_not_change() -> None:
    """The first pass gives what it gives without the task, and evaluation runs nothing else."""
    models: list[ParticleTransformer] = []
    for tasks in ([ClassificationTask(n_classes=3)], [HiddenObjectsTask(), ClassificationTask(n_classes=3)]):
        torch.manual_seed(0)
        models.append(_make_model(tasks))

    plain, model = models
    assert [task.name for task in model.tasks] == ["classification"]

    batch = _make_batch(LENGTHS)
    for is_training in (True, False):
        want = plain.train(is_training)(batch)
        got = model.train(is_training)(batch)
        assert set(got) == ({"classification", "hidden_objects"} if is_training else {"classification"})
        assert torch.equal(got["classification"], want["classification"])


@pytest.mark.parametrize("met_injection", [False, True])
@pytest.mark.parametrize("per_layer_bias", [False, True])
def test_nothing_gives_a_hidden_object_away(
    monkeypatch: pytest.MonkeyPatch, met_injection: bool, per_layer_bias: bool
) -> None:
    """The second pass reads the same, whatever values the hidden objects have."""
    # the norm of the pair features takes its statistics from all pairs of the batch
    model = _make_model(
        [ClassificationTask(n_classes=3), HiddenObjectsTask()],
        met_injection=met_injection,
        input_norm=False,
        per_layer_bias=per_layer_bias,
    )
    batch = _make_batch(LENGTHS)
    assert batch.combined is not None

    # the rows of the hidden objects in the columns of all modalities, one after the other
    starts = batch.combined.cu_seqlens.tolist()
    rows = [row for start, stop in itertools.pairwise(starts) for row in range(start + 1, stop, 3)]
    is_hidden = torch.zeros(starts[-1], dtype=torch.bool)
    is_hidden[batch.combined.perm[rows]] = True

    modalities: dict[str, ModalityInputs] = {}
    first = 0
    for name, modality in batch.modalities.items():
        columns = dict(modality.columns)
        if modality.cu_seqlens is not None:
            hidden = is_hidden[first : first + int(modality.cu_seqlens[-1])]
            first += len(hidden)
            for key, column in columns.items():
                other = 5.0 - column if key == "jet_ftag" else 0.5 * column + 1.0
                columns[key] = torch.where(hidden, other, column)
        modalities[name] = ModalityInputs(columns, modality.cu_seqlens)

    _hide_every_third(monkeypatch)
    calls = _encoder_calls(model)
    losses = [model(inputs)["hidden_objects"][:, 0] for inputs in (batch, ModelInputs(modalities, batch.combined))]

    for i, is_same in ((0, False), (1, True)):  # the first and the second pass
        (stream, bias), (other_stream, other_bias) = calls[i], calls[i + 2]
        bias, other_bias = (list(b) if isinstance(b, list) else [b] for b in (bias, other_bias))
        assert torch.equal(stream.tokens, other_stream.tokens) is is_same
        assert all(torch.equal(b.rows, c.rows) for b, c in zip(bias, other_bias, strict=True)) is is_same

    # only the values to guess are others
    assert not torch.equal(*losses)


def test_only_objects_with_pair_features_are_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    """The missing momentum, the filler and objects of other modalities stay, also when everything else is hidden."""
    model = _make_model([ClassificationTask(n_classes=3), HiddenObjectsTask()], only_modalities=("jets", "muons"))
    assert model.hidden_objects is not None
    batch = FillerCollate()(_make_batch(LENGTHS))
    monkeypatch.setattr(torch, "rand", lambda size, device: torch.zeros(size, device=device))

    # the learned bias of the pairs with a hidden object starts at zero, here it is the number of the layer
    own = model.hidden_objects.pair_bias
    assert len(own) == 2 and all(p.ndim == 1 and not p.any() for p in own)
    with torch.no_grad():
        for number, p in enumerate(own, start=1):
            p.fill_(number)

    calls = _encoder_calls(model)
    model(batch)
    (stream, _), (masked, bias) = calls

    ids = model.composer.modality_registry
    n_real = int(stream.cu_seqlens[-1])
    may_hide = (stream.modality_ids == ids["jets"]) | (stream.modality_ids == ids["muons"])
    changed = (masked.tokens != stream.tokens).any(dim=1)
    assert torch.equal(changed[:n_real], may_hide[:n_real])
    assert n_real < len(changed) and not changed[n_real:].any()

    # every event has the vectors of the places 0, 1, 2, ...
    types = model.token_conditioning.modality_table.weight
    starts = stream.cu_seqlens.tolist()
    for start, stop in itertools.pairwise(starts):
        for row in range(start + 1, stop):
            if may_hide[row]:
                want = model.hidden_objects.place_table.weight[row - start - 1] + types[stream.modality_ids[row]]
                torch.testing.assert_close(masked.tokens[row], want)

    # the first event has its missing momentum, three hidden jets and an electron, which has no pair features
    assert [lengths[0] for lengths in LENGTHS] == [3, 1, 0] and len(bias) == 2
    for number, layer in enumerate(bias, start=1):
        want = torch.zeros(5, 5)
        want[1:, 1:] = number
        want[4, 4] = 0.0
        table = full_table(layer, stream.cu_seqlens.diff().tolist())
        assert torch.equal(table[0, :, :5, :5], want.expand(table.shape[1], 5, 5))


@pytest.mark.parametrize("bins", [{}, INPUT_FEATURES], ids=["default", "input_features"])
@pytest.mark.parametrize("lengths", [LENGTHS, ([4], [0], [1]), ([0], [0], [0]), ([2, 3], [0, 0], [0, 0])])
def test_the_loss_is_the_one_of_every_guess(
    monkeypatch: pytest.MonkeyPatch,
    lengths: tuple[list[int], list[int], list[int]],
    bins: Mapping[str, Binning | None],
) -> None:
    """Every hidden object is guessed from its own state, feature by feature, computed here in a loop."""
    model = _make_model([ClassificationTask(n_classes=3), HiddenObjectsTask(hidden_dim=48, bins=bins)])
    batch = _make_batch(lengths)
    _hide_every_third(monkeypatch)

    states: list[VarlenTokenStream] = []
    model.main_encoder.register_forward_hook(lambda _, args, output: states.append(output))
    logits = model(batch)["hidden_objects"]

    guesser = model.hidden_objects
    assert guesser is not None
    want = torch.zeros(len(lengths[0]), 2)
    for i, objects in enumerate(_objects(batch)):
        for slot in range(1, len(objects), 3):
            obj = objects[slot]
            values = {"pt": obj["pt"], "eta": obj["eta"], "phi": obj["phi"]}
            if obj["is_jet"]:
                mass2 = obj["e"] ** 2 - (obj["pt"] * math.cosh(obj["eta"])) ** 2
                values = {"flavor": obj["ftag"], **values, "mass": math.sqrt(max(mass2, 0.0))}
            for name in guesser.columns:
                if name in obj:
                    values[name] = obj[name]

            # the missing momentum is the first token of every event
            x = guesser.project(states[1].tokens[int(states[1].cu_seqlens[i]) + 1 + slot])
            for name, b in guesser.bins.items():
                value = values.get(name, -math.inf)
                edges = (np.geomspace if b.log else np.linspace)(b.start, b.stop, b.n_bins + 1)
                target = min(max(int(np.digitize(value, edges)) - 1, 0), b.n_bins - 1)

                if name in values:
                    want[i, 0] += F.cross_entropy(guesser.heads[name](x), torch.tensor(target))
                    want[i, 1] += 1
                if name in guesser.known:
                    x = x + guesser.known[name](torch.tensor(target))

    torch.testing.assert_close(logits, want)
    n_guesses = max(int(want[:, 1].sum()), 1)
    loss = HiddenObjectsTask().loss(logits, SourceBatchView(batch, {}, 0))
    torch.testing.assert_close(loss, want[:, 0].sum() / n_guesses)


def test_the_unit_of_the_momenta_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bins are in GeV, also for columns in MeV."""
    model = _make_model([ClassificationTask(n_classes=3), HiddenObjectsTask()])
    batch = _make_batch(LENGTHS)
    _hide_every_third(monkeypatch)

    inputs = model._encoder_inputs([batch])
    guesser, kin = model.hidden_objects, inputs.kin
    assert guesser is not None and kin is not None
    hidden = ~kin.invalid & (torch.rand(kin.pt.shape, device=kin.pt.device) < 0.3)

    in_gev = guesser(inputs.stream, hidden, kin, 1)
    guesser.to_gev = 1.0e-3
    in_mev = guesser(inputs.stream, hidden, kin._replace(pt=1.0e3 * kin.pt, energy=1.0e3 * kin.energy), 1)
    assert torch.equal(in_gev, in_mev)


def test_the_loss_trains_the_encoder() -> None:
    """The loss of the guesses alone reaches the encoder, the pair features and all parts of the task."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    task = HiddenObjectsTask()
    model = _make_model([ClassificationTask(n_classes=3), task]).to(device)
    batch = move_data_to_device(_make_batch(([6] * 40, [1] * 40, [1] * 40)), device)
    task.loss(model(batch)["hidden_objects"], SourceBatchView(batch, {}, 0)).backward()

    # of the last layer only the states of hidden objects are read, and none of their pairs has a bias from its features
    last_layer = "pairwise_embedder.head_projs.1."
    for name, p in model.named_parameters():
        if name.startswith(("hidden_objects.", "main_encoder.", "pairwise_embedder.")):
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
            assert name.startswith(last_layer) or p.grad.any(), name


@pytest.mark.usefixtures("compiler_settings")
@pytest.mark.parametrize("is_compiled", [False, pytest.param(True, marks=requires_cuda)], ids=["eager", "compiled"])
def test_one_pass_over_all_sources_gives_what_each_gets_alone(
    monkeypatch: pytest.MonkeyPatch, is_compiled: bool
) -> None:
    """The batches of all sources, each with its filler, give the losses and gradients of a pass per source."""
    torch._dynamo.reset()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tasks = [[ClassificationTask(n_classes=3), HiddenObjectsTask()] for _ in range(2)]
    alone, joint = (_make_model(t).to(device) for t in tasks)
    joint.load_state_dict(alone.state_dict())
    for model in (alone, joint):  # in training, this norm takes its statistics from the batch
        model.pairwise_embedder.eval()

    views: list[SourceBatchView] = []
    for seed, lengths in enumerate([LENGTHS, ([2, 7], [0, 0], [0, 0]), ([1, 1, 2], [0, 1, 0], [1, 0, 2])]):
        batch = _make_batch(lengths, seed=seed)
        if not any(lengths[1]):  # a source without leptons does not have their modalities
            batch = ModelInputs({name: batch.modalities[name] for name in ("jets", "events")})
        y = torch.zeros(len(lengths[0]), dtype=torch.long, device=device)
        views.append(SourceBatchView(move_data_to_device(FillerCollate()(batch), device), {"y": y}, seed))

    # a training compiles the pass over all sources as one graph
    forward_sources = joint.forward_sources
    if is_compiled:
        forward_sources = torch.compile(joint.forward_sources, fullgraph=True, dynamic=True)

    _hide_every_third(monkeypatch)
    logits_alone = [alone(view.inputs) for view in views]
    logits_joint = forward_sources(views)
    for outputs in (logits_alone, logits_joint):
        torch.cat([value.square().flatten() for output in outputs for value in output.values()]).sum().backward()

    for got, want in zip(logits_joint, logits_alone, strict=True):
        assert got.keys() == want.keys() == {"classification", "hidden_objects"}
        for name in want:
            torch.testing.assert_close(got[name], want[name], atol=1e-4, rtol=1e-5)

    for (name, p), q in zip(alone.named_parameters(), joint.parameters(), strict=True):
        if p.grad is not None:
            torch.testing.assert_close(q.grad, p.grad, atol=1e-3, rtol=1e-3, msg=lambda m: f"{name}: {m}")  # noqa: B023 - called in this iteration


COMPILED = pytest.mark.parametrize(
    ("device", "mode"),
    [
        pytest.param("cuda", None, marks=requires_cuda),
        pytest.param("cuda", "reduce-overhead", marks=requires_cuda),
    ],
    ids=["triton-kernel", "cuda-graphs"],
)


@pytest.mark.usefixtures("compiler_settings")
@COMPILED
def test_a_compiled_model_gives_the_same(monkeypatch: pytest.MonkeyPatch, device: str, mode: str | None) -> None:
    """The compiled model on batches with filler gives the losses and gradients of the eager one without it."""
    torch._inductor.config.triton.cudagraph_or_error = True
    torch._dynamo.reset()
    tasks = [[ClassificationTask(n_classes=3), HiddenObjectsTask(bins=INPUT_FEATURES)] for _ in range(2)]
    exact, compiled = (_make_model(t).to(device) for t in tasks)
    compiled.load_state_dict(exact.state_dict())
    compile_backbone(compiled, {"fullgraph": True, "dynamic": True, "mode": mode}, recompile_limit=8)

    lengths = [
        LENGTHS,
        ([2, 5, 1, 0, 8], [0, 1, 2, 0, 1], [1, 0, 0, 0, 1]),  # an event without objects
        ([1, 2, 0, 4, 9], [0, 0, 1, 1, 0], [0, 0, 0, 1, 2]),
        ([4, 1, 1, 1, 9], [0, 0, 0, 0, 0], [1, 0, 0, 2, 1]),  # a modality without objects
        LENGTHS,
    ]
    add_filler = FillerCollate()
    batches = [move_data_to_device(_make_batch(lens, seed=i), device) for i, lens in enumerate(lengths)]
    filled = [add_filler(batch) for batch in batches]
    _hide_every_third(monkeypatch)

    for batch, batch_with_filler in zip(batches, filled, strict=True):
        logits: list[dict[str, torch.Tensor]] = []
        for model, inputs in ((exact, batch), (compiled, batch_with_filler)):
            model.zero_grad()
            result = model(inputs)
            torch.stack([value.float().square().sum() for value in result.values()]).sum().backward()
            logits.append(result)

        for name in ("classification", "hidden_objects"):
            torch.testing.assert_close(logits[1][name], logits[0][name], atol=1e-4, rtol=1e-4)
        for (name, p), q in zip(exact.named_parameters(), compiled.parameters(), strict=True):
            assert (p.grad is None) == (q.grad is None), name
            if p.grad is not None:
                torch.testing.assert_close(q.grad, p.grad, atol=2e-2, rtol=2e-3, msg=lambda m: f"{name}: {m}")  # noqa: B023 - called in this iteration


@pytest.mark.usefixtures("compiler_settings")
@COMPILED
def test_every_step_draws_new_objects(device: str, mode: str | None) -> None:
    """Also when CUDA graphs replay a recorded step."""
    torch._inductor.config.triton.cudagraph_or_error = True
    torch._dynamo.reset()
    model = _make_model([ClassificationTask(n_classes=3), HiddenObjectsTask(share=0.3)]).to(device)
    compile_backbone(model, {"fullgraph": True, "dynamic": True, "mode": mode}, recompile_limit=8)
    batch = move_data_to_device(FillerCollate()(_make_batch(([10] * 64, [0] * 64, [1] * 64))), device)

    draws: list[torch.Tensor] = []
    for _ in range(8):
        model.zero_grad()
        result = model(batch)
        draws.append(result["hidden_objects"][:, 1].detach().clone())
        result["hidden_objects"][:, 0].sum().backward()

    for i, draw in enumerate(draws):
        # 3.3 of 11 objects per event with five guesses, a muon has three
        assert 12.0 < draw.mean() < 20.0
        assert not any(torch.equal(draw, other) for other in draws[:i])


def test_place_vectors_are_shared_after_the_last(monkeypatch: pytest.MonkeyPatch) -> None:
    """An event can have more objects than there are vectors."""
    model = _make_model([ClassificationTask(n_classes=3), HiddenObjectsTask()])
    batch = _make_batch(([140, 2], [0, 1], [0, 0]))
    _hide_every_third(monkeypatch)

    calls = _encoder_calls(model)
    assert torch.isfinite(model(batch)["hidden_objects"]).all()
    tokens = calls[1][0].tokens
    assert torch.equal(tokens[1 + 130], tokens[1 + 133]) and not torch.equal(tokens[1 + 124], tokens[1 + 127])


def test_the_stream_of_the_first_pass_stays(monkeypatch: pytest.MonkeyPatch) -> None:
    """`hide` returns a new stream and new biases, the ones of the first pass are still needed for its gradients."""
    model = _make_model([ClassificationTask(n_classes=3), HiddenObjectsTask()])
    inputs = model._encoder_inputs([_make_batch(LENGTHS)])
    assert model.hidden_objects is not None and inputs.kin is not None and isinstance(inputs.bias, list)

    before = replace(inputs.stream, tokens=inputs.stream.tokens.clone())
    rows = [layer.rows.clone() for layer in inputs.bias]
    _hide_every_third(monkeypatch)
    types = model.token_conditioning.modality_table(inputs.stream.modality_ids)
    model.hidden_objects.hide(inputs.stream, inputs.bias, types, inputs.kin, 1)

    assert torch.equal(inputs.stream.tokens, before.tokens)
    assert all(torch.equal(layer.rows, own) for layer, own in zip(inputs.bias, rows, strict=True))
