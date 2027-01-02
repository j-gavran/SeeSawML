"""Tests of TokenizedParticleTransformer: the whole model, filler, one pass over all sources and the compiled model.

The tests on the CPU use the `math` kernel, those that need CUDA the `triton` kernel.
"""

from collections.abc import Mapping
from typing import Any

import pytest
import torch
from lightning.fabric.utilities import move_data_to_device
from omegaconf import OmegaConf
from seesawml.models.attention.config import AttentionBlockConfig, AttentionEncoderConfig
from seesawml.models.attention.pooling import PoolingConfig
from seesawml.models.components.moe import MoEConfig
from seesawml.models.components.stream_fuser import ClassAttentionConfig, StreamFuser
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.embedders import SourceConditioningConfig
from seesawml.models.model_builder import compile_backbone
from seesawml.models.tasks.base import TasksBuilder
from seesawml.models.tokenized.codebook import CodebookFit
from seesawml.models.tokenized.features import TokenSpec
from seesawml.models.tokenized.tokenized_particle_transformer import (
    TokenizedParticleTransformer,
    TokenizedParticleTransformerConfig,
)
from seesawml.training.batch import SourceBatchView

from tests.filler import FillerCollate, batch_sizes
from tests.models.test_hidden_objects import _hide_every_third
from tests.tokenized.conftest import jet_tokens_config, tokens_config, toy_batch, toy_codebook, toy_jets

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the varlen Triton kernel requires CUDA")

DIM, HEADS, DIM_HEAD, DEPTH = 32, 2, 16, 2
CLASSES = ["ttH", "ttbb", "ttcc", "ttlight"]
LEPTONS = ("el", "mu")


def _particle_attention() -> dict[str, Any]:
    """Return the `particle_attention` block: pairs of all objects, and the missing momentum."""
    modalities: list[dict[str, Any]] = []
    for name in ("jet", *LEPTONS):
        modality: dict[str, Any] = {"modality": name, "pt": f"{name}_pt", "eta": f"{name}_eta", "phi": f"{name}_phi"}
        modality["quantities"] = ["delta_r", "kt", "z", "m2", "m_t"]
        modality["met"] = {"event_modality": "met", "pt": "met", "phi": "metphi", "quantities": ["cos_dphi", "ln_m_t"]}
        if name == "jet":
            modality["energy"] = "jet_e"
            modality["ftag"] = {"flavor": "jet_ftag_quantile", "ftag_num_bins": 8, "quantities": ["ftag_min"]}
        else:
            modality["rest_mass"] = "default"

        modalities.append(modality)

    return {
        "kinematics_dtype": "float64",  # a compiled graph rounds the pair masses differently in float32
        "momentum_unit": "GeV",
        "pairwise_embedder": {"embedding_dim": 16, "depth": 1, "per_layer_bias": True},
        "modalities": modalities,
    }


def _model(
    tasks: list[Mapping[str, Any]] | None = None,
    backbone: Mapping[str, Any] | None = None,
    pooling: str = "class",
    composer: Composer | None = None,
    pre_backbone_groups: tuple[str, ...] = ("met",),
    moe_config: MoEConfig | None = None,
) -> TokenizedParticleTransformer:
    """Return a small model of two sources, with random weights also where a model starts at zero."""
    torch.manual_seed(0)
    block = AttentionBlockConfig(
        embedding_dim=DIM, heads=HEADS, dim_head=DIM_HEAD, attn_dropout=0.0, ff_dropout=0.0, qk_norm_type="RMSNorm"
    )
    attn_config = AttentionEncoderConfig(block=block, depth=DEPTH)
    cfg = {
        "tokens": tokens_config(),
        "codebook": toy_codebook().to_dict(),
        "object_blocks": 2,
        "particle_attention": _particle_attention(),
        **(backbone or {}),
    }
    class_attention = None
    if pooling == "class":
        class_attention = ClassAttentionConfig(heads=HEADS, dim_head=DIM_HEAD, attn_dropout=0.0, ff_dropout=0.0)

    model = TokenizedParticleTransformer(
        attn_config=attn_config,
        tasks=TasksBuilder(tasks or [{"name": "classification", "classes": CLASSES}]).build(
            backbone="TokenizedParticleTransformer"
        ),
        model_config=TokenizedParticleTransformerConfig.from_yaml(OmegaConf.create(cfg), {}, attn_config),
        composer=composer,
        stream_fuser=StreamFuser(
            dim=DIM,
            pre_backbone_groups=list(pre_backbone_groups),
            class_attn_groups=["cls"] if pooling == "class" else None,
            class_attention=class_attention,
        ),
        source_conditioning_config=SourceConditioningConfig(
            n_sources=2, mode="additive", source_names=("a", "b"), source_ids=(0, 1)
        ),
        moe_config=moe_config,
        pooling_config=PoolingConfig(kind=pooling),
    )
    torch.nn.init.normal_(model.composer.values.proj_out.weight, std=0.2)
    assert model.token_conditioning.source_table is not None
    torch.nn.init.normal_(model.token_conditioning.source_table.weight)
    return model


def _step(model: TokenizedParticleTransformer, batch: Any) -> dict[str, torch.Tensor]:
    """Return the outputs of a batch, and write the gradients of the sum of their squares."""
    model.zero_grad()
    outputs = model(batch)
    torch.stack([value.float().square().sum() for value in outputs.values()]).sum().backward()
    return outputs


def _assert_same_gradients(model: TokenizedParticleTransformer, other: TokenizedParticleTransformer) -> None:
    for (name, p), q in zip(model.named_parameters(), other.named_parameters(), strict=True):
        assert (p.grad is None) == (q[1].grad is None), name
        if p.grad is not None:
            torch.testing.assert_close(q[1].grad, p.grad, atol=5e-5, rtol=1e-4, msg=lambda m: f"{name}: {m}")  # noqa: B023 - called in this iteration


def test_the_encoder_reads_the_missing_momentum_and_the_objects() -> None:
    model = _model().eval()
    inputs = model._encoder_inputs([toy_batch()])
    assert inputs.stream.cu_seqlens.diff().tolist() == [1 + 2 + 2, 1 + 2 + 3, 1 + 2]  # missing momentum, leptons, jets

    met = model.composer.modality_registry["met"]
    assert (inputs.stream.modality_ids == met).nonzero().flatten().tolist() == [0, 5, 11]

    assert isinstance(inputs.bias, list) and len(inputs.bias) == DEPTH
    assert inputs.bias[0].slots.tolist() == [-1, 0, 1, 2, 3, -1, 0, 1, 2, 3, 4, -1, 0, 1]


@pytest.mark.parametrize("pooling", ["class", "cross"])
def test_an_event_alone_gives_its_output_in_the_batch(pooling: str) -> None:
    model = _model(pooling=pooling).eval()
    with torch.no_grad():
        outputs = model(toy_batch())["classification"]
        for event in range(3):
            alone = model(toy_batch([event]))["classification"]
            torch.testing.assert_close(alone[0], outputs[event], atol=1e-5, rtol=1e-5)


def test_the_order_of_the_objects_in_the_batch_does_not_matter() -> None:
    model = _model().eval()
    batch = toy_batch()
    for name, column in batch.modalities["jet"].columns.items():
        batch.modalities["jet"].columns[name] = column[[1, 0, 4, 2, 3]]

    with torch.no_grad():
        outputs, expected = model(batch)["classification"], model(toy_batch())["classification"]
    torch.testing.assert_close(outputs, expected, atol=1e-5, rtol=1e-5)


def test_a_value_that_is_not_finite_gives_a_finite_output() -> None:
    model = _model()
    batch = toy_batch()
    batch.modalities["jet"].columns["jet_pt"][0] = float("nan")
    batch.modalities["mu"].columns["mu_eta"][1] = float("inf")
    batch.modalities["met"].columns["met"][2] = float("nan")
    outputs = _step(model, batch)["classification"]
    assert outputs.isfinite().all()
    for name, parameter in model.named_parameters():
        assert parameter.grad is None or parameter.grad.isfinite().all(), name


def test_the_second_pass_does_not_see_the_hidden_objects(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the `hidden_objects` task, the encoder reads the same tokens whatever the hidden objects are."""
    model = _model(tasks=[{"name": "classification", "classes": CLASSES}, {"name": "hidden_objects"}])
    tokens: list[torch.Tensor] = []
    model.main_encoder.register_forward_pre_hook(lambda _, args: tokens.append(args[0].tokens))

    # other values for the objects that are hidden: the second of every event, and the last jet
    other = toy_batch()
    for name, row in (("mu", 0), ("mu", 2), ("el", 2), ("jet", 4)):
        for column in other.modalities[name].columns.values():
            column[row] += 1

    _hide_every_third(monkeypatch)
    guesses = model(toy_batch())["hidden_objects"]
    model(other)

    first, second, other_first, other_second = tokens
    assert not torch.equal(first, other_first)
    assert torch.equal(second, other_second)

    # pt, eta and phi of a lepton, and also the flavor tag and the mass of a jet
    assert guesses[:, 1].tolist() == [3, 3 + 5, 3]

    guesses[:, 0].sum().backward()
    gradient = model.composer.get_parameter("features.jet_pt.table.weight").grad
    assert gradient is not None and gradient.abs().sum() > 0


def _jet_model(tasks: list[Mapping[str, Any]] | None = None) -> TokenizedParticleTransformer:
    """Return a small model of jets, whose codebook is fitted on `toy_jets`."""
    fit = CodebookFit(TokenSpec.from_config(jet_tokens_config()))
    fit.update(toy_jets([1, 40, 128, 150]))
    fit.update(toy_jets([60, 3], lean=True))

    fields = {name: f"part_{name}" for name in ("pt", "eta", "phi", "energy")}
    particle_attention = {
        "kinematics_dtype": "float64",
        "momentum_unit": "GeV",
        "pairwise_embedder": {"embedding_dim": 16, "depth": 1},
        "modalities": [{"modality": "part", **fields, "quantities": ["delta_r", "kt", "z", "m2"]}],
    }
    backbone = {
        "tokens": jet_tokens_config(),
        "codebook": fit.codebook().to_dict(),
        "particle_attention": particle_attention,
    }
    return _model(tasks=tasks, backbone=backbone, pre_backbone_groups=("events",))


def test_hidden_particles_also_give_the_fields_of_their_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    """A source without the charge guesses the rest: pt, eta, phi and mass."""
    bins = {"n_bins": 3, "start": -1.5, "stop": 1.5}
    classification = {"name": "classification", "classes": CLASSES}
    model = _jet_model([classification, {"name": "hidden_objects", "bins": {"part_charge": bins}}])

    _hide_every_third(monkeypatch)
    for lean, n_features in ((False, 5), (True, 4)):
        guesses = model(toy_jets([4, 7], lean=lean))["hidden_objects"]
        assert guesses[:, 1].tolist() == [n_features, 2 * n_features]

    # a field of the files that is in no token
    with pytest.raises(ValueError, match=r"\['part_energy'\] are no input features"):
        _jet_model([classification, {"name": "hidden_objects", "bins": {"part_energy": bins}}])


@pytest.mark.parametrize("bare", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
def test_jets_give_the_same_output_next_to_a_source_that_lacks_fields(device: str, bare: bool) -> None:
    """A `bare` source has no features of the jet at all, and so no token for them."""
    model = _jet_model().to(device).eval()
    lean = toy_jets([60, 3], lean=True, source_name="b")
    if bare:
        del lean.modalities["events"]

    views: list[SourceBatchView] = []
    for i, batch in enumerate([toy_jets([1, 40, 128, 150]), lean]):
        y = torch.zeros([4, 2][i], dtype=torch.long, device=device)
        views.append(SourceBatchView(move_data_to_device(FillerCollate()(batch), device), {"y": y}, i))

    joint = model.forward_sources(views)
    for view, result in zip(views, joint, strict=True):
        alone = model(view.inputs)["classification"]
        torch.testing.assert_close(result["classification"], alone, atol=1e-5, rtol=1e-5)

    torch.cat([result["classification"] for result in joint]).square().sum().backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is None or parameter.grad.isfinite().all(), name


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
def test_one_pass_over_all_sources_gives_what_each_gets_alone(device: str) -> None:
    """The second source has no leptons. Every source has filler, and its own vector on its tokens."""
    alone, joint = (_model().to(device).eval() for _ in range(2))
    views: list[SourceBatchView] = []
    for i, batch in enumerate([toy_batch(), toy_batch([1, 0], without=LEPTONS, source_name="b"), toy_batch([2])]):
        y = torch.zeros(batch.modalities["met"].columns["met"].shape[0], dtype=torch.long, device=device)
        views.append(SourceBatchView(move_data_to_device(FillerCollate()(batch), device), {"y": y}, i))

    expected, outputs = [alone(view.inputs) for view in views], joint.forward_sources(views)
    for results in (expected, outputs):
        torch.cat([value.square().flatten() for result in results for value in result.values()]).sum().backward()

    for got, want in zip(outputs, expected, strict=True):
        torch.testing.assert_close(got["classification"], want["classification"], atol=1e-5, rtol=1e-5)
    _assert_same_gradients(alone, joint)


@pytest.mark.usefixtures("compiler_settings")
@pytest.mark.parametrize(
    ("device", "mode"),
    [
        ("cpu", None),
        pytest.param("cuda", None, marks=requires_cuda),
        pytest.param("cuda", "reduce-overhead", marks=requires_cuda),
    ],
    ids=["math-kernel", "triton-kernel", "cuda-graphs"],
)
def test_filler_changes_no_step(device: str, mode: str | None) -> None:
    """Batches with filler give the outputs, gradients and running statistics of those without, also compiled."""
    torch._inductor.config.triton.cudagraph_or_error = True
    torch._dynamo.reset()
    exact, filled = (_model().to(device).train() for _ in range(2))
    if mode is not None:
        compile_backbone(filled, {"fullgraph": True, "dynamic": True, "mode": mode}, recompile_limit=8)

    add_filler = FillerCollate()
    sizes: list[dict[str, int]] = []
    for events in ([1, 1, 0], [0, 1, 2], [2, 1, 0], [2, 2, 1], [1, 0, 1]):
        batch = move_data_to_device(toy_batch(events), device)
        with_filler = add_filler(batch)
        expected, outputs = _step(exact, batch), _step(filled, with_filler)
        torch.testing.assert_close(outputs["classification"], expected["classification"], atol=1e-5, rtol=1e-5)
        _assert_same_gradients(exact, filled)
        for statistics, statistics_filled in zip(exact.buffers(), filled.buffers(), strict=True):
            torch.testing.assert_close(statistics_filled, statistics)

        sizes.append(batch_sizes(with_filler))

    assert all(size == sizes[0] for size in sizes)  # one recording of the graph for all batches


@requires_cuda
def test_the_gpu_gives_the_outputs_of_the_cpu() -> None:
    model = _model().eval()
    with torch.no_grad():
        on_cpu = model(toy_batch())["classification"]
        on_gpu = model.cuda()(move_data_to_device(toy_batch(), "cuda"))["classification"]
    torch.testing.assert_close(on_gpu.cpu(), on_cpu, atol=2e-4, rtol=2e-4)


def test_the_experts_know_the_modalities() -> None:
    """A layer with an expert per modality has one for each of them."""
    model = _model(moe_config=MoEConfig(layers=[1]))
    assert model.composer.modality_registry == {"el": 0, "mu": 1, "jet": 2, "met": 3}
    assert _step(model, toy_batch())["classification"].isfinite().all()


def test_errors() -> None:
    with pytest.raises(ValueError, match="`embedders` and `composer` must be null"):
        _model(composer=Composer({"jet": torch.nn.Identity()}, DIM))
    with pytest.raises(ValueError, match=r"would not read \['met'\]"):
        _model(pre_backbone_groups=())
    with pytest.raises(ValueError, match=r"backbone\.codebook"):
        _model(backbone={"codebook": None})

    batch = toy_batch(source_name="c")
    with pytest.raises(KeyError, match="c"):
        _model()(batch)
