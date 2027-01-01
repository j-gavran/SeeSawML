"""Tests of ART: its tokens, the pair bias of its objects, filler, one pass over all sources and the compiled model.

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
from seesawml.models.autoregressive.backbone import ART, ARTConfig
from seesawml.models.components.moe import MoEConfig
from seesawml.models.components.stream_fuser import ClassAttentionConfig, StreamFuser
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.embedders import SourceConditioningConfig
from seesawml.models.model_builder import compile_backbone
from seesawml.models.tasks.base import TasksBuilder
from seesawml.training.batch import SourceBatchView

from tests.filler import FillerCollate, batch_sizes
from tests.generation.conftest import tokens_config, toy_batch, toy_codebook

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
    pre_backbone_groups: tuple[str, ...] = (),
    moe_config: MoEConfig | None = None,
) -> ART:
    """Return a small model of two sources, with random weights also where a model starts at zero."""
    torch.manual_seed(0)
    block = AttentionBlockConfig(
        embedding_dim=DIM, heads=HEADS, dim_head=DIM_HEAD, attn_dropout=0.0, ff_dropout=0.0, qk_norm_type="RMSNorm"
    )
    attn_config = AttentionEncoderConfig(block=block, depth=DEPTH)
    cfg = {
        "tokens": tokens_config(),
        "codebook": toy_codebook().to_dict(),
        "n_processes": len(CLASSES),
        "object_blocks": 2,
        "particle_attention": _particle_attention(),
        **(backbone or {}),
    }
    stream_fuser = None
    if pooling == "class":
        stream_fuser = StreamFuser(
            dim=DIM,
            pre_backbone_groups=list(pre_backbone_groups),
            class_attn_groups=["cls"],
            class_attention=ClassAttentionConfig(heads=HEADS, dim_head=DIM_HEAD, attn_dropout=0.0, ff_dropout=0.0),
        )

    model = ART(
        attn_config=attn_config,
        tasks=TasksBuilder(tasks or [{"name": "classification", "classes": CLASSES}]).build(backbone="ART"),
        model_config=ARTConfig.from_yaml(OmegaConf.create(cfg), {}, attn_config),
        composer=composer,
        stream_fuser=stream_fuser,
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


def _step(model: ART, batch: Any) -> dict[str, torch.Tensor]:
    """Return the outputs of a batch, and write the gradients of the sum of their squares."""
    model.zero_grad()
    outputs = model(batch)
    torch.stack([value.float().square().sum() for value in outputs.values()]).sum().backward()
    return outputs


def _assert_same_gradients(model: ART, other: ART) -> None:
    for (name, p), q in zip(model.named_parameters(), other.named_parameters(), strict=True):
        assert (p.grad is None) == (q[1].grad is None), name
        if p.grad is not None:
            torch.testing.assert_close(q[1].grad, p.grad, atol=5e-5, rtol=1e-4, msg=lambda m: f"{name}: {m}")  # noqa: B023 - called in this iteration


def test_the_stream_holds_the_slots_of_every_event() -> None:
    model = _model().eval()
    stream, numbers = model.composer([toy_batch()])
    assert stream.cu_seqlens.tolist() == [0, 7, 15, 20]  # process, number of jets, leptons, jets and missing momentum
    assert stream.tokens.shape == (20, DIM)
    assert stream.max_seqlen == 8
    assert numbers[:2].tolist() == [-1, -1] and numbers[6].item() == -1
    assert sorted(numbers[2:6].tolist()) == [0, 1, 2, 3]
    assert stream.side is not None and stream.side.tokens.shape == (3, 1, DIM)


def test_every_object_gets_the_pair_bias_of_its_particle() -> None:
    model = _model().eval()
    batch = toy_batch()
    inputs = model._encoder_inputs([batch])
    assert inputs.kin is not None and isinstance(inputs.bias, list)
    assert len(inputs.bias) == DEPTH

    table = model.composer.tokenizer.encode([batch])
    events, slots = table.present.nonzero(as_tuple=True)
    numbers = inputs.bias[0].slots
    is_object = numbers >= 0
    assert is_object.sum().item() == 6 + 5
    pt = table.values[events, slots, 1]  # the second feature of leptons and jets
    torch.testing.assert_close(inputs.kin.pt[events[is_object], numbers[is_object]].float(), pt[is_object])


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


def test_the_model_sees_the_exact_values() -> None:
    """Two values in one bin have the same token, and different outputs."""
    model = _model(backbone={"particle_attention": None}).eval()
    batch = toy_batch()
    batch.modalities["jet"].columns["jet_phi"] += 1e-3
    tokenizer = model.composer.tokenizer
    assert torch.equal(tokenizer.encode([batch]).tokens, tokenizer.encode([toy_batch()]).tokens)
    with torch.no_grad():
        outputs, expected = model(batch)["classification"], model(toy_batch())["classification"]
    assert (outputs[:2] != expected[:2]).any(dim=1).all()
    assert torch.equal(outputs[2], expected[2])  # no jets


def test_a_value_that_is_not_finite_gives_a_finite_output() -> None:
    model = _model()
    batch = toy_batch()
    batch.modalities["jet"].columns["jet_pt"][0] = float("nan")
    batch.modalities["mu"].columns["mu_eta"][1] = float("inf")
    outputs = _step(model, batch)["classification"]
    assert outputs.isfinite().all()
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


def test_the_experts_know_the_kinds_of_tokens() -> None:
    """A layer with an expert per modality has one for each kind of token of ART."""
    model = _model(moe_config=MoEConfig(layers=[1]))
    assert model.composer.modality_registry == {"process": 0, "n_jet": 1, "lep": 2, "jet": 3, "met": 4}
    assert _step(model, toy_batch())["classification"].isfinite().all()


def test_the_object_blocks_start_small() -> None:
    """The first step is close to the one of a model without them, and their biases start at zero."""
    model = _model()
    assert len(model.composer.object_net) == 2
    x = torch.randn(64, DIM)
    for block in model.composer.object_net:
        assert block(x).norm() < 0.1 * x.norm()
        for name, parameter in block.named_parameters():
            assert not name.endswith("bias") or not parameter.any()


def test_errors() -> None:
    with pytest.raises(ValueError, match="`embedders` and `composer` must be null"):
        _model(composer=Composer({"jet": torch.nn.Identity()}, DIM))
    with pytest.raises(ValueError, match="pre_backbone_groups` must be empty"):
        _model(pre_backbone_groups=("met",))
    with pytest.raises(ValueError, match="hidden_objects"):
        _model(tasks=[{"name": "classification", "classes": CLASSES}, {"kind": "hidden_objects", "share": 0.5}])
    with pytest.raises(ValueError, match=r"backbone\.codebook"):
        _model(backbone={"codebook": None})

    batch = toy_batch(source_name="c")
    with pytest.raises(KeyError, match="c"):
        _model()(batch)
