from dataclasses import replace
from typing import Any, cast

import pytest
import torch
from seesawml.models.attention.pooling import FieldAttentionPool
from seesawml.models.dnn import DNN, DNNConfig
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.config import FieldSpec
from seesawml.models.embeddings.embedders import EventEmbedder, ParticleEmbedder
from seesawml.models.model_builder import compile_backbone
from seesawml.models.tasks.base import Task
from seesawml.models.tasks.classification import ClassificationTask
from seesawml.registry import BACKBONE_REGISTRY, ensure_backbones_registered
from seesawml.training.batch import ModalityInputs, ModelInputs
from torch import nn

DIM = 16
BATCH = 32


def _make_composer(nn_scalers: dict[str, nn.Module] | None = None) -> Composer:
    fields = [
        FieldSpec(name="x0", kind="continuous"),
        FieldSpec(name="x1", kind="continuous", transform="periodic"),
    ]
    return Composer(embedders={"events": EventEmbedder(fields, dim=DIM)}, dim=DIM, add_cls=False, nn_scalers=nn_scalers)


def _make_model(composer: Composer | None = None, **settings: Any) -> DNN:
    if composer is None:
        composer = _make_composer()

    tasks: list[Task] = [ClassificationTask(n_classes=3), ClassificationTask(n_classes=4, task_name="aux")]
    return DNN(tasks=tasks, model_config=DNNConfig(**settings), composer=composer)


def _make_batch(batch: int = BATCH) -> ModelInputs:
    return ModelInputs({"events": ModalityInputs({"x0": torch.randn(batch), "x1": torch.randn(batch)})})


class _Shift(nn.Module):
    """Stand-in for a fitted per-source scaler: shift `x0` by a constant."""

    def __init__(self, shift: float) -> None:
        super().__init__()
        self.shift = shift

    def forward(self, batch: ModelInputs) -> ModelInputs:
        columns = batch.modalities["events"].columns
        return ModelInputs({"events": ModalityInputs({**columns, "x0": columns["x0"] + self.shift})})


def test_dnn_is_registered() -> None:
    ensure_backbones_registered()
    assert BACKBONE_REGISTRY["DNN"] is DNN
    assert DNN.model_config_cls is DNNConfig


def test_config_from_yaml() -> None:
    assert DNNConfig.from_yaml({}, {}, None) == DNNConfig()

    backbone_cfg = {
        "depth": "2",
        "ff_block_variant": "SwiGLU",
        "ff_hidden_mult": 2,
        "dropout": 0.1,
        "norm_type": None,
        "residual": False,
        "standardize_continuous": True,
    }
    expected = DNNConfig(
        depth=2,
        ff_block_variant="SwiGLU",
        ff_hidden_mult=2.0,
        dropout=0.1,
        norm_type=None,
        residual=False,
        standardize_continuous=True,
    )
    assert DNNConfig.from_yaml(backbone_cfg, {}, None) == expected


@pytest.mark.parametrize("batch", [1, BATCH])
@pytest.mark.parametrize("ff_block_variant", ["GELU", "ReLU", "GeGLU", "SwiGLU"])
def test_forward_returns_one_logits_tensor_per_task(batch: int, ff_block_variant: str) -> None:
    model = _make_model(depth=2, ff_block_variant=ff_block_variant).eval()
    logits = model(_make_batch(batch))

    assert logits["classification"].shape == (batch, 3)
    assert logits["aux"].shape == (batch, 4)
    assert torch.isfinite(logits["classification"]).all()


def test_every_parameter_is_trained() -> None:
    """The field encoders, the body and the heads, and nothing else: no composer or token conditioning."""
    torch.manual_seed(0)
    model = _make_model(depth=2, dropout=0.1)
    assert not hasattr(model, "token_conditioning")

    owners = set()
    for key in model.state_dict():
        owners.add(key.split(".")[0])

    assert owners == {"embedder", "body", "heads"}

    logits = model(_make_batch())
    (logits["classification"].square().mean() + logits["aux"].square().mean()).backward()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, f"no gradient reached {name}"
        assert parameter.grad.abs().sum() > 0, f"gradient at {name} is all zero"


@pytest.mark.parametrize("residual", [True, False])
def test_residual_carries_the_embedding_past_a_dead_block(residual: bool) -> None:
    """A block with zero weights outputs zero, so only the skip connection keeps the embedding."""
    model = _make_model(depth=1, residual=residual).eval()
    with torch.no_grad():
        for parameter in model.body.parameters():
            parameter.zero_()

    seen = []
    model.heads["classification"].register_forward_pre_hook(lambda module, args: seen.append(args[0]))

    batch = _make_batch()
    model(batch)

    if residual:
        torch.testing.assert_close(seen[0], model.embedder.encode(batch.modalities["events"].columns))
    else:
        torch.testing.assert_close(seen[0], torch.zeros_like(seen[0]))


def test_the_field_attention_pool_combines_the_fields() -> None:
    """With a pool on the composer, attention combines the encoded fields, and the pool trains with the model."""
    fields = [FieldSpec(name="x0", kind="continuous"), FieldSpec(name="x1", kind="continuous", transform="periodic")]
    pool = FieldAttentionPool(dim=DIM, heads=2, dim_head=8, modality_names=["events"])
    embedders: dict[str, nn.Module] = {"events": EventEmbedder(fields, dim=DIM)}
    model = _make_model(Composer(embedders=embedders, dim=DIM, add_cls=False, field_attention_pool=pool), depth=2)
    assert model.field_pool is pool

    logits = model(_make_batch())
    assert logits["classification"].shape == (BATCH, 3)

    (logits["classification"].square().mean() + logits["aux"].square().mean()).backward()
    for name, parameter in pool.named_parameters():
        assert parameter.grad is not None, f"no gradient reached the pool at {name}"


def test_the_scaler_of_the_source_is_applied() -> None:
    composer = _make_composer(nn_scalers={"run2": _Shift(0.0), "run3": _Shift(100.0)})
    model = _make_model(composer).eval()

    batch = _make_batch()
    shifted = _Shift(100.0)(batch)

    run3 = model(replace(batch, source_name="run3"))["classification"]
    torch.testing.assert_close(run3, model(replace(shifted, source_name="run2"))["classification"])

    with pytest.raises(RuntimeError, match="set `source_name` in the batch"):
        model(batch)

    with pytest.raises(RuntimeError, match="No nn_scaler for source_name='run4'"):
        model(replace(batch, source_name="run4"))


def test_the_standardizer_puts_the_continuous_columns_on_one_scale() -> None:
    """Continuous columns reach the projection with zero mean and unit variance, whatever their units."""
    fields = [
        FieldSpec(name="pt", kind="continuous"),
        FieldSpec(name="njets", kind="categorical", transform="onehot", cardinalities_per_source={"src": 3}),
        FieldSpec(name="phi", kind="continuous", transform="periodic"),
    ]
    embedder = EventEmbedder(fields, dim=DIM, skip_embedder=True)
    model = _make_model(Composer(embedders={"events": embedder}, dim=DIM, add_cls=False), standardize_continuous=True)

    # a momentum in MeV next to an angle, as in a real ntuple
    events = {
        "pt": torch.randn(BATCH) * 1.0e4 + 5.0e4,
        "njets": torch.randint(0, 3, (BATCH,)),
        "phi": torch.rand(BATCH) * 6.0 - 3.0,
    }

    columns = model.embedder.encode_stacked(events, source_name="src")
    standardized = cast(nn.Sequential, model.embedder.cat_proj)[0](columns)

    # `pt` is column 0, the one-hot of `njets` fills columns 1 to 4, the sin and cos of `phi` are 5 and 6
    continuous = standardized[:, [0, 5, 6]]
    assert continuous.mean(dim=0).abs().max().item() == pytest.approx(0.0, abs=1e-5)
    torch.testing.assert_close(continuous.std(dim=0, unbiased=False), torch.ones(3), atol=1e-3, rtol=0.0)
    torch.testing.assert_close(standardized[:, 1:5], columns[:, 1:5])

    # so the model does not see the units: the same momentum in GeV gives the same logits
    in_mev = ModelInputs({"events": ModalityInputs(events)}, source_name="src")
    in_gev = ModelInputs({"events": ModalityInputs({**events, "pt": events["pt"] * 1.0e-3})}, source_name="src")
    logits = model(in_mev)["classification"]
    torch.testing.assert_close(model(in_gev)["classification"], logits)


@pytest.mark.usefixtures("compiler_settings")
def test_compile_keeps_the_options_of_the_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """A flat model reads no packed stream, so the settings of the packed models do not apply."""
    model = _make_model()

    # record the kwargs instead of compiling
    compile_kwargs: dict[str, Any] = {}
    monkeypatch.setattr(model, "compile", lambda **kwargs: compile_kwargs.update(kwargs))

    compile_backbone(model, {"fullgraph": True, "dynamic": False}, recompile_limit=8)

    assert compile_kwargs == {"fullgraph": True, "dynamic": False}
    assert torch._dynamo.config.optimize_ddp is True


def test_a_setup_the_dnn_cannot_read_is_refused() -> None:
    task = ClassificationTask(n_classes=3)
    fields = [FieldSpec(name="x0", kind="continuous")]

    with pytest.raises(ValueError, match="Declare an `embedders:` block"):
        DNN(tasks=task, model_config=DNNConfig(), composer=None)

    two = Composer(
        embedders={"events": EventEmbedder(fields, dim=DIM), "met": EventEmbedder(fields, dim=DIM)},
        dim=DIM,
        add_cls=False,
    )
    with pytest.raises(ValueError, match=r"declares \['events', 'met'\]"):
        DNN(tasks=task, model_config=DNNConfig(), composer=two)

    jagged = Composer(embedders={"jets": ParticleEmbedder(fields, dim=DIM)}, dim=DIM, add_cls=False)
    with pytest.raises(ValueError, match="DNN reads flat fields only"):
        DNN(tasks=task, model_config=DNNConfig(), composer=jagged)

    tokens = Composer(embedders={"events": EventEmbedder(fields, dim=DIM, n_tokens=4)}, dim=DIM, add_cls=False)
    with pytest.raises(ValueError, match="n_tokens is 4"):
        DNN(tasks=task, model_config=DNNConfig(), composer=tokens)

    with pytest.raises(ValueError, match="Depth must be a positive integer"):
        DNN(tasks=task, model_config=DNNConfig(depth=0), composer=_make_composer())

    with pytest.raises(ValueError, match="skip_embedder: true"):
        DNN(tasks=task, model_config=DNNConfig(standardize_continuous=True), composer=_make_composer())
