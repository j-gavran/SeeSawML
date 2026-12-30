"""Tests for :mod:`seesawml.models.embeddings.embedders`.

Covers everything *except* `TokenConditioning` (already covered by
`test_token_conditioning.py`):

  * inline linear field encoder - single `nn.Linear` for continuous-fallback / periodic transforms
  * `FieldEmbedder` - per-transform routing, NaN and inf handling, the ways to
      combine the encoded fields (`fuse`)
  * `EventEmbedder` - single-token and multi-token modes, side-stream contract
  * `ParticleEmbedder` - one token per packed object
  * `build_embedder` dispatcher
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as functional
from seesawml.models.components.norms import RMSNorm
from seesawml.models.embeddings.config import EncoderKind, FieldSpec
from seesawml.models.embeddings.embedders import (
    EMBEDDER_KINDS,
    AutoGate,
    EventEmbedder,
    FieldConcat,
    FieldEmbedder,
    GatedSum,
    ParticleEmbedder,
    build_embedder,
)
from seesawml.models.embeddings.fourier import AngleEncodingLayer, FourierEncodingLayer

# -----------------------------------------------------------------------------
# Inline linear field encoder (continuous-fallback / legacy periodic path)
# -----------------------------------------------------------------------------


def test_linear_field_encoder_is_single_linear() -> None:
    """The continuous-fallback field encoder is a single `nn.Linear(in_dim, dim)`."""
    fe = FieldEmbedder(fields=[_continuous_field("x")], dim=8)
    enc = fe.encoders["x"]
    assert isinstance(enc, nn.Linear)
    assert enc.in_features == 1  # scalar field
    assert enc.out_features == 8


def test_linear_field_encoder_output_shape() -> None:
    fe = FieldEmbedder(fields=[_continuous_field("x")], dim=8)
    out = fe.encode({"x": torch.randn(5)})
    assert out.shape == (5, 8)


def test_linear_field_encoder_grad_flow() -> None:
    fe = FieldEmbedder(fields=[_continuous_field("x")], dim=4)
    fe.encode({"x": torch.randn(3)}).sum().backward()
    enc = fe.encoders["x"]
    assert isinstance(enc, nn.Linear)
    assert enc.weight.grad is not None
    assert enc.weight.grad.abs().sum() > 0


# -----------------------------------------------------------------------------
# FieldEmbedder - construction / validation
# -----------------------------------------------------------------------------


def test_field_embedder_requires_fields() -> None:
    with pytest.raises(ValueError, match="at least one field"):
        FieldEmbedder(fields=[], dim=4)


def test_field_embedder_categorical_requires_cardinalities() -> None:
    with pytest.raises(ValueError, match="cardinalities_per_source"):
        FieldEmbedder(fields=[FieldSpec(name="c", kind="categorical")], dim=4)


# -----------------------------------------------------------------------------
# FieldEmbedder - encode dispatch and shape
# -----------------------------------------------------------------------------


def _continuous_field(name: str, transform: str = "none", encoder: EncoderKind = "linear") -> FieldSpec:
    return FieldSpec(name=name, kind="continuous", transform=transform, encoder=encoder)  # type: ignore[arg-type]


def test_encode_object_shape() -> None:
    """Objects are `[T]` - output should be `[T, D]`."""
    fields = [_continuous_field("pt"), _continuous_field("eta")]
    fe = FieldEmbedder(fields=fields, dim=8)

    T = 7
    batch = {"pt": torch.randn(T), "eta": torch.randn(T)}
    out = fe.encode(batch)
    assert out.shape == (T, 8)


def test_encode_event_scalar_1d_shape() -> None:
    """Event scalars are `[B]` - output should be `[B, D]`."""
    fields = [_continuous_field("njets")]
    fe = FieldEmbedder(fields=fields, dim=8)
    B = 4
    out = fe.encode({"njets": torch.randn(B)})
    assert out.shape == (B, 8)


@pytest.mark.parametrize(("transform", "encoder"), [("learnable_piecewise", "linear"), ("none", "fourier")])
def test_encode_learned_encoders(transform: str, encoder: EncoderKind) -> None:
    """The learned encoders that need no fitted tables take the field with and without a source name."""
    fe = FieldEmbedder(fields=[_continuous_field("x", transform, encoder)], dim=8)
    x = torch.tensor([0.2, 0.7, float("nan"), float("inf")])

    out = fe.encode({"x": x}, source_name="ttH")
    assert out.shape == (4, 8)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(fe.encode({"x": x}), out)


def test_encode_skips_missing_fields() -> None:
    """If a configured field isn't in the batch, the encoder silently drops it
    and sums only the present ones."""
    fields = [_continuous_field("pt"), _continuous_field("eta")]
    fe = FieldEmbedder(fields=fields, dim=4)
    out = fe.encode({"pt": torch.randn(3)})
    assert out.shape == (3, 4)


def test_encode_raises_when_no_fields_present() -> None:
    fields = [_continuous_field("pt")]
    fe = FieldEmbedder(fields=fields, dim=4)
    with pytest.raises(RuntimeError, match="None of the configured fields"):
        fe.encode({"eta": torch.randn(3)})  # only an unconfigured field


def test_encode_promotes_int_continuous_to_float() -> None:
    """If a continuous field arrives as int (e.g. raw njets), the encoder must
    cast it - the linear field encoder rejects long tensors."""
    fe = FieldEmbedder(fields=[_continuous_field("njets")], dim=4)
    out = fe.encode({"njets": torch.tensor([1, 3, 5])})
    assert out.shape == (3, 4)


# -----------------------------------------------------------------------------
# FieldEmbedder - transform paths in _apply_transform
# -----------------------------------------------------------------------------


def test_apply_transform_none() -> None:
    fe = FieldEmbedder(fields=[_continuous_field("x")], dim=4)
    f = fe.fields[0]
    out = fe._apply_transform(torch.tensor([1.0, 2.0]), f)
    expected = torch.tensor([[1.0], [2.0]])
    torch.testing.assert_close(out, expected)


def test_apply_transform_log() -> None:
    """`log` clamps below 1e-6 so log(0)/log(neg) don't produce -inf."""
    fe = FieldEmbedder(fields=[_continuous_field("x", transform="log")], dim=4)
    f = fe.fields[0]
    out = fe._apply_transform(torch.tensor([1.0, math.e, 0.0, -1.0]), f)
    expected = torch.tensor([[0.0], [1.0], [math.log(1e-6)], [math.log(1e-6)]])
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=0.0)


def test_apply_transform_log1p() -> None:
    """`log1p` clamps below 0 to guard against fp-noise negatives."""
    fe = FieldEmbedder(fields=[_continuous_field("x", transform="log1p")], dim=4)
    f = fe.fields[0]
    out = fe._apply_transform(torch.tensor([0.0, math.e - 1.0, -1e-9]), f)
    expected = torch.tensor([[0.0], [1.0], [0.0]])
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=0.0)


def test_apply_transform_tanh() -> None:
    """`tanh` squashes to (-1, 1); odd-symmetric, saturating in the tails."""
    fe = FieldEmbedder(fields=[_continuous_field("x", transform="tanh")], dim=4)
    f = fe.fields[0]
    out = fe._apply_transform(torch.tensor([0.0, 1.0, -1.0, 10.0, -10.0]), f)
    expected = torch.tensor(
        [
            [0.0],
            [math.tanh(1.0)],
            [math.tanh(-1.0)],
            [math.tanh(10.0)],
            [math.tanh(-10.0)],
        ]
    )
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=0.0)


def test_apply_transform_periodic_concats_sin_cos() -> None:
    fe = FieldEmbedder(fields=[_continuous_field("phi", transform="periodic")], dim=4)
    f = fe.fields[0]
    out = fe._apply_transform(torch.tensor([0.0]), f)
    # [sin(0), cos(0)] = [0, 1]
    expected = torch.tensor([[0.0, 1.0]])
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=0.0)


def test_apply_transform_zeros_nonfinite() -> None:
    """NaN/+-inf inputs are zeroed AFTER the transform - sentinel-style."""
    fe = FieldEmbedder(fields=[_continuous_field("x", transform="log1p")], dim=4)
    f = fe.fields[0]
    out = fe._apply_transform(torch.tensor([1.0, float("nan"), float("inf"), -float("inf")]), f)
    # finite: log1p(1)=ln(2); non-finite: 0
    expected = torch.tensor([[math.log(2.0)], [0.0], [0.0], [0.0]])
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=0.0)


def test_apply_transform_unknown_raises() -> None:
    """A field with a transform not handled by `_apply_transform` (and outside
    the piecewise / periodic / nn_scaler routes) is a config bug."""
    # FieldSpec rejects unknown transforms upstream so we forge one
    f = FieldSpec(name="x", kind="continuous", transform="none")
    fe = FieldEmbedder(fields=[f], dim=4)
    object.__setattr__(f, "transform", "bogus")
    with pytest.raises(ValueError, match="Unknown transform"):
        fe._apply_transform(torch.tensor([1.0]), f)


# -----------------------------------------------------------------------------
# EventEmbedder
# -----------------------------------------------------------------------------


def test_event_embedder_requires_positive_n_tokens() -> None:
    with pytest.raises(ValueError, match="n_tokens"):
        EventEmbedder(fields=[_continuous_field("njets")], dim=4, n_tokens=0)


def test_event_embedder_single_token_shape() -> None:
    emb = EventEmbedder(fields=[_continuous_field("njets")], dim=8)
    out = emb({"njets": torch.tensor([3.0, 5.0])})
    assert out.shape == (2, 1, 8)


def test_event_embedder_multi_token_expand() -> None:
    """n_tokens > 1 -> Linear(dim, dim * n_tokens) reshaped to (B, n_tokens, dim)."""
    emb = EventEmbedder(fields=[_continuous_field("njets")], dim=8, n_tokens=3)
    out = emb({"njets": torch.tensor([1.0, 2.0, 3.0, 4.0])})
    assert out.shape == (4, 3, 8)


def test_only_event_tokens_go_to_the_side() -> None:
    assert EventEmbedder.is_side_tokens is True
    assert ParticleEmbedder.is_side_tokens is False


# -----------------------------------------------------------------------------
# ParticleEmbedder
# -----------------------------------------------------------------------------


def _particle_fields() -> list[FieldSpec]:
    return [
        _continuous_field("pt"),
        _continuous_field("eta"),
        _continuous_field("phi"),
        _continuous_field("mass"),
    ]


def _particle_batch(n_objects: int) -> dict[str, torch.Tensor]:
    return {
        "pt": torch.rand(n_objects) * 10,
        "eta": torch.randn(n_objects),
        "phi": torch.rand(n_objects) * 6 - 3,
        "mass": torch.rand(n_objects),
    }


@pytest.mark.parametrize("n_objects", [6, 0])
def test_particle_embedder_gives_one_token_per_object(n_objects: int) -> None:
    emb = ParticleEmbedder(fields=_particle_fields(), dim=8)
    out = emb(_particle_batch(n_objects))
    assert out.shape == (n_objects, 8)
    assert torch.isfinite(out).all()


def test_particle_embedder_embeds_each_object_alone() -> None:
    """A token does not depend on the other objects of the batch."""
    emb = ParticleEmbedder(fields=_particle_fields(), dim=8).eval()
    batch = _particle_batch(6)
    out = emb(batch)
    for i in range(6):
        alone = emb({name: x[i : i + 1] for name, x in batch.items()})
        torch.testing.assert_close(alone, out[i : i + 1])


# -----------------------------------------------------------------------------
# build_embedder
# -----------------------------------------------------------------------------


def test_build_embedder_event() -> None:
    emb = build_embedder("event", fields=[_continuous_field("njets")], dim=4)
    assert isinstance(emb, EventEmbedder)


def test_build_embedder_particle() -> None:
    emb = build_embedder("particle", fields=_particle_fields(), dim=4)
    assert isinstance(emb, ParticleEmbedder)


def test_build_embedder_unknown_kind_raises() -> None:
    with pytest.raises(ValueError, match="Unknown embedder kind"):
        build_embedder("bogus", fields=[_continuous_field("x")], dim=4)


def test_build_embedder_forwards_kwargs() -> None:
    emb = build_embedder("particle", fields=_particle_fields(), dim=4, fuse="cat")
    assert isinstance(emb, ParticleEmbedder)
    assert isinstance(emb.field_embed.fuse, FieldConcat)


def test_embedder_kinds_registry() -> None:
    """Surface check on the registry - new embedders should be added here too."""
    assert "event" in EMBEDDER_KINDS
    assert "particle" in EMBEDDER_KINDS
    assert EMBEDDER_KINDS["event"] is EventEmbedder
    assert EMBEDDER_KINDS["particle"] is ParticleEmbedder


# -----------------------------------------------------------------------------
# End-to-end grad flow through ParticleEmbedder
# -----------------------------------------------------------------------------


def test_particle_embedder_grad_reaches_every_field_encoder() -> None:
    emb = ParticleEmbedder(fields=_particle_fields(), dim=4)
    emb.train()
    emb(_particle_batch(5)).sum().backward()

    for name, enc in emb.field_embed.encoders.items():
        assert isinstance(enc, nn.Linear)
        assert enc.weight.grad is not None, name
        assert enc.weight.grad.abs().sum() > 0, name


# -----------------------------------------------------------------------------
# Edge cases: empty inputs, NaN inputs, NN_SCALER path
# -----------------------------------------------------------------------------


def test_field_embedder_periodic_path_uses_in_dim_two() -> None:
    """`FieldEmbedder` builds an `nn.Linear(2, dim)` for the legacy `periodic`
    transform, since `[sin, cos]` makes the last dim size 2."""
    fe = FieldEmbedder(
        fields=[FieldSpec(name="phi", kind="continuous", transform="periodic")],
        dim=8,
    )
    enc = fe.encoders["phi"]
    assert isinstance(enc, nn.Linear)
    assert enc.in_features == 2
    assert enc.out_features == 8


def test_apply_transform_takes_scaled_values_as_they_are() -> None:
    """The composer has scaled the fields of the NN scalers already, only their missing values become 0, the mean."""
    fe = FieldEmbedder(fields=[_continuous_field("x", transform="standard")], dim=4)
    out = fe._apply_transform(torch.tensor([1.0, 5.0, float("nan")]), fe.fields[0])
    torch.testing.assert_close(out, torch.tensor([[1.0], [5.0], [0.0]]))


@pytest.mark.parametrize("transform", ["none", "log", "log1p", "tanh", "standard"])
def test_the_fourier_encoder_reads_the_transformed_value(transform: str) -> None:
    """It gets the same value as the linear encoder, but it can tell a missing value from a zero."""
    fe = FieldEmbedder(fields=[_continuous_field("x", transform, "fourier")], dim=8)
    encoder = fe.encoders["x"]
    assert type(encoder) is FourierEncodingLayer

    x = torch.tensor([0.0, 0.5, 3.0])
    transformed = fe._apply_transform(x, fe.fields[0]).squeeze(-1)
    encoded = fe._encode_field(fe.fields[0], torch.cat([x, torch.tensor([float("nan")])]), None)
    expected = fe.per_field_norm["x"](encoder(torch.cat([transformed, torch.tensor([float("nan")])])))
    torch.testing.assert_close(encoded, expected)

    missing, mean = fe._encode_field(fe.fields[0], torch.tensor([float("inf"), 0.0]), None)
    torch.testing.assert_close(missing, encoded[3])
    assert not torch.allclose(missing, mean)


def test_the_fourier_encoder_of_an_angle_wraps() -> None:
    fe = FieldEmbedder(fields=[_continuous_field("phi", "periodic", "fourier")], dim=8)
    assert isinstance(fe.encoders["phi"], AngleEncodingLayer)

    lowest, highest, zero, missing = fe.encode({"phi": torch.tensor([-math.pi, math.pi, 0.0, float("nan")])})
    torch.testing.assert_close(lowest, highest)
    assert not torch.allclose(missing, zero)


def test_the_fourier_options_reach_the_encoder() -> None:
    fields = [
        FieldSpec("pt", "continuous", encoder="fourier", fourier={"n_frequencies": 6, "learn_frequencies": False})
    ]
    encoder = FieldEmbedder(fields=fields, dim=8).encoders["pt"]
    assert isinstance(encoder, FourierEncodingLayer)
    assert encoder.frequencies.shape == (6,)
    assert not isinstance(encoder.frequencies, nn.Parameter)


def test_event_embedder_n_tokens_multi_grad_flows_through_expand() -> None:
    """`n_tokens > 1` adds a Linear(D, D*n_tokens). Verify it's wired into the
    autograd graph by checking the expand layer gets gradient."""
    emb = EventEmbedder(fields=[_continuous_field("njets")], dim=4, n_tokens=3)
    emb.train()
    out = emb({"njets": torch.tensor([1.0, 2.0])})
    out.sum().backward()
    assert isinstance(emb.expand, nn.Linear)
    assert emb.expand.weight.grad is not None
    assert emb.expand.weight.grad.abs().sum() > 0


def test_event_embedder_n_tokens_one_expand_is_identity() -> None:
    """`n_tokens=1` means no real expansion - the `expand` slot is `nn.Identity`."""
    emb = EventEmbedder(fields=[_continuous_field("njets")], dim=4, n_tokens=1)
    assert isinstance(emb.expand, nn.Identity)


def test_event_embedder_empty_batch() -> None:
    """B=0 (empty event batch) - shape preservation: (0, n_tokens, D)."""
    emb = EventEmbedder(fields=[_continuous_field("njets")], dim=4, n_tokens=2)
    out = emb({"njets": torch.tensor([])})
    assert out.shape == (0, 2, 4)


def test_field_embedder_norm_of_a_zeroed_field_is_finite() -> None:
    """`_apply_transform` zeroes NaN and inf inputs, so without a bias the norm gets a zero vector.
    Its eps must keep the output finite."""
    fe = FieldEmbedder(fields=[FieldSpec(name="pt", kind="continuous")], dim=4)
    nn.init.zeros_(fe.encoders["pt"].bias)  # type: ignore[arg-type]
    fe.eval()
    out = fe.encode({"pt": torch.tensor([float("nan"), float("inf")])})
    torch.testing.assert_close(out, torch.zeros(2, 4))


def test_field_embedder_categorical_requires_source_name_at_forward() -> None:
    """A categorical field's encoder is `PerSourceCategoricalEmbedding`; if the
    caller forgets `source_name`, the inner forward raises (this is the
    auto-propagated error from the encoder, not duplicated in FieldEmbedder).
    """
    fields = [FieldSpec(name="flavor", kind="categorical", cardinalities_per_source={"ttH": 3})]
    fe = FieldEmbedder(fields=fields, dim=4)
    with pytest.raises(RuntimeError, match="requires `source_name"):
        fe.encode({"flavor": torch.tensor([0, 1])})


# -----------------------------------------------------------------------------
# The ways to combine the encoded fields, `fuse`
# -----------------------------------------------------------------------------

_FUSES = ["gated_sum", "sum", "cat", "auto_gate"]


def _fused(fuse: str, moved: float = 0.0) -> FieldEmbedder:
    """An embedder of the particle fields. `moved` is how far all the weights are from their start."""
    torch.manual_seed(0)
    embedder = FieldEmbedder(fields=_particle_fields(), dim=16, fuse=fuse).eval()
    with torch.no_grad():
        for parameter in embedder.parameters():
            parameter.add_(moved * torch.randn_like(parameter))

    return embedder


def _norm(h: torch.Tensor, norm: nn.Module) -> torch.Tensor:
    assert isinstance(norm, RMSNorm)
    return h / (h.square().mean(dim=-1, keepdim=True) + norm.eps).sqrt() * norm.weight


def _normed(embedder: FieldEmbedder, name: str, x: torch.Tensor) -> torch.Tensor:
    """The encoding of a field, normed to unit size and scaled by the weight of its norm."""
    encoder = embedder.encoders[name]
    assert isinstance(encoder, nn.Linear)
    return _norm(x[:, None] * encoder.weight[:, 0] + encoder.bias, embedder.per_field_norm[name])


def _encoded(embedder: FieldEmbedder, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """The normed encodings of all the fields, `(T, F, D)`."""
    return torch.stack([_normed(embedder, name, x) for name, x in batch.items()], dim=1)


def test_the_size_of_a_value_is_visible_from_the_start() -> None:
    """The norm after the encoder would keep only the sign of a value without a bias."""
    torch.manual_seed(0)
    embedder = FieldEmbedder(fields=[_continuous_field("pt")], dim=64)
    small, large = embedder.encode({"pt": torch.tensor([0.5, 8.0])})
    assert functional.cosine_similarity(small, large, dim=0) < 0.9


@pytest.mark.parametrize("fuse", ["sum", "gated_sum", "auto_gate"])
def test_the_gates_start_as_the_plain_sum(fuse: str) -> None:
    embedder = _fused(fuse)
    batch = _particle_batch(6)
    torch.testing.assert_close(embedder.encode(batch), _encoded(embedder, batch).sum(dim=1))


def test_the_gated_sum_weighs_each_field_by_all_the_values() -> None:
    embedder = _fused("gated_sum", moved=0.5)
    fuse = embedder.fuse
    assert isinstance(fuse, GatedSum)

    batch = _particle_batch(6)
    encoded = _encoded(embedder, batch)
    first_look = _norm(encoded.sum(dim=1), fuse.norm)
    gates = 2.0 / (1.0 + torch.exp(-(first_look @ fuse.gate.weight.T + fuse.gate.bias)))  # (6, F)

    torch.testing.assert_close(embedder.encode(batch), (gates[:, :, None] * encoded).sum(dim=1))
    assert gates.std(dim=0).min() > 0.01  # the weight of a field differs from object to object


def test_the_auto_gate_weighs_each_group_of_dimensions_by_all_the_values() -> None:
    embedder = _fused("auto_gate", moved=0.5)
    fuse = embedder.fuse
    assert isinstance(fuse, AutoGate)

    batch = _particle_batch(6)
    encoded = _encoded(embedder, batch)
    first_look = _norm(encoded.sum(dim=1), fuse.norm)
    hidden = functional.silu(first_look @ fuse.gate_in.weight.T + fuse.gate_in.bias)
    gates = 2.0 / (1.0 + torch.exp(-(hidden @ fuse.gate_out.weight.T + fuse.gate_out.bias)))  # (6, F * 8)
    gates = gates.reshape(6, len(batch), 8).repeat_interleave(2, dim=-1)  # 8 groups of 2 dimensions

    torch.testing.assert_close(embedder.encode(batch), (gates * encoded).sum(dim=1))
    assert gates.std(dim=0).min() > 1e-3  # a gate differs from object to object


@pytest.mark.parametrize("fuse", _FUSES)
@pytest.mark.parametrize("missing", [["mass"], ["pt"], ["pt", "eta"], ["eta", "phi", "mass"]])
def test_a_field_that_a_source_lacks_counts_as_zero(fuse: str, missing: list[str]) -> None:
    """The sources can have different fields."""
    embedder = _fused(fuse, moved=0.5)
    batch = _particle_batch(6)
    out = embedder.encode({name: x for name, x in batch.items() if name not in missing})

    with torch.no_grad():
        for name in missing:
            embedder.per_field_norm[name].weight.zero_()  # type: ignore[operator]

    torch.testing.assert_close(out, embedder.encode(batch))
    assert not torch.allclose(out, _fused(fuse, moved=0.5).encode(batch))


@pytest.mark.parametrize("fuse", _FUSES)
def test_every_weight_is_trained(fuse: str) -> None:
    embedder = _fused(fuse, moved=0.5)
    embedder.encode(_particle_batch(6)).square().sum().backward()
    for name, parameter in embedder.named_parameters():
        assert parameter.grad is not None, name
        assert parameter.grad.abs().sum() > 0, name


@pytest.mark.parametrize("fuse", _FUSES)
@pytest.mark.parametrize("n_objects", [6, 0])
def test_embedders_pass_the_fuse_on(fuse: str, n_objects: int) -> None:
    for kind, shape in (("event", (n_objects, 1, 8)), ("particle", (n_objects, 8))):
        embedder = build_embedder(kind, fields=_particle_fields(), dim=8, fuse=fuse)
        assert type(embedder.field_embed.fuse) is type(_fused(fuse).fuse)  # type: ignore[union-attr]
        out = embedder(_particle_batch(n_objects))
        assert out.shape == shape
        assert torch.isfinite(out).all()


def test_an_unknown_fuse_is_refused() -> None:
    with pytest.raises(ValueError, match="`fuse` must be one of"):
        FieldEmbedder(fields=_particle_fields(), dim=8, fuse="mean")


def test_the_auto_gate_needs_a_width_for_its_groups() -> None:
    with pytest.raises(ValueError, match="multiple of 8, got 12"):
        FieldEmbedder(fields=_particle_fields(), dim=12, fuse="auto_gate")


@pytest.mark.parametrize(("transform", "encoder"), [("learnable_piecewise", "linear"), ("none", "fourier")])
def test_skip_embedder_takes_no_learned_encoder(transform: str, encoder: EncoderKind) -> None:
    with pytest.raises(ValueError, match="a learned encoder cannot be skipped"):
        FieldEmbedder(fields=[_continuous_field("x", transform, encoder)], dim=8, skip_embedder=True)


def test_skip_embedder_projects_the_values_side_by_side() -> None:
    embedder = FieldEmbedder(fields=_particle_fields(), dim=8, skip_embedder=True)
    batch = _particle_batch(6)
    values = torch.stack(list(batch.values()), dim=-1)  # (6, F)
    torch.testing.assert_close(embedder.encode(batch), embedder.cat_proj(values))

    del batch["mass"]
    with pytest.raises(RuntimeError, match="The field 'mass' is missing"):
        embedder.encode(batch)
