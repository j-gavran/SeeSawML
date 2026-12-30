"""Tests for :mod:`seesawml.models.embeddings.config`.

Covers the configuration-layer types and helpers that the rest of the
embedding pipeline reads at construction time:

  * `FieldSpec` shape, defaults, immutability
  * Transform / kind constant sets are non-overlapping and self-consistent
  * `VarlenTokenStream` / `SideTokens` defaults & `batch_size`
  * pytree round-trip for the dataclass-as-tensor-container path (needed for
    `torch.compile` / `vmap`)
  * `build_field_spec` validation paths, the wiring of the piecewise specs
    (including the source-bins overlay) and the choice of the encoder
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import FrozenInstanceError

import pytest
import torch
from seesawml.models.embeddings.config import (
    NN_SCALER_TRANSFORMS,
    PIECEWISE_TRANSFORMS,
    TRANSFORMS,
    VARIABLE_KINDS,
    FieldSpec,
    SideTokens,
    VarlenTokenStream,
    build_field_spec,
)
from seesawml.models.embeddings.piecewise import PiecewiseSpec
from torch.utils import _pytree as pytree

# -----------------------------------------------------------------------------
# constant sets
# -----------------------------------------------------------------------------


def test_variable_kinds_set() -> None:
    assert VARIABLE_KINDS == frozenset({"continuous", "categorical"})


def test_transforms_set_includes_all_subsets() -> None:
    """Every PIECEWISE / NN_SCALER entry must be a valid TRANSFORM."""
    assert PIECEWISE_TRANSFORMS <= TRANSFORMS
    assert NN_SCALER_TRANSFORMS <= TRANSFORMS


def test_transform_subsets_are_disjoint() -> None:
    """No transform can route through more than one subsystem - the dispatchers
    in `FieldEmbedder` rely on disjointness."""
    assert not (PIECEWISE_TRANSFORMS & NN_SCALER_TRANSFORMS)


def test_nn_scaler_transforms_set() -> None:
    """Exactly the NN-scaler-backed transforms (sanity-pin)."""
    assert NN_SCALER_TRANSFORMS == frozenset(
        {"standard", "log_standard", "asinh_standard", "minmax", "logit", "standard_logit"}
    )


# -----------------------------------------------------------------------------
# FieldSpec
# -----------------------------------------------------------------------------


def test_field_spec_defaults() -> None:
    spec = FieldSpec(name="pt", kind="continuous")
    assert spec.name == "pt"
    assert spec.kind == "continuous"
    assert spec.transform == "none"
    assert spec.cardinalities_per_source is None
    assert spec.piecewise is None
    assert spec.encoder == "linear"
    assert spec.fourier is None


def test_field_spec_is_frozen() -> None:
    """FieldSpec is `frozen=True` so it can be safely shared / hashed."""
    spec = FieldSpec(name="pt", kind="continuous")
    with pytest.raises(FrozenInstanceError):
        spec.name = "eta"  # type: ignore[misc]


def test_field_spec_is_hashable() -> None:
    """Frozen dataclasses should be hashable so they can live in sets / dict keys."""
    a = FieldSpec(name="pt", kind="continuous")
    b = FieldSpec(name="pt", kind="continuous")
    assert hash(a) == hash(b)


# -----------------------------------------------------------------------------
# VarlenTokenStream / SideTokens
# -----------------------------------------------------------------------------


def _toy_varlen_stream(lens: Sequence[int] = (2, 1, 3), D: int = 4) -> VarlenTokenStream:
    T = sum(lens)
    cu = torch.zeros(len(lens) + 1, dtype=torch.int32)
    cu[1:] = torch.tensor(lens, dtype=torch.int32).cumsum(0)
    return VarlenTokenStream(
        tokens=torch.zeros(T, D),
        cu_seqlens=cu,
        max_seqlen=max(lens),
        modality_ids=torch.zeros(T, dtype=torch.long),
    )


def test_varlen_stream_batch_size() -> None:
    s = _toy_varlen_stream(lens=[2, 1, 3, 0])
    assert s.batch_size == 4


def test_varlen_stream_defaults() -> None:
    s = _toy_varlen_stream()
    assert s.side is None


def test_side_tokens_default_slices() -> None:
    side = SideTokens(tokens=torch.zeros(2, 1, 4), modality_ids=torch.zeros(2, 1, dtype=torch.long))
    assert side.slices == {}


# -----------------------------------------------------------------------------
# pytree registration
# -----------------------------------------------------------------------------


def test_varlen_stream_pytree_round_trip() -> None:
    s = _toy_varlen_stream(lens=[1, 2, 3])
    leaves, spec = pytree.tree_flatten(s)
    restored = pytree.tree_unflatten(leaves, spec)
    assert isinstance(restored, VarlenTokenStream)
    assert restored.max_seqlen == 3
    torch.testing.assert_close(restored.cu_seqlens, s.cu_seqlens)


def test_side_tokens_pytree_round_trip() -> None:
    side = SideTokens(
        tokens=torch.zeros(2, 3, 4),
        modality_ids=torch.zeros(2, 3, dtype=torch.long),
        slices={"cls": (0, 1), "events": (1, 3)},
    )
    leaves, spec = pytree.tree_flatten(side)
    restored = pytree.tree_unflatten(leaves, spec)
    assert isinstance(restored, SideTokens)
    assert restored.slices == {"cls": (0, 1), "events": (1, 3)}


def test_pytree_can_map_over_a_stream() -> None:
    """`tree_map` over a stream should hit every tensor leaf."""
    s = _toy_varlen_stream(lens=[1, 2, 3])
    s.tokens = torch.randn_like(s.tokens)
    doubled = pytree.tree_map(lambda x: x * 2 if isinstance(x, torch.Tensor) else x, s)
    torch.testing.assert_close(doubled.tokens, s.tokens * 2)
    assert torch.equal(doubled.cu_seqlens, s.cu_seqlens * 2)
    assert doubled.max_seqlen == s.max_seqlen


# -----------------------------------------------------------------------------
# build_field_spec
# -----------------------------------------------------------------------------


def test_build_field_spec_basic_continuous() -> None:
    spec = build_field_spec({"name": "pt", "kind": "continuous"})
    assert spec.name == "pt"
    assert spec.kind == "continuous"
    assert spec.transform == "none"


def test_build_field_spec_continuous_with_transform() -> None:
    spec = build_field_spec({"name": "pt", "kind": "continuous", "transform": "log1p"})
    assert spec.transform == "log1p"


def test_build_field_spec_unknown_kind_raises() -> None:
    with pytest.raises(ValueError, match="unsupported kind"):
        build_field_spec({"name": "x", "kind": "bogus"})


def test_build_field_spec_unknown_transform_raises() -> None:
    with pytest.raises(ValueError, match="unsupported transform"):
        build_field_spec({"name": "x", "kind": "continuous", "transform": "bogus_transform"})


def test_build_field_spec_categorical_requires_cardinalities() -> None:
    """`kind=categorical` without `cardinalities_per_source` must raise - the
    composer would otherwise build a sourceless table for a per-source field."""
    with pytest.raises(ValueError, match="per-source cardinalities are required"):
        build_field_spec({"name": "flavor", "kind": "categorical"})


def test_build_field_spec_categorical_with_cardinalities() -> None:
    spec = build_field_spec(
        {"name": "flavor", "kind": "categorical"},
        cardinalities_per_source={"flavor": {"ttH": 5, "tt": 3}},
    )
    assert spec.kind == "categorical"
    assert spec.cardinalities_per_source == {"ttH": 5, "tt": 3}


def test_build_field_spec_categorical_missing_self_in_cards_raises() -> None:
    """When the field name isn't in `cardinalities_per_source`, it's still invalid."""
    with pytest.raises(ValueError, match="per-source cardinalities are required"):
        build_field_spec(
            {"name": "flavor", "kind": "categorical"},
            cardinalities_per_source={"other_field": {"ttH": 5}},
        )


def test_build_field_spec_piecewise_overlay_from_bins_per_source() -> None:
    """When `transform=quantile_piecewise` and no explicit piecewise.bins_per_source,
    the overlay populates it from `bins_per_source[name]`.
    """
    spec = build_field_spec(
        {"name": "pt", "kind": "continuous", "transform": "quantile_piecewise"},
        bins_per_source={"pt": {"ttH": [0.0, 1.0, 2.0], "tt": [0.0, 0.5, 1.0]}},
    )
    assert spec.transform == "quantile_piecewise"
    assert spec.piecewise is not None
    assert spec.piecewise.bins_per_source is not None
    assert set(spec.piecewise.bins_per_source.keys()) == {"ttH", "tt"}


def test_build_field_spec_piecewise_preserves_user_supplied_bins() -> None:
    """If the YAML already declares `piecewise.bins_per_source` explicitly, the
    overlay must not stomp it."""
    user_bins = {"ttH": [0.0, 1.0, 2.0]}
    spec = build_field_spec(
        {
            "name": "pt",
            "kind": "continuous",
            "transform": "quantile_piecewise",
            "piecewise": {"bins_per_source": user_bins},
        },
        bins_per_source={"pt": {"ttH": [99.0, 100.0]}},
    )
    assert spec.piecewise is not None
    assert spec.piecewise.bins_per_source == user_bins


def test_build_field_spec_piecewise_spec_propagates_other_fields() -> None:
    """`piecewise: {n_bins: 8, learn_bins: false}` survives the overlay."""
    spec = build_field_spec(
        {
            "name": "pt",
            "kind": "continuous",
            "transform": "learnable_piecewise",
            "piecewise": {"n_bins": 8, "learn_bins": False, "act": "ReLU"},
        }
    )
    assert isinstance(spec.piecewise, PiecewiseSpec)
    assert spec.piecewise.n_bins == 8
    assert spec.piecewise.learn_bins is False
    assert spec.piecewise.act == "ReLU"


def test_build_field_spec_asinh_scale_needs_its_transform() -> None:
    field = {"name": "d0", "kind": "continuous", "asinh_scale": 0.01}
    assert build_field_spec({**field, "transform": "asinh_standard"}).transform == "asinh_standard"
    with pytest.raises(ValueError, match="needs `transform: asinh_standard`"):
        build_field_spec({**field, "transform": "tanh"})


def test_build_field_spec_fourier_encoder_from_yaml() -> None:
    field = {"name": "pt", "kind": "continuous", "transform": "log_standard", "encoder": "fourier"}
    assert build_field_spec(field).encoder == "fourier"
    assert build_field_spec({**field, "fourier": {"n_frequencies": 16}}).fourier == {"n_frequencies": 16}


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"encoder": "mlp"}, "unsupported encoder 'mlp'"),
        ({"encoder": "fourier", "transform": "learnable_piecewise"}, "without a piecewise transform"),
        ({"fourier": {"n_frequencies": 16}}, "need `encoder: fourier`"),
    ],
)
def test_build_field_spec_wrong_encoder_raises(options: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build_field_spec({"name": "pt", "kind": "continuous", **options})


def test_build_field_spec_categorical_has_no_fourier_encoder() -> None:
    with pytest.raises(ValueError, match="needs a continuous field"):
        build_field_spec(
            {"name": "btag", "kind": "categorical", "encoder": "fourier"},
            cardinalities_per_source={"btag": {"ttH": 5}},
        )


def test_build_field_spec_returns_a_field_spec() -> None:
    """Sanity: return type is a `FieldSpec`, not the original dict."""
    out = build_field_spec({"name": "x", "kind": "continuous"})
    assert isinstance(out, FieldSpec)


def test_build_field_spec_non_quantile_ignores_bins_per_source() -> None:
    """`bins_per_source` is only consulted when `transform=quantile_piecewise`."""
    spec = build_field_spec(
        {"name": "pt", "kind": "continuous", "transform": "none"},
        bins_per_source={"pt": {"ttH": [0.0, 1.0]}},
    )
    assert spec.piecewise is None


# -----------------------------------------------------------------------------
# Edge cases: nested pytree, value equality, error paths
# -----------------------------------------------------------------------------


def test_varlen_stream_with_nested_side_round_trips_via_pytree() -> None:
    """A dataclass-in-dataclass: VarlenTokenStream.side is a SideTokens. Both
    levels are registered as pytrees, so flatten/unflatten must reproduce the
    full nested structure. This matters for `torch.compile`.
    """
    side = SideTokens(
        tokens=torch.zeros(2, 1, 4),
        modality_ids=torch.zeros(2, 1, dtype=torch.long),
        slices={"cls": (0, 1)},
    )
    s = _toy_varlen_stream(lens=[2, 1])
    s.side = side
    leaves, spec = pytree.tree_flatten(s)
    restored = pytree.tree_unflatten(leaves, spec)
    assert isinstance(restored, VarlenTokenStream)
    assert isinstance(restored.side, SideTokens)
    torch.testing.assert_close(restored.side.tokens, side.tokens)
    assert restored.side.slices == {"cls": (0, 1)}


def test_field_spec_value_equality() -> None:
    """Frozen dataclass should compare by value, so two FieldSpec built from
    the same dict are interchangeable in sets / equality checks."""
    a = FieldSpec(name="pt", kind="continuous", transform="log1p")
    b = FieldSpec(name="pt", kind="continuous", transform="log1p")
    assert a == b
    c = FieldSpec(name="pt", kind="continuous", transform="log")
    assert a != c


def test_build_field_spec_categorical_with_extras_propagates() -> None:
    """Trailing extras (`transform=none`, `cardinalities_per_source`) all survive."""
    spec = build_field_spec(
        {"name": "flavor", "kind": "categorical", "transform": "none"},
        cardinalities_per_source={"flavor": {"ttH": 5}},
    )
    assert spec.transform == "none"
    assert spec.cardinalities_per_source == {"ttH": 5}
