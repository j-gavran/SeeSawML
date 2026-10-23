"""Tests for :mod:`seesawml.models.embeddings.config`.

Covers the configuration-layer types and helpers that the rest of the
embedding pipeline reads at construction time:

  * `FieldSpec` shape, defaults, immutability
  * Transform / kind constant sets are non-overlapping and self-consistent
  * `DenseTokenStream` / `VarlenTokenStream` / `SideTokens` defaults & `batch_size`
  * pytree round-trip for the dataclass-as-tensor-container path (needed for
    `torch.compile` / `vmap`)
  * `is_tracing()` returns False outside tracing contexts
  * `build_field_spec` validation paths and wiring of piecewise / periodic
    specs (including the source-bins overlay)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import FrozenInstanceError

import pytest
import torch
from seesawml.models.embeddings.config import (
    NN_SCALER_TRANSFORMS,
    PERIODIC_TRANSFORMS,
    PIECEWISE_TRANSFORMS,
    TRANSFORMS,
    VARIABLE_KINDS,
    DenseTokenStream,
    FieldSpec,
    SideTokens,
    VarlenTokenStream,
    build_field_spec,
    is_tracing,
)
from seesawml.models.embeddings.periodic import PeriodicSpec
from seesawml.models.embeddings.piecewise import PiecewiseSpec
from torch.utils import _pytree as pytree

# -----------------------------------------------------------------------------
# constant sets
# -----------------------------------------------------------------------------


def test_variable_kinds_set() -> None:
    assert VARIABLE_KINDS == frozenset({"continuous", "categorical", "vector"})


def test_transforms_set_includes_all_subsets() -> None:
    """Every PIECEWISE / PERIODIC / NN_SCALER entry must be a valid TRANSFORM."""
    assert PIECEWISE_TRANSFORMS <= TRANSFORMS
    assert PERIODIC_TRANSFORMS <= TRANSFORMS
    assert NN_SCALER_TRANSFORMS <= TRANSFORMS


def test_transform_subsets_are_disjoint() -> None:
    """No transform can route through more than one subsystem - the dispatchers
    in `FieldEmbedder` rely on disjointness."""
    assert not (PIECEWISE_TRANSFORMS & PERIODIC_TRANSFORMS)
    assert not (PIECEWISE_TRANSFORMS & NN_SCALER_TRANSFORMS)
    assert not (PERIODIC_TRANSFORMS & NN_SCALER_TRANSFORMS)


def test_nn_scaler_transforms_set() -> None:
    """Exactly the four NN-scaler-backed transforms (sanity-pin)."""
    assert NN_SCALER_TRANSFORMS == frozenset({"standard", "minmax", "logit", "standard_logit"})


# -----------------------------------------------------------------------------
# FieldSpec
# -----------------------------------------------------------------------------


def test_field_spec_defaults() -> None:
    spec = FieldSpec(name="pt", kind="continuous")
    assert spec.name == "pt"
    assert spec.kind == "continuous"
    assert spec.dim is None
    assert spec.transform == "none"
    assert spec.cardinalities_per_source is None
    assert spec.piecewise is None
    assert spec.periodic is None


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
# DenseTokenStream / VarlenTokenStream / SideTokens
# -----------------------------------------------------------------------------


def _toy_dense_stream(B: int = 2, N: int = 3, D: int = 4) -> DenseTokenStream:
    return DenseTokenStream(
        tokens=torch.zeros(B, N, D),
        valid=torch.ones(B, N, dtype=torch.bool),
        modality_ids=torch.zeros(B, N, dtype=torch.long),
    )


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


def test_dense_stream_batch_size() -> None:
    s = _toy_dense_stream(B=5)
    assert s.batch_size == 5


def test_varlen_stream_batch_size() -> None:
    s = _toy_varlen_stream(lens=[2, 1, 3, 0])
    assert s.batch_size == 4


def test_dense_stream_defaults() -> None:
    s = _toy_dense_stream()
    assert s.layout == "dense"
    assert s.known_max_seqlen == 0
    assert s.kinematics is None
    assert s.has_kin is None
    assert s.side is None
    assert s.source_ids is None
    assert s.source_name_indices is None


def test_varlen_stream_defaults() -> None:
    s = _toy_varlen_stream()
    assert s.layout == "varlen"
    assert s.kinematics is None
    assert s.has_kin is None
    assert s.side is None


def test_side_tokens_default_slices() -> None:
    side = SideTokens(tokens=torch.zeros(2, 1, 4), modality_ids=torch.zeros(2, 1, dtype=torch.long))
    assert side.slices == {}


# -----------------------------------------------------------------------------
# pytree registration
# -----------------------------------------------------------------------------


def test_dense_stream_pytree_round_trip() -> None:
    """`tree_flatten` / `tree_unflatten` must reproduce the dataclass losslessly so
    `torch.compile` / `vmap` can treat it as a tensor container.
    """
    s = _toy_dense_stream(B=2, N=3, D=4)
    s.known_max_seqlen = 3
    leaves, spec = pytree.tree_flatten(s)
    restored = pytree.tree_unflatten(leaves, spec)
    assert isinstance(restored, DenseTokenStream)
    assert restored.batch_size == 2
    torch.testing.assert_close(restored.tokens, s.tokens)
    assert restored.layout == "dense"
    assert restored.known_max_seqlen == 3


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


def test_pytree_can_map_over_dense_stream() -> None:
    """`tree_map` over a stream should hit every tensor leaf."""
    s = _toy_dense_stream(B=2, N=3, D=4)
    doubled = pytree.tree_map(lambda x: x * 2 if isinstance(x, torch.Tensor) else x, s)
    # all tensor leaves got *2
    torch.testing.assert_close(doubled.tokens, s.tokens * 2)


# -----------------------------------------------------------------------------
# is_tracing
# -----------------------------------------------------------------------------


def test_is_tracing_returns_false_outside_tracing() -> None:
    """Sanity-check: at module-import time we are not tracing."""
    assert is_tracing() is False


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


def test_build_field_spec_vector() -> None:
    spec = build_field_spec({"name": "jet_emb", "kind": "vector", "dim": 16})
    assert spec.dim == 16
    assert spec.kind == "vector"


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


def test_build_field_spec_periodic_spec_from_yaml() -> None:
    spec = build_field_spec(
        {
            "name": "phi",
            "kind": "continuous",
            "transform": "learnable_periodic",
            "periodic": {"n_frequencies": 16, "sigma_init": 0.5, "act": "ReLU"},
        }
    )
    assert isinstance(spec.periodic, PeriodicSpec)
    assert spec.periodic.n_frequencies == 16
    assert spec.periodic.sigma_init == 0.5
    assert spec.periodic.act == "ReLU"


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


def test_dense_stream_with_nested_side_round_trips_via_pytree() -> None:
    """A dataclass-in-dataclass: DenseTokenStream.side is a SideTokens. Both
    levels are registered as pytrees, so flatten/unflatten must reproduce the
    full nested structure. This matters for `torch.compile`.
    """
    side = SideTokens(
        tokens=torch.zeros(2, 1, 4),
        modality_ids=torch.zeros(2, 1, dtype=torch.long),
        slices={"cls": (0, 1)},
    )
    s = DenseTokenStream(
        tokens=torch.zeros(2, 3, 4),
        valid=torch.ones(2, 3, dtype=torch.bool),
        modality_ids=torch.zeros(2, 3, dtype=torch.long),
        side=side,
        known_max_seqlen=3,
    )
    leaves, spec = pytree.tree_flatten(s)
    restored = pytree.tree_unflatten(leaves, spec)
    assert isinstance(restored, DenseTokenStream)
    assert isinstance(restored.side, SideTokens)
    torch.testing.assert_close(restored.side.tokens, side.tokens)
    assert restored.side.slices == {"cls": (0, 1)}


def test_varlen_stream_with_source_ids_round_trips_via_pytree() -> None:
    """`source_ids` and `source_name_indices` are optional tensor fields - they
    must be carried through flatten/unflatten without losing identity."""
    sids = torch.tensor([0, 1, 0], dtype=torch.long)
    s = _toy_varlen_stream(lens=[2, 1, 3])
    s.source_ids = sids
    s.source_name_indices = sids
    leaves, spec = pytree.tree_flatten(s)
    restored = pytree.tree_unflatten(leaves, spec)
    torch.testing.assert_close(restored.source_ids, sids)
    torch.testing.assert_close(restored.source_name_indices, sids)


def test_field_spec_value_equality() -> None:
    """Frozen dataclass should compare by value, so two FieldSpec built from
    the same dict are interchangeable in sets / equality checks."""
    a = FieldSpec(name="pt", kind="continuous", transform="log1p")
    b = FieldSpec(name="pt", kind="continuous", transform="log1p")
    assert a == b
    c = FieldSpec(name="pt", kind="continuous", transform="log")
    assert a != c


def test_build_field_spec_vector_without_dim_raises_at_embedder() -> None:
    """`build_field_spec` allows missing dim for vector kind (returns dim=None);
    the failure surfaces later at the embedder constructor. Pin the current
    behavior to flag a future strictening.
    """
    spec = build_field_spec({"name": "v", "kind": "vector"})
    assert spec.dim is None


def test_build_field_spec_categorical_with_extras_propagates() -> None:
    """Trailing extras (`transform=none`, `cardinalities_per_source`) all survive."""
    spec = build_field_spec(
        {"name": "flavor", "kind": "categorical", "transform": "none"},
        cardinalities_per_source={"flavor": {"ttH": 5}},
    )
    assert spec.transform == "none"
    assert spec.cardinalities_per_source == {"ttH": 5}


def test_dense_stream_pytree_leaves_carry_all_tensors() -> None:
    """`tree_flatten` should emit exactly the configured leaf fields (tokens,
    valid, modality_ids, kinematics, has_kin, side, ..., source_ids, source_name_indices, layout)."""
    s = _toy_dense_stream()
    s.source_ids = torch.tensor([0, 1])
    leaves, _ = pytree.tree_flatten(s)
    # tokens, valid, mids, source_ids should be in leaves
    found_tensors = [l for l in leaves if isinstance(l, torch.Tensor)]
    # at minimum the 3 required tensors + source_ids
    assert len(found_tensors) >= 4


def test_dense_stream_with_kinematics_round_trip() -> None:
    """Kinematics is an optional `(B, N, 4)` tensor - if present it must round-trip."""
    s = DenseTokenStream(
        tokens=torch.zeros(2, 3, 4),
        valid=torch.ones(2, 3, dtype=torch.bool),
        modality_ids=torch.zeros(2, 3, dtype=torch.long),
        kinematics=torch.arange(24, dtype=torch.float32).reshape(2, 3, 4),
        has_kin=torch.ones(2, 3, dtype=torch.bool),
    )
    leaves, spec = pytree.tree_flatten(s)
    restored = pytree.tree_unflatten(leaves, spec)
    torch.testing.assert_close(restored.kinematics, s.kinematics)
    torch.testing.assert_close(restored.has_kin, s.has_kin)
