"""Tests for :class:`seesawml.models.embeddings.categorical.PerSourceCategoricalEmbedding`.

The layer keeps a single ``nn.Embedding(max(card) + 1, dim)`` shared across all
sources for one field. The trailing ``+1`` row is the "invalid" slot — integers
``< 0`` or ``>= card_source`` (where `card_source` is the source's own observed
cardinality) are routed there. Sources with smaller cardinality simply never
read or write gradients into the higher rows; sources with larger cardinality
do, and the lower rows are shared (same physical category, same vector).

These tests pin down:
  * basic shape — single shared table sized by ``max(card) + 1``
  * out-of-range routing (-1, >= per-source card, beyond)
  * sentinel routing (``INVALID_CATEG_TOKEN`` = -1 from the scaler upstream)
  * shared-table semantics: sources with the same value index hit the same row
  * missing / unknown source errors
  * state_dict round-trip
  * gradient flow for both valid and invalid inputs
  * shape-agnostic forward
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from seesawml.models.embeddings.categorical import PerSourceCategoricalEmbedding

# ─────────────────────────────────────────────────────────────────────────────
# constructor validation
# ─────────────────────────────────────────────────────────────────────────────


def test_requires_non_empty_cardinalities() -> None:
    with pytest.raises(ValueError, match="cardinalities_per_source"):
        PerSourceCategoricalEmbedding(field_name="f", embedding_dim=4, cardinalities_per_source={})


def test_table_shape_uses_max_cardinality_plus_one() -> None:
    """Single shared `nn.Embedding(max(card) + 1, dim)`; the +1 is the OOR slot."""
    layer = PerSourceCategoricalEmbedding(
        field_name="f",
        embedding_dim=8,
        cardinalities_per_source={"ttH": 5, "tt": 3},
    )
    # max(5, 3) + 1 = 6 rows
    assert layer.table.num_embeddings == 6
    assert layer.table.embedding_dim == 8
    assert layer._max_card == 5


def test_single_shared_table_object() -> None:
    """The layer holds exactly one `nn.Embedding`, not one per source."""
    layer = PerSourceCategoricalEmbedding(
        field_name="f",
        embedding_dim=4,
        cardinalities_per_source={"A": 3, "B": 5, "C": 7},
    )
    assert isinstance(layer.table, nn.Embedding)
    # no per-source ModuleDict — the table is shared
    assert not hasattr(layer, "tables")


def test_source_keys_attribute_is_sorted_raw_names() -> None:
    """`_source_keys` is `sorted()` over the raw names (ASCII order)."""
    layer = PerSourceCategoricalEmbedding(
        field_name="f",
        embedding_dim=4,
        cardinalities_per_source={"ttbar": 3, "ttH": 5, "Zjets": 4},
    )
    assert layer._source_keys == sorted(["ttbar", "ttH", "Zjets"])


# ─────────────────────────────────────────────────────────────────────────────
# forward — error paths
# ─────────────────────────────────────────────────────────────────────────────


def test_forward_requires_source_name() -> None:
    layer = PerSourceCategoricalEmbedding(
        field_name="jet_flavor",
        embedding_dim=4,
        cardinalities_per_source={"ttH": 3},
    )
    with pytest.raises(RuntimeError, match="requires `source_name"):
        layer(torch.tensor([0, 1]))


def test_forward_unknown_source_raises_with_known_list() -> None:
    layer = PerSourceCategoricalEmbedding(
        field_name="jet_flavor",
        embedding_dim=4,
        cardinalities_per_source={"ttH": 3, "tt": 5},
    )
    with pytest.raises(KeyError) as exc_info:
        layer(torch.tensor([0, 1]), source_name="not_a_source")
    assert "not_a_source" in str(exc_info.value)
    assert "ttH" in str(exc_info.value)


# ─────────────────────────────────────────────────────────────────────────────
# OOR routing — central correctness check
# ─────────────────────────────────────────────────────────────────────────────


def test_negative_indices_route_to_invalid_slot() -> None:
    """All `idx < 0` map to row `max_card` (the trailing OOR slot of the shared table)."""
    torch.manual_seed(0)
    layer = PerSourceCategoricalEmbedding(field_name="f", embedding_dim=4, cardinalities_per_source={"A": 5})
    oor_row = layer.table.weight[layer._max_card]

    out = layer(torch.tensor([-1, -2, -999]), source_name="A")
    for i in range(3):
        torch.testing.assert_close(out[i], oor_row)


def test_invalid_categ_token_routes_to_invalid_slot() -> None:
    """The upstream scaler emits `INVALID_CATEG_TOKEN = -1` for unseen categories.
    Verify it lands in the shared OOR row."""
    try:
        from f9columnar.utils.helpers import INVALID_CATEG_TOKEN
    except ImportError:
        pytest.skip("INVALID_CATEG_TOKEN not importable from f9columnar")

    layer = PerSourceCategoricalEmbedding(field_name="f", embedding_dim=4, cardinalities_per_source={"A": 5})
    oor_row = layer.table.weight[layer._max_card]
    out = layer(torch.tensor([INVALID_CATEG_TOKEN]), source_name="A")
    torch.testing.assert_close(out[0], oor_row)


def test_at_per_source_card_routes_to_invalid_slot() -> None:
    """`idx >= source's own card` is OOR for that source, even when the shared table
    has rows beyond that index (because another source has a larger card)."""
    # max card = 7 (B), but A only has card=3 -> idx in {3,4,5,6,7} are OOR for A
    layer = PerSourceCategoricalEmbedding(field_name="f", embedding_dim=4, cardinalities_per_source={"A": 3, "B": 7})
    oor_row = layer.table.weight[layer._max_card]  # = weight[7]
    out_A = layer(torch.tensor([3, 4, 5, 6, 7]), source_name="A")
    for i in range(5):
        torch.testing.assert_close(out_A[i], oor_row)


def test_in_range_indices_use_their_own_row() -> None:
    """Each valid `idx in [0, card)` returns the shared table's row `idx`."""
    layer = PerSourceCategoricalEmbedding(field_name="f", embedding_dim=4, cardinalities_per_source={"A": 5})
    out = layer(torch.tensor([0, 1, 2, 3, 4]), source_name="A")
    for i in range(5):
        torch.testing.assert_close(out[i], layer.table.weight[i])


def test_input_tensor_is_not_mutated() -> None:
    """`masked_fill` should produce a new tensor; the caller's index tensor must
    survive the call unchanged so the same `x` can feed multiple layers."""
    layer = PerSourceCategoricalEmbedding(field_name="f", embedding_dim=4, cardinalities_per_source={"A": 5})
    x = torch.tensor([0, 1, -1, 99])
    x_before = x.clone()
    _ = layer(x, source_name="A")
    torch.testing.assert_close(x, x_before)


# ─────────────────────────────────────────────────────────────────────────────
# shared-table semantics
# ─────────────────────────────────────────────────────────────────────────────


def test_same_index_from_different_sources_returns_same_vector() -> None:
    """Two sources that both have valid index 2 read the SAME row from the shared
    table. This is the whole point of the new shared-table design: when the
    categorical value carries the same physical meaning across sources
    (e.g. jet_ftag_quantile bin index), all sources reinforce one representation."""
    layer = PerSourceCategoricalEmbedding(
        field_name="jet_ftag_quantile",
        embedding_dim=8,
        cardinalities_per_source={"2L_Run2": 7, "2L_Run3": 7, "1L_Run2": 7, "1L_Run3": 7},
    )
    x = torch.tensor([2])
    out_a = layer(x, source_name="2L_Run2")
    out_b = layer(x, source_name="2L_Run3")
    out_c = layer(x, source_name="1L_Run2")
    out_d = layer(x, source_name="1L_Run3")
    # all four sources hit row 2 of the same shared table
    torch.testing.assert_close(out_a, out_b)
    torch.testing.assert_close(out_a, out_c)
    torch.testing.assert_close(out_a, out_d)


def test_higher_rows_only_accessible_to_larger_card_sources() -> None:
    """A high-cardinality source can reach rows that a low-cardinality source's
    OOR mask routes away from. e.g. with cards={A: 3, B: 7}, index 5 is valid
    for B but OOR for A."""
    layer = PerSourceCategoricalEmbedding(field_name="f", embedding_dim=4, cardinalities_per_source={"A": 3, "B": 7})
    # B sees row 5 as a valid embedding
    out_B = layer(torch.tensor([5]), source_name="B")
    torch.testing.assert_close(out_B[0], layer.table.weight[5])
    # A sees idx 5 as OOR -> routes to the invalid slot at max_card = 7
    out_A = layer(torch.tensor([5]), source_name="A")
    torch.testing.assert_close(out_A[0], layer.table.weight[layer._max_card])
    # And A's valid output (idx 5 routed to row 7) is NOT the same as B's idx-5 output
    assert not torch.allclose(out_A[0], out_B[0])


def test_grad_flows_to_shared_rows_from_any_source() -> None:
    """A backward through source A updates the shared table; a subsequent
    forward through source B sees the updated weights."""
    torch.manual_seed(0)
    layer = PerSourceCategoricalEmbedding(field_name="f", embedding_dim=4, cardinalities_per_source={"A": 5, "B": 5})

    # forward through A on row 2 -> gradient on row 2 of the shared table
    out_A = layer(torch.tensor([2]), source_name="A")
    out_A.sum().backward()

    grad = layer.table.weight.grad
    assert grad is not None
    # only row 2 should have non-zero gradient
    assert grad[2].abs().sum() > 0
    for i in [0, 1, 3, 4, layer._max_card]:
        assert grad[i].abs().sum() == 0


def test_grad_flows_to_oor_row_for_invalid_inputs() -> None:
    """The trailing OOR row is learnable; gradients flow there on invalid inputs."""
    torch.manual_seed(0)
    layer = PerSourceCategoricalEmbedding(field_name="f", embedding_dim=4, cardinalities_per_source={"A": 3})

    out = layer(torch.tensor([-1, -1, 99]), source_name="A")
    out.sum().backward()
    grad = layer.table.weight.grad
    assert grad is not None
    # Only the last (OOR) row should have non-zero gradient
    assert grad[layer._max_card].abs().sum() > 0
    for i in range(layer._max_card):
        assert grad[i].abs().sum() == 0


# ─────────────────────────────────────────────────────────────────────────────
# shape-agnostic forward
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("shape", [(5,), (2, 3), (2, 3, 4)])
def test_shape_agnostic_forward(shape: tuple[int, ...]) -> None:
    """`nn.Embedding` handles arbitrary leading shapes natively; the layer must
    preserve them and only append the embedding dim."""
    layer = PerSourceCategoricalEmbedding(field_name="f", embedding_dim=8, cardinalities_per_source={"A": 5})
    x = torch.randint(0, 5, shape, dtype=torch.long)
    out = layer(x, source_name="A")
    assert out.shape == shape + (8,)


def test_mixed_valid_and_invalid_in_single_batch() -> None:
    """Valid and OOR indices in the same batch are routed independently."""
    layer = PerSourceCategoricalEmbedding(field_name="f", embedding_dim=4, cardinalities_per_source={"A": 3})
    x = torch.tensor([0, -1, 1, 99, 2])
    out = layer(x, source_name="A")
    expected = torch.stack(
        [
            layer.table.weight[0],
            layer.table.weight[layer._max_card],  # OOR
            layer.table.weight[1],
            layer.table.weight[layer._max_card],  # OOR
            layer.table.weight[2],
        ]
    )
    torch.testing.assert_close(out, expected)


# ─────────────────────────────────────────────────────────────────────────────
# state-dict round-trip
# ─────────────────────────────────────────────────────────────────────────────


def test_state_dict_round_trip_preserves_table() -> None:
    """A checkpoint save/load reproduces the shared table exactly."""
    src = PerSourceCategoricalEmbedding(field_name="f", embedding_dim=4, cardinalities_per_source={"ttH": 5, "tt": 7})
    dst = PerSourceCategoricalEmbedding(field_name="f", embedding_dim=4, cardinalities_per_source={"ttH": 5, "tt": 7})

    # simulate "trained src" by perturbing weights so they differ from default init
    with torch.no_grad():
        src.table.weight.add_(torch.randn_like(src.table.weight))

    assert not torch.allclose(src.table.weight, dst.table.weight)

    dst.load_state_dict(src.state_dict())

    torch.testing.assert_close(src.table.weight, dst.table.weight)

    x = torch.tensor([0, 1, 2])
    torch.testing.assert_close(src(x, source_name="ttH"), dst(x, source_name="ttH"))
    torch.testing.assert_close(src(x, source_name="tt"), dst(x, source_name="tt"))


def test_per_source_card_attribute_excludes_plus_one() -> None:
    """`_cards` records the raw per-source card (5), not the table size (max+1).
    The table-vs-card asymmetry is what makes the OOR routing work."""
    layer = PerSourceCategoricalEmbedding(field_name="f", embedding_dim=4, cardinalities_per_source={"A": 5, "B": 7})
    assert layer._cards["A"] == 5
    assert layer._cards["B"] == 7
    # shared table sized by max(card) + 1
    assert layer.table.num_embeddings == 8


# ─────────────────────────────────────────────────────────────────────────────
# Edge cases: empty input, card=1, dtype handling
# ─────────────────────────────────────────────────────────────────────────────


def test_empty_input_returns_empty_output() -> None:
    """Zero-length input -> zero-length output preserving feature dim."""
    layer = PerSourceCategoricalEmbedding(field_name="f", embedding_dim=4, cardinalities_per_source={"A": 5})
    out = layer(torch.tensor([], dtype=torch.long), source_name="A")
    assert out.shape == (0, 4)


def test_card_one_only_valid_index_is_zero() -> None:
    """card=1 is the smallest meaningful cardinality: only `idx=0` is valid, all
    other indices route to the OOR row at position max_card."""
    layer = PerSourceCategoricalEmbedding(field_name="f", embedding_dim=4, cardinalities_per_source={"A": 1})
    assert layer.table.num_embeddings == 2  # max(1) + 1

    valid_row = layer.table.weight[0]
    oor_row = layer.table.weight[1]
    out = layer(torch.tensor([0, 1, -1, 99]), source_name="A")
    torch.testing.assert_close(out[0], valid_row)
    torch.testing.assert_close(out[1], oor_row)
    torch.testing.assert_close(out[2], oor_row)
    torch.testing.assert_close(out[3], oor_row)


def test_int32_input_works() -> None:
    """Indices sometimes arrive as int32; the layer must accept them."""
    layer = PerSourceCategoricalEmbedding(field_name="f", embedding_dim=4, cardinalities_per_source={"A": 3})
    x_i32 = torch.tensor([0, 1, -1], dtype=torch.int32)
    out = layer(x_i32, source_name="A")
    assert out.shape == (3, 4)


def test_single_source_dispatch() -> None:
    """Layer with a single source still requires source_name."""
    layer = PerSourceCategoricalEmbedding(field_name="f", embedding_dim=4, cardinalities_per_source={"only": 5})
    with pytest.raises(RuntimeError, match="requires `source_name"):
        layer(torch.tensor([0, 1]))
    out = layer(torch.tensor([0, 1]), source_name="only")
    assert out.shape == (2, 4)


def test_high_rank_index_input() -> None:
    """`nn.Embedding` accepts `(..., )` long inputs - the mask/clamp logic must
    preserve the leading shape."""
    layer = PerSourceCategoricalEmbedding(field_name="f", embedding_dim=4, cardinalities_per_source={"A": 3})
    x = torch.randint(-1, 5, (2, 3, 4), dtype=torch.long)  # mixed valid + OOR
    out = layer(x, source_name="A")
    assert out.shape == (2, 3, 4, 4)
    assert torch.isfinite(out).all()


def test_grad_through_oor_row_isolated_from_valid_rows() -> None:
    """When a batch mixes valid and OOR indices, gradients accumulate on the
    valid rows AND the OOR row separately."""
    torch.manual_seed(0)
    layer = PerSourceCategoricalEmbedding(field_name="f", embedding_dim=4, cardinalities_per_source={"A": 3})

    x = torch.tensor([0, 1, 2, -1, 99, -1])  # rows 0,1,2 once each; OOR three times
    out = layer(x, source_name="A")
    out.sum().backward()
    grad = layer.table.weight.grad
    assert grad is not None
    torch.testing.assert_close(grad[0], torch.ones(4))
    torch.testing.assert_close(grad[1], torch.ones(4))
    torch.testing.assert_close(grad[2], torch.ones(4))
    # OOR row at index = max_card accumulated three contributions
    torch.testing.assert_close(grad[layer._max_card], torch.full((4,), 3.0))
