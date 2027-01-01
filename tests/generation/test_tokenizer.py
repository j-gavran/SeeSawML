"""Tests of the tokens of ART: the slots of an event, the bins and the special tokens."""

import numpy as np
import pytest
import torch
from seesawml.models.autoregressive.generation.features import TokenSpec
from seesawml.models.autoregressive.generation.tokenizer import Codebook, EventTokenizer
from seesawml.training.batch import ModelInputs

from tests.generation.conftest import toy_batch, toy_codebook


@pytest.fixture
def tokenizer(spec: TokenSpec) -> EventTokenizer:
    return EventTokenizer(spec, toy_codebook(), n_processes=4)


def _slot_names(tokenizer: EventTokenizer, slot: int) -> list[str | None]:
    """Return the features in the columns of a slot."""
    names = list(tokenizer.features)
    return [names[i] if i >= 0 else None for i in tokenizer.slot_feature[slot].tolist()]


def test_a_codebook_reads_arrays_and_ignores_other_keys() -> None:
    codebook = toy_codebook()
    stored = {
        "edges": {name: np.asarray(values) for name, values in codebook.edges.items()},
        "categories": {name: np.asarray(values) for name, values in codebook.categories.items()},
        "centroids": {"jet_pt": np.zeros((3, 2))},
    }
    read = Codebook.from_dict(stored)
    assert read == codebook
    assert type(read.edges["jet_pt"][0]) is float and type(read.categories["n_jet"][0]) is int
    assert Codebook.from_dict(codebook.to_dict()) == codebook


def test_the_slots_of_an_event(tokenizer: EventTokenizer) -> None:
    types = [tokenizer.slot_types[i] for i in tokenizer.slot_type.tolist()]
    assert types == ["process", "n_jet", "lep", "lep", "jet", "jet", "jet", "met"]
    assert _slot_names(tokenizer, 0) == ["process", None, None, None, None]
    # the leading lepton has phi = 0 in every event
    assert _slot_names(tokenizer, 2) == ["lep_type", "lep_pt", "lep_eta", None, None]
    assert _slot_names(tokenizer, 3) == ["lep_type", "lep_pt", "lep_eta", "lep_phi", None]
    assert _slot_names(tokenizer, 4) == ["jet_tag", "jet_pt", "jet_eta", "jet_phi", "jet_m"]
    assert _slot_names(tokenizer, 7) == ["met_pt", "met_phi", None, None, None]
    sizes = {name: feature.vocab_size for name, feature in tokenizer.features.items()}
    assert sizes["process"] == 6 and sizes["lep_type"] == 4 and sizes["jet_pt"] == 18 and sizes["n_jet"] == 6


def test_every_value_lies_in_its_bin(tokenizer: EventTokenizer, batch: ModelInputs) -> None:
    table = tokenizer.encode([batch])
    assert table.present[0].tolist() == [True, True, True, True, True, True, False, True]
    assert table.tokens[:, 0, 0].tolist() == [tokenizer.features["process"].null] * 3
    assert table.tokens[:, 1, 0].tolist() == [2, 3, 0]  # the numbers of jets are categories 0, 1, 2 and 3

    n_checked = 0
    for slot in range(tokenizer.n_slots):
        present = table.present[:, slot]
        for column, name in enumerate(_slot_names(tokenizer, slot)):
            if name is None or not tokenizer.features[name].continuous:
                continue

            tokens, values = table.tokens[present, slot, column], table.values[present, slot, column]
            edges = tokenizer.edges(name)
            assert torch.all(edges[tokens] <= values) and torch.all(values < edges[tokens + 1]), name
            n_checked += len(tokens)

    assert n_checked == 6 * 2 + 3 + 5 * 4 + 3 * 2


def test_special_tokens_and_values_beyond_the_bins(tokenizer: EventTokenizer, batch: ModelInputs) -> None:
    jets = batch.modalities["jet"].columns
    jets["jet_pt"][0] = float("nan")
    jets["jet_pt"][2] = 5000.0  # the last edge is at 200
    jets["jet_ftag_quantile"][1] = 4  # not in the codebook
    table = tokenizer.encode([batch])

    # the jet without a pt is the second one of the first event now
    assert table.tokens[0, 5, 1].item() == tokenizer.features["jet_pt"].invalid
    assert table.tokens[0, 4, 0].item() == tokenizer.features["jet_tag"].invalid
    assert table.tokens[1, 4, 1].item() == 15


def test_the_order_of_the_objects_in_the_batch_does_not_matter(tokenizer: EventTokenizer) -> None:
    batch, changed = toy_batch(), toy_batch()
    order = [1, 0, 4, 2, 3]  # within the first two events
    for name, column in changed.modalities["jet"].columns.items():
        changed.modalities["jet"].columns[name] = column[order]

    expected, table = tokenizer.encode([batch]), tokenizer.encode([changed])
    assert torch.equal(table.tokens, expected.tokens)
    assert torch.equal(table.values, expected.values)
    assert not torch.equal(table.numbers, expected.numbers)
