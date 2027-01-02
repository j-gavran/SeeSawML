"""Tests of the embedding: the token of every value, its place among the bins, and the vector of an object."""

from typing import Any

import pytest
import torch
from seesawml.models.tokenized.codebook import Codebook
from seesawml.models.tokenized.embedder import BinTokens, CategoryTokens, TokenEmbedder, ValueEmbedding
from seesawml.models.tokenized.features import TokenSpec, read_features
from seesawml.training.batch import ModalityInputs, ModelInputs

from tests.tokenized.conftest import tokens_config, toy_batch, toy_codebook

NAN, INF = float("nan"), float("inf")


def _embedder(cfg: dict[str, Any] | None = None, **kwargs: Any) -> TokenEmbedder:
    """Return an embedder whose exact values count from the start."""
    torch.manual_seed(0)
    embedder = TokenEmbedder(TokenSpec.from_config(cfg or tokens_config()), toy_codebook(), 32, add_cls=True, **kwargs)
    torch.nn.init.normal_(embedder.values.proj_out.weight, std=0.2)
    return embedder


def test_every_category_has_a_token_and_all_other_values_share_one() -> None:
    feature = CategoryTokens([0, 1, 5], 4)
    x = torch.tensor([0.0, 1.0, 5.0, 3.0, 9.0, -1.0, 0.5, NAN, INF])
    assert feature.tokens(x).tolist() == [0, 1, 2, 3, 3, 3, 3, 3, 3]
    assert feature.table.weight.shape == (4, 4)


def test_every_bin_has_a_token_and_values_that_are_not_finite_share_one() -> None:
    feature = BinTokens([20.0, 50.0, 100.0], 4)
    x = torch.tensor([20.0, 30.0, 50.0, 99.0, 500.0, 3.0, NAN, INF, -INF])
    assert feature.tokens(x).tolist() == [0, 0, 1, 1, 1, 0, 2, 2, 2]
    assert feature.table.weight.shape == (3, 4)


def test_the_place_of_a_value_among_the_bins() -> None:
    feature = BinTokens([20.0, 50.0, 100.0], 4)
    x = torch.tensor([20.0, 35.0, 50.0, 75.0, 100.0, 500.0, 3.0, NAN, INF])
    expected = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 0.0, NAN, NAN])
    torch.testing.assert_close(feature.place(x, feature.tokens(x)), expected, equal_nan=True)


def test_an_unknown_value_has_only_its_token() -> None:
    """It has no place among the bins, so it adds nothing to the vector of the exact values."""
    values = ValueEmbedding(["jet_pt", "jet_eta"], 32)
    torch.nn.init.normal_(values.proj_out.weight)
    pt = torch.rand(4)
    torch.testing.assert_close(values({"jet_pt": pt, "jet_eta": torch.full((4,), NAN)}), values({"jet_pt": pt}))


def test_the_modalities_of_a_kind_share_their_tokens() -> None:
    """An electron and a muon with the same features have the same vector. The type vector of the model differs."""
    batch = toy_batch()
    electrons, muons = (batch.modalities[name].columns for name in ("el", "mu"))
    for name in ("pt", "eta", "phi"):
        muons[f"mu_{name}"] = electrons[f"el_{name}"].clone()

    embedder = _embedder(object_blocks=1)
    assert torch.equal(embedder._embed("el", batch), embedder._embed("mu", batch))
    assert embedder(batch).modality_ids.unique().tolist() == [0, 1, 2]


def test_two_values_in_one_bin_have_different_vectors() -> None:
    batch, moved = toy_batch(), toy_batch()
    moved.modalities["jet"].columns["jet_phi"] += 1e-3
    embedder = _embedder()
    phi = embedder.features["jet_phi"]
    assert isinstance(phi, BinTokens)
    before, after = (x.modalities["jet"].columns["jet_phi"] for x in (batch, moved))
    assert torch.equal(phi.tokens(before), phi.tokens(after))
    assert (embedder._embed("jet", batch) != embedder._embed("jet", moved)).any(dim=1).all()


def test_a_field_that_the_source_lacks_counts_like_nan() -> None:
    batch, lean = toy_batch(), toy_batch()
    for field in ("jet_ftag_quantile", "jet_eta"):
        del lean.modalities["jet"].columns[field]
        batch.modalities["jet"].columns[field] = torch.full((5,), NAN)

    embedder = _embedder(object_blocks=1)
    vectors = embedder._embed("jet", lean)
    assert vectors.isfinite().all()
    assert torch.equal(vectors, embedder._embed("jet", batch))


def test_the_objects_and_the_event_keep_their_places() -> None:
    """The objects are in the order of a `ParticleTransformer`, and the missing momentum is a side token."""
    embedder, batch = _embedder(), toy_batch()
    stream = embedder(batch)
    assert batch.combined is not None
    assert torch.equal(stream.cu_seqlens, batch.combined.cu_seqlens)

    rows = torch.cat([embedder._embed(name, batch) for name in ("el", "mu", "jet")])
    assert torch.equal(stream.tokens, rows[batch.combined.perm])

    assert stream.side is not None
    assert stream.side.slices == {"cls": (0, 1), "met": (1, 2)}
    assert torch.equal(stream.side.tokens[:, 1:], embedder._embed("met", batch))


def test_a_kind_without_continuous_features() -> None:
    cfg = tokens_config()
    cfg["objects"] = [{**cfg["objects"][1], "features": ["tag"]}]
    embedder = _embedder(cfg)
    tag = embedder.features["jet_tag"]
    assert isinstance(tag, CategoryTokens)
    vectors = embedder._embed("jet", toy_batch())
    assert torch.equal(vectors, tag.table(torch.tensor([3, 1, 0, 4, 2])))  # the tag 5 is the fifth category


def test_a_modality_has_to_fit_its_kind() -> None:
    """Jets need the packed layout, as in every `Composer`."""
    columns = {name: torch.zeros(3) for name in ("jet_pt", "jet_eta", "jet_phi", "jet_e", "jet_ftag_quantile")}
    batch = ModelInputs({**toy_batch().modalities, "jet": ModalityInputs(columns)}, toy_batch().combined)
    with pytest.raises(RuntimeError, match="'jet' is not packed"):
        _embedder()(batch)


@pytest.mark.parametrize("object_blocks", [0, 2])
def test_an_object_starts_as_the_sum_of_its_tokens(object_blocks: int) -> None:
    """The exact values add nothing at the start of a training, and the object blocks only a little."""
    torch.manual_seed(0)
    spec = TokenSpec.from_config(tokens_config())
    embedder = TokenEmbedder(spec, toy_codebook(), 32, add_cls=True, object_blocks=object_blocks)
    batch = toy_batch()

    expected = torch.zeros(5, 32)
    for feature, values in read_features(batch, spec.modalities["jet"], "jet").items():
        module = embedder.features[f"jet_{feature}"]
        assert isinstance(module, CategoryTokens | BinTokens)
        expected += module.table(module.tokens(values))

    vectors = embedder._embed("jet", batch)
    assert (vectors - expected).norm() <= (0.1 if object_blocks else 1e-6) * expected.norm()


def test_a_codebook_without_a_feature_raises() -> None:
    codebook = toy_codebook()
    with pytest.raises(KeyError, match="jet_tag"):
        TokenEmbedder(TokenSpec.from_config(tokens_config()), Codebook(codebook.edges, {}), 32, add_cls=True)
