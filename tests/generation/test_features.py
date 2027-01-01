"""Tests of the objects that ART turns into tokens: merging, sorting, the standard frame and the mass."""

import math
from collections.abc import Callable
from typing import Any

import pytest
import torch
from seesawml.models.autoregressive.generation.features import TokenSpec, event_features, mass_from_energy
from seesawml.training.batch import ModalityInputs, ModelInputs

from tests.generation.conftest import tokens_config, toy_batch


def test_spec_reads_the_kinds_in_order(spec: TokenSpec) -> None:
    assert [kind.name for kind in spec.kinds] == ["lep", "jet", "met"]
    assert [kind.max_count for kind in spec.kinds] == [2, 3, 1]
    assert spec.modalities == ["el", "mu", "jet", "met"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda cfg: cfg["objects"][0]["sources"][1].pop("eta"), "source 'mu' names no field"),
        (lambda cfg: cfg["objects"][1]["sources"][0].pop("energy"), "names no field for \\['energy'\\]"),
        (lambda cfg: cfg["objects"][1].update(features=[]), "needs `features`"),
        (lambda cfg: cfg["objects"][1].update(name="lep"), "not unique"),
        (lambda cfg: cfg["objects"][1]["sources"][0].update(modality="el"), "only one kind"),
        (lambda cfg: cfg["objects"][2].update(count_token=True), "no `count_token`"),
        (lambda cfg: cfg.update(frame="photon"), "`tokens.frame` must be"),
        (lambda cfg: cfg.update(frame="met"), "`tokens.frame` must be"),
        (lambda cfg: cfg.update(alpha=1.5), "`tokens.alpha`"),
    ],
)
def test_a_wrong_tokens_block_raises(change: Callable[[dict[str, Any]], Any], message: str) -> None:
    cfg = tokens_config()
    change(cfg)
    with pytest.raises(ValueError, match=message):
        TokenSpec.from_config(cfg)


def test_objects_are_merged_and_sorted_by_pt(spec: TokenSpec, batch: ModelInputs) -> None:
    tables = event_features([batch], spec)
    lep, jet = tables["lep"], tables["jet"]
    assert lep.values["pt"].tolist() == [[50.0, 30.0], [60.0, 20.0], [40.0, 35.0]]
    assert lep.values["type"].tolist() == [[0, 1], [1, 1], [0, 0]]
    assert lep.valid.all()
    assert jet.values["pt"].tolist() == [[100.0, 60.0, 0.0], [45.0, 30.0, 25.0], [0.0, 0.0, 0.0]]
    assert jet.values["tag"].tolist() == [[3, 1, 0], [0, 5, 2], [0, 0, 0]]
    assert jet.valid.tolist() == [[True, True, False], [True, True, True], [False, False, False]]
    assert jet.values["m"][0, 0].item() == pytest.approx(41.166, abs=1e-3)


def test_the_numbers_find_the_objects_in_the_packed_stream(spec: TokenSpec, batch: ModelInputs) -> None:
    assert batch.combined is not None
    columns = [batch.modalities[name].columns[f"{name}_pt"] for name in ("el", "mu", "jet")]
    packed = torch.cat(columns)[batch.combined.perm]

    tables = event_features([batch], spec)
    for name in ("lep", "jet"):
        table = tables[name]
        assert torch.equal(table.numbers >= 0, table.valid)
        rows = batch.combined.cu_seqlens[:-1].unsqueeze(1) + table.numbers
        assert torch.equal(packed[rows[table.valid]], table.values["pt"][table.valid])

    assert tables["met"].numbers.tolist() == [[-1], [-1], [-1]]


def test_the_standard_frame(spec: TokenSpec, batch: ModelInputs) -> None:
    tables = event_features([batch], spec)
    lep = tables["lep"]
    assert torch.allclose(lep.values["phi"][:, 0], torch.zeros(3))
    assert (lep.values["eta"][:, 0] >= 0).all()

    # the leading electron of the first event has eta < 0: the event is flipped, which changes the sign of an angle
    assert lep.values["phi"][0, 1].item() == pytest.approx(3.0)  # the muon was at -1.0 - 2.0
    assert lep.values["eta"][0, 1].item() == pytest.approx(-0.5)
    expected = torch.tensor([1.0, 3.5 - 2 * math.pi, -0.1])
    torch.testing.assert_close(tables["met"].values["phi"][:, 0], expected, atol=1e-6, rtol=0.0)


def test_an_event_without_a_lepton_keeps_its_frame(spec: TokenSpec) -> None:
    """A source without leptons has no modality for them."""
    batch = toy_batch(without=("el", "mu"))
    tables = event_features([batch], spec)
    assert not tables["lep"].valid.any()
    torch.testing.assert_close(tables["met"].values["phi"][:, 0], batch.modalities["met"].columns["metphi"])
    torch.testing.assert_close(tables["jet"].values["eta"][0], torch.tensor([0.2, -1.0, 0.0]))


def test_an_energy_below_the_momentum_gives_no_mass() -> None:
    assert mass_from_energy(torch.tensor([1.0]), torch.tensor([10.0]), torch.tensor([0.0])).item() == 0.0


def test_the_leading_objects_stay_when_there_are_too_many() -> None:
    spec = TokenSpec.from_config(tokens_config(max_jets=1))
    batch = toy_batch()
    batch.modalities["jet"].columns["jet_pt"][1] = 120.0  # the second jet of the first event now leads
    jet = event_features([batch], spec)["jet"]
    assert jet.values["pt"].tolist() == [[120.0], [45.0], [0.0]]
    assert jet.values["tag"].tolist() == [[1], [0], [0]]


def test_an_object_without_a_finite_pt_comes_last(spec: TokenSpec, batch: ModelInputs) -> None:
    batch.modalities["jet"].columns["jet_pt"][0] = float("nan")
    jet = event_features([batch], spec)["jet"]
    assert jet.valid[0].tolist() == [True, True, False]
    assert jet.values["pt"][0, 0].item() == 60.0
    assert jet.values["pt"][0, 1].isnan()


def test_several_batches_give_the_objects_of_each(spec: TokenSpec) -> None:
    batches = [toy_batch(), toy_batch([1, 0], without=("el", "mu")), toy_batch([2])]
    together = event_features(batches, spec)
    alone = [event_features([batch], spec) for batch in batches]
    for name, table in together.items():
        assert torch.equal(table.valid, torch.cat([tables[name].valid for tables in alone]))
        assert torch.equal(table.numbers, torch.cat([tables[name].numbers for tables in alone]))
        for feature, values in table.values.items():
            assert torch.equal(values, torch.cat([tables[name].values[feature] for tables in alone]))


def test_a_batch_that_does_not_fit_the_tokens_block_raises(spec: TokenSpec, batch: ModelInputs) -> None:
    with pytest.raises(RuntimeError, match="combined layout"):
        event_features([ModelInputs(batch.modalities)], spec)

    del batch.modalities["jet"].columns["jet_e"]
    with pytest.raises(KeyError, match="jet_e"):
        event_features([batch], spec)

    batch = toy_batch()
    batch.modalities["mu"] = ModalityInputs({name: torch.zeros(3) for name in ("mu_pt", "mu_eta", "mu_phi")})
    with pytest.raises(ValueError, match="'mu' has one row per event"):
        event_features([batch], spec)
