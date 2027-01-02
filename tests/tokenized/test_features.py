"""Tests of the `tokens` block, and of the features that the kinds read from a batch."""

from collections.abc import Callable
from typing import Any

import pytest
import torch
from seesawml.models.tokenized.features import TokenSpec, mass_from_energy, read_features
from seesawml.training.batch import ModelInputs

from tests.tokenized.conftest import tokens_config


def test_every_modality_has_its_kind(spec: TokenSpec) -> None:
    assert [kind.name for kind in spec.kinds] == ["lep", "jet", "met"]
    assert {name: kind.name for name, kind in spec.modalities.items()} == {
        "el": "lep",
        "mu": "lep",
        "jet": "jet",
        "met": "met",
    }


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda cfg: cfg["objects"][0]["modalities"]["mu"].pop("eta"), "'mu' names no field for \\['eta'\\]"),
        (lambda cfg: cfg["objects"][1]["modalities"]["jet"].pop("energy"), "'jet' names no field for \\['energy'\\]"),
        (lambda cfg: cfg["objects"][1].update(features=[], categorical=[]), "needs `features`"),
        (lambda cfg: cfg["objects"][1].update(categorical=["charge"]), "every `categorical` feature"),
        (lambda cfg: cfg["objects"][1].update(name="lep"), "not unique"),
        (lambda cfg: cfg["objects"][2]["modalities"].update(el={"pt": "el_pt", "phi": "el_phi"}), "only one kind"),
        (lambda cfg: cfg["objects"][1].update(max_count=15), "Unknown keys in `tokens.objects`: \\['max_count'\\]"),
        (lambda cfg: cfg.update(frame="lep"), "Unknown keys in `tokens`: \\['frame'\\]"),
        (lambda cfg: cfg.update(alpha=1.5), "`tokens.alpha`"),
    ],
)
def test_a_wrong_tokens_block_raises(change: Callable[[dict[str, Any]], Any], message: str) -> None:
    cfg = tokens_config()
    change(cfg)
    with pytest.raises(ValueError, match=message):
        TokenSpec.from_config(cfg)


def test_the_features_of_a_modality(spec: TokenSpec, batch: ModelInputs) -> None:
    jets = read_features(batch, spec.modalities["jet"], "jet")
    assert list(jets) == ["tag", "pt", "eta", "phi", "m"]  # the energy is no feature
    assert all(values.dtype == torch.float32 for values in jets.values())
    assert jets["tag"].tolist() == [3, 1, 0, 5, 2]
    assert jets["pt"].tolist() == [100.0, 60.0, 45.0, 30.0, 25.0]
    assert jets["m"][0].item() == pytest.approx(41.166, abs=1e-3)

    assert read_features(batch, spec.modalities["met"], "met")["pt"].tolist() == [40.0, 20.0, 70.0]


def test_a_field_that_the_source_lacks_is_nan(spec: TokenSpec, batch: ModelInputs) -> None:
    """So is the mass, which needs the energy."""
    del batch.modalities["jet"].columns["jet_e"]
    del batch.modalities["jet"].columns["jet_ftag_quantile"]
    jets = read_features(batch, spec.modalities["jet"], "jet")
    assert {name: bool(values.isnan().all()) for name, values in jets.items()} == {
        "tag": True,
        "pt": False,
        "eta": False,
        "phi": False,
        "m": True,
    }


def test_an_energy_below_the_momentum_gives_no_mass() -> None:
    assert mass_from_energy(torch.tensor([1.0]), torch.tensor([10.0]), torch.tensor([0.0])).item() == 0.0
