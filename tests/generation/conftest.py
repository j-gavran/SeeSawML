"""The `tokens` block and the events of the tests of ART: electrons and muons as one kind, jets and the missing momentum."""

from typing import Any

import numpy as np
import pytest
import torch
from seesawml.models.autoregressive.generation.features import TokenSpec
from seesawml.models.autoregressive.generation.tokenizer import Codebook
from seesawml.training.batch import ModalityInputs, ModelInputs

from tests.models.test_particle_transformer_varlen import combined_layout


def tokens_config(max_jets: int = 3) -> dict[str, Any]:
    """Return a `tokens` block with up to two leptons and `max_jets` jets."""
    return {
        "bins": 16,
        "alpha": 0.5,
        "frame": "lep",
        "objects": [
            {
                "name": "lep",
                "max_count": 2,
                "features": ["type", "pt", "eta", "phi"],
                "sources": [
                    {"modality": "el", "pt": "el_pt", "eta": "el_eta", "phi": "el_phi"},
                    {"modality": "mu", "pt": "mu_pt", "eta": "mu_eta", "phi": "mu_phi"},
                ],
            },
            {
                "name": "jet",
                "max_count": max_jets,
                "count_token": True,
                "features": ["tag", "pt", "eta", "phi", "m"],
                "categorical": ["tag"],
                "sources": [
                    {
                        "modality": "jet",
                        "pt": "jet_pt",
                        "eta": "jet_eta",
                        "phi": "jet_phi",
                        "energy": "jet_e",
                        "tag": "jet_ftag_quantile",
                    }
                ],
            },
            {
                "name": "met",
                "per_event": True,
                "features": ["pt", "phi"],
                "sources": [{"modality": "met", "pt": "met", "phi": "metphi"}],
            },
        ],
    }


def toy_codebook(bins: int = 16) -> Codebook:
    """Return bins of equal width for the `tokens` block."""
    ranges = {
        "lep_pt": (10.0, 100.0),
        "lep_eta": (-2.5, 2.5),
        "lep_phi": (-np.pi, np.pi),
        "jet_pt": (20.0, 200.0),
        "jet_eta": (-2.5, 2.5),
        "jet_phi": (-np.pi, np.pi),
        "jet_m": (0.0, 100.0),
        "met_pt": (0.0, 100.0),
        "met_phi": (-np.pi, np.pi),
    }
    edges = {name: np.linspace(low, high, bins + 1).tolist() for name, (low, high) in ranges.items()}
    return Codebook(edges=edges, categories={"jet_tag": [0, 1, 2, 3, 5], "n_jet": [0, 1, 2, 3]})


def toy_batch(events: list[int] | None = None, without: tuple[str, ...] = (), source_name: str = "a") -> ModelInputs:
    """Return the given ones of three events: e+mu with 2 jets, mu+mu with 3 jets, and e+e without jets.

    The batch has no columns for the modalities in `without`.
    """
    events = [0, 1, 2] if events is None else events
    lens = {"el": [1, 0, 2], "mu": [1, 2, 0], "jet": [2, 3, 0]}
    columns = {
        "el": {
            "el_pt": torch.tensor([50.0, 40.0, 35.0]),
            "el_eta": torch.tensor([-1.0, 0.3, 2.0]),
            "el_phi": torch.tensor([2.0, 0.1, -3.0]),
        },
        "mu": {
            "mu_pt": torch.tensor([30.0, 20.0, 60.0]),
            "mu_eta": torch.tensor([0.5, 1.1, -0.2]),
            "mu_phi": torch.tensor([-1.0, 0.4, 1.5]),
        },
        "jet": {
            "jet_pt": torch.tensor([100.0, 60.0, 45.0, 30.0, 25.0]),
            "jet_eta": torch.tensor([0.2, -1.0, 2.0, 0.1, 0.0]),
            "jet_phi": torch.tensor([0.5, -2.5, 1.0, 3.0, -0.3]),
            "jet_e": torch.tensor([110.0, 95.0, 170.0, 31.0, 26.0]),
            "jet_ftag_quantile": torch.tensor([3, 1, 0, 5, 2], dtype=torch.int8),
        },
        "met": {"met": torch.tensor([40.0, 20.0, 70.0]), "metphi": torch.tensor([1.0, -2.0, 0.0])},
    }

    modalities: dict[str, ModalityInputs] = {}
    for name, values in columns.items():
        if name in without:
            continue

        rows, cu_seqlens = list(events), None
        if name in lens:
            stop = np.cumsum(lens[name])
            rows = [row for event in events for row in range(stop[event] - lens[name][event], stop[event])]
            sizes = torch.tensor([0] + [lens[name][event] for event in events], dtype=torch.int32)
            cu_seqlens = sizes.cumsum(0, dtype=torch.int32)

        modalities[name] = ModalityInputs({key: column[rows] for key, column in values.items()}, cu_seqlens)

    return ModelInputs(modalities, combined_layout(modalities), source_name)


@pytest.fixture
def spec() -> TokenSpec:
    return TokenSpec.from_config(tokens_config())


@pytest.fixture
def batch() -> ModelInputs:
    return toy_batch()
