import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import awkward as ak
import numpy as np
import pytest
import torch
import uproot
from f9columnar.ml.collate import ModalitiesDict
from f9columnar.ml.inference_server import InferenceServer
from hist import Hist

import seesawml.training.train as train_module
from seesawml.analysis.processors import (
    AverageSameSignMassProcessor,
    FakeFactorAxis,
    FakeFactorHistogram,
    FakeFactorInput,
    FakeFactorProcessor,
    NominalFakeFactorModel,
    SameSignCutProcessor,
    ServedFakeFactor,
    SumFieldsProcessor,
    ZCandidatesProcessor,
)


def _pair(pt_1: float, pt_2: float, mass: float) -> tuple[list[float], list[float], list[float]]:
    """Two leptons at eta 0 with the given pT and pair mass: `m^2 = 2 pt_1 pt_2 (1 - cos(dphi))`."""
    dphi = float(np.arccos(1.0 - mass**2 / (2.0 * pt_1 * pt_2)))
    return [pt_1, pt_2], [0.0, 0.0], [0.0, dphi]


def _leptons(
    flavour: str, pt: list[list[float]], eta: list[list[float]], phi: list[list[float]], charge: list[list[int]]
) -> dict:
    return {f"{flavour}_pt": pt, f"{flavour}_eta": eta, f"{flavour}_phi": phi, f"{flavour}_charge": charge}


def test_sum_fields_adds_flat_and_jagged_fields() -> None:
    arrays = ak.Array(
        {
            "el_charge": [[1, 1], [-1], []],
            "tau_charge": [[1], [], [-1, -1]],
            "nelectrons": np.array([2, 1, 0]),
        }
    )

    charge = SumFieldsProcessor(["el_charge", "tau_charge"], "lep_charge", absolute=True).run(arrays)["arrays"]
    np.testing.assert_array_equal(charge["lep_charge"].to_numpy(), [3, 1, 2])

    signed = SumFieldsProcessor(["el_charge", "tau_charge"], "lep_charge").run(arrays)["arrays"]
    np.testing.assert_array_equal(signed["lep_charge"].to_numpy(), [3, -1, -2])

    count = SumFieldsProcessor(["nelectrons", "el_charge"], "total").run(arrays)["arrays"]
    np.testing.assert_array_equal(count["total"].to_numpy(), [4, 0, 0])


def test_sum_fields_names_a_missing_field() -> None:
    with pytest.raises(RuntimeError, match="no \\['mu_charge'\\]"):
        SumFieldsProcessor(["mu_charge"], "lep_charge").run(ak.Array({"el_charge": [[1]]}))

    with pytest.raises(ValueError, match="`fields` is empty"):
        SumFieldsProcessor([], "lep_charge")


@pytest.mark.parametrize(
    ("charges", "kept"),
    [
        # 2L: the same-sign pairs only
        ([1, 1], True),
        ([-1, -1], True),
        ([1, -1], False),
        # 3L: two of one sign and one of the other, not all three of one sign
        ([1, 1, -1], True),
        ([-1, 1, -1], True),
        ([1, 1, 1], False),
        # 4L: two of each sign
        ([1, -1, 1, -1], True),
        ([1, 1, 1, -1], False),
        ([-1, -1, -1, -1], False),
        # one lepton has no pair, five leptons have three of one sign
        ([1], False),
        ([1, 1, -1, -1, 1], False),
    ],
)
def test_same_sign_cut_keeps_the_charges_of_a_doubly_charged_higgs_pair(charges: list[int], kept: bool) -> None:
    arrays = ak.Array({"el_charge": [charges]})

    out = SameSignCutProcessor(["el"]).run(arrays)["arrays"]

    assert len(out) == int(kept)


def test_same_sign_cut_counts_the_leptons_of_every_flavour_and_type() -> None:
    arrays = ak.Array(
        {
            # e+ mu+ (SS), e+ tau- with an invalid tau+ (OS), e- mu- tau+ with a loose tau (3L), e+ e+ with no muon
            "el_charge": [[1], [1], [-1], [1, 1]],
            "el_type": [[2], [2], [2], [2, 2]],
            "mu_charge": [[1], [], [-1], []],
            "mu_type": [[2], [], [2], []],
            "tau_charge": [[], [-1, 1], [1], []],
            "tau_type": [[], [2, 0], [1], []],
            "eventNumber": np.array([10, 11, 12, 13]),
        }
    )

    out = SameSignCutProcessor(["el", "mu", "tau"], lepton_types=[1, 2]).run(arrays)["arrays"]
    np.testing.assert_array_equal(out["eventNumber"].to_numpy(), [10, 12, 13])

    # without the types, the invalid tau+ counts too and makes the second event e+ tau- tau+
    out = SameSignCutProcessor(["el", "mu", "tau"]).run(arrays)["arrays"]
    np.testing.assert_array_equal(out["eventNumber"].to_numpy(), [10, 11, 12, 13])


def test_same_sign_cut_handles_an_empty_chunk() -> None:
    arrays = ak.Array({"el_charge": [[1, 1]], "el_type": [[2, 2]]})[:0]

    out = SameSignCutProcessor(["el"], lepton_types=[2]).run(arrays)["arrays"]

    assert len(out) == 0


def test_same_sign_cut_refuses_bad_settings() -> None:
    with pytest.raises(ValueError, match="`flavours` is empty"):
        SameSignCutProcessor([])

    with pytest.raises(ValueError, match="`lepton_types` is empty"):
        SameSignCutProcessor(["el"], lepton_types=[])

    with pytest.raises(RuntimeError, match="el_type"):
        SameSignCutProcessor(["el"], lepton_types=[2]).run(ak.Array({"el_charge": [[1, 1]]}))


def test_z_candidates_count_same_flavour_pairs_in_the_window() -> None:
    # pT in MeV and the window in GeV, the masses lie on both sides of each edge of [71, 111)
    masses = [91.0, 70.5, 71.5, 110.5, 111.5]
    pt, eta, phi, charge = [], [], [], []
    for mass in masses:
        pair_pt, pair_eta, pair_phi = _pair(100.0, 100.0, mass)
        pt.append([value * 1.0e3 for value in pair_pt])
        eta.append(pair_eta)
        phi.append(pair_phi)
        charge.append([1, -1])

    no_muons: list[list[float]] = [[] for _ in masses]
    no_charges: list[list[int]] = [[] for _ in masses]
    muons = _leptons("mu", no_muons, no_muons, no_muons, no_charges)
    arrays = ak.Array({**_leptons("el", pt, eta, phi, charge), **muons})

    out = ZCandidatesProcessor(["el", "mu"], [71.0, 111.0], unit_factor=1.0e-3).run(arrays)["arrays"]

    np.testing.assert_array_equal(out["nzbosonslep"].to_numpy(), [1, 0, 1, 1, 0])


def test_z_candidates_count_same_sign_pairs_only_for_the_named_flavours() -> None:
    pt, eta, phi = _pair(50.0, 45.0, 91.0)
    same_sign = [[1, 1]]
    arrays = ak.Array(
        {**_leptons("el", [pt], [eta], [phi], same_sign), **_leptons("mu", [pt], [eta], [phi], same_sign)}
    )

    out = ZCandidatesProcessor(["el", "mu"], [71.0, 111.0], same_sign_flavours=["el"]).run(arrays)["arrays"]

    # the same-sign ee pair counts, the same-sign mumu pair does not
    np.testing.assert_array_equal(out["nzbosonslep"].to_numpy(), [1])


def test_z_candidates_let_one_lepton_be_in_several_pairs() -> None:
    # three electrons at eta 0: the first one is at m = 91 with both others, the other two are close together
    dphi = float(np.arccos(1.0 - 91.0**2 / (2.0 * 50.0 * 50.0)))
    arrays = ak.Array(
        {
            **_leptons("el", [[50.0, 50.0, 50.0]], [[0.0, 0.0, 0.0]], [[0.0, dphi, -dphi]], [[1, -1, -1]]),
        }
    )

    out = ZCandidatesProcessor(["el"], [71.0, 111.0]).run(arrays)["arrays"]

    np.testing.assert_array_equal(out["nzbosonslep"].to_numpy(), [2])


def test_z_candidates_handle_events_with_no_leptons() -> None:
    arrays = ak.Array(_leptons("el", [[], [50.0]], [[], [0.0]], [[], [0.0]], [[], [1]]))

    out = ZCandidatesProcessor(["el"], [71.0, 111.0]).run(arrays)["arrays"]

    np.testing.assert_array_equal(out["nzbosonslep"].to_numpy(), [0, 0])


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"flavours": [], "mass_window": [71.0, 111.0]}, "`flavours` is empty"),
        ({"flavours": ["el"], "mass_window": [111.0, 71.0]}, "low < high"),
        ({"flavours": ["el"], "mass_window": [71.0]}, "low < high"),
        ({"flavours": ["el"], "mass_window": [71.0, 111.0], "same_sign_flavours": ["mu"]}, "is not in"),
    ],
)
def test_z_candidates_refuse_bad_settings(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ZCandidatesProcessor(**kwargs)


def test_z_candidates_name_a_missing_field() -> None:
    arrays = ak.Array({"el_pt": [[50.0]], "el_eta": [[0.0]], "el_phi": [[0.0]]})

    with pytest.raises(RuntimeError, match="el_charge"):
        ZCandidatesProcessor(["el"], [71.0, 111.0]).run(arrays)


def test_average_same_sign_mass_takes_the_mean_of_the_same_sign_pairs() -> None:
    # a ++-- event with an e+ e+ pair at 300 GeV and a mu- tau- pair at 500 GeV, the pT in MeV: a pair can mix the
    # flavours, and the opposite-sign pairs do not count
    el_pt, el_eta, el_phi = _pair(200.0, 200.0, 300.0)
    pt, eta, phi = _pair(400.0, 400.0, 500.0)
    arrays = ak.Array(
        {
            **_leptons("el", [[el_pt[0] * 1.0e3, el_pt[1] * 1.0e3]], [el_eta], [el_phi], [[1, 1]]),
            **_leptons("mu", [[pt[0] * 1.0e3]], [[eta[0]]], [[phi[0]]], [[-1]]),
            **_leptons("tau", [[pt[1] * 1.0e3]], [[eta[1]]], [[phi[1]]], [[-1]]),
        }
    )

    out = AverageSameSignMassProcessor(["el", "mu", "tau"], unit_factor=1.0e-3).run(arrays)["arrays"]

    np.testing.assert_allclose(out["mavgSS"].to_numpy(), [400.0])


def test_average_same_sign_mass_is_undefined_without_a_same_sign_pair() -> None:
    # an opposite-sign pair, a single lepton and no leptons
    arrays = ak.Array(
        _leptons("el", [[50.0, 50.0], [50.0], []], [[0.0, 0.0], [0.0], []], [[0.0, 1.0], [0.0], []], [[1, -1], [1], []])
    )

    out = AverageSameSignMassProcessor(["el"]).run(arrays)["arrays"]

    np.testing.assert_array_equal(out["mavgSS"].to_numpy(), [-np.inf, -np.inf, -np.inf])


def test_average_same_sign_mass_refuses_bad_settings() -> None:
    with pytest.raises(ValueError, match="`flavours` is empty"):
        AverageSameSignMassProcessor([])

    with pytest.raises(RuntimeError, match="el_charge"):
        AverageSameSignMassProcessor(["el"]).run(ak.Array({"el_pt": [[50.0]], "el_eta": [[0.0]], "el_phi": [[0.0]]}))


@pytest.fixture
def fake_factor_file(tmp_path: Path) -> str:
    """Electron fake factors in (pT, |eta|) and tau fake factors in (pT, MET), the value of bin (i, j) is unique.

    The Run 3 electron fake factors are those of Run 2 plus 100.
    """
    electrons = Hist.new.Var([10.0, 20.0, 40.0], name="pt").Var([0.0, 1.5, 2.5], name="eta").Double()
    electrons_run3 = Hist.new.Var([10.0, 20.0, 40.0], name="pt").Var([0.0, 1.5, 2.5], name="eta").Double()
    taus = Hist.new.Var([20.0, 40.0, 1000.0], name="pt").Var([0.0, 50.0, 1000.0], name="met").Double()

    # the flow bins too: index 0 is below the axis and index 3 above it
    for i in range(4):
        for j in range(4):
            electrons.view(flow=True)[i, j] = 10.0 * i + j
            electrons_run3.view(flow=True)[i, j] = 100.0 + 10.0 * i + j
            taus.view(flow=True)[i, j] = i + j / 10.0

    path = tmp_path / "ff.root"
    with uproot.recreate(path) as root_file:
        root_file["Run2/e/FF"] = electrons
        root_file["Run3/e/FF"] = electrons_run3
        root_file["t/FF"] = taus

    return str(path)


def _fake_factor_processor(file: str, **changes: Any) -> FakeFactorProcessor:
    kwargs: dict[str, Any] = {
        "file": file,
        "fake_factors": {
            "el": {
                "histogram": "Run2/e/FF",
                "axes": [
                    {"field": "el_pt", "unit_factor": 1.0e-3, "clip": [False, True]},
                    {"field": "el_eta", "absolute": True},
                ],
            },
            "tau": {
                "histogram": "t/FF",
                "axes": [{"field": "tau_pt", "unit_factor": 1.0e-3}, {"field": "met_pt", "unit_factor": 1.0e-3}],
            },
        },
        "meta_samples": {"tau_fakes": ["tau"], "fakes": ["el"]},
        "subtracted_samples": ["ttZ"],
        "weight_field": "w",
        "mc_weight_fields": ["weight_mc", "weight_luminosity"],
    }
    kwargs.update(changes)
    return FakeFactorProcessor(**kwargs)


def _fake_events() -> ak.Array:
    """Four events: tight only, one loose electron, two loose electrons, a loose electron and a loose tau."""
    return ak.Array(
        {
            # pT in MeV, the loose electrons have the fake factors 11, 11 and 22
            "el_pt": [[50.0e3], [15.0e3, 50.0e3], [15.0e3, 30.0e3], [15.0e3]],
            "el_eta": [[0.5], [-0.5, 0.5], [0.5, -2.0], [0.5]],
            "el_type": [[2], [1, 2], [1, 1], [1]],
            # the loose tau at pT 30 GeV and MET 60 GeV has the fake factor 1.2
            "tau_pt": [[], [], [], [30.0e3]],
            "tau_type": [[], [], [], [1]],
            "met_pt": np.array([60.0e3, 60.0e3, 60.0e3, 60.0e3]),
            "w": np.array([2.0, 3.0, 4.0, 5.0]),
            "weight_mc": np.array([1.0, 2.0, 1.0, 1.0]),
            "weight_luminosity": np.array([0.5, 0.5, 0.5, 0.5]),
        }
    )


def test_fake_factor_lookup_follows_root_find_bin_and_clips_to_the_bin_centre(fake_factor_file: str) -> None:
    histogram = FakeFactorHistogram(
        fake_factor_file,
        "Run2/e/FF",
        [{"field": "el_pt", "clip": [False, True]}, {"field": "el_eta"}],
    )

    # a bin is [low, high), a pT of 100 is clipped to the centre of the last bin, a pT of 5 reads the underflow bin
    pt = np.array([15.0, 20.0, 100.0, 5.0])
    eta = np.array([0.5, 1.5, 0.5, 0.5])

    np.testing.assert_allclose(histogram.lookup([pt, eta]), [11.0, 22.0, 21.0, 1.0])

    clipped = FakeFactorHistogram(
        fake_factor_file, "Run2/e/FF", [{"field": "el_pt", "clip": [True, True]}, {"field": "el_eta"}]
    )
    np.testing.assert_allclose(clipped.lookup([np.array([5.0]), np.array([0.5])]), [11.0])


@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        # data: -prod(-FF), the tight event keeps its weight
        ("data", [2.0, 11.0, -242.0, -13.2]),
        # a subtracted MC sample: +B prod(-FF) with B = weight_mc * weight_luminosity
        ("ttZ", [2.0, -11.0, 121.0, 6.6]),
        # another MC sample: its fake events do not enter the meta samples
        ("Wjets", [2.0, 0.0, 0.0, 0.0]),
    ],
)
def test_fake_factor_weights_give_data_minus_prompt_mc(
    fake_factor_file: str, sample: str, expected: list[float]
) -> None:
    processor = _fake_factor_processor(fake_factor_file)
    processor.reports = {"file": f"/ntuples/{sample}.Nominal.root"}

    out = processor.run(_fake_events())["arrays"]

    np.testing.assert_allclose(out["w"].to_numpy(), expected)


def test_a_missing_mc_weight_takes_its_value(fake_factor_file: str) -> None:
    """The Run 3 ntuples have no weight_beamspot: it stands in as its value, and a field without a value still raises."""
    events = _fake_events()
    processor = _fake_factor_processor(
        fake_factor_file,
        mc_weight_fields=["weight_mc", "weight_luminosity", "weight_beamspot"],
        missing_weights={"weight_beamspot": 2.0},
    )
    processor.reports = {"file": "/ntuples/ttZ.Nominal.root"}

    out = processor.run(events)["arrays"]
    np.testing.assert_allclose(out["w"].to_numpy(), [2.0, -22.0, 242.0, 13.2])

    # a file that holds the field reads it
    with_field = ak.with_field(events, np.full(len(events), 0.5), "weight_beamspot")
    out = processor.run(with_field)["arrays"]
    np.testing.assert_allclose(out["w"].to_numpy(), [2.0, -5.5, 60.5, 3.3])

    processor = _fake_factor_processor(fake_factor_file, mc_weight_fields=["weight_mc", "weight_beamspot"])
    processor.reports = {"file": "/ntuples/ttZ.Nominal.root"}
    with pytest.raises(RuntimeError, match="no \\['weight_beamspot'\\]"):
        processor.run(events)


def test_a_missing_weight_must_be_a_mc_weight_field(fake_factor_file: str) -> None:
    with pytest.raises(ValueError, match="'weight_beamspot', which is not in mc_weight_fields"):
        _fake_factor_processor(fake_factor_file, missing_weights={"weight_beamspot": 1.0})


def test_a_fake_event_goes_to_the_first_meta_sample_of_its_loose_flavours(fake_factor_file: str) -> None:
    processor = _fake_factor_processor(fake_factor_file)
    processor.reports = {"file": "/ntuples/data.Nominal.root"}

    out = processor.run(_fake_events())["arrays"]

    # the last event has a loose electron and a loose tau, tau_fakes comes first
    np.testing.assert_array_equal(out["tau_fakes"].to_numpy(), [False, False, False, True])
    np.testing.assert_array_equal(out["fakes"].to_numpy(), [False, True, True, False])


def _run_period_processor(file: str, run_periods: dict[str, int]) -> FakeFactorProcessor:
    return _fake_factor_processor(
        file,
        fake_factors={
            "el": {"histogram": "e/FF", "axes": [{"field": "el_pt", "unit_factor": 1.0e-3}, {"field": "el_eta"}]}
        },
        meta_samples={"fakes": ["el"]},
        run_field="run",
        run_periods=run_periods,
    )


def test_an_event_takes_the_fake_factors_of_its_run_period(fake_factor_file: str) -> None:
    # the periods in any order, a period starts at its first run
    processor = _run_period_processor(fake_factor_file, {"Run3": 400000, "Run2": 0})
    processor.reports = {"file": "/ntuples/data.Nominal.root"}

    events = ak.Array(
        {
            "el_pt": [[15.0e3], [15.0e3], [30.0e3, 15.0e3]],
            "el_eta": [[0.5], [0.5], [2.0, 0.5]],
            "el_type": [[1], [1], [1, 1]],
            "run": np.array([364292, 400000, 276262], dtype=np.uint32),
            "w": np.array([1.0, 1.0, 1.0]),
        }
    )
    out = processor.run(events)["arrays"]

    # data: -prod(-FF), the Run 3 fake factor is 111 and the Run 2 ones are 11 and 22
    np.testing.assert_allclose(out["w"].to_numpy(), [11.0, 111.0, -242.0])


def test_a_run_before_the_first_period_has_no_fake_factors(fake_factor_file: str) -> None:
    processor = _run_period_processor(fake_factor_file, {"Run2": 276262, "Run3": 400000})
    processor.reports = {"file": "/ntuples/data.Nominal.root"}

    events = ak.Array({"el_pt": [[15.0e3]], "el_eta": [[0.5]], "el_type": [[1]], "run": [0], "w": [1.0]})
    with pytest.raises(ValueError, match="run 0 is before the first run period"):
        processor.run(events)


def test_fake_factors_handle_an_empty_chunk(fake_factor_file: str) -> None:
    processor = _fake_factor_processor(fake_factor_file)
    processor.reports = {"file": "/ntuples/ttZ.Nominal.root"}

    out = processor.run(_fake_events()[:0])["arrays"]

    assert len(out["w"]) == 0
    assert len(out["fakes"]) == 0


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        ({"meta_samples": {"fakes": ["el", "mu"]}}, ValueError, "names 'mu'"),
        ({"meta_samples": {"fakes": ["el"]}}, ValueError, "Give every flavour a meta sample"),
        (
            {"fake_factors": {"el": {"histogram": "Run2/m/FF", "axes": []}}, "meta_samples": {"fakes": ["el"]}},
            KeyError,
            "no histogram 'Run2/m/FF'",
        ),
        (
            {
                "fake_factors": {"el": {"histogram": "Run2/e/FF", "axes": [{"field": "el_pt"}]}},
                "meta_samples": {"fakes": ["el"]},
            },
            ValueError,
            "has 2 axes, but 1 are configured",
        ),
        ({"run_field": "run"}, ValueError, "Give both"),
        ({"run_periods": {"Run2": 0}}, ValueError, "Give both"),
        (
            {
                "fake_factors": {"el": {"histogram": "e/FF", "axes": [{"field": "el_pt"}, {"field": "el_eta"}]}},
                "meta_samples": {"fakes": ["el"]},
                "run_field": "run",
                "run_periods": {"Run2": 0, "Run4": 500000},
            },
            KeyError,
            "no histogram 'Run4/e/FF'",
        ),
    ],
)
def test_fake_factors_refuse_bad_settings(
    fake_factor_file: str, changes: dict[str, Any], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        _fake_factor_processor(fake_factor_file, **changes)


def test_a_fake_factor_axis_wants_two_clip_flags() -> None:
    with pytest.raises(ValueError, match="give \\[low, high\\] booleans"):
        FakeFactorAxis("el_pt", clip=[True])


def test_a_fake_factor_input_fills_what_is_not_finite() -> None:
    arrays = ak.Array({"ptj1": [50.0, -np.inf, 30.0]})
    loose = ak.Array([[True], [True], [True]])

    assert FakeFactorInput("ptj1", fill=0.0).values(arrays, loose).tolist() == [50.0, 0.0, 30.0]


# the fields of an nnsf tau model: the probe tau, in GeV, and one event field
TAU_MODEL_FIELDS = ["tau_pt", "tau_abs_eta", "tau_nTracks", "met"]

# the arrays of the analysis: jagged taus in MeV, the MET in GeV
TAU_INPUTS = {
    "tau_pt": {"field": "tau_pt", "unit_factor": 1.0e-3},
    "tau_abs_eta": {"field": "tau_eta", "absolute": True},
}


class FakeFactorBackbone(torch.nn.Module):
    """A backbone with the `fake_factor` of nnsf: `F = 0.01 pt + |eta| + n_tracks / 10 + met / 1000`, two channels."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[dict[str, dict[str, torch.Tensor]], str | None]] = []

    def fake_factor(self, batch: dict[str, dict[str, torch.Tensor]], source_name: str | None = None) -> torch.Tensor:
        self.calls.append((batch, source_name))

        fields = batch["events"]
        nominal = (
            0.01 * fields["tau_pt"] + fields["tau_abs_eta"] + fields["tau_nTracks"] / 10.0 + fields["met"] / 1000.0
        )

        # the second channel stands for a bootstrap resample, the processor reads channel 0
        return torch.stack([nominal, 2.0 * nominal])


def _checkpoint(backbone: torch.nn.Module, sources: list[str] | None = None) -> SimpleNamespace:
    training_sources = []
    for name in sources or ["probe"]:
        training_sources.append({"name": name, "collate": {"modalities": {"events": TAU_MODEL_FIELDS}}})

    # the kinds of the fields, which decide the dtypes the processor hands the model
    fields = [
        {"name": field, "kind": "categorical" if field == "tau_nTracks" else "continuous"} for field in TAU_MODEL_FIELDS
    ]
    model_conf = {"embedders": {"events": {"fields": fields}}}

    return SimpleNamespace(
        model=backbone, hparams={"sources_conf": {"sources": training_sources}, "model_conf": model_conf}
    )


@pytest.fixture
def tau_backbone(monkeypatch: pytest.MonkeyPatch) -> FakeFactorBackbone:
    backbone = FakeFactorBackbone()

    def load_checkpoint(path: str, disable_compile: bool, disable_trackers: bool) -> SimpleNamespace:
        return _checkpoint(backbone)

    monkeypatch.setattr(train_module, "load_checkpoint", load_checkpoint)
    return backbone


def _tau_events() -> ak.Array:
    """Three events: one loose tau, a tight and a loose tau, no tau."""
    return ak.Array(
        {
            "tau_pt": [[30.0e3], [80.0e3, 50.0e3], []],
            "tau_eta": [[-1.0], [0.5, 2.0], []],
            "tau_nTracks": [[1], [3, 3], []],
            "tau_type": [[1], [2, 1], []],
            "met": np.array([100.0, 200.0, 300.0]),
            "w": np.array([1.0, 1.0, 1.0]),
        }
    )


class ModelServer:
    """Stands in for the inference server: runs the served models in the test process, as the server does."""

    def __init__(self, models: dict[str, torch.nn.Module]) -> None:
        self.models = models
        self.calls: list[tuple[str, str]] = []

    def infer(self, batch: dict[str, dict[str, torch.Tensor]], model_key: str, source_name: str) -> np.ndarray:
        self.calls.append((model_key, source_name))

        with torch.inference_mode():
            return self.models[model_key](batch, source_name=source_name).float().numpy()


def _tau_model() -> tuple[NominalFakeFactorModel, ModelServer]:
    model = NominalFakeFactorModel("tau.ckpt", model_key="ff_tau", inputs=TAU_INPUTS)
    return model, ModelServer({"ff_tau": model.served_model()})


def _tau_processor() -> FakeFactorProcessor:
    return FakeFactorProcessor(
        fake_factors={"tau": {"model": "tau.ckpt", "inputs": TAU_INPUTS}},
        meta_samples={"tau_fakes": ["tau"]},
        subtracted_samples=[],
        weight_field="w",
    )


def test_a_fake_factor_model_reads_one_value_per_loose_object(tau_backbone: FakeFactorBackbone) -> None:
    model, server = _tau_model()
    arrays = _tau_events()

    factors = model.fake_factors(arrays, arrays["tau_type"] == 1, server)  # type: ignore[arg-type]

    # the loose taus: (30 GeV, 1.0, 1 track, MET 100) and (50 GeV, 2.0, 3 tracks, MET 200)
    np.testing.assert_allclose(factors, [0.3 + 1.0 + 0.1 + 0.1, 0.5 + 2.0 + 0.3 + 0.2], rtol=1e-6)

    assert server.calls == [("ff_tau", "probe")]

    batch, _ = tau_backbone.calls[0]
    assert list(batch["events"]) == TAU_MODEL_FIELDS
    assert batch["events"]["tau_pt"].dtype == torch.float32
    assert batch["events"]["tau_nTracks"].dtype == torch.int64


class ObjectFakeFactorBackbone(torch.nn.Module):
    """A model of objects: `F = el_pt / 1e4 + the summed pT of the jets / 1e5 + met / 1000`, one channel."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict[str, dict[str, torch.Tensor]]] = []

    def fake_factor(self, batch: dict[str, dict[str, torch.Tensor]], source_name: str | None = None) -> torch.Tensor:
        del source_name
        self.calls.append(batch)

        jets, el_pt = batch["jet"], batch["el"]["el_pt"]
        if "cu_seqlens" in jets:
            # varlen: the jets of the events one after the other
            lengths = jets["cu_seqlens"].diff().long()
            event = torch.repeat_interleave(torch.arange(len(lengths)), lengths)
            jet_pt = torch.zeros(len(lengths)).index_add_(0, event, jets["jet_pt"])
        else:
            jet_pt = (jets["jet_pt"] * jets["valid"]).sum(dim=1)
            el_pt = el_pt[:, 0]

        nominal = el_pt / 1.0e4 + jet_pt / 1.0e5 + batch["events"]["met"] / 1000.0
        return nominal.unsqueeze(0)


@pytest.mark.parametrize("layout", ["padding", "varlen"])
def test_a_model_of_objects_reads_the_loose_object_and_the_objects_of_its_event(
    layout: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    backbone = ObjectFakeFactorBackbone()
    modalities = {"events": ["met"], "el": ["el_pt"], "jet": ["jet_pt"]}
    model_conf = {
        "embedders": {
            "events": {"kind": "event", "fields": [{"name": "met", "kind": "continuous"}]},
            "el": {"kind": "particle", "fields": [{"name": "el_pt", "kind": "continuous"}]},
            "jet": {"kind": "particle", "fields": [{"name": "jet_pt", "kind": "continuous"}]},
        },
        "composer": {"expected_max_tokens": {"el": 1, "jet": 2}},
    }

    def load_checkpoint(path: str, disable_compile: bool, disable_trackers: bool) -> SimpleNamespace:
        collate = {"modalities": modalities, "layout": layout, "max_lengths": {"el": 1, "jet": 2}}
        sources = [{"name": "probe", "collate": collate}]
        return SimpleNamespace(model=backbone, hparams={"sources_conf": {"sources": sources}, "model_conf": model_conf})

    monkeypatch.setattr(train_module, "load_checkpoint", load_checkpoint)

    with pytest.raises(ValueError, match="set `probe`"):
        NominalFakeFactorModel("el.ckpt", model_key="ff_el")

    model = NominalFakeFactorModel("el.ckpt", model_key="ff_el", probe="el")
    server = ModelServer({"ff_el": model.served_model()})

    # event 0: a loose electron, three jets; event 1: two loose electrons, one jet; event 2: a tight electron
    arrays = ak.Array(
        {
            "el_pt": [[20.0e3], [30.0e3, 40.0e3], [50.0e3]],
            "el_type": [[1], [1, 1], [2]],
            "jet_pt": [[100.0e3, 50.0e3, 10.0e3], [70.0e3], []],
            "met": np.array([100.0, 200.0, 300.0]),
        }
    )
    factors = model.fake_factors(arrays, arrays["el_type"] == 1, server)  # type: ignore[arg-type]

    # the two leading jets of event 0, as the model was trained on ten; both electrons of event 1 see its one jet
    np.testing.assert_allclose(factors, [2.0 + 1.5 + 0.1, 3.0 + 0.7 + 0.2, 4.0 + 0.7 + 0.2], rtol=1e-6)

    # the layout of the training
    batch = backbone.calls[0]
    if layout == "padding":
        assert batch["el"]["el_pt"].shape == (3, 1)
        assert batch["el"]["valid"].all()
        assert batch["jet"]["valid"].tolist() == [[True, True], [True, False], [True, False]]
    else:
        assert batch["el"]["cu_seqlens"].tolist() == [0, 1, 2, 3]
        assert batch["jet"]["cu_seqlens"].tolist() == [0, 2, 3, 4]
        assert batch["jet"]["jet_pt"].tolist() == [100.0e3, 50.0e3, 70.0e3, 70.0e3]
        assert batch["metadata"]["combined_cu_seqlens"].tolist() == [0, 3, 5, 7]


def test_a_fake_factor_model_skips_a_chunk_with_no_loose_object(tau_backbone: FakeFactorBackbone) -> None:
    model, server = _tau_model()
    arrays = _tau_events()

    factors = model.fake_factors(arrays, arrays["tau_type"] == 3, server)  # type: ignore[arg-type]

    assert len(factors) == 0
    assert server.calls == []


def test_the_processor_weights_fake_events_with_the_served_models(tau_backbone: FakeFactorBackbone) -> None:
    processor = _tau_processor()

    # the server holds the models under `<processor name>_<flavour>`
    models = processor.served_models()
    assert list(models) == ["fakeFactorProcessor_tau"]

    # the dataloader workers run a pickled copy of the processor, the graph gives it the server
    worker_copy = pickle.loads(pickle.dumps(processor))
    worker_copy.inference_server = ModelServer(models)
    worker_copy.reports = {"file": "/ntuples/data.Nominal.root"}

    out = worker_copy.run(_tau_events())["arrays"]

    # data: -prod(-F) over the loose taus, one per fake event, the event with no tau keeps its weight
    np.testing.assert_allclose(out["w"].to_numpy(), [1.5, 3.0, 1.0], rtol=1e-6)
    np.testing.assert_array_equal(out["tau_fakes"].to_numpy(), [True, True, False])


def test_the_fake_factor_models_need_the_server(tau_backbone: FakeFactorBackbone) -> None:
    processor = _tau_processor()
    processor.reports = {"file": "/ntuples/data.Nominal.root"}

    with pytest.raises(RuntimeError, match="run on the inference server"):
        processor.run(_tau_events())


def test_the_root_fake_factors_serve_no_model(fake_factor_file: str) -> None:
    assert _fake_factor_processor(fake_factor_file).served_models() == {}


class LinearFakeFactor(torch.nn.Module):
    """A backbone whose `fake_factor` is a matrix product, which an autocast runs in the autocast type."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(1, 2)

    def fake_factor(self, batch: dict[str, dict[str, torch.Tensor]], source_name: str | None = None) -> torch.Tensor:
        return self.linear(batch["events"]["x"].unsqueeze(1)).T


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the server autocasts on CUDA only")
def test_a_served_fake_factor_runs_in_float32_under_the_autocast_of_the_server() -> None:
    backbone = LinearFakeFactor()
    batch = {"events": {"x": torch.linspace(0.1, 10.0, 64)}}

    with torch.inference_mode():
        expected = backbone.fake_factor(batch).numpy()

    # the collated batch: the columns, the layout and the metadata of each modality
    modalities: ModalitiesDict = {"events": (batch["events"], {}, {})}

    # the server autocasts the requests to the bf16 of the classifier, CUDA starts in the server process only
    server = InferenceServer(
        models={"ff_el": ServedFakeFactor(backbone)},
        devices=["cuda:0"],
        to_numpy=True,
        server_id="test_fake_factor_precision",
        multiprocessing_context="forkserver",
        autocast_dtype=torch.bfloat16,
    )
    server.start()
    try:
        served = server.infer(modalities, model_key="ff_el", source_name="probe")
    finally:
        server.shutdown()

    # bf16 keeps 8 bits of mantissa, a relative error of about 4e-3, the float32 run agrees to far better
    np.testing.assert_allclose(served, expected, rtol=1e-5)


@pytest.mark.parametrize(
    ("fake_factors", "file", "message"),
    [
        ({"tau": {"model": "tau.ckpt"}}, "ff.root", "has a model, but the processor reads the histograms"),
        ({"tau": {"histogram": "t/FF", "axes": []}}, None, "has no model and the processor has no `file`"),
    ],
)
def test_the_fake_factors_come_from_the_file_or_the_models_not_both(
    tau_backbone: FakeFactorBackbone, fake_factors: dict[str, Any], file: str | None, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        FakeFactorProcessor(
            fake_factors=fake_factors,
            meta_samples={"tau_fakes": ["tau"]},
            subtracted_samples=[],
            weight_field="w",
            file=file,
        )


def test_the_fake_factor_models_have_no_run_periods(tau_backbone: FakeFactorBackbone) -> None:
    with pytest.raises(ValueError, match="the fake-factor models have no run periods"):
        FakeFactorProcessor(
            fake_factors={"tau": {"model": "tau.ckpt"}},
            meta_samples={"tau_fakes": ["tau"]},
            subtracted_samples=[],
            weight_field="w",
            run_field="run",
            run_periods={"Run2": 0},
        )


def test_a_fake_factor_model_refuses_inputs_it_does_not_read(tau_backbone: FakeFactorBackbone) -> None:
    with pytest.raises(ValueError, match="`inputs` names \\['tau_phi'\\]"):
        NominalFakeFactorModel("tau.ckpt", model_key="ff_tau", inputs={"tau_phi": {"field": "tau_phi"}})


def test_a_fake_factor_model_needs_its_source(monkeypatch: pytest.MonkeyPatch) -> None:
    def load_checkpoint(path: str, disable_compile: bool, disable_trackers: bool) -> SimpleNamespace:
        return _checkpoint(FakeFactorBackbone(), sources=["run2", "run3"])

    monkeypatch.setattr(train_module, "load_checkpoint", load_checkpoint)

    with pytest.raises(ValueError, match="set `source`"):
        NominalFakeFactorModel("tau.ckpt", model_key="ff_tau")

    with pytest.raises(ValueError, match="has no source 'run4'"):
        NominalFakeFactorModel("tau.ckpt", model_key="ff_tau", source="run4")

    assert NominalFakeFactorModel("tau.ckpt", model_key="ff_tau", source="run3").source == "run3"


def test_a_fake_factor_model_needs_the_fake_factor_method(monkeypatch: pytest.MonkeyPatch) -> None:
    def load_checkpoint(path: str, disable_compile: bool, disable_trackers: bool) -> SimpleNamespace:
        return _checkpoint(torch.nn.Linear(1, 1))

    monkeypatch.setattr(train_module, "load_checkpoint", load_checkpoint)

    with pytest.raises(TypeError, match="has no `fake_factor"):
        NominalFakeFactorModel("classifier.ckpt", model_key="ff_el")


def test_a_fake_factor_model_must_give_one_value_per_object(tau_backbone: FakeFactorBackbone) -> None:
    model, server = _tau_model()
    server.infer = lambda batch, model_key, source_name: np.zeros(5)  # type: ignore[method-assign]
    arrays = _tau_events()

    with pytest.raises(RuntimeError, match="must give \\[channels, objects\\]"):
        model.fake_factors(arrays, arrays["tau_type"] == 1, server)  # type: ignore[arg-type]


def test_a_category_of_a_fake_factor_model_must_be_finite(tau_backbone: FakeFactorBackbone) -> None:
    """A category that is not finite has no integer for the embedding, its `fill` gives it one."""
    arrays = ak.with_field(_tau_events(), ak.Array([[1.0], [3.0, np.nan], []]), "tau_nTracks")
    loose = arrays["tau_type"] == 1

    model, server = _tau_model()
    with pytest.raises(ValueError, match="the category 'tau_nTracks' has values that are not finite"):
        model.fake_factors(arrays, loose, server)  # type: ignore[arg-type]

    inputs = {**TAU_INPUTS, "tau_nTracks": {"field": "tau_nTracks", "fill": 1.0}}
    filled = NominalFakeFactorModel("tau.ckpt", model_key="ff_tau", inputs=inputs)
    factors = filled.fake_factors(arrays, loose, server)  # type: ignore[arg-type]

    np.testing.assert_allclose(factors, [0.3 + 1.0 + 0.1 + 0.1, 0.5 + 2.0 + 0.1 + 0.2], rtol=1e-6)


def test_every_processor_logs_what_it_does_on_startup(
    caplog: pytest.LogCaptureFixture, fake_factor_file: str, tau_backbone: FakeFactorBackbone
) -> None:
    SumFieldsProcessor(["el_charge"], "lep_charge", absolute=True)
    SameSignCutProcessor(["el", "mu"], lepton_types=[1, 2])
    ZCandidatesProcessor(["el"], [71.0, 111.0])
    _fake_factor_processor(fake_factor_file)
    _tau_processor()

    # one line per processor, the fake factors say where they come from
    expected = [
        "[SumFieldsProcessor]",
        "[SameSignCutProcessor]",
        "[ZCandidatesProcessor]",
        "[FakeFactorProcessor] Fake factors of ['el', 'tau'] from the histograms of",
        "[FakeFactorProcessor] Fake factors from the models {'tau': 'tau.ckpt'}",
    ]
    for line in expected:
        assert line in caplog.text


def _mixed_processor(file: str) -> FakeFactorProcessor:
    """Run 2 taus from the model, Run 3 taus from the histogram `Run3/t/FF` of the file."""
    return FakeFactorProcessor(
        file=file,
        fake_factors={
            "tau": {
                "histogram": "t/FF",
                "axes": [{"field": "tau_pt", "unit_factor": 1.0e-3}, {"field": "met"}],
                "models": {"Run2": {"model": "tau.ckpt", "inputs": TAU_INPUTS}},
            }
        },
        meta_samples={"tau_fakes": ["tau"]},
        subtracted_samples=[],
        weight_field="w",
        run_field="run",
        run_periods={"Run2": 0, "Run3": 400000},
    )


@pytest.fixture
def run3_tau_file(tmp_path: Path) -> str:
    """Run 3 tau fake factors in (pT, MET), `i + j / 10` in bin (i, j), and no Run 2 histogram for the model period."""
    taus = Hist.new.Var([20.0, 40.0, 1000.0], name="pt").Var([0.0, 150.0, 1000.0], name="met").Double()
    for i in range(4):
        for j in range(4):
            taus.view(flow=True)[i, j] = i + j / 10.0

    path = tmp_path / "ff_run3.root"
    with uproot.recreate(path) as root_file:
        root_file["Run3/t/FF"] = taus

    return str(path)


def test_a_run_period_can_take_its_fake_factors_from_a_model(
    tau_backbone: FakeFactorBackbone, run3_tau_file: str
) -> None:
    processor = _mixed_processor(run3_tau_file)

    # the model of the Run 2 period is served under `<processor name>_<flavour>_<period>`
    models = processor.served_models()
    assert list(models) == ["fakeFactorProcessor_tau_Run2"]

    worker_copy = pickle.loads(pickle.dumps(processor))
    worker_copy.inference_server = ModelServer(models)
    worker_copy.reports = {"file": "/ntuples/data.Nominal.root"}

    events = ak.Array(
        {
            "tau_pt": [[30.0e3], [80.0e3, 50.0e3], [], [30.0e3]],
            "tau_eta": [[-1.0], [0.5, 2.0], [], [-1.0]],
            "tau_nTracks": [[1], [3, 3], [], [1]],
            "tau_type": [[1], [2, 1], [], [1]],
            "met": np.array([100.0, 200.0, 300.0, 100.0]),
            "run": np.array([410000, 300000, 300000, 300000], dtype=np.uint32),
            "w": np.array([1.0, 1.0, 1.0, 1.0]),
        }
    )
    out = worker_copy.run(events)["arrays"]

    # Run 3: the bin (1, 1) of the histogram, 1.1. Run 2: the model, 0.01 pt + |eta| + n_tracks / 10 + met / 1000
    np.testing.assert_allclose(out["w"].to_numpy(), [1.1, 0.5 + 2.0 + 0.3 + 0.2, 1.0, 0.3 + 1.0 + 0.1 + 0.1], rtol=1e-6)

    # the model reads only the loose taus of its period
    batch, _ = tau_backbone.calls[-1]
    np.testing.assert_allclose(batch["events"]["tau_pt"].numpy(), [50.0, 30.0])


def test_a_run_period_model_needs_the_server(tau_backbone: FakeFactorBackbone, run3_tau_file: str) -> None:
    processor = _mixed_processor(run3_tau_file)
    processor.reports = {"file": "/ntuples/data.Nominal.root"}

    events = ak.Array(
        {
            "tau_pt": [[30.0e3]],
            "tau_eta": [[-1.0]],
            "tau_nTracks": [[1]],
            "tau_type": [[1]],
            "met": np.array([100.0]),
            "run": np.array([300000]),
            "w": np.array([1.0]),
        }
    )
    with pytest.raises(RuntimeError, match="Run2 run on the inference server"):
        processor.run(events)


def test_run_period_models_need_run_periods_that_exist(tau_backbone: FakeFactorBackbone, run3_tau_file: str) -> None:
    tau = {"histogram": "t/FF", "axes": [{"field": "tau_pt"}, {"field": "met"}]}

    with pytest.raises(ValueError, match="Give run_field and run_periods"):
        FakeFactorProcessor(
            file=run3_tau_file,
            fake_factors={"tau": {**tau, "models": {"Run2": {"model": "tau.ckpt"}}}},
            meta_samples={"tau_fakes": ["tau"]},
            subtracted_samples=[],
            weight_field="w",
        )

    with pytest.raises(ValueError, match=r"names the run periods \['Run4'\]"):
        FakeFactorProcessor(
            file=run3_tau_file,
            fake_factors={"tau": {**tau, "models": {"Run4": {"model": "tau.ckpt"}}}},
            meta_samples={"tau_fakes": ["tau"]},
            subtracted_samples=[],
            weight_field="w",
            run_field="run",
            run_periods={"Run2": 0, "Run3": 400000},
        )


def test_empty_models_replace_no_histogram(fake_factor_file: str) -> None:
    """The analysis configs give `models: {}` to a flavour without neural fake factors, also without run periods."""
    el = {"histogram": "Run2/e/FF", "axes": [{"field": "el_pt"}, {"field": "el_eta"}], "models": {}}
    processor = _fake_factor_processor(fake_factor_file, fake_factors={"el": el}, meta_samples={"fakes": ["el"]})

    assert isinstance(processor.fake_factors["el"], FakeFactorHistogram)


def test_a_run_period_model_takes_the_probe_of_its_flavour(
    tau_backbone: FakeFactorBackbone, run3_tau_file: str
) -> None:
    """A flavour reads its loose object from the modality of its name, or from the modality that `probe` names."""
    assert _mixed_processor(run3_tau_file).models[0].probe == "tau"

    processor = FakeFactorProcessor(
        file=run3_tau_file,
        fake_factors={
            "tau": {
                "histogram": "t/FF",
                "axes": [{"field": "tau_pt"}, {"field": "met"}],
                "models": {"Run2": {"model": "tau.ckpt"}},
                "probe": "taus",
            }
        },
        meta_samples={"tau_fakes": ["tau"]},
        subtracted_samples=[],
        weight_field="w",
        run_field="run",
        run_periods={"Run2": 0, "Run3": 400000},
    )
    assert processor.models[0].probe == "taus"
