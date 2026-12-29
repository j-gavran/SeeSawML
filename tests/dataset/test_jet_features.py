from pathlib import Path

import awkward as ak
import h5py
import numpy as np
import pytest
from f9columnar.pipeline.pile_writer import PileWriterProcessor
from seesawml.preprocessing.jet_features import JetFeaturesLayout, JetFeaturesProcessor

# two jets with three and two constituents, pions and a photon, a proton and an electron
PX = [[10.0, 5.0, 1.0], [20.0, 3.0]]
PY = [[0.0, 5.0, -1.0], [2.0, -3.0]]
PZ = [[3.0, -2.0, 0.5], [8.0, 1.0]]
ENERGY = [[10.5, 7.4, 1.6], [21.7, 4.4]]
PDGID = [[211, -211, 22], [2212, 11]]


def _cartesian() -> ak.Array:
    return ak.Array(
        {
            "part_px": PX,
            "part_py": PY,
            "part_pz": PZ,
            "part_energy": ENERGY,
            "part_pdgid": PDGID,
            "part_d0val": [[0.1, 0.2, 0.0], [0.3, 0.4]],
            "label": [1, 0],
        }
    )


def _expected_pt() -> list[list[float]]:
    out = []
    for px_row, py_row in zip(PX, PY):
        out.append(np.hypot(px_row, py_row).tolist())
    return out


PARTICLES = {"px": "part_px", "py": "part_py", "pz": "part_pz", "energy": "part_energy"}


def test_kinematics_from_cartesian_inputs() -> None:
    out = JetFeaturesProcessor(particles=PARTICLES).run(_cartesian())["arrays"]

    assert set(JetFeaturesLayout.kinematics) <= set(out.fields)
    assert set(JetFeaturesLayout.jet) <= set(out.fields)
    for row, expected in zip(out["part_pt"].tolist(), _expected_pt()):
        assert row == pytest.approx(expected, rel=1e-5)

    assert out["jet_nparticles"].tolist() == [3, 2]
    assert out["jet_pt"].tolist() == pytest.approx([np.hypot(16.0, 4.0), np.hypot(23.0, -1.0)], rel=1e-5)
    assert out["jet_energy"].tolist() == pytest.approx([19.5, 26.1], rel=1e-5)
    assert ak.all(out["part_delta_r"] >= 0)
    assert ak.all(abs(out["part_dphi"]) <= np.pi)
    assert str(out["part_log_pt_rel"].type) == "2 * var * float32"

    # the inputs that are not layout names are gone, `part_energy` is one and stays
    assert "part_px" not in out.fields
    assert "part_energy" in out.fields
    assert "label" in out.fields


def test_cylindrical_massless_inputs_match_cartesian() -> None:
    cartesian = JetFeaturesProcessor(particles=PARTICLES).run(_cartesian())["arrays"]

    cylindrical = ak.Array({"pt": cartesian["part_pt"], "eta": cartesian["part_eta"], "phi": cartesian["part_phi"]})
    out = JetFeaturesProcessor(particles={"pt": "pt", "eta": "eta", "phi": "phi"}).run(cylindrical)["arrays"]

    for row, expected in zip(out["part_pt"].tolist(), _expected_pt()):
        assert row == pytest.approx(expected, rel=1e-5)
    # massless: energy equals momentum
    momentum = np.sqrt(np.array(PX[0]) ** 2 + np.array(PY[0]) ** 2 + np.array(PZ[0]) ** 2)
    assert out["part_energy"][0].tolist() == pytest.approx(momentum.tolist(), rel=1e-5)


def test_directions_from_the_jet_axis() -> None:
    # the second constituent crosses phi = pi
    arrays = ak.Array(
        {
            "pt": [[10.0, 5.0]],
            "deta": [[0.1, -0.2]],
            "dphi": [[0.1, 0.3]],
            "jet_pt": [15.0],
            "jet_eta": [1.5],
            "jet_phi": [3.0],
            "jet_mass": [2.0],
        }
    )
    particles = {"pt": "pt", "deta": "deta", "dphi": "dphi"}
    jet = {"pt": "jet_pt", "eta": "jet_eta", "phi": "jet_phi", "mass": "jet_mass"}
    out = JetFeaturesProcessor(particles=particles, jet=jet).run(arrays)["arrays"]

    assert out["part_eta"][0].tolist() == pytest.approx([1.6, 1.3])
    assert out["part_phi"][0].tolist() == pytest.approx([3.1, 3.3 - 2.0 * np.pi])
    assert out["part_deta"][0].tolist() == pytest.approx([0.1, -0.2])
    assert out["part_dphi"][0].tolist() == pytest.approx([0.1, 0.3])

    with pytest.raises(ValueError, match="needs the `jet`"):
        JetFeaturesProcessor(particles=particles)


def test_given_jet_four_vector_is_used() -> None:
    arrays = _cartesian()
    arrays["jpt"] = [100.0, 200.0]
    arrays["jeta"] = [0.0, 1.0]
    arrays["jphi"] = [0.0, 0.5]
    arrays["jenergy"] = [120.0, 320.0]

    jet = {"pt": "jpt", "eta": "jeta", "phi": "jphi", "energy": "jenergy"}
    out = JetFeaturesProcessor(particles=PARTICLES, jet=jet).run(arrays)["arrays"]

    assert out["jet_pt"].tolist() == [100.0, 200.0]
    assert out["jet_mass"][0] == pytest.approx(np.sqrt(120.0**2 - 100.0**2), rel=1e-5)
    assert out["part_deta"][0].tolist() == pytest.approx(out["part_eta"][0].tolist(), rel=1e-5)
    assert "jpt" not in out.fields

    arrays["jmass"] = [np.sqrt(120.0**2 - 100.0**2), 10.0]
    jet_mass = {"pt": "jpt", "eta": "jeta", "phi": "jphi", "mass": "jmass"}
    from_mass = JetFeaturesProcessor(particles=PARTICLES, jet=jet_mass).run(arrays)["arrays"]
    assert from_mass["jet_energy"][0] == pytest.approx(120.0, rel=1e-5)
    assert from_mass["jet_mass"].tolist() == pytest.approx(arrays["jmass"].tolist(), rel=1e-4)


def test_pid_and_charge_from_pdgid() -> None:
    processor = JetFeaturesProcessor(particles=PARTICLES, pid={"pdgid": "part_pdgid"}, track={"d0": "part_d0val"})
    out = processor.run(_cartesian())["arrays"]

    assert out["part_is_charged_hadron"].tolist() == [[1, 1, 0], [1, 0]]
    assert out["part_is_photon"].tolist() == [[0, 0, 1], [0, 0]]
    assert out["part_is_electron"].tolist() == [[0, 0, 0], [0, 1]]
    assert out["part_is_neutral_hadron"].tolist() == [[0, 0, 0], [0, 0]]
    assert out["part_charge"].tolist() == [[1.0, -1.0, 0.0], [1.0, -1.0]]
    assert out["part_d0"][1].tolist() == pytest.approx([0.3, 0.4], rel=1e-6)
    assert "part_dz" not in out.fields
    assert "part_pdgid" not in out.fields


def test_impact_parameters_without_an_error_are_zero() -> None:
    arrays = _cartesian()
    arrays["d0_err"] = [[0.01, -1.0, 0.0], [np.inf, 0.02]]
    processor = JetFeaturesProcessor(particles=PARTICLES, track={"d0": "part_d0val", "d0_err": "d0_err"})
    out = processor.run(arrays)["arrays"]

    assert out["part_d0"].tolist() == [pytest.approx([0.1, 0.0, 0.0]), pytest.approx([0.0, 0.4])]
    assert out["part_d0_err"].tolist() == [pytest.approx([0.01, 0.0, 0.0]), pytest.approx([0.0, 0.02])]


def test_negative_hadrons_keep_their_charge() -> None:
    """Sigma-, Xi- and Omega- are negative although their pdgid is positive."""
    arrays = _cartesian()
    arrays["part_pdgid"] = [[3112, -3112, 3312], [3334, 211]]

    out = JetFeaturesProcessor(particles=PARTICLES, pid={"pdgid": "part_pdgid"}).run(arrays)["arrays"]

    assert out["part_charge"].tolist() == [[-1.0, 1.0, -1.0], [-1.0, 1.0]]
    assert out["part_is_charged_hadron"].tolist() == [[1, 1, 1], [1, 1]]


def test_a_given_jet_mass_is_kept_as_it_is() -> None:
    """A dataset may flag an unknown mass with a negative value, which must survive."""
    arrays = _cartesian()
    arrays["jpt"] = [100.0, 200.0]
    arrays["jeta"] = [0.0, 1.0]
    arrays["jphi"] = [0.0, 0.5]
    arrays["jmass"] = [-1.0, 25.0]

    jet = {"pt": "jpt", "eta": "jeta", "phi": "jphi", "mass": "jmass"}
    out = JetFeaturesProcessor(particles=PARTICLES, jet=jet).run(arrays)["arrays"]

    assert out["jet_mass"].tolist() == pytest.approx([-1.0, 25.0])
    assert out["jet_energy"][1] == pytest.approx(np.sqrt(200.0**2 * np.cosh(1.0) ** 2 + 25.0**2), rel=1e-5)


def test_pid_flags_are_passed_through() -> None:
    arrays = _cartesian()
    flags = {"charged_hadron": [[1, 1, 0], [1, 0]], "neutral_hadron": [[0, 0, 0], [0, 0]]}
    flags["photon"] = [[0, 0, 1], [0, 0]]
    flags["electron"] = [[0, 0, 0], [0, 1]]
    flags["muon"] = [[0, 0, 0], [0, 0]]
    for role, values in flags.items():
        arrays[f"is_{role}"] = values

    pid = {role: f"is_{role}" for role in flags}
    out = JetFeaturesProcessor(particles=PARTICLES, pid=pid).run(arrays)["arrays"]

    assert out["part_is_photon"].tolist() == [[0, 0, 1], [0, 0]]
    assert "part_charge" not in out.fields
    assert "is_photon" not in out.fields


def test_split_modalities_writes_pf_and_trk() -> None:
    out = JetFeaturesProcessor(
        particles=PARTICLES, track={"d0": "part_d0val"}, pid={"pdgid": "part_pdgid"}, split_modalities=True
    ).run(_cartesian())["arrays"]

    # `pf` holds every candidate, `trk` only the charged ones (the photon has no track)
    assert ak.num(out["pf_pt"], axis=1).tolist() == [3, 2]
    assert ak.num(out["trk_pt"], axis=1).tolist() == [2, 2]
    assert out["pf_is_charged"].tolist() == [[1, 1, 0], [1, 1]]

    # the track branches follow the charged subset: the proton is +1, the electron is -1
    assert out["trk_charge"].tolist() == [[1, -1], [1, -1]]
    for row, expected_d0 in zip(out["trk_d0"].tolist(), [[0.1, 0.2], [0.3, 0.4]]):
        assert row == pytest.approx(expected_d0)
    assert out["trk_is_electron"].tolist() == [[0, 0], [0, 1]]

    # the kinematics of the charged subset match the full sequence under the mask
    expected_trk_pt = []
    for pt_row, pdgid_row in zip(_expected_pt(), PDGID):
        kept = []
        for pt_value, pdgid in zip(pt_row, pdgid_row):
            if abs(pdgid) != 22:
                kept.append(pt_value)
        expected_trk_pt.append(kept)
    for row, expected in zip(out["trk_pt"].tolist(), expected_trk_pt):
        assert row == pytest.approx(expected, rel=1e-5)

    # no `part_*` branch is written, the jet branches stay
    part_fields = []
    for field_name in out.fields:
        if field_name.startswith("part_") and field_name != "part_energy":
            part_fields.append(field_name)
    assert part_fields == []
    assert out["jet_nparticles"].tolist() == [3, 2]

    assert str(out["pf_is_charged"].type) == "2 * var * int64"
    assert str(out["trk_pt"].type) == "2 * var * float32"


def test_split_modalities_layouts_and_guard() -> None:
    processor = JetFeaturesProcessor(particles=PARTICLES, pid={"pdgid": "part_pdgid"}, split_modalities=True)

    assert sorted(processor.layouts) == ["pf", "trk"]
    assert processor.layout is None
    assert processor.layouts["pf"].flags == ("pf_is_charged",)
    assert processor.layouts["pf"].track == () and processor.layouts["pf"].pid == ()
    assert processor.layouts["trk"].track == ("trk_charge",)
    assert processor.layouts["trk"].pid[-1] == "trk_is_muon"

    with pytest.raises(ValueError, match="needs the charge"):
        JetFeaturesProcessor(particles=PARTICLES, split_modalities=True)


def test_split_modalities_charge_from_flags() -> None:
    arrays = _cartesian()
    flags = {
        "charged_hadron": [[1, 1, 0], [1, 0]],
        "neutral_hadron": [[0, 0, 0], [0, 0]],
        "photon": [[0, 0, 1], [0, 0]],
        "electron": [[0, 0, 0], [0, 1]],
        "muon": [[0, 0, 0], [0, 0]],
    }
    pid = {}
    for role, values in flags.items():
        arrays[f"is_{role}"] = values
        pid[role] = f"is_{role}"

    out = JetFeaturesProcessor(particles=PARTICLES, pid=pid, split_modalities=True).run(arrays)["arrays"]

    assert out["pf_is_charged"].tolist() == [[1, 1, 0], [1, 1]]
    assert ak.num(out["trk_pt"], axis=1).tolist() == [2, 2]
    # the flags give no charge value, so the trk modality has no charge branch
    assert "trk_charge" not in out.fields


def test_degenerate_constituents_reach_the_pile_as_nan(tmp_path: Path) -> None:
    """A constituent on the beam axis has no pt, which gives a value that is not finite.

    The pile writer stores such a value as a NaN, the invalid marker of the piles, so the features
    do not hide it behind a substitute number.
    """
    arrays = ak.Array(
        {
            "part_px": [[10.0, 0.0]],
            "part_py": [[0.0, 0.0]],
            "part_pz": [[3.0, 5.0]],
            "part_energy": [[10.5, 0.0]],
        }
    )

    out = JetFeaturesProcessor(particles=PARTICLES).run(arrays)["arrays"]

    # the good constituent keeps its values, the degenerate one is not finite
    assert np.isfinite(out["part_log_pt"].tolist()[0][0])
    assert not np.isfinite(out["part_log_pt"].tolist()[0][1])
    assert not np.isfinite(out["part_eta"].tolist()[0][1])

    writer = PileWriterProcessor(
        output_files_path=str(tmp_path),
        flat_column_names=["jet_pt"],
        jagged_column_names={"part": ["part_pt", "part_eta", "part_log_pt"]},
        n_piles=1,
        pile_assignment="deque",
        varlen=True,
        max_workers=1,
        default_chunk_shape=4,
    )
    writer.reports = {"worker_id": 0, "file": "test.root"}
    writer.run(out)
    writer.close()

    with h5py.File(sorted(tmp_path.glob("p*.hdf5"))[0]) as handle:
        stored_eta = handle["part"]["part_eta"][:]
        stored_log_pt = handle["part"]["part_log_pt"][:]

    # the writer turns every value that is not finite into a NaN
    assert np.isfinite(stored_eta[0]) and np.isnan(stored_eta[1])
    assert np.isfinite(stored_log_pt[0]) and np.isnan(stored_log_pt[1])


def test_wrap_phi_range() -> None:
    wrapped = JetFeaturesProcessor._wrap_phi(ak.Array([[-np.pi, np.pi, 3 * np.pi, 0.5]])).tolist()[0]

    # the formula gives `[-pi, pi)`, so both `-pi` and `+pi` come out as `-pi`
    assert wrapped[0] == pytest.approx(-np.pi)
    assert wrapped[1] == pytest.approx(-np.pi)
    assert wrapped[2] == pytest.approx(-np.pi)
    assert wrapped[3] == pytest.approx(0.5)
    assert all(-np.pi <= value < np.pi for value in wrapped)


def test_layout_fields_and_invalid_roles() -> None:
    full = JetFeaturesLayout()
    assert full.particle_fields() == list(full.kinematics) + list(full.track) + list(full.pid)
    assert full.all_fields()[0] == "jet_pt"
    assert full.all_fields()[-1] == "part_is_muon"

    # the processor's own layout holds only the groups its dataset gives
    kinematics_only = JetFeaturesProcessor(particles=PARTICLES).layouts["part"]
    assert kinematics_only.track == () and kinematics_only.pid == ()
    assert kinematics_only.particle_fields() == list(full.kinematics)

    with_pid = JetFeaturesProcessor(particles=PARTICLES, pid={"pdgid": "pdgid"}).layouts["part"]
    assert with_pid.pid == full.pid
    assert with_pid.track == ("part_charge",)  # the charge comes from the pdgid

    with_track = JetFeaturesProcessor(particles=PARTICLES, track={"d0": "d0", "dz": "dz"}).layouts["part"]
    assert with_track.track == ("part_d0", "part_dz")

    with pytest.raises(ValueError, match="particles"):
        JetFeaturesProcessor(particles={"px": "a", "py": "b"})

    with pytest.raises(ValueError, match="`jet`"):
        JetFeaturesProcessor(particles=PARTICLES, jet={"pt": "a"})

    with pytest.raises(ValueError, match="track"):
        JetFeaturesProcessor(particles=PARTICLES, track={"ip": "a"})

    with pytest.raises(ValueError, match="pid"):
        JetFeaturesProcessor(particles=PARTICLES, pid={"photon": "a"})

    with pytest.raises(RuntimeError, match="not in arrays"):
        JetFeaturesProcessor(particles={**PARTICLES, "px": "missing"}).run(_cartesian())
