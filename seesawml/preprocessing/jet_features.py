from dataclasses import dataclass

import awkward as ak
import numpy as np
from f9columnar.pipeline.processors import Processor

from seesawml.registry import register_processor
from seesawml.utils.logging import logger

# Sigma-, Xi- and Omega- are negative
HADRON_CHARGES = {211: 1, 321: 1, 2212: 1, 3222: 1, 3112: -1, 3312: -1, 3334: -1}
CHARGED_HADRONS = tuple(HADRON_CHARGES)
ELECTRON, MUON, PHOTON = 11, 13, 22


@dataclass(frozen=True)
class JetFeaturesLayout:
    """The branch names every open jet dataset is converted to.

    `jet` holds the jet-level flat branches. The other groups are the per-constituent jagged
    branches of one modality. The default instance holds the full single-modality layout, whose
    branches start with `part_`. The `layouts` of a `JetFeaturesProcessor` hold the branches of that
    instance: `track` and `pid` are empty tuples if the dataset does not give their inputs, and with
    `split_modalities` the `pf` and `trk` modalities each get their own layout.
    """

    jet: tuple[str, ...] = (
        "jet_pt",
        "jet_eta",
        "jet_phi",
        "jet_energy",
        "jet_mass",
        "jet_nparticles",
    )
    kinematics: tuple[str, ...] = (
        "part_pt",
        "part_eta",
        "part_phi",
        "part_energy",
        "part_deta",
        "part_dphi",
        "part_delta_r",
        "part_log_pt",
        "part_log_energy",
        "part_log_pt_rel",
        "part_log_energy_rel",
    )
    track: tuple[str, ...] = (
        "part_charge",
        "part_d0",
        "part_d0_err",
        "part_dz",
        "part_dz_err",
    )
    pid: tuple[str, ...] = (
        "part_is_charged_hadron",
        "part_is_neutral_hadron",
        "part_is_photon",
        "part_is_electron",
        "part_is_muon",
    )
    flags: tuple[str, ...] = ()

    def particle_fields(self) -> list[str]:
        """The jagged branch names of this layout."""
        return list(self.kinematics) + list(self.track) + list(self.pid) + list(self.flags)

    def all_fields(self) -> list[str]:
        """All the branch names of this layout, the flat ones and then the jagged ones."""
        return list(self.jet) + self.particle_fields()


def _prefixed(prefix: str, stems: tuple[str, ...]) -> tuple[str, ...]:
    """The branch names of the stems, with the prefix of one modality."""
    names = []
    for stem in stems:
        names.append(f"{prefix}{stem}")

    return tuple(names)


@register_processor
class JetFeaturesProcessor(Processor):
    """Compute the `JetFeaturesLayout` branches from whatever a dataset stores.

    Constituents are given as a cartesian four-vector (`px`, `py`, `pz`, `energy`) or as cylindrical
    coordinates (`pt`, `eta`, `phi` plus `energy` or `mass`, massless when neither is given). With `deta`
    and `dphi` in place of `eta` and `phi` they are measured from the axis of the `jet`. The jet
    four-vector is taken from `jet` (`pt`, `eta`, `phi` plus `energy` or `mass`) when the dataset has
    one and summed from the constituents otherwise.

    By default all the constituent branches go into one `part_*` modality. With `split_modalities`
    the processor writes two typed sequences instead: `pf_*` holds every candidate with the kinematic
    branches and `pf_is_charged`, and `trk_*` holds only the charged candidates, with the kinematic,
    `track` and `pid` branches. The charge comes from the `track.charge` branch, or from `pid.pdgid`,
    or from the pid flags.

    Parameters
    ----------
    particles : dict[str, str]
        `{role: branch}` with roles `px, py, pz, energy`, `pt, eta, phi[, energy | mass]` or
        `pt, deta, dphi[, energy | mass]`.
    jet : dict[str, str] or None
        `{role: branch}` with roles `pt, eta, phi` and `energy` or `mass`, `None` sums the constituents.
    track : dict[str, str] or None
        Any of the roles `charge, d0, d0_err, dz, dz_err`. `charge` is derived from `pid.pdgid` when absent.
        `d0` and `dz` are 0, with an error of 0, where their error is not positive and finite.
    pid : dict[str, str] or None
        Either `{pdgid: branch}` or flag branches `{charged_hadron, neutral_hadron, photon, electron, muon}`.
    split_modalities : bool
        Write the `pf` and `trk` modalities instead of the single `part` modality.
    drop_inputs : bool
        Remove the input branches that are not layout branches once the features are computed.
    name : str
        Processor instance name (override only for graph-naming reasons).
    """

    CARTESIAN = ("px", "py", "pz", "energy")
    CYLINDRICAL = ("pt", "eta", "phi")
    RELATIVE = ("pt", "deta", "dphi")
    JET_ROLES = ("pt", "eta", "phi")
    TRACK_ROLES = ("charge", "d0", "d0_err", "dz", "dz_err")
    PID_FLAGS = ("charged_hadron", "neutral_hadron", "photon", "electron", "muon")

    KINEMATIC_STEMS = (
        "pt",
        "eta",
        "phi",
        "energy",
        "deta",
        "dphi",
        "delta_r",
        "log_pt",
        "log_energy",
        "log_pt_rel",
        "log_energy_rel",
    )
    PID_STEMS = ("is_charged_hadron", "is_neutral_hadron", "is_photon", "is_electron", "is_muon")
    INT_STEMS = (*PID_STEMS, "is_charged")

    def __init__(
        self,
        particles: dict[str, str],
        jet: dict[str, str] | None = None,
        track: dict[str, str] | None = None,
        pid: dict[str, str] | None = None,
        split_modalities: bool = False,
        drop_inputs: bool = True,
        name: str = "jetFeaturesProcessor",
    ) -> None:
        super().__init__(name=name)

        self.particles = {str(k): str(v) for k, v in particles.items()}
        self.jet = None if jet is None else {str(k): str(v) for k, v in jet.items()}
        self.track = {} if track is None else {str(k): str(v) for k, v in track.items()}
        self.pid = {} if pid is None else {str(k): str(v) for k, v in pid.items()}
        self.split_modalities = bool(split_modalities)
        self.drop_inputs = bool(drop_inputs)

        self.cartesian = set(self.CARTESIAN) <= set(self.particles)
        self.relative = set(self.RELATIVE) <= set(self.particles)
        if not self.cartesian and not self.relative and not set(self.CYLINDRICAL) <= set(self.particles):
            raise ValueError(
                f"`particles` has roles {sorted(self.particles)}, give {list(self.CARTESIAN)}, "
                f"{list(self.CYLINDRICAL)} or {list(self.RELATIVE)} (plus `energy` or `mass`)."
            )

        if self.relative and self.jet is None:
            raise ValueError("`particles` with `deta` and `dphi` needs the `jet` they are measured from.")

        if self.jet is not None and not self._has_four_vector(self.jet):
            raise ValueError(
                f"`jet` needs the roles {list(self.JET_ROLES)} plus `energy` or `mass`, got {sorted(self.jet)}."
            )

        unknown_track = set(self.track) - set(self.TRACK_ROLES)
        if unknown_track:
            raise ValueError(f"Unknown `track` roles {sorted(unknown_track)}, use {list(self.TRACK_ROLES)}.")

        self.pid_from_pdgid = "pdgid" in self.pid
        if self.pid and not self.pid_from_pdgid and set(self.pid) != set(self.PID_FLAGS):
            raise ValueError(f"`pid` is `{{pdgid: branch}}` or all of {list(self.PID_FLAGS)}, got {sorted(self.pid)}.")

        if self.split_modalities and "charge" not in self.track and not self.pid:
            raise ValueError("`split_modalities` needs the charge: give `track.charge` or a `pid` block.")

        # the charge also comes from the pdgid, so `pid` alone gives the track group a charge
        track_stems = []
        for role in self.TRACK_ROLES:
            if role in self.track or (role == "charge" and self.pid_from_pdgid):
                track_stems.append(role)

        self._track_stems = tuple(track_stems)
        self._pid_stems = self.PID_STEMS if self.pid else ()

        modalities = "'pf' and 'trk'" if self.split_modalities else "'part'"
        jet_source = "the dataset's jet branches" if self.jet is not None else "the summed constituents"
        logger.info(
            f"[JetFeaturesProcessor] Building {modalities} from "
            f"{'cartesian' if self.cartesian else 'cylindrical'} constituents, jet four-vector from "
            f"{jet_source} (track={sorted(self._track_stems)}, pid={'yes' if self.pid else 'no'})."
        )
        self._particle_stems_order = (*self.KINEMATIC_STEMS, *self._track_stems, *self._pid_stems)

        self.layouts = self._make_layouts()
        self.layout = self.layouts.get("part")

        full_fields: set[str] = set()
        for modality_layout in self._make_layouts(full=True).values():
            full_fields.update(modality_layout.all_fields())

        self._full_layout_fields = full_fields

    def _make_layouts(self, full: bool = False) -> dict[str, JetFeaturesLayout]:
        """The layout of each modality this processor writes, the full one when `full` is `True`."""
        track_stems = self.TRACK_ROLES if full else self._track_stems
        pid_stems = self.PID_STEMS if full else self._pid_stems

        if not self.split_modalities:
            part = JetFeaturesLayout(
                kinematics=_prefixed("part_", self.KINEMATIC_STEMS),
                track=_prefixed("part_", track_stems),
                pid=_prefixed("part_", pid_stems),
            )
            return {"part": part}

        pflow = JetFeaturesLayout(
            kinematics=_prefixed("pf_", self.KINEMATIC_STEMS),
            track=(),
            pid=(),
            flags=("pf_is_charged",),
        )
        tracks = JetFeaturesLayout(
            kinematics=_prefixed("trk_", self.KINEMATIC_STEMS),
            track=_prefixed("trk_", track_stems),
            pid=_prefixed("trk_", pid_stems),
        )
        return {"pf": pflow, "trk": tracks}

    @staticmethod
    def _wrap_phi(dphi: ak.Array) -> ak.Array:
        """Bring an angle difference into `[-pi, pi)`."""
        return dphi - 2.0 * np.pi * np.floor(dphi / (2.0 * np.pi) + 0.5)

    def _has_four_vector(self, mapping: dict[str, str]) -> bool:
        return set(self.JET_ROLES) <= set(mapping) and ("energy" in mapping or "mass" in mapping)

    def _inputs(self) -> list[str]:
        branches = list(self.particles.values()) + list(self.track.values()) + list(self.pid.values())
        if self.jet is not None:
            branches += list(self.jet.values())

        return branches

    def _take(self, arrays: ak.Array, mapping: dict[str, str], role: str) -> ak.Array:
        branch = mapping[role]
        if branch not in arrays.fields:
            raise RuntimeError(f"Branch {branch!r} for role {role!r} not in arrays (available: {arrays.fields}).")

        return arrays[branch]

    def _particle_four_vector(self, arrays: ak.Array) -> dict[str, ak.Array]:
        if self.cartesian:
            px = self._take(arrays, self.particles, "px")
            py = self._take(arrays, self.particles, "py")
            pz = self._take(arrays, self.particles, "pz")
            energy = self._take(arrays, self.particles, "energy")
            pt = np.hypot(px, py)
            eta = np.arcsinh(pz / pt)
            phi = np.arctan2(py, px)
        else:
            pt = self._take(arrays, self.particles, "pt")
            if self.relative and self.jet is not None:
                eta = self._take(arrays, self.jet, "eta") + self._take(arrays, self.particles, "deta")
                dphi = self._take(arrays, self.particles, "dphi")
                phi = self._wrap_phi(self._take(arrays, self.jet, "phi") + dphi)
            else:
                eta = self._take(arrays, self.particles, "eta")
                phi = self._take(arrays, self.particles, "phi")

            px = pt * np.cos(phi)
            py = pt * np.sin(phi)
            pz = pt * np.sinh(eta)

            if "energy" in self.particles:
                energy = self._take(arrays, self.particles, "energy")
            elif "mass" in self.particles:
                mass = self._take(arrays, self.particles, "mass")
                energy = np.sqrt(px**2 + py**2 + pz**2 + mass**2)
            else:
                energy = pt * np.cosh(eta)

        return {"px": px, "py": py, "pz": pz, "energy": energy, "pt": pt, "eta": eta, "phi": phi}

    def _jet_four_vector(self, arrays: ak.Array, part: dict[str, ak.Array]) -> dict[str, ak.Array]:
        if self.jet is not None:
            pt = self._take(arrays, self.jet, "pt")
            eta = self._take(arrays, self.jet, "eta")
            phi = self._take(arrays, self.jet, "phi")
            px = pt * np.cos(phi)
            py = pt * np.sin(phi)
            pz = pt * np.sinh(eta)
            given_mass = None

            if "energy" in self.jet:
                energy = self._take(arrays, self.jet, "energy")
            else:
                # kept as it is, a dataset may flag an unknown mass with a negative value
                given_mass = self._take(arrays, self.jet, "mass")
                energy = np.sqrt(px**2 + py**2 + pz**2 + given_mass**2)
        else:
            given_mass = None
            px = ak.sum(part["px"], axis=1)
            py = ak.sum(part["py"], axis=1)
            pz = ak.sum(part["pz"], axis=1)
            energy = ak.sum(part["energy"], axis=1)
            pt = np.hypot(px, py)
            eta = np.arcsinh(pz / pt)
            phi = np.arctan2(py, px)

        if given_mass is None:
            mass = np.sqrt(np.maximum(energy**2 - px**2 - py**2 - pz**2, 0.0))
        else:
            mass = given_mass

        return {"pt": pt, "eta": eta, "phi": phi, "energy": energy, "mass": mass}

    def _pid_flags(self, arrays: ak.Array) -> dict[str, ak.Array]:
        """The boolean pid flags, as `stem -> flag`."""
        if self.pid_from_pdgid:
            pdgid = abs(self._take(arrays, self.pid, "pdgid"))
            electron = pdgid == ELECTRON
            muon = pdgid == MUON
            photon = pdgid == PHOTON

            charged_hadron = pdgid == CHARGED_HADRONS[0]
            for hadron in CHARGED_HADRONS[1:]:
                charged_hadron = charged_hadron | (pdgid == hadron)

            neutral_hadron = ~(electron | muon | photon | charged_hadron)
        else:
            charged_hadron = self._take(arrays, self.pid, "charged_hadron") != 0
            neutral_hadron = self._take(arrays, self.pid, "neutral_hadron") != 0
            photon = self._take(arrays, self.pid, "photon") != 0
            electron = self._take(arrays, self.pid, "electron") != 0
            muon = self._take(arrays, self.pid, "muon") != 0

        return {
            "is_charged_hadron": charged_hadron,
            "is_neutral_hadron": neutral_hadron,
            "is_photon": photon,
            "is_electron": electron,
            "is_muon": muon,
        }

    def _charge_from_pdgid(self, arrays: ak.Array, flags: dict[str, ak.Array]) -> ak.Array:
        """The charge of every constituent, from its pdgid and the charge of its particle."""
        pdgid = self._take(arrays, self.pid, "pdgid")
        sign = np.sign(pdgid)

        # the code of a particle is positive, so its charge times that sign is the charge of both
        charge = ak.zeros_like(sign)
        for code, particle_charge in HADRON_CHARGES.items():
            charge = ak.where(abs(pdgid) == code, sign * particle_charge, charge)

        # 11 and 13 are the negative leptons, so their charge is the opposite of the sign of the code
        return ak.where(flags["is_electron"] | flags["is_muon"], -sign, charge)

    def _particle_stems(self, arrays: ak.Array, part: dict[str, ak.Array], jet: dict[str, ak.Array]) -> dict:
        """One array for each feature stem, for every candidate of the jet."""
        deta = part["eta"] - jet["eta"]
        dphi = self._wrap_phi(part["phi"] - jet["phi"])

        stems: dict[str, ak.Array] = {
            "pt": part["pt"],
            "eta": part["eta"],
            "phi": part["phi"],
            "energy": part["energy"],
            "deta": deta,
            "dphi": dphi,
            "delta_r": np.hypot(deta, dphi),
            "log_pt": np.log(part["pt"]),
            "log_energy": np.log(part["energy"]),
            "log_pt_rel": np.log(part["pt"] / jet["pt"]),
            "log_energy_rel": np.log(part["energy"] / jet["energy"]),
        }

        for role in self.TRACK_ROLES:
            if role in self.track:
                stems[role] = self._take(arrays, self.track, role)

        for role in ("d0", "dz"):
            if role in stems and f"{role}_err" in stems:
                # on flat arrays, `ak.where` takes four times as long
                lengths = ak.num(stems[role])
                value = ak.to_numpy(ak.flatten(stems[role]))
                error = ak.to_numpy(ak.flatten(stems[f"{role}_err"]))

                measured = (error > 0) & np.isfinite(error)
                stems[role] = ak.unflatten(np.where(measured, value, 0), lengths)
                stems[f"{role}_err"] = ak.unflatten(np.where(measured, error, 0), lengths)

        if self.pid:
            flags = self._pid_flags(arrays)
            if "charge" not in stems and self.pid_from_pdgid:
                stems["charge"] = self._charge_from_pdgid(arrays, flags)

            for stem, flag in flags.items():
                stems[stem] = flag

        return stems

    def _charged_mask(self, stems: dict) -> ak.Array:
        """`True` for the candidates that have a track."""
        if "charge" in stems:
            return stems["charge"] != 0

        return stems["is_charged_hadron"] | stems["is_electron"] | stems["is_muon"]

    def _store(self, arrays: ak.Array, name: str, stem: str, values: ak.Array) -> None:
        if stem in self.INT_STEMS:
            arrays[name] = ak.values_astype(values, np.int64)
        else:
            arrays[name] = ak.values_astype(values, np.float32)

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        part = self._particle_four_vector(arrays)
        jet = self._jet_four_vector(arrays, part)
        stems = self._particle_stems(arrays, part, jet)

        if not self.split_modalities:
            for stem in self._particle_stems_order:
                self._store(arrays, f"part_{stem}", stem, stems[stem])
        else:
            mask = self._charged_mask(stems)

            for stem in self.KINEMATIC_STEMS:
                self._store(arrays, f"pf_{stem}", stem, stems[stem])

            self._store(arrays, "pf_is_charged", "is_charged", mask)

            for stem in self._particle_stems_order:
                self._store(arrays, f"trk_{stem}", stem, stems[stem][mask])

        for role in ("pt", "eta", "phi", "energy", "mass"):
            arrays[f"jet_{role}"] = ak.values_astype(jet[role], np.float32)

        arrays["jet_nparticles"] = ak.values_astype(ak.num(part["pt"], axis=1), np.int64)

        if self.drop_inputs:
            for branch in self._inputs():
                if branch not in self._full_layout_fields and branch in arrays.fields:
                    arrays = ak.without_field(arrays, branch)

        return {"arrays": arrays}
