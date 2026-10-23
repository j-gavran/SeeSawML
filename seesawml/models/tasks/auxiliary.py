import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from seesawml.models.tasks.base import HeadConfig, Task, build_head_config
from seesawml.registry import register_task
from seesawml.utils.constants import DEFAULT_PARTICLE_MASSES, EPS, MOMENTUM_UNITS, OBJECTS_SHORT_NAMES
from seesawml.utils.logging import logger


def _signed_log1p(x: torch.Tensor) -> torch.Tensor:
    """Sign-preserving log compression: `sign(x) * log1p(|x|)`.

    Maps the (E, p_x, p_y, p_z) regime - which is unbounded in either
    direction for momentum components and strictly positive in the
    GeV scale for energy - into a well-conditioned space without
    discarding the sign.
    """
    return torch.sign(x) * torch.log1p(x.abs())


def _signed_expm1(x: torch.Tensor) -> torch.Tensor:
    """Inverse of `_signed_log1p`: `sign(x) * (expm1(|x|))`."""
    return torch.sign(x) * torch.expm1(x.abs())


@dataclass(frozen=True)
class ModalityKinematicSpec:
    """Explicit per-modality kinematic field names. When `energy`
    is `None` and `rest_mass` is given, energy is derived via
    `E = sqrt((pT cosh eta)^2 + m^2)`. When both are absent the
    massless approximation `E = pT cosh(eta)` is used. `rest_mass`
    is in the units of the momentum fields, see `momentum_unit`.
    """

    modality: str
    pt: str
    eta: str
    phi: str
    energy: str | None = None
    rest_mass: float | None = None
    valid: str | None = "valid"


def _parse_rest_mass(value: Any, *, modality: str, mass_scale: float = 1.0) -> float | None:
    """Parse a `rest_mass:` entry into `float | None`."""
    if value is None:
        return None

    if isinstance(value, str):
        if value.strip().lower() != "default":
            raise ValueError(
                f"ModalityKinematicSpec({modality!r}).rest_mass: string value "
                f"{value!r} is not understood! use 'default', a number, or skip."
            )
        short = OBJECTS_SHORT_NAMES.get(modality, modality)
        looked_up = DEFAULT_PARTICLE_MASSES.get(short, None)
        if looked_up is None:
            raise ValueError(
                f"ModalityKinematicSpec({modality!r}).rest_mass='default' but "
                f"DEFAULT_PARTICLE_MASSES has no value for short name {short!r} - "
                "set rest_mass explicitly or supply an `energy` field."
            )
        return float(looked_up) * mass_scale

    return float(value) * mass_scale


def _parse_modality_spec(entry: Any, mass_scale: float = 1.0) -> ModalityKinematicSpec:
    """A spec from its YAML entry, its rest mass from GeV into the units of the momentum fields by `mass_scale`."""
    if isinstance(entry, ModalityKinematicSpec):
        return entry

    if not isinstance(entry, Mapping):
        raise ValueError(
            "ModalityKinematicSpec entries must be mappings with at least "
            "`modality`, `pt`, `eta`, `phi` keys (and optional `energy`, "
            "`rest_mass`, `valid`)."
        )

    required = ("modality", "pt", "eta", "phi")
    missing = [k for k in required if k not in entry]
    if missing:
        raise ValueError(f"ModalityKinematicSpec missing required keys {missing}. Got: {dict(entry)}.")

    modality = str(entry["modality"])
    valid = entry.get("valid", "valid")

    return ModalityKinematicSpec(
        modality=modality,
        pt=str(entry["pt"]),
        eta=str(entry["eta"]),
        phi=str(entry["phi"]),
        energy=None if entry.get("energy", None) is None else str(entry["energy"]),
        rest_mass=_parse_rest_mass(entry.get("rest_mass", None), modality=modality, mass_scale=mass_scale),
        valid=None if valid is None else str(valid),
    )


def _modality_4vec_components(
    mod: Mapping[str, torch.Tensor], spec: ModalityKinematicSpec
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-particle `(E, px, py, pz, valid)` for a dense modality."""
    pt = mod[spec.pt]
    eta = mod[spec.eta]
    phi = mod[spec.phi]

    if spec.energy is not None and spec.energy in mod:
        energy = mod[spec.energy]
    elif spec.rest_mass is not None and spec.rest_mass > 0.0:
        # E = sqrt((pT cosh eta)^2 + m^2)
        p_mag = pt * torch.cosh(eta)
        energy = torch.sqrt(p_mag * p_mag + spec.rest_mass * spec.rest_mass)
    else:
        energy = pt * torch.cosh(eta)

    valid = mod.get(spec.valid, None) if spec.valid is not None else None
    if valid is None:
        valid_f = torch.ones_like(pt)
    else:
        valid_f = valid.to(pt.dtype)

    px = pt * torch.cos(phi) * valid_f
    py = pt * torch.sin(phi) * valid_f
    pz = pt * torch.sinh(eta) * valid_f
    e = energy * valid_f

    return e, px, py, pz, valid_f


def _segment_sum(values: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
    """Per-event sum of a 1D varlen-packed tensor."""
    batch_size = cu_seqlens.shape[0] - 1
    counts = cu_seqlens[1:] - cu_seqlens[:-1]
    event_id = torch.repeat_interleave(torch.arange(batch_size, device=values.device), counts)
    out = torch.zeros(batch_size, dtype=values.dtype, device=values.device)
    return out.index_add_(0, event_id, values)


def _sum_visible_4momentum(
    inputs: Mapping[str, Mapping[str, torch.Tensor]],
    specs: list[ModalityKinematicSpec],
) -> torch.Tensor:
    """Sum visible (E, px, py, pz) per event across listed modality specs.

    Handles both dense `(B, N)` modalities and varlen `(T,)` packed
    modalities (detected by the presence of `cu_seqlens`).
    """
    parts: list[torch.Tensor] = []
    for spec in specs:
        if spec.modality not in inputs:
            continue

        mod = inputs[spec.modality]
        e, px, py, pz, _ = _modality_4vec_components(mod, spec)

        if e.dim() == 1:
            cu_seqlens = mod.get("cu_seqlens", None)
            if cu_seqlens is None:
                raise RuntimeError(
                    f"EnergyMomentumTask: modality {spec.modality!r} is 1-D (varlen) "
                    "but `cu_seqlens` is missing - cannot reduce per event."
                )
            comp = torch.stack(
                [
                    _segment_sum(e, cu_seqlens),
                    _segment_sum(px, cu_seqlens),
                    _segment_sum(py, cu_seqlens),
                    _segment_sum(pz, cu_seqlens),
                ],
                dim=-1,
            )
        else:
            # dense (B, N): sum over the particle axis
            comp = torch.stack(
                [e.sum(dim=1), px.sum(dim=1), py.sum(dim=1), pz.sum(dim=1)],
                dim=-1,
            )

        parts.append(comp)

    if not parts:
        raise RuntimeError("EnergyMomentumTask: no modalities found in `view.inputs`.")

    return torch.stack(parts, dim=0).sum(dim=0)  # (B, 4)


@register_task
class EnergyMomentumTask(Task):
    """Predict the total visible 4-momentum from the event representation.

    The target is the per-event sum of (E, px, py, pz) over all visible
    objects (jets + electrons + muons). The head outputs `2 * C` scalars
    per event: a `mu` and a `rho` per component, giving a per-event,
    per-component Gaussian with `sigma = softplus(rho) + sigma_min`.
    Loss is the Gaussian NLL averaged over events and components.

    When `phi_invariant=True` the (px, py) pair is collapsed to
    |p_T| = sqrt(px^2 + py^2), giving an azimuthally invariant target
    (E, |p_T|, p_z).
    """

    name = "energy_momentum"

    def __init__(
        self,
        modalities: list[ModalityKinematicSpec | Mapping[str, Any]] | None = None,
        sigma_min: float = 1.0e-3,
        loss_lambda: float = 1.0,
        head_config: HeadConfig | None = None,
        phi_invariant: bool = False,
        learnable_weight: bool = False,
        task_name: str | None = None,
        momentum_unit: str = "GeV",
    ) -> None:
        if learnable_weight:
            raise ValueError("EnergyMomentumTask: `learnable_weight=True` is not supported.")

        unit = momentum_unit.lower()
        if unit not in MOMENTUM_UNITS:
            raise ValueError(f"momentum_unit must be one of {list(MOMENTUM_UNITS)}, got {momentum_unit!r}.")

        mass_scale = 1.0 / MOMENTUM_UNITS[unit]

        super().__init__(
            loss_lambda=loss_lambda,
            head_config=head_config,
            learnable_weight=False,
            task_name=task_name,
        )

        self.phi_invariant = bool(phi_invariant)
        self.sigma_min = float(sigma_min)

        if modalities is None:
            default_specs = [
                ModalityKinematicSpec(
                    modality="jet",
                    pt="jet_pt",
                    eta="jet_eta",
                    phi="jet_phi",
                    energy="jet_e",
                ),
                ModalityKinematicSpec(
                    modality="el",
                    pt="el_pt",
                    eta="el_eta",
                    phi="el_phi",
                    rest_mass=_parse_rest_mass("default", modality="el", mass_scale=mass_scale),
                ),
                ModalityKinematicSpec(
                    modality="mu",
                    pt="mu_pt",
                    eta="mu_eta",
                    phi="mu_phi",
                    rest_mass=_parse_rest_mass("default", modality="mu", mass_scale=mass_scale),
                ),
            ]
            self.modalities: list[ModalityKinematicSpec] = default_specs
        else:
            self.modalities = [_parse_modality_spec(m, mass_scale) for m in modalities]

    @property
    def _n_components(self) -> int:
        return 3 if self.phi_invariant else 4

    @property
    def output_dim(self) -> int:
        return 2 * self._n_components

    def _build_target(self, view: Any, dtype: torch.dtype) -> torch.Tensor:
        target = _sum_visible_4momentum(view.inputs, self.modalities).to(dtype)
        if not self.phi_invariant:
            return target

        e, px, py, pz = target.unbind(dim=-1)
        pt_mag = torch.sqrt(px * px + py * py + EPS)
        return torch.stack([e, pt_mag, pz], dim=-1)

    def _split(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return per-component (mu, sigma); each shape (B, C)."""
        c = self._n_components
        mu = logits[..., :c]
        rho = logits[..., c:]
        sigma = F.softplus(rho) + self.sigma_min
        return mu, sigma

    def loss(self, logits: torch.Tensor, view: Any, stage: str | None = None) -> torch.Tensor:
        target = self._build_target(view, logits.dtype)
        target_log = _signed_log1p(target)
        mu, sigma = self._split(logits)
        nll = 0.5 * ((target_log - mu) / sigma).pow(2) + torch.log(sigma)
        return nll.mean()

    def metrics(self, logits: torch.Tensor, view: Any) -> dict[str, torch.Tensor]:
        target = self._build_target(view, logits.dtype)
        mu, sigma = self._split(logits)
        pred_phys = _signed_expm1(mu)
        per_component_mae = (pred_phys - target).abs().mean(dim=0)
        per_component_sigma = sigma.mean(dim=0)
        if self.phi_invariant:
            return {
                "mae_E": per_component_mae[0],
                "mae_pT": per_component_mae[1],
                "mae_pz": per_component_mae[2],
                "sigma_E": per_component_sigma[0],
                "sigma_pT": per_component_sigma[1],
                "sigma_pz": per_component_sigma[2],
            }
        return {
            "mae_E": per_component_mae[0],
            "mae_px": per_component_mae[1],
            "mae_py": per_component_mae[2],
            "mae_pz": per_component_mae[3],
            "sigma_E": per_component_sigma[0],
            "sigma_px": per_component_sigma[1],
            "sigma_py": per_component_sigma[2],
            "sigma_pz": per_component_sigma[3],
        }

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], **shared: Any) -> "EnergyMomentumTask":
        cfg = dict(cfg)
        cfg.pop("kind", None)
        cfg.pop("name", None)

        loss_lambda = float(cfg.pop("lambda", 1.0))
        learnable_weight = bool(cfg.pop("learnable_weight", False))
        raw_task_name = cfg.pop("task_name", None)
        task_name = str(raw_task_name) if raw_task_name is not None else None
        raw_head = cfg.pop("head", None)
        head_config = build_head_config(raw_head) if raw_head is not None else None
        phi_invariant = bool(cfg.pop("phi_invariant", False))
        sigma_min = float(cfg.pop("sigma_min", 1.0e-3))

        # the task's own unit, else the one of `particle_attention`, both describe the same momentum fields
        momentum_unit = cfg.pop("momentum_unit", None)
        backbone_unit = shared.get("momentum_unit", None)
        if momentum_unit is None:
            momentum_unit = backbone_unit
        elif backbone_unit is not None and str(momentum_unit).lower() != str(backbone_unit).lower():
            raise ValueError("EnergyMomentumTask: momentum_unit differs from particle_attention.momentum_unit.")

        modalities = cfg.pop("modalities", None)

        if cfg:
            raise ValueError(f"EnergyMomentumTask: unknown config keys {sorted(cfg)}.")

        task = cls(
            modalities=modalities,
            sigma_min=sigma_min,
            loss_lambda=loss_lambda,
            head_config=head_config,
            learnable_weight=learnable_weight,
            task_name=task_name,
            phi_invariant=phi_invariant,
            momentum_unit="GeV" if momentum_unit is None else str(momentum_unit),
        )

        if momentum_unit is None and any(spec.rest_mass is not None for spec in task.modalities):
            logger.warning("energy_momentum: momentum_unit is not set, the rest masses are taken in GeV.")

        return task


@register_task
class ResonanceRegressionTask(Task):
    """Regress an invariant-mass resonance on signal events.

    Generalizes the H -> cc anchor to any process with a known
    resonance mass. The user picks:

    * `target_mass_gev` - the resonance mass anchor (e.g. 125 for H)
    * `consistency_field` - the precomputed event-level invariant
      mass field to align with (e.g. `mcc` for H -> cc, `mbb` for
      H -> bb, `mll` for X -> ll).
    * `signal_class_indices` - which class labels are "signal" for
      the mass-anchor term. `None` disables that branch entirely
      (consistency-only mode).

    The head emits two scalars per event: `(mu, rho)`. We map
    `rho -> sigma = softplus(rho) + sigma_min` and treat each event
    as `target ~ N(mu, sigma^2)` in log1p-mass space. Loss is the
    Gaussian NLL summed over the signal-anchor and consistency
    branches:

        L_branch = mean_branch[ 0.5 * ((target - mu) / sigma)^2 + log sigma ]
    """

    name = "resonance_regression"

    def __init__(
        self,
        target_mass_gev: float,
        signal_class_indices: list[int] | None = None,
        consistency_field: str | None = None,
        consistency_modality: str = "events",
        signal_weight: float = 1.0,
        consistency_weight: float = 0.5,
        sigma_min: float = 1.0e-3,
        loss_lambda: float = 1.0,
        head_config: HeadConfig | None = None,
        learnable_weight: bool = False,
        task_name: str | None = None,
    ) -> None:
        if learnable_weight:
            raise ValueError("ResonanceRegressionTask: `learnable_weight=True` is not supported.")

        super().__init__(
            loss_lambda=loss_lambda,
            head_config=head_config,
            learnable_weight=False,
            task_name=task_name,
        )

        self.signal_class_indices: list[int] = list(signal_class_indices or [])
        self.target_mass_gev = float(target_mass_gev)

        self.consistency_field = consistency_field
        self.consistency_modality = consistency_modality
        self.signal_weight = float(signal_weight)
        self.consistency_weight = float(consistency_weight)
        self.sigma_min = float(sigma_min)

        sig_buf = torch.tensor(self.signal_class_indices, dtype=torch.long)
        self.register_buffer("_signal_idx", sig_buf, persistent=False)

    @property
    def output_dim(self) -> int:
        return 2

    def _signal_mask(self, y: torch.Tensor) -> torch.Tensor:
        """`True` where `y` matches any configured signal class index."""
        sig_idx = self._signal_idx.to(y.device)
        return (y.unsqueeze(-1) == sig_idx.unsqueeze(0)).any(dim=-1)  # type: ignore[operator]

    def _split(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (mu, sigma) with sigma > sigma_min."""
        mu = logits[..., 0]
        rho = logits[..., 1]
        sigma = F.softplus(rho) + self.sigma_min
        return mu, sigma

    @staticmethod
    def _gaussian_nll(target: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return 0.5 * ((target - mu) / sigma).pow(2) + torch.log(sigma)

    def loss(self, logits: torch.Tensor, view: Any, stage: str | None = None) -> torch.Tensor:
        """Two-branch Gaussian NLL in log1p-mass space, signal-only.

        Per event the head emits (mu, sigma) with
        `sigma = softplus(rho) + sigma_min`. Let `S` be the signal events
        and `V` the events with a usable consistency mass (positive,
        finite). Both branches are restricted to `S` so the loss never
        sees background events whose `consistency_field` has no physical
        resonance interpretation. With
        `nll(t, mu, s) = 0.5 * ((t - mu)/s)^2 + log s`:

            L_sig  = mean_{i in S}      nll( log1p(target_mass_gev),  mu_i, sigma_i )
            L_cons = mean_{i in S cap V} nll( log1p(mass_cons_i),     mu_i, sigma_i )
            L      = signal_weight * L_sig  +  consistency_weight * L_cons
        """
        mu, sigma = self._split(logits)
        dtype = mu.dtype
        total = mu.new_zeros(())

        sig_mask = self._signal_mask(view.y).to(dtype)

        # signal -> resonance-mass anchor (in log1p space)
        if self.signal_weight > 0.0:
            sig_target_log = math.log1p(self.target_mass_gev)
            nll = self._gaussian_nll(sig_target_log, mu, sigma)  # type: ignore[arg-type]
            sig_term = (nll * sig_mask).sum() / sig_mask.sum().clamp_min(1.0)
            total = total + self.signal_weight * sig_term

        # consistency with the precomputed event-level mass field, on signal events only
        if self.consistency_field is not None and self.consistency_weight > 0.0:
            mod = view.inputs[self.consistency_modality]
            target = mod[self.consistency_field].to(dtype)
            valid_mask = torch.isfinite(target) & (target > 0.0) & sig_mask.bool()

            target_safe = torch.where(valid_mask, target, torch.zeros_like(target))
            cons_target_log = torch.log1p(target_safe)

            nll = self._gaussian_nll(cons_target_log, mu, sigma)
            nll = torch.where(valid_mask, nll, torch.zeros_like(nll))

            cons_term = nll.sum() / valid_mask.to(dtype).sum().clamp_min(1.0)
            total = total + self.consistency_weight * cons_term

        return total

    def metrics(self, logits: torch.Tensor, view: Any) -> dict[str, torch.Tensor]:
        mu, sigma = self._split(logits)
        # the inverse `expm1` may go negative if the head emits a negative mu
        pred_phys = torch.expm1(mu)
        out: dict[str, torch.Tensor] = {
            "pred_mass_mean": pred_phys.mean(),
            "pred_sigma_mean": sigma.mean(),
        }

        sig_mask = self._signal_mask(view.y)
        if sig_mask.any():
            sig_pred = pred_phys[sig_mask]
            out["pred_mass_mean_signal"] = sig_pred.mean()
            out["pred_mass_mae_signal"] = (sig_pred - self.target_mass_gev).abs().mean()
            out["pred_sigma_mean_signal"] = sigma[sig_mask].mean()

        return out

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], **shared: Any) -> "ResonanceRegressionTask":
        cfg = dict(cfg)
        cfg.pop("kind", None)
        cfg.pop("name", None)

        # allow signal_class_indices to be specified by class names that
        # resolve against the shared dataset class list
        sig_idx_raw = cfg.pop("signal_class_indices", None)
        sig_names = cfg.pop("signal_class_names", None)

        signal_class_indices: list[int] | None
        if sig_names is not None:
            classes = list(shared.get("classes", []) or [])
            if not classes:
                raise ValueError("ResonanceRegressionTask: `signal_class_names` requires the shared `classes` list.")

            name_to_idx = {n: i for i, n in enumerate(classes)}
            try:
                signal_class_indices = [name_to_idx[n] for n in sig_names]
            except KeyError as exc:
                raise ValueError(
                    f"ResonanceRegressionTask: signal class name {exc.args[0]!r} not in `classes`."
                ) from exc
        elif sig_idx_raw is not None:
            signal_class_indices = [int(i) for i in sig_idx_raw]
        else:
            signal_class_indices = None

        loss_lambda = float(cfg.pop("lambda", 1.0))
        learnable_weight = bool(cfg.pop("learnable_weight", False))
        raw_task_name = cfg.pop("task_name", None)
        task_name = str(raw_task_name) if raw_task_name is not None else None

        if "target_mass_gev" not in cfg:
            raise ValueError("ResonanceRegressionTask: `target_mass_gev` is required.")

        target_mass_gev = float(cfg.pop("target_mass_gev"))
        consistency_field = cfg.pop("consistency_field", None)
        consistency_modality = str(cfg.pop("consistency_modality", "events"))
        signal_weight = float(cfg.pop("signal_weight", 1.0))
        consistency_weight = float(cfg.pop("consistency_weight", 0.5))
        sigma_min = float(cfg.pop("sigma_min", 1.0e-3))

        raw_head = cfg.pop("head", None)
        head_config = build_head_config(raw_head) if raw_head is not None else None

        return cls(
            signal_class_indices=signal_class_indices,
            target_mass_gev=target_mass_gev,
            consistency_field=consistency_field,
            consistency_modality=consistency_modality,
            signal_weight=signal_weight,
            consistency_weight=consistency_weight,
            sigma_min=sigma_min,
            loss_lambda=loss_lambda,
            head_config=head_config,
            learnable_weight=learnable_weight,
            task_name=task_name,
        )
