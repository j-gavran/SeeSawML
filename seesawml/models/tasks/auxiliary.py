import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import torch
import torch.nn.functional as F
from torch import nn
from torchmetrics.functional.classification import binary_auroc

from seesawml.models.tasks.base import HeadConfig, Task, build_head_config, make_head
from seesawml.registry import register_task
from seesawml.utils.constants import DEFAULT_PARTICLE_MASSES, EPS, OBJECTS_SHORT_NAMES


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
    massless approximation `E = pT cosh(eta)` is used.
    """

    modality: str
    pt: str
    eta: str
    phi: str
    energy: str | None = None
    rest_mass: float | None = None
    valid: str | None = "valid"


def _parse_rest_mass(value: Any, *, modality: str) -> float | None:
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
        return float(looked_up)

    return float(value)


def _parse_modality_spec(entry: Any) -> ModalityKinematicSpec:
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
        rest_mass=_parse_rest_mass(entry.get("rest_mass", None), modality=modality),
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
                    "but `cu_seqlens` is missing — cannot reduce per event."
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


def _deep_clone_inputs(
    inputs: Mapping[str, Mapping[str, torch.Tensor]],
) -> dict[str, dict[str, torch.Tensor]]:
    """Shallow-clone the dict-of-dicts so callers can mutate values."""
    out: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in inputs.items():
        out[k] = dict(v)
    return out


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
    (E, |p_T|, p_z) compatible with `PhiRotationConsistencyTask`.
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
    ) -> None:
        if learnable_weight:
            raise ValueError("EnergyMomentumTask: `learnable_weight=True` is not supported.")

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
                    rest_mass=_parse_rest_mass("default", modality="el"),
                ),
                ModalityKinematicSpec(
                    modality="mu",
                    pt="mu_pt",
                    eta="mu_eta",
                    phi="mu_phi",
                    rest_mass=_parse_rest_mass("default", modality="mu"),
                ),
            ]
            self.modalities: list[ModalityKinematicSpec] = default_specs
        else:
            self.modalities = [_parse_modality_spec(m) for m in modalities]

    @property
    def _n_components(self) -> int:
        return 3 if self.phi_invariant else 4

    @property
    def output_dim(self) -> int:
        return 2 * self._n_components

    def build_head(self, embedding_dim: int, head_config: HeadConfig | None = None) -> nn.Module:
        return make_head(embedding_dim, self.output_dim, self._resolve_head_config(head_config))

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

        raw_mods = cfg.pop("modalities", None)

        modalities: list[ModalityKinematicSpec | Mapping[str, Any]] | None
        if raw_mods is None:
            modalities = None
        else:
            modalities = [_parse_modality_spec(entry) for entry in raw_mods]

        return cls(
            modalities=modalities,
            sigma_min=sigma_min,
            loss_lambda=loss_lambda,
            head_config=head_config,
            learnable_weight=learnable_weight,
            task_name=task_name,
            phi_invariant=phi_invariant,
        )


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

    def build_head(self, embedding_dim: int, head_config: HeadConfig | None = None) -> nn.Module:
        return make_head(embedding_dim, self.output_dim, self._resolve_head_config(head_config))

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


@register_task
class WeightPredictionTask(Task):
    """Regress the MC event weight `view.w` from the event representation.

    `view.w` is the fully-composed analysis weight - cross-section x
    luminosity x efficiency x MC generator weight - so its magnitude
    encodes all of those factors. NLO MC samples have physical negative
    weights from real-virtual subtractions, so the sign carries information
    that should not be discarded.

    Three-headed (`output_dim=3`):
      * scalar 0 -> `mu` for `log_b(|w| + eps)`.
      * scalar 1 -> `rho`, mapped to `sigma = softplus(rho) + sigma_min`.
        Magnitude branch loss is the Gaussian NLL
        `0.5 * ((target - mu) / sigma)^2 + log sigma`.
      * scalar 2 -> sign logit, BCE-trained against `target = (w > 0)`.

    Combined loss: `mag_weight * nll_log_mag + sign_weight * bce_sign`.
    """

    name = "weight_prediction"

    def __init__(
        self,
        log_base: float = 10.0,
        mag_weight: float = 1.0,
        sign_weight: float = 1.0,
        sigma_min: float = 1.0e-3,
        loss_lambda: float = 1.0,
        head_config: HeadConfig | None = None,
        learnable_weight: bool = False,
        task_name: str | None = None,
    ) -> None:
        if learnable_weight:
            raise ValueError("WeightPredictionTask: `learnable_weight=True` is not supported.")

        super().__init__(
            loss_lambda=loss_lambda,
            head_config=head_config,
            learnable_weight=False,
            task_name=task_name,
        )
        self.log_base = float(log_base)
        if self.log_base <= 1.0:
            raise ValueError(f"log_base must be > 1.0, got {self.log_base}.")

        self._log_base_t = math.log(self.log_base)
        self.mag_weight = mag_weight
        self.sign_weight = sign_weight
        self.sigma_min = float(sigma_min)

    @property
    def output_dim(self) -> int:
        return 3

    def build_head(self, embedding_dim: int, head_config: HeadConfig | None = None) -> nn.Module:
        return make_head(embedding_dim, self.output_dim, self._resolve_head_config(head_config))

    def _log_target(self, w: torch.Tensor) -> torch.Tensor:
        # log_b(|w| + eps) = ln(|w| + eps) / ln(b)
        return torch.log(w.abs() + EPS) / self._log_base_t

    @staticmethod
    def _sign_target(w: torch.Tensor) -> torch.Tensor:
        return (w >= 0.0).to(w.dtype)

    @staticmethod
    def _sign_auc(sign_logit: torch.Tensor, sign_target: torch.Tensor) -> torch.Tensor:
        """ROC AUC of the sign logit against the positive-weight target."""
        target = (sign_target > 0.5).long().reshape(-1)
        n_pos = int(target.sum())
        if n_pos == 0 or n_pos == target.numel():
            return sign_logit.new_tensor(0.5)
        return binary_auroc(sign_logit.reshape(-1).float(), target)

    def _split_logits(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu = logits[..., 0]
        sigma = F.softplus(logits[..., 1]) + self.sigma_min
        sign_logit = logits[..., 2]
        return mu, sigma, sign_logit

    def loss(self, logits: torch.Tensor, view: Any, stage: str | None = None) -> torch.Tensor:
        mu, sigma, sign_logit = self._split_logits(logits)

        log_target = self._log_target(view.w).to(mu.dtype)
        sign_target = self._sign_target(view.w).to(sign_logit.dtype)

        mag_loss = (0.5 * ((log_target - mu) / sigma).pow(2) + torch.log(sigma)).mean()
        sign_loss = F.binary_cross_entropy_with_logits(sign_logit, sign_target)
        return self.mag_weight * mag_loss + self.sign_weight * sign_loss

    def metrics(self, logits: torch.Tensor, view: Any) -> dict[str, torch.Tensor]:
        mu, sigma, sign_logit = self._split_logits(logits)

        log_target = self._log_target(view.w).to(mu.dtype)
        sign_target = self._sign_target(view.w)

        return {
            "mae_log_w": (mu - log_target).abs().mean(),
            "sigma_log_w_mean": sigma.mean(),
            "sign_auc": self._sign_auc(sign_logit, sign_target),
        }

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], **shared: Any) -> "WeightPredictionTask":
        cfg = dict(cfg)
        cfg.pop("kind", None)
        cfg.pop("name", None)

        loss_lambda = float(cfg.pop("lambda", 1.0))
        learnable_weight = bool(cfg.pop("learnable_weight", False))
        raw_task_name = cfg.pop("task_name", None)
        task_name = str(raw_task_name) if raw_task_name is not None else None
        log_base = float(cfg.pop("log_base", 10.0))
        mag_weight = float(cfg.pop("mag_weight", 1.0))
        sign_weight = float(cfg.pop("sign_weight", 1.0))
        sigma_min = float(cfg.pop("sigma_min", 1.0e-3))
        raw_head = cfg.pop("head", None)
        head_config = build_head_config(raw_head) if raw_head is not None else None

        return cls(
            log_base=log_base,
            mag_weight=mag_weight,
            sign_weight=sign_weight,
            sigma_min=sigma_min,
            loss_lambda=loss_lambda,
            head_config=head_config,
            learnable_weight=learnable_weight,
            task_name=task_name,
        )


class ConsistencyTask(Task):
    """Base for tasks that need a second forward pass with augmented inputs.

    Subclasses override `augment_inputs` (returns a freshly cloned
    `inputs` dict with augmentations applied) and `consistency_loss`
    (compares the original head output against the augmented head output).

    `UnifiedLightningModule` recognizes this protocol via the class
    attribute `requires_aux_pass` and reroutes the loss path
    accordingly - the standard `Task.loss` is not called. The trainer
    also caches the augmented logits so [`consistency_metrics`][]
    can report invariance diagnostics on val/test without running a
    third forward.

    Default [`consistency_metrics`][] reports two SimCLR-style numbers:

    * `align_cos_sim` - mean cosine similarity between the original
      and augmented projections. Approaches `1.0` when the
      representation is exactly invariant to the augmentation.
    * `top1_align_acc` - fraction of events for which the augmented
      projection of event `i` is closer to the original projection of
      event `i` than to any other event in the batch. `1.0` means
      the network distinguishes positives from negatives perfectly;
      `1/B` is chance level.
    """

    requires_aux_pass: bool = True

    # subclasses set this - the projection-head output dim (D in (B, D))
    projection_dim: int = 64

    @property
    def output_dim(self) -> int:
        return int(self.projection_dim)

    def build_head(self, embedding_dim: int, head_config: HeadConfig | None = None) -> nn.Module:
        return make_head(embedding_dim, self.output_dim, self._resolve_head_config(head_config))

    def augment_inputs(
        self,
        inputs: Mapping[str, Mapping[str, torch.Tensor]],
    ) -> dict[str, dict[str, torch.Tensor]]:
        """Return augmented inputs that the model should map close to the original."""
        raise NotImplementedError

    def consistency_loss(
        self,
        orig_logits: torch.Tensor,
        aug_logits: torch.Tensor,
        view: Any,
        stage: str | None = None,
    ) -> torch.Tensor:
        """Compute the consistency loss between original and augmented heads."""
        raise NotImplementedError

    def consistency_metrics(
        self,
        orig_logits: torch.Tensor,
        aug_logits: torch.Tensor,
        view: Any,
    ) -> dict[str, torch.Tensor]:
        """Invariance diagnostics on the (orig, aug) projection pair.

        Default impl returns `align_cos_sim` (mean cosine similarity,
        invariance proxy) and `top1_align_acc` (positive-vs-negative
        separability, well-defined for batch size >= 2).
        """
        z1 = F.normalize(orig_logits, dim=-1)
        z2 = F.normalize(aug_logits, dim=-1)
        out: dict[str, torch.Tensor] = {"align_cos_sim": (z1 * z2).sum(dim=-1).mean()}
        B = z1.shape[0]
        if B >= 2:
            sim = z1 @ z2.T
            target = torch.arange(B, device=sim.device)
            out["top1_align_acc"] = (sim.argmax(dim=-1) == target).to(z1.dtype).mean()
        return out

    def loss(self, logits: torch.Tensor, view: Any, stage: str | None = None) -> torch.Tensor:
        # Should never be called - UnifiedLightningModule routes consistency tasks through `consistency_loss`
        raise RuntimeError(
            f"{type(self).__name__}.loss(): consistency tasks must be called via "
            "UnifiedLightningModule's aux-pass path."
        )


def _info_nce_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float) -> torch.Tensor:
    """SimCLR-style symmetric InfoNCE loss.

    Given paired embeddings `z1, z2` of shape `(B, D)`, treats
    `(z1[i], z2[i])` as positive and all other pairs as negatives.

    Returns the symmetric average of the two cross-entropies - non-trivial
    even when the network is free to output a constant, because the
    constant collapses similarity to a uniform 1.0 and the cross-entropy
    against `range(B)` blows up.
    """
    B = z1.shape[0]
    if B < 2:
        # InfoNCE needs negatives - fall back to plain MSE on a single-event batch
        z1n = F.normalize(z1, dim=-1)
        z2n = F.normalize(z2, dim=-1)
        return (z1n - z2n).pow(2).sum(dim=-1).mean()

    z1n = F.normalize(z1, dim=-1)
    z2n = F.normalize(z2, dim=-1)

    sim = (z1n @ z2n.T) / max(temperature, EPS)  # (B, B)
    target = torch.arange(B, device=sim.device)

    return 0.5 * (F.cross_entropy(sim, target) + F.cross_entropy(sim.T, target))


def _rotate_phi(
    inputs: Mapping[str, Mapping[str, torch.Tensor]],
    phi_field_per_modality: Mapping[str, str],
    metphi_modality: str = "events",
    metphi_field: str = "metphi",
    same_per_event: bool = True,
) -> dict[str, dict[str, torch.Tensor]]:
    """Rotate every phi field by the same per-event random angle.

    Phi rotations are a strict symmetry of pp collisions, so the
    model representation should be exactly invariant.
    """
    out = _deep_clone_inputs(inputs)

    # work out a batch size from any modality that's present
    batch_size: int | None = None
    device = None
    dtype = None
    for mod_key, phi_field in phi_field_per_modality.items():
        if mod_key in inputs and phi_field in inputs[mod_key]:
            t = inputs[mod_key][phi_field]
            batch_size = t.shape[0]
            device = t.device
            dtype = t.dtype
            break

    if batch_size is None and metphi_modality in inputs and metphi_field in inputs[metphi_modality]:
        t = inputs[metphi_modality][metphi_field]
        batch_size = t.shape[0]
        device = t.device
        dtype = t.dtype

    if batch_size is None:
        return out  # nothing to rotate

    if same_per_event:
        dphi = (torch.rand(batch_size, device=device, dtype=dtype) * 2.0 - 1.0) * math.pi
    else:
        dphi = (torch.rand((), device=device, dtype=dtype) * 2.0 - 1.0) * math.pi
        dphi = dphi.expand(batch_size)

    for mod_key, phi_field in phi_field_per_modality.items():
        if mod_key not in out or phi_field not in out[mod_key]:
            continue
        phi = out[mod_key][phi_field]

        # broadcast (B,) over particle axis
        out[mod_key][phi_field] = phi + dphi.view(-1, *([1] * (phi.dim() - 1))).to(phi.dtype)

    if metphi_modality in out and metphi_field in out[metphi_modality]:
        metphi = out[metphi_modality][metphi_field]
        out[metphi_modality][metphi_field] = metphi + dphi.to(metphi.dtype)

    return out


@register_task
class PhiRotationConsistencyTask(ConsistencyTask):
    """Phi-rotation invariance via InfoNCE.

    Pp collisions are azimuthally symmetric: rotating every particle by a
    common phi shift leaves the underlying physics unchanged. The model
    representation should respect that symmetry. We measure it by running
    the backbone twice - once on the original event, once with every phi
    coordinate (jets, leptons, MET) shifted by a random per-event angle -
    and applying SimCLR-style InfoNCE on the head outputs.
    """

    name = "phi_rotation_consistency"

    def __init__(
        self,
        projection_dim: int = 64,
        temperature: float = 0.1,
        phi_fields: Mapping[str, str] | None = None,
        rotate_met: bool = True,
        loss_lambda: float = 1.0,
        head_config: HeadConfig | None = None,
        learnable_weight: bool = False,
        task_name: str | None = None,
    ) -> None:
        super().__init__(
            loss_lambda=loss_lambda,
            head_config=head_config,
            learnable_weight=learnable_weight,
            task_name=task_name,
        )

        self.projection_dim = projection_dim
        self.temperature = temperature

        if self.temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {self.temperature}.")

        if phi_fields is not None:
            self.phi_fields: dict[str, str] = dict(phi_fields)
        else:
            self.phi_fields = {"jet": "jet_phi", "el": "el_phi", "mu": "mu_phi"}

        self.rotate_met = rotate_met

    def augment_inputs(
        self,
        inputs: Mapping[str, Mapping[str, torch.Tensor]],
    ) -> dict[str, dict[str, torch.Tensor]]:
        return _rotate_phi(
            inputs,
            phi_field_per_modality=self.phi_fields,
            metphi_modality="events" if self.rotate_met else "<absent>",
        )

    def consistency_loss(
        self,
        orig_logits: torch.Tensor,
        aug_logits: torch.Tensor,
        view: Any,
        stage: str | None = None,
    ) -> torch.Tensor:
        return _info_nce_loss(orig_logits, aug_logits, temperature=self.temperature)

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], **shared: Any) -> "PhiRotationConsistencyTask":
        cfg = dict(cfg)
        cfg.pop("kind", None)
        cfg.pop("name", None)

        loss_lambda = float(cfg.pop("lambda", 1.0))
        learnable_weight = bool(cfg.pop("learnable_weight", False))
        raw_task_name = cfg.pop("task_name", None)
        task_name = str(raw_task_name) if raw_task_name is not None else None
        projection_dim = int(cfg.pop("projection_dim", 64))
        temperature = float(cfg.pop("temperature", 0.1))
        rotate_met = bool(cfg.pop("rotate_met", True))

        raw_phi_fields = cfg.pop("phi_fields", None)
        phi_fields = dict(raw_phi_fields) if raw_phi_fields is not None else None

        raw_head = cfg.pop("head", None)
        head_config = build_head_config(raw_head) if raw_head is not None else None

        return cls(
            projection_dim=projection_dim,
            temperature=temperature,
            phi_fields=phi_fields,
            rotate_met=rotate_met,
            loss_lambda=loss_lambda,
            head_config=head_config,
            learnable_weight=learnable_weight,
            task_name=task_name,
        )


@register_task
class PtSmearingConsistencyTask(ConsistencyTask):
    """Resolution-aware pT smearing via InfoNCE.

    Add multiplicative gaussian noise `N(1, sigma_pt)` to every visible
    particle's transverse momentum. Within detector resolution, the
    representation should be approximately unchanged. Builds robustness
    against detector noise.

    Two field maps drive the augmentation:

    * `pt_fields` - per-modality name of the transverse-momentum
      tensor to smear. Defaults to `{"jet": "jet_pt", "el": "el_pt",
      "mu": "mu_pt"}`.
    * `e_fields` - per-modality name of the energy tensor to scale
      by the same multiplicative factor as pT, where stored. Without
      this, energy and pT would drift out of sync (E ~ pT cosh eta is
      no longer satisfied), which is unphysical and easy for the
      backbone to detect via the (E, pT) ratio. Modalities for which
      the dataset doesn't carry an energy column should be omitted.
      Defaults to `{"jet": "jet_e"}` (electrons/muons typically have
      no separate energy column - massless approximation in use).
    """

    name = "pt_smearing_consistency"

    def __init__(
        self,
        projection_dim: int = 64,
        temperature: float = 0.1,
        sigma_pt: float = 0.05,
        pt_fields: Mapping[str, str] | None = None,
        e_fields: Mapping[str, str] | None = None,
        loss_lambda: float = 1.0,
        head_config: HeadConfig | None = None,
        learnable_weight: bool = False,
        task_name: str | None = None,
    ) -> None:
        super().__init__(
            loss_lambda=loss_lambda,
            head_config=head_config,
            learnable_weight=learnable_weight,
            task_name=task_name,
        )
        self.projection_dim = projection_dim
        self.temperature = temperature

        if self.temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {self.temperature}.")

        self.sigma_pt = sigma_pt
        if self.sigma_pt < 0.0:
            raise ValueError(f"sigma_pt must be >= 0, got {self.sigma_pt}.")

        if pt_fields is not None:
            self.pt_fields: dict[str, str] = dict(pt_fields)
        else:
            self.pt_fields = {"jet": "jet_pt", "el": "el_pt", "mu": "mu_pt"}

        if e_fields is not None:
            self.e_fields: dict[str, str] = dict(e_fields)
        else:
            self.e_fields = {"jet": "jet_e"}

    def augment_inputs(
        self,
        inputs: Mapping[str, Mapping[str, torch.Tensor]],
    ) -> dict[str, dict[str, torch.Tensor]]:
        out = _deep_clone_inputs(inputs)
        for mod_key, pt_field in self.pt_fields.items():
            if mod_key not in out or pt_field not in out[mod_key]:
                continue

            pt = out[mod_key][pt_field]
            noise = torch.randn_like(pt) * self.sigma_pt + 1.0

            noise = noise.clamp_min(EPS)
            out[mod_key][pt_field] = pt * noise

            # scale energy by the same factor when present (keeps E ~ pT cosh(eta)
            # consistent - a more physical augmentation than smearing pt alone)
            e_field = self.e_fields.get(mod_key, None)
            if e_field is not None and e_field in out[mod_key]:
                out[mod_key][e_field] = out[mod_key][e_field] * noise

        return out

    def consistency_loss(
        self,
        orig_logits: torch.Tensor,
        aug_logits: torch.Tensor,
        view: Any,
        stage: str | None = None,
    ) -> torch.Tensor:
        return _info_nce_loss(orig_logits, aug_logits, temperature=self.temperature)

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], **shared: Any) -> "PtSmearingConsistencyTask":
        cfg = dict(cfg)
        cfg.pop("kind", None)
        cfg.pop("name", None)

        loss_lambda = float(cfg.pop("lambda", 1.0))
        learnable_weight = bool(cfg.pop("learnable_weight", False))
        raw_task_name = cfg.pop("task_name", None)
        task_name = str(raw_task_name) if raw_task_name is not None else None
        projection_dim = int(cfg.pop("projection_dim", 64))
        temperature = float(cfg.pop("temperature", 0.1))
        sigma_pt = float(cfg.pop("sigma_pt", 0.05))

        raw_pt_fields = cfg.pop("pt_fields", None)
        if raw_pt_fields is not None:
            pt_fields: dict[str, str] | None = dict(raw_pt_fields)
        else:
            pt_fields = None

        raw_e_fields = cfg.pop("e_fields", None)
        if raw_e_fields is not None:
            e_fields: dict[str, str] | None = dict(raw_e_fields)
        else:
            e_fields = None

        raw_head = cfg.pop("head", None)
        head_config = build_head_config(raw_head) if raw_head is not None else None

        return cls(
            projection_dim=projection_dim,
            temperature=temperature,
            sigma_pt=sigma_pt,
            pt_fields=pt_fields,
            e_fields=e_fields,
            loss_lambda=loss_lambda,
            head_config=head_config,
            learnable_weight=learnable_weight,
            task_name=task_name,
        )


@register_task
class ParticleDropoutConsistencyTask(ConsistencyTask):
    """Random particle-dropout consistency via InfoNCE.

    Independently drop each particle with probability `dropout_p`
    (set `valid=False`). The detector occasionally fails to reconstruct
    soft particles. The representation should not depend on the exact
    set of low-impact particles present.
    """

    name = "particle_dropout_consistency"

    def __init__(
        self,
        projection_dim: int = 64,
        temperature: float = 0.1,
        dropout_p: float = 0.1,
        modalities: Iterable[str] | None = None,
        loss_lambda: float = 1.0,
        head_config: HeadConfig | None = None,
        learnable_weight: bool = False,
        task_name: str | None = None,
    ) -> None:
        super().__init__(
            loss_lambda=loss_lambda,
            head_config=head_config,
            learnable_weight=learnable_weight,
            task_name=task_name,
        )
        self.projection_dim = projection_dim
        self.temperature = temperature

        if self.temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {self.temperature}.")

        self.dropout_p = dropout_p
        if not 0.0 <= self.dropout_p < 1.0:
            raise ValueError(f"dropout_p must be in [0, 1), got {self.dropout_p}.")

        self.modalities: list[str] = list(modalities if modalities is not None else ["jet", "el", "mu"])

    def augment_inputs(
        self,
        inputs: Mapping[str, Mapping[str, torch.Tensor]],
    ) -> dict[str, dict[str, torch.Tensor]]:
        out = _deep_clone_inputs(inputs)
        for mod_key in self.modalities:
            if mod_key not in out:
                continue

            mod = out[mod_key]
            valid = mod.get("valid", None)
            if valid is None:
                continue

            B, N = valid.shape
            keep = torch.rand(B, N, device=valid.device) > self.dropout_p
            new_valid = valid & keep

            # rescue: never drop *every* particle in an event
            event_has_any = new_valid.any(dim=1, keepdim=True)
            new_valid = torch.where(event_has_any, new_valid, valid)

            mod["valid"] = new_valid

        return out

    def consistency_loss(
        self,
        orig_logits: torch.Tensor,
        aug_logits: torch.Tensor,
        view: Any,
        stage: str | None = None,
    ) -> torch.Tensor:
        return _info_nce_loss(orig_logits, aug_logits, temperature=self.temperature)

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], **shared: Any) -> "ParticleDropoutConsistencyTask":
        cfg = dict(cfg)
        cfg.pop("kind", None)
        cfg.pop("name", None)

        loss_lambda = float(cfg.pop("lambda", 1.0))
        learnable_weight = bool(cfg.pop("learnable_weight", False))
        raw_task_name = cfg.pop("task_name", None)
        task_name = str(raw_task_name) if raw_task_name is not None else None
        projection_dim = int(cfg.pop("projection_dim", 64))
        temperature = float(cfg.pop("temperature", 0.1))
        dropout_p = float(cfg.pop("dropout_p", 0.1))
        raw_modalities = cfg.pop("modalities", None)
        modalities = list(raw_modalities) if raw_modalities is not None else None

        raw_head = cfg.pop("head", None)
        head_config = build_head_config(raw_head) if raw_head is not None else None

        return cls(
            projection_dim=projection_dim,
            temperature=temperature,
            dropout_p=dropout_p,
            modalities=modalities,
            loss_lambda=loss_lambda,
            head_config=head_config,
            learnable_weight=learnable_weight,
            task_name=task_name,
        )
