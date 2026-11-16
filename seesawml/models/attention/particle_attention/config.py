from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any

from omegaconf import DictConfig

from seesawml.models.attention.particle_attention.ftag import FTAG_QUANTITIES
from seesawml.models.attention.particle_attention.met import (
    METParticleFeatureCalculator,
    met_pairwise_channel_names,
)
from seesawml.models.attention.rank3_attention.rank3_config import Rank3Config, _build_rank3_config
from seesawml.models.model_config import ModelConfig
from seesawml.utils.constants import DEFAULT_PARTICLE_MASSES, MOMENTUM_UNITS, OBJECTS_SHORT_NAMES
from seesawml.utils.logging import logger

if TYPE_CHECKING:
    from seesawml.models.attention.config import AttentionEncoderConfig


@dataclass(frozen=True)
class METConfig:
    """Per-modality MET pairwise-channel block (`particle_attention.modalities[*].met`).

    MET is event-level (one `(pt, phi)` per event). Each particle gets
    MET-relationship features via `METParticleFeatureCalculator`,
    and each pair (i, j) contributes the symmetric channels
    `(f_i + f_j, |f_i - f_j|)` per quantity to the shared pairwise embedder.
    Declaring the block on a modality opts that modality's tokens into the MET
    channels - the per-pair gate is OR-style (a pair keeps the channels when
    either token's modality declares them).

    All modalities that declare the block must declare it identically - the
    per-particle MET features are computed once for every participating particle.

    Fields
    ------
    event_modality
        Key under `batch` that holds the event-level MET fields (typically
        the one configured on the `events` embedder).
    pt, phi
        Column names within that modality dict carrying MET magnitude and azimuth.
    quantities
        MET-particle features computed by `METParticleFeatureCalculator`.
        Each contributes two pairwise channels (`met_<q>_sum`, `met_<q>_absdiff`).
        The channels are always symmetric - the unified pairwise calculator
        mirrors the lower triangle to the upper one.
    """

    event_modality: str = "events"
    pt: str = "met"
    phi: str = "metphi"
    quantities: tuple[str, ...] = ("cos_dphi", "sin_dphi", "ln_m_t")

    def __post_init__(self) -> None:
        if not self.quantities:
            raise ValueError("METConfig: `quantities` must be non-empty.")

        unknown = [q for q in self.quantities if q not in METParticleFeatureCalculator.AVAILABLE_QUANTITIES]
        if unknown:
            raise ValueError(
                f"METConfig: unknown quantities {unknown}. "
                f"Available: {METParticleFeatureCalculator.AVAILABLE_QUANTITIES}."
            )

    @property
    def channel_names(self) -> tuple[str, ...]:
        """Pairwise channel names contributed to the shared embedder."""
        return met_pairwise_channel_names(self.quantities)


@dataclass(frozen=True)
class METInjectionConfig:
    """`particle_attention.met_injection` - per-particle MET token injection.

    MET-particle features are embedded to per-particle `(B, N, D)` tokens via `METFeatureEmbedder`
    and combined with the stream tokens by `METInjector`. Presence of the block enables injection.
    Independent of the per-modality `met:` pairwise blocks - either can be used without the other.

    Fields
    ------
    event_modality, pt, phi
        Where to read the event-level MET, as in `METConfig`.
    quantities
        MET-particle features fed to the injection embedder.
    mode
        `"add"` or `"gate"`.
    gate_init_bias
        Initial bias of the gate MLP's final linear layer when `mode="gate"`.
        `0.0` (default) gives a symmetric `sigmoid(0) = 0.5` starting point.
    embedding_dim
        Output dim of `METFeatureEmbedder`. `None` (default) matches the
        backbone's embedding width.
    hidden_dim
        Hidden width of the `METFeatureEmbedder` MLP trunk.
    """

    event_modality: str = "events"
    pt: str = "met"
    phi: str = "metphi"
    quantities: tuple[str, ...] = ("cos_dphi", "sin_dphi", "ln_m_t")
    mode: str = "add"
    gate_init_bias: float = 0.0
    embedding_dim: int | None = None
    hidden_dim: int = 32

    def __post_init__(self) -> None:
        if not self.quantities:
            raise ValueError("METInjectionConfig: `quantities` must be non-empty.")

        unknown = [q for q in self.quantities if q not in METParticleFeatureCalculator.AVAILABLE_QUANTITIES]
        if unknown:
            raise ValueError(
                f"METInjectionConfig: unknown quantities {unknown}. "
                f"Available: {METParticleFeatureCalculator.AVAILABLE_QUANTITIES}."
            )

        if self.mode not in ("add", "gate"):
            raise ValueError(f"METInjectionConfig: `mode` must be 'add' or 'gate', got {self.mode!r}.")


@dataclass(frozen=True)
class FTagConfig:
    """Per-modality static flavor-tag channel block (`particle_attention.modalities[*].ftag`).

    Contributes symmetric per-pair flavor channels to the shared pairwise
    embedder, all built from one fixed per-bin charm weight `w[bin]` applied to
    the per-jet quantile:

    - `ftag_min`         : `min(w_i, w_j)`
    - `ftag_prod`        : `w_i * w_j`
    - `ftag_mass_window` : `(w_i * w_j) * exp(-((m_ij - mu)^2) / (2 sigma^2))`

    Fields
    ------
    flavor
        The per-jet quantile column (e.g. `jet_ftag_quantile`) feeding the channels.
    quantities
        Which per-pair flavor channels to include (subset of
        `{ftag_min, ftag_prod, ftag_mass_window}`).
    ftag_mass_mu, ftag_mass_sigma
        Fixed center / width of the Gaussian mass window, in the units of the momentum fields: the YAML gives them
        in GeV, which `particle_attention.momentum_unit` converts.
    ftag_num_bins
        Number of bins for the per-bin weight `w[bin]` (default 8).
    prior_weights
        Optional `{quantile_bin: weight}` map setting individual bins, e.g. a
        charm prior. Bins absent from the map use the neutral `0.5`.
    zero_bins
        Optional list of quantile bins whose weight is forced to exactly `0`,
        excluding their jets from the channels (e.g. `[-1, 0]` to drop
        untagged and light jets).
    """

    flavor: str
    quantities: tuple[str, ...] = FTAG_QUANTITIES
    ftag_mass_mu: float = 110.0
    ftag_mass_sigma: float = 25.0
    ftag_num_bins: int = 8
    prior_weights: dict[int, float] | None = None
    zero_bins: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not self.quantities:
            raise ValueError("FTagConfig: `quantities` must be non-empty.")

        unknown = [q for q in self.quantities if q not in FTAG_QUANTITIES]
        if unknown:
            raise ValueError(f"FTagConfig: unknown quantities {unknown}. Available: {sorted(FTAG_QUANTITIES)}.")

        if self.ftag_mass_sigma <= 0.0:
            raise ValueError(f"FTagConfig: `ftag_mass_sigma` must be positive, got {self.ftag_mass_sigma}.")

        if self.prior_weights is not None:
            for bin_idx, weight in self.prior_weights.items():
                if not -1 <= bin_idx <= self.ftag_num_bins - 2:
                    raise ValueError(
                        f"FTagConfig: prior_weights bin {bin_idx} out of range [-1, {self.ftag_num_bins - 2}]."
                    )
                if not 0.0 <= weight <= 1.0:
                    raise ValueError(f"FTagConfig: prior_weights[{bin_idx}] = {weight} must be in [0, 1].")

        if self.zero_bins is not None:
            for bin_idx in self.zero_bins:
                if not -1 <= bin_idx <= self.ftag_num_bins - 2:
                    raise ValueError(
                        f"FTagConfig: zero_bins bin {bin_idx} out of range [-1, {self.ftag_num_bins - 2}]."
                    )


@dataclass(frozen=True)
class ParticleFeatureSpec:
    """Per-modality particle spec - explicit field names + per-modality quantities.

    Energy resolution rules (validated at construction):
      - if `energy` is given, it points at a real column and `rest_mass` is irrelevant.
      - if `energy` is `None`, `rest_mass` must be a positive float
        so we can derive energy via `derive_energy_from_mass`.
      - passing both an `energy` field and a `rest_mass` is allowed -
        the energy column wins, the mass is unused.

    `quantities` is the list of kinematic pairwise features computed for this
    modality. The optional `met` / `ftag` blocks opt the modality into the
    static MET / flavor-tag pairwise channels. Per-pair gating is OR-style: a
    channel is active for the (i, j) pair if at least one of the two tokens'
    modalities lists it.
    """

    object_name: str
    pt: str
    eta: str
    phi: str
    energy: str | None = None
    rest_mass: float | None = None
    quantities: tuple[str, ...] = ()
    met: METConfig | None = None
    ftag: FTagConfig | None = None

    def __post_init__(self) -> None:
        if not self.quantities:
            raise ValueError(f"ParticleFeatureSpec({self.object_name!r}): `quantities` must be non-empty!")

        if self.energy is None and (self.rest_mass is None or self.rest_mass <= 0.0):
            raise ValueError(
                f"ParticleFeatureSpec({self.object_name!r}): when no `energy` field is provided, "
                "`rest_mass` must be a float (or `'default'` in the YAML, which the parser "
                f"looks up in {DEFAULT_PARTICLE_MASSES})."
            )


@dataclass(frozen=True)
class PairwiseEmbedderConfig:
    """`particle_attention.pairwise_embedder` - the shared pairwise-bias embedder.

    Fields
    ------
    embedding_dim
        Trunk width. `None` (default) matches the backbone's embedding width.
    depth
        Number of stacked feed-forward blocks (default 2).
    activation
        Feed-forward block variant: `ReLU`, `GELU`, `GeGLU` or `SwiGLU`
        (case-insensitive, default `SwiGLU`).
    mult
        Hidden multiplier inside each feed-forward block (default 2.0).
    dropout
        Dropout inside the feed-forward blocks (default 0.0).
    norm_type
        Pre-normalization inside each feed-forward block (`LayerNorm`,
        `RMSNorm`, ...). `None` (default) adds no norm.
    residual
        Residual connection around each stacked block (default true).
    input_norm
        Standardise the raw pair channels with a masked batch norm (default true).
    per_layer_bias
        One head projection per encoder layer instead of a single shared bias
        (default false).
    per_layer_affine
        One shared head projection, rescaled and shifted per encoder layer and
        attention head (default false). Exclusive with `per_layer_bias`.
    zero_init_head
        Zero the head projections so the bias starts at exactly zero (default
        false). For a pretrained encoder that never saw these pair channels.
    """

    embedding_dim: int | None = None
    depth: int = 2
    activation: str = "SwiGLU"
    mult: float = 2.0
    dropout: float = 0.0
    norm_type: str | None = None
    residual: bool = True
    input_norm: bool = True
    per_layer_bias: bool = False
    per_layer_affine: bool = False
    zero_init_head: bool = False

    def __post_init__(self) -> None:
        if self.per_layer_bias and self.per_layer_affine:
            raise ValueError("`per_layer_bias` and `per_layer_affine` are both true.")


@dataclass
class ParticleAttentionConfig:
    """Per-modality particle-attention spec - every quantity is declared per-modality.

    The kinematic, MET and flavor-tag pairwise channels all feed one shared
    `PairwiseFeaturesEmbedder` configured via `pairwise_embedder`.
    `met_injection` configures the separate MET token-injection path.
    """

    specs: list[ParticleFeatureSpec]
    met_injection: METInjectionConfig | None = None
    pairwise_embedder: PairwiseEmbedderConfig = field(default_factory=PairwiseEmbedderConfig)
    rank3_config: Rank3Config | None = None
    log_kind: str = "log1p"
    kinematics_dtype: str = "float32"
    momentum_unit: str = "gev"
    met_unit: str | None = None  # `None` is `momentum_unit`

    def __post_init__(self) -> None:
        if self.kinematics_dtype not in ("float32", "float64"):
            raise ValueError(f"kinematics_dtype must be 'float32' or 'float64', got {self.kinematics_dtype!r}.")

        if self.momentum_unit not in MOMENTUM_UNITS:
            raise ValueError(f"momentum_unit must be one of {list(MOMENTUM_UNITS)}, got {self.momentum_unit!r}.")

        if self.met_unit is not None and self.met_unit not in MOMENTUM_UNITS:
            raise ValueError(f"met_unit must be one of {list(MOMENTUM_UNITS)}, got {self.met_unit!r}.")

        met_blocks = [spec.met for spec in self.specs if spec.met is not None]
        for met_block in met_blocks[1:]:
            if met_block != met_blocks[0]:
                raise ValueError("Every modality that declares a `met:` block must declare it identically.")

        ftag_blocks = [spec.ftag for spec in self.specs if spec.ftag is not None]
        for ftag_block in ftag_blocks[1:]:
            if replace(ftag_block, flavor=ftag_blocks[0].flavor) != ftag_blocks[0]:
                raise ValueError("Every modality that declares an `ftag:` block must declare it identically.")

    @property
    def met_scale(self) -> float:
        """Factor taking the MET `pt` column from `met_unit` to `momentum_unit`, `1.0` when they agree."""
        if self.met_unit is None:
            return 1.0
        return MOMENTUM_UNITS[self.met_unit] / MOMENTUM_UNITS[self.momentum_unit]

    @property
    def met_config(self) -> METConfig | None:
        """The shared MET pairwise block, or `None` when no modality declares one."""
        for spec in self.specs:
            if spec.met is not None:
                return spec.met
        return None

    @property
    def ftag_config(self) -> FTagConfig | None:
        """The shared ftag pairwise block, or `None` when no modality declares one."""
        for spec in self.specs:
            if spec.ftag is not None:
                return spec.ftag
        return None

    @cached_property
    def kinematic_quantities(self) -> tuple[str, ...]:
        """Union of per-modality kinematic quantities, in first-appearance order."""
        seen: list[str] = []
        seen_set: set[str] = set()
        for spec in self.specs:
            for q in spec.quantities:
                if q not in seen_set:
                    seen.append(q)
                    seen_set.add(q)
        return tuple(seen)

    @cached_property
    def all_quantities(self) -> tuple[str, ...]:
        """Full pairwise channel order: kinematic union, then MET, then ftag channels."""
        names = list(self.kinematic_quantities)

        met = self.met_config
        if met is not None:
            names.extend(met.channel_names)

        ftag = self.ftag_config
        if ftag is not None:
            names.extend(ftag.quantities)

        return tuple(names)

    @property
    def feature_dim(self) -> int:
        """Number of pairwise channels fed to the shared embedder."""
        return len(self.all_quantities)

    @property
    def modality_names(self) -> list[str]:
        """Ordered list of modality names that feed particle attention."""
        return [spec.object_name for spec in self.specs]

    def as_dict(self) -> dict[str, ParticleFeatureSpec]:
        return {spec.object_name: spec for spec in self.specs}

    def is_participating(self, modality_name: str) -> bool:
        """Check if a modality participates in particle attention."""
        return modality_name in self.modality_names

    def quantity_modality_mask(self, ordered_specs: list[ParticleFeatureSpec]) -> list[list[bool]]:
        """Per-modality, per-channel activation table.

        `ordered_specs` is the participating-modality order resolved
        by the backbone (composer's `main_names` filtered to specs).
        Returns a Python list-of-lists `mask[m][c]` indicating whether
        modality `m` enables channel `c` in the union channel layout
        (kinematic channels first, then MET, then ftag channels).
        """
        met = self.met_config
        ftag = self.ftag_config

        mask: list[list[bool]] = []
        for spec in ordered_specs:
            row: list[bool] = [q in spec.quantities for q in self.kinematic_quantities]
            if met is not None:
                row.extend([spec.met is not None] * len(met.channel_names))
            if ftag is not None:
                row.extend([spec.ftag is not None] * len(ftag.quantities))
            mask.append(row)
        return mask


def _parse_met_block(block: Mapping[str, Any], modality: str) -> METConfig:
    """Parse a `particle_attention.modalities[*].met` block.

    YAML format::

        - modality: jet
          ...
          met:
            event_modality: events        # default: 'events'
            pt: met                       # default: 'met'
            phi: metphi                   # default: 'metphi'
            quantities: [cos_dphi, sin_dphi, ln_m_t]
    """
    if not bool(block.get("pairwise_symmetric", True)):
        raise ValueError(
            f"particle_attention.modalities[{modality!r}].met: only the symmetric pairwise "
            "form is supported - the unified pairwise calculator mirrors the lower triangle "
            "to the upper one. Drop the `pairwise_symmetric` key."
        )

    quantities_raw = block.get("quantities", ["cos_dphi", "sin_dphi", "ln_m_t"])
    quantities = tuple(str(q) for q in quantities_raw)

    return METConfig(
        event_modality=str(block.get("event_modality", "events")),
        pt=str(block.get("pt", "met")),
        phi=str(block.get("phi", "metphi")),
        quantities=quantities,
    )


def _parse_ftag_block(block: Mapping[str, Any], modality: str, mass_scale: float = 1.0) -> FTagConfig:
    """Parse a `particle_attention.modalities[*].ftag` block.

    The mass window is given in GeV and returned in the units of the momentum fields, times `mass_scale`.

    YAML format::

        - modality: jet
          ...
          ftag:
            flavor: jet_ftag_quantile    # per-jet PCFT quantile column (required)
            ftag_mass_mu: 110.0          # fixed mass-window center (GeV, see `momentum_unit`)
            ftag_mass_sigma: 25.0        # fixed mass-window width (GeV, see `momentum_unit`)
            ftag_num_bins: 8
            quantities: [ftag_min, ftag_prod, ftag_mass_window]
            prior_weights: {3: 0.9, 6: 0.1}   # optional per-bin weights (default: all 0.5)
            zero_bins: [-1, 0]                 # optional bins forced to exactly 0 (excluded)
    """
    flavor = block.get("flavor", None)
    if flavor is None:
        raise ValueError(
            f"particle_attention.modalities[{modality!r}].ftag requires a `flavor` column (e.g. `jet_ftag_quantile`)."
        )

    raw_quantities = block.get("quantities", None)
    quantities = tuple(str(q) for q in raw_quantities) if raw_quantities is not None else FTAG_QUANTITIES

    raw_prior = block.get("prior_weights", None)
    prior_weights = {int(b): float(w) for b, w in dict(raw_prior).items()} if raw_prior is not None else None

    raw_zero = block.get("zero_bins", None)
    zero_bins = tuple(int(b) for b in raw_zero) if raw_zero is not None else None

    return FTagConfig(
        flavor=str(flavor),
        quantities=quantities,
        ftag_mass_mu=float(block.get("ftag_mass_mu", 110.0)) * mass_scale,
        ftag_mass_sigma=float(block.get("ftag_mass_sigma", 25.0)) * mass_scale,
        ftag_num_bins=int(block.get("ftag_num_bins", 8)),
        prior_weights=prior_weights,
        zero_bins=zero_bins,
    )


def _build_met_injection_config(particle_attention_cfg: Mapping[str, Any]) -> METInjectionConfig | None:
    """Build `METInjectionConfig` from a `particle_attention.met_injection` block.

    Presence of the block enables the MET token-injection path.

    YAML format::

        particle_attention:
          met_injection:
            event_modality: events        # default: 'events'
            pt: met                       # default: 'met'
            phi: metphi                   # default: 'metphi'
            quantities: [cos_dphi, sin_dphi, ln_m_t]
            mode: add                     # "add" | "gate"
            gate_init_bias: 0.0
            embedding_dim: null           # null = match backbone embedding_dim
            hidden_dim: 32
    """
    block = particle_attention_cfg.get("met_injection", None)
    if block is None:
        return None

    quantities_raw = block.get("quantities", ["cos_dphi", "sin_dphi", "ln_m_t"])
    quantities = tuple(str(q) for q in quantities_raw)

    embedding_dim_raw = block.get("embedding_dim", None)
    embedding_dim = int(embedding_dim_raw) if embedding_dim_raw is not None else None

    return METInjectionConfig(
        event_modality=str(block.get("event_modality", "events")),
        pt=str(block.get("pt", "met")),
        phi=str(block.get("phi", "metphi")),
        quantities=quantities,
        mode=str(block.get("mode", "add")),
        gate_init_bias=float(block.get("gate_init_bias", 0.0)),
        embedding_dim=embedding_dim,
        hidden_dim=int(block.get("hidden_dim", 32)),
    )


def _build_pairwise_embedder_config(particle_attention_cfg: Mapping[str, Any]) -> PairwiseEmbedderConfig:
    """Build `PairwiseEmbedderConfig` from a `particle_attention.pairwise_embedder` block.

    An absent block uses the defaults.

    YAML format::

        particle_attention:
          pairwise_embedder:
            embedding_dim: 128            # null = match backbone embedding_dim
            depth: 2
            activation: SwiGLU            # ReLU | GELU | GeGLU | SwiGLU
            mult: 2.0
            dropout: 0.1
            norm_type: RMSNorm            # null = no norm
            residual: true
            input_norm: true
            per_layer_bias: false
            per_layer_affine: false
            zero_init_head: false
    """
    block = particle_attention_cfg.get("pairwise_embedder", None)
    if block is None:
        return PairwiseEmbedderConfig()

    embedding_dim_raw = block.get("embedding_dim", None)
    embedding_dim = int(embedding_dim_raw) if embedding_dim_raw is not None else None

    norm_type_raw = block.get("norm_type", None)
    norm_type = str(norm_type_raw) if norm_type_raw is not None else None

    return PairwiseEmbedderConfig(
        embedding_dim=embedding_dim,
        depth=int(block.get("depth", 2)),
        activation=str(block.get("activation", "SwiGLU")),
        mult=float(block.get("mult", 2.0)),
        dropout=float(block.get("dropout", 0.0)),
        norm_type=norm_type,
        residual=bool(block.get("residual", True)),
        input_norm=bool(block.get("input_norm", True)),
        per_layer_bias=bool(block.get("per_layer_bias", False)),
        per_layer_affine=bool(block.get("per_layer_affine", False)),
        zero_init_head=bool(block.get("zero_init_head", False)),
    )


def _parse_rest_mass(value: Any, *, modality: str, short: str, mass_scale: float = 1.0) -> float | None:
    """Parse a YAML `rest_mass:` entry into `float | None`."""
    if value is None:
        return None

    if isinstance(value, str):
        if value.strip().lower() != "default":
            raise ValueError(
                f"particle_attention.modalities[{modality!r}].rest_mass: string value "
                f"{value!r} is not understood! use 'default', a number, or skip."
            )

        looked_up = DEFAULT_PARTICLE_MASSES.get(short, None)
        if looked_up is None:
            raise ValueError(
                f"particle_attention.modalities[{modality!r}].rest_mass='default' but "
                f"DEFAULT_PARTICLE_MASSES has no value for short name {short!r} - "
                "set rest_mass explicitly or add an `energy:` field."
            )
        return float(looked_up) * mass_scale

    return float(value) * mass_scale


def _parse_modality_entry(
    entry: Mapping[str, Any], embedders_cfg: Mapping[str, Any], mass_scale: float = 1.0
) -> ParticleFeatureSpec:
    """Parse a single `particle_attention.modalities` entry.

    Required keys: `modality`, `pt`, `eta`, `phi`, `quantities`.
    Optional keys: `energy`, `rest_mass` (number or `"default"`, in GeV),
    `met` (MET pairwise channels), `ftag` (flavor-tag pairwise channels).
    `mass_scale` takes the masses from GeV to the units of the momentum fields.
    """
    required = ("modality", "pt", "eta", "phi", "quantities")
    missing = [k for k in required if k not in entry]
    if missing:
        raise ValueError(f"particle_attention.modalities entry missing required keys {missing}. Got: {dict(entry)}.")

    modality = str(entry["modality"])
    if modality not in embedders_cfg:
        raise ValueError(
            f"particle_attention.modalities references {modality!r} but no `embedders.{modality}` block is declared."
        )

    short = OBJECTS_SHORT_NAMES.get(modality, modality)

    energy = entry.get("energy", None)
    energy_field = None if energy is None else str(energy)

    rest_mass = _parse_rest_mass(entry.get("rest_mass", None), modality=modality, short=short, mass_scale=mass_scale)

    quantities_raw = entry["quantities"]
    if not quantities_raw:
        raise ValueError(f"particle_attention.modalities[{modality!r}].quantities must be a non-empty list.")
    quantities = tuple(str(q) for q in quantities_raw)

    met_block = entry.get("met", None)
    met = _parse_met_block(met_block, modality) if met_block is not None else None

    ftag_block = entry.get("ftag", None)
    ftag = _parse_ftag_block(ftag_block, modality, mass_scale) if ftag_block is not None else None

    return ParticleFeatureSpec(
        object_name=modality,
        pt=str(entry["pt"]),
        eta=str(entry["eta"]),
        phi=str(entry["phi"]),
        energy=energy_field,
        rest_mass=rest_mass,
        quantities=quantities,
        met=met,
        ftag=ftag,
    )


def build_particle_attention(
    backbone_cfg: DictConfig | Mapping[str, Any],
    embedders_cfg: Mapping[str, Any],
) -> ParticleAttentionConfig | None:
    """Build a `ParticleAttentionConfig` from a YAML `particle_attention:` block.

    ```yaml
    particle_attention:
        momentum_unit: MeV            # the unit of the pt and energy fields, GeV by default
        met_unit: GeV                 # the unit of the MET pt field, momentum_unit by default
        pairwise_embedder:
            ...                       # optional (see _build_pairwise_embedder_config)
        modalities:
        - modality: jet
          pt: jet_pt
          eta: jet_eta
          phi: jet_phi
          energy: jet_e               # explicit column wins over rest_mass
          quantities: [delta_r, kt, z, m2]
          ftag:
            ...                       # optional (see _parse_ftag_block)
          met:
            ...                       # optional (see _parse_met_block)
        - modality: el
          pt: el_pt
          eta: el_eta
          phi: el_phi
          rest_mass: default          # or a float in GeV; or omit if `energy` is set
          quantities: [delta_r, kt, z, m2]
        met_injection:
            ...                       # optional (see _build_met_injection_config)
    ```

    Each modality declares its own pairwise quantities, including the optional
    static `met` / `ftag` channel blocks. The calculator feeds the union of
    every modality's channels into one shared embedder, but per-pair activation
    gates each channel by which modalities listed it.
    """
    pa_cfg = backbone_cfg.get("particle_attention", None)
    if pa_cfg is None:
        return None

    raw_modalities = pa_cfg.get("modalities", None)
    if raw_modalities is None:
        return None

    raw_unit = pa_cfg.get("momentum_unit", None)
    momentum_unit = "gev" if raw_unit is None else str(raw_unit).lower()
    if momentum_unit not in MOMENTUM_UNITS:
        raise ValueError(f"momentum_unit must be one of {list(MOMENTUM_UNITS)}, got {raw_unit!r}.")

    mass_scale = 1.0 / MOMENTUM_UNITS[momentum_unit]

    # the MET column can come in another unit than the particle momenta, it is converted to `momentum_unit`
    raw_met_unit = pa_cfg.get("met_unit", None)
    met_unit = momentum_unit if raw_met_unit is None else str(raw_met_unit).lower()
    if met_unit not in MOMENTUM_UNITS:
        raise ValueError(f"met_unit must be one of {list(MOMENTUM_UNITS)}, got {raw_met_unit!r}.")

    specs: list[ParticleFeatureSpec] = []
    for entry in raw_modalities:
        if not isinstance(entry, Mapping):
            raise ValueError(
                "particle_attention.modalities entries must be mappings with at least "
                "`modality`, `pt`, `eta`, `phi`, `quantities` keys."
            )
        specs.append(_parse_modality_entry(entry, embedders_cfg, mass_scale))

    if raw_unit is None and any(spec.rest_mass is not None or spec.ftag is not None for spec in specs):
        logger.warning("particle_attention.momentum_unit is not set. Make sure your units are consistent!")

    met_injection = _build_met_injection_config(pa_cfg)
    pairwise_embedder = _build_pairwise_embedder_config(pa_cfg)
    rank3_config = _build_rank3_config(pa_cfg)

    return ParticleAttentionConfig(
        specs=specs,
        met_injection=met_injection,
        pairwise_embedder=pairwise_embedder,
        rank3_config=rank3_config,
        log_kind=str(pa_cfg.get("log_kind", "log1p")),
        kinematics_dtype=str(pa_cfg.get("kinematics_dtype", "float32")),
        momentum_unit=momentum_unit,
        met_unit=met_unit,
    )


@dataclass
class ParticleTransformerConfig(ModelConfig):
    """Model configuration for ParticleTransformer backbone."""

    particle_attention: ParticleAttentionConfig | None = None

    @classmethod
    def from_yaml(
        cls,
        backbone_cfg: DictConfig | Mapping[str, Any],
        embedders_cfg: Mapping[str, Any],
        attn_config: AttentionEncoderConfig,
    ) -> ParticleTransformerConfig:
        """Parse the particle attention specifics of `model_conf.backbone`."""
        return cls(particle_attention=build_particle_attention(backbone_cfg, embedders_cfg))
