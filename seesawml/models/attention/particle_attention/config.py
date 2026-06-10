from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any, Mapping

from omegaconf import DictConfig

from seesawml.models.attention.particle_attention.ftag import FTAG_QUANTITIES
from seesawml.models.attention.rank3_attention.rank3_config import Rank3Config, _build_rank3_config
from seesawml.models.model_config import ModelConfig
from seesawml.utils.constants import DEFAULT_PARTICLE_MASSES, OBJECTS_SHORT_NAMES

if TYPE_CHECKING:
    from seesawml.models.attention.config import AttentionEncoderConfig


@dataclass(frozen=True)
class METConfig:
    """Configuration for the MET (missing transverse energy) contributions.

    MET is event-level (one `(pt, phi)` per event), so the quantity
    set is shared across modalities. What varies per modality is
    whether MET feeds the pairwise bias for that modality's
    tokens: list those modalities in `modalities`. `None` (default)
    means every participating modality contributes MET pairwise bias.

    Two independent contributions:

    * **Pairwise bias** (always enabled when MET is configured): MET-particle
      features feed a `(B, H, N, N)` additive attention bias via
      [`PairwiseMETEmbedder`][seesawml.models.attention.particle_attention.met.PairwiseMETEmbedder].
    * **Token injection** (opt-in, via `injection_mode`): MET-particle
      features are embedded to per-particle `(B, N, D)` tokens via
      [`METFeatureEmbedder`][seesawml.models.attention.particle_attention.met.METFeatureEmbedder]
      and combined with the stream tokens by
      [`METInjector`][seesawml.models.attention.particle_attention.met.METInjector]
      (`"add"` or `"gate"` mode). When `injection_mode`
      is `None` (default), token injection is disabled and behavior is
      pairwise-bias-only — i.e. fully backward-compatible.

    Fields
    ------
    event_modality
        Key under `batch` that holds the event-level MET fields (typically
        the one configured on the `events` embedder).
    pt, phi
        Column names within that modality dict carrying MET magnitude and azimuth.
    quantities
        MET-particle features computed by `METParticleFeatureCalculator`.
    modalities
        Restrict the pairwise-bias and token-injection paths to these
        modalities. `None` means all participating modalities.
    pairwise_symmetric
        Whether `PairwiseMETEmbedder` uses the symmetric form.
    injection_mode
        `None` (default, pairwise-only), `"add"`, or `"gate"`. Enables
        per-particle MET token injection into the main stream.
    gate_init_bias
        Initial bias of the gate MLP's final linear layer when
        `injection_mode="gate"`. `0.0` (default) gives a symmetric
        `sigmoid(0) = 0.5` starting point.
    embedding_dim
        Output dim of `METFeatureEmbedder`. Defaults to the backbone's
        embedding width when set to `None` at setup time.
    pairwise_dim
        Hidden width for the Conv1d trunk inside `METFeatureEmbedder`.
    """

    event_modality: str = "events"
    pt: str = "met"
    phi: str = "metphi"
    quantities: tuple[str, ...] = ("cos_dphi", "sin_dphi", "ln_m_t")
    modalities: tuple[str, ...] | None = None
    pairwise_symmetric: bool = True
    injection_mode: str | None = None
    gate_init_bias: float = 0.0
    embedding_dim: int | None = None
    pairwise_dim: int = 32


@dataclass(frozen=True)
class FTagConfig:
    """Configuration for the learnable flavor-tag attention bias.

    A single per-head additive attention bias (mirroring MET) carrying a
    selectable set of symmetric per-pair flavor quantities, all built from one
    shared, learnable per-bin `w[bin]` applied to the per-jet quantile:

    - `ftag_min`         : `min(w_i, w_j)`
    - `ftag_prod`        : `w_i * w_j`
    - `ftag_mass_window` : `(w_i * w_j) * exp(-((m_ij - mu)^2) / (2 sigma^2))`

    Fields
    ------
    flavor
        The per-jet quantile column (e.g. `jet_ftag_quantile`) feeding the
        bias. Declared here (not on the modality spec).
    quantities
        Which per-pair flavor quantities to include (subset of
        `{ftag_min, ftag_prod, ftag_mass_window}`).
    ftag_mass_mu, ftag_mass_sigma
        Initial center / width (GeV) of the Gaussian window (learnable).
    bin_weights_learnable
        Whether the per-bin weight is trained (default True).
    modalities
        Restrict the bias to these modalities. `None` means all participating.
    hidden_dim
        Hidden width of the pairwise embeder.
    ftag_num_bins
        Number of bins for the per-bin weight `w[bin]` (default 8).
    prior_weights
        Optional `{quantile_bin: weight}` map warm-starting individual bins, e.g. a
        charm prior. Bins absent from the map start at the neutral `0.5`. `None` (default)
        starts every bin at `0.5`. Pair with `bin_weights_learnable=False` to freeze it.
    zero_bins
        Optional list of quantile bins whose weight is forced to exactly `0` and frozen,
        excluding their jets from the bias (e.g. `[-1, 0]` to drop untagged and light jets).
    """

    flavor: str | None = None
    quantities: tuple[str, ...] = FTAG_QUANTITIES
    ftag_mass_mu: float = 110.0
    ftag_mass_sigma: float = 25.0
    bin_weights_learnable: bool = True
    modalities: tuple[str, ...] | None = None
    hidden_dim: int | None = None
    ftag_num_bins: int = 8
    prior_weights: dict[int, float] | None = None
    zero_bins: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not self.quantities:
            raise ValueError("FTagConfig: `quantities` must be non-empty.")

        unknown = [q for q in self.quantities if q not in FTAG_QUANTITIES]
        if unknown:
            raise ValueError(f"FTagConfig: unknown quantities {unknown}. Available: {sorted(FTAG_QUANTITIES)}.")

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

    `quantities` is the list of pairwise features computed for this
    modality. Per-pair gating is OR-style: a quantity is active for the
    (i, j) pair if at least one of the two tokens modalities lists it.
    """

    object_name: str
    pt: str
    eta: str
    phi: str
    energy: str | None = None
    rest_mass: float | None = None
    quantities: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.quantities:
            raise ValueError(f"ParticleFeatureSpec({self.object_name!r}): `quantities` must be non-empty!")

        if self.energy is None and (self.rest_mass is None or self.rest_mass <= 0.0):
            raise ValueError(
                f"ParticleFeatureSpec({self.object_name!r}): when no `energy` field is provided, "
                "`rest_mass` must be a float (or `'default'` in the YAML, which the parser "
                f"looks up in {DEFAULT_PARTICLE_MASSES})."
            )


@dataclass
class ParticleAttentionConfig:
    """Per-modality particle-attention spec - every quantity is declared per-modality."""

    specs: list[ParticleFeatureSpec]
    met_config: METConfig | None = None
    ftag_config: FTagConfig | None = None
    per_layer_bias: bool = False
    depth: int = 2
    input_affine: bool = False
    bias_norm: bool = False
    rank3_config: Rank3Config | None = None

    @cached_property
    def all_quantities(self) -> tuple[str, ...]:
        """Union of per-modality quantities, in first-appearance order."""
        seen: list[str] = []
        seen_set: set[str] = set()
        for spec in self.specs:
            for q in spec.quantities:
                if q not in seen_set:
                    seen.append(q)
                    seen_set.add(q)
        return tuple(seen)

    @property
    def feature_dim(self) -> int:
        """Number of pairwise features (size of the union of per-modality quantities)."""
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

    def get_met_event_modality(self) -> str | None:
        """Return the event-modality key holding MET, or `None` if MET is unconfigured."""
        return self.met_config.event_modality if self.met_config is not None else None

    def quantity_modality_mask(self, ordered_specs: list[ParticleFeatureSpec]) -> list[list[bool]]:
        """Per-modality, per-quantity activation table.

        `ordered_specs` is the participating-modality order resolved
        by the backbone (composer's `main_names` filtered to specs).
        Returns a Python list-of-lists `mask[m][c]` indicating whether
        modality `m` enables quantity `c` in the union channel
        layout.
        """
        mask: list[list[bool]] = []
        for spec in ordered_specs:
            row: list[bool] = []
            for q in self.all_quantities:
                row.append(q in spec.quantities)
            mask.append(row)
        return mask


def _build_met_config(
    particle_attention_cfg: Mapping[str, Any],
    modality_names: list[str],
) -> METConfig | None:
    """Build `METConfig` from a `particle_attention.met` block.

    Presence of the block enables the MET pairwise-bias contribution.
    The optional `modalities:` restricts that contribution to a subset
    of the participating particle-attention modalities; omitting it
    applies MET to every participating modality.

    YAML format::

        particle_attention:
          met:
            event_modality: events        # default: 'events'
            pt: met                       # default: 'met'
            phi: metphi                   # default: 'metphi'
            quantities: [cos_dphi, sin_dphi, ln_m_t]
            modalities: [jet]             # default: every participating modality
            pairwise_symmetric: true
            # Token-injection path (opt-in): adds a per-particle MET embedding
            # to each main token. Keep `injection_mode: null` (default) for
            # the pairwise-only behavior.
            injection_mode: null           # null | "add" | "gate"
            gate_init_bias: 0.0
            embedding_dim: null            # null = match backbone embedding_dim
            pairwise_dim: 32
    """
    met_block = particle_attention_cfg.get("met", None)
    if met_block is None:
        return None

    event_modality = str(met_block.get("event_modality", "events"))
    pt_field = str(met_block.get("pt", "met"))
    phi_field = str(met_block.get("phi", "metphi"))

    quantities_list: list[str] = []
    for q in met_block.get("quantities", ["cos_dphi", "sin_dphi", "ln_m_t"]):
        quantities_list.append(str(q))
    quantities = tuple(quantities_list)

    raw_modalities = met_block.get("modalities", None)
    modalities: tuple[str, ...] | None
    if raw_modalities is None:
        modalities = None
    else:
        listed = [str(m) for m in raw_modalities]
        if not listed:
            raise ValueError(
                "`particle_attention.met.modalities` is empty - drop the key entirely to "
                "apply MET to every participating modality, or list at least one name."
            )
        unknown = [m for m in listed if m not in modality_names]
        if unknown:
            raise ValueError(
                f"`particle_attention.met.modalities` references unknown modalities "
                f"{unknown}! Participating modalities are {modality_names}."
            )
        modalities = tuple(listed)

    injection_mode_raw = met_block.get("injection_mode", None)
    injection_mode: str | None
    if injection_mode_raw is None:
        injection_mode = None
    else:
        injection_mode = str(injection_mode_raw)
        if injection_mode not in ("add", "gate"):
            raise ValueError(
                f"`particle_attention.met.injection_mode` must be null, 'add', or 'gate'; got {injection_mode!r}.",
            )

    embedding_dim_raw = met_block.get("embedding_dim", None)
    embedding_dim = int(embedding_dim_raw) if embedding_dim_raw is not None else None

    return METConfig(
        event_modality=event_modality,
        pt=pt_field,
        phi=phi_field,
        quantities=quantities,
        modalities=modalities,
        pairwise_symmetric=bool(met_block.get("pairwise_symmetric", True)),
        injection_mode=injection_mode,
        gate_init_bias=float(met_block.get("gate_init_bias", 0.0)),
        embedding_dim=embedding_dim,
        pairwise_dim=int(met_block.get("pairwise_dim", 32)),
    )


def _build_ftag_config(
    particle_attention_cfg: Mapping[str, Any],
    modality_names: list[str],
) -> FTagConfig | None:
    """Build `FTagConfig` from a `particle_attention.ftag` block.

    Presence of the block enables the learnable ftag pairwise bias.

    YAML format::

        particle_attention:
          ftag:
            flavor: jet_ftag_quantile    # per-jet PCFT quantile column (required)
            ftag_mass_mu: 110.0          # learnable mass-window center (GeV), init
            ftag_mass_sigma: 25.0        # learnable mass-window width (GeV), init
            quantities: [ftag_min, ftag_prod, ftag_mass_window]
            modalities: [jet]            # default: every participating modality
            bin_weights_learnable: true
            prior_weights: {3: 0.9, 6: 0.1}   # optional per-bin warm start (default: all 0.5)
            zero_bins: [-1, 0]                 # optional bins frozen to exactly 0 (excluded)
    """
    block = particle_attention_cfg.get("ftag", None)
    if block is None:
        return None

    flavor = block.get("flavor", None)
    if flavor is None:
        raise ValueError("`particle_attention.ftag` requires a `flavor` column (e.g. `jet_ftag_quantile`).")

    raw_modalities = block.get("modalities", None)
    modalities: tuple[str, ...] | None
    if raw_modalities is None:
        modalities = None
    else:
        listed = [str(m) for m in raw_modalities]
        if not listed:
            raise ValueError("`particle_attention.ftag.modalities` is empty.")

        unknown = [m for m in listed if m not in modality_names]
        if unknown:
            raise ValueError(
                f"`particle_attention.ftag.modalities` references unknown modalities "
                f"{unknown}! Participating modalities are {modality_names}."
            )
        modalities = tuple(listed)

    raw_quantities = block.get("quantities", None)
    quantities = tuple(str(q) for q in raw_quantities) if raw_quantities is not None else FTAG_QUANTITIES

    hidden_dim_raw = block.get("hidden_dim", None)
    hidden_dim = int(hidden_dim_raw) if hidden_dim_raw is not None else None

    raw_prior = block.get("prior_weights", None)
    prior_weights = {int(b): float(w) for b, w in dict(raw_prior).items()} if raw_prior is not None else None

    raw_zero = block.get("zero_bins", None)
    zero_bins = tuple(int(b) for b in raw_zero) if raw_zero is not None else None

    return FTagConfig(
        flavor=str(flavor),
        quantities=quantities,
        ftag_mass_mu=float(block.get("ftag_mass_mu", 110.0)),
        ftag_mass_sigma=float(block.get("ftag_mass_sigma", 25.0)),
        bin_weights_learnable=bool(block.get("bin_weights_learnable", True)),
        modalities=modalities,
        hidden_dim=hidden_dim,
        ftag_num_bins=int(block.get("ftag_num_bins", 8)),
        prior_weights=prior_weights,
        zero_bins=zero_bins,
    )


def _parse_rest_mass(value: Any, *, modality: str, short: str) -> float | None:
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
        return float(looked_up)

    return float(value)


def _parse_modality_entry(entry: Mapping[str, Any], embedders_cfg: Mapping[str, Any]) -> ParticleFeatureSpec:
    """Parse a single `particle_attention.modalities` entry.

    Required keys: `modality`, `pt`, `eta`, `phi`, `quantities`.
    Optional keys: `energy`, `rest_mass` (number or `"default"`).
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

    rest_mass = _parse_rest_mass(entry.get("rest_mass", None), modality=modality, short=short)

    quantities_raw = entry["quantities"]
    if not quantities_raw:
        raise ValueError(f"particle_attention.modalities[{modality!r}].quantities must be a non-empty list.")
    quantities = tuple(str(q) for q in quantities_raw)

    return ParticleFeatureSpec(
        object_name=modality,
        pt=str(entry["pt"]),
        eta=str(entry["eta"]),
        phi=str(entry["phi"]),
        energy=energy_field,
        rest_mass=rest_mass,
        quantities=quantities,
    )


def build_particle_attention(
    backbone_cfg: DictConfig | Mapping[str, Any],
    embedders_cfg: Mapping[str, Any],
) -> ParticleAttentionConfig | None:
    """Build a `ParticleAttentionConfig` from a YAML `particle_attention:` block.

    ```yaml
    particle_attention:
        embedding_dim: <int>            # parent dim for derived components
        depth: <int>                    # Linear -> SiLU blocks in every pairwise-bias MLP (default 2)
        input_affine: <bool>            # learnable per-channel affine on raw pair features (default false)
        bias_norm: <bool>               # norm the bias-MLP hidden activations with the backbone norm_type (default false)
        modalities:
        - modality: jet
          pt: jet_pt
          eta: jet_eta
          phi: jet_phi
          energy: jet_e               # explicit column wins over rest_mass
          quantities: [delta_r, kt, z, m2]
        - modality: el
          pt: el_pt
          eta: el_eta
          phi: el_phi
          rest_mass: default          # or a float; or omit if `energy` is set
          quantities: [delta_r, kt, z, m2]
        per_layer_bias: true
        met:
            ...                            # optional (see _build_met_config)
        ftag:
            ...                            # optional (see _build_ftag_config)
    ```

    Each modality declares its own pairwise quantities. The calculator
    feeds the union of every modality's quantities, but per-pair
    activation gates each channel by which modalities listed it.
    """
    pa_cfg = backbone_cfg.get("particle_attention", None)
    if pa_cfg is None:
        return None

    raw_modalities = pa_cfg.get("modalities", None)
    if raw_modalities is None:
        return None

    specs: list[ParticleFeatureSpec] = []
    for entry in raw_modalities:
        if not isinstance(entry, Mapping):
            raise ValueError(
                "particle_attention.modalities entries must be mappings with at least "
                "`modality`, `pt`, `eta`, `phi`, `quantities` keys."
            )
        specs.append(_parse_modality_entry(entry, embedders_cfg))

    met_config = _build_met_config(pa_cfg, modality_names=[spec.object_name for spec in specs])
    ftag_config = _build_ftag_config(pa_cfg, modality_names=[spec.object_name for spec in specs])
    rank3_config = _build_rank3_config(pa_cfg)

    return ParticleAttentionConfig(
        specs=specs,
        met_config=met_config,
        ftag_config=ftag_config,
        per_layer_bias=bool(pa_cfg.get("per_layer_bias", False)),
        depth=int(pa_cfg.get("depth", 2)),
        input_affine=bool(pa_cfg.get("input_affine", False)),
        bias_norm=bool(pa_cfg.get("bias_norm", False)),
        rank3_config=rank3_config,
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
