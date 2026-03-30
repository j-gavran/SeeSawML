from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from f9columnar.utils.hdf5_dataloader_helpers import ColumnSelection, DatasetColumn
from omegaconf import DictConfig, ListConfig

DEFAULT_PARTICLE_MASSES = {
    "el": 0.000511,
    "mu": 0.105658,
    "tau": 1.77686,
    "jet": None,
    "met": None,
}

OBJECTS_SHORT_NAMES = {
    "electrons": "el",
    "muons": "mu",
    "taus": "tau",
    "jets": "jet",
    "met": "met",
}


@dataclass(frozen=True)
class METFeatureSpec:
    """Feature specification for MET (Missing Transverse Energy).

    MET has pt (met) and phi (metphi).
    Indices refer to positions in X_events tensor (from ColumnSelection).
    """

    object_name: str
    pt_index: int  # Index of 'met' in X_events
    phi_index: int  # Index of 'metphi' in X_events


@dataclass(frozen=True)
class METConfig:
    """Configuration for MET feature computation and injection.

    Groups all MET-related settings that were previously scattered across
    multiple constructor parameters.

    ``embedding_dim`` and ``pairwise_dim`` default to the parent
    ``particle_attention.embedding_dim`` when omitted from the config.
    """

    spec: METFeatureSpec
    quantities: tuple[str, ...] = ("cos_dphi", "sin_dphi", "ln_m_t")
    injection_mode: str = "gate"
    gate_init_bias: float = 0.0
    embedding_dim: int = 64
    pairwise_bias: bool = False
    pairwise_dim: int = 32
    pairwise_symmetric: bool = True


@dataclass(frozen=True)
class ParticleFeatureSpec:
    object_name: str
    pt_index: int
    eta_index: int
    phi_index: int
    energy_index: int | None = None
    rest_mass: float | None = None


@dataclass(frozen=True)
class ParticleAttentionConfig:
    specs: list[ParticleFeatureSpec]
    participating_objects: list[str]
    embed_dims: tuple[int, ...]
    quantities: list[str]
    met_config: METConfig | None = None

    @property
    def feature_dim(self) -> int:
        """Number of pairwise features (determined by quantities list)."""
        return len(self.quantities)

    def objects(self) -> Iterable[str]:
        return (spec.object_name for spec in self.specs)

    def as_dict(self) -> dict[str, ParticleFeatureSpec]:
        return {spec.object_name: spec for spec in self.specs}

    def is_participating(self, object_name: str) -> bool:
        """Check if an object participates in pairwise attention."""
        return object_name in self.participating_objects

    def get_met_spec(self) -> METFeatureSpec | None:
        """Return MET spec if MET is configured."""
        return self.met_config.spec if self.met_config is not None else None


def _build_particle_feature_spec(
    dataset_name: str, dataset_column: DatasetColumn, rest_mass: float | None = None
) -> ParticleFeatureSpec:
    if len(dataset_column.numer_columns) == 0:
        raise ValueError(f"No numerical columns available for '{dataset_name}' to enable particle attention.")

    columns = list(dataset_column.offset_used_columns)

    short_name = OBJECTS_SHORT_NAMES[dataset_name]

    vars_set = {"pt", "eta", "phi", "e"}
    available_vars: dict[str, int] = {}  # variable name -> column index

    for i, c in enumerate(columns):
        var_name = c.split(f"{short_name}_")[-1]
        if var_name in vars_set:
            available_vars[var_name] = i

    non_optional = {"pt", "eta", "phi"}
    for var in non_optional:
        if var not in available_vars:
            raise ValueError(f"Missing required column for '{dataset_name}': {short_name}_{var}.")

    if rest_mass is None:
        rest_mass = DEFAULT_PARTICLE_MASSES[short_name]
    else:
        rest_mass = float(rest_mass)

    if "e" not in available_vars and rest_mass is None:
        raise ValueError(f"No energy column found for '{dataset_name}' and no rest mass specified.")

    return ParticleFeatureSpec(
        object_name=dataset_name,
        pt_index=available_vars["pt"],
        eta_index=available_vars["eta"],
        phi_index=available_vars["phi"],
        energy_index=available_vars.get("e", None),
        rest_mass=rest_mass,
    )


def _build_met_feature_spec(events_column: DatasetColumn) -> METFeatureSpec | None:
    """Build MET feature spec from events ColumnSelection.

    Returns None if met/metphi not in selection (MET not requested in features).
    Indices refer to positions in X_events tensor.
    """
    columns = list(events_column.offset_used_columns)

    if "met" not in columns or "metphi" not in columns:
        return None

    pt_idx = columns.index("met")
    phi_idx = columns.index("metphi")

    return METFeatureSpec(object_name="met", pt_index=pt_idx, phi_index=phi_idx)


def _build_met_config(
    particle_attention_cfg: DictConfig,
    selection: ColumnSelection,
) -> METConfig | None:
    """Build METConfig from nested met: block.

    Config format:
        particle_attention:
          met:
            enabled: true
            quantities: [cos_dphi, sin_dphi, ln_m_t]
            injection_mode: gate
            ...
    """
    met_block = particle_attention_cfg.get("met", None)

    if met_block is not None:
        # New nested format
        if not met_block.get("enabled", False):
            return None

        if "events" not in selection:
            raise ValueError("met.enabled is true but no events selection available.")

        met_spec = _build_met_feature_spec(selection["events"])
        if met_spec is None:
            raise ValueError(
                "met.enabled is true but 'met' and 'metphi' not found in events features. "
                "Add 'met' and 'metphi' to your dataset features list."
            )

        quantities_raw = met_block.get("quantities", ["cos_dphi", "sin_dphi", "ln_m_t"])
        quantities = tuple(str(q) for q in quantities_raw)

        # Default MET hidden dims to the parent particle_attention.embedding_dim
        parent_dim = int(particle_attention_cfg.get("embedding_dim", 64))
        met_embedding_dim = int(met_block.get("embedding_dim", parent_dim))
        met_pairwise_dim = int(met_block.get("pairwise_dim", parent_dim))

        return METConfig(
            spec=met_spec,
            quantities=quantities,
            injection_mode=met_block.get("injection_mode", "gate"),
            gate_init_bias=float(met_block.get("gate_init_bias", 0.0)),
            embedding_dim=met_embedding_dim,
            pairwise_bias=bool(met_block.get("pairwise_bias", False)),
            pairwise_dim=met_pairwise_dim,
            pairwise_symmetric=bool(met_block.get("pairwise_symmetric", True)),
        )

    return None


def build_particle_attention_config(
    selection: ColumnSelection,
    particle_attention_cfg: DictConfig | None,
    num_heads: int,
) -> ParticleAttentionConfig | None:
    """Build particle attention config from architecture config.

    particle_attention:
        objects: all / list of object names / list of short names / one object name / one short name
        embedding_layers: 2 / list of ints
        embedding_dim: 64 / null
        met: { enabled: true, ... }  # MET-particle features (separate MLP)
    """
    if particle_attention_cfg is None:
        return None

    objects = particle_attention_cfg.get("objects", None)
    if objects is None:
        return None

    available_objects = [name for name in selection.keys() if name != "events"]
    available_objects_aliases = [OBJECTS_SHORT_NAMES[name] for name in available_objects]

    # Parse participating objects (MET is handled separately via met config)
    if objects == "all":
        participating_objects = available_objects
    elif isinstance(objects, str):
        if objects in available_objects:
            participating_objects = [objects]
        elif objects in available_objects_aliases:
            idx = available_objects_aliases.index(objects)
            participating_objects = [available_objects[idx]]
        else:
            raise ValueError(f"Invalid objects value in particle_attention config: {objects}")
    elif isinstance(objects, ListConfig):
        participating_objects = []
        for obj in objects:
            if obj in available_objects:
                participating_objects.append(obj)
            elif obj in available_objects_aliases:
                idx = available_objects_aliases.index(obj)
                participating_objects.append(available_objects[idx])
            else:
                raise ValueError(f"Invalid object '{obj}' in particle_attention config.")
    else:
        raise ValueError("Invalid objects value in particle_attention config.")

    embedding_dim = particle_attention_cfg.get("embedding_dim", 48)
    embedding_layers = particle_attention_cfg.get("embedding_layers", 2)

    if isinstance(embedding_layers, ListConfig) and embedding_dim is None:
        embed_dims_tuple = tuple([int(dim) for dim in embedding_layers] + [num_heads])
    else:
        embed_dims_tuple = (*[embedding_dim] * embedding_layers, num_heads)

    # Build particle specs for participating objects
    specs: list[ParticleFeatureSpec] = []
    for dataset_name in participating_objects:
        spec = _build_particle_feature_spec(
            dataset_name, selection[dataset_name], particle_attention_cfg.get("rest_mass", None)
        )
        specs.append(spec)

    met_cfg = _build_met_config(particle_attention_cfg, selection)

    quantities = particle_attention_cfg.get("quantities", ["delta_r", "kt", "z", "m2"])

    return ParticleAttentionConfig(
        specs=specs,
        participating_objects=participating_objects,
        embed_dims=embed_dims_tuple,
        quantities=quantities,
        met_config=met_cfg,
    )
