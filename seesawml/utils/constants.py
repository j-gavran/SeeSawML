DEFAULT_PARTICLE_MASSES: dict[str, float | None] = {
    "el": 0.000511,
    "mu": 0.105658,
    "tau": 1.77686,
    "jet": None,
    "met": None,
}

MOMENTUM_UNITS: dict[str, float] = {
    "gev": 1.0,
    "mev": 1.0e-3,
}

OBJECTS_SHORT_NAMES: dict[str, str] = {
    "electrons": "el",
    "el": "el",
    "muons": "mu",
    "mu": "mu",
    "taus": "tau",
    "tau": "tau",
    "jets": "jet",
    "jet": "jet",
    "met": "met",
}

DEFAULT_HIGGS_MASS_GEV: float = 125.0

EPS: float = 1e-8

LAYOUT_KEYS: frozenset[str] = frozenset({"cu_seqlens", "max_seqlen", "valid"})

RESERVED_MODALITY_KEYS: frozenset[str] = frozenset({"events", "metadata"})

METADATA_MODALITY: str = "metadata"

EVENTS_MODALITY: str = "events"
