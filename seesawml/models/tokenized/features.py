from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from seesawml.training.batch import ModelInputs


@dataclass(frozen=True)
class ObjectKind:
    """One kind of object of the `tokens` block, for example the leptons or the jets.

    Its modalities share the tokens: an electron and a muon with the same `pt` get the same token for it.

    The feature `m` is no field of the files. It is the mass from `energy`, `pt` and `eta`.
    """

    name: str  # for example `lep`
    modalities: dict[str, dict[str, str]]  # modality -> feature -> field, for example `{"el": {"pt": "el_pt"}}`
    features: tuple[str, ...]  # one token each, for example `pt`, `eta` and `phi`
    categorical: frozenset[str]  # the features with one token per value, not bins
    per_event: bool  # every event has exactly one, for example `met`, and not a varying number as for jets

    @property
    def fields(self) -> list[str]:
        """Return what the kind reads from each of its modalities: its features, and what the mass needs."""
        names = set(self.features)
        if "m" in names:
            names = (names - {"m"}) | {"energy", "pt", "eta"}

        return sorted(names)

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> ObjectKind:
        """Read one entry of the `tokens.objects` list."""
        unknown = set(cfg) - {"name", "modalities", "features", "categorical", "per_event"}
        if unknown:
            raise ValueError(f"Unknown keys in `tokens.objects`: {sorted(unknown)}.")

        modalities: dict[str, dict[str, str]] = {}
        for modality, fields in cfg["modalities"].items():
            modalities[str(modality)] = {str(feature): str(field) for feature, field in fields.items()}

        kind = cls(
            name=str(cfg["name"]),
            modalities=modalities,
            features=tuple(str(feature) for feature in cfg["features"]),
            categorical=frozenset(str(feature) for feature in cfg.get("categorical", [])),
            per_event=bool(cfg.get("per_event", False)),
        )

        if not kind.features or not kind.modalities:
            raise ValueError(f"Object kind {kind.name!r} needs `features` and `modalities`.")

        if not kind.categorical <= set(kind.features):
            raise ValueError(f"Object kind {kind.name!r}: every `categorical` feature must be one of its `features`.")

        for modality, fields in modalities.items():
            missing = [name for name in kind.fields if name not in fields]
            if missing:
                raise ValueError(f"Object kind {kind.name!r}: modality {modality!r} names no field for {missing}.")

        return kind


@dataclass(frozen=True)
class TokenSpec:
    """The `tokens` block of the backbone config: the kinds of objects and the settings of the bins.

    Every entry of `objects` is one `ObjectKind`, for example:

    ```yaml
    tokens:
      bins: 256
      alpha: 0.5
      objects:
        - name: lep
          features: [pt, eta, phi]
          modalities:
            el: {pt: el_pt, eta: el_eta, phi: el_phi}
            mu: {pt: mu_pt, eta: mu_eta, phi: mu_phi}
        - name: jet
          features: [tag, pt, eta, phi, m]
          categorical: [tag]
          modalities:
            jet: {tag: jet_ftag_quantile, pt: jet_pt, eta: jet_eta, phi: jet_phi, energy: jet_e}
        - name: met
          per_event: true
          features: [pt, phi]
          modalities:
            met: {pt: met, phi: metphi}
    ```
    """

    kinds: tuple[ObjectKind, ...]
    bins: int  # of every continuous feature, fewer where many values are equal
    alpha: float  # the density of the bins follows `p(x)^alpha`: 1 for equal numbers of values, 0 for equal width

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> TokenSpec:
        """Read the `tokens` block."""
        unknown = set(cfg) - {"bins", "alpha", "objects"}
        if unknown:
            raise ValueError(f"Unknown keys in `tokens`: {sorted(unknown)}.")

        kinds = tuple(ObjectKind.from_config(kind) for kind in cfg["objects"])
        spec = cls(kinds=kinds, bins=int(cfg["bins"]), alpha=float(cfg["alpha"]))

        if len({kind.name for kind in kinds}) != len(kinds):
            raise ValueError(f"The names of `tokens.objects` are not unique: {[kind.name for kind in kinds]}.")

        if len(spec.modalities) != sum(len(kind.modalities) for kind in kinds):
            raise ValueError("A modality can feed only one kind of `tokens.objects`.")

        if not 0.0 <= spec.alpha <= 1.0:
            raise ValueError(f"`tokens.alpha` must be in [0, 1], got {spec.alpha}.")

        return spec

    @property
    def modalities(self) -> dict[str, ObjectKind]:
        """Return the kind of every modality, in the order of the config."""
        kinds: dict[str, ObjectKind] = {}
        for kind in self.kinds:
            for modality in kind.modalities:
                kinds[modality] = kind

        return kinds


def mass_from_energy(energy: torch.Tensor, pt: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
    """Return `m = sqrt(E^2 - pt^2 cosh^2(eta))`, and 0 where rounding made the energy smaller than the momentum."""
    p = pt * (torch.exp(eta) + torch.exp(-eta)) * 0.5
    return torch.sqrt(torch.clamp(energy * energy - p * p, min=0.0))


def read_features(batch: ModelInputs, kind: ObjectKind, modality: str) -> dict[str, torch.Tensor]:
    """Return the features of the objects of one modality of a batch.

    Parameters
    ----------
    batch : ModelInputs
        The batch of one source.
    kind : ObjectKind
        The kind that the modality feeds.
    modality : str
        Name of the modality, for example `el`.

    Returns
    -------
    dict[str, torch.Tensor]
        Every feature of the kind, `(T,)` float32 with one value per object, filler included. A feature is NaN where
        the source lacks its field.

    Examples
    --------
    The electrons of two events, whose source has no `el_phi`:

    ```python
    lep = ObjectKind.from_config(
        {"name": "lep", "features": ["pt", "phi"], "modalities": {"el": {"pt": "el_pt", "phi": "el_phi"}}}
    )
    electrons = ModalityInputs({"el_pt": torch.tensor([50.0, 30.0, 40.0])}, cu_seqlens=torch.tensor([0, 2, 3]))

    read_features(ModelInputs({"el": electrons}), lep, "el")
    # {"pt": tensor([50., 30., 40.]), "phi": tensor([nan, nan, nan])}
    ```
    """
    columns = batch.modalities[modality].columns
    any_column = list(columns.values())[0]

    values: dict[str, torch.Tensor] = {}
    for name in kind.fields:
        field = kind.modalities[modality][name]
        if field in columns:
            values[name] = columns[field].float()
        else:
            values[name] = torch.full_like(any_column, math.nan, dtype=torch.float32)

    if "m" in kind.features:
        values["m"] = mass_from_energy(values["energy"], values["pt"], values["eta"])

    return {feature: values[feature] for feature in kind.features}
