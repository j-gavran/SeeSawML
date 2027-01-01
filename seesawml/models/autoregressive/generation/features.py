from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from seesawml.training.batch import CombinedLayout, ModelInputs
from seesawml.utils.varlen_ops import pad_sequences

# the features that are no field of the files
TYPE = "type"  # the number of the source in the list of its kind
MASS = "m"  # from `energy`, `pt` and `eta`


@dataclass(frozen=True)
class ObjectKind:
    """One kind of object of the `tokens` block, for example the leptons or the jets.

    `sources` maps every modality that feeds the kind to the field names of its features, for example
    `{"el": {"pt": "el_pt", "eta": "el_eta"}}`.
    """

    name: str
    sources: dict[str, dict[str, str]]
    features: tuple[str, ...]
    categorical: frozenset[str]
    max_count: int
    per_event: bool
    count_token: bool

    def is_continuous(self, feature: str) -> bool:
        """Return whether the codebook bins a feature of this kind."""
        return feature != TYPE and feature not in self.categorical

    @property
    def fields(self) -> list[str]:
        """Return what the kind reads from its sources: its features, and what the mass and the order need."""
        names = [feature for feature in self.features if feature not in (TYPE, MASS)]
        if MASS in self.features:
            names += ["energy", "pt", "eta"]
        if not self.per_event:
            names.append("pt")

        return list(dict.fromkeys(names))

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> ObjectKind:
        """Read one entry of the `tokens.objects` list."""
        sources: dict[str, dict[str, str]] = {}
        for source in cfg["sources"]:
            sources[str(source["modality"])] = {str(k): str(v) for k, v in source.items() if k != "modality"}

        per_event = bool(cfg.get("per_event", False))
        kind = cls(
            name=str(cfg["name"]),
            sources=sources,
            features=tuple(str(feature) for feature in cfg["features"]),
            categorical=frozenset(str(feature) for feature in cfg.get("categorical", [])),
            max_count=1 if per_event else int(cfg["max_count"]),
            per_event=per_event,
            count_token=bool(cfg.get("count_token", False)),
        )

        if not kind.features or not kind.sources:
            raise ValueError(f"Object kind {kind.name!r} needs `features` and `sources`.")
        if per_event and (len(sources) > 1 or kind.count_token):
            raise ValueError(f"Object kind {kind.name!r} is `per_event`, so it has one source and no `count_token`.")

        for modality, fields in sources.items():
            missing = [name for name in kind.fields if name not in fields]
            if missing:
                raise ValueError(f"Object kind {kind.name!r}: source {modality!r} names no field for {missing}.")

        return kind


@dataclass(frozen=True)
class TokenSpec:
    """The `tokens` block of the backbone config: the kinds of objects, the frame and the settings of the bins."""

    kinds: tuple[ObjectKind, ...]
    frame: str | None
    bins: int
    alpha: float

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> TokenSpec:
        """Read the `tokens` block."""
        kinds = tuple(ObjectKind.from_config(kind) for kind in cfg["objects"])
        frame = cfg.get("frame", None)
        spec = cls(
            kinds=kinds, frame=None if frame is None else str(frame), bins=int(cfg["bins"]), alpha=float(cfg["alpha"])
        )

        features = {kind.name: kind.features for kind in kinds}
        if len(features) != len(kinds):
            raise ValueError(f"The names of `tokens.objects` are not unique: {[kind.name for kind in kinds]}.")
        if len(spec.modalities) != sum(len(kind.sources) for kind in kinds):
            raise ValueError("A modality can feed only one kind of `tokens.objects`.")
        if not 0.0 <= spec.alpha <= 1.0:
            raise ValueError(f"`tokens.alpha` must be in [0, 1], got {spec.alpha}.")
        if spec.frame is not None and not {"eta", "phi"} <= set(features.get(spec.frame, ())):
            raise ValueError(f"`tokens.frame` must be a kind with the features `eta` and `phi`, got {spec.frame!r}.")

        return spec

    @property
    def modalities(self) -> list[str]:
        """Return every modality that feeds a kind, in the order of the config."""
        names: dict[str, None] = {}
        for kind in self.kinds:
            names.update(dict.fromkeys(kind.sources))

        return list(names)


def feature_name(kind: str, feature: str) -> str:
    """Return the name of a feature in the codebook, for example `jet_pt`."""
    return f"{kind}_{feature}"


def count_name(kind: str) -> str:
    """Return the name of the number of objects of a kind in the codebook, for example `n_jet`."""
    return f"n_{kind}"


@dataclass
class ObjectTable:
    """The objects of one kind in `B` events, with up to `M = max_count` in each and the largest `pt` first.

    Attributes
    ----------
    values : dict[str, torch.Tensor]
        Every feature and field of the kind by its name, `(B, M)` float32, 0 without an object.
    valid : torch.Tensor
        Whether there is an object, `(B, M)` bool.
    numbers : torch.Tensor
        The place of the object among all objects of its event in the packed stream of a batch, `(B, M)` long. It is
        -1 without an object, and for an object that is one row per event, such as the missing momentum.
    """

    values: dict[str, torch.Tensor]
    valid: torch.Tensor
    numbers: torch.Tensor


def mass_from_energy(energy: torch.Tensor, pt: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
    """Return `m = sqrt(E^2 - pt^2 cosh^2(eta))`, and 0 where rounding made the energy smaller than the momentum."""
    p = pt * (torch.exp(eta) + torch.exp(-eta)) * 0.5
    return torch.sqrt(torch.clamp(energy * energy - p * p, min=0.0))


def combined_layouts(batches: Sequence[ModelInputs]) -> list[CombinedLayout]:
    """Return the packed order of the objects of every batch."""
    orders: list[CombinedLayout] = []
    for batch in batches:
        if batch.combined is None:
            raise RuntimeError("ART needs the combined layout of the batch.")

        orders.append(batch.combined)

    return orders


def _stack_objects(batches: Sequence[ModelInputs], kinds: Sequence[ObjectKind], names: Sequence[str]) -> torch.Tensor:
    """Return the objects of each event of all `batches`, in the order of the packed stream, `(B, N, 1 + len(names))`.

    The first column is the number of the kind in `kinds`, counted from 1, and 0 where there is no object of a kind.
    The others are `TYPE` and the fields in `names`.
    """
    kind_of: dict[str, int] = {}
    for k, kind in enumerate(kinds):
        kind_of.update(dict.fromkeys(kind.sources, k))

    # one width for all batches, and room for `max_count` objects of every kind
    orders = combined_layouts(batches)
    n_max = max(*(order.max_seqlen for order in orders), *(kind.max_count for kind in kinds), 0)

    layouts: list[torch.Tensor] = []
    for batch, order in zip(batches, orders, strict=True):
        rows: list[torch.Tensor] = []
        for name, modality in batch.modalities.items():
            if modality.cu_seqlens is None:
                if name in kind_of:
                    raise ValueError(f"Modality {name!r} has one row per event, its kind needs `per_event: true`.")
                continue

            # zero for a modality that feeds no kind, and for the fields that a kind does not have
            zero = torch.zeros_like(list(modality.columns.values())[0], dtype=torch.float32)  # (T_m,)
            columns = [zero] * (1 + len(names))
            if name in kind_of:
                kind = kinds[kind_of[name]]
                columns[0] = torch.full_like(zero, 1 + kind_of[name])
                for c, role in enumerate(names):
                    if role == TYPE:
                        columns[1 + c] = torch.full_like(zero, list(kind.sources).index(name))
                    elif role in kind.fields:
                        columns[1 + c] = modality.columns[kind.sources[name][role]].float()

            rows.append(torch.stack(columns, dim=-1))  # (T_m, C)

        padded, _ = pad_sequences(torch.cat(rows)[order.perm], order.cu_seqlens, n_max)
        layouts.append(padded)

    return torch.cat(layouts)


def event_features(batches: Sequence[ModelInputs], spec: TokenSpec) -> dict[str, ObjectTable]:
    """Return the objects of every kind in the events of all `batches`, one batch after the other.

    With a `frame`, every event is rotated so that the leading object of that kind has `phi = 0`, and flipped along
    the beam so that it has `eta >= 0`. An event without such an object stays as it is.
    """
    kinds = [kind for kind in spec.kinds if not kind.per_event]
    kind_names = [kind.name for kind in kinds]
    names = [TYPE]
    for kind in kinds:
        names += [name for name in kind.fields if name not in names]

    objects = _stack_objects(batches, kinds, names)  # (B, N, C)

    tables: dict[str, ObjectTable] = {}
    for kind in spec.kinds:
        if kind.per_event:
            ((modality, fields),) = kind.sources.items()
            values: dict[str, torch.Tensor] = {}
            for name in kind.fields:
                columns = [batch.modalities[modality].columns[fields[name]] for batch in batches]
                values[name] = torch.cat(columns).float().unsqueeze(1)  # (B, 1)

            valid = torch.ones_like(objects[:, :1, 0], dtype=torch.bool)
            numbers = torch.full_like(valid, -1, dtype=torch.long)
        else:
            # the largest pt first, then the objects whose pt is not finite, then all that is not of this kind
            is_kind = objects[..., 0] == 1 + kind_names.index(kind.name)
            pt = objects[..., 1 + names.index("pt")]
            key = torch.where(torch.isfinite(pt), pt, torch.finfo(pt.dtype).min)
            key = torch.where(is_kind, key, -math.inf)
            order = key.argsort(dim=1, descending=True, stable=True)[:, : kind.max_count]  # (B, M)

            valid = is_kind.gather(1, order)
            numbers = torch.where(valid, order, -1)
            picked = objects.gather(1, order.unsqueeze(-1).expand(-1, -1, objects.shape[-1]))  # (B, M, C)
            picked = picked.masked_fill(~valid.unsqueeze(-1), 0.0)
            values = {name: picked[..., 1 + names.index(name)] for name in [TYPE, *kind.fields]}

        if MASS in kind.features:
            values[MASS] = mass_from_energy(values["energy"], values["pt"], values["eta"])

        tables[kind.name] = ObjectTable(values, valid, numbers)

    if spec.frame is not None:
        frame = tables[spec.frame]
        phi0 = frame.values["phi"][:, :1]  # (B, 1), 0 in an event without such an object
        sign = torch.where(frame.values["eta"][:, :1] < 0, -1.0, 1.0)

        for table in tables.values():
            if "phi" in table.values:
                phi = sign * (table.values["phi"] - phi0)
                table.values["phi"] = phi - 2.0 * math.pi * torch.floor((phi + math.pi) / (2.0 * math.pi))
            if "eta" in table.values:
                table.values["eta"] = sign * table.values["eta"]

    return tables
