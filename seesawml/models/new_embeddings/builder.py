"""Build a :class:`Composer` from a YAML-style config dict.

The config is declarative; the builder resolves it into concrete embedders
and wires them into a :class:`Composer`. See :func:`build_composer` for the
expected schema.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn

from seesawml.models.new_embeddings.composer import Composer
from seesawml.models.new_embeddings.config import FieldSpec
from seesawml.models.new_embeddings.embedders import EventEmbedder, ParticleEmbedder

EMBEDDER_KINDS: dict[str, type[nn.Module]] = {
    "event": EventEmbedder,
    "particle": ParticleEmbedder,
}
NN_SCALER_TRANSFORMS: set[str] = {"standard", "minmax", "logit", "standard_logit"}
_NUMER_KEY_SEP = "__"


def numer_key(modality: str, scaler_type: str) -> str:
    return f"{modality}{_NUMER_KEY_SEP}{scaler_type}"


class PerFieldFeatureScaler(nn.Module):
    """Apply per-field numerical scalers + per-modality categorical scalers.

    Each numerical field selects its own scaler by its `FieldSpec.transform`
    (`"standard"` / `"minmax"` / `"logit"` / `"standard_logit"`). Different
    types may coexist inside one modality — the caller loads one fitted sklearn
    scaler per `(modality, type)` pair and wraps each with the matching
    `NNFeatureScaler` subclass before handing them in here.

    Categorical scaling is always applied per modality — mapping raw category
    values to sequential indices is mandatory for the embedding table.

    Parameters
    ----------
    numer_scalers
        `{"{modality}__{scaler_type}": NNFeatureScaler}` — one entry per
        `(modality, type)` combination actually referenced by `field_transforms`.
        Build keys via :func:`numer_key`.
    categ_scalers
        `{modality: NNCategoricalScaler}`.
    field_transforms
        `{modality: {field_name: scaler_type}}` — only the NN-scaler fields,
        `log1p`/`periodic`/`none` fields are not listed.
    """

    def __init__(
        self,
        numer_scalers: Mapping[str, nn.Module],
        categ_scalers: Mapping[str, nn.Module],
        field_transforms: Mapping[str, Mapping[str, str]],
    ) -> None:
        super().__init__()
        self.numer_scalers = nn.ModuleDict(dict(numer_scalers))
        self.categ_scalers = nn.ModuleDict(dict(categ_scalers))

        # Precomputed bucketing: {modality: {scaler_type: [field_names]}}.
        self._fields_by_type: dict[str, dict[str, list[str]]] = {}
        for mod_name, field_to_type in field_transforms.items():
            buckets: dict[str, list[str]] = {}
            for field_name, scaler_type in field_to_type.items():
                buckets.setdefault(scaler_type, []).append(field_name)
            self._fields_by_type[mod_name] = buckets

    @torch.no_grad()
    def forward(self, batch: dict[str, dict[str, torch.Tensor]]) -> dict[str, dict[str, torch.Tensor]]:
        out: dict[str, dict[str, torch.Tensor]] = {}

        for mod_name, modality in batch.items():
            new_mod = dict(modality)

            # numerical: dispatch per scaler-type bucket
            for scaler_type, fields in self._fields_by_type.get(mod_name, {}).items():
                key = numer_key(mod_name, scaler_type)
                if key not in self.numer_scalers:
                    continue
                numer = self.numer_scalers[key]
                field_set = set(fields)
                sub = {k: v for k, v in new_mod.items() if k in field_set}
                new_mod.update(numer.forward_batch(sub))  # type: ignore[operator]

            # categorical: one scaler per modality
            if mod_name in self.categ_scalers:
                categ = self.categ_scalers[mod_name]
                new_mod = categ.forward_batch(new_mod)  # type: ignore[operator]

            out[mod_name] = new_mod

        return out


def collect_field_scaler_types(embedders_cfg: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """Return `{modality: {field_name: scaler_type}}` for NN-scaler fields only.

    Fields whose `transform` is `"none"`/`"log1p"`/`"periodic"` are
    omitted — those are handled by the embedder's own `_apply_transform`.
    """
    result: dict[str, dict[str, str]] = {}
    for mod_name, emb_cfg in embedders_cfg.items():
        field_to_type: dict[str, str] = {}
        for f in emb_cfg.get("fields", []):
            if f.get("kind") != "continuous":
                continue
            transform = f.get("transform", "none")
            if transform in NN_SCALER_TRANSFORMS:
                field_to_type[str(f["name"])] = transform
        if field_to_type:
            result[mod_name] = field_to_type
    return result


def build_field_spec(spec: Mapping[str, Any], cardinalities: Mapping[str, int] | None = None) -> FieldSpec:
    """Build a single :class:`FieldSpec` from a YAML-style dict.

    For `kind="categorical"` fields, `cardinality` can be specified
    inline in the spec, otherwise it is looked up in `cardinalities` by
    field name (typically auto-derived from the fitted categorical scaler).
    """
    name = str(spec["name"])
    kind = str(spec["kind"])

    cardinality = spec.get("cardinality")
    if kind == "categorical" and cardinality is None:
        if cardinalities is not None and name in cardinalities:
            cardinality = int(cardinalities[name])
        else:
            raise ValueError(
                f"Field '{name}': `cardinality` is required for categorical fields "
                "and was not provided explicitly or via the auto-cardinality map."
            )

    return FieldSpec(
        name=name,
        kind=kind,  # type: ignore[arg-type]
        cardinality=int(cardinality) if cardinality is not None else None,
        dim=int(spec["dim"]) if spec.get("dim") is not None else None,
        transform=str(spec.get("transform", "none")),  # type: ignore[arg-type]
    )


def build_embedder(kind: str, fields: list[FieldSpec], dim: int, **kwargs: Any) -> nn.Module:
    """Instantiate an embedder by kind string (`"event"` or `"particle"`).

    Unknown `kind` values raise `ValueError`. Unknown kwargs are
    forwarded to the embedder constructor as-is.
    """
    cls = EMBEDDER_KINDS.get(kind)
    if cls is None:
        raise ValueError(f"Unknown embedder kind: '{kind}'. Expected one of {sorted(EMBEDDER_KINDS)}.")
    return cls(fields=fields, dim=dim, **kwargs)


def build_composer(
    cfg: Mapping[str, Any],
    embedders_cfg: Mapping[str, Any],
    cardinalities: Mapping[str, Mapping[str, int]] | None = None,
    nn_scaler: nn.Module | None = None,
) -> Composer:
    """Assemble a :class:`Composer` from a declarative config.

    ``cfg`` holds composer-level options (shared token dim, CLS/registers,
    caps, …). ``embedders_cfg`` is a separate mapping that declares one
    entry per embedder — keeping them out of ``cfg`` means YAML authors
    can colocate the embedders block with the dataset-feature list rather
    than nesting it inside the composer knobs.

    Expected schemas::

        # ``cfg``:
        dim: int                     # shared token dim
        add_cls: bool = True
        n_registers: int = 0
        needs_kinematics: bool = False
        expected_max_tokens:         # optional per-modality token caps
          <name>: int
          ...

        # ``embedders_cfg``:
        <name>:
          kind: "event" | "particle"
          n_tokens: int            # event only (default 1)
          emit_kinematics: bool    # particle only (default False)
          zero_pad_tokens: bool    # particle only (default True)
          fields:
            - name: str
              kind: "continuous" | "categorical" | "vector"
              cardinality: int     # required for kind=categorical if not auto
              dim: int              # required for kind=vector
              transform: "none" | "log1p" | "standard" | "minmax" | "periodic"
        ...

    ``cardinalities`` is ``{modality_name: {field_name: cardinality}}``. It
    auto-fills any categorical field that omits its ``cardinality``.

    ``nn_scaler`` is any ``nn.Module`` taking a batch dict and returning a
    batch dict; it runs at the top of :meth:`Composer.forward`. For
    per-field type-aware scaling, pass a pre-built
    :class:`PerFieldFeatureScaler` (built by the project integration layer
    from fitted sklearn scalers on disk).
    """
    if "dim" not in cfg:
        raise ValueError("composer config: missing required key `dim`.")
    if not embedders_cfg:
        raise ValueError("build_composer: `embedders_cfg` cannot be empty.")

    dim = int(cfg["dim"])

    embedders: dict[str, nn.Module] = {}

    for name, emb_cfg in embedders_cfg.items():
        kind = str(emb_cfg.get("kind", "particle"))

        mod_cards: Mapping[str, int] | None = None
        if cardinalities is not None:
            mod_cards = cardinalities.get(name)

        fields = [build_field_spec(f, mod_cards) for f in emb_cfg.get("fields", [])]

        embedder_kwargs = {k: v for k, v in emb_cfg.items() if k not in ("kind", "fields")}
        embedders[name] = build_embedder(kind, fields=fields, dim=dim, **embedder_kwargs)

    return Composer(
        embedders=embedders,
        dim=dim,
        expected_max_tokens=dict(cfg.get("expected_max_tokens") or {}),
        add_cls=bool(cfg.get("add_cls", True)),
        n_registers=int(cfg.get("n_registers", 0)),
        needs_kinematics=bool(cfg.get("needs_kinematics", False)),
        nn_scaler=nn_scaler,
    )
