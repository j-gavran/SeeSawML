from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from f9columnar.ml.sources import SourcesConfig, SourcesConfigBuilder
from omegaconf import DictConfig, OmegaConf

from seesawml.models.attention.pooling import FieldAttentionPool
from seesawml.models.embeddings.config import SideTokens, VarlenTokenStream, build_field_spec
from seesawml.models.embeddings.embedders import EMBEDDER_KINDS, build_embedder
from seesawml.models.embeddings.scaler import (
    PerFieldFeatureScaler,
    build_per_source_field_feature_scalers,
    build_per_source_quantile_bins,
    check_source_fields,
    get_per_source_cardinalities,
    load_categories,
    transpose_per_source_to_per_field,
)
from seesawml.training.batch import ModelInputs
from seesawml.utils.logging import logger


@dataclass
class ComposerAux:
    """Disk-loaded auxiliary state captured at composer build time."""

    per_source_cards: dict[str, dict[str, dict[str, int]]] = field(default_factory=dict)
    nn_scalers: dict[str, PerFieldFeatureScaler] = field(default_factory=dict)
    per_source_bins: dict[str, dict[str, dict[str, np.ndarray]]] = field(default_factory=dict)


class Composer(nn.Module):
    """Joins per-modality embeddings into a single packed token stream.

    Runs each modality's embedder, projects every output to a shared width
    `dim`, assigns integer modality IDs, then packs the objects of all
    modalities, event by event, into one
    [`VarlenTokenStream`][seesawml.models.embeddings.config.VarlenTokenStream].
    CLS and register tokens are appended as side tokens, not inline.

    Parameters
    ----------
    embedders : dict[str, nn.Module]
        Mapping from modality name to its embedder module. Embedders whose
        `is_side_tokens` attribute is `True` are routed to the side stream
        (CLS/event tokens); all others go into the main stream.
    dim : int
        Shared token width. Each embedder's output is projected to this width
        before concatenation.
    add_cls : bool
        If `True` (default), prepend a learned CLS token to the side stream.
    n_registers : int
        Number of learned register tokens prepended before the CLS token in
        the side stream. `0` disables registers.
    nn_scalers : dict[str, nn.Module] | None
        Per-source feature scalers applied to the raw columns before the
        embedders run. When provided, the batch needs its `source_name` to
        select the right scaler.
    field_attention_pool : FieldAttentionPool | None
        Optional shared pool that replaces the per-modality sum over the
        field axis with single-query cross-attention. When provided,
        every embedder with `len(fields) >= 2` routes its stacked
        per-field embeddings through this module. Embedders with a
        single field auto-bypass the pool (pool on F=1 is just an MLP).
    """

    CLS_ID = 255
    REG_ID = 254

    def __init__(
        self,
        embedders: dict[str, nn.Module],
        dim: int,
        add_cls: bool = True,
        n_registers: int = 0,
        nn_scalers: dict[str, nn.Module] | None = None,
        field_attention_pool: FieldAttentionPool | None = None,
    ) -> None:
        super().__init__()
        if not embedders:
            raise ValueError("Composer requires at least one embedder!")

        if len(embedders) > 250:
            raise ValueError("Too many modalities - reserved ids start at 254!")

        self.nn_scalers = nn.ModuleDict(dict(nn_scalers)) if nn_scalers else None

        self.embedders = nn.ModuleDict(embedders)
        self.modality_registry: dict[str, int] = {name: i for i, name in enumerate(embedders)}
        self.dim = dim

        self.field_attention_pool = field_attention_pool
        self._pool_routed = self.pool_routed(embedders, field_attention_pool)

        self.main_names: list[str] = [name for name, e in embedders.items() if not getattr(e, "is_side_tokens", False)]
        self.side_names: list[str] = [name for name, e in embedders.items() if getattr(e, "is_side_tokens", False)]

        # per-embedder projection to shared dim
        projections: dict[str, nn.Module] = {}
        for name, e in embedders.items():
            out_dim = getattr(e, "out_dim", dim)
            if out_dim != dim:
                projections[name] = nn.Linear(out_dim, dim)
            else:
                projections[name] = nn.Identity()

        self.projections = nn.ModuleDict(projections)

        self.cls = nn.Parameter(torch.zeros(1, 1, dim)) if add_cls else None
        self.registers = nn.Parameter(torch.zeros(1, n_registers, dim)) if n_registers > 0 else None

        self._n_cls: int = 1 if add_cls else 0
        self._n_registers: int = int(n_registers)

        self._n_side_per_embedder: dict[str, int] = {}
        for name, e in embedders.items():
            if getattr(e, "is_side_tokens", False):
                self._n_side_per_embedder[name] = int(getattr(e, "n_tokens", 1))

        if self.cls is not None:
            nn.init.trunc_normal_(self.cls, std=0.02)

        if self.registers is not None:
            nn.init.trunc_normal_(self.registers, std=0.02)

    @staticmethod
    def pool_routed(
        embedders: Mapping[str, nn.Module],
        field_attention_pool: FieldAttentionPool | None,
    ) -> set[str]:
        """Return the names of the embedders that the field attention pool combines."""
        routed: set[str] = set()
        if field_attention_pool is None:
            return routed

        for name, e in embedders.items():
            fe = getattr(e, "field_embed", None)
            n_fields = len(fe.fields) if fe is not None else 0
            if n_fields >= 2:
                if name not in field_attention_pool.row_query:
                    raise ValueError(
                        f"Composer: FieldAttentionPool has no row query for modality "
                        f"'{name}'. Known: {sorted(field_attention_pool.row_query.keys())}."
                    )
                if getattr(fe, "field_fuser_net", None) is not None:
                    raise ValueError(
                        f"Composer: modality '{name}' defines `field_attention_pool` and "
                        "a `field_fuser:` block - remove one."
                    )
                if getattr(fe, "skip_embedder", False):
                    raise ValueError(
                        f"Composer: `field_attention_pool` reads the per-field encodings of modality '{name}', "
                        "which `skip_embedder: true` removes. Set one of the two."
                    )
                routed.add(name)

        return routed

    def forward(self, batch: ModelInputs) -> VarlenTokenStream:
        # scale the raw columns once, before the embedders
        if self.nn_scalers is not None:
            source_name = batch.source_name
            if source_name is None:
                raise ValueError("Composer was built with per-source nn_scalers, set `source_name` in the batch.")

            if source_name not in self.nn_scalers:
                raise KeyError(
                    f"Composer: no nn_scaler for source_name={source_name!r}. "
                    f"Known sources: {sorted(self.nn_scalers.keys())}. "
                    f"Check `inference.source_names` (or training source list) matches the scaler keys exactly."
                )

            batch = self.nn_scalers[source_name](batch)

        main = self._empty_main(batch) if self.is_flat_only else self._forward_main(batch)
        main.side = self._build_side(batch, main.batch_size, main.tokens.device)
        return main

    @property
    def is_flat_only(self) -> bool:
        return not self.main_names

    def _embed(self, name: str, batch: ModelInputs) -> torch.Tensor:
        """Embed one modality and project its tokens to the shared width."""
        pool = self.field_attention_pool if name in self._pool_routed else None
        columns = batch.modalities[name].columns
        tokens = self.embedders[name](columns, source_name=batch.source_name, field_pool=pool, modality_name=name)
        return self.projections[name](tokens)

    def _empty_main(self, batch: ModelInputs) -> VarlenTokenStream:
        """Return a main stream without tokens, for as many events as the flat modalities have."""
        columns: list[torch.Tensor] = []
        for name in self.side_names:
            if name in batch.modalities:
                columns.extend(batch.modalities[name].columns.values())

        if not columns:
            raise RuntimeError("Composer: no side modalities in batch!")

        sample = columns[0]
        dtype = sample.dtype if sample.is_floating_point() else torch.float32

        return VarlenTokenStream(
            tokens=torch.zeros(0, self.dim, dtype=dtype, device=sample.device),
            cu_seqlens=torch.zeros(sample.shape[0] + 1, dtype=torch.int32, device=sample.device),
            max_seqlen=0,
            modality_ids=torch.zeros(0, dtype=torch.long, device=sample.device),
        )

    def _forward_main(self, batch: ModelInputs) -> VarlenTokenStream:
        """Embed the objects of every modality and pack the tokens event by event."""
        # in the order of the batch, for which the collate built the permutation
        names = [name for name in batch.modalities if name in self.main_names]
        if not names:
            raise RuntimeError("Composer: no main-stream modalities in batch!")

        chunks: list[torch.Tensor] = []
        chunk_mids: list[torch.Tensor] = []
        for name in names:
            if batch.modalities[name].cu_seqlens is None:
                raise RuntimeError(f"Composer: modality {name!r} is not packed, set `layout: varlen` in the collate!")

            t = self._embed(name, batch)  # (T_m, D)
            mid = self.modality_registry[name]
            chunks.append(t)
            chunk_mids.append(torch.full((t.shape[0],), mid, dtype=torch.long, device=t.device))

        tokens = torch.cat(chunks, dim=0)  # (T_total, D)
        mids = torch.cat(chunk_mids, dim=0)

        # the permutation from modality by modality to event by event comes from the collate
        layout = batch.combined
        if layout is None:
            raise RuntimeError("The batch has no combined layout, set `combine_varlen_objects: true` in the collate!")

        if layout.perm.numel() != tokens.shape[0]:
            raise RuntimeError("combined_perm size does not match concatenated token count.")

        return VarlenTokenStream(
            tokens=tokens[layout.perm],
            cu_seqlens=layout.cu_seqlens,
            # no `int()`, which would fix the length of the traced event in the exported graph
            max_seqlen=layout.max_seqlen,
            modality_ids=mids[layout.perm],
        )

    def _build_side(self, batch: ModelInputs, B: int, device: torch.device) -> SideTokens | None:
        chunks: list[torch.Tensor] = []
        chunk_mids: list[torch.Tensor] = []
        slices: dict[str, tuple[int, int]] = {}
        cursor: int = 0

        if self.registers is not None:
            n = self._n_registers
            chunks.append(self.registers.expand(B, -1, -1))
            chunk_mids.append(torch.full((B, n), self.REG_ID, dtype=torch.long, device=device))
            slices["registers"] = (cursor, cursor + n)
            cursor += n

        if self.cls is not None:
            n = self._n_cls
            chunks.append(self.cls.expand(B, -1, -1))
            chunk_mids.append(torch.full((B, n), self.CLS_ID, dtype=torch.long, device=device))
            slices["cls"] = (cursor, cursor + n)
            cursor += n

        for name in self.side_names:
            if name not in batch.modalities:
                continue

            t = self._embed(name, batch)  # [B, n_tok, D]
            n = self._n_side_per_embedder[name]
            mid = self.modality_registry[name]
            chunks.append(t)
            chunk_mids.append(torch.full((B, n), mid, dtype=torch.long, device=device))
            slices[name] = (cursor, cursor + n)
            cursor += n

        if not chunks:
            return None

        tokens = torch.cat(chunks, dim=1)
        mids = torch.cat(chunk_mids, dim=1)

        return SideTokens(tokens=tokens, modality_ids=mids, slices=slices)


def _build_composer(
    cfg: Mapping[str, Any],
    embedders_cfg: Mapping[str, Any],
    cardinalities_per_source: Mapping[str, Mapping[str, Mapping[str, int]]] | None = None,
    nn_scalers: dict[str, nn.Module] | None = None,
    bins_per_modality: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
) -> Composer:
    """Assemble a `Composer` from a config.

    `cfg` holds composer-level options (shared token dim, CLS/registers,
    caps, ...). `embedders_cfg` is a separate mapping that declares one
    entry per embedder - keeping them out of `cfg` means YAML authors
    can colocate the embedders block with the dataset-feature list rather
    than nesting it inside the composer knobs.

    ```yaml
    # `cfg`: -> composer:
    dim: int                     # shared token dim
    add_cls: bool = True
    n_registers: int = 0
    expected_max_tokens:         # optional object cap per modality, which the model itself does not apply
      <name>: int
      ...

    field_attention_pool:        # optional, default null -> legacy sum
      heads: int                 # required when block is present
      dim_head: int              # required when block is present
      depth: int = 1             # stacked Perceiver-style cross-attn layers
      dropout: float = 0.1
      ff_block: str | null = null  # optional post-attn FFN: "SwiGLU" etc.
      ff_mult: float = 4.0
      norm_type: str = "RMSNorm"
      qk_norm_type: str | null = null

    # `embedders_cfg`: -> embedders:
    <name>:
      kind: "event" | "particle"
      n_tokens: int            # event only (default 1)
      fields:
        - name: str
          kind: "continuous" | "categorical" | "vector"
          dim: int              # required for kind=vector
          transform: "none" | "log" | "log1p" | "tanh" | "standard" | "log_standard"
                     | "minmax" | "logit" | "standard_logit" | "periodic"
                     | "quantile_piecewise" | "learnable_piecewise"
                     | "learnable_periodic" | "onehot"
        ...
    ```
    """
    if "dim" not in cfg:
        raise ValueError("composer config: missing required key `dim`!")

    if not embedders_cfg:
        raise ValueError("build_composer: `embedders_cfg` cannot be empty!")

    dim = int(cfg["dim"])

    embedders: dict[str, nn.Module] = {}

    for name, emb_cfg in embedders_cfg.items():
        kind = emb_cfg.get("kind", None)
        if kind is None:
            raise ValueError(f"embedder '{name}': missing required key `kind`!")

        kind = str(kind)

        if kind not in EMBEDDER_KINDS:
            raise ValueError(f"embedder '{name}': invalid kind '{kind}'!")

        mod_cards_per_source: Mapping[str, Mapping[str, int]] | None = None
        if cardinalities_per_source is not None:
            mod_cards_per_source = cardinalities_per_source.get(name)

        mod_bins: Mapping[str, Mapping[str, Any]] | None = None
        if bins_per_modality is not None:
            mod_bins = bins_per_modality.get(name)

        fields = [
            build_field_spec(
                f,
                cardinalities_per_source=mod_cards_per_source,
                bins_per_source=mod_bins,
            )
            for f in emb_cfg.get("fields", [])
        ]

        embedder_kwargs = {k: v for k, v in emb_cfg.items() if k not in ("kind", "fields")}
        embedders[name] = build_embedder(kind, fields=fields, dim=dim, modality_name=name, **embedder_kwargs)

    field_pool: FieldAttentionPool | None = None
    pool_cfg = cfg.get("field_attention_pool", None)
    if pool_cfg is not None:
        field_pool = FieldAttentionPool(
            dim=dim,
            heads=int(pool_cfg["heads"]),
            dim_head=int(pool_cfg["dim_head"]),
            modality_names=list(embedders.keys()),
            depth=int(pool_cfg.get("depth", 1)),
            dropout=float(pool_cfg.get("dropout", 0.1)),
            ff_block=pool_cfg.get("ff_block", None),
            ff_mult=float(pool_cfg.get("ff_mult", 4.0)),
            norm_type=str(pool_cfg.get("norm_type", "RMSNorm")),
            qk_norm_type=pool_cfg.get("qk_norm_type", None),
            talking_heads=bool(pool_cfg.get("talking_heads", False)),
            sdp_backend=pool_cfg.get("sdp_backend", None),
        )

    return Composer(
        embedders=embedders,
        dim=dim,
        add_cls=bool(cfg.get("add_cls", True)),
        n_registers=int(cfg.get("n_registers", 0)),
        nn_scalers=nn_scalers,
        field_attention_pool=field_pool,
    )


def _transpose_per_source_cardinalities(
    per_source: Mapping[str, Mapping[str, Mapping[str, int]]],
) -> dict[str, dict[str, dict[str, int]]]:
    """Reshape `{source: {modality: {field: card}}}` -> `{modality: {field: {source: card}}}`."""
    out: dict[str, dict[str, dict[str, int]]] = {}
    for source, mods in per_source.items():
        for modality, field_cards in mods.items():
            mod_out = out.setdefault(modality, {})
            for f, card in field_cards.items():
                mod_out.setdefault(f, {})[source] = int(card)
    return out


def build_model_composer(
    model_conf: DictConfig,
    sources_conf: SourcesConfig | DictConfig | dict[str, Any],
    dataset_conf: DictConfig,
    composer_aux: ComposerAux | None = None,
) -> tuple[Composer | None, ComposerAux]:
    """Build a `Composer` from top-level `composer` + `embedders` sections of `model_conf`.

    Per-source `PerFieldFeatureScaler`s are loaded from disk and stored on the
    composer as a `ModuleDict` keyed by source name. The training loop must
    then call `composer(batch)` per source, with its `source_name` in the batch.

    If `composer_aux` is provided, the disk-loaded state (cardinalities,
    NN scalers, quantile bins) is taken from it instead of re-reading the
    per-source pickles. Returns `(composer, aux)` so callers can persist
    the captured aux into the checkpoint blob.
    """
    composer_cfg = model_conf.get("composer", None)
    embedders_cfg = model_conf.get("embedders", None)

    if composer_cfg is None and embedders_cfg is None:
        return None, ComposerAux()

    if composer_cfg is None:
        raise ValueError("Found `embedders:` at top level but no `composer:` section!")

    if embedders_cfg is None:
        raise ValueError("Found `composer:` at top level but no `embedders:` section!")

    if not isinstance(sources_conf, SourcesConfig):
        if isinstance(sources_conf, DictConfig):
            sources_conf = OmegaConf.to_container(sources_conf, resolve=True)  # type: ignore[assignment]

        sources_conf = SourcesConfigBuilder.from_config(sources_conf).build()

    if composer_aux is None:
        check_source_fields(embedders_cfg, sources_conf)

        categories = load_categories(sources_conf, dataset_conf, embedders_cfg)
        nn_scalers = build_per_source_field_feature_scalers(sources_conf, dataset_conf, embedders_cfg, categories)
        per_source_bins = build_per_source_quantile_bins(sources_conf, dataset_conf, embedders_cfg)
        composer_aux = ComposerAux(
            per_source_cards=get_per_source_cardinalities(sources_conf, embedders_cfg, categories),
            nn_scalers=nn_scalers,
            per_source_bins=per_source_bins,
        )
    else:
        logger.info("Reusing checkpointed composer_aux (skipping per-source disk reads).")

    cardinalities_per_source = _transpose_per_source_cardinalities(composer_aux.per_source_cards)
    bins_per_modality = (
        transpose_per_source_to_per_field(composer_aux.per_source_bins) if composer_aux.per_source_bins else None
    )

    logger.info(
        f"Building Composer (embedders={list(embedders_cfg.keys())}, "
        f"per_source_nn_scalers={'on' if composer_aux.nn_scalers else 'off'}, "
        f"per_source_quantile_bins={'on' if bins_per_modality else 'off'}, "
        f"per_source_cardinalities={'on' if cardinalities_per_source else 'off'}, "
        f"sources={[s.name for s in sources_conf.sources]})."
    )

    composer = _build_composer(
        composer_cfg,
        embedders_cfg,
        cardinalities_per_source=cardinalities_per_source,
        nn_scalers=composer_aux.nn_scalers if composer_aux.nn_scalers else None,  # type: ignore[arg-type]
        bins_per_modality=bins_per_modality,
    )

    return composer, composer_aux
