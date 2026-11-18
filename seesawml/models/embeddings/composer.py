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
from seesawml.models.embeddings.config import (
    DenseTokenStream,
    SideTokens,
    VarlenTokenStream,
    build_field_spec,
    is_tracing,
)
from seesawml.models.embeddings.embedders import EMBEDDER_KINDS, build_embedder
from seesawml.models.embeddings.scaler import (
    PerFieldFeatureScaler,
    build_per_source_cardinalities,
    build_per_source_field_feature_scalers,
    build_per_source_quantile_bins,
    transpose_per_source_to_per_field,
)
from seesawml.utils.logging import logger


@dataclass
class ComposerAux:
    """Disk-loaded auxiliary state captured at composer build time."""

    per_source_cards: dict[str, dict[str, dict[str, int]]] = field(default_factory=dict)
    nn_scalers: dict[str, PerFieldFeatureScaler] = field(default_factory=dict)
    per_source_bins: dict[str, dict[str, dict[str, np.ndarray]]] = field(default_factory=dict)


class Composer(nn.Module):
    """Joins per-modality embeddings into a single TokenStream.

    Runs each modality's embedder, projects every output to a shared width
    `dim`, assigns integer modality IDs, then concatenates the results into
    one [`DenseTokenStream`][seesawml.models.embeddings.config.DenseTokenStream]
    or [`VarlenTokenStream`][seesawml.models.embeddings.config.VarlenTokenStream].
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
    expected_max_tokens : dict[str, int] | None
        Optional per-modality token budget. At runtime, if a dense modality
        exceeds its cap the forward raises rather than silently truncating.
        `None` disables all cap checks.
    add_cls : bool
        If `True` (default), prepend a learned CLS token to the side stream.
    n_registers : int
        Number of learned register tokens prepended before the CLS token in
        the side stream. `0` disables registers.
    needs_kinematics : bool
        If `True`, propagate `(pt, eta, phi, e)` kinematics through the
        token stream. Not used at the moment.
    nn_scalers : dict[str, nn.Module] | None
        Per-source feature scalers applied to the raw batch dict before
        embedders run. When provided, `forward` requires `source_name` to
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
        expected_max_tokens: dict[str, int] | None = None,
        add_cls: bool = True,
        n_registers: int = 0,
        needs_kinematics: bool = False,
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
        self.expected_max_tokens = dict(expected_max_tokens or {})
        self.needs_kinematics = needs_kinematics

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

        # propagate the kinematics requirement to embedders that can emit it
        for e in embedders.values():
            if hasattr(e, "emit_kinematics"):
                provides_kinematics = getattr(e, "provides_kinematics", False)
                setattr(e, "emit_kinematics", needs_kinematics and provides_kinematics)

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

    def _detect_layout(self, batch: dict[str, dict[str, torch.Tensor]]) -> str:
        for name in self.main_names:
            if name in batch:
                return "varlen" if "cu_seqlens" in batch[name] else "dense"

        # flat-only: no main embedders configured at all, composer makes an empty `(B, 0, D)`
        if not self.main_names:
            return "dense"

        raise RuntimeError("Composer: no main-stream modalities in batch!")

    def forward(
        self,
        batch: dict[str, dict[str, torch.Tensor]],
        source_name: str | None = None,
    ) -> DenseTokenStream | VarlenTokenStream:
        # apply feature scaling to the raw per-modality dict once, upstream of the embedders
        if self.nn_scalers is not None:
            if source_name is None:
                raise ValueError("Composer was built with per-source nn_scalers; pass `source_name=...` to forward().")

            if source_name not in self.nn_scalers:
                raise KeyError(
                    f"Composer: no nn_scaler for source_name={source_name!r}. "
                    f"Known sources: {sorted(self.nn_scalers.keys())}. "
                    f"Check `inference.source_names` (or training source list) matches the scaler keys exactly."
                )

            batch = self.nn_scalers[source_name](batch)

        layout = self._detect_layout(batch)

        main: DenseTokenStream | VarlenTokenStream
        if layout == "dense":
            main = self._forward_main_dense(batch, source_name=source_name)
        else:
            main = self._forward_main_varlen(batch, source_name=source_name)

        main.side = self._build_side(batch, main.batch_size, main.tokens.device, source_name=source_name)
        return main

    def _forward_main_dense(
        self,
        batch: dict[str, dict[str, torch.Tensor]],
        source_name: str | None = None,
    ) -> DenseTokenStream:
        streams: list[DenseTokenStream] = []

        for name in self.main_names:
            if name not in batch:
                continue

            pool = self.field_attention_pool if name in self._pool_routed else None
            s: DenseTokenStream = self.embedders[name](
                batch[name],
                source_name=source_name,
                field_pool=pool,
                modality_name=name,
            )
            if s.layout != "dense":
                raise RuntimeError(f"{name}: expected dense stream, got {s.layout}!")

            cap = self.expected_max_tokens.get(name, None)
            if cap is not None and not is_tracing():  # handled by dataloader - runtime safety check
                n = s.tokens.shape[1]
                if n > cap:
                    raise RuntimeError(f"{name}: dense N={n} exceeds budget {cap}; pre-truncate in the dataloader!")

            s = self._project_dense(s, name)
            s = self._tag_dense(s, self.modality_registry[name])
            streams.append(s)

        if not streams:
            if not self.main_names:
                # flat-only path: emit an empty `(B, 0, D)` main stream
                return self._empty_dense_main(batch)

            raise RuntimeError("Composer: no main-stream modalities matched!")

        return self._concat_dense(streams)

    def _empty_dense_main(self, batch: dict[str, dict[str, torch.Tensor]]) -> DenseTokenStream:
        """Build an empty `(B, 0, D)` main stream from any side modality's batch shape."""
        sample: torch.Tensor | None = None
        for name in self.side_names:
            if name not in batch:
                continue

            modality_dct = batch[name]
            if not modality_dct:
                continue

            sample = next(iter(modality_dct.values()))
            break

        if sample is None:
            raise RuntimeError("Composer flat-only path: batch carries no side modalities.")

        B = sample.shape[0]
        device = sample.device
        dtype = sample.dtype if sample.is_floating_point() else torch.float32

        tokens = torch.zeros(B, 0, self.dim, device=device, dtype=dtype)
        valid = torch.zeros(B, 0, dtype=torch.bool, device=device)
        mids = torch.zeros(B, 0, dtype=torch.long, device=device)

        if self.needs_kinematics:
            kin = torch.zeros(B, 0, 4, device=device, dtype=dtype)
            hk = torch.zeros(B, 0, dtype=torch.bool, device=device)
        else:
            kin = None
            hk = None

        return DenseTokenStream(
            tokens=tokens,
            valid=valid,
            modality_ids=mids,
            kinematics=kin,
            has_kin=hk,
            known_max_seqlen=0,
        )

    @property
    def is_flat_only(self) -> bool:
        return not self.main_names

    def _project_dense(self, s: DenseTokenStream, name: str) -> DenseTokenStream:
        s.tokens = self.projections[name](s.tokens)
        return s

    def _tag_dense(self, s: DenseTokenStream, mid: int) -> DenseTokenStream:
        B, N, _ = s.tokens.shape
        device = s.tokens.device
        dtype = s.tokens.dtype

        s.modality_ids = torch.full((B, N), mid, dtype=torch.long, device=device)

        if self.needs_kinematics:
            if s.kinematics is None:
                s.kinematics = torch.zeros(B, N, 4, device=device, dtype=dtype)
                s.has_kin = torch.zeros(B, N, dtype=torch.bool, device=device)
            else:
                s.has_kin = torch.ones(B, N, dtype=torch.bool, device=device)
        else:
            s.kinematics = None
            s.has_kin = None

        return s

    def _concat_dense(self, streams: list[DenseTokenStream]) -> DenseTokenStream:
        tokens = torch.cat([s.tokens for s in streams], dim=1)
        valid = torch.cat([s.valid for s in streams], dim=1)
        mids = torch.cat([s.modality_ids for s in streams], dim=1)

        if self.needs_kinematics:
            kin = torch.cat([s.kinematics for s in streams], dim=1)  # type: ignore[misc]
            hk = torch.cat([s.has_kin for s in streams], dim=1)  # type: ignore[misc]
        else:
            kin = None
            hk = None

        return DenseTokenStream(
            tokens=tokens,
            valid=valid,
            modality_ids=mids,
            kinematics=kin,
            has_kin=hk,
            known_max_seqlen=tokens.shape[1],
        )

    def _forward_main_varlen(
        self, batch: dict[str, dict[str, torch.Tensor]], source_name: str | None = None
    ) -> VarlenTokenStream:
        concat_names = [
            name
            for name in batch.keys()
            if name in self.embedders and name in self.main_names and "cu_seqlens" in batch[name]
        ]
        if not concat_names:
            raise RuntimeError("Composer varlen path: no main-stream varlen modalities in batch!")

        streams: list[VarlenTokenStream] = []
        for name in concat_names:
            pool = self.field_attention_pool if name in self._pool_routed else None
            s: VarlenTokenStream = self.embedders[name](
                batch[name],
                source_name=source_name,
                field_pool=pool,
                modality_name=name,
            )
            if s.layout != "varlen":
                raise RuntimeError(f"{name}: expected varlen stream, got {s.layout}!")

            s = self._project_varlen(s, name)
            s = self._tag_varlen(s, self.modality_registry[name])
            streams.append(s)

        return self._concat_varlen(streams, batch, concat_names)

    def _concat_varlen(
        self,
        streams: list[VarlenTokenStream],
        batch: dict[str, dict[str, torch.Tensor]],
        concat_names: list[str],
    ) -> VarlenTokenStream:
        # modality-major concat in the dataloader's (perm-building) order
        tokens_cat = torch.cat([s.tokens for s in streams], dim=0)  # (T_total, D)
        mids_cat = torch.cat([s.modality_ids for s in streams], dim=0)

        if self.needs_kinematics:
            kin_cat = torch.cat([s.kinematics for s in streams], dim=0)  # type: ignore[misc]
            hk_cat = torch.cat([s.has_kin for s in streams], dim=0)  # type: ignore[misc]
        else:
            kin_cat = None
            hk_cat = None

        # reorder via the precomputed permutation the dataloader stashed on `metadata`
        meta = batch.get("metadata", None)
        if meta is None:
            raise RuntimeError("Composer varlen path requires `metadata` with combined reorder info!")

        perm = meta.get("combined_perm")
        cu_seqlens = meta.get("combined_cu_seqlens")
        if perm is None or cu_seqlens is None:
            raise RuntimeError("Missing `combined_perm` / `combined_cu_seqlens` in metadata!")

        if perm.numel() != tokens_cat.shape[0]:
            raise RuntimeError(
                f"combined_perm size ({perm.numel()}) does not match concatenated token count "
                f"({tokens_cat.shape[0]}); the dataloader and composer disagree on which varlen "
                f"modalities are in main. Concat order was {concat_names}."
            )

        tokens_out = tokens_cat[perm]
        mids_out = mids_cat[perm]
        kin_out = kin_cat[perm] if kin_cat is not None else None
        hk_out = hk_cat[perm] if hk_cat is not None else None

        return VarlenTokenStream(
            tokens=tokens_out,
            cu_seqlens=cu_seqlens,
            max_seqlen=int(meta["combined_max_seqlen"]),
            modality_ids=mids_out,
            kinematics=kin_out,
            has_kin=hk_out,
        )

    def _project_varlen(self, s: VarlenTokenStream, name: str) -> VarlenTokenStream:
        s.tokens = self.projections[name](s.tokens)
        return s

    def _tag_varlen(self, s: VarlenTokenStream, mid: int) -> VarlenTokenStream:
        T = s.tokens.shape[0]
        device = s.tokens.device
        dtype = s.tokens.dtype

        s.modality_ids = torch.full((T,), mid, dtype=torch.long, device=device)

        if self.needs_kinematics:
            if s.kinematics is None:
                s.kinematics = torch.zeros(T, 4, device=device, dtype=dtype)
                s.has_kin = torch.zeros(T, dtype=torch.bool, device=device)
            else:
                s.has_kin = torch.ones(T, dtype=torch.bool, device=device)
        else:
            s.kinematics = None
            s.has_kin = None

        return s

    def _build_side(
        self,
        batch: dict[str, dict[str, torch.Tensor]],
        B: int,
        device: torch.device,
        source_name: str | None = None,
    ) -> SideTokens | None:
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
            if name not in batch:
                continue

            pool = self.field_attention_pool if name in self._pool_routed else None
            s: DenseTokenStream = self.embedders[name](
                batch[name],
                source_name=source_name,
                field_pool=pool,
                modality_name=name,
            )
            if s.layout != "dense":
                raise RuntimeError(f"side embedder {name} must be dense!")

            t = self.projections[name](s.tokens)  # [B, n_tok, D]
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
    needs_kinematics: bool = False
    expected_max_tokens:         # optional per-modality token caps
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
      talking_heads: bool = false

    # `embedders_cfg`: -> embedders:
    <name>:
      kind: "event" | "particle"
      n_tokens: int            # event only (default 1)
      zero_pad_tokens: bool    # particle only (default True)
      fields:
        - name: str
          kind: "continuous" | "categorical" | "vector"
          dim: int              # required for kind=vector
          transform: "none" | "log" | "log1p" | "tanh" | "standard" | "minmax"
                     | "logit" | "standard_logit" | "periodic"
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
        expected_max_tokens=dict(cfg.get("expected_max_tokens") or {}),
        add_cls=bool(cfg.get("add_cls", True)),
        n_registers=int(cfg.get("n_registers", 0)),
        needs_kinematics=bool(cfg.get("needs_kinematics", False)),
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


def _validate_modality_alignment(
    embedders_cfg: Mapping[str, Any],
    sources_conf: SourcesConfig,
) -> None:
    """Raise if any source declares a `collate.modalities` key the embedders don't know."""
    embedder_names = set(embedders_cfg.keys())
    for source in sources_conf.sources:
        if source.collate_config is None:
            continue

        source_names = set(source.collate_config.modalities.keys())
        unknown = source_names - embedder_names
        if unknown:
            raise ValueError(
                f"Source {source.name!r}: `collate.modalities` declares "
                f"{sorted(unknown)} which are not embedder modalities "
                f"(known: {sorted(embedder_names)})"
            )


def build_model_composer(
    model_conf: DictConfig,
    sources_conf: SourcesConfig | DictConfig | dict[str, Any],
    dataset_conf: DictConfig,
    composer_aux: ComposerAux | None = None,
) -> tuple[Composer | None, ComposerAux]:
    """Build a `Composer` from top-level `composer` + `embedders` sections of `model_conf`.

    Per-source `PerFieldFeatureScaler`s are loaded from disk and stored on the
    composer as a `ModuleDict` keyed by source name. The training loop must
    then call `composer(batch, source_name=...)` per source.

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

    _validate_modality_alignment(embedders_cfg, sources_conf)

    if composer_aux is None:
        per_source_cards = build_per_source_cardinalities(sources_conf, dataset_conf, embedders_cfg)
        nn_scalers = build_per_source_field_feature_scalers(sources_conf, dataset_conf, embedders_cfg)
        per_source_bins = build_per_source_quantile_bins(sources_conf, dataset_conf, embedders_cfg)
        composer_aux = ComposerAux(
            per_source_cards=per_source_cards,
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
