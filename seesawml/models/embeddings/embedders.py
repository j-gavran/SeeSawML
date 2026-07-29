from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from seesawml.models.components.ff_blocks import select_ff_block
from seesawml.models.components.norms import RMSNorm
from seesawml.models.embeddings.categorical import PerSourceCategoricalEmbedding, PerSourceCategoricalOneHot
from seesawml.models.embeddings.config import (
    NN_SCALER_TRANSFORMS,
    PERIODIC_TRANSFORMS,
    PIECEWISE_TRANSFORMS,
    DenseTokenStream,
    FieldSpec,
    VarlenTokenStream,
)
from seesawml.models.embeddings.periodic import build_periodic_encoder
from seesawml.models.embeddings.piecewise import build_piecewise_encoder


@dataclass(frozen=True)
class FieldFuserConfig:
    """Per-modality field_fuser net applied after a modality's fields are combined."""

    fuse: str = "sum"  # combine mode: "sum" or "cat"
    activation: str = "swiglu"
    mult: float = 4.0
    dropout: float = 0.0
    norm_type: str | None = None
    depth: int = 1
    residual: bool = False
    output_dropout: bool = True


def build_field_fuser_config(cfg: Mapping[str, Any] | None) -> FieldFuserConfig | None:
    """Parse a YAML `field_fuser:` block into a `FieldFuserConfig`. `None` -> field_fuser disabled."""
    if cfg is None:
        return None

    allowed = {
        "fuse",
        "activation",
        "mult",
        "dropout",
        "norm_type",
        "depth",
        "residual",
        "output_dropout",
    }

    unknown = set(cfg.keys()) - allowed
    if unknown:
        raise ValueError(f"Unknown keys in `field_fuser:` config: {unknown}. Allowed: {allowed}.")

    fuse = str(cfg.get("fuse", "sum"))
    if fuse not in {"sum", "cat"}:
        raise ValueError(f"`field_fuser.fuse` must be 'sum' or 'cat', got {fuse!r}.")

    norm_type = cfg.get("norm_type", None)

    return FieldFuserConfig(
        fuse=fuse,
        activation=str(cfg.get("activation", "swiglu")),
        mult=float(cfg.get("mult", 4.0)),
        dropout=float(cfg.get("dropout", 0.0)),
        norm_type=str(norm_type) if norm_type is not None else None,
        depth=int(cfg.get("depth", 1)),
        residual=bool(cfg.get("residual", False)),
        output_dropout=bool(cfg.get("output_dropout", True)),
    )


class FieldEmbedder(nn.Module):
    """Per-field encoders summed and layer-normed into [..., dim].

    Shape-agnostic and works on:
        - `[B, N]` (dense jagged)
        - `[T]` (varlen jagged)
        - `[B]` (event scalars)

    Three opt-in settings control how per-field embeddings combine:

    - `per_field_norm` (default `False`): when `True`, each field's
      embedding is RMSNorm-normalized *before* summation. Gives every
      field a unit-magnitude voice in the sum so one field cannot
      dominate by sheer magnitude.
    - `per_field_weight` (default `False`): when `True`, each field's
      embedding is multiplied by a learnable scalar (`alpha[name]`,
      initialized to 1.0) before summation. Lets the model learn
      explicit per-field importance weights rather than encoding them
      implicitly in the encoder magnitudes.
    - `fuse_norm_type` (default `None`): norm applied to the
      summed embedding. `None` skips the final norm entirely.
    - `field_fuser` (default `None`): an optional `FieldFuserConfig`. When set,
      the combined token runs through a small per-modality feed-forward
      net (default SwiGLU, built via `select_ff_block`). Its `fuse` field
      also selects how the per-field encodings are combined: `"sum"`
      (default) or `"cat"` (concatenate, then project back to `dim`).
    """

    _float_probe: torch.Tensor

    def __init__(
        self,
        fields: list[FieldSpec],
        dim: int,
        modality_name: str | None = None,
        per_field_norm: bool = False,
        per_field_weight: bool = False,
        fuse_norm_type: str | None = None,
        field_fuser: FieldFuserConfig | Mapping[str, Any] | None = None,
        skip_embedder: bool = False,
    ) -> None:
        super().__init__()
        if not fields:
            raise ValueError("FieldEmbedder requires at least one field!")

        self.fields = list(fields)
        self.dim = dim
        self.modality_name = modality_name
        self.skip_embedder = skip_embedder  # skips the to sequence embedder
        self.encoders = nn.ModuleDict()

        _skipped_width = 0  # only used when skip_embedder=True, to track the total width of the skipped encodings

        for f in self.fields:
            if f.kind == "continuous":
                if self.skip_embedder:
                    if f.transform in PIECEWISE_TRANSFORMS or f.transform in PERIODIC_TRANSFORMS:
                        raise ValueError(f"{f.name}: transform {f.transform!r} cannot be skipped.")

                    _skipped_width += 2 if f.transform == "periodic" else 1
                elif f.transform in PIECEWISE_TRANSFORMS:
                    self.encoders[f.name] = build_piecewise_encoder(f.transform, f.piecewise, dim, f.name)
                elif f.transform in PERIODIC_TRANSFORMS:
                    self.encoders[f.name] = build_periodic_encoder(f.transform, f.periodic, dim, f.name)
                else:
                    in_dim = 2 if f.transform == "periodic" else 1
                    self.encoders[f.name] = nn.Linear(in_dim, dim)
            elif f.kind == "categorical":
                if f.cardinalities_per_source is None:
                    raise ValueError(f"{f.name}: categorical requires `cardinalities_per_source`!")

                if f.transform == "onehot":
                    if not self.skip_embedder:
                        raise ValueError(f"{f.name}: transform 'onehot' needs skip_embedder=True.")

                    onehot = PerSourceCategoricalOneHot(
                        field_name=f.name,
                        embedding_dim=dim,
                        cardinalities_per_source=f.cardinalities_per_source,
                    )
                    _skipped_width += onehot.n_slots
                    self.encoders[f.name] = onehot
                elif f.transform in {"none", "table"}:
                    if self.skip_embedder:
                        raise ValueError(
                            f"{f.name}: skip_embedder=True is incompatible with categorical table embedding."
                        )

                    self.encoders[f.name] = PerSourceCategoricalEmbedding(
                        field_name=f.name,
                        embedding_dim=dim,
                        cardinalities_per_source=f.cardinalities_per_source,
                    )
                else:
                    raise ValueError(
                        f"{f.name}: categorical transform must be 'none', 'table', or 'onehot', got {f.transform!r}."
                    )
            elif f.kind == "vector":
                if self.skip_embedder:
                    raise ValueError(f"{f.name} cannot be skipped.")

                if f.dim is None:
                    raise ValueError(f"{f.name}: vector requires dim.")

                self.encoders[f.name] = nn.Linear(f.dim, dim)
            else:
                raise ValueError(f"unknown field kind: {f.kind}.")

        # normed before the sum, so no field drowns the others out by magnitude
        self.per_field_norm: nn.ModuleDict | None = None
        if per_field_norm:
            norms = nn.ModuleDict()
            for f in self.fields:
                norms[f.name] = RMSNorm(dim)

            self.per_field_norm = norms

        # learnable per-field scalar weight
        self.per_field_weight: nn.ParameterDict | None = None
        if per_field_weight:
            weights = nn.ParameterDict()
            for f in self.fields:
                weights[f.name] = nn.Parameter(torch.ones(()))

            self.per_field_weight = weights

        self.fuse_norm: nn.Module | None
        if fuse_norm_type is None:
            self.fuse_norm = None
        elif fuse_norm_type == "LayerNorm":
            self.fuse_norm = nn.LayerNorm(dim)
        elif fuse_norm_type == "RMSNorm":
            self.fuse_norm = RMSNorm(dim)
        else:
            raise ValueError(f"fuse_norm_type must be 'LayerNorm', 'RMSNorm', or None, got {fuse_norm_type!r}.")

        # optional per-modality field_fuser net (combine mode + post-combine feed-forward)
        field_fuser_cfg: FieldFuserConfig | None
        if isinstance(field_fuser, FieldFuserConfig):
            field_fuser_cfg = field_fuser
        else:
            field_fuser_cfg = build_field_fuser_config(field_fuser)

        # default to sum unless skip_embedder (cat is only valid with skip_embedder)
        self.fuse_mode: str = "cat" if self.skip_embedder else "sum"

        self.cat_proj: nn.Module | None = None
        self.field_fuser_net: nn.Module | None = None

        # projection is needed to get to `dim` that the model expects
        if self.skip_embedder:
            self.cat_proj = nn.Linear(_skipped_width, dim)

        if field_fuser_cfg is not None:
            if self.fuse_norm is not None and field_fuser_cfg.norm_type is not None:
                raise ValueError("Specify only one of `fuse_norm_type` or `field_fuser.norm_type`!")

            self.fuse_mode = field_fuser_cfg.fuse
            if field_fuser_cfg.fuse == "cat":
                self.cat_proj = nn.Linear(len(self.fields) * dim, dim)

            self.field_fuser_net = select_ff_block(
                activation=field_fuser_cfg.activation,
                dim=dim,
                mult=field_fuser_cfg.mult,
                dropout=field_fuser_cfg.dropout,
                norm_type=field_fuser_cfg.norm_type,
                dim_out=dim,
                output_dropout=field_fuser_cfg.output_dropout,
                depth=field_fuser_cfg.depth,
                residual=field_fuser_cfg.residual,
            )

        self.register_buffer("_float_probe", torch.empty(0), persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @torch.no_grad()
    def _apply_transform(self, x: torch.Tensor, f: FieldSpec, invalid: torch.Tensor | None = None) -> torch.Tensor:
        if f.transform in NN_SCALER_TRANSFORMS:
            out = x.unsqueeze(-1)  # nan-cleanup applied upstream by NNDenseScaler in Composer
        else:
            nonfinite = ~torch.isfinite(x)

            if f.transform == "none":
                out = x.unsqueeze(-1)
            elif f.transform == "log":
                # clamp away from zero to avoid -inf
                out = torch.log(x.clamp(min=1e-6)).unsqueeze(-1)
            elif f.transform == "log1p":
                # clamp guards against tiny negatives from fp noise in upstream ops
                out = torch.log1p(x.clamp(min=0.0)).unsqueeze(-1)
            elif f.transform == "tanh":
                out = torch.tanh(x).unsqueeze(-1)
            elif f.transform == "periodic":
                # angles: stack [sin, cos] as the last dim
                out = torch.stack([torch.sin(x), torch.cos(x)], dim=-1)
            else:
                raise ValueError(f"Unknown transform: {f.transform}!")

            out = out.masked_fill(nonfinite.unsqueeze(-1), 0.0)

        if invalid is not None:
            out = out.masked_fill(invalid.unsqueeze(-1), 0.0)

        return out

    def _encode_field(
        self,
        f: FieldSpec,
        x: torch.Tensor,
        batch: dict[str, torch.Tensor],
        source_name: str | None,
    ) -> torch.Tensor:
        """Encode a single field into `[..., dim]`.

        Shared between `encode` (sum) and `encode_stacked` (the
        attention-pool path) so the two stay in sync on per-field
        encoding behaviour, including `per_field_norm` and
        `per_field_weight` application order.
        """
        if f.kind == "continuous":
            if not x.is_floating_point():
                x = x.to(self._float_probe.dtype)

            valid = batch.get("valid", None)
            field_invalid = ~valid if valid is not None else None

            if f.transform in PIECEWISE_TRANSFORMS:
                h = self.encoders[f.name](x, invalid=field_invalid, source_name=source_name)
            elif f.transform in PERIODIC_TRANSFORMS:
                h = self.encoders[f.name](x, invalid=field_invalid)
            else:
                h = self._apply_transform(x, f, invalid=field_invalid)
                if not self.skip_embedder:
                    h = self.encoders[f.name](h)

        elif f.kind == "categorical":
            h = self.encoders[f.name](x.to(torch.long), source_name=source_name)
        else:  # vector
            h = self.encoders[f.name](x)

        if self.per_field_norm is not None:
            h = self.per_field_norm[f.name](h)

        if self.per_field_weight is not None:
            h = h * self.per_field_weight[f.name]

        return h

    def encode(
        self,
        batch: dict[str, torch.Tensor],
        source_name: str | None = None,
    ) -> torch.Tensor:
        """Returns the combined per-token embedding with shape `[..., dim]`.

        Leading shape follows the inputs: `[B, N, dim]` for dense jagged,
        `[T, dim]` for varlen jagged, `[B, dim]` for event scalars.

        `source_name` is forwarded only to encoders that accept it
        (currently `PerSourceQuantilePiecewiseEncodingLayer`), the
        rest ignore the kwarg.
        """
        acc: torch.Tensor
        if self.fuse_mode == "cat":
            combined = self.encode_stacked(batch, source_name=source_name)

            if self.cat_proj is None:
                raise RuntimeError("FieldEmbedder: `cat` fuse mode requires a `cat_proj` projection!")

            # skipping leaves the fields already side by side, otherwise they are stacked
            if not self.skip_embedder:
                combined = combined.flatten(-2, -1)  # [..., F, dim] -> [..., F * dim]

            acc = self.cat_proj(combined)
        else:
            summed: torch.Tensor | None = None
            for f in self.fields:
                if f.name not in batch:
                    continue

                h = self._encode_field(f, batch[f.name], batch, source_name)
                summed = h if summed is None else summed + h

            if summed is None:
                raise RuntimeError("None of the configured fields were present in the input batch!")

            acc = summed

        if self.fuse_norm is not None:
            acc = self.fuse_norm(acc)

        if self.field_fuser_net is not None:
            acc = self.field_fuser_net(acc)

        return acc

    def encode_stacked(
        self,
        batch: dict[str, torch.Tensor],
        source_name: str | None = None,
    ) -> torch.Tensor:
        """Returns per-field embeddings stacked along a new `F` axis.

        Output shape: `[..., F, dim]` where `F == len(self.fields)`. Stack
        order matches `self.fields`, so each F slot consistently
        identifies one configured field — downstream pools can rely on
        per-slot learning.

        `self.fuse_norm` is NOT applied here — the downstream pool runs its
        own pre-norm cross-attention, so a second norm before pooling
        would suppress per-field magnitude signal the pool may want.
        """
        contributions: list[torch.Tensor] = []
        for f in self.fields:
            if f.name not in batch:
                raise RuntimeError(f"FieldEmbedder.encode_stacked: field '{f.name}' missing from batch. ")

            h = self._encode_field(f, batch[f.name], batch, source_name)
            contributions.append(h)

        if self.skip_embedder:
            return torch.cat(contributions, dim=-1)

        # stack on a new axis just before the dim axis, giving `(..., F, dim)`
        return torch.stack(contributions, dim=-2)


class EventEmbedder(nn.Module):
    """Event-level scalars, categoricals, and small vectors -> side tokens.

    Always dense. Layout-independent. The composer routes this into the
    `side` channel of the stream rather than concatenating into the main
    sequence, so event context is available to pooled heads without
    participating in varlen packing.

    n_tokens=1 (default): tokens = h.unsqueeze(1) -> shape (B, 1, D).
    The event contributes exactly one side token. n_tokens > 1: h goes
    through self.expand = nn.Linear(D, D * n_tokens), reshaped to
    (B, n_tokens, D). The event is represented by n_tokens distinct
    vectors, each a learned linear combination of h.
    """

    provides_kinematics: bool = False
    is_side_tokens: bool = True

    def __init__(
        self,
        fields: list[FieldSpec],
        dim: int,
        n_tokens: int = 1,
        modality_name: str | None = None,
        per_field_norm: bool = False,
        per_field_weight: bool = False,
        fuse_norm_type: str | None = None,
        field_fuser: FieldFuserConfig | Mapping[str, Any] | None = None,
        skip_embedder: bool = False,
    ) -> None:
        super().__init__()
        if n_tokens < 1:
            raise ValueError("n_tokens must be >= 1!")

        self.field_embed = FieldEmbedder(
            fields,
            dim,
            modality_name=modality_name,
            per_field_norm=per_field_norm,
            per_field_weight=per_field_weight,
            fuse_norm_type=fuse_norm_type,
            field_fuser=field_fuser,
            skip_embedder=skip_embedder,
        )
        self.dim = dim
        self.out_dim = dim
        self.n_tokens = n_tokens
        self.expand = nn.Linear(dim, dim * n_tokens) if n_tokens > 1 else nn.Identity()
        self.emit_kinematics = False  # never - kept for composer symmetry

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        source_name: str | None = None,
        field_pool: nn.Module | None = None,
        modality_name: str | None = None,
    ) -> DenseTokenStream:
        if field_pool is not None:
            if modality_name is None:
                raise ValueError("EventEmbedder: field_pool requires modality_name.")

            stacked = self.field_embed.encode_stacked(batch, source_name=source_name)  # [B, F, D]
            h = field_pool(stacked, modality_name)  # [B, D]
        else:
            h = self.field_embed.encode(batch, source_name=source_name)  # [B, D]

        B = h.shape[0]

        if self.n_tokens == 1:
            tokens = h.unsqueeze(1)
        else:
            tokens = self.expand(h).reshape(B, self.n_tokens, self.dim)

        return DenseTokenStream(
            tokens=tokens,
            valid=torch.ones(B, self.n_tokens, dtype=torch.bool, device=tokens.device),
            modality_ids=torch.zeros(B, self.n_tokens, dtype=torch.long, device=tokens.device),
            kinematics=None,
            has_kin=None,
            known_max_seqlen=self.n_tokens,
        )


class ParticleEmbedder(nn.Module):
    """Embeds a jagged collection.

    Returns a `DenseTokenStream` or `VarlenTokenStream` depending on whether
    `"cu_seqlens"` is present in the input sub-dict.
    """

    provides_kinematics: bool = True
    is_side_tokens: bool = False

    def __init__(
        self,
        fields: list[FieldSpec],
        dim: int,
        emit_kinematics: bool = False,
        zero_pad_tokens: bool = True,
        modality_name: str | None = None,
        per_field_norm: bool = False,
        per_field_weight: bool = False,
        fuse_norm_type: str | None = None,
        field_fuser: FieldFuserConfig | Mapping[str, Any] | None = None,
        skip_embedder: bool = False,
    ) -> None:
        super().__init__()
        self.field_embed = FieldEmbedder(
            fields,
            dim,
            modality_name=modality_name,
            per_field_norm=per_field_norm,
            per_field_weight=per_field_weight,
            fuse_norm_type=fuse_norm_type,
            field_fuser=field_fuser,
            skip_embedder=skip_embedder,
        )
        self.dim = dim
        self.out_dim = dim
        self.emit_kinematics = emit_kinematics
        self.zero_pad_tokens = zero_pad_tokens

    @staticmethod
    def _ptetaphim_to_p4(pt: torch.Tensor, eta: torch.Tensor, phi: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        px = pt * torch.cos(phi)
        py = pt * torch.sin(phi)
        pz = pt * torch.sinh(eta)
        E = torch.sqrt(px * px + py * py + pz * pz + m * m)
        return torch.stack([E, px, py, pz], dim=-1)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        source_name: str | None = None,
        field_pool: nn.Module | None = None,
        modality_name: str | None = None,
    ) -> DenseTokenStream | VarlenTokenStream:
        if "cu_seqlens" in batch:
            return self._forward_varlen(
                batch, source_name=source_name, field_pool=field_pool, modality_name=modality_name
            )

        return self._forward_dense(batch, source_name=source_name, field_pool=field_pool, modality_name=modality_name)

    def _forward_dense(
        self,
        batch: dict[str, torch.Tensor],
        source_name: str | None = None,
        field_pool: nn.Module | None = None,
        modality_name: str | None = None,
    ) -> DenseTokenStream:
        valid = batch["valid"]  # [B, N] bool

        if field_pool is not None:
            if modality_name is None:
                raise ValueError("ParticleEmbedder: field_pool requires modality_name.")
            stacked = self.field_embed.encode_stacked(batch, source_name=source_name)  # [B, N, F, D]

            n_fields = stacked.shape[-2]
            field_mask = valid.unsqueeze(-1).expand(*valid.shape, n_fields)  # [B, N, F]
            tokens = field_pool(stacked, modality_name, field_mask=field_mask)  # [B, N, D]
        else:
            tokens = self.field_embed.encode(batch, source_name=source_name)  # [B, N, D]

        if self.zero_pad_tokens:
            # prevents garbage from uninitialized padded slots propagating through residuals
            tokens = tokens * valid.unsqueeze(-1)

        kin: torch.Tensor | None = None
        if self.emit_kinematics:
            kin = self._ptetaphim_to_p4(batch["pt"], batch["eta"], batch["phi"], batch["mass"])
            kin = kin * valid.unsqueeze(-1)

        B, N = valid.shape
        return DenseTokenStream(
            tokens=tokens,
            valid=valid,
            modality_ids=torch.zeros(B, N, dtype=torch.long, device=tokens.device),
            kinematics=kin,
            has_kin=None,
            known_max_seqlen=N,
        )

    def _forward_varlen(
        self,
        batch: dict[str, torch.Tensor],
        source_name: str | None = None,
        field_pool: nn.Module | None = None,
        modality_name: str | None = None,
    ) -> VarlenTokenStream:
        if field_pool is not None:
            if modality_name is None:
                raise ValueError("ParticleEmbedder: field_pool requires modality_name.")

            stacked = self.field_embed.encode_stacked(batch, source_name=source_name)  # [T, F, D]
            tokens = field_pool(stacked, modality_name)  # [T, D]
        else:
            tokens = self.field_embed.encode(batch, source_name=source_name)  # [T, D]

        kin: torch.Tensor | None = None
        if self.emit_kinematics:
            kin = self._ptetaphim_to_p4(batch["pt"], batch["eta"], batch["phi"], batch["mass"])

        T = tokens.shape[0]
        return VarlenTokenStream(
            tokens=tokens,
            cu_seqlens=batch["cu_seqlens"],
            max_seqlen=batch["max_seqlen"],  # type: ignore[arg-type]
            modality_ids=torch.zeros(T, dtype=torch.long, device=tokens.device),
            kinematics=kin,
            has_kin=None,
        )


@dataclass(frozen=True)
class SourceConditioningConfig:
    """Per-source TokenConditioning options.

    Bundles `n_sources` and `mode` so a backbone constructor only
    accepts a single `source_conditioning` arg instead of two separate
    knobs. `n_sources=0` disables source conditioning (modality-only).

    `source_names` is the (yaml-order) list of unique source names; `source_ids`
    is the parallel id list (multiple names may share an id). Together they let
    the backbone expose a name -> id lookup so inference YAMLs can specify
    just a name and have the wrapper derive the (shared) id.
    """

    n_sources: int = 0
    mode: str | None = "additive"  # "additive" | "film" | None (disabled)
    source_names: tuple[str, ...] = ()
    source_ids: tuple[int, ...] = ()


def _varlen_sample_id(cu_seqlens: torch.Tensor, n_tokens: int) -> torch.Tensor:
    """Map each token in a varlen pack to its sample index.

    `cu_seqlens[i+1] - cu_seqlens[i]` is sample `i`'s token count;
    `repeat_interleave` over `arange(B)` weights gives a length-T mapping.
    """
    B = cu_seqlens.shape[0] - 1
    lens = (cu_seqlens[1:] - cu_seqlens[:-1]).long()
    return torch.repeat_interleave(torch.arange(B, device=cu_seqlens.device, dtype=torch.long), lens)


class TokenConditioning(nn.Module):
    """Adds modality + source embeddings to per-token features.

    Modality embedding identifies each token's role (jet, electron,
    event, CLS, register). Source embedding identifies which dataset
    /era/region each *sample* came from; it broadcasts over the per-event
    token axis at apply time.

    Source-conditioning modes:

    - `"additive"` (default) - adds a learned source vector to every
      token alongside the modality vector. Simple, ViT-style.
    - `"film"` - feature-wise linear modulation: per-source learned
      `gamma`/`beta` rescale and shift the token features
      (`gamma * x + beta`), then the modality vector is added on top.
      `gamma` initializes near 1 and `beta` near 0, so the module
      starts as ~no-op and learns to modulate gradually.
    - `None` - modality-only; source ids are ignored even when
      `n_sources > 0`. Useful for ablations without touching `n_sources`.

    Both run once at backbone entry - analogous to ViT's one-shot pos
    embedding - so the conditioning rides through every self-attention
    layer via the residual path.
    """

    def __init__(
        self,
        dim: int,
        n_modalities: int = 256,
        n_sources: int = 0,
        mode: str | None = "additive",
    ) -> None:
        super().__init__()
        if mode not in ("additive", "film", None):
            raise ValueError(f"TokenConditioning mode must be 'additive', 'film', or None, got {mode!r}.")
        if n_sources > 0 and n_modalities <= 0:
            raise ValueError("TokenConditioning requires n_modalities >= 1 when source conditioning is enabled.")

        self.modality_table = nn.Embedding(n_modalities, dim)
        nn.init.normal_(self.modality_table.weight, std=0.02)

        self.n_sources = int(n_sources)
        self.mode = mode

        if self.n_sources > 0 and mode == "additive":
            self.source_table: nn.Embedding | None = nn.Embedding(self.n_sources, dim)
            nn.init.normal_(self.source_table.weight, std=0.1)
            self.film_gamma: nn.Embedding | None = None
            self.film_beta: nn.Embedding | None = None
        elif self.n_sources > 0 and mode == "film":
            self.source_table = None
            self.film_gamma = nn.Embedding(self.n_sources, dim)
            self.film_beta = nn.Embedding(self.n_sources, dim)
            nn.init.constant_(self.film_gamma.weight, 1.0)
            nn.init.zeros_(self.film_beta.weight)
        else:
            self.source_table = None
            self.film_gamma = None
            self.film_beta = None

    def _apply_dense(
        self, tokens: torch.Tensor, modality_ids: torch.Tensor, source_ids: torch.Tensor | None
    ) -> torch.Tensor:
        # tokens: (B, N, D), modality_ids: (B, N), source_ids: (B,)
        out = tokens
        if (
            source_ids is not None
            and self.mode == "film"
            and self.film_gamma is not None
            and self.film_beta is not None
        ):
            gamma = self.film_gamma(source_ids).unsqueeze(1)  # (B, 1, D)
            beta = self.film_beta(source_ids).unsqueeze(1)
            out = gamma * out + beta

        out = out + self.modality_table(modality_ids)

        if source_ids is not None and self.source_table is not None:
            out = out + self.source_table(source_ids).unsqueeze(1)

        return out

    def _apply_varlen(
        self,
        tokens: torch.Tensor,
        modality_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        source_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        # tokens: (T, D), modality_ids: (T,), source_ids: (B,)
        out = tokens

        if source_ids is not None:
            sid_per_token = source_ids[_varlen_sample_id(cu_seqlens, tokens.shape[0])]  # (T,)
            if self.mode == "film" and self.film_gamma is not None and self.film_beta is not None:
                gamma = self.film_gamma(sid_per_token)  # (T, D)
                beta = self.film_beta(sid_per_token)
                out = gamma * out + beta

        out = out + self.modality_table(modality_ids)

        if source_ids is not None and self.source_table is not None:
            sid_per_token = source_ids[_varlen_sample_id(cu_seqlens, tokens.shape[0])]
            out = out + self.source_table(sid_per_token)

        return out

    def forward(self, stream: DenseTokenStream | VarlenTokenStream) -> DenseTokenStream | VarlenTokenStream:
        source_ids = stream.source_ids

        if isinstance(stream, DenseTokenStream):
            stream.tokens = self._apply_dense(stream.tokens, stream.modality_ids, source_ids)
            if stream.side is not None:
                stream.side.tokens = self._apply_dense(stream.side.tokens, stream.side.modality_ids, source_ids)
        else:
            stream.tokens = self._apply_varlen(stream.tokens, stream.modality_ids, stream.cu_seqlens, source_ids)
            if stream.side is not None:
                # side tokens are always dense (one row of side tokens per sample)
                stream.side.tokens = self._apply_dense(stream.side.tokens, stream.side.modality_ids, source_ids)

        return stream


EMBEDDER_KINDS: dict[str, type[nn.Module]] = {"event": EventEmbedder, "particle": ParticleEmbedder}


def build_embedder(kind: str, fields: list[FieldSpec], dim: int, **kwargs: Any) -> nn.Module:
    """Instantiate an embedder by kind string (`"event"` or `"particle"`)."""
    emb_cls = EMBEDDER_KINDS.get(kind)

    if emb_cls is None:
        raise ValueError(f"Unknown embedder kind: '{kind}'. Expected one of {sorted(EMBEDDER_KINDS)}.")

    return emb_cls(fields=fields, dim=dim, **kwargs)
