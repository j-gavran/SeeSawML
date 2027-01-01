from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import torch
from torch import nn
from torch.nn import functional

from seesawml.models.components.norms import RMSNorm
from seesawml.models.embeddings.categorical import PerSourceCategoricalEmbedding, PerSourceCategoricalOneHot
from seesawml.models.embeddings.config import (
    NN_SCALER_TRANSFORMS,
    PIECEWISE_TRANSFORMS,
    FieldSpec,
    VarlenTokenStream,
)
from seesawml.models.embeddings.fourier import AngleEncodingLayer, FourierEncodingLayer
from seesawml.models.embeddings.piecewise import build_piecewise_encoder
from seesawml.utils.varlen_ops import varlen_seq_index


def _sum_fields(encoded: dict[str, torch.Tensor]) -> torch.Tensor:
    total, *others = encoded.values()
    for field in others:
        total = total + field

    return total


class FieldSum(nn.Module):
    """Sum the fields."""

    def __init__(self, dim: int, field_names: list[str]) -> None:
        super().__init__()

    def forward(self, encoded: dict[str, torch.Tensor]) -> torch.Tensor:
        return _sum_fields(encoded)


class GatedSum(nn.Module):
    """Sum the fields, each times its own gate between 0 and 2.

    The gates read the plain sum, so the weight of a field depends on all the fields of the object. They start at 1,
    the plain sum.
    """

    def __init__(self, dim: int, field_names: list[str]) -> None:
        super().__init__()
        self.field_names = field_names
        self.norm = RMSNorm(dim)
        self.gate = nn.Linear(dim, len(field_names))

    def init_weights(self) -> None:
        nn.init.zeros_(self.gate.weight)

    def forward(self, encoded: dict[str, torch.Tensor]) -> torch.Tensor:
        gates = 2.0 * torch.sigmoid(self.gate(self.norm(_sum_fields(encoded))))  # (..., F)

        weighted: dict[str, torch.Tensor] = {}
        for i, name in enumerate(self.field_names):
            if name in encoded:
                weighted[name] = gates[..., i, None] * encoded[name]

        return _sum_fields(weighted)


class FieldConcat(nn.Module):
    """Put the fields side by side and project them to `dim`. A field that the source lacks is zero."""

    def __init__(self, dim: int, field_names: list[str]) -> None:
        super().__init__()
        self.field_names = field_names
        self.proj = nn.Linear(len(field_names) * dim, dim)

    def forward(self, encoded: dict[str, torch.Tensor]) -> torch.Tensor:
        first, *_ = encoded.values()
        zeros = torch.zeros_like(first)

        fields = [encoded.get(name, zeros) for name in self.field_names]
        return self.proj(torch.cat(fields, dim=-1))


class AutoGate(nn.Module):
    """Sum the fields, each with a gate between 0 and 2 for every group of its dimensions.

    A gate makes one part of a field stronger or weaker. It depends on all the fields of the object.

    For F fields and G = `n_groups`:

    1. Add the fields and norm the sum. This gives a first look at the whole object, `(..., dim)`.
    2. A small net with one hidden layer turns the sum into one number for each gate, `(..., F * G)`.
    3. `2 * sigmoid` turns each number into a gate between 0 and 2, `(..., F, G)`.
    4. Split each field into G groups of `dim / G` dimensions. Multiply each group by its gate.
    5. Add the gated fields. This gives one token for each object, `(..., dim)`.

    The last layer of the net starts at zero, so all the gates start at 1 and the output is the plain sum. The two
    sums skip a field that the source lacks.
    """

    n_groups = 8

    def __init__(self, dim: int, field_names: list[str]) -> None:
        super().__init__()
        if dim % self.n_groups:
            raise ValueError(f"`fuse: auto_gate` needs a width that is a multiple of {self.n_groups}, got {dim}.")

        self.field_names = field_names
        self.group_dim = dim // self.n_groups
        self.norm = RMSNorm(dim)
        self.gate_in = nn.Linear(dim, dim // 4)
        self.gate_out = nn.Linear(dim // 4, len(field_names) * self.n_groups)

    def init_weights(self) -> None:
        nn.init.zeros_(self.gate_out.weight)

    def forward(self, encoded: dict[str, torch.Tensor]) -> torch.Tensor:
        total = self.norm(_sum_fields(encoded))
        hidden = functional.silu(self.gate_in(total))
        gates = 2.0 * torch.sigmoid(self.gate_out(hidden))
        gates = gates.unflatten(-1, (len(self.field_names), self.n_groups))  # (..., F, G)

        weighted: dict[str, torch.Tensor] = {}
        for i, name in enumerate(self.field_names):
            if name in encoded:
                h = encoded[name]
                # without a -1 in the shapes, a traced graph also takes an event without objects
                groups = h.unflatten(-1, (self.n_groups, self.group_dim))  # (..., G, dim / G)
                weighted[name] = (gates[..., i, :, None] * groups).reshape(h.shape)

        return _sum_fields(weighted)


class FieldEmbedder(nn.Module):
    """Encodes each field on its own and combines them into one token `(..., dim)` per object or event.

    A norm after every encoder gives all the fields the same size, so none drowns the others out. `fuse` chooses
    how the fields are combined, and they can differ between the sources.

    With `skip_embedder`, the transformed values are put side by side instead, and one linear layer projects them
    to `dim`. Every source needs all the fields then.

    The leading shape follows the inputs, `(T,)` for objects and `(B,)` for event scalars.
    """

    # the ways to combine the fields, all of them work without the fields that a source lacks
    _FUSES: ClassVar[dict[str, type[nn.Module]]] = {
        "gated_sum": GatedSum,
        "sum": FieldSum,
        "cat": FieldConcat,
        "auto_gate": AutoGate,
    }

    _float_probe: torch.Tensor

    def __init__(
        self,
        fields: list[FieldSpec],
        dim: int,
        modality_name: str | None = None,
        fuse: str = "gated_sum",
        skip_embedder: bool = False,
    ) -> None:
        super().__init__()
        if not fields:
            raise ValueError("FieldEmbedder requires at least one field!")

        if fuse not in self._FUSES:
            raise ValueError(f"`fuse` must be one of {list(self._FUSES)}, got {fuse!r}.")

        self.fields = list(fields)
        self.dim = dim
        self.modality_name = modality_name
        self.skip_embedder = skip_embedder  # skips the to sequence embedder
        self.encoders = nn.ModuleDict()

        _skipped_width = 0  # only used when skip_embedder=True, to track the total width of the skipped encodings

        for f in self.fields:
            if f.kind == "continuous":
                if self.skip_embedder:
                    if f.transform in PIECEWISE_TRANSFORMS or f.encoder == "fourier":
                        raise ValueError(f"{f.name}: a learned encoder cannot be skipped.")

                    _skipped_width += 2 if f.transform == "periodic" else 1
                elif f.transform in PIECEWISE_TRANSFORMS:
                    self.encoders[f.name] = build_piecewise_encoder(f.transform, f.piecewise, dim, f.name)
                elif f.encoder == "fourier":
                    layer = AngleEncodingLayer if f.transform == "periodic" else FourierEncodingLayer
                    self.encoders[f.name] = layer(dim, **(f.fourier or {}))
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
            else:
                raise ValueError(f"unknown field kind: {f.kind}.")

        self.per_field_norm = nn.ModuleDict()
        if self.skip_embedder:
            self.cat_proj: nn.Module = nn.Linear(_skipped_width, dim)
        else:
            for f in self.fields:
                self.per_field_norm[f.name] = RMSNorm(dim)

            self.fuse = self._FUSES[fuse](dim, [f.name for f in self.fields])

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

        for m in self.modules():
            if isinstance(m, (GatedSum, AutoGate)):
                m.init_weights()

        # with a zero bias, the norm after the encoder would leave only the sign of a value
        for encoder in self.encoders.values():
            if isinstance(encoder, nn.Linear):
                nn.init.normal_(encoder.bias, std=0.02)

    @torch.no_grad()
    def _apply_transform(self, x: torch.Tensor, f: FieldSpec, missing: float = 0.0) -> torch.Tensor:
        """Transform the values of a field, `(..., 1)`, or `(..., 2)` for an angle. NaN and infinity become `missing`."""
        nonfinite = ~torch.isfinite(x)

        if f.transform == "none" or f.transform in NN_SCALER_TRANSFORMS:  # the composer has scaled the latter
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

        return out.masked_fill(nonfinite.unsqueeze(-1), missing)

    def _encode_field(self, f: FieldSpec, x: torch.Tensor, source_name: str | None) -> torch.Tensor:
        """Encode and norm a single field, `(..., dim)`. With `skip_embedder`, only transform its values."""
        if f.kind == "continuous":
            if not x.is_floating_point():
                x = x.to(self._float_probe.dtype)

            if f.transform == "quantile_piecewise":
                h = self.encoders[f.name](x, source_name=source_name)
            elif f.transform in PIECEWISE_TRANSFORMS:
                h = self.encoders[f.name](x)
            elif f.encoder == "fourier":
                if f.transform != "periodic":  # an angle goes in as it is, in radians
                    x = self._apply_transform(x, f, missing=torch.nan).squeeze(-1)

                h = self.encoders[f.name](x)
            else:
                h = self._apply_transform(x, f)
                if not self.skip_embedder:
                    h = self.encoders[f.name](h)

        else:  # categorical
            h = self.encoders[f.name](x.to(torch.long), source_name=source_name)

        if self.skip_embedder:
            return h

        return self.per_field_norm[f.name](h)

    def encode(
        self,
        batch: dict[str, torch.Tensor],
        source_name: str | None = None,
    ) -> torch.Tensor:
        """Return the combined token of every object or event, `(..., dim)`.

        `source_name` selects the table of the encoders that have one per
        source, the quantile-piecewise and the categorical ones.
        """
        encoded: dict[str, torch.Tensor] = {}
        for f in self.fields:
            if f.name in batch:  # the sources can have different fields
                encoded[f.name] = self._encode_field(f, batch[f.name], source_name)
            elif self.skip_embedder:
                raise RuntimeError(f"The field {f.name!r} is missing, `skip_embedder: true` needs all of them.")

        if not encoded:
            raise RuntimeError("None of the configured fields were present in the input batch!")

        if self.skip_embedder:
            return self.cat_proj(torch.cat(list(encoded.values()), dim=-1))

        return self.fuse(encoded)


class EventEmbedder(nn.Module):
    """Event-level scalars and categoricals -> side tokens.

    The composer routes this into the `side` channel of the stream rather
    than concatenating into the main sequence, so event context is available
    to pooled heads without participating in varlen packing.

    n_tokens=1 (default): tokens = h.unsqueeze(1) -> shape (B, 1, D).
    The event contributes exactly one side token. n_tokens > 1: h goes
    through self.expand = nn.Linear(D, D * n_tokens), reshaped to
    (B, n_tokens, D). The event is represented by n_tokens distinct
    vectors, each a learned linear combination of h.
    """

    is_side_tokens: bool = True

    def __init__(
        self,
        fields: list[FieldSpec],
        dim: int,
        n_tokens: int = 1,
        modality_name: str | None = None,
        fuse: str = "gated_sum",
        skip_embedder: bool = False,
    ) -> None:
        super().__init__()
        if n_tokens < 1:
            raise ValueError("n_tokens must be >= 1!")

        self.field_embed = FieldEmbedder(
            fields,
            dim,
            modality_name=modality_name,
            fuse=fuse,
            skip_embedder=skip_embedder,
        )
        self.dim = dim
        self.out_dim = dim
        self.n_tokens = n_tokens
        self.expand = nn.Linear(dim, dim * n_tokens) if n_tokens > 1 else nn.Identity()

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        source_name: str | None = None,
    ) -> torch.Tensor:
        """Return the `(B, n_tokens, D)` side tokens of the modality."""
        h = self.field_embed.encode(batch, source_name=source_name)  # [B, D]

        if self.n_tokens == 1:
            return h.unsqueeze(1)

        return self.expand(h).reshape(h.shape[0], self.n_tokens, self.dim)


class ParticleEmbedder(nn.Module):
    """Embeds the packed objects of a jagged collection, one token per object."""

    is_side_tokens: bool = False

    def __init__(
        self,
        fields: list[FieldSpec],
        dim: int,
        modality_name: str | None = None,
        fuse: str = "gated_sum",
        skip_embedder: bool = False,
    ) -> None:
        super().__init__()
        self.field_embed = FieldEmbedder(
            fields,
            dim,
            modality_name=modality_name,
            fuse=fuse,
            skip_embedder=skip_embedder,
        )
        self.dim = dim
        self.out_dim = dim

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        source_name: str | None = None,
    ) -> torch.Tensor:
        """Return the `(T, D)` tokens of the modality."""
        return self.field_embed.encode(batch, source_name=source_name)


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
    mode: str | None = "additive"  # "additive" | None (disabled)
    source_names: tuple[str, ...] = ()
    source_ids: tuple[int, ...] = ()


class TokenConditioning(nn.Module):
    """Adds modality + source embeddings to per-token features.

    Modality embedding identifies each token's role (jet, electron,
    event, CLS, register). Source embedding identifies the dataset, era or
    region of the batch. `source_ids` gives the id of every source name, and
    names with the same id share one embedding.

    Source-conditioning modes:

    - `"additive"` (default) - adds a learned source vector to every
      token alongside the modality vector. Simple, ViT-style.
    - `None` - modality-only; the source is ignored even when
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
        source_ids: Mapping[str, int] | None = None,
    ) -> None:
        super().__init__()
        if mode not in ("additive", None):
            raise ValueError(f"TokenConditioning mode must be 'additive' or None, got {mode!r}.")
        if n_sources > 0 and n_modalities <= 0:
            raise ValueError("TokenConditioning requires n_modalities >= 1 when source conditioning is enabled.")

        self.modality_table = nn.Embedding(n_modalities, dim)
        nn.init.normal_(self.modality_table.weight, std=0.02)

        self.n_sources = int(n_sources)
        self.source_ids: dict[str, int] = dict(source_ids or {})

        if self.n_sources > 0 and mode == "additive":
            self.source_table: nn.Embedding | None = nn.Embedding(self.n_sources, dim)
            nn.init.normal_(self.source_table.weight, std=0.1)
        else:
            self.source_table = None

    def forward(self, stream: VarlenTokenStream, source: str | torch.Tensor | None = None) -> VarlenTokenStream:
        """Add the vectors to the tokens of a stream.

        `source` is the name of the source of all events, or the id of the source of every event, `(B,)`.
        """
        side = stream.side

        stream.tokens = stream.tokens + self.modality_table(stream.modality_ids)
        if side is not None:
            side.tokens = side.tokens + self.modality_table(side.modality_ids)

        if self.source_table is None:
            return stream

        if isinstance(source, torch.Tensor):
            vectors = self.source_table(source)  # (B, D)
            event, _ = varlen_seq_index(stream.cu_seqlens, stream.tokens.shape[0])
            stream.tokens = stream.tokens + vectors[event]
            if side is not None:
                side.tokens = side.tokens + vectors.unsqueeze(1)

            return stream

        if source is None or source not in self.source_ids:
            raise KeyError(f"The model conditions on the sources {sorted(self.source_ids)}, got {source!r}.")

        vector = self.source_table.weight[self.source_ids[source]]  # (D,)
        stream.tokens = stream.tokens + vector
        if side is not None:
            side.tokens = side.tokens + vector

        return stream


EMBEDDER_KINDS: dict[str, type[nn.Module]] = {"event": EventEmbedder, "particle": ParticleEmbedder}


def build_embedder(kind: str, fields: list[FieldSpec], dim: int, **kwargs: Any) -> nn.Module:
    """Instantiate an embedder by kind string (`"event"` or `"particle"`)."""
    emb_cls = EMBEDDER_KINDS.get(kind)

    if emb_cls is None:
        raise ValueError(f"Unknown embedder kind: '{kind}'. Expected one of {sorted(EMBEDDER_KINDS)}.")

    return emb_cls(fields=fields, dim=dim, **kwargs)
