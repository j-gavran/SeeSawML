from __future__ import annotations

import torch
import torch.nn as nn

from seesawml.models.new_embeddings.config import DenseTokenStream, FieldSpec, VarlenTokenStream

_NN_SCALER_TRANSFORMS: set[str] = {"standard", "minmax", "logit", "standard_logit"}


class FieldEmbedder(nn.Module):
    """Per-field encoders summed and layer-normed into [..., dim].

    Shape-agnostic and works on:
        - `[B, N]` (dense jagged)
        - `[T]` (varlen jagged)
        - `[B]` (event scalars)
    """

    def __init__(self, fields: list[FieldSpec], dim: int) -> None:
        super().__init__()
        if not fields:
            raise ValueError("FieldEmbedder requires at least one field!")

        self.fields = list(fields)
        self.dim = dim
        self.encoders = nn.ModuleDict()

        for f in self.fields:
            if f.kind == "continuous":
                in_dim = 2 if f.transform == "periodic" else 1
                self.encoders[f.name] = nn.Sequential(
                    nn.Linear(in_dim, dim),
                    nn.GELU(),
                    nn.Linear(dim, dim),
                )
            elif f.kind == "categorical":
                if f.cardinality is None:
                    raise ValueError(f"{f.name}: categorical requires cardinality")
                # +1 for the reserved missing/unknown slot
                self.encoders[f.name] = nn.Embedding(f.cardinality + 1, dim)
            elif f.kind == "vector":
                if f.dim is None:
                    raise ValueError(f"{f.name}: vector requires dim")
                self.encoders[f.name] = nn.Linear(f.dim, dim)
            else:
                raise ValueError(f"unknown field kind: {f.kind}")

        self.fuse = nn.LayerNorm(dim)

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
    def _apply_transform(self, x: torch.Tensor, f: FieldSpec) -> torch.Tensor:
        # NN-scaler transforms are applied upstream at the Composer level — here we
        # just wrap the pre-scaled value for the continuous encoder (in_dim=1)
        if f.transform == "none" or f.transform in _NN_SCALER_TRANSFORMS:
            return x.unsqueeze(-1)
        if f.transform == "log1p":
            # clamp guards against tiny negatives from fp noise in upstream ops
            return torch.log1p(x.clamp(min=0.0)).unsqueeze(-1)
        if f.transform == "periodic":
            # angles: stack [sin, cos] as the last dim
            return torch.stack([torch.sin(x), torch.cos(x)], dim=-1)

        raise ValueError(f"Unknown transform: {f.transform}!")

    def encode(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Returns summed-and-normed embedding with shape `[..., dim]`.

        Leading shape follows the inputs: `[B, N, dim]` for dense jagged,
        `[T, dim]` for varlen jagged, `[B, dim]` for event scalars.
        """
        acc: torch.Tensor | None = None

        for f in self.fields:
            if f.name not in batch:
                continue

            x = batch[f.name]

            if f.kind == "continuous":
                h = self._apply_transform(x, f)
                h = self.encoders[f.name](h)
            elif f.kind == "categorical":
                # valid indices are [0, cardinality) - out-of-range values (including
                # INVALID_CATEG_TOKEN emitted by NNCategoricalScaler for unseen values)
                # are routed to the reserved "+1" slot at index=cardinality
                if f.cardinality is None:
                    raise RuntimeError(f"{f.name}: categorical requires cardinality!")

                x_long = x.to(torch.long)
                invalid = (x_long < 0) | (x_long >= f.cardinality)
                x_long = x_long.masked_fill(invalid, f.cardinality)
                h = self.encoders[f.name](x_long)
            else:  # vector
                h = self.encoders[f.name](x)

            acc = h if acc is None else acc + h

        if acc is None:
            raise RuntimeError("None of the configured fields were present in the input batch!")

        return self.fuse(acc)


class EventEmbedder(nn.Module):
    """Event-level scalars, categoricals, and small vectors -> side tokens.

    Always dense. Layout-independent. The composer routes this into the
    `side` channel of the stream rather than concatenating into the main
    sequence, so event context is available to pooled heads without
    participating in varlen packing.

    """

    provides_kinematics: bool = False
    is_side_tokens: bool = True

    def __init__(self, fields: list[FieldSpec], dim: int, n_tokens: int = 1):
        super().__init__()
        if n_tokens < 1:
            raise ValueError("n_tokens must be >= 1!")

        self.field_embed = FieldEmbedder(fields, dim)
        self.dim = dim
        self.out_dim = dim
        self.n_tokens = n_tokens
        self.expand = nn.Linear(dim, dim * n_tokens) if n_tokens > 1 else nn.Identity()
        self.emit_kinematics = False  # never - kept for composer symmetry

    def forward(self, batch: dict[str, torch.Tensor]) -> DenseTokenStream:
        h = self.field_embed.encode(batch)  # [B, D]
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
        )


class ParticleEmbedder(nn.Module):
    """Embeds a jagged collection.

    Returns a `DenseTokenStream` or `VarlenTokenStream` depending on whether
    `"cu_seqlens"` is present in the input sub-dict. Layout dispatch is a
    static string-key lookup; `torch.compile` specializes per layout.

    At ONNX export time the wrapper always calls the dense path.
    """

    provides_kinematics: bool = True
    is_side_tokens: bool = False

    def __init__(
        self,
        fields: list[FieldSpec],
        dim: int,
        emit_kinematics: bool = False,
        zero_pad_tokens: bool = True,
    ) -> None:
        super().__init__()
        self.field_embed = FieldEmbedder(fields, dim)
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

    @staticmethod
    def _as_max_seqlen_tensor(value: torch.Tensor | int, device: torch.device) -> torch.Tensor:
        """Return `value` as a 0-d int32 tensor on `device`.

        The dataloader emits `max_seqlen` as a Python `int`; `VarlenTokenStream`
        requires a 0-d int32 tensor.
        """
        if isinstance(value, torch.Tensor):
            return value.to(dtype=torch.int32, device=device)
        return torch.tensor(int(value), dtype=torch.int32, device=device)

    def forward(self, batch: dict[str, torch.Tensor]):
        if "cu_seqlens" in batch:
            return self._forward_varlen(batch)

        return self._forward_dense(batch)

    def _forward_dense(self, batch: dict[str, torch.Tensor]) -> DenseTokenStream:
        valid = batch["valid"]  # [B, N] bool
        tokens = self.field_embed.encode(batch)  # [B, N, D]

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
        )

    def _forward_varlen(self, batch: dict[str, torch.Tensor]) -> VarlenTokenStream:
        tokens = self.field_embed.encode(batch)  # [T, D]

        kin: torch.Tensor | None = None
        if self.emit_kinematics:
            kin = self._ptetaphim_to_p4(batch["pt"], batch["eta"], batch["phi"], batch["mass"])

        T = tokens.shape[0]
        return VarlenTokenStream(
            tokens=tokens,
            cu_seqlens=batch["cu_seqlens"],
            max_seqlen=self._as_max_seqlen_tensor(batch["max_seqlen"], tokens.device),
            modality_ids=torch.zeros(T, dtype=torch.long, device=tokens.device),
            kinematics=kin,
            has_kin=None,
        )
