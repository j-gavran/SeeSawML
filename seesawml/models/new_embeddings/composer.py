from __future__ import annotations

import torch
import torch.nn as nn

from seesawml.models.new_embeddings.config import DenseTokenStream, SideTokens, VarlenTokenStream, is_tracing


class Composer(nn.Module):
    """Joins per-modality embeddings into a single TokenStream.

    - A field is one feature (pT, b-tag, charge)
    - A modality is a collection of fields that together describe one kind
      of object (a jet is pT + eta + phi + energy + b-tag).
    - A token is one instance of a modality (a specific jet in a specific event, or the event's MET bundle).

    - Each modality has its own FieldSpec list — the fields that describe one object of that kind.
    - Each modality has its own embedder (ParticleEmbedder, EventEmbedder, etc.) — which knows how to
      turn those fields into tokens.
    - Each modality gets a unique integer ID stamped onto every token it produces — so the backbone knows
      which tokens came from where.
    - Modalities are concatenated into a single sequence by the composer, then the backbone attends across
      all of them jointly.
    - Modalities are declared by the user's config, not by physics.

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
        nn_scaler: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if not embedders:
            raise ValueError("Composer requires at least one embedder")

        if len(embedders) > 250:
            raise ValueError("too many modalities; reserved ids start at 254")

        self.nn_scaler = nn_scaler

        self.embedders = nn.ModuleDict(embedders)
        self.modality_registry: dict[str, int] = {name: i for i, name in enumerate(embedders)}
        self.dim = dim
        self.expected_max_tokens = dict(expected_max_tokens or {})
        self.needs_kinematics = needs_kinematics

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

    def forward(self, batch: dict[str, dict[str, torch.Tensor]]) -> DenseTokenStream | VarlenTokenStream:
        # apply feature scaling to the raw per-modality dict once, upstream of the embedders
        if self.nn_scaler is not None:
            batch = self.nn_scaler(batch)

        layout = self._detect_layout(batch)

        main: DenseTokenStream | VarlenTokenStream
        if layout == "dense":
            main = self._forward_main_dense(batch)
        else:
            main = self._forward_main_varlen(batch)

        main.side = self._build_side(batch, main.batch_size, main.tokens.device)
        return main

    def _detect_layout(self, batch: dict[str, dict[str, torch.Tensor]]) -> str:
        for name in self.main_names:
            if name in batch:
                return "varlen" if "cu_seqlens" in batch[name] else "dense"

        raise RuntimeError("Composer: no main-stream modalities in batch")

    def _forward_main_dense(self, batch: dict[str, dict[str, torch.Tensor]]) -> DenseTokenStream:
        streams: list[DenseTokenStream] = []

        for name in self.main_names:
            if name not in batch:
                continue

            s: DenseTokenStream = self.embedders[name](batch[name])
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
            raise RuntimeError("Composer: no main-stream modalities matched!")

        return self._concat_dense(streams)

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
        )

    def _forward_main_varlen(self, batch) -> VarlenTokenStream:
        streams = []
        for name in self.main_names:
            if name not in batch:
                continue

            s = self.embedders[name](batch[name])  # VarlenTokenStream
            s = self._project_varlen(s, name)
            s = self._tag_varlen(s, self.modality_registry[name])

            streams.append(s)

        # modality-major concat — no reordering yet
        tokens_cat = torch.cat([s.tokens for s in streams], dim=0)  # (T_total, D)
        mids_cat = torch.cat([s.modality_ids for s in streams], dim=0)
        kin_cat = torch.cat([s.kinematics for s in streams], dim=0) if self.needs_kinematics else None
        hk_cat = torch.cat([s.has_kin for s in streams], dim=0) if self.needs_kinematics else None

        # reorder via the precomputed permutation the dataloader stashed on `metadata`
        meta = batch.get("metadata", None)
        if meta is None:
            raise RuntimeError("Composer varlen path requires `metadata` with combined reorder info!")

        perm = meta.get(
            "combined_perm",
        )
        cu_seqlens = meta.get("combined_cu_seqlens")
        if perm is None or cu_seqlens is None:
            raise RuntimeError("Missing `combined_perm` / `combined_cu_seqlens` in metadata!")

        max_seqlen = self._as_int32_varlen_scaler(
            meta.get("combined_max_seqlen"), cu_seqlens, tokens_out_device=tokens_cat.device
        )

        tokens_out = tokens_cat[perm]
        mids_out = mids_cat[perm]
        kin_out = kin_cat[perm] if kin_cat is not None else None
        hk_out = hk_cat[perm] if hk_cat is not None else None

        return VarlenTokenStream(
            tokens=tokens_out,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            modality_ids=mids_out,
            kinematics=kin_out,
            has_kin=hk_out,
        )

    @staticmethod
    def _as_int32_varlen_scaler(
        value: torch.Tensor | int | None,
        fallback_cu_seqlens: torch.Tensor,
        tokens_out_device: torch.device,
    ) -> torch.Tensor:

        if isinstance(value, torch.Tensor):
            return value.to(dtype=torch.int32, device=tokens_out_device)

        if value is None:
            lengths = fallback_cu_seqlens[1:] - fallback_cu_seqlens[:-1]
            scalar = int(lengths.max().item()) if lengths.numel() > 0 else 0
        else:
            scalar = int(value)

        return torch.tensor(scalar, dtype=torch.int32, device=tokens_out_device)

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

    def _build_side(self, batch: dict[str, dict[str, torch.Tensor]], B: int, device: torch.device) -> SideTokens | None:
        chunks: list[torch.Tensor] = []
        chunk_mids: list[torch.Tensor] = []
        slices: dict[str, tuple[int, int]] = {}
        cursor: int = 0  # Python int constant; kept separate from torch.tensor shapes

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

            s: DenseTokenStream = self.embedders[name](batch[name])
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
