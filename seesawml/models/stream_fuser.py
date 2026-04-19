"""
hepfm.stream_fuser — side-token fusion before and after the backbone.

A `StreamFuser` sits between `Composer` and the user's backbone. It applies a
per-group fusion schedule to `stream.side`: each named group (event, cls,
registers, ...) can be:

* **prepended into main** — on `pre_backbone`, the group's tokens are
  concatenated onto the front of `stream.tokens` so the backbone's
  self-attention sees them at every layer. On `post_backbone`, they are
  split back out and written to `stream.side` at their original slices.
  Use for groups like event-level features that should see and be seen by
  every object token throughout the entire backbone.

* **cross-attended on exit** — kept in `side` throughout the backbone;
  after the backbone runs, a CaiT-style cross-attention layer lets these
  tokens query the main stream. Use for pooled-readout tokens like CLS
  that shouldn't perturb per-token representations until the end.

* **pass-through** — stays in `side`, never touched. Use for register
  tokens (backbone scratchpads that don't need to mix with main).

Usage:

    fuser = StreamFuser(
        dim=256, heads=8, dim_head=32,
        pre_backbone_groups=["event"],
        cross_attn_groups=["cls"],
        pass_through_groups=["registers"],
    )
    fused_stream, ctx = fuser.pre_backbone(stream)
    processed = backbone(fused_stream)
    out = fuser.post_backbone(processed, ctx)

The returned `FusionContext` carries the information `post_backbone` needs
to split prepended groups back to their original positions in `side`.
Using an explicit context object keeps the fuser stateless between calls,
which matters for gradient accumulation, DDP, and any setup where
pre/post_backbone might interleave across different fuser instances.

The fuser preserves the stream's layout end-to-end — dense in, dense out;
varlen in, varlen out. For the varlen prepend path, it uses a per-sample
scatter to interleave side tokens into each sample's packed block,
mirroring the pattern used by `VarlenClassAttention`. Cross-attention
reuses `AttentionBlock(class_attention=True)` /
`VarlenAttentionBlock(class_attention=True)`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch
from torch import Tensor, nn

from seesawml.models.new_embeddings import DenseTokenStream, SideTokens, VarlenTokenStream
from seesawml.models.transformers.attention import AttentionBlock, VarlenAttentionBlock, _AttentionBlockBase

__all__ = ["StreamFuser", "FusionContext"]


# ---------------------------------------------------------------------------
# FusionContext
# ---------------------------------------------------------------------------


@dataclass
class FusionContext:
    """Bookkeeping produced by `StreamFuser.pre_backbone` and consumed by
    `StreamFuser.post_backbone`.

    Carries the information needed to split prepended groups back to their
    original slice positions in `side`. None of this is touched by the
    backbone — the backbone sees only the stream.
    """

    prepended_names: list[str] = field(default_factory=list)
    prepended_sizes: dict[str, int] = field(default_factory=dict)
    original_side_slices: dict[str, tuple[int, int]] = field(default_factory=dict)
    original_side_modality_ids: Tensor | None = None
    n_pre: int = 0


# ---------------------------------------------------------------------------
# StreamFuser
# ---------------------------------------------------------------------------


class StreamFuser(nn.Module):
    """Per-group fusion wrapper sitting between composer and backbone.

    Parameters
    ----------
    dim
        Main-stream hidden dim. Cross-attention layers use this.
    heads, dim_head
        Cross-attention head count and per-head dim.
    pre_backbone_groups
        Side-token groups prepended onto the main stream before the
        backbone runs and split back out afterwards. Default:
        ``("event",)``.
    cross_attn_groups
        Side-token groups that stay in `side` and run a cross-attention
        block (group-as-query, main-as-kv) after the backbone. Default:
        ``("cls",)``.
    pass_through_groups
        Side-token groups that stay in `side` and never participate in
        fusion. Default: ``("registers",)``. Purely documentary — groups
        not listed in either of the first two are treated as pass-through
        automatically.
    mlp_dim, attn_dropout, ff_dropout, ff_block_variant,
    norm_type, qk_norm_type, talking_heads, drop_path_rate,
    sdp_backend
        Forwarded to the internal class-attention block(s). See
        `AttentionBlock` for semantics.

    Notes
    -----
    * A group named in `pre_backbone_groups` must NOT also appear in
      `cross_attn_groups`: a token can't simultaneously live in main and
      queue for post-backbone cross-attention.
    * A separate cross-attention block is instantiated per named group —
      `cls` and a hypothetical `summary` each get their own weights.
    * Two entry points (`pre_backbone`, `post_backbone`) rather than a
      single `forward` because the fuser wraps *around* the backbone
      rather than composing serially with it.
    """

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        pre_backbone_groups: Sequence[str] = ("event",),
        cross_attn_groups: Sequence[str] = ("cls",),
        pass_through_groups: Sequence[str] = ("registers",),
        mlp_dim: int | None = None,
        attn_dropout: float = 0.0,
        ff_dropout: float = 0.0,
        ff_block_variant: str = "SwiGLU",
        norm_type: str = "RMSNorm",
        qk_norm_type: str | None = None,
        talking_heads: bool = False,
        drop_path_rate: float = 0.0,
        sdp_backend: dict[str, bool] | None = None,
    ) -> None:
        super().__init__()

        pre_set = set(pre_backbone_groups)
        cross_set = set(cross_attn_groups)
        overlap = pre_set & cross_set
        if overlap:
            raise ValueError(
                f"groups {sorted(overlap)} appear in both pre_backbone_groups "
                "and cross_attn_groups; a group can only participate in one "
                "fusion mode at a time"
            )

        self.pre_backbone_groups = list(pre_backbone_groups)
        self.cross_attn_groups = list(cross_attn_groups)
        self.pass_through_groups = list(pass_through_groups)
        self.dim = dim

        # One class-attention block per cross-attention group, for each
        # layout. Each group gets its own weights — `cls` and a
        # hypothetical `summary` group shouldn't share parameters just
        # because they share this module.
        mlp_dim_val = mlp_dim if mlp_dim is not None else dim * 4
        self.cross_attn_blocks_dense = nn.ModuleDict()
        self.cross_attn_blocks_varlen = nn.ModuleDict()
        for name in self.cross_attn_groups:
            common = dict(
                embedding_dim=dim,
                heads=heads,
                dim_head=dim_head,
                mlp_dim=mlp_dim_val,
                attn_dropout=attn_dropout,
                ff_dropout=ff_dropout,
                ff_block_variant=ff_block_variant,
                class_attention=True,
                residual=True,
                pre_norm=True,
                norm_type=norm_type,
                qk_norm_type=qk_norm_type,
                talking_heads=talking_heads,
                drop_path_rate=drop_path_rate,
                sdp_backend=sdp_backend,
            )
            self.cross_attn_blocks_dense[name] = AttentionBlock(**common)
            # Varlen doesn't support talking_heads or sdp_backend dispatch.
            self.cross_attn_blocks_varlen[name] = VarlenAttentionBlock(
                **{**common, "talking_heads": False, "sdp_backend": None}
            )

    # -----------------------------------------------------------------------
    # Pre-backbone: prepend "event-always" groups into main
    # -----------------------------------------------------------------------

    def pre_backbone(
        self, stream: DenseTokenStream | VarlenTokenStream
    ) -> tuple[DenseTokenStream | VarlenTokenStream, FusionContext]:
        """Prepend `pre_backbone_groups` from `side` onto `main` and return
        the new stream plus a `FusionContext` that `post_backbone` uses
        to reverse the prepend."""
        if stream.side is None or not self.pre_backbone_groups:
            return stream, FusionContext()

        # Collect groups to prepend, in side-slice order so the split on
        # exit reads back in the same order.
        prepend_names: list[str] = [name for name in stream.side.slices.keys() if name in self.pre_backbone_groups]
        if not prepend_names:
            return stream, FusionContext()

        side_tokens = stream.side.tokens  # (B, n_side, D)
        side_mids = stream.side.modality_ids  # (B, n_side)
        prepend_tokens: list[Tensor] = []
        prepend_mids: list[Tensor] = []
        group_sizes: dict[str, int] = {}
        for name in prepend_names:
            start, stop = stream.side.slices[name]
            prepend_tokens.append(side_tokens[:, start:stop])
            prepend_mids.append(side_mids[:, start:stop])
            group_sizes[name] = stop - start

        pre_tokens = torch.cat(prepend_tokens, dim=1)  # (B, n_pre, D)
        pre_mids = torch.cat(prepend_mids, dim=1)  # (B, n_pre)
        n_pre = pre_tokens.shape[1]

        ctx = FusionContext(
            prepended_names=prepend_names,
            prepended_sizes=group_sizes,
            original_side_slices=dict(stream.side.slices),
            original_side_modality_ids=side_mids,
            n_pre=n_pre,
        )

        # Build the new side with the prepended groups removed
        new_side = _drop_groups_from_side(stream.side, drop=set(prepend_names))

        # Layout-specific prepend into main
        if isinstance(stream, DenseTokenStream):
            new_stream = self._prepend_dense(stream, pre_tokens, pre_mids)
        elif isinstance(stream, VarlenTokenStream):
            new_stream = self._prepend_varlen(stream, pre_tokens, pre_mids)
        else:
            raise TypeError(f"unknown stream type: {type(stream).__name__}")

        new_stream.side = new_side
        return new_stream, ctx

    def _prepend_dense(self, stream: DenseTokenStream, pre_tokens: Tensor, pre_mids: Tensor) -> DenseTokenStream:
        B, n_pre, _ = pre_tokens.shape
        device = stream.tokens.device
        pre_valid = torch.ones(B, n_pre, dtype=torch.bool, device=device)

        new_valid = torch.cat([pre_valid, stream.valid], dim=1)
        new_tokens = torch.cat([pre_tokens, stream.tokens], dim=1)
        new_mids = torch.cat([pre_mids, stream.modality_ids], dim=1)

        # Kinematics: prepended tokens have no physical four-vector.
        new_kin: Tensor | None = None
        new_has_kin: Tensor | None = None
        if stream.kinematics is not None:
            k_dim = stream.kinematics.shape[-1]
            pre_kin = torch.zeros(B, n_pre, k_dim, device=device, dtype=stream.kinematics.dtype)
            new_kin = torch.cat([pre_kin, stream.kinematics], dim=1)
            pre_has_kin = torch.zeros(B, n_pre, dtype=torch.bool, device=device)
            if stream.has_kin is not None:
                new_has_kin = torch.cat([pre_has_kin, stream.has_kin], dim=1)
            else:
                # Main had kinematics but no has_kin mask — treat main as
                # all-has-kin, prepended as all-no-kin.
                N = stream.tokens.shape[1]
                main_has = torch.ones(B, N, dtype=torch.bool, device=device)
                new_has_kin = torch.cat([pre_has_kin, main_has], dim=1)

        return DenseTokenStream(
            tokens=new_tokens,
            valid=new_valid,
            modality_ids=new_mids,
            kinematics=new_kin,
            has_kin=new_has_kin,
            side=stream.side,  # overwritten by caller
        )

    def _prepend_varlen(self, stream: VarlenTokenStream, pre_tokens: Tensor, pre_mids: Tensor) -> VarlenTokenStream:
        """Insert `pre_tokens` (dense `(B, n_pre, D)`) at the front of each
        sample's packed block, updating cu_seqlens and max_seqlen."""
        B, n_pre, D = pre_tokens.shape
        device = stream.tokens.device
        cu_main = stream.cu_seqlens.to(torch.long)
        lens_main = cu_main[1:] - cu_main[:-1]  # (B,)
        lens_full = lens_main + n_pre
        cu_full = torch.zeros(B + 1, dtype=torch.int32, device=device)
        cu_full[1:] = lens_full.cumsum(0).to(torch.int32)

        # T_full is purely a shape op: no .item() needed.
        main_T = stream.tokens.shape[0]
        T_full = main_T + B * n_pre

        new_tokens = torch.empty(T_full, D, device=device, dtype=stream.tokens.dtype)
        new_mids = torch.empty(T_full, dtype=torch.long, device=device)
        new_kin: Tensor | None = None
        new_has_kin: Tensor | None = None
        if stream.kinematics is not None:
            k_dim = stream.kinematics.shape[-1]
            new_kin = torch.empty(T_full, k_dim, device=device, dtype=stream.kinematics.dtype)
            new_has_kin = torch.empty(T_full, dtype=torch.bool, device=device)

        # Destination positions for prepended tokens: each sample b gets
        # rows [cu_full[b], cu_full[b] + n_pre).
        pre_dst_start = cu_full[:-1].to(torch.long)  # (B,)
        pre_offsets = torch.arange(n_pre, device=device).unsqueeze(0)  # (1, n_pre)
        pre_dst = (pre_dst_start.unsqueeze(1) + pre_offsets).reshape(-1)
        new_tokens[pre_dst] = pre_tokens.reshape(-1, D)
        new_mids[pre_dst] = pre_mids.reshape(-1)
        if new_kin is not None:
            new_kin[pre_dst] = 0.0
            new_has_kin[pre_dst] = False

        # Destination positions for main tokens: each sample b's existing
        # rows go to cu_full[b] + n_pre ... cu_full[b+1].
        sample_ids = torch.repeat_interleave(torch.arange(B, device=device), lens_main)
        within_main = torch.arange(main_T, device=device) - cu_main[:-1].repeat_interleave(lens_main)
        main_dst = cu_full[sample_ids].to(torch.long) + n_pre + within_main
        new_tokens[main_dst] = stream.tokens
        new_mids[main_dst] = stream.modality_ids
        if new_kin is not None:
            new_kin[main_dst] = stream.kinematics
            if stream.has_kin is not None:
                new_has_kin[main_dst] = stream.has_kin
            else:
                new_has_kin[main_dst] = True

        # max_seqlen: previous max + n_pre, preserving tensor-vs-int type.
        new_max_seqlen = stream.max_seqlen + n_pre

        return VarlenTokenStream(
            tokens=new_tokens,
            cu_seqlens=cu_full,
            max_seqlen=new_max_seqlen,
            modality_ids=new_mids,
            kinematics=new_kin,
            has_kin=new_has_kin,
            side=stream.side,  # overwritten by caller
        )

    # -----------------------------------------------------------------------
    # Post-backbone: split prepended groups back + cross-attention
    # -----------------------------------------------------------------------

    def post_backbone(
        self,
        stream: DenseTokenStream | VarlenTokenStream,
        ctx: FusionContext,
    ) -> DenseTokenStream | VarlenTokenStream:
        """Reverse `pre_backbone` (split prepended groups back into side)
        then run cross-attention for `cross_attn_groups`."""
        if ctx.n_pre > 0:
            stream = self._split_prepended(stream, ctx)

        if stream.side is None or not self.cross_attn_groups:
            return stream

        if isinstance(stream, DenseTokenStream):
            blocks = self.cross_attn_blocks_dense
        elif isinstance(stream, VarlenTokenStream):
            blocks = self.cross_attn_blocks_varlen
        else:
            raise TypeError(f"unknown stream type: {type(stream).__name__}")

        for name in self.cross_attn_groups:
            if name not in stream.side.slices:
                # Group absent (e.g. composer built with add_cls=False).
                continue
            stream = self._run_cross_attn_block(stream, name, blocks[name])

        return stream

    def _split_prepended(
        self,
        stream: DenseTokenStream | VarlenTokenStream,
        ctx: FusionContext,
    ) -> DenseTokenStream | VarlenTokenStream:
        if isinstance(stream, DenseTokenStream):
            return self._split_prepended_dense(stream, ctx)
        if isinstance(stream, VarlenTokenStream):
            return self._split_prepended_varlen(stream, ctx)
        raise TypeError(f"unknown stream type: {type(stream).__name__}")

    def _split_prepended_dense(self, stream: DenseTokenStream, ctx: FusionContext) -> DenseTokenStream:
        n_pre = ctx.n_pre
        pre_tokens = stream.tokens[:, :n_pre]  # (B, n_pre, D)
        main_tokens = stream.tokens[:, n_pre:]
        main_valid = stream.valid[:, n_pre:]
        main_mids = stream.modality_ids[:, n_pre:]
        main_kin = stream.kinematics[:, n_pre:] if stream.kinematics is not None else None
        main_has_kin = stream.has_kin[:, n_pre:] if stream.has_kin is not None else None

        new_side = _insert_groups_into_side(stream.side, ctx, pre_tokens)

        return DenseTokenStream(
            tokens=main_tokens,
            valid=main_valid,
            modality_ids=main_mids,
            kinematics=main_kin,
            has_kin=main_has_kin,
            side=new_side,
        )

    def _split_prepended_varlen(self, stream: VarlenTokenStream, ctx: FusionContext) -> VarlenTokenStream:
        n_pre = ctx.n_pre
        cu_full = stream.cu_seqlens.to(torch.long)
        B = cu_full.shape[0] - 1
        device = stream.tokens.device

        # Gather prepended rows from each sample's head slot
        pre_starts = cu_full[:-1]
        offsets = torch.arange(n_pre, device=device).unsqueeze(0)  # (1, n_pre)
        pre_idx = (pre_starts.unsqueeze(1) + offsets).reshape(-1)  # (B*n_pre,)
        pre_flat = stream.tokens[pre_idx]  # (B*n_pre, D)
        pre_tokens = pre_flat.reshape(B, n_pre, -1)

        # Keep mask: drop the prepended positions
        mask = torch.ones(stream.tokens.shape[0], dtype=torch.bool, device=device)
        mask[pre_idx] = False
        main_tokens = stream.tokens[mask]
        main_mids = stream.modality_ids[mask]
        main_kin = stream.kinematics[mask] if stream.kinematics is not None else None
        main_has_kin = stream.has_kin[mask] if stream.has_kin is not None else None

        lens_full = cu_full[1:] - cu_full[:-1]
        lens_main = lens_full - n_pre
        new_cu = torch.zeros(B + 1, dtype=torch.int32, device=device)
        new_cu[1:] = lens_main.cumsum(0).to(torch.int32)
        new_max_seqlen = stream.max_seqlen - n_pre

        new_side = _insert_groups_into_side(stream.side, ctx, pre_tokens)

        return VarlenTokenStream(
            tokens=main_tokens,
            cu_seqlens=new_cu,
            max_seqlen=new_max_seqlen,
            modality_ids=main_mids,
            kinematics=main_kin,
            has_kin=main_has_kin,
            side=new_side,
        )

    # -----------------------------------------------------------------------
    # Cross-attention driver
    # -----------------------------------------------------------------------

    def _run_cross_attn_block(
        self,
        stream: DenseTokenStream | VarlenTokenStream,
        name: str,
        block: _AttentionBlockBase,
    ) -> DenseTokenStream | VarlenTokenStream:
        """Run a class-attention block for the named side group.

        The block expects the group to live at `side.slices["cls"]` (its
        internal class-attention code reads under that name). We
        temporarily rename the group's slice to `"cls"` for the duration
        of the call, then restore the original name, so multiple groups
        can share the same class-attention machinery.
        """
        original_side = stream.side

        if name == "cls":
            return block(stream)

        if "cls" in original_side.slices:
            raise RuntimeError(
                f"cross-attending group {name!r} requires temporarily "
                "renaming its slice to 'cls', but a 'cls' slice already "
                "exists. Either rename the existing 'cls' slot or choose a "
                "different cross-attention group."
            )

        renamed_slices = dict(original_side.slices)
        group_slice = renamed_slices.pop(name)
        renamed_slices["cls"] = group_slice
        stream.side = SideTokens(
            tokens=original_side.tokens,
            modality_ids=original_side.modality_ids,
            slices=renamed_slices,
        )

        processed = block(stream)

        # Restore original naming
        restored = dict(processed.side.slices)
        group_slice_out = restored.pop("cls")
        restored[name] = group_slice_out
        processed.side = SideTokens(
            tokens=processed.side.tokens,
            modality_ids=processed.side.modality_ids,
            slices=restored,
        )
        return processed


# ---------------------------------------------------------------------------
# Side-channel manipulation helpers
# ---------------------------------------------------------------------------


def _drop_groups_from_side(side: SideTokens, drop: set[str]) -> SideTokens | None:
    """Return a new `SideTokens` with the named groups removed. Remaining
    groups keep their relative order; slice bounds are re-computed to be
    contiguous from 0. Returns None if all groups are dropped.
    """
    keep_names = [n for n in side.slices.keys() if n not in drop]
    if not keep_names:
        return None

    chunks_tokens = []
    chunks_mids = []
    new_slices: dict[str, tuple[int, int]] = {}
    cursor = 0
    for name in keep_names:
        start, stop = side.slices[name]
        n = stop - start
        chunks_tokens.append(side.tokens[:, start:stop])
        chunks_mids.append(side.modality_ids[:, start:stop])
        new_slices[name] = (cursor, cursor + n)
        cursor += n

    return SideTokens(
        tokens=torch.cat(chunks_tokens, dim=1),
        modality_ids=torch.cat(chunks_mids, dim=1),
        slices=new_slices,
    )


def _insert_groups_into_side(
    side: SideTokens | None,
    ctx: FusionContext,
    pre_tokens: Tensor,
) -> SideTokens:
    """Rebuild `side` in its original slice layout by interleaving:
    * prepended groups' tokens from `pre_tokens` (split back per-group),
    * groups that stayed in `side` during the backbone pass (read from
      `side` at its current, possibly-shrunken, slice positions).
    """
    original_slices = ctx.original_side_slices
    original_mids = ctx.original_side_modality_ids
    prepended_names = set(ctx.prepended_names)
    sizes = ctx.prepended_sizes

    # Split pre_tokens into per-group chunks in the order they were
    # concatenated in pre_backbone (ctx.prepended_names order).
    pre_chunks: dict[str, Tensor] = {}
    cursor = 0
    for name in ctx.prepended_names:
        n = sizes[name]
        pre_chunks[name] = pre_tokens[:, cursor : cursor + n]
        cursor += n

    # Rebuild full side tokens in the original slice order.
    chunks: list[Tensor] = []
    chunk_mids: list[Tensor] = []
    new_slices: dict[str, tuple[int, int]] = {}
    cursor = 0
    for name, (orig_start, orig_stop) in original_slices.items():
        n = orig_stop - orig_start
        if name in prepended_names:
            chunks.append(pre_chunks[name])
        else:
            if side is None or name not in side.slices:
                raise RuntimeError(
                    f"expected group {name!r} to remain in side during the "
                    "backbone pass, but it is missing from the current side"
                )
            cur_start, cur_stop = side.slices[name]
            chunks.append(side.tokens[:, cur_start:cur_stop])

        # Modality ids are invariant through the backbone.
        assert original_mids is not None
        chunk_mids.append(original_mids[:, orig_start:orig_stop])
        new_slices[name] = (cursor, cursor + n)
        cursor += n

    return SideTokens(
        tokens=torch.cat(chunks, dim=1),
        modality_ids=torch.cat(chunk_mids, dim=1),
        slices=new_slices,
    )
