from dataclasses import dataclass, field
from typing import Any, Sequence, overload

import torch
from omegaconf import DictConfig
from torch import nn

from seesawml.models.attention.blocks import AttentionBlock
from seesawml.models.embeddings.config import (
    DenseTokenStream,
    SideTokens,
    VarlenTokenStream,
    register_dataclass_pytree,
)
from seesawml.utils.logging import logger
from seesawml.utils.varlen_ops import prepend_stream_per_sample, split_prepended_stream


@dataclass(frozen=True)
class ClassAttentionConfig:
    heads: int = 8
    dim_head: int = 64
    ff_hidden_mult: int = 4
    attn_dropout: float = 0.1
    ff_dropout: float = 0.1
    ff_block_variant: str = "SwiGLU"
    norm_type: str = "RMSNorm"
    qk_norm_type: str | None = None
    talking_heads: bool = False
    drop_path_rate: float = 0.0
    layer_scale_init: float | None = None
    sdp_backend: dict[str, bool] | None = None
    varlen_backend: str = "triton"


@dataclass
class FusionContext:
    """Bookkeeping produced by `StreamFuser.pre_backbone` and consumed by
    `StreamFuser.post_backbone`.

    Carries the information needed to split prepended groups back to their
    original slice positions in `side`. None of this is touched by the
    backbone - the backbone sees only the stream.

    Attributes
    ----------
    prepended_names: list[str]
        Names of side-token groups that `pre_backbone` prepended into
        `stream.tokens`, in concat order. `post_backbone` iterates this
        list (not the configured `pre_backbone_groups`) to split the
        prepended block back out in the exact order it was glued on.
    prepended_sizes: dict[str, int]
        Per-group count of tokens that were prepended (e.g. `{"event": 1,
        "registers": 4}`). Used by `post_backbone` to slice the right
        chunk out of the front of the main stream for each group.
    original_side_slices: dict[str, tuple[int, int]]
        `(start, stop)` positions every side group occupied in
        `stream.side.slices` BEFORE prepending. After the backbone runs,
        the prepended groups are written back to `stream.side` at these
        exact slots so downstream readers (e.g. `_logits_from_cls` on
        CLS) continue to index them by name transparently.
    original_side_modality_ids: torch.Tensor | None
        Snapshot of `stream.side.modality_ids` taken before prepending.
        Preserved so the reconstructed `side` gets back its original
        per-token modality IDs without the fuser having to re-derive
        them. `None` when the input stream had no `side` (e.g. composer
        built with `add_cls=False`, `n_registers=0`, and no side-token
        embedders).
    n_pre: int
        Total number of tokens prepended into `main`
        (`sum(prepended_sizes.values())`). Also the offset by which
        previously-main token indices shift during the backbone - used
        when the caller builds pairwise biases or scatter indices that
        need to skip over the prepended-token block.
    """

    prepended_names: list[str] = field(default_factory=list)
    prepended_sizes: dict[str, int] = field(default_factory=dict)
    original_side_slices: dict[str, tuple[int, int]] = field(default_factory=dict)
    original_side_modality_ids: torch.Tensor | None = None
    n_pre: int = 0


register_dataclass_pytree(FusionContext)


def _drop_groups_from_side(side: SideTokens, drop: set[str]) -> SideTokens | None:
    """Return a new `SideTokens` with the named groups removed."""
    keep_names = [n for n in side.slices.keys() if n not in drop]
    if not keep_names:
        return None

    chunks_tokens, chunks_mids = [], []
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


def _insert_groups_into_side(side: SideTokens | None, ctx: FusionContext, pre_tokens: torch.Tensor) -> SideTokens:
    """Rebuild `side` in its original slice layout by interleaving:
    * prepended groups' tokens from `pre_tokens` (split back per-group),
    * groups that stayed in `side` during the backbone pass (read from
      `side` at its current, possibly-shrunken, slice positions).
    """
    original_slices = ctx.original_side_slices
    original_mids = ctx.original_side_modality_ids
    prepended_names = set(ctx.prepended_names)
    sizes = ctx.prepended_sizes

    # split pre_tokens into per-group chunks in the order they were
    # concatenated in pre_backbone (ctx.prepended_names order)
    pre_chunks: dict[str, torch.Tensor] = {}
    cursor = 0
    for name in ctx.prepended_names:
        n = sizes[name]
        pre_chunks[name] = pre_tokens[:, cursor : cursor + n]
        cursor += n

    # rebuild full side tokens in the original slice order
    chunks: list[torch.Tensor] = []
    chunk_mids: list[torch.Tensor] = []
    new_slices: dict[str, tuple[int, int]] = {}
    cursor = 0
    for name, (orig_start, orig_stop) in original_slices.items():
        n = orig_stop - orig_start
        if name in prepended_names:
            chunks.append(pre_chunks[name])
        else:
            if side is None or name not in side.slices:
                raise RuntimeError(f"Expected group {name} to remain in side during the backbone pass!")

            cur_start, cur_stop = side.slices[name]
            chunks.append(side.tokens[:, cur_start:cur_stop])

        # modality ids are invariant through the backbone
        if original_mids is None:
            raise RuntimeError("pre_backbone must populate original_side_modality_ids before post_backbone runs!")

        chunk_mids.append(original_mids[:, orig_start:orig_stop])
        new_slices[name] = (cursor, cursor + n)
        cursor += n

    return SideTokens(
        tokens=torch.cat(chunks, dim=1),
        modality_ids=torch.cat(chunk_mids, dim=1),
        slices=new_slices,
    )


class StreamFuser(nn.Module):
    """The `StreamFuser` sits between `Composer` and the user's backbone.
    It applies a per-group fusion schedule to `stream.side`: each named group
    (event, cls, registers, ...) can be:

    * prepended into main - on `pre_backbone`, the group's tokens are
    concatenated onto the front of `stream.tokens` so the backbone's
    self-attention sees them at every layer. On `post_backbone`, they are
    split back out and written to `stream.side` at their original slices.
    Use for groups like event-level features that should see and be seen by
    every object token throughout the entire backbone.

    * class-attention on exit - kept in `side` throughout the backbone;
    after the backbone runs, a CaiT-style class-attention layer lets these
    tokens query the main stream. Use for pooled-readout tokens like CLS
    that shouldn't perturb per-token representations until the end.

    * pass-through - stays in `side`, never touched. Use for register
    tokens (backbone scratchpads that don't need to mix with main).

    Works on both layouts: dense streams prepend along the token axis,
    varlen streams insert the side tokens at the start of every packed
    sequence. The class-attention tail runs the same `AttentionBlock`
    weights through the flash-bias varlen kernel when the stream is packed.

    Parameters
    ----------
    dim: int
        Shared token embedding dim; must match the composer and backbone.
    pre_backbone_groups: Sequence[str]
        Side-token groups prepended onto the main stream before the
        backbone runs and split back out afterwards.
    class_attn_groups: Sequence[str] | None
        Side-token groups that stay in `side` and run a CaiT-style
        class-attention block (group-as-query, main-as-kv) after the
        backbone. `None` or an empty sequence disables the tail entirely.
    pass_through_groups: Sequence[str]
        Side-token groups that stay in `side` and never participate in
        fusion. Purely documentary - groups not listed in either of the
        first two are treated as pass-through automatically.
    class_attn_depths: int | dict[str, int]
        How many stacked class-attention blocks to apply to each group in
        `class_attn_groups`. An `int` broadcasts; a `dict[str, int]` must
        cover every group in `class_attn_groups`.
    class_attention: ClassAttentionConfig | None
        Shared AttentionBlock knobs (heads, dim_head, dropout, norm, etc.)
        forwarded to every per-group CaiT tail. Required iff
        `class_attn_groups` is non-empty; must be `None` otherwise.
    """

    def __init__(
        self,
        dim: int,
        pre_backbone_groups: Sequence[str] = ("event",),
        class_attn_groups: Sequence[str] | None = ("cls",),
        pass_through_groups: Sequence[str] = ("registers",),
        class_attn_depths: int | dict[str, int] = 1,
        class_attention: ClassAttentionConfig | None = None,
    ) -> None:
        super().__init__()
        class_attn_groups = list(class_attn_groups) if class_attn_groups else []

        overlap = set(pre_backbone_groups) & set(class_attn_groups)
        if overlap:
            raise ValueError(
                f"groups {sorted(overlap)} appear in both pre_backbone_groups "
                "and class_attn_groups; a group can only participate in one "
                "fusion mode at a time!"
            )

        if class_attention is not None and not class_attn_groups:
            raise ValueError(
                "class_attention config provided but class_attn_groups is empty; "
                "either add groups to class_attn_groups or drop class_attention!"
            )

        self.pre_backbone_groups = list(pre_backbone_groups)
        self.class_attn_groups = class_attn_groups
        self.pass_through_groups = list(pass_through_groups)
        self.dim = dim

        self._setup_class_attention(class_attention, class_attn_depths)

    def _setup_class_attention(
        self,
        class_attention: ClassAttentionConfig | None,
        class_attn_depths: int | dict[str, int],
    ) -> None:
        """Build the per-group CaiT tails. No-op when `class_attn_groups` is empty."""
        self.class_attention = class_attention
        self.class_attn_depths: dict[str, int] = {}
        self.class_attn_blocks: nn.ModuleDict | None = None

        if not self.class_attn_groups:
            return None

        if isinstance(class_attn_depths, int):
            depths = {name: class_attn_depths for name in self.class_attn_groups}
        else:
            missing = set(self.class_attn_groups) - set(class_attn_depths.keys())
            if missing:
                raise ValueError(f"class_attn_depths missing entries for groups: {sorted(missing)}")

            depths = {name: int(class_attn_depths[name]) for name in self.class_attn_groups}

        for name, d in depths.items():
            if d < 1:
                raise ValueError(f"class_attn_depths[{name!r}]={d} must be >= 1")

        self.class_attn_depths = depths

        ca = class_attention if class_attention is not None else ClassAttentionConfig()
        self.class_attention = ca

        mlp_dim_val = self.dim * ca.ff_hidden_mult
        self.class_attn_blocks = nn.ModuleDict()
        for name in self.class_attn_groups:
            common: dict[str, Any] = dict(
                embedding_dim=self.dim,
                heads=ca.heads,
                dim_head=ca.dim_head,
                mlp_dim=mlp_dim_val,
                attn_dropout=ca.attn_dropout,
                ff_dropout=ca.ff_dropout,
                ff_block_variant=ca.ff_block_variant,
                class_attention=True,
                side_group_name=name,
                residual=True,
                pre_norm=True,
                norm_type=ca.norm_type,
                qk_norm_type=ca.qk_norm_type,
                talking_heads=ca.talking_heads,
                drop_path_rate=ca.drop_path_rate,
                layer_scale_init=ca.layer_scale_init,
                sdp_backend=ca.sdp_backend,
                varlen_backend=ca.varlen_backend,
            )
            self.class_attn_blocks[name] = nn.ModuleList([AttentionBlock(**common) for _ in range(depths[name])])

    @overload
    def pre_backbone(self, stream: DenseTokenStream) -> tuple[DenseTokenStream, FusionContext]:
        pass

    @overload
    def pre_backbone(self, stream: VarlenTokenStream) -> tuple[VarlenTokenStream, FusionContext]:
        pass

    def pre_backbone(
        self, stream: DenseTokenStream | VarlenTokenStream
    ) -> tuple[DenseTokenStream | VarlenTokenStream, FusionContext]:
        """Prepend `pre_backbone_groups` from `side` onto `main` and return the
        new stream plus a `FusionContext` that `post_backbone` uses to reverse
        the prepend."""
        if stream.side is None or not self.pre_backbone_groups:
            return stream, FusionContext()

        prepend_names: list[str] = [name for name in stream.side.slices.keys() if name in self.pre_backbone_groups]
        if not prepend_names:
            return stream, FusionContext()

        side_tokens = stream.side.tokens  # (B, n_side, D)
        side_mids = stream.side.modality_ids  # (B, n_side)

        prepend_tokens: list[torch.Tensor] = []
        prepend_mids: list[torch.Tensor] = []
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

        new_side = _drop_groups_from_side(stream.side, drop=set(prepend_names))
        if isinstance(stream, VarlenTokenStream):
            new_stream: DenseTokenStream | VarlenTokenStream = prepend_stream_per_sample(stream, pre_tokens, pre_mids)
        else:
            new_stream = self._prepend(stream, pre_tokens, pre_mids)

        new_stream.side = new_side
        return new_stream, ctx

    def _prepend(
        self,
        stream: DenseTokenStream,
        pre_tokens: torch.Tensor,
        pre_mids: torch.Tensor,
    ) -> DenseTokenStream:
        B, n_pre, _ = pre_tokens.shape
        device = stream.tokens.device
        pre_valid = torch.ones(B, n_pre, dtype=torch.bool, device=device)

        new_valid = torch.cat([pre_valid, stream.valid], dim=1)
        new_tokens = torch.cat([pre_tokens, stream.tokens], dim=1)
        new_mids = torch.cat([pre_mids, stream.modality_ids], dim=1)

        new_kin: torch.Tensor | None = None
        new_has_kin: torch.Tensor | None = None
        if stream.kinematics is not None:
            k_dim = stream.kinematics.shape[-1]
            pre_kin = torch.zeros(B, n_pre, k_dim, device=device, dtype=stream.kinematics.dtype)
            new_kin = torch.cat([pre_kin, stream.kinematics], dim=1)
            pre_has_kin = torch.zeros(B, n_pre, dtype=torch.bool, device=device)
            if stream.has_kin is not None:
                new_has_kin = torch.cat([pre_has_kin, stream.has_kin], dim=1)
            else:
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
            known_max_seqlen=stream.known_max_seqlen + n_pre,
        )

    def post_backbone(
        self, stream: DenseTokenStream | VarlenTokenStream, ctx: FusionContext
    ) -> DenseTokenStream | VarlenTokenStream:
        """Reverse `pre_backbone` (split prepended groups back into side) then
        run class-attention for `class_attn_groups`."""
        if ctx.n_pre > 0:
            if isinstance(stream, VarlenTokenStream):
                pre_tokens, stream = split_prepended_stream(stream, ctx.n_pre)
                stream.side = _insert_groups_into_side(stream.side, ctx, pre_tokens)
            else:
                stream = self._split_prepended(stream, ctx)

        if stream.side is None or self.class_attn_blocks is None:
            return stream

        for name in self.class_attn_groups:
            if name not in stream.side.slices:  # type: ignore[union-attr]
                continue

            for block in self.class_attn_blocks[name]:  # type: ignore[attr-defined]
                stream = block(stream)

        return stream

    def _split_prepended(self, stream: DenseTokenStream, ctx: FusionContext) -> DenseTokenStream:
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
            # inverse of `_prepend`: strip the prepended count back off the bound
            known_max_seqlen=stream.known_max_seqlen - n_pre,
        )


def _build_class_attention_config(cfg: DictConfig | None) -> ClassAttentionConfig:
    if cfg is None:
        return ClassAttentionConfig()

    sdp_backend = cfg.get("sdp_backend", None)
    if sdp_backend is not None:
        sdp_backend = dict(sdp_backend)

    return ClassAttentionConfig(
        heads=cfg.get("heads", 8),
        dim_head=cfg.get("dim_head", 64),
        ff_hidden_mult=cfg.get("ff_hidden_mult", 4),
        attn_dropout=cfg.get("attn_dropout", 0.1),
        ff_dropout=cfg.get("ff_dropout", 0.1),
        ff_block_variant=cfg.get("ff_block_variant", "SwiGLU"),
        norm_type=cfg.get("norm_type", "RMSNorm"),
        qk_norm_type=cfg.get("qk_norm_type", None),
        talking_heads=cfg.get("talking_heads", False),
        drop_path_rate=cfg.get("drop_path_rate", 0.0),
        layer_scale_init=cfg.get("layer_scale_init", None),
        sdp_backend=sdp_backend,
        varlen_backend=str(cfg.get("varlen_backend", "triton")),
    )


def build_model_stream_fuser(model_conf: DictConfig) -> StreamFuser | None:
    """Build a `StreamFuser` from `model_conf.stream_fuser`, if configured."""
    cfg = model_conf.get("stream_fuser", None)
    if cfg is None:
        return None

    kwargs: dict[str, Any] = {"dim": cfg.dim}
    for key in ("pre_backbone_groups", "class_attn_groups", "pass_through_groups"):
        val = cfg.get(key, None)
        if val is not None:
            kwargs[key] = [str(x) for x in val]

    depths = cfg.get("class_attn_depths", None)
    if depths is not None:
        if isinstance(depths, DictConfig):
            depths = {str(k): int(v) for k, v in depths.items()}

        kwargs["class_attn_depths"] = depths

    raw_ca = cfg.get("class_attention", None)
    if raw_ca is not None:
        kwargs["class_attention"] = _build_class_attention_config(raw_ca)

    logger.info(
        "Building StreamFuser ("
        f"pre_backbone={kwargs.get('pre_backbone_groups', [])}, "
        f"class_attn={kwargs.get('class_attn_groups', [])}, "
        f"class_attn_depths={kwargs.get('class_attn_depths', 0)}, "
        f"pass_through={kwargs.get('pass_through_groups', [])})."
    )

    return StreamFuser(**kwargs)
