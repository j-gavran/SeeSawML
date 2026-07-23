import logging
from dataclasses import dataclass
from typing import Sequence

from omegaconf import DictConfig

from seesawml.models.attention.attend import VARLEN_BACKENDS


@dataclass
class AttentionBlockConfig:
    embedding_dim: int
    heads: int
    dim_head: int
    attn_dropout: float = 0.0
    ff_hidden_mult: int = 4
    ff_dropout: float = 0.1
    ff_block_variant: str = "SwiGLU"
    norm_type: str = "RMSNorm"
    qk_norm_type: str | None = "RMSNorm"
    talking_heads: bool = False
    gated: bool = False
    sdp_backend: dict[str, bool] | None = None
    varlen_backend: str = "triton"

    def __post_init__(self):
        if self.varlen_backend not in VARLEN_BACKENDS:
            raise ValueError(f"varlen_backend must be one of {VARLEN_BACKENDS}, got {self.varlen_backend!r}.")

        inner_dim = self.dim_head * self.heads

        if inner_dim == self.embedding_dim:
            logging.info(
                "Attention inner dim equals embedding dim: %d (%d heads x %d dim_head) = %d embedding_dim.",
                inner_dim,
                self.heads,
                self.dim_head,
                self.embedding_dim,
            )
        elif inner_dim > self.embedding_dim:
            logging.info(
                "Attention inner dim > embedding dim: %d (%d heads x %d dim_head) > %d embedding_dim — "
                "wider attention bottleneck, more parameters per layer.",
                inner_dim,
                self.heads,
                self.dim_head,
                self.embedding_dim,
            )
        else:
            logging.info(
                "Attention inner dim < embedding dim: %d (%d heads x %d dim_head) < %d embedding_dim — "
                "narrower attention bottleneck, acts as regularization.",
                inner_dim,
                self.heads,
                self.dim_head,
                self.embedding_dim,
            )

        if not (0.0 <= self.attn_dropout <= 1.0):
            raise ValueError("attn_dropout must be in [0, 1]!")

    @property
    def mlp_dim(self) -> int:
        return int(self.embedding_dim * self.ff_hidden_mult)


@dataclass
class AttentionEncoderConfig:
    block: AttentionBlockConfig
    depth: int
    first_attn_no_residual: bool = False
    first_attn_no_layernorm: bool = False
    drop_path_rate: float = 0.0
    drop_path_rates: Sequence[float] | None = None
    # CaiT-style residual gating
    layer_scale_init: float | None = None
    # activation checkpointing on the encoder block stack
    gradient_checkpointing: bool = False

    def __post_init__(self):
        if self.drop_path_rates is None:
            self.drop_path_rates = [0.0] * self.depth
        else:
            self.drop_path_rates = list(self.drop_path_rates)

        if self.drop_path_rate > 0.0 and all(r == 0.0 for r in self.drop_path_rates):
            # linear schedule: from 0.0 to drop_path_rate across the depth of the encoder
            self.drop_path_rates = [self.drop_path_rate * i / max(self.depth - 1, 1) for i in range(self.depth)]

        if len(self.drop_path_rates) != self.depth:
            raise ValueError(
                f"Length of drop_path_rates ({len(self.drop_path_rates)}) must match depth ({self.depth})."
            )

        if not all(r == 0.0 for r in self.drop_path_rates):
            logging.info(
                "Using drop path regularization with rates: %s per layer",
                ", ".join(f"{r:.4f}" for r in self.drop_path_rates),
            )


def build_attention_config(backbone: DictConfig, depth: int | None = None) -> AttentionEncoderConfig:
    attention = backbone.get("attention", None)
    if attention is None:
        raise ValueError("`backbone.attention` is required!")

    block = AttentionBlockConfig(
        embedding_dim=attention.get("embedding_dim", 64),
        heads=attention.get("heads", 8),
        dim_head=attention.get("dim_head", 8),
        attn_dropout=attention.get("attn_dropout", 0.0),
        ff_hidden_mult=attention.get("ff_hidden_mult", 4),
        ff_dropout=attention.get("ff_dropout", 0.1),
        ff_block_variant=attention.get("ff_block_variant", "SwiGLU"),
        norm_type=attention.get("norm_type", "RMSNorm"),
        qk_norm_type=attention.get("qk_norm_type", "RMSNorm"),
        talking_heads=attention.get("talking_heads", False),
        gated=attention.get("gated", False),
        sdp_backend=attention.get("sdp_backend", None),
        varlen_backend=attention.get("varlen_backend", "triton"),
    )

    encoder = AttentionEncoderConfig(
        block=block,
        depth=depth if depth is not None else attention.get("depth", 4),
        first_attn_no_residual=attention.get("first_attn_no_residual", False),
        first_attn_no_layernorm=attention.get("first_attn_no_layernorm", False),
        drop_path_rate=attention.get("drop_path_rate", 0.0),
        drop_path_rates=attention.get("drop_path_rates", None),
        layer_scale_init=backbone.get("layer_scale_init", attention.get("layer_scale_init", None)),
        gradient_checkpointing=attention.get("gradient_checkpointing", False),
    )

    return encoder
