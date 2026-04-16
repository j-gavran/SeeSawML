from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PostEmbeddingsConfig:
    norm_type: str | None = None
    act: str | None = None
    dropout: float = 0.0


@dataclass(frozen=True)
class PLEConfig:
    n_bins: int
    ple_file_hash_str: str
    learn_bins: bool = False
    uniform_bins: bool = False
    act: str | None = None
    dropout: float = 0.0
    norm_type: str | None = None


@dataclass(frozen=True)
class MixerConfig:
    mode: str = "mlp"
    num_layers: int = 1
    num_heads: int = 4
    feature_expansion: float = 2.0
    channel_expansion: float = 2.0
    norm_type: str = "RMSNorm"
    dropout: float = 0.1
    ff_block_variant: str = "SwiGLU"
    sdp_backend: str | None = None


@dataclass(frozen=True)
class FlatPreprocessorConfig:
    embedding_dim: int
    reduction: str | None = "mean"
    numer_feature_wise_linear: bool = False
    post_embeddings: PostEmbeddingsConfig | None = None
    ple: PLEConfig | None = None
    disable_embeddings: bool = False


@dataclass(frozen=True)
class JaggedPreprocessorConfig:
    embedding_dim: int
    numer_feature_wise_linear: bool = False
    reduction: str = "mean"
    conv1d_embedding: bool = False
    conv1d_norm_type: str = "rmsnorm"
    numer_embedding_norm_type: str | None = None
    categ_embedding_norm_type: str | None = None
    post_embeddings: PostEmbeddingsConfig | None = None
    ple: PLEConfig | None = None
    valid_type_values: dict[str, list[int]] | None = None
    mixer: MixerConfig | None = None


def _build_post_embeddings(post_embeddings_dct: dict[str, Any] | None) -> PostEmbeddingsConfig | None:
    if post_embeddings_dct is None:
        return None
    return PostEmbeddingsConfig(**dict(post_embeddings_dct))


def _build_mixer(mixer_dct: dict[str, Any] | None) -> MixerConfig | None:
    if mixer_dct is None:
        return None
    return MixerConfig(**dict(mixer_dct))


def build_flat_preprocessor_config(
    embedding_dim: int,
    embedding_config_dct: dict[str, Any] | None,
    reduction: str | None = "mean",
    disable_embeddings: bool = False,
) -> FlatPreprocessorConfig:
    """Build a :class:`FlatPreprocessorConfig` from the legacy dict format."""
    cfg = dict(embedding_config_dct) if embedding_config_dct is not None else {}

    return FlatPreprocessorConfig(
        embedding_dim=embedding_dim,
        reduction=reduction,
        numer_feature_wise_linear=cfg.get("numer_feature_wise_linear", False),
        post_embeddings=_build_post_embeddings(cfg.get("post_embeddings_dct", None)),
        ple=cfg.get("ple_config", None),
        disable_embeddings=disable_embeddings,
    )


def build_jagged_preprocessor_config(
    embedding_dim: int,
    embedding_config_dct: dict[str, Any] | None,
    valid_type_values: dict[str, list[int]] | None = None,
) -> JaggedPreprocessorConfig:
    """Build a :class:`JaggedPreprocessorConfig` from the legacy dict format."""
    cfg = dict(embedding_config_dct) if embedding_config_dct is not None else {}

    return JaggedPreprocessorConfig(
        embedding_dim=embedding_dim,
        numer_feature_wise_linear=cfg.get("numer_feature_wise_linear", False),
        reduction=cfg.get("reduction", "mean"),
        conv1d_embedding=cfg.get("conv1d_embedding", False),
        conv1d_norm_type=cfg.get("conv1d_norm_type", "rmsnorm"),
        numer_embedding_norm_type=cfg.get("numer_embedding_norm_type", None),
        categ_embedding_norm_type=cfg.get("categ_embedding_norm_type", None),
        post_embeddings=_build_post_embeddings(cfg.get("post_embeddings_dct", None)),
        ple=cfg.get("ple_config", None),
        valid_type_values=valid_type_values,
        mixer=_build_mixer(cfg.get("mixer", None)),
    )
