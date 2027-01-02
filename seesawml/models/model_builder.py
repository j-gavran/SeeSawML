from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
from f9columnar.ml.sources import SourcesConfig
from omegaconf import DictConfig, OmegaConf

from seesawml.models.attention.config import build_attention_config
from seesawml.models.attention.pooling import PoolingConfig
from seesawml.models.components.moe import MoEConfig
from seesawml.models.components.stream_fuser import StreamFuser, build_model_stream_fuser
from seesawml.models.embeddings.composer import ComposerAux, build_model_composer
from seesawml.models.embeddings.embedders import SourceConditioningConfig
from seesawml.registry import BACKBONE_REGISTRY, ensure_backbones_registered
from seesawml.utils.logging import logger

if TYPE_CHECKING:
    from seesawml.models.backbone import Backbone
    from seesawml.models.tasks.base import Task

# the values of `compile_kwargs.mode` that record CUDA graphs
_CUDA_GRAPH_MODES = ("reduce-overhead", "max-autotune")


def build_backbone(
    model_conf: DictConfig,
    sources_conf: SourcesConfig,
    tasks: list[Task],
    dataset_conf: DictConfig,
    composer_aux: ComposerAux | None = None,
) -> tuple[Backbone, ComposerAux]:
    """Build `(backbone, composer_aux)` from configs - backbone-agnostic.

    Pass a non-None `composer_aux` to rebuild the composer from a previously
    captured payload (e.g. from a checkpoint), bypassing all per-source disk
    reads. The returned aux is always populated and is what the caller
    should persist into the checkpoint.
    """
    if "embedders" not in model_conf:
        raise ValueError("model_conf.embedders is required for the unified flow!")

    backbone_cfg = model_conf.backbone
    model_name = str(backbone_cfg.model)

    ensure_backbones_registered()
    if model_name not in BACKBONE_REGISTRY:
        raise ValueError(
            f"Unknown backbone {model_name!r}; registered: {sorted(BACKBONE_REGISTRY)}. "
            "Use `register_backbone` to add new ones."
        )

    backbone_cls = BACKBONE_REGISTRY[model_name]

    # a backbone that embeds its own tokens, such as TokenizedParticleTransformer, has none
    embedders_cfg = {} if model_conf.embedders is None else OmegaConf.to_container(model_conf.embedders, resolve=True)

    composer, composer_aux = build_model_composer(
        model_conf, sources_conf, dataset_conf=dataset_conf, composer_aux=composer_aux
    )
    stream_fuser: StreamFuser | None = build_model_stream_fuser(model_conf)

    if backbone_cfg.get("attention", None) is not None:
        attn_config = build_attention_config(backbone_cfg, depth=int(backbone_cfg.get("depth", 3)))
    else:
        attn_config = None

    sc_mode = backbone_cfg.get("source_conditioning_mode", "additive")

    # unique names in yaml order with their parallel source_ids
    _seen_names: set[str] = set()
    source_names: list[str] = []
    name_source_ids: list[int] = []
    for s in sources_conf.sources:
        if s.name in _seen_names:
            continue

        _seen_names.add(s.name)
        source_names.append(s.name)
        name_source_ids.append(int(s.source_id))

    source_conditioning_config = SourceConditioningConfig(
        n_sources=max((s.source_id for s in sources_conf.sources), default=-1) + 1,
        mode=None if sc_mode is None else str(sc_mode),
        source_names=tuple(source_names),
        source_ids=tuple(name_source_ids),
    )

    moe_cfg_raw = backbone_cfg.get("moe", None)
    if moe_cfg_raw is not None and OmegaConf.is_config(moe_cfg_raw):
        moe_cfg_raw = OmegaConf.to_container(moe_cfg_raw, resolve=True)

    moe_cfg = MoEConfig.from_yaml(moe_cfg_raw)

    # per-backbone extras
    if backbone_cls.model_config_cls is None:
        raise ValueError(
            f"Backbone {model_name!r} did not set `model_config_cls` - every "
            "registered backbone must declare its `ModelConfig` subclass!"
        )
    model_config = backbone_cls.model_config_cls.from_yaml(backbone_cfg, embedders_cfg, attn_config)  # type: ignore[arg-type]

    backbone = backbone_cls(
        attn_config=attn_config,
        composer=composer,
        stream_fuser=stream_fuser,
        tasks=tasks,
        model_config=model_config,
        source_conditioning_config=source_conditioning_config,
        moe_config=moe_cfg,
        pooling_config=PoolingConfig.from_yaml(backbone_cfg.get("pooling", None)),
    )

    if backbone_cfg.get("compile", False):
        compile_kwargs = cast(
            dict[str, Any], OmegaConf.to_container(backbone_cfg.get("compile_kwargs", {}), resolve=True) or {}
        )
        compile_backbone(backbone, compile_kwargs, int(backbone_cfg.get("recompile_limit", 8)))

    return backbone, composer_aux


def compile_backbone(backbone: Backbone, compile_kwargs: dict[str, Any], recompile_limit: int) -> None:
    """Compile `backbone` in place with `torch.compile` and the compiler settings that the backbones need.

    The settings are global to the process, so call this in the process that runs the model.
    """
    compile_kwargs = dict(compile_kwargs)

    # a backbone with a composer reads a packed stream, which has a few sizes in a training and any size in the plots
    if backbone.composer is not None:
        # under DDP, dynamo would split the graph at the gradient buckets, and the parts do not compile with the sizes
        # of a packed batch
        torch._dynamo.config.optimize_ddp = False

        # the kernels of the attention layers, which a model without attention has none of
        varlen_backends: dict[str, str] = {}
        if backbone.attn_config is not None:
            varlen_backends["backbone.attention.varlen_backend"] = backbone.attn_config.block.varlen_backend

        # the class-attention tail runs its own kernel on the pack
        stream_fuser = backbone.stream_fuser
        if stream_fuser is not None and stream_fuser.class_attention is not None:
            varlen_backends["stream_fuser.class_attention.varlen_backend"] = stream_fuser.class_attention.varlen_backend

        for key, varlen_backend in varlen_backends.items():
            if compile_kwargs.get("fullgraph", False) and varlen_backend not in ("triton", "math"):
                logger.warning(
                    f"compile_kwargs.fullgraph=true is incompatible with {key}={varlen_backend!r} "
                    "(only the triton and math kernels run inside the compiled graph). Forcing fullgraph=false."
                )
                compile_kwargs["fullgraph"] = False

            if compile_kwargs.get("mode") in _CUDA_GRAPH_MODES and varlen_backend != "triton":
                logger.warning(
                    f"compile_kwargs.mode={compile_kwargs['mode']} needs {key}='triton', not {varlen_backend!r}. Dropped."
                )
                del compile_kwargs["mode"]

        if compile_kwargs.get("dynamic") is False:
            logger.warning(
                "compile_kwargs.dynamic=false compiles the model again for every new batch size, up to the "
                "recompile limit. Forcing dynamic=true."
            )
            compile_kwargs["dynamic"] = True

    if compile_kwargs.get("mode") in _CUDA_GRAPH_MODES:
        # otherwise a float of the model can become an input of the graph on the CPU, which breaks the CUDA graph
        torch._dynamo.config.specialize_float = True

    torch._dynamo.config.recompile_limit = int(recompile_limit)

    logger.info(f"Compiling backbone with torch.compile (kwargs={compile_kwargs}).")
    backbone.compile(**compile_kwargs)
    backbone.set_compile_kwargs(compile_kwargs)
