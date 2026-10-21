from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
from f9columnar.ml.sources import SourcesConfig
from omegaconf import DictConfig, OmegaConf
from torch import nn

from seesawml.models.attention.config import build_attention_config
from seesawml.models.attention.pooling import PoolingConfig
from seesawml.models.components.moe import MoEConfig
from seesawml.models.components.stream_fuser import StreamFuser, build_model_stream_fuser
from seesawml.models.embeddings.composer import Composer, ComposerAux, build_model_composer
from seesawml.models.embeddings.embedders import SourceConditioningConfig
from seesawml.registry import BACKBONE_REGISTRY, ensure_backbones_registered
from seesawml.utils.logging import logger

if TYPE_CHECKING:
    from seesawml.models.tasks.base import Task


def _uses_varlen(sources_conf: SourcesConfig) -> bool:
    return any(s.collate_config is not None and s.collate_config.layout == "varlen" for s in sources_conf.sources)


def _patch_inductor_divisibility() -> None:
    """Teach inductor that `E * (T + B)` is divisible by `T + B`.

    When side tokens are prepended, the token stream has `T + B` rows (`T` particles
    plus one token per event) and `E` columns (the embedding width). That tensor has
    `E * (T + B)` elements, which inductor writes as `E*T + E*B`. Asked whether that
    is a multiple of `T + B`, it says no, so it cannot lay out one kernel over both
    the flat tensor and its rows, and compiling the backward of the whole model as
    one graph failed with `CantSplit`. This adds the missing algebra step (cancel the
    fraction, the result is exactly `E`). Safe to call more than once.
    """
    import sympy
    from torch._inductor.sizevars import SizeVarAllocator

    original = SizeVarAllocator.statically_known_multiple_of
    if getattr(original, "_seesawml_cancel", False):
        return None

    def statically_known_multiple_of(self: SizeVarAllocator, numerator: Any, denominator: Any) -> bool:
        if original(self, numerator, denominator):
            return True

        if isinstance(denominator, (int, sympy.Integer)):
            return False

        quotient = sympy.cancel(sympy.sympify(numerator) / sympy.sympify(denominator))  # type: ignore[unreachable]
        return quotient.is_integer is True

    statically_known_multiple_of._seesawml_cancel = True  # type: ignore[attr-defined]
    SizeVarAllocator.statically_known_multiple_of = statically_known_multiple_of  # type: ignore[method-assign]
    return None


def build_backbone(
    model_conf: DictConfig,
    sources_conf: SourcesConfig,
    tasks: Task | list[Task],
    dataset_conf: DictConfig,
    composer_aux: ComposerAux | None = None,
) -> tuple[nn.Module, Composer | None, ComposerAux]:
    """Build `(backbone, composer, composer_aux)` from configs - backbone-agnostic.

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

    embedders_cfg = OmegaConf.to_container(model_conf.embedders, resolve=True)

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
        use_varlen=_uses_varlen(sources_conf),
        source_conditioning_config=source_conditioning_config,
        moe_config=moe_cfg,
        pooling_config=PoolingConfig.from_yaml(backbone_cfg.get("pooling", None)),
    )

    if attn_config is not None:
        block_cfg = attn_config.block
        if getattr(backbone, "use_varlen", False):
            logger.info(f"Attention backend: packed varlen path with the {block_cfg.varlen_backend!r} kernel.")
        elif block_cfg.sdp_backend and any(block_cfg.sdp_backend.values()):
            enabled = sorted(k for k, v in block_cfg.sdp_backend.items() if v)
            logger.info(f"Attention backend: dense SDPA with enabled kernels {enabled}.")
        else:
            logger.info("Attention backend: dense manual (einsum) attention, no sdp_backend set.")

    if backbone_cfg.get("compile", False):
        compile_kwargs = cast(
            dict[str, Any], OmegaConf.to_container(backbone_cfg.get("compile_kwargs", {}), resolve=True) or {}
        )
        compile_backbone(backbone, compile_kwargs, int(backbone_cfg.get("recompile_limit", 8)))

    return backbone, composer, composer_aux


def compile_backbone(backbone: nn.Module, compile_kwargs: dict[str, Any], recompile_limit: int) -> None:
    """Compile `backbone` in place with `torch.compile` and the inductor settings that the backbones need.

    The settings are global to the process, so call this in the process that runs the model.
    """
    compile_kwargs = dict(compile_kwargs)

    _patch_inductor_divisibility()
    if getattr(backbone, "use_varlen", False):
        import torch._inductor.config as _inductor_cfg

        # hack to make varlen models compile without triton errors
        _inductor_cfg.triton.coalesce_tiling_analysis = False

        attn_config = getattr(backbone, "attn_config", None)
        varlen_backends = {
            "backbone.attention.varlen_backend": attn_config.block.varlen_backend if attn_config is not None else None
        }

        # the class-attention tail runs its own kernel on the pack
        stream_fuser = getattr(backbone, "stream_fuser", None)
        if stream_fuser is not None and stream_fuser.class_attention is not None:
            varlen_backends["stream_fuser.class_attention.varlen_backend"] = stream_fuser.class_attention.varlen_backend

        for key, varlen_backend in varlen_backends.items():
            if compile_kwargs.get("fullgraph", False) and varlen_backend != "triton":
                logger.warning(
                    f"compile_kwargs.fullgraph=true is incompatible with {key}={varlen_backend!r} "
                    "(only the triton kernel runs inside the compiled graph). Forcing fullgraph=false."
                )
                compile_kwargs["fullgraph"] = False

        if compile_kwargs.get("dynamic") is False:
            logger.warning(
                "compile_kwargs.dynamic=false recompiles on every new packed length on the "
                "varlen path and will exhaust the recompile limit. Forcing dynamic=true."
            )
            compile_kwargs["dynamic"] = True

    if compile_kwargs.get("fullgraph", False):
        # the dense layout counts its particle pairs on the device (`.item()`)
        torch._dynamo.config.capture_scalar_outputs = True
        logger.info("Compiling the backbone with fullgraph=True.")

    torch._dynamo.config.recompile_limit = int(recompile_limit)

    logger.info(f"Compiling backbone with torch.compile (kwargs={compile_kwargs}).")
    backbone.compile(**compile_kwargs)


def load_model_state_dict(
    module: nn.Module,
    checkpoint_path: str,
    device: torch.device | str = "cpu",
    strict: bool = True,
) -> nn.Module:
    """Load a Lightning-style checkpoint `state_dict` into `module`.

    Lightning `.ckpt` files are dicts with `state_dict` and
    `hyper_parameters` keys. We trust the caller to have rebuilt the same
    architecture (via `build_backbone` etc.) from the same configs.
    """
    blob = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = blob.get("state_dict", blob)
    module.load_state_dict(state_dict, strict=strict)
    module.eval()
    return module
