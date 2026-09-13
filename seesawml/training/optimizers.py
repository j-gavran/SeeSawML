from collections.abc import Callable, Iterator
from typing import Any

import torch
from pytorch_optimizer import get_supported_optimizers, load_optimizer
from torch.nn.parameter import Parameter

from seesawml.utils.logging import logger

_BNB_OPTIMIZERS: dict[str, str] = {
    "Adam8bit": "Adam8bit",
    "AdamW8bit": "AdamW8bit",
}


def _load_bnb_optimizer(optimizer_name: str) -> type[torch.optim.Optimizer] | None:
    bnb_class_name = _BNB_OPTIMIZERS.get(optimizer_name)
    if bnb_class_name is None:
        return None

    # see: https://huggingface.co/docs/bitsandbytes/optimizers
    import bitsandbytes as bnb

    return getattr(bnb.optim, bnb_class_name)


def get_optimizer(optimizer_name: str, prefer_torch: bool = True) -> type[torch.optim.Optimizer]:
    bnb_optimizer = _load_bnb_optimizer(optimizer_name)
    if bnb_optimizer is not None:
        logger.info(f"Using bitsandbytes 8-bit optimizer: {optimizer_name}")
        return bnb_optimizer

    try:
        torch_optimizer = getattr(torch.optim, optimizer_name)
    except AttributeError:
        torch_optimizer = None

    # see: https://github.com/kozistr/pytorch_optimizer
    if optimizer_name.lower() in get_supported_optimizers():
        lib_optimizer = load_optimizer(optimizer_name)
    else:
        lib_optimizer = None

    if prefer_torch and torch_optimizer is not None:
        logger.info(f"Using PyTorch optimizer: {optimizer_name}")
        return torch_optimizer

    if lib_optimizer is not None:
        logger.info(f"Using pytorch-optimizer optimizer: {optimizer_name}")
        return lib_optimizer

    raise ValueError(
        f"Optimizer {optimizer_name!r} not found in PyTorch, pytorch-optimizer, or bitsandbytes.\n"
        f"  Supported pytorch-optimizer optimizers: {get_supported_optimizers()}\n"
        f"  Supported bitsandbytes 8-bit optimizers: {sorted(_BNB_OPTIMIZERS)}"
    )


def split_no_decay_param_groups(
    model: torch.nn.Module,
    weight_decay: float,
    no_decay_1d: bool = True,
    prefix_of: Callable[[str], str] | None = None,
) -> list[dict[str, Any]]:
    """Build the AdamW-style parameter groups: `decay` and `no_decay`, split further by block.

    No-decay covers:

    * any parameter with `dim() < 2`
    * any parameter owned by an `nn.Embedding` module

    `prefix_of` maps a parameter name to its block (the finetune schedule), an
    empty string for the rest. Each block then gets its own pair of groups,
    labelled `prefix` and `name` (`main_encoder.decay`, `rest.no_decay`), the
    name being what the learning-rate monitor logs. Parameters with
    `requires_grad=False` are excluded from every group. A block frozen by
    `training.finetune` keeps its parameters here and trains at learning rate
    zero instead, so neither its update nor its weight decay moves anything.
    """
    embedding_param_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, torch.nn.Embedding):
            for param in module.parameters(recurse=False):
                embedding_param_ids.add(id(param))

    # (block, no_decay) -> params, in first-seen order
    grouped: dict[tuple[str, bool], list[Parameter]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        prefix = prefix_of(name) if prefix_of is not None else ""
        no_decay = no_decay_1d and (param.dim() < 2 or id(param) in embedding_param_ids)
        grouped.setdefault((prefix, no_decay), []).append(param)

    groups: list[dict[str, Any]] = []
    for (prefix, no_decay), params in grouped.items():
        group: dict[str, Any] = {"params": params, "weight_decay": 0.0 if no_decay else weight_decay}
        if prefix_of is not None:
            block = prefix if prefix else "rest"
            group["prefix"] = prefix
            group["name"] = f"{block}.no_decay" if no_decay else f"{block}.decay"

        groups.append(group)

    counts: list[str] = []
    for group in groups:
        label = group.get("name", "no_decay" if group["weight_decay"] == 0.0 else "decay")
        counts.append(f"{label}={len(group['params'])}")

    logger.info(f"Optimizer parameter groups: {', '.join(counts)}.")

    return groups


def select_nn_optimizer(
    optimizer_name: str,
    parameters: Iterator[Parameter] | list[dict[str, Any]],
    optimizer_params: dict[str, Any] | None = None,
) -> torch.optim.Optimizer:
    if optimizer_params is None:
        optimizer_params = {}

    optimizer = get_optimizer(optimizer_name, prefer_torch=True)

    return optimizer(parameters, **optimizer_params)
