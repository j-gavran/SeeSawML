import logging
from collections.abc import Iterator
from typing import Any

import torch
from pytorch_optimizer import get_supported_optimizers, load_optimizer
from torch.nn.parameter import Parameter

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
        logging.info(f"Using bitsandbytes 8-bit optimizer: {optimizer_name}")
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
        logging.info(f"Using PyTorch optimizer: {optimizer_name}")
        return torch_optimizer
    if lib_optimizer is not None:
        logging.info(f"Using pytorch-optimizer optimizer: {optimizer_name}")
        return lib_optimizer

    raise ValueError(
        f"Optimizer {optimizer_name!r} not found in PyTorch, pytorch-optimizer, or bitsandbytes.\n"
        f"  Supported pytorch-optimizer optimizers: {get_supported_optimizers()}\n"
        f"  Supported bitsandbytes 8-bit optimizers: {sorted(_BNB_OPTIMIZERS)}"
    )


def split_no_decay_param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    """Build two AdamW-style parameter groups: `decay` and `no_decay`.

    No-decay covers:

    * any parameter with `dim() < 2`
    * any parameter owned by an `nn.Embedding` module

    Frozen params (`requires_grad=False`) are excluded from both groups.
    """
    embedding_param_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, torch.nn.Embedding):
            for param in module.parameters(recurse=False):
                embedding_param_ids.add(id(param))

    decay: list[Parameter] = []
    no_decay: list[Parameter] = []

    for _, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() < 2 or id(param) in embedding_param_ids:
            no_decay.append(param)
        else:
            decay.append(param)

    logging.info(f"Optimizer no_decay split: decay={len(decay)} params, no_decay={len(no_decay)} params.")

    groups: list[dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})

    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})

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
