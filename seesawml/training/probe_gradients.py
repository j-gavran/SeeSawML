from collections.abc import Iterable

import torch
from torch import nn

from seesawml.models.tasks.base import Task
from seesawml.utils.logging import logger


def find_probe_params(model: nn.Module, tasks: list[Task]) -> dict[int, str]:
    """Find the head parameters of every task with `detach_features`.

    Parameters
    ----------
    model : nn.Module
        The backbone, with the head of each task in `model.heads`.
    tasks : list[Task]
        The tasks of the model.

    Returns
    -------
    dict[int, str]
        The task name of every probe head parameter, by `id(parameter)`. Empty without a probe head.
    """
    heads = getattr(model, "heads", {})
    probe_param_ids: dict[int, str] = {}
    for task in tasks:
        if not getattr(task, "detach_features", False) or task.name not in heads:
            continue

        for p in heads[task.name].parameters():
            probe_param_ids[id(p)] = task.name

        if task.embedding_residual and not task.detach_embedding_residual:
            logger.warning(f"Task {task.name!r} sets `detach_features` with `detach_embedding_residual: false`.")

    return probe_param_ids


def split_probe_params(
    parameters: Iterable[nn.Parameter], probe_param_ids: dict[int, str]
) -> tuple[list[nn.Parameter], dict[str, list[nn.Parameter]]]:
    """Split the parameters that carry a gradient into the main group and one group per probe head.

    Parameters
    ----------
    parameters : Iterable[nn.Parameter]
        The parameters of the module. Those without a gradient are left out.
    probe_param_ids : dict[int, str]
        The probe head parameters, from `find_probe_params`.

    Returns
    -------
    tuple[list[nn.Parameter], dict[str, list[nn.Parameter]]]
        The main parameters, and the parameters of each probe head by its task name.
    """
    main_params: list[nn.Parameter] = []
    probe_params: dict[str, list[nn.Parameter]] = {}
    for p in parameters:
        if p.grad is None:
            continue

        probe_name = probe_param_ids.get(id(p))
        if probe_name is None:
            main_params.append(p)
        else:
            probe_params.setdefault(probe_name, []).append(p)

    return main_params, probe_params


def _group_norm(params: list[nn.Parameter], device: torch.device) -> torch.Tensor:
    """Return the L2 norm of the gradients of a group of parameters.

    Parameters
    ----------
    params : list[nn.Parameter]
        The parameters of the group.
    device : torch.device
        Device of the returned scalar.

    Returns
    -------
    torch.Tensor
        The norm over all the gradients of the group, a scalar. Zero for an empty group.
    """
    total = torch.zeros((), device=device)
    for p in params:
        grad = p.grad
        if grad is None:  # `split_probe_params` already dropped these
            continue

        total = total + torch.linalg.vector_norm(grad.detach(), 2) ** 2

    return total.sqrt()


def grad_norms(
    parameters: Iterable[nn.Parameter], probe_param_ids: dict[int, str], device: torch.device
) -> dict[str, torch.Tensor]:
    """Return the gradient norm of the main parameters and of each probe head.

    Parameters
    ----------
    parameters : Iterable[nn.Parameter]
        The parameters of the module.
    probe_param_ids : dict[int, str]
        The probe head parameters, from `find_probe_params`.
    device : torch.device
        Device of the returned scalars.

    Returns
    -------
    dict[str, torch.Tensor]
        The norm of the main parameters as `grad_norm`, and of each probe head as `grad_norm_probe_<task>`.
    """
    main_params, probe_params = split_probe_params(parameters, probe_param_ids)

    # one key per probe head: a shared key would hide which head is spiking
    norms = {"grad_norm": _group_norm(main_params, device)}
    for probe_name, params in probe_params.items():
        norms[f"grad_norm_probe_{probe_name}"] = _group_norm(params, device)

    return norms


def clip_grad_norms(parameters: Iterable[nn.Parameter], probe_param_ids: dict[int, str], max_norm: float) -> None:
    """Clip the gradient norm of the main parameters and of each probe head, every group on its own.

    Parameters
    ----------
    parameters : Iterable[nn.Parameter]
        The parameters of the module.
    probe_param_ids : dict[int, str]
        The probe head parameters, from `find_probe_params`.
    max_norm : float
        The largest gradient norm that a group keeps.
    """
    main_params, probe_params = split_probe_params(parameters, probe_param_ids)

    if main_params:
        torch.nn.utils.clip_grad_norm_(main_params, max_norm)

    # per head, not one pooled probe group: two probes in one group would rescale
    # each other exactly the way the split keeps them from rescaling the backbone
    for params in probe_params.values():
        torch.nn.utils.clip_grad_norm_(params, max_norm)
