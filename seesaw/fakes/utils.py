from typing import Any

import lightning as L
import numpy as np
import torch


def get_log_binning(x_min, x_max, nbins):
    return np.logspace(np.log(x_min), np.log(x_max), nbins, base=np.e)


def to_cpu_numpy(*tensors: torch.Tensor) -> list[np.ndarray]:
    cpu_numpy_tensors = []
    for tensor in tensors:
        cpu_numpy_tensors.append(tensor.cpu().numpy())

    return cpu_numpy_tensors


@torch.no_grad()
def bridge_density(model: torch.nn.Module, X: torch.Tensor):
    model_preds = torch.exp(torch.cat(model(X), dim=1))
    density = torch.prod(model_preds, dim=1)

    return density


@torch.no_grad()
def classifier_density(
    model: torch.nn.Module, X: torch.Tensor, reports: dict[str, Any], use_exp: bool = False
) -> torch.Tensor:

    f = model(X, reports)

    if use_exp:
        density = torch.exp(f)
    else:
        f = torch.sigmoid(f)
        density = f / (1.0 - f)

    return density


def nn_reweight(
    model: torch.nn.Module, X: torch.Tensor, reports: dict[str, Any], use_exp: bool = False
) -> torch.Tensor:

    use_waymarks = reports.get("use_waymarks", False)

    if use_waymarks:
        weights = bridge_density(model, X)
    else:
        weights = classifier_density(model, X, reports, use_exp)

    weights = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)

    return weights


def get_num_den_weights(
    model: torch.nn.Module,
    X: torch.Tensor,
    reports: dict[str, Any],
    is_data: bool = True,
    use_exp: bool = False,
) -> torch.Tensor:

    data_label, mc_label = reports["data_label"], reports["mc_label"]

    if mc_label == 1 and data_label == 0:
        if is_data:
            w = 1.0 - nn_reweight(model, X, reports, use_exp)
        else:
            w = 1.0 / nn_reweight(model, X, reports, use_exp) - 1.0

    elif mc_label == 0 and data_label == 1:
        if is_data:
            w = 1.0 - 1.0 / nn_reweight(model, X, reports, use_exp)
        else:
            w = nn_reweight(model, X, reports, use_exp) - 1.0

    else:
        raise ValueError(f"Invalid labels: mc_label={mc_label}, data_label={data_label}")

    return w


def softabs(x):
    """https://stackoverflow.com/questions/49982438/how-to-restrict-the-output-of-neural-network-to-be-positive-in-python-keras"""
    return torch.where(torch.abs(x) < 1, 0.5 * torch.pow(x, 2.0), torch.abs(x) - 0.5)
