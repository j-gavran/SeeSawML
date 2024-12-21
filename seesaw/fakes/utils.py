import numpy as np
import torch


def get_log_binning(x_min, x_max, nbins):
    return np.logspace(np.log(x_min), np.log(x_max), nbins, base=np.e)


def to_cpu_numpy(*tensors: torch.Tensor) -> list[np.ndarray]:
    cpu_numpy_tensors = []
    for tensor in tensors:
        cpu_numpy_tensors.append(tensor.cpu().numpy())

    return cpu_numpy_tensors


def nn_reweight(model: torch.nn.Module, X: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        f = model(X)
        f = torch.sigmoid(f)
        weights = f / (1.0 - f)

    return weights


def get_num_den_weights(
    model: torch.nn.Module,
    X: torch.Tensor,
    is_data: bool = True,
    mc_label: int = 1,
    data_label: int = 0,
) -> torch.Tensor:

    if mc_label == 1 and data_label == 0:
        if is_data:
            w = 1.0 - nn_reweight(model, X)
        else:
            w = 1.0 / nn_reweight(model, X) - 1.0

    elif mc_label == 0 and data_label == 1:
        if is_data:
            w = 1.0 - 1.0 / nn_reweight(model, X)
        else:
            w = nn_reweight(model, X) - 1.0

    else:
        raise ValueError(f"Invalid labels: mc_label={mc_label}, data_label={data_label}")

    return w


def softabs(x):
    """https://stackoverflow.com/questions/49982438/how-to-restrict-the-output-of-neural-network-to-be-positive-in-python-keras"""
    return torch.where(torch.abs(x) < 1, 0.5 * torch.pow(x, 2.0), torch.abs(x) - 0.5)
