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


def combine_sample_mean(
    mu_lst: list[np.ndarray] | list[torch.Tensor],
    n_lst: list[np.ndarray] | list[torch.Tensor],
    is_numpy: bool = True,
    converted: bool = False,
) -> np.ndarray | torch.Tensor:

    if is_numpy:
        if not converted:
            mu_array, n_array = np.array(mu_lst), np.array(n_lst).reshape(-1, 1)
        else:
            mu_array, n_array = mu_lst, n_lst  # type: ignore

        return np.sum(mu_array * n_array, axis=0) / np.sum(n_array)
    else:
        if not converted:
            mu_tensor, n_tensor = torch.stack(mu_lst), torch.Tensor(n_lst).reshape(-1, 1)  # type: ignore

            device = mu_tensor.device
            if device != n_tensor.device:
                n_tensor = n_tensor.to(device)
        else:
            mu_tensor, n_tensor = mu_lst, n_lst  # type: ignore

        return torch.sum(mu_tensor * n_tensor, dim=0) / torch.sum(n_tensor)


def combine_sample_variance(
    var_lst: list[np.ndarray] | list[torch.Tensor],
    mu_lst: list[np.ndarray] | list[torch.Tensor],
    n_lst: list[np.ndarray] | list[torch.Tensor],
    is_numpy: bool = True,
) -> np.ndarray | torch.Tensor:

    if is_numpy:
        var_array, mu_array, n_array = np.array(var_lst), np.array(mu_lst), np.array(n_lst).reshape(-1, 1)
        combined_mean = combine_sample_mean(mu_array, n_array, is_numpy=True, converted=True)  # type: ignore
        mean_of_var = np.sum(var_array * n_array, axis=0) / np.sum(n_array)
        var_of_means = np.sum(n_array * (mu_array - combined_mean) ** 2, axis=0) / np.sum(n_array)
    else:
        var_tensor, mu_tensor, n_tensor = torch.stack(var_lst), torch.stack(mu_lst), torch.Tensor(n_lst).reshape(-1, 1)  # type: ignore

        device = var_tensor.device
        if device != mu_tensor.device:
            mu_tensor = mu_tensor.to(device)

        if device != n_tensor.device:
            n_tensor = n_tensor.to(device)

        combined_mean = combine_sample_mean(mu_tensor, n_tensor, is_numpy=False, converted=True)  # type: ignore
        mean_of_var = torch.sum(var_tensor * n_tensor, dim=0) / torch.sum(n_tensor)
        var_of_means = torch.sum(n_tensor * (mu_tensor - combined_mean) ** 2, dim=0) / torch.sum(n_tensor)

    return mean_of_var + var_of_means
