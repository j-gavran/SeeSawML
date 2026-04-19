import numpy as np
import torch
from f9columnar.hdf5_dataloader import DefaultSetupFn
from omegaconf import DictConfig, ListConfig

# Legacy signal-dataset helpers. The old ``handle_events_signal_dataset`` and
# ``FullSignalSetupFn`` each rolled their own label-remap / imbalanced-sampling
# / shuffling / padding-mask logic on the removed ``StackedDatasets`` container.
# The new :class:`DefaultSetupFn` handles all of that on the per-column dict
# batch format (and ``valid`` masks are now carried by the dataloader directly
# rather than recomputed by a custom ``_extract_y_aux`` hook).
#
# Kept as aliases so existing trainer / plotting / test imports keep working:
#   * ``handle_events_signal_dataset`` is a module-level callable instance
#     (passed as ``setup_fn=`` to ``get_hdf5_dataloader``).
#   * ``FullSignalSetupFn`` is a class alias so call sites using
#     ``FullSignalSetupFn()`` continue to instantiate a fresh setup fn.
FullSignalSetupFn = DefaultSetupFn
handle_events_signal_dataset = DefaultSetupFn()


def get_classifier_labels(
    config_classes: ListConfig, labels: dict[str, int]
) -> tuple[dict[str, int], dict[int, int], dict[str, int]]:
    """Get classifier labels from the configuration.

    Parameters
    ----------
    config_classes : ListConfig
        Configuration containing class labels.
    labels : dict[str, int]
        HDF5 metadata labels.

    Returns
    -------
    tuple[dict[str, int], dict[int, int], dict[str, int]]
        A tuple containing:
        - class_labels: A dictionary mapping new class names to their new indices.
        - remap_class_labels: A dictionary mapping original label indices to new indices.
        - remap_class_labels_names: A dictionary mapping original class names to their new indices.
    """
    class_labels, remap_class_labels, remap_class_labels_names = {}, {}, {}

    for i, config_key in enumerate(config_classes):
        if isinstance(config_key, str):
            class_labels[config_key] = i
            remap_class_labels[labels[config_key]] = i
            remap_class_labels_names[config_key] = i
        elif isinstance(config_key, DictConfig):
            if len(config_key.keys()) != 1:
                raise ValueError(f"Expected a single key in the class configuration: {config_key}.")

            k = str(list(config_key.keys())[0])
            class_labels[k] = i

            for v in list(config_key.values())[0]:
                remap_class_labels[labels[str(v)]] = i
                remap_class_labels_names[str(v)] = i
        else:
            raise ValueError(f"Unsupported class key type: {type(config_key)}.")

    return class_labels, remap_class_labels, remap_class_labels_names


def multiclass_discriminant(X: np.ndarray, epsilon: float = 1e-12, clip: bool = False) -> list[np.ndarray]:
    ds = []

    for i in range(X.shape[1]):
        numerator = X[:, i]
        denominator = np.sum(X, axis=1) - X[:, i] + epsilon
        ratio = numerator / denominator

        if clip:
            ratio = np.clip(ratio, epsilon, None)
        else:
            ratio = ratio + epsilon

        d = np.log(ratio)
        ds.append(d)

    return ds


def torch_multiclass_discriminant(X: torch.Tensor, epsilon: float = 1e-12, clip: bool = False) -> list[torch.Tensor]:
    ds = []

    for i in range(X.shape[1]):
        numerator = X[:, i]
        denominator = torch.sum(X, dim=1) - X[:, i] + epsilon
        ratio = numerator / denominator

        if clip:
            ratio = torch.clamp(ratio, min=epsilon)
        else:
            ratio = ratio[ratio != 0]

        d = torch.log(ratio)
        ds.append(d)

    return ds


def multiclass_group_discriminant(
    X: np.ndarray, index_groups: list[list[int]], epsilon: float = 1e-12, clip: bool = False
) -> list[np.ndarray]:
    ds: list[np.ndarray] = []

    total_sum = np.sum(X, axis=1)

    for group_indices in index_groups:
        numerator = np.sum(X[:, group_indices], axis=1)
        denominator = total_sum - numerator + epsilon
        ratio = numerator / denominator

        if clip:
            ratio = np.clip(ratio, epsilon, None)
        else:
            ratio = ratio + epsilon

        d = np.log(ratio)
        ds.append(d)

    return ds
