import numpy as np
import torch
from f9columnar.hdf5_dataloader import (
    DefaultSetupFn,
    Hdf5Iterator,
    StackedDataset,
    StackedDatasets,
    WeightedBatch,
    WeightedDatasetBatch,
)
from f9columnar.utils.hdf5_dataloader_helpers import remap_labels_lookup
from omegaconf import DictConfig, ListConfig


def handle_events_signal_dataset(
    stacked_datasets: StackedDatasets, ml_iterator: Hdf5Iterator
) -> WeightedDatasetBatch | None:
    weighted_datase_batch = WeightedDatasetBatch()

    events_ds = stacked_datasets["events"]
    if events_ds.is_empty:
        return None

    X = events_ds.X
    y: np.ndarray = events_ds.get_extra("label_type")  # type: ignore[assignment]
    w: np.ndarray = events_ds.get_extra("weights")  # type: ignore[assignment]

    imbalanced_sampler = ml_iterator.imbalanced_sampler
    remap_labels: dict[int, int] | None = ml_iterator.dataset_kwargs.get("remap_labels", None)

    shuffle = ml_iterator.dataset_kwargs.get("shuffle", False)

    if remap_labels is not None:
        max_label = ml_iterator.dataset_kwargs["max_label"]
        y, mask_unmapped = remap_labels_lookup(y, max_label, remap_labels)

        if y.shape[0] == 0:
            return None

        X, w = X[mask_unmapped], w[mask_unmapped]

    X, y, w = X.astype(np.float32), y.astype(np.int64), w.astype(np.float32)

    if imbalanced_sampler is not None:
        if len(np.unique(y)) >= 2:
            X = np.concatenate([X, w[:, None]], axis=1)
            X, y = imbalanced_sampler.fit(X, y)
            X, w = X[:, :-1], X[:, -1]
        else:
            return None

    if shuffle:
        shuffle_idx = np.random.permutation(len(y))
        X, y, w = X[shuffle_idx], y[shuffle_idx], w[shuffle_idx]

    weighted_datase_batch["events"] = WeightedBatch(X, y, w, None)

    return weighted_datase_batch


class FullSignalSetupFn(DefaultSetupFn):
    """Pile-level transform for signal/background datasets with imbalanced sampling and type fields."""

    def _remap_labels(self, y: np.ndarray | None) -> np.ndarray | None:
        y = super()._remap_labels(y)
        if y is not None:
            y = y.astype(np.int64)
        return y

    def _extract_y_aux(self, ds_name: str, ds: StackedDataset) -> np.ndarray | None:
        if ds_name == "events":
            return None

        valid = ds.get_extra("valid")
        if valid is not None:
            return valid.astype(np.bool_)

        # varlen fallback: no valid column in HDF5
        if ds.X.ndim == 2:
            return np.ones(ds.X.shape[0], dtype=np.bool_)  # every row is a real particle

        # padded fallback: a row is valid if not all features equal the pad value
        pad_value = self._selection[ds_name].pad_value
        if pad_value is None:
            raise RuntimeError(f"Pad value must be specified for dataset '{ds_name}' to determine valid entries.")

        return ~np.all(ds.X == pad_value, axis=-1)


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
