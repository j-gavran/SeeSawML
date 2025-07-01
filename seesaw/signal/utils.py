import numpy as np

from seesaw.dataset_utils.hdf5_ml_dataloader import MLHdf5Iterator, StackedDatasets, WeightedBatch, WeightedDatasetBatch


def handle_events_signal_dataset(
    stacked_datasets: StackedDatasets, ml_iterator: MLHdf5Iterator
) -> WeightedDatasetBatch | None:
    weighted_datase_batch = WeightedDatasetBatch()

    events_ds = stacked_datasets["events"]
    X = events_ds.X
    w, y, y_aux = events_ds.get_extra("weights"), events_ds.get_extra("label_type"), events_ds.get_extra("sig_type")

    if w is None or y is None or y_aux is None:
        raise RuntimeError("Events signal dataset must contain 'weights', 'label_type', and 'sig_type'.")

    binary_label = ml_iterator.dataset_kwargs.get("binary_label", None)

    if binary_label is not None:
        label_mask = y == binary_label
        y[label_mask], y[~label_mask] = 1, 0
    else:
        raise RuntimeError("Binary label must be specified in dataset_kwargs!")

    X, y, w, y_aux = X.astype(np.float32), y.astype(np.float32), w.astype(np.float32), y_aux.astype(np.float32)

    imbalanced_sampler = ml_iterator.imbalanced_sampler
    if imbalanced_sampler is not None:
        if len(np.unique(y)) == 2:
            X, y = imbalanced_sampler.fit(np.concatenate([X, w[:, None], y_aux[:, None]], axis=1), y)
            X, w, y_aux = X[:, :-2], X[:, -2], X[:, -1]
        else:
            return None

    if ml_iterator.shuffle:
        shuffle_idx = np.random.permutation(len(y))
        X, y = X[shuffle_idx], y[shuffle_idx]
        w, y_aux = w[shuffle_idx], y_aux[shuffle_idx]

    weighted_datase_batch["events"] = WeightedBatch(X, y, w, y_aux)

    return weighted_datase_batch
