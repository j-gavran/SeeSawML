import numpy as np

from seesaw.dataset_utils.imbalanced_sampler import ImbalancedSampler


def handle_signal_dataset(
    bkg: np.ndarray,
    sig: np.ndarray,
    bkg_label: int,
    sig_label: int,
    mass_idx: int,
    weight_idx: int,
    rescale_column_values: np.ndarray | None = None,
    shuffle: bool = True,
    imbalanced_sampler: ImbalancedSampler | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

    if bkg.dtype != np.float32:
        bkg = bkg.astype(np.float32)

    if sig.dtype != np.float32:
        sig = sig.astype(np.float32)

    X = np.concatenate([bkg, sig], axis=0)
    y_bkg, y_sig = np.full(len(bkg), bkg_label, dtype=np.float32), np.full(len(sig), sig_label, dtype=np.float32)
    y = np.concatenate([y_bkg, y_sig], axis=0)

    if imbalanced_sampler is not None:
        X, y = imbalanced_sampler.fit(X, y)

    # rescale all column values by user defined float values
    if rescale_column_values is not None:
        X = X * rescale_column_values.astype(np.float32)

    w, y_mass = X[:, weight_idx], X[:, mass_idx]
    X = np.delete(X, [mass_idx, weight_idx], axis=1)

    if shuffle:
        shuffle_idx = np.random.permutation(len(y))
        X, y = X[shuffle_idx], y[shuffle_idx]
        w, y_mass = w[shuffle_idx], y_mass[shuffle_idx]

    return X, y, w, y_mass
