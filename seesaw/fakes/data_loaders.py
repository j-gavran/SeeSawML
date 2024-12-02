import logging

import hist
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import torch
from f9ml.data_utils.data_modules import get_splits
from torch.utils.data import DataLoader, Dataset


class WeightsDataset(Dataset):
    """
    Dataset for features, labels, and weights.
    """

    def __init__(self, X, y, w):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.w = torch.tensor(w, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.w[idx]


def validate_histogram(data, weights, name, bins, save_path=None):
    """
    Create and save histograms for validation.

    Args:
        data (np.ndarray): Data points.
        weights (np.ndarray): Corresponding weights.
        name (str): Histogram name.
        bins (array-like): Bin edges.
        save_path (str, optional): Path to save the histogram plot.
    """
    hist_obj = hist.Hist(hist.axis.Variable(bins, name=name), storage=hist.storage.Weight())
    hist_obj.fill(data, weight=weights)

    plt.style.use(hep.style.ATLAS)
    fig, ax = plt.subplots(figsize=(8, 7))
    hep.histplot(hist_obj, ax=ax, histtype="step", label=f"{name}", color="blue")

    ax.set_xlabel(f"{name}")
    ax.set_ylabel("Events")
    ax.legend()

    if save_path:
        fig.savefig(save_path)

    plt.close(fig)
    logging.info(f"Histogram for {name} saved at {save_path}")


def prepare_dataloaders(mc, data, mc_weights, data_weights, config, neg_mc_weights=True, mc_label=1, data_label=0):
    """
    Prepare dataloaders for MC and data.

    Args:
        mc (np.ndarray): MC features.
        data (np.ndarray): Data features.
        mc_weights (np.ndarray): MC weights.
        data_weights (np.ndarray): Data weights.
        config (dict): DataLoader configuration.
        neg_mc_weights (bool): Whether to use negative weights for MC.
        mc_label (int/float): Label for MC.
        data_label (int/float): Label for Data.

    Returns:
        tuple: train_dataloader, val_dataloader, test_dataloader
    """
    X = np.concatenate([mc, data])
    y = np.concatenate([np.full(len(mc), mc_label), np.full(len(data), data_label)])
    w = np.concatenate([-mc_weights if neg_mc_weights else mc_weights, data_weights])

    train_idx, val_idx, test_idx = get_splits(len(X), train_split=0.7, val_split=0.2, shuffle=True)

    train_dataset = WeightsDataset(X[train_idx], y[train_idx], w[train_idx])
    val_dataset = WeightsDataset(X[val_idx], y[val_idx], w[val_idx])
    test_dataset = WeightsDataset(X[test_idx], y[test_idx], w[test_idx])

    train_dataloader = DataLoader(train_dataset, **config)
    val_dataloader = DataLoader(val_dataset, **config)
    test_dataloader = DataLoader(test_dataset, **config)

    logging.info(f"Prepared dataloaders: train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}")

    return train_dataloader, val_dataloader, test_dataloader


def prepare_tight_loose_dataloaders(tight_data, loose_data, tight_weights, loose_weights, config):
    """
    Prepare dataloaders for tight and loose regions.

    Args:
        tight_data (np.ndarray): Features for tight region.
        loose_data (np.ndarray): Features for loose region.
        tight_weights (np.ndarray): Weights for tight region.
        loose_weights (np.ndarray): Weights for loose region.
        config (dict): DataLoader configuration.

    Returns:
        tuple: tight_dataloader, loose_dataloader
    """
    tight_dataset = WeightsDataset(tight_data, np.ones(len(tight_data)), tight_weights)
    loose_dataset = WeightsDataset(loose_data, np.zeros(len(loose_data)), loose_weights)

    tight_dataloader = DataLoader(tight_dataset, **config)
    loose_dataloader = DataLoader(loose_dataset, **config)

    validate_histogram(
        tight_data[:, 0], tight_weights, "Tight region", bins=np.linspace(0, 1, 50), save_path="tight_hist.pdf"
    )
    validate_histogram(
        loose_data[:, 0], loose_weights, "Loose region", bins=np.linspace(0, 1, 50), save_path="loose_hist.pdf"
    )

    logging.info(f"tight/loose dataloaders: tight={len(tight_dataset)}, loose={len(loose_dataset)}")

    return tight_dataloader, loose_dataloader


# for now it is just dummy data, just to check if the logic works
# TODO: replace with actual data
def test_dataloaders_with_dummy_data():
    """
    Test dataloaders with dummy data.
    """
    N_data, N_mc = 1000, 2000
    data = np.random.uniform(0, 1, (N_data, 1))
    mc = np.random.uniform(0, 1, (N_mc, 1))

    data_weights = np.random.uniform(0.1, 1, N_data)
    mc_weights = np.random.uniform(0.1, 1, N_mc)

    tight_data, loose_data = data[:500], data[500:]
    tight_weights, loose_weights = data_weights[:500], data_weights[500:]

    config = {"batch_size": 32, "shuffle": True, "num_workers": 0}

    prepare_dataloaders(mc, data, mc_weights, data_weights, config)
    prepare_tight_loose_dataloaders(tight_data, loose_data, tight_weights, loose_weights, config)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    test_dataloaders_with_dummy_data()
