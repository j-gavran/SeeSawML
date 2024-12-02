"""Toy example: ratio training"""

import logging
import os

import matplotlib.pyplot as plt
import mplhep as hep
import torch
from f9columnar.utils.loggers import setup_logger

from seesaw.fakes.toys.make_dataset import get_saved_data_mc

if __name__ == "__main__":
    save_data_dir = "seesaw/fakes/data/toys"

    plots_save_dir = "seesaw/fakes/plots/toys"
    os.makedirs(plots_save_dir, exist_ok=True)

    setup_logger()

    plt.style.use(hep.style.ATLAS)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    logging.info("Loading toy data and MC samples")
    loose_data_X, tight_data_X, loose_mc_X, tight_mc_X = get_saved_data_mc(save_data_dir)

    # TODO
    # 1. Prepare the data with make_dataset.py
    # 2. Train num/den models
    # 3. Implement prepare_ratio_dataloaders in training.py
    # 4. Implement train_ratio_model in training.py
    # 5. Train ratio model
    # 6. Plot the results
    # 7. Do the closure test
