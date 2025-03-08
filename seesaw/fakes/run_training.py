import glob
import logging
import os
import re
import time

import numpy as np
from f9columnar.utils.loggers import setup_logger
from hydra import compose, initialize
from omegaconf import DictConfig, open_dict

from seesaw.fakes.models.fakes_trainer import fake_trainer
from seesaw.fakes.utils import reset_loggers


def get_hydra_config(overrides: list[str] | None = None) -> DictConfig:
    with initialize(config_path="config/ml_config", version_base=None):
        config = compose(config_name="training_config", overrides=overrides)

    return config


def configure_training(config: DictConfig, experiment_name: str, run_folder: str) -> tuple[DictConfig, str]:
    pt_cut = config.dataset_config.dataset_kwargs.get("pt_cut", None)
    if pt_cut:
        pt_str = f"pt_{pt_cut['min']}_{pt_cut['max']}"
    else:
        pt_str = None

    base_dir = f"{run_folder}/{experiment_name}"

    with open_dict(config):
        config.experiment_config.experiment_name = experiment_name
        config.experiment_config.tracker_path = f"{base_dir}/metrics/"
        config.model_config.training_config.model_save_path = f"{base_dir}/checkpoints/"

        if pt_str:
            config.experiment_config.run_name = f"+{pt_str}"

    return config, base_dir


def get_val_loss(checkpoint_path: str) -> float | None:
    match = re.search(r"val_loss=(\d+\.\d+)", checkpoint_path)

    if match:
        val_loss = float(match.group(1))
    else:
        val_loss = np.inf

    return val_loss


def configure_ratio_model(config: DictConfig, base_dir: str) -> DictConfig:
    checkpoint_dir = f"{base_dir}/checkpoints"

    num_checkpoints = glob.glob(f"{checkpoint_dir}/numModel*.ckpt")
    den_checkpoints = glob.glob(f"{checkpoint_dir}/denModel*.ckpt")

    num_losses = np.array([get_val_loss(c) for c in num_checkpoints])
    den_losses = np.array([get_val_loss(c) for c in den_checkpoints])

    if np.all(np.isinf(num_losses)) or np.all(np.isinf(den_losses)):
        logging.warning("Validation losses not available. Using first checkpoint.")
        num_idx, den_idx = 0, 0
    else:
        num_idx, den_idx = int(np.argmin(num_losses)), int(np.argmin(den_losses))

    num_checkpoint, den_checkpoint = num_checkpoints[num_idx], den_checkpoints[den_idx]

    with open_dict(config):
        config.model_config.num_config.training_config.model_save_path = f"{base_dir}/checkpoints/"
        config.model_config.den_config.training_config.model_save_path = f"{base_dir}/checkpoints/"

        config.model_config.num_config.load_checkpoint = os.path.basename(num_checkpoint)
        config.model_config.den_config.load_checkpoint = os.path.basename(den_checkpoint)

    return config


def run_training(run_folder: str) -> None:
    experiment_name = time.asctime(time.localtime()).replace("  ", "_").replace(" ", "_").replace(":", "_")

    model_names = ["num", "den", "ratio"]
    for model_name in model_names:
        config = get_hydra_config(overrides=[f"model_config={model_name}"])
        config, base_dir = configure_training(config, experiment_name, run_folder)

        if model_name == "ratio":
            config = configure_ratio_model(config, base_dir)

        fake_trainer(config)


if __name__ == "__main__":
    reset_loggers()
    setup_logger()

    run_folder = "results"
    os.makedirs(run_folder, exist_ok=True)

    run_training(run_folder)
