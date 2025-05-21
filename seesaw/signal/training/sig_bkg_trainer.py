import copy
import logging
import os

import hydra
import lightning as L
from lightning.pytorch import seed_everything
from omegaconf import DictConfig, open_dict

from seesaw.dataset_utils.data_module import SeesawHdf5DataModule, SeesawHdf5MemoryDataModule
from seesaw.models.tracker import Tracker
from seesaw.signal.dataset.hdf5_dataloader import SignalSeesawHdf5Dataset, SignalSeesawHdf5IterableDataset
from seesaw.signal.models.sig_bkg_classifiers import SigBkgNNClassifier
from seesaw.signal.training.trackers import SigBkgClassifierTracker
from seesaw.utils.helpers import setup_analysis_dirs
from seesaw.utils.loggers import log_hydra_config, setup_logger
from seesaw.utils.trainer_utils import get_callbacks, get_logger, get_trainer, set_run_name


def get_signal_data_module(
    dataset_conf: DictConfig, model_conf: DictConfig, dataset_name: str, model_name: str
) -> L.LightningDataModule:
    feature_scaling_config = dataset_conf.get("feature_scaling", None)

    if feature_scaling_config is not None:
        feature_scaling_kwargs = {
            "scaler_type": feature_scaling_config.scaler_config.scaler_type,
            "scaler_path": feature_scaling_config.scaler_config.save_path,
        }
    else:
        logging.warning("Feature scaling is disabled!")
        feature_scaling_kwargs = {}

    dataset_kwargs = dict(dataset_conf["dataset_kwargs"]) | feature_scaling_kwargs

    dm_name = f"{dataset_name}{model_name[0].upper() + model_name[1:]}DataModule"

    model_conf = copy.deepcopy(model_conf)
    with open_dict(model_conf):
        batch_size = model_conf.dataloader_config.pop("batch_size")

    if dataset_conf.get("memory_piles", False):
        dm_mem = SeesawHdf5MemoryDataModule(
            dm_name,
            dataset_conf.files,
            batch_size,
            split_n_piles=dataset_conf.split_n_piles,
            num_workers=dataset_conf.num_workers,
            column_names=dataset_conf.column_names,
            column_names_rescale=dataset_conf.column_names_rescale,
            categ_columns=dataset_conf.get("categ_columns", None),
            dataset_kwargs=dataset_kwargs,
            dataloader_kwargs=model_conf.dataloader_config,
        )
        dm_mem.set_memory_dataset(SignalSeesawHdf5Dataset)

        return dm_mem
    else:
        dm_iter = SeesawHdf5DataModule(
            dm_name,
            dataset_conf.files,
            batch_size,
            split_n_piles=dataset_conf.split_n_piles,
            num_workers=dataset_conf.num_workers,
            column_names=dataset_conf.column_names,
            column_names_rescale=dataset_conf.column_names_rescale,
            categ_columns=dataset_conf.get("categ_columns", None),
            dataset_kwargs=dataset_kwargs,
            dataloader_kwargs=model_conf.dataloader_config,
        )
        dm_iter.set_iterable_dataset(SignalSeesawHdf5IterableDataset)

        return dm_iter


def build_sig_bkg_model(
    model_conf: DictConfig,
    dataset_conf: DictConfig,
    tracker: Tracker | None = None,
) -> SigBkgNNClassifier:

    logging.info(f"Building {model_conf.name}.")

    return SigBkgNNClassifier(
        dataset_conf,
        model_conf.architecture_config,
        model_conf.training_config,
        tracker=tracker,
    )


def load_sig_bkg_model(model_conf: DictConfig) -> tuple[SigBkgNNClassifier, str]:
    load_checkpoint = os.path.join(model_conf.training_config.model_save_path, model_conf.load_checkpoint)

    return SigBkgNNClassifier.load_from_checkpoint(load_checkpoint), load_checkpoint


def sig_bkg_trainer(config: DictConfig) -> None:
    setup_analysis_dirs(config)
    log_hydra_config(config)

    experiment_config = config.experiment_config
    experiment_config = set_run_name(experiment_config, config.model_config)

    dataset_config, model_config = config.dataset_config, config.model_config

    dataset_name = dataset_config.name
    if dataset_name not in ["typeIIseesawSignal", "lrsmSignal"]:
        raise NotImplementedError(f"Dataset {dataset_name} not implemented!")

    model_name = model_config.name
    if model_name != "sigBkgClassifier":
        raise NotImplementedError(f"Model {model_name} not implemented!")

    load_checkpoint = model_config.load_checkpoint
    if load_checkpoint is not None:
        model_save_file = os.path.join(model_config.training_config.model_save_path, load_checkpoint)

        if not os.path.exists(model_save_file):
            logging.warning(f"Checkpoint {load_checkpoint} does not exist! Training from scratch.")
            load_checkpoint = None
        else:
            logging.info(f"Loading from checkpoint {load_checkpoint}.")

    if load_checkpoint:
        try:
            load_sig_bkg_model(model_config)
            logging.info("Sig/bkg model is ready to be used.")
        except Exception as e:
            logging.error(f"Error loading model: {e}")

        return None

    tracker = SigBkgClassifierTracker(
        experiment_config,
        dataset_config,
        model_config,
        config.plotting_config,
        tracker_path=os.path.join(experiment_config.tracker_path, model_name),
    )

    model = build_sig_bkg_model(model_config, dataset_config, tracker=tracker)

    experiment_name = experiment_config.experiment_name
    logging.info(f"[bold green]Starting experiment {experiment_name}")

    callbacks = get_callbacks(
        model_config.training_config,
        experiment_config.run_name,
        monitor=model_config.training_config.monitor,
        tqdm_refresh_rate=experiment_config.get("tqdm_refresh_rate", 100),
    )

    logger = get_logger(
        experiment_name,
        experiment_config.run_name,
        experiment_config.save_dir,
        comet_api_key=experiment_config.get("comet_api_key", None),
        comet_project_name=experiment_config.get("comet_project_name", None),
    )
    trainer = get_trainer(experiment_config, model_config.training_config, logger, callbacks)

    dm = get_signal_data_module(dataset_config, model_config, dataset_name, model_name)

    trainer.fit(model, dm)

    checkpoint_dir = model_config.training_config.model_save_path
    rename = f"{experiment_config.run_name}_last.ckpt"

    try:
        os.rename(os.path.join(checkpoint_dir, "last.ckpt"), os.path.join(checkpoint_dir, rename))
        logging.info(f"Renamed last.ckpt to {rename}.")
    except FileNotFoundError:
        logging.info(f"No last.ckpt file found in {checkpoint_dir}. Skipping renaming.")

    logging.info("[green]Done! Returning model.")


@hydra.main(
    config_path=os.path.join(os.environ["ANALYSIS_ML_CONFIG_DIR"], "signal"),
    config_name="training_config",
    version_base=None,
)
def main(config: DictConfig) -> None:
    setup_logger(config.min_logging_level)

    seed_everything(config.experiment_config.seed, workers=True)

    sig_bkg_trainer(config)


if __name__ == "__main__":
    main()
