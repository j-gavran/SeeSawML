import logging
import os
from typing import Any

import hydra
import lightning as L
from lightning.pytorch import seed_everything
from omegaconf import DictConfig

from seesaw.dataset_utils.data_module import LightningHdf5DataModule
from seesaw.dataset_utils.dataloader_helpers import get_hdf5_metadata
from seesaw.dataset_utils.hdf5_ml_dataloader import events_collate_fn
from seesaw.models.tracker import Tracker
from seesaw.signal.models.sig_bkg_classifiers import SigBkgNNClassifier
from seesaw.signal.training.trackers import SigBkgClassifierTracker, SigBkgMulticlassClassifierTracker
from seesaw.signal.utils import get_classifier_labels, handle_events_signal_dataset
from seesaw.utils.helpers import setup_analysis_dirs
from seesaw.utils.loggers import log_hydra_config, setup_logger
from seesaw.utils.trainer_utils import get_callbacks, get_logger, get_trainer, set_run_name


def get_signal_data_module(
    dataset_conf: DictConfig,
    dataset_name: str,
    model_name: str,
    events_only: bool = True,
) -> L.LightningDataModule:
    feature_scaling_config = dataset_conf.get("feature_scaling", None)

    if feature_scaling_config is not None:
        feature_scaling_kwargs = {
            "scaler_type": feature_scaling_config.scaler_type,
            "scaler_path": feature_scaling_config.save_path,
        }
    else:
        logging.warning("Feature scaling is disabled!")
        feature_scaling_kwargs = {}

    dataset_kwargs = dict(dataset_conf["dataset_kwargs"]) | feature_scaling_kwargs

    metadata = get_hdf5_metadata(dataset_conf.files, resolve_path=True)
    labels = metadata.get("labels", None)

    if labels is not None:
        classes = dataset_conf.get("classes", None)
        if classes is not None:
            class_labels, remap_labels, _ = get_classifier_labels(classes, labels)
            dataset_kwargs["remap_labels"] = remap_labels
            dataset_kwargs["max_label"] = max(labels.values())
            dataset_kwargs["class_labels"] = class_labels

    if events_only:
        dataset_kwargs["setup_func"] = handle_events_signal_dataset
        collate_func = events_collate_fn
    else:
        collate_func = None
        raise NotImplementedError("Jagged datasets are not implemented yet!")

    dataloader_kwargs = dict(dataset_conf.dataloader_kwargs)

    dm_name = f"{dataset_name} - {model_name[0].upper() + model_name[1:]}"

    dm_iter = LightningHdf5DataModule(
        dm_name,
        dataset_conf.files,
        dataset_conf.features,
        stage_split_piles=dataset_conf.stage_split_piles,
        shuffle=True,
        collate_fn=collate_func,
        dataset_kwargs=dataset_kwargs,
        dataloader_kwargs=dataloader_kwargs,
    )

    return dm_iter


def build_sig_bkg_model(
    model_conf: DictConfig,
    dataset_conf: DictConfig,
    run_name: str,
    tracker: Tracker | None = None,
) -> SigBkgNNClassifier:
    logging.info(f"Building {model_conf.name}.")

    return SigBkgNNClassifier(
        dataset_conf,
        model_conf,
        run_name=run_name,
        tracker=tracker,
        use_mc_weights=dataset_conf.get("use_mc_weights", False),
        use_class_weights=dataset_conf.get("use_class_weights", False),
    )


def load_sig_bkg_model(model_conf: DictConfig, **kwargs: Any) -> tuple[SigBkgNNClassifier, str]:
    load_checkpoint = os.path.join(model_conf.training_config.model_save_path, model_conf.load_checkpoint)

    return SigBkgNNClassifier.load_from_checkpoint(load_checkpoint, **kwargs), load_checkpoint


def sig_bkg_trainer(config: DictConfig) -> None:
    setup_analysis_dirs(config)
    log_hydra_config(config)

    experiment_config = config.experiment_config
    experiment_config = set_run_name(experiment_config, config.model_config)

    dataset_config, model_config = config.dataset_config, config.model_config

    dataset_name = dataset_config.name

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

    classes = dataset_config.get("classes", None)
    if classes is not None and len(classes) > 2:
        logging.info("[yellow]Detected multiclass classification problem.")
        is_multiclass = True
    else:
        logging.info("[yellow]Detected binary classification problem.")
        is_multiclass = False

    tracker: Tracker | None

    if config.experiment_config.plot_metrics_n_epoch is None:
        tracker = None
    elif is_multiclass:
        tracker = SigBkgMulticlassClassifierTracker(
            experiment_config,
            dataset_config,
            model_config,
            config.plotting_config,
            tracker_path=os.path.join(experiment_config.tracker_path, model_name),
        )
    else:
        tracker = SigBkgClassifierTracker(
            experiment_config,
            dataset_config,
            model_config,
            config.plotting_config,
            tracker_path=os.path.join(experiment_config.tracker_path, model_name),
        )

    model = build_sig_bkg_model(
        model_config,
        dataset_config,
        run_name=experiment_config.run_name,
        tracker=tracker,
    )

    experiment_name = experiment_config.experiment_name
    logging.info(f"[bold green]Starting experiment: {experiment_name}.")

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

    dm = get_signal_data_module(dataset_config, dataset_name, model_name)

    trainer.fit(model, dm)

    logging.info("[green]Done!")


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
