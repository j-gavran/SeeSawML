import logging
import os
import re
from typing import Any

import hydra
import lightning as L
from f9columnar.hdf5_dataloader import events_collate_fn, full_collate_fn
from f9columnar.ml.lightning_data_module import LightningHdf5DataModule
from f9columnar.utils.hdf5_dataloader_helpers import get_hdf5_columns, get_hdf5_metadata
from f9columnar.utils.helpers import dump_json, load_json, load_pickle
from lightning.pytorch import seed_everything
from omegaconf import DictConfig, OmegaConf, open_dict

from seesawml.models.calibration import get_calibration_split, get_calibration_wrapper
from seesawml.models.nn_modules import BaseLightningModule
from seesawml.models.tracker import Tracker
from seesawml.models.utils import load_model_from_config
from seesawml.signal.models.sig_bkg_classifiers import SigBkgEventsNNClassifier, SigBkgFullNNClassifier
from seesawml.signal.training.trackers import (
    JaggedSigBkgClassifierTracker,
    JaggedSigBkgMulticlassClassifierTracker,
    SigBkgClassifierTracker,
    SigBkgMulticlassClassifierTracker,
)
from seesawml.signal.utils import FullSignalSetupFn, get_classifier_labels, handle_events_signal_dataset
from seesawml.utils.helpers import add_type_fields_to_features, get_hash_key, setup_analysis_dirs, verify_num_workers
from seesawml.utils.loggers import log_hydra_config, setup_logger
from seesawml.utils.trainer_utils import get_callbacks, get_logger, get_trainer, set_run_name


def get_signal_data_module(
    dataset_conf: DictConfig,
    dataset_name: str,
    model_conf: DictConfig,
    run_name: str,
    events_only: bool = True,
    is_calibration: bool = False,
) -> L.LightningDataModule:
    # add type fields if valid_type_values is configured
    features = add_type_fields_to_features(
        list(dataset_conf.features),
        model_conf.architecture_config.get("valid_type_values", None),
    )

    dataset_kwargs = dict(dataset_conf["dataset_kwargs"])

    # check for incompatible dataset kwargs
    if dataset_kwargs.get("imbalanced_sampler", None) is not None:
        if dataset_conf.get("use_class_weights", False):
            raise ValueError("Imbalanced sampling cannot be used with class weights!")

        if dataset_conf.get("use_mc_weights", False):
            raise ValueError("Imbalanced sampling cannot be used with MC weights!")

    if dataset_kwargs.get("use_ess", False) and dataset_conf.get("use_class_weights", False):
        raise ValueError("Effective sample size (ESS) cannot be used with class weights!")

    # resolve imbalanced_sampler_kwargs if present
    if dataset_kwargs.get("imbalanced_sampler_kwargs", None) is not None:
        imbalanced_sampler_kwargs = OmegaConf.to_container(dataset_kwargs["imbalanced_sampler_kwargs"], resolve=True)
        dataset_kwargs["imbalanced_sampler_kwargs"] = imbalanced_sampler_kwargs

    # get labels and class info from metadata if available
    metadata = get_hdf5_metadata(dataset_conf.files, resolve_path=True)
    labels = metadata.get("labels", None)

    if labels is not None:
        classes = dataset_conf.get("classes", None)
        if classes is not None:
            class_labels, remap_labels, _ = get_classifier_labels(classes, labels)
            dataset_kwargs["remap_labels"] = remap_labels
            dataset_kwargs["max_label"] = max(labels.values())
            dataset_kwargs["class_labels"] = class_labels

    # patch labels into selection JSON
    path_to_selection = os.path.join(model_conf.training_config.model_save_path, f"{run_name}_selection.json")
    selection_dct = load_json(path_to_selection)

    selection_dct["used_labels"] = dataset_kwargs.get("class_labels", None)

    # patch class/MC weights into selection JSON
    weights_file_name = get_hash_key(dataset_conf, to_hash=True)

    class_weights: dict = {}
    if dataset_conf.get("use_class_weights", False):
        class_weights_dir = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "class_weights")
        try:
            class_weights = load_pickle(os.path.join(class_weights_dir, f"{weights_file_name}.p"))
        except FileNotFoundError:
            logging.info("Class weights file not found! Please run calculate_class_weights if needed.")

    mc_class_weights: dict = {}
    mc_weights_dir = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "mc_class_weights")
    try:
        mc_class_weights = load_pickle(os.path.join(mc_weights_dir, f"{weights_file_name}.p"))
    except FileNotFoundError:
        logging.info("MC class weights file not found! Please run calculate_class_weights if needed.")

    selection_dct["class_weights"] = class_weights
    selection_dct["mc_class_weights"] = mc_class_weights

    if len(class_weights) > 0 or len(mc_class_weights) > 0:
        logging.info("Patched class/MC weights into selection JSON.")

    dump_json(selection_dct, path_to_selection)

    # setup and collate functions for events-only (flat) or full dataset (flat and jagged)
    events_setup_func, full_setup_func = None, None
    events_collate_func, full_collate_func = None, None

    if events_only:
        logging.info("[green]Using events-only (flat) dataset configuration.")
        events_setup_func, events_collate_func = handle_events_signal_dataset, events_collate_fn
    else:
        logging.info("[green]Using full dataset configuration.")
        full_setup_func, full_collate_func = FullSignalSetupFn(), full_collate_fn

    dataset_kwargs["events_only"] = events_only

    # construct infor for varlen handling
    if metadata.get("varlen", False):
        varlen_to_padded = dataset_conf.get("varlen_to_padded", False)
        dataset_kwargs["varlen_to_padded"] = varlen_to_padded

        if not varlen_to_padded:
            logging.info("[green]Enabled varlen data input.")
            dataset_kwargs["combine_varlen_objects"] = True
        else:
            logging.info("[yellow]Enabled padding of varlen objects.")

    # handle calibration split if specified in stage_split_piles
    stage_split_piles = dataset_conf.stage_split_piles
    if "calib" in stage_split_piles:
        logging.info("[yellow]Calibration split detected in stage_split_piles.")
        stage_split_piles = get_calibration_split(dict(stage_split_piles), add_calib_train=is_calibration)

    # configure dataloader kwargs and verify num_workers
    dataloader_kwargs = dict(dataset_conf.dataloader_kwargs)

    verify_num_workers(dataloader_kwargs.get("num_workers", -1), stage_split_piles)

    step_size = dataloader_kwargs.pop("step_size", None)

    # create for the data module
    model_name = model_conf.name
    dm_name = f"{dataset_name} - {model_name[0].upper() + model_name[1:]}"

    dm_iter = LightningHdf5DataModule(
        dm_name,
        dataset_conf.files,
        features,
        stage_split_piles=stage_split_piles,
        step_size=step_size,
        shuffle=True,
        setup_fn=events_setup_func if events_only else full_setup_func,
        collate_fn=events_collate_func if events_only else full_collate_func,
        dataset_kwargs=dataset_kwargs,
        dataloader_kwargs=dataloader_kwargs,
    )

    return dm_iter


def build_sig_bkg_model(
    model_conf: DictConfig,
    dataset_conf: DictConfig,
    run_name: str,
    tracker: Tracker | None = None,
    events_only: bool = True,
) -> BaseLightningModule:
    logging.info(f"Building {model_conf.name}.")

    if events_only:
        return SigBkgEventsNNClassifier(
            dataset_conf=dataset_conf,
            model_conf=model_conf,
            tracker=tracker,
            run_name=run_name,
        )

    return SigBkgFullNNClassifier(
        dataset_conf=dataset_conf,
        model_conf=model_conf,
        tracker=tracker,
        run_name=run_name,
    )


def load_sig_bkg_model(
    config: DictConfig,
    events_only: bool = True,
    checkpoint_path: str | None = None,
    **kwargs: Any,
) -> tuple[BaseLightningModule, str]:
    # Detect calibration from the actual checkpoint path, not just the config value
    effective_ckpt = checkpoint_path if checkpoint_path is not None else config.model_config.load_checkpoint
    if effective_ckpt is not None and "_calib.ckpt" in effective_ckpt:
        calib_wrapper = get_calibration_wrapper(config.model_config.calibration_config.method, events_only)
    else:
        calib_wrapper = None

    if events_only:
        return load_model_from_config(
            config,
            SigBkgEventsNNClassifier,
            checkpoint_path=checkpoint_path,
            model_wrapper=calib_wrapper,
            **kwargs,
        )
    return load_model_from_config(
        config,
        SigBkgFullNNClassifier,
        checkpoint_path=checkpoint_path,
        model_wrapper=calib_wrapper,
        **kwargs,
    )


def verify_loss(is_multiclass: bool, model_conf: DictConfig) -> None:
    loss_conf = model_conf.training_config.loss

    if type(loss_conf) is str:
        loss_name = loss_conf
    else:
        loss_name = loss_conf.loss_name

    if is_multiclass:
        if loss_name not in ["ce", "CrossEntropyLoss", "multiclass_focal", "MulticlassFocalLoss", "mse", "MSELoss"]:
            raise ValueError(f"Loss function {loss_name} is not supported for multiclass classification!")
    else:
        if loss_name not in ["bce", "BCEWithLogitsLoss", "sigmoid_focal", "SigmoidFocalLoss", "mse", "MSELoss"]:
            logging.warning(f"Loss function {loss_name} is not *officially* supported for binary classification!")


def add_flat_model_config(config: DictConfig) -> None:
    if "flat_model_config" not in config.model_config:
        return None

    logging.info("Adding flat model configuration to the main model configuration.")
    with open_dict(config):
        flat_model_config = config.model_config.pop("flat_model_config")
        config.model_config.architecture_config.flat_model_config = flat_model_config


def sig_bkg_trainer(config: DictConfig) -> None:
    setup_analysis_dirs(config)

    log_hydra_config(config)

    add_flat_model_config(config)

    experiment_config = config.experiment_config
    experiment_config = set_run_name(experiment_config, config.model_config)

    dataset_config, model_config = config.dataset_config, config.model_config

    dataset_name = dataset_config.name

    model_name = model_config.name
    if model_name != "sigBkgClassifier":
        raise NotImplementedError(f"Model {model_name} not implemented!")

    columns_dct = get_hdf5_columns(dataset_config.files, resolve_path=True)
    events_only = not any(
        c in dataset_config.features and dataset_name != "events"
        for dataset_name, columns in columns_dct.items()
        for c in columns
    )

    train_stage = True

    load_checkpoint = model_config.load_checkpoint

    if load_checkpoint is not None:
        model_save_file = os.path.join(model_config.training_config.model_save_path, load_checkpoint)

        if not model_save_file.endswith(".ckpt"):
            raise ValueError(f"Checkpoint {load_checkpoint} does not have a valid .ckpt extension!")

        if not os.path.exists(model_save_file):
            logging.warning(f"Checkpoint {load_checkpoint} does not exist! Training from scratch.")
            load_checkpoint = None
        else:
            logging.info(f"Loading from checkpoint {load_checkpoint}.")

    checkpoint_run_name = None
    if load_checkpoint is not None:
        try:
            model, checkpoint_path = load_sig_bkg_model(config, events_only=events_only)

            match = re.match(r"^(.*?)_(epoch|last)", os.path.basename(checkpoint_path))
            if match:
                checkpoint_run_name = match.group(1)
            else:
                raise ValueError("Could not extract run name from checkpoint filename!")

            logging.info("Sig/bkg model is ready to be used.")
        except Exception as e:
            logging.error(f"Error loading model: {e}")

    continue_train = model_config.get("continue_training", False)

    if load_checkpoint is None and continue_train:
        raise ValueError("Cannot continue training without a valid checkpoint.")

    if load_checkpoint is not None and not continue_train:
        train_stage = False
        logging.info("Proceeding to testing stage.")

    classes = dataset_config.get("classes", None)
    if classes is not None and len(classes) > 2:
        logging.info("[yellow]Detected multiclass classification problem.")
        is_multiclass = True
    else:
        logging.info("[yellow]Detected binary classification problem.")
        is_multiclass = False

    tracker: Tracker | None
    significance_conf = config.get("significance_config", None)

    if is_multiclass:
        if events_only:
            tracker = SigBkgMulticlassClassifierTracker(
                experiment_config,
                dataset_config,
                model_config,
                config.plotting_config,
                tracker_path=os.path.join(experiment_config.tracker_path, model_name),
                significance_conf=significance_conf,
            )
        else:
            tracker = JaggedSigBkgMulticlassClassifierTracker(
                experiment_config,
                dataset_config,
                model_config,
                config.plotting_config,
                tracker_path=os.path.join(experiment_config.tracker_path, model_name),
                significance_conf=significance_conf,
            )
    elif events_only:
        tracker = SigBkgClassifierTracker(
            experiment_config,
            dataset_config,
            model_config,
            config.plotting_config,
            tracker_path=os.path.join(experiment_config.tracker_path, model_name),
        )
    else:
        tracker = JaggedSigBkgClassifierTracker(
            experiment_config,
            dataset_config,
            model_config,
            config.plotting_config,
            tracker_path=os.path.join(experiment_config.tracker_path, model_name),
        )

    verify_loss(is_multiclass, model_config)

    if train_stage and not continue_train:
        model = build_sig_bkg_model(
            model_config,
            dataset_config,
            run_name=experiment_config.run_name,
            tracker=tracker,
            events_only=events_only,
        )

    experiment_name = experiment_config.experiment_name
    if train_stage:
        logging.info(f"[bold green]Starting experiment: {experiment_name}.")
    else:
        experiment_name = f"{experiment_name}_test"

    callbacks = get_callbacks(
        model_config.training_config,
        experiment_config.run_name,
        monitor=model_config.training_config.monitor,
        monitor_mode=model_config.training_config.get("monitor_mode", "min"),
        refresh_rate=experiment_config.get("refresh_rate", 100),
    )

    logger = get_logger(
        experiment_name,
        experiment_config.run_name,
        experiment_config.save_dir,
        comet_api_key=experiment_config.get("comet_api_key", None),
        comet_project_name=experiment_config.get("comet_project_name", None),
    )

    trainer = get_trainer(experiment_config, model_config.training_config, logger, callbacks)

    data_run_name = checkpoint_run_name if checkpoint_run_name is not None else experiment_config.run_name
    dm = get_signal_data_module(
        dataset_config,
        dataset_name,
        model_config,
        run_name=data_run_name,
        events_only=events_only,
    )

    if continue_train:
        logging.info("[yellow]Continuing training from the loaded model...")

    if train_stage:
        if continue_train:
            # Full resume: restore optimizer, scheduler, global step, and callback state
            trainer.fit(model, dm, ckpt_path=model_save_file)
        else:
            trainer.fit(model, dm)

        best_model_path = trainer.checkpoint_callback.best_model_path  # type: ignore[union-attr]
        logging.info(f"Best model saved at: {best_model_path}")

        logging.info("[green]Done training!")
        return None

    if dataset_config.stage_split_piles.get("test", 0) > 0:
        logging.info("[bold green]Testing trained model.")
        model.set_tracker(tracker)
        trainer.test(model, dm)
    else:
        logging.info("No test data available. Skipping testing.")

    logging.info("[green]Done testing!")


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
