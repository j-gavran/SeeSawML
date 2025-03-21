import copy
import logging
import os
import time

import hydra
import lightning as L
import optuna
import torch
from lightning.pytorch import seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint, TQDMProgressBar
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.callbacks.lr_monitor import LearningRateMonitor
from lightning.pytorch.loggers import MLFlowLogger
from omegaconf import DictConfig, open_dict
from optuna.integration import PyTorchLightningPruningCallback

from seesaw.fakes.dataset.data_modules import SeesawHdf5DataModule
from seesaw.fakes.models.dre_classifiers import NumDenClassifier, RatioClassifier
from seesaw.fakes.models.nn_modules import WeightedBatchLightningModule
from seesaw.fakes.models.pt_sliced_model import PtSlicedModel, load_pt_sliced_model
from seesaw.fakes.toys.toy_data_module import ToyNpDataModule
from seesaw.fakes.training.trackers import FlowTracker, NumDenTracker, RatioTracker, Tracker
from seesaw.fakes.utils import InvalidConfigError
from seesaw.models.flows import NormalizingFlow
from seesaw.utils.loggers import log_hydra_config, setup_logger
from seesaw.utils.tuning import suggest_to_config


def get_callbacks(
    training_conf: DictConfig,
    run_name: str,
    monitor: str = "val_loss",
    has_flow: bool = False,
) -> list[L.Callback]:

    logging.info(f"Monitoring {monitor} for early stopping and model checkpointing.")

    if has_flow:
        file_name = run_name + "_flow_latent_" + "_{epoch}_{val_loss:.3f}"
    else:
        file_name = run_name + "_{epoch}_{val_loss:.3f}"

    model_save_path = training_conf.model_save_path

    os.makedirs(model_save_path, exist_ok=True)

    callbacks = [
        LearningRateMonitor(logging_interval="step"),
        EarlyStopping(
            monitor=monitor,
            mode="min",
            patience=(
                training_conf.max_epochs
                if training_conf.early_stop_patience is None
                else training_conf.early_stop_patience
            ),
        ),
        ModelCheckpoint(
            dirpath=model_save_path,
            filename=file_name,
            save_weights_only=True,
            mode="min",
            monitor=monitor,
            save_top_k=training_conf.get("save_top_k", 3),
            save_last=True,
        ),
        TQDMProgressBar(refresh_rate=10),
    ]
    return callbacks


def get_logger(experiemnt_name: str, run_name: str, save_dir: str) -> MLFlowLogger:
    mlf_logger = MLFlowLogger(
        experiment_name=experiemnt_name,
        run_name=run_name,
        save_dir=save_dir,
        log_model=False,
    )
    return mlf_logger


def get_trainer(
    experiment_conf: DictConfig,
    training_conf: DictConfig,
    logger: MLFlowLogger,
    callbacks: list[L.Callback],
) -> L.Trainer:

    precision = experiment_conf.get("precision", "32-true")

    if "32" in str(precision):
        float32_matmul_precision = experiment_conf.get("float32_matmul_precision", "high")
        torch.set_float32_matmul_precision(float32_matmul_precision)

    trainer = L.Trainer(
        max_epochs=training_conf.max_epochs,
        accelerator=experiment_conf.accelerator,
        devices=experiment_conf.devices,
        check_val_every_n_epoch=experiment_conf.check_eval_n_epoch,
        log_every_n_steps=experiment_conf.log_every_n_steps,
        num_sanity_val_steps=experiment_conf.num_sanity_val_steps,
        logger=logger,
        callbacks=callbacks,
        precision=precision,
        gradient_clip_val=training_conf.get("gradient_clip_val", None),
    )

    return trainer


def get_data_module(
    dataset_conf: DictConfig, model_conf: DictConfig, dataset_name: str, model_name: str
) -> ToyNpDataModule | SeesawHdf5DataModule:
    if model_name == "numModel":
        dataset_kwargs = {
            "use_data": True,
            "use_mc": True,
            "use_loose": False,
            "use_tight": True,
        }
    elif model_name == "denModel":
        dataset_kwargs = {
            "use_data": True,
            "use_mc": True,
            "use_loose": True,
            "use_tight": False,
        }
    elif model_name == "ratioModel":
        use_data_in_ratio = dataset_conf.use_data_in_ratio
        dataset_kwargs = {
            "use_data": True if use_data_in_ratio else False,
            "use_mc": False if use_data_in_ratio else True,
            "use_loose": True,
            "use_tight": True,
        }
    elif model_name == "multiTaskModel" or model_name == "flowModel":
        dataset_kwargs = {
            "use_data": True,
            "use_mc": True,
            "use_loose": True,
            "use_tight": True,
        }
    else:
        raise InvalidConfigError

    feature_scaling_config = dataset_conf.get("feature_scaling", None)

    if feature_scaling_config is not None:
        feature_scaling_kwargs = {
            "scaler_type": feature_scaling_config.scaler_config.scaler_type,
            "scaler_path": feature_scaling_config.scaler_config.save_path,
        }
    else:
        logging.warning("Feature scaling is disabled!")
        feature_scaling_kwargs = {}

    dataset_kwargs = dataset_kwargs | feature_scaling_kwargs | dict(dataset_conf["dataset_kwargs"])

    dm_name = f"{dataset_name}{model_name[0].upper() + model_name[1:]}DataModule"

    dm: ToyNpDataModule | SeesawHdf5DataModule

    logging.info(f"Setting up {dm_name}.")

    if dataset_name == "toyPt":
        dm = ToyNpDataModule(
            dm_name,
            data_file=dataset_conf.data_file,
            mc_file=dataset_conf.mc_file,
            num_workers=dataset_conf.num_workers,
            dataset_kwargs=dataset_kwargs,
            dataloader_kwargs=model_conf.dataloader_config,
            scaler_save_path=dataset_conf.scaler_save_path,
        )
    elif dataset_name == "seesawElectrons":
        model_conf = copy.deepcopy(model_conf)
        with open_dict(model_conf):
            batch_size = model_conf.dataloader_config.pop("batch_size")

        dm = SeesawHdf5DataModule(
            dm_name,
            files=dataset_conf.files,
            batch_size=batch_size,
            split_n_piles=dataset_conf.split_n_piles,
            num_workers=dataset_conf.num_workers,
            column_names=dataset_conf.column_names,
            column_names_rescale=dataset_conf.column_names_rescale,
            categ_columns=dataset_conf.get("categ_columns", None),
            dataset_kwargs=dataset_kwargs,
            dataloader_kwargs=model_conf.dataloader_config,
        )
    else:
        raise InvalidConfigError

    return dm


def build_num_den_model(
    model_conf: DictConfig,
    dataset_conf: DictConfig,
    tracker: Tracker | None = None,
    flow: torch.nn.Module | None = None,
) -> NumDenClassifier:

    if flow is not None:
        logging.info(f"Building {model_conf.name} with flow.")
    else:
        logging.info(f"Building {model_conf.name}.")

    return NumDenClassifier(
        dataset_conf=dataset_conf,
        model_conf=model_conf.architecture_config,
        training_conf=model_conf.training_config,
        tracker=tracker,
        flow=flow,
    )


def load_num_den_model(model_conf: DictConfig) -> tuple[NumDenClassifier, str]:
    load_checkpoint = os.path.join(model_conf.training_config.model_save_path, model_conf.load_checkpoint)

    return NumDenClassifier.load_from_checkpoint(load_checkpoint), load_checkpoint


def build_ratio_model(
    model_conf: DictConfig, dataset_conf: DictConfig, tracker: Tracker | None = None
) -> RatioClassifier:

    logging.info(f"Building {model_conf.name}.")

    num_conf, den_conf = model_conf.num_config, model_conf.den_config

    num_model, _ = load_num_den_model(num_conf)
    den_model, _ = load_num_den_model(den_conf)

    return RatioClassifier(
        dataset_conf=dataset_conf,
        model_conf=model_conf.architecture_config,
        training_conf=model_conf.training_config,
        num_model=num_model,
        den_model=den_model,
        tracker=tracker,
    )


def load_ratio_model(conf: DictConfig) -> tuple[RatioClassifier | PtSlicedModel, str]:
    model_conf = conf.model_config

    if model_conf.get("load_checkpoint", None) is not None:
        load_checkpoint = os.path.join(model_conf.training_config.model_save_path, model_conf.load_checkpoint)
        return RatioClassifier.load_from_checkpoint(load_checkpoint), load_checkpoint
    elif model_conf.get("pt_sliced_model", None) is not None:
        return load_pt_sliced_model(conf), conf.model_config.pt_sliced_model.get("model_save_path", "none")
    else:
        raise InvalidConfigError("No checkpoint provided for ratio model!")


def build_flow_model(
    model_conf: DictConfig, dataset_conf: DictConfig, tracker: Tracker | None = None
) -> NormalizingFlow:

    logging.info(f"Building {model_conf.name}.")

    return NormalizingFlow(
        dataset_conf=dataset_conf,
        model_conf=model_conf,
        training_conf=model_conf.training_config,
        tracker=tracker,
    )


def load_flow_model(model_conf: DictConfig) -> tuple[NormalizingFlow, str]:
    load_checkpoint = os.path.join(model_conf.training_config.model_save_path, model_conf.load_checkpoint)

    return NormalizingFlow.load_from_checkpoint(load_checkpoint), load_checkpoint


def set_run_name(experiment_conf: DictConfig, model_config: DictConfig) -> DictConfig:
    if experiment_conf.get("run_name", None) is not None and not experiment_conf.run_name.startswith("+"):
        logging.info(f"[bold green]Run name: {experiment_conf.run_name}.")
        return experiment_conf

    model_type = model_config.architecture_config.model

    run_name = f"{model_config.name}_{model_type}_{time.asctime(time.localtime())}"
    run_name = run_name.replace("  ", "_").replace(" ", "_").replace(":", "_")

    with open_dict(experiment_conf):
        if experiment_conf.get("run_name", None) is not None and experiment_conf.run_name.startswith("+"):
            experiment_conf.run_name = f"{run_name}_{experiment_conf.run_name[1:]}"
        else:
            experiment_conf.run_name = run_name

    logging.info(f"[bold green]Run name: {run_name}.")

    return experiment_conf


def setup_analysis_dirs(config: DictConfig, verbose: bool = True) -> None:
    with open_dict(config):
        if config.experiment_config.get("save_dir", None) is None:
            config.experiment_config.save_dir = os.path.join(os.environ["ANALYSIS_ML_LOGS_DIR"], "mlruns")

        if config.experiment_config.get("tracker_path", None) is None:
            config.experiment_config.tracker_path = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "metrics")

        if config.model_config.training_config.get("model_save_path", None) is None:
            config.model_config.training_config.model_save_path = os.path.join(
                os.environ["ANALYSIS_ML_MODELS_DIR"], "checkpoints"
            )

        if config.dataset_config.feature_scaling.scaler_config.get("save_path", None) is None:
            config.dataset_config.feature_scaling.scaler_config.save_path = os.path.join(
                os.environ["ANALYSIS_ML_RESULTS_DIR"], "fakes_scalers"
            )

        config.dataset_config.files = os.path.join(os.environ["ANALYSIS_ML_DATA_DIR"], config.dataset_config.files)

    if verbose:
        logging.info(f"Saving mlflow logs in {config.experiment_config.save_dir}.")
        logging.info(f"Saving tracker metrics in {config.experiment_config.tracker_path}.")
        logging.info(f"Checkpointing models in {config.model_config.training_config.model_save_path}.")
        logging.info(f"Using hdf5 data from {config.dataset_config.files}.")
        logging.info(f"Using scalers from {config.dataset_config.feature_scaling.scaler_config.save_path}.")


def fake_trainer(config: DictConfig, trial: optuna.trial.Trial | None = None) -> float | None:
    setup_analysis_dirs(config)
    log_hydra_config(config)

    if trial is not None:
        config = suggest_to_config(config, trial)

    experiment_config = config.experiment_config
    experiment_config = set_run_name(experiment_config, config.model_config)

    dataset_config, model_config = config.dataset_config, config.model_config
    dataset_name = dataset_config.name

    if dataset_name not in ["toyPt", "seesawElectrons"]:
        raise NotImplementedError(f"Dataset {dataset_config.name} not implemented!")

    model_name = model_config.name

    if model_name not in ["numModel", "denModel", "ratioModel", "multiTaskModel", "flowModel"]:
        raise NotImplementedError(f"Model {model_config.name} not implemented!")

    load_checkpoint = model_config.load_checkpoint

    if load_checkpoint is not None:
        model_save_file = os.path.join(model_config.training_config.model_save_path, load_checkpoint)

        if not os.path.exists(model_save_file):
            logging.warning(f"Checkpoint {load_checkpoint} does not exist! Training from scratch.")
            load_checkpoint = None
        else:
            logging.info(f"Loading from checkpoint {load_checkpoint}.")

    dm = get_data_module(dataset_config, model_config, dataset_name, model_name)

    model: WeightedBatchLightningModule
    tracker: Tracker

    use_flow_latent_space = dataset_config.use_flow_latent_space

    if use_flow_latent_space and model_name != "flowModel":
        flow_model, _ = load_flow_model(config.model_config.flow_config)

    if model_name == "numModel" or model_name == "denModel":
        if load_checkpoint:
            try:
                load_num_den_model(model_config)
                logging.info("Num/den model is ready to be used.")
            except Exception as e:
                logging.error(f"Error loading model: {e}")

            return None

        tracker = NumDenTracker(
            experiment_config,
            dataset_config,
            model_config,
            config.plotting_config,
            tracker_path=os.path.join(experiment_config.tracker_path, model_name),
            num_den="num" if model_name == "numModel" else "den",
        )

        model = build_num_den_model(
            model_config,
            dataset_config,
            tracker,
            flow=flow_model if use_flow_latent_space else None,
        )

    elif model_name == "ratioModel":
        if load_checkpoint or model_config.get("pt_sliced_model", None) is not None:
            try:
                load_ratio_model(config)
                logging.info("Ratio model is ready to be used.")
            except Exception as e:
                logging.error(f"Error loading model: {e}")

            return None

        tracker = RatioTracker(
            experiment_config,
            dataset_config,
            model_config,
            config.plotting_config,
            tracker_path=os.path.join(experiment_config.tracker_path, model_name),
        )

        model = build_ratio_model(model_config, dataset_config, tracker)

    else:
        if load_checkpoint:
            try:
                load_flow_model(model_config)
                logging.info("Flow model is ready to be used.")
            except Exception as e:
                logging.error(f"Error loading model: {e}")

            return None

        tracker = FlowTracker(
            experiment_config,
            dataset_config,
            config.plotting_config,
            tracker_path=os.path.join(experiment_config.tracker_path, model_name),
        )

        model = build_flow_model(model_config, dataset_config, tracker)

    experiment_name = experiment_config.experiment_name

    if trial is not None:
        logging.info("[red]Using hyperparameter tunning!")
        experiment_name = f"sweep{experiment_name[0].upper() + experiment_name[1:]}"

    logging.info(f"[bold green]Starting experiment {experiment_name}")

    callbacks = get_callbacks(
        model_config.training_config,
        experiment_config.run_name,
        monitor=model_config.training_config.monitor if trial is None else config.tuning_config.monitor,
        has_flow=use_flow_latent_space if model_name != "flowModel" else False,
    )

    if trial is not None:
        callbacks.append(PyTorchLightningPruningCallback(trial, monitor=config.tuning_config.monitor))

    logger = get_logger(experiment_name, experiment_config.run_name, experiment_config.save_dir)
    trainer = get_trainer(experiment_config, model_config.training_config, logger, callbacks)

    trainer.fit(model, dm)

    checkpoint_dir = model_config.training_config.model_save_path

    if use_flow_latent_space and model_name != "flowModel":
        rename = f"{experiment_config.run_name}_flow_latent_last.ckpt"
    else:
        rename = f"{experiment_config.run_name}_last.ckpt"

    try:
        os.rename(os.path.join(checkpoint_dir, "last.ckpt"), os.path.join(checkpoint_dir, rename))
        logging.info(f"Renamed last.ckpt to {rename}.")
    except FileNotFoundError:
        logging.info(f"No last.ckpt file found in {checkpoint_dir}. Skipping renaming.")

    logging.info("[green]Done! Returning model.")

    if trial is not None:
        for callback in trainer.callbacks:  # type: ignore
            if isinstance(callback, EarlyStopping):
                return callback.best_score.item()

    return None


@hydra.main(
    config_path=os.path.join(os.environ["ANALYSIS_ML_CONFIG_DIR"], "fakes"),
    config_name="training_config",
    version_base=None,
)
def main(config: DictConfig) -> float | None:
    setup_logger(config.min_logging_level)

    seed_everything(config.experiment_config.seed, workers=True)

    tuning_config = config.get("tuning_config", None)

    if tuning_config is not None:
        pruner_name = tuning_config.pruning

        pruner: optuna.pruners.BasePruner

        if pruner_name is None:
            pruner = optuna.pruners.NopPruner()
        else:
            pruner = getattr(optuna.pruners, pruner_name)()

        study = optuna.create_study(
            sampler=getattr(optuna.samplers, tuning_config.sampler)(),
            study_name=tuning_config.study_name,
            storage=tuning_config.storage,
            direction=tuning_config.direction,
            pruner=pruner,
            load_if_exists=True,
        )

        study.optimize(
            lambda trial: fake_trainer(config, trial),  # type: ignore
            n_trials=tuning_config.n_trials,
            n_jobs=tuning_config.n_jobs,
            timeout=tuning_config.timeout,
        )

        logging.info(f"Number of finished trials: {len(study.trials)}")

        logging.info("Best trial:")
        trial = study.best_trial

        logging.info(f"Value: {trial.value}")

        logging.info("Params:")
        for key, value in trial.params.items():
            logging.info(f"{key}: {value}")

    else:
        fake_trainer(config)

    return None


if __name__ == "__main__":
    main()
