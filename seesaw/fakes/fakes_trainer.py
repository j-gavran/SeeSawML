import copy
import logging
import os
import time
from typing import Any

import hydra
import lightning as L
import optuna
import torch
from f9columnar.utils.loggers import setup_logger
from lightning.pytorch.callbacks import ModelCheckpoint, TQDMProgressBar
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.callbacks.lr_monitor import LearningRateMonitor
from lightning.pytorch.loggers import MLFlowLogger
from omegaconf import DictConfig, open_dict
from optuna.integration import PyTorchLightningPruningCallback

from seesaw.fakes.data_modules import SeesawHdf5DataModule
from seesaw.fakes.models.fake_nets import NumDenClassifier, RatioClassifier
from seesaw.fakes.models.flows import NormalizingFlow
from seesaw.fakes.toys.toy_data_module import ToyNpDataModule
from seesaw.fakes.trackers import FlowTracker, NumDenTracker, RatioTracker, Tracker


class InvalidConfigError(Exception):
    def __init__(self, message: str = "Invalid configuration!", errors: dict | None = None):
        super().__init__(message)
        self.errors = errors

    def __str__(self):
        base_message = super().__str__()

        if self.errors:
            detailed_errors = "\n".join(f"{key}: {value}" for key, value in self.errors.items())
            return f"{base_message}\nDetails:\n{detailed_errors}"

        return base_message


def get_callbacks(
    training_conf: DictConfig,
    run_name: str,
    monitor: str = "val_loss",
    has_flow: bool = False,
) -> list[L.Callback]:

    if has_flow:
        file_name = training_conf.model_name + "_flow_latent_" + run_name + "_{epoch}_{val_loss:.3f}"
    else:
        file_name = training_conf.model_name + "_" + run_name + "_{epoch}_{val_loss:.3f}"

    model_save_path = training_conf.model_save_path

    os.makedirs(model_save_path, exist_ok=True)
    logging.info(f"Model checkpoint will be saved in {model_save_path} directory.")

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
            save_top_k=1,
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
    )

    return trainer


def get_data_module(
    dataset_conf: DictConfig, model_conf: DictConfig, dataset_name: str, model_name: str, use_loky_context: bool = False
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
    elif model_name == "flowModel":
        dataset_kwargs = {
            "use_data": True,
            "use_mc": True,
            "use_loose": True,
            "use_tight": True,
        }
    else:
        raise InvalidConfigError

    dataset_kwargs = dataset_kwargs | dict(dataset_conf["dataset_kwargs"])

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
            categ_columns=dataset_conf.categ_columns,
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


def load_num_den_model(model_conf: DictConfig) -> NumDenClassifier:
    load_checkpoint = os.path.join(model_conf.training_config.model_save_path, model_conf.load_checkpoint)

    return NumDenClassifier.load_from_checkpoint(load_checkpoint)


def build_ratio_model(
    model_conf: DictConfig, dataset_conf: DictConfig, tracker: Tracker | None = None
) -> RatioClassifier:

    logging.info(f"Building {model_conf.name}.")

    num_conf, den_conf = model_conf.num_config, model_conf.den_config

    num_model = load_num_den_model(num_conf)
    den_model = load_num_den_model(den_conf)

    return RatioClassifier(
        dataset_conf=dataset_conf,
        model_conf=model_conf.architecture_config,
        training_conf=model_conf.training_config,
        num_model=num_model,
        den_model=den_model,
        tracker=tracker,
    )


def load_ratio_model(model_conf: DictConfig) -> RatioClassifier:
    load_checkpoint = os.path.join(model_conf.training_config.model_save_path, model_conf.load_checkpoint)

    return RatioClassifier.load_from_checkpoint(load_checkpoint)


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


def load_flow_model(model_conf: DictConfig) -> NormalizingFlow:
    load_checkpoint = os.path.join(model_conf.training_config.model_save_path, model_conf.load_checkpoint)

    return NormalizingFlow.load_from_checkpoint(load_checkpoint)


def set_run_name(experiment_conf: DictConfig) -> DictConfig:
    run_name = time.asctime(time.localtime())
    run_name = run_name.replace("  ", "_").replace(" ", "_").replace(":", "_")

    with open_dict(experiment_conf):
        experiment_conf.run_name = run_name

    logging.info(f"[bold green]Run name: {run_name}.")

    return experiment_conf


def reset_loggers() -> None:
    logger = logging.getLogger()

    while logger.hasHandlers():
        logger.removeHandler(logger.handlers[0])


def get_optuna_suggest(
    trial: optuna.trial.Trial,
    name: str,
    suggest_type: str = "none",
    low: float | int | None = None,
    high: float | int | None = None,
    step: int = 1,
    log: bool = False,
    choices: list[int] | None = None,
) -> Any:
    if suggest_type == "categorical":
        if choices is None:
            raise ValueError("choices must be provided for categorical suggest_type!")

        return trial.suggest_categorical(name, choices)

    if suggest_type == "int":
        if type(low) is not int or type(high) is not int:
            raise ValueError("low and high must be int!")

        if log:
            return trial.suggest_int(name, low, high, log=True)
        else:
            return trial.suggest_int(name, low, high, step=step, log=False)

    if suggest_type == "float":
        if type(low) is not float or type(high) is not float:
            raise ValueError("low and high must be float!")

        if log:
            return trial.suggest_float(name, low, high, log=True)
        else:
            return trial.suggest_float(name, low, high, step=step, log=False)

    elif suggest_type == "uniform":
        if type(low) is not float or type(high) is not float:
            raise ValueError("low and high must be float!")

        return trial.suggest_uniform(name, low, high)

    elif suggest_type == "loguniform":
        if type(low) is not float or type(high) is not float:
            raise ValueError("low and high must be float!")

        return trial.suggest_float(name, low, high, log=True)

    else:
        raise ValueError("Invalid suggest_type!")


def tune_hydra_config(config: DictConfig, trial: optuna.trial.Trial) -> DictConfig:
    params = config.tuning_config.hyperparameters

    with open_dict(config):
        lr = params.get("lr", None)
        if lr is not None:
            suggest = get_optuna_suggest(trial, "lr", **lr)
            config.model_config.training_config.optimizer_params.lr = suggest

        weight_decay = params.get("weight_decay", None)
        if weight_decay is not None:
            suggest = get_optuna_suggest(trial, "weight_decay", **weight_decay)
            config.model_config.training_config.optimizer_params.weight_decay = suggest

    return config


def fake_trainer(config: DictConfig, trial: optuna.trial.Trial | None = None) -> float | None:
    if trial is not None:
        config = tune_hydra_config(config, trial)

    experiment_config = config.experiment_config
    experiment_config = set_run_name(experiment_config)

    dataset_config, model_config = config.dataset_config, config.model_config

    dataset_name = dataset_config.name

    if dataset_name not in ["toyPt", "seesawElectrons"]:
        raise NotImplementedError(f"Dataset {dataset_config.name} not implemented!")

    model_name = model_config.name

    if model_name not in ["numModel", "denModel", "ratioModel", "flowModel"]:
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

    model: NumDenClassifier | RatioClassifier | NormalizingFlow
    tracker: NumDenTracker | RatioTracker | FlowTracker

    use_flow_latent_space = dataset_config.use_flow_latent_space

    if use_flow_latent_space and model_name != "flowModel":
        flow_model = load_flow_model(config.model_config.flow_config)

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
        if load_checkpoint:
            try:
                load_ratio_model(model_config)
                logging.info("Ratio model is ready to be used.")
            except Exception as e:
                logging.error(f"Error loading model: {e}")

            return None

        tracker = RatioTracker(
            experiment_config,
            dataset_config,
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

    experiment_name = f"{experiment_config.experiment_name}{model_name[0].upper() + model_name[1:]}"

    if trial is not None:
        logging.info("[red]Using hyperparameter tunning!")
        experiment_name = f"sweep{experiment_name[0].upper() + experiment_name[1:]}"

    logging.info(f"[bold green]Starting experiment {experiment_name}")

    callbacks = get_callbacks(
        model_config.training_config,
        experiment_config.run_name,
        has_flow=use_flow_latent_space if model_name != "flowModel" else False,
    )

    if trial is not None:
        callbacks.append(PyTorchLightningPruningCallback(trial, monitor=config.tuning_config.monitor))

    logger = get_logger(experiment_name, experiment_config.run_name, experiment_config.save_dir)
    trainer = get_trainer(experiment_config, model_config.training_config, logger, callbacks)

    trainer.fit(model, dm)

    checkpoint_dir = model_config.training_config.model_save_path

    if use_flow_latent_space and model_name != "flowModel":
        rename = f"{model_config.training_config.model_name}_flow_latent_{experiment_config.run_name}_last.ckpt"
    else:
        rename = f"{model_config.training_config.model_name}_{experiment_config.run_name}_last.ckpt"

    try:
        os.rename(os.path.join(checkpoint_dir, "last.ckpt"), os.path.join(checkpoint_dir, rename))
        logging.info(f"Renamed last.ckpt to {rename}.")
    except FileNotFoundError:
        logging.info(f"No last.ckpt file found in {checkpoint_dir}. Skipping renaming.")

    logging.info("[green]Done! Returning model.")

    return trainer.callback_metrics["val_loss"].item()


@hydra.main(config_path="config/ml_config", config_name="training_config", version_base=None)
def main(config: DictConfig) -> float | None:
    reset_loggers()
    setup_logger(config.min_logging_level)

    tuning_config = config.get("tuning_config", None)

    if tuning_config is not None:
        pruner_name = tuning_config.pruning

        pruner: optuna.pruners.BasePruner

        if pruner_name is None:
            pruner = optuna.pruners.NopPruner()
        elif pruner_name == "median":
            pruner = optuna.pruners.MedianPruner()
        else:
            raise NotImplementedError(f"Pruner {pruner_name} not implemented!")

        study = optuna.create_study(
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
