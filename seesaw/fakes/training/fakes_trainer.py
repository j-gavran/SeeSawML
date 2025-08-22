import logging
import os
from typing import Any

import hydra
import lightning as L
import optuna
import torch
from lightning.pytorch import seed_everything
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from omegaconf import DictConfig
from optuna.integration import PyTorchLightningPruningCallback

from seesaw.dataset_utils.data_module import LightningHdf5DataModule
from seesaw.dataset_utils.hdf5_ml_dataloader import events_collate_fn
from seesaw.fakes.models.dre_classifiers import NumDenClassifier, RatioClassifier
from seesaw.fakes.models.pt_sliced_model import PtSlicedModel, load_pt_sliced_model
from seesaw.fakes.training.trackers import NumDenTracker, RatioTracker
from seesaw.fakes.utils import handle_fakes_dataset
from seesaw.models.tracker import Tracker
from seesaw.utils.helpers import setup_analysis_dirs
from seesaw.utils.loggers import log_hydra_config, setup_logger
from seesaw.utils.trainer_utils import get_callbacks, get_logger, get_trainer, set_run_name
from seesaw.utils.tuning import suggest_to_config


def get_fakes_data_module(dataset_conf: DictConfig, dataset_name: str, model_name: str) -> LightningHdf5DataModule:
    dataset_kwargs: dict[str, Any]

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
        use_data_in_ratio = dataset_conf.dataset_kwargs.use_data_in_ratio
        dataset_kwargs = {
            "use_data": True if use_data_in_ratio else False,
            "use_mc": False if use_data_in_ratio else True,
            "use_loose": True,
            "use_tight": True,
        }
    else:
        raise ValueError(f"Model {model_name} is not supported for dataset {dataset_name}!")

    feature_scaling_config = dataset_conf.get("feature_scaling", None)

    if feature_scaling_config is not None:
        feature_scaling_kwargs = {
            "scaler_type": feature_scaling_config.scaler_type,
            "scaler_path": feature_scaling_config.save_path,
            "scalers_extra_hash": str(dataset_conf.files),
        }
    else:
        logging.warning("Feature scaling is disabled!")
        feature_scaling_kwargs = {}

    dataset_kwargs = dataset_kwargs | feature_scaling_kwargs | dict(dataset_conf["dataset_kwargs"])
    dataset_kwargs["setup_func"] = handle_fakes_dataset

    pt_cut = dataset_conf.dataset_kwargs.get("pt_cut", None)
    if pt_cut is not None:
        dataset_kwargs["pt_cut"] = dict(pt_cut)

    dataloader_kwargs = dict(dataset_conf.dataloader_kwargs)

    dm_name = f"{dataset_name}{model_name[0].upper() + model_name[1:]}DataModule"
    logging.info(f"Setting up {dm_name}.")

    dm = LightningHdf5DataModule(
        dm_name,
        dataset_conf.files,
        dataset_conf.features,
        stage_split_piles=dataset_conf.stage_split_piles,
        shuffle=True,
        collate_fn=events_collate_fn,
        dataset_kwargs=dataset_kwargs,
        dataloader_kwargs=dataloader_kwargs,
    )

    return dm


def build_num_den_model(
    model_conf: DictConfig,
    dataset_conf: DictConfig,
    tracker: Tracker | None = None,
    run_name: str | None = None,
) -> NumDenClassifier:
    logging.info(f"Building {model_conf.name}.")

    return NumDenClassifier(
        dataset_conf,
        model_conf,
        model_conf.training_config,
        run_name=run_name,
        tracker=tracker,
    )


def load_num_den_model(model_conf: DictConfig) -> tuple[NumDenClassifier, str]:
    load_checkpoint = os.path.join(model_conf.training_config.model_save_path, model_conf.load_checkpoint)

    return NumDenClassifier.load_from_checkpoint(load_checkpoint), load_checkpoint


def build_ratio_model(
    model_conf: DictConfig,
    dataset_conf: DictConfig,
    tracker: Tracker | None = None,
    run_name: str | None = None,
) -> RatioClassifier:
    logging.info(f"Building {model_conf.name}.")

    num_conf, den_conf = model_conf.num_config, model_conf.den_config

    num_model, _ = load_num_den_model(num_conf)
    den_model, _ = load_num_den_model(den_conf)

    return RatioClassifier(
        dataset_conf,
        model_conf,
        model_conf.training_config,
        run_name=run_name,
        num_model=num_model,
        den_model=den_model,
        tracker=tracker,
    )


def load_ratio_model(conf: DictConfig) -> tuple[RatioClassifier | PtSlicedModel, str]:
    model_conf = conf.model_config

    if model_conf.get("load_checkpoint", None) is not None:
        load_checkpoint = os.path.join(model_conf.training_config.model_save_path, model_conf.load_checkpoint)
    elif model_conf.get("pt_sliced_model", None) is not None:
        return load_pt_sliced_model(conf), conf.model_config.pt_sliced_model.get("model_save_path", "none")
    else:
        raise ValueError("No checkpoint provided for ratio model!")

    accelerator = conf.experiment_config.accelerator
    if accelerator == "gpu":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(accelerator)

    loaded = torch.load(load_checkpoint, map_location=device, weights_only=False)
    state_dict, hyper_params = loaded["state_dict"], loaded["hyper_parameters"]

    loaded_features = set(hyper_params["dataset_conf"]["features"])
    config_features = set(conf.dataset_config.features)

    if loaded_features != config_features:
        raise ValueError(
            "Dataset features in the loaded model do not match the current dataset configuration! "
            f"Loaded: {loaded_features}, Current: {config_features}"
        )

    loaded_scaler_type = hyper_params["dataset_conf"]["feature_scaling"]["scaler_type"]
    config_scaler_type = conf.dataset_config.feature_scaling.scaler_type

    if loaded_scaler_type != config_scaler_type:
        raise ValueError(
            "Feature scaling type in the loaded model does not match the current dataset configuration! "
            f"Loaded: {loaded_scaler_type}, Current: {config_scaler_type}"
        )

    hyper_params["dataset_conf"] = conf.dataset_config
    hyper_params["model_conf"] = model_conf
    hyper_params["training_conf"] = model_conf.training_config

    model = RatioClassifier(**hyper_params)
    model.load_state_dict(state_dict)
    model.eval()

    return model, load_checkpoint


def fakes_trainer(config: DictConfig, trial: optuna.trial.Trial | None = None) -> float | None:
    setup_analysis_dirs(config)
    log_hydra_config(config)

    if trial is not None:
        config = suggest_to_config(config, trial)

    experiment_config = config.experiment_config
    experiment_config = set_run_name(experiment_config, config.model_config)

    dataset_config, model_config = config.dataset_config, config.model_config

    experiment_name = experiment_config.experiment_name
    dataset_name = dataset_config.name
    model_name = model_config.name

    load_checkpoint = model_config.load_checkpoint
    if load_checkpoint is not None:
        model_save_file = os.path.join(model_config.training_config.model_save_path, load_checkpoint)

        if not os.path.exists(model_save_file):
            logging.warning(f"Checkpoint {load_checkpoint} does not exist! Training from scratch.")
            load_checkpoint = None
        else:
            logging.info(f"Loading from checkpoint {load_checkpoint}.")

    model: L.LightningModule
    tracker: Tracker | None

    if model_name == "numModel" or model_name == "denModel":
        if load_checkpoint:
            try:
                load_num_den_model(model_config)
                logging.info("Num/den model is ready to be used.")
            except Exception as e:
                logging.error(f"Error loading model: {e}")

            return None

        if config.experiment_config.plot_metrics_n_epoch is None:
            tracker = None
        else:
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
            run_name=experiment_config.run_name,
        )

    elif model_name == "ratioModel":
        if load_checkpoint or model_config.get("pt_sliced_model", None) is not None:
            try:
                load_ratio_model(config)
                logging.info("Ratio model is ready to be used.")
            except Exception as e:
                logging.error(f"Error loading model: {e}")

            return None

        if config.experiment_config.plot_metrics_n_epoch is None:
            tracker = None
        else:
            tracker = RatioTracker(
                experiment_config,
                dataset_config,
                model_config,
                config.plotting_config,
                tracker_path=os.path.join(experiment_config.tracker_path, model_name),
            )

        model = build_ratio_model(model_config, dataset_config, tracker, run_name=experiment_config.run_name)

    else:
        raise NotImplementedError(f"Model {model_config.name} not implemented!")

    if trial is not None:
        logging.info("[red]Using hyperparameter tunning!")
        experiment_name = f"sweep{experiment_name[0].upper() + experiment_name[1:]}"

    logging.info(f"[bold green]Starting experiment: {experiment_name}.")

    callbacks = get_callbacks(
        model_config.training_config,
        experiment_config.run_name,
        monitor=model_config.training_config.monitor if trial is None else config.tuning_config.monitor,
        tqdm_refresh_rate=experiment_config.get("tqdm_refresh_rate", 100),
    )

    if trial is not None:
        callbacks.append(PyTorchLightningPruningCallback(trial, monitor=config.tuning_config.monitor))

    logger = get_logger(
        experiment_name,
        experiment_config.run_name,
        experiment_config.save_dir,
        comet_api_key=experiment_config.get("comet_api_key", None),
        comet_project_name=experiment_config.get("comet_project_name", None),
    )
    trainer = get_trainer(experiment_config, model_config.training_config, logger, callbacks)

    dm = get_fakes_data_module(dataset_config, dataset_name, model_name)

    trainer.fit(model, dm)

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
            lambda trial: fakes_trainer(config, trial),  # type: ignore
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
        fakes_trainer(config)

    return None


if __name__ == "__main__":
    main()
