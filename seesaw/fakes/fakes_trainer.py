import logging
import os
import time

import hydra
import lightning as L
import torch
from f9ml.training.trackers import Tracker
from f9ml.utils.loggers import setup_logger
from lightning.pytorch.callbacks import ModelCheckpoint, TQDMProgressBar
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.callbacks.lr_monitor import LearningRateMonitor
from lightning.pytorch.loggers import MLFlowLogger
from omegaconf import DictConfig, open_dict

from seesaw.fakes.data_modules import SeesawHdf5DataModule
from seesaw.fakes.models.fake_nets import DenNumClassifier, RatioClassifier
from seesaw.fakes.toys.toy_data_module import ToyNpDataModule
from seesaw.fakes.trackers import NumDenTracker


def get_callbacks(training_conf: DictConfig, run_name: str) -> list[L.Callback]:
    filename = training_conf["model_file_name"] + "-" + run_name + "-{epoch}-{val_loss:.3f}"

    callbacks = [
        LearningRateMonitor(logging_interval="step"),
        EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=(
                training_conf["max_epochs"]
                if training_conf["early_stop_patience"] is None
                else training_conf["early_stop_patience"]
            ),
        ),
        ModelCheckpoint(
            dirpath=training_conf["model_save_path"],
            filename=filename,
            save_weights_only=True,
            mode="min",
            monitor="val_loss",
            save_top_k=1,
        ),
        TQDMProgressBar(refresh_rate=10),
    ]
    return callbacks


def get_logger(experiemnt_name: str, run_name: str) -> MLFlowLogger:
    mlf_logger = MLFlowLogger(
        experiment_name=experiemnt_name,
        run_name=run_name,
        save_dir="./mlruns",
        log_model=False,
    )
    return mlf_logger


def get_trainer(
    experiment_conf: DictConfig,
    training_conf: DictConfig,
    logger: MLFlowLogger,
    callbacks: list[L.Callback],
) -> L.Trainer:

    precision = str(experiment_conf.get("precision", "32-true"))

    if "32" in precision:
        float32_matmul_precision = experiment_conf.get("float32_matmul_precision", "high")
        torch.set_float32_matmul_precision(float32_matmul_precision)

    trainer = L.Trainer(
        max_epochs=training_conf["max_epochs"],
        accelerator=experiment_conf["accelerator"],
        devices=experiment_conf["devices"],
        check_val_every_n_epoch=experiment_conf["check_eval_n_epoch"],
        log_every_n_steps=experiment_conf["log_every_n_steps"],
        num_sanity_val_steps=experiment_conf["num_sanity_val_steps"],
        logger=logger,
        callbacks=callbacks,
        precision=experiment_conf.get("precision", "32-true"),
    )
    return trainer


def get_num_den_models(
    dataset_conf: DictConfig,
    num_den_conf: DictConfig,
    num_tracker: Tracker | None = None,
    den_tracker: Tracker | None = None,
) -> tuple[dict[str, DenNumClassifier], bool, bool]:
    num_model_save_path = num_den_conf["num_training"]["training_config"]["model_save_path"]
    den_model_save_path = num_den_conf["den_training"]["training_config"]["model_save_path"]

    num_model_file_name = num_den_conf["num_training"]["training_config"]["model_file_name"]
    den_model_file_name = num_den_conf["den_training"]["training_config"]["model_file_name"]

    os.makedirs(num_model_save_path, exist_ok=True)
    os.makedirs(den_model_save_path, exist_ok=True)

    if os.path.exists(num_model_save_path + num_model_file_name):
        num_model_load = True
    else:
        num_model_load = False

    if os.path.exists(den_model_save_path + den_model_file_name):
        den_model_load = True
    else:
        den_model_load = False

    num_den_model: dict[str, DenNumClassifier] = {}
    for k in ["num", "den"]:
        if k == "num":
            num_den_model[k] = DenNumClassifier(
                dataset_conf=dataset_conf,
                model_conf=num_den_conf["num_training"]["model_config"],
                training_conf=num_den_conf["num_training"]["training_config"],
                tracker=num_tracker,
            )

            if num_model_load:
                num_den_model[k].load_from_checkpoint(num_model_save_path)
        else:
            num_den_model[k] = DenNumClassifier(
                dataset_conf=dataset_conf,
                model_conf=num_den_conf["den_training"]["model_config"],
                training_conf=num_den_conf["den_training"]["training_config"],
                tracker=den_tracker,
            )

            if den_model_load:
                num_den_model[k].load_from_checkpoint(den_model_save_path)

    return num_den_model, num_model_load, den_model_load


def num_den_trainer(
    experiment_conf: DictConfig,
    dataset_conf: DictConfig,
    num_den_conf: DictConfig,
    disable_trackers: bool = False,
) -> dict[str, DenNumClassifier]:
    run_name = time.asctime(time.localtime())
    run_name = run_name.replace(" ", "_").replace(":", "_")

    with open_dict(experiment_conf):
        experiment_conf["run_name"] = run_name

    if not disable_trackers:
        num_tracker = NumDenTracker(
            experiment_conf,
            dataset_conf,
            num_den_conf["plotting_config"],
            os.path.join(experiment_conf["tracker_path"], "numerator"),
            "num",
        )
        den_tracker = NumDenTracker(
            experiment_conf,
            dataset_conf,
            num_den_conf["plotting_config"],
            os.path.join(experiment_conf["tracker_path"], "denominator"),
            "den",
        )
    else:
        num_tracker, den_tracker = None, None

    num_den_model, num_model_load, den_model_load = get_num_den_models(
        dataset_conf, num_den_conf, num_tracker, den_tracker
    )

    num_den_dataset = {
        "num": {
            "use_data": True,
            "use_mc": True,
            "use_loose": False,
            "use_tight": True,
            "data_label": dataset_conf["dataset_kwargs"]["data_label"],
            "mc_label": dataset_conf["dataset_kwargs"]["mc_label"],
        },
        "den": {
            "use_data": True,
            "use_mc": True,
            "use_loose": True,
            "use_tight": False,
            "data_label": dataset_conf["dataset_kwargs"]["data_label"],
            "mc_label": dataset_conf["dataset_kwargs"]["mc_label"],
        },
    }

    use_toy_dataset = True if "toy" in dataset_conf["name"].lower() else False

    if use_toy_dataset:
        num_den_dataset["num"]["train_split"] = dataset_conf["dataset_kwargs"]["train_split"]
        num_den_dataset["num"]["val_split"] = dataset_conf["dataset_kwargs"]["val_split"]

        standard_norm = num_den_conf["num_training"]["training_config"].get("standard_norm", False)
        num_den_dataset["num"]["standard_norm"] = standard_norm

        minmax_norm = num_den_conf["num_training"]["training_config"].get("minmax_norm", False)
        num_den_dataset["num"]["minmax_norm"] = minmax_norm

        num_den_dataset["den"]["train_split"] = dataset_conf["dataset_kwargs"]["train_split"]
        num_den_dataset["den"]["val_split"] = dataset_conf["dataset_kwargs"]["val_split"]

        standard_norm = num_den_conf["den_training"]["training_config"].get("standard_norm", False)
        num_den_dataset["den"]["standard_norm"] = standard_norm

        minmax_norm = num_den_conf["den_training"]["training_config"].get("minmax_norm", False)
        num_den_dataset["den"]["minmax_norm"] = minmax_norm

    dm: ToyNpDataModule | SeesawHdf5DataModule

    num_den_dm = {}
    for k, dataset_kwargs in num_den_dataset.items():
        if k == "num" and num_model_load:
            continue

        if k == "den" and den_model_load:
            continue

        if use_toy_dataset:
            dm = ToyNpDataModule(
                f"{dataset_conf['name']}Numerator" if k == "num" else f"{dataset_conf['name']}Denominator",
                data_file=dataset_conf["data_file"],
                mc_file=dataset_conf["mc_file"],
                num_workers=dataset_conf["num_workers"],
                dataset_kwargs=dataset_kwargs,
                dataloader_kwargs=dict(num_den_conf["dataloader_config"])
                | {"batch_size": num_den_conf["training_config"]["batch_size"]},
            )
        else:
            dm = SeesawHdf5DataModule(
                f"{dataset_conf['name']}Numerator" if k == "num" else f"{dataset_conf['name']}Denominator",
                files=dataset_conf["files"],
                batch_size=num_den_conf["training_config"]["batch_size"],
                split_n_piles=dataset_conf["split_n_piles"],
                num_workers=dataset_conf["num_workers"],
                column_names=dataset_conf["column_names"],
                column_names_rescale=dataset_conf.get("column_names_rescale", None),
                categ_columns=dataset_conf.get("categ_columns", None),
                dataset_kwargs=dataset_kwargs,
                dataloader_kwargs=num_den_conf["dataloader_config"],
            )

        num_den_dm[k] = dm

    num_den_trainer = {}
    for k in ["num", "den"]:
        if k == "num" and num_model_load:
            continue

        if k == "den" and den_model_load:
            continue

        if k == "num":
            training_conf = num_den_conf["num_training"]["training_config"]
            experiment_name = "numeratorTraining"
        else:
            training_conf = num_den_conf["den_training"]["training_config"]
            experiment_name = "denominatorTraining"

        callbacks = get_callbacks(training_conf, run_name)
        logger = get_logger(experiment_name, run_name)
        trainer = get_trainer(experiment_conf, training_conf, logger, callbacks)

        num_den_trainer[k] = trainer

    for k, trainer in num_den_trainer.items():
        if k == "num":
            dm = num_den_dm["num"]
            model = num_den_model["num"]
        else:
            dm = num_den_dm["den"]
            model = num_den_model["den"]

        logging.info(f"Training {k} model!")
        trainer.fit(model, dm)

    return num_den_model


@hydra.main(config_path="config/", config_name="ml_config", version_base=None)
def fake_trainer(config: DictConfig):
    logger = logging.getLogger()

    while logger.hasHandlers():
        logger.removeHandler(logger.handlers[0])

    setup_logger(config["min_logging_level"])

    train_num_den, train_ratio = config["train_num_den"], config["train_ratio"]

    experiment_conf = config["experiment_config"]

    num_den_conf = config["num_den_config"]
    ratio_conf = config["ratio_config"]

    L.seed_everything(experiment_conf["seed"], workers=True)

    use_toy_dataset = config["use_toy_dataset"]

    if use_toy_dataset:
        dataset_conf = config["toy_dataset_config"]
    else:
        dataset_conf = config["dataset_config"]

    if train_num_den:
        num_den_model_dct = num_den_trainer(
            experiment_conf,
            dataset_conf,
            num_den_conf,
            disable_trackers=False,
        )
    else:
        num_den_model_dct, _, _ = get_num_den_models(
            dataset_conf,
            num_den_conf,
        )


if __name__ == "__main__":
    # terminal command to track training: mlflow ui
    fake_trainer()
