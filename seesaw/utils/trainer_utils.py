import logging
import os
import time

import lightning as L
import torch
from lightning.pytorch.callbacks import ModelCheckpoint, TQDMProgressBar
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.callbacks.lr_monitor import LearningRateMonitor
from lightning.pytorch.loggers import CometLogger, Logger, MLFlowLogger
from omegaconf import DictConfig, open_dict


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


def get_callbacks(
    training_conf: DictConfig,
    run_name: str,
    monitor: str = "val_loss",
    has_flow: bool = False,
    tqdm_refresh_rate: int = 100,
) -> list[L.Callback]:

    logging.info(f"Monitoring {monitor} for early stopping and model checkpointing.")

    if has_flow:
        file_name = run_name + "_flow_" + "_{epoch}_{val_loss:.3f}"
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
        TQDMProgressBar(refresh_rate=tqdm_refresh_rate),
    ]
    return callbacks


def get_logger(
    experiemnt_name: str,
    run_name: str,
    save_dir: str,
    comet_api_key: str | None = None,
    comet_project_name: str | None = None,
) -> Logger:
    if comet_api_key is not None:
        logging.info("[green]Using Comet logger!")
        comet_logger = CometLogger(
            api_key=comet_api_key,
            project_name=comet_project_name,
            experiment_name=run_name,
        )
        setattr(comet_logger, "_run_name", run_name)
        return comet_logger
    else:
        logging.info("[green]Using MLFlow logger!")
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
    logger: Logger,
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
