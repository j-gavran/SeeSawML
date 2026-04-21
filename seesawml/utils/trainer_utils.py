import logging
import os
import time

import lightning as L
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.callbacks.lr_monitor import LearningRateMonitor
from lightning.pytorch.loggers import CometLogger, Logger, MLFlowLogger
from omegaconf import DictConfig, open_dict

from seesawml.models.ema import EMACallback, ScheduleFreeCallback
from seesawml.utils.loggers import CustomRichProgressBar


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


def _is_schedule_free_optimizer_name(optimizer_name: str) -> bool:
    """Check if an optimizer name corresponds to a schedule-free optimizer."""
    return optimizer_name.lower().replace("_", "").startswith("schedulefree")


def get_callbacks(
    training_conf: DictConfig,
    run_name: str,
    monitor: str = "val_loss",
    monitor_mode: str = "min",
    refresh_rate: int = 100,
) -> list[L.Callback]:
    logging.info(f"Monitoring {monitor_mode} {monitor} for early stopping and model checkpointing.")

    file_name = run_name + "_{epoch}_{val_loss:.3f}"

    model_save_path = training_conf.model_save_path

    os.makedirs(model_save_path, exist_ok=True)

    # --- EMA and Schedule-Free callbacks ---
    extra_callbacks: list[L.Callback] = []

    ema_config = training_conf.get("ema", None)
    use_ema = ema_config is not None and ema_config.get("enabled", False)

    optimizer_name = training_conf.optimizer.optimizer_name
    use_schedule_free = _is_schedule_free_optimizer_name(optimizer_name)

    if use_ema and use_schedule_free:
        raise ValueError(
            f"EMA and schedule-free optimizer '{optimizer_name}' cannot be used together. "
            "Schedule-free already performs internal weight averaging via its eval() mode."
        )

    if use_ema:
        ema_decay = ema_config.get("decay", 0.9999)
        warmup_gamma = ema_config.get("warmup_gamma", 1.0)
        warmup_power = ema_config.get("warmup_power", 2.0 / 3.0)
        min_decay = ema_config.get("min_decay", 0.0)
        extra_callbacks.append(
            EMACallback(
                decay=ema_decay,
                warmup_gamma=warmup_gamma,
                warmup_power=warmup_power,
                min_decay=min_decay,
            )
        )
        logging.info(
            f"EMA callback enabled (decay={ema_decay}, "
            f"warmup_gamma={warmup_gamma}, warmup_power={warmup_power}, min_decay={min_decay})."
        )

    if use_schedule_free:
        extra_callbacks.append(ScheduleFreeCallback())
        logging.info(f"Schedule-free callback enabled for '{optimizer_name}'.")

    # NOTE on callback ordering: Lightning reorders callbacks internally,
    # placing Checkpoint subclasses (ModelCheckpoint) last. EMA/ScheduleFree
    # callbacks handle this via on_save_checkpoint: they replace the captured
    # state_dict with averaged weights regardless of hook firing order.
    # save_weights_only must be False when EMA/ScheduleFree is active so that
    # on_save_checkpoint fires and callback state is persisted.
    needs_callback_state = use_ema or use_schedule_free
    callbacks: list[L.Callback] = [
        LearningRateMonitor(logging_interval="step"),
        EarlyStopping(
            monitor=monitor,
            mode=monitor_mode,
            patience=(
                training_conf.max_epochs
                if training_conf.early_stop_patience is None
                else training_conf.early_stop_patience
            ),
        ),
        ModelCheckpoint(
            dirpath=model_save_path,
            filename=file_name,
            save_weights_only=not needs_callback_state,
            mode=monitor_mode,
            monitor=monitor,
            save_top_k=training_conf.get("save_top_k", 3),
            save_last=True,
        ),
        CustomRichProgressBar(refresh_rate=refresh_rate),
        *extra_callbacks,
    ]
    return callbacks


def disable_mlflow_tracking() -> None:
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    os.environ["DO_NOT_TRACK"] = "true"


def get_logger(
    experiment_name: str,
    run_name: str,
    save_dir: str,
    comet_api_key: str | None = None,
    comet_project_name: str | None = None,
    mlflow_tracking_uri: str | None = None,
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
        logging.info("[green]Using MLflow logger!")
        disable_mlflow_tracking()

        os.makedirs(save_dir, exist_ok=True)

        if mlflow_tracking_uri is None:
            mlflow_tracking_uri = f"sqlite:///{save_dir}/mlflow.sqlite"

        root_logger = logging.getLogger()
        saved_handlers = root_logger.handlers.copy()
        saved_level = root_logger.level

        logging.disable(logging.INFO)

        mlf_logger = MLFlowLogger(
            experiment_name=experiment_name,
            run_name=run_name,
            tracking_uri=mlflow_tracking_uri,
            artifact_location=save_dir,
            log_model=False,
        )

        logging.disable(logging.NOTSET)

        root_logger.handlers = saved_handlers
        root_logger.setLevel(saved_level)

        return mlf_logger


def get_trainer(
    experiment_conf: DictConfig,
    training_conf: DictConfig,
    logger: Logger,
    callbacks: list[L.Callback],
    val_check_interval: int | float | None = None,
) -> L.Trainer:
    """Set up the PyTorch Lightning trainer.

    See: https://lightning.ai/docs/pytorch/stable/common/trainer.html#trainer-class-api

    """
    precision = experiment_conf.get("precision", "32-true")

    float32_matmul_precision = experiment_conf.get("float32_matmul_precision", "high")
    torch.set_float32_matmul_precision(float32_matmul_precision)

    # user override from config takes priority, then the programmatic argument (e.g. T_0)
    config_val_check_interval = experiment_conf.get("val_check_interval", None)
    if config_val_check_interval is not None:
        val_check_interval = config_val_check_interval

    if val_check_interval is None:
        check_val_every_n_epoch = experiment_conf.check_eval_n_epoch
    else:
        logging.info(f"Setting val_check_interval to {val_check_interval}.")
        check_val_every_n_epoch = None

    root_logger = logging.getLogger()
    saved_handlers = root_logger.handlers.copy()
    saved_level = root_logger.level

    logging.getLogger("lightning.pytorch.accelerators.cuda").setLevel(logging.WARNING)

    trainer = L.Trainer(
        max_epochs=training_conf.max_epochs,
        accelerator=experiment_conf.accelerator,
        devices=experiment_conf.devices,
        check_val_every_n_epoch=check_val_every_n_epoch,
        log_every_n_steps=experiment_conf.log_every_n_steps,
        num_sanity_val_steps=experiment_conf.num_sanity_val_steps,
        val_check_interval=val_check_interval,
        logger=logger,
        callbacks=callbacks,
        precision=precision,
        gradient_clip_val=training_conf.get("gradient_clip_val", None),
        limit_val_batches=experiment_conf.get("limit_val_batches", None),
    )

    root_logger.handlers = saved_handlers
    root_logger.setLevel(saved_level)

    return trainer
