import logging
import os
from typing import Any

import lightning as L
import lightning.fabric.utilities.distributed as dist
import mlflow
import torch
from f9columnar.ml.callbacks import DataModuleEpochHooks
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.callbacks.lr_monitor import LearningRateMonitor
from lightning.pytorch.loggers import CometLogger, Logger, MLFlowLogger
from lightning.pytorch.plugins.io import AsyncCheckpointIO
from lightning.pytorch.strategies import DDPStrategy
from mlflow.system_metrics.system_metrics_monitor import SystemMetricsMonitor
from omegaconf import DictConfig

from seesawml.training.ema import EMACallback, LitEMACallback
from seesawml.utils.helpers import log_device_info
from seesawml.utils.loggers import CustomRichProgressBar


def get_callbacks(
    training_conf: DictConfig,
    model_save_path: str,
    run_name: str,
    monitor: str = "val_metrics/loss",
    monitor_mode: str = "min",
    refresh_rate: int = 100,
) -> list[L.Callback]:
    logging.info(f"Monitoring {monitor_mode} {monitor} for early stopping and model checkpointing.")

    sanitized_monitor = monitor.replace("/", "_")
    file_name = run_name + "_epoch={epoch}_" + sanitized_monitor + "={" + monitor + ":.5f}"

    os.makedirs(model_save_path, exist_ok=True)

    extra_callbacks: list[L.Callback] = []

    ema_config = training_conf.get("ema", None)
    lit_ema_config = training_conf.get("lit_ema", None)
    if ema_config is not None and lit_ema_config is not None:
        raise ValueError("Set either 'ema' (custom EMACallback) or 'lit_ema' (Lightning EMAWeightAveraging), not both.")

    use_ema = ema_config is not None
    use_lit_ema = lit_ema_config is not None

    if use_ema:
        ema_decay = ema_config.get("decay", 0.9999)
        warmup_gamma = ema_config.get("warmup_gamma", 1.0)
        warmup_power = ema_config.get("warmup_power", 2.0 / 3.0)
        min_decay = ema_config.get("min_decay", 0.0)
        reset_at_step = ema_config.get("reset_at_step", None)
        decay_after_reset = ema_config.get("decay_after_reset", None)
        extra_callbacks.append(
            EMACallback(
                decay=ema_decay,
                warmup_gamma=warmup_gamma,
                warmup_power=warmup_power,
                min_decay=min_decay,
                reset_at_step=reset_at_step,
                decay_after_reset=decay_after_reset,
            )
        )
        logging.info(
            f"EMA callback enabled (decay={ema_decay}, "
            f"warmup_gamma={warmup_gamma}, warmup_power={warmup_power}, "
            f"min_decay={min_decay}, reset_at_step={reset_at_step}, "
            f"decay_after_reset={decay_after_reset})."
        )

    if use_lit_ema:
        lit_ema_decay = lit_ema_config.get("decay", 0.999)
        lit_ema_update_every_n_steps = lit_ema_config.get("update_every_n_steps", 1)
        lit_ema_update_starting_at_step = lit_ema_config.get("update_starting_at_step", None)
        lit_ema_update_starting_at_epoch = lit_ema_config.get("update_starting_at_epoch", None)
        lit_ema_device = lit_ema_config.get("device", None)
        lit_ema_use_buffers = lit_ema_config.get("use_buffers", True)
        extra_callbacks.append(
            LitEMACallback(
                device=lit_ema_device,
                use_buffers=lit_ema_use_buffers,
                decay=lit_ema_decay,
                update_every_n_steps=lit_ema_update_every_n_steps,
                update_starting_at_step=lit_ema_update_starting_at_step,
                update_starting_at_epoch=lit_ema_update_starting_at_epoch,
            )
        )
        logging.info(
            f"Lightning EMA callback enabled (decay={lit_ema_decay}, "
            f"update_every_n_steps={lit_ema_update_every_n_steps}, "
            f"update_starting_at_step={lit_ema_update_starting_at_step}, "
            f"update_starting_at_epoch={lit_ema_update_starting_at_epoch}, "
            f"device={lit_ema_device}, use_buffers={lit_ema_use_buffers})."
        )

    save_weights_only = bool(training_conf.get("save_weights_only", False))
    if save_weights_only and use_ema:
        logging.warning(
            "save_weights_only=True with EMA enabled: EMACallback state (shadow weights, "
            "step counter) will NOT be persisted - resumed runs will reinitialize EMA from "
            "the loaded model parameters."
        )

    callbacks: list[L.Callback] = [
        DataModuleEpochHooks(),  # make sure set epoch hooks run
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
            auto_insert_metric_name=False,
            save_weights_only=save_weights_only,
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


def start_mlflow_system_metrics_monitor(
    mlf_logger: MLFlowLogger,
    sampling_interval: float = 10.0,
    samples_before_logging: int = 1,
) -> None:
    mlflow.enable_system_metrics_logging()
    mlflow.set_system_metrics_sampling_interval(sampling_interval)
    mlflow.set_system_metrics_samples_before_logging(samples_before_logging)

    _ = mlf_logger.experiment  # force lazy run creation so run_id is populated
    run_id = mlf_logger.run_id
    if run_id is None:
        logging.warning("MLflow run_id is None after experiment access. System metrics not started.")
        return None

    monitor = SystemMetricsMonitor(
        run_id,
        sampling_interval=sampling_interval,
        samples_before_logging=samples_before_logging,
        tracking_uri=mlf_logger._tracking_uri,
    )
    monitor.start()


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

        start_mlflow_system_metrics_monitor(mlf_logger)

        return mlf_logger


_int_avg_patch_applied = False


def _patch_ddp_integer_avg() -> None:
    """Cast integer tensors to float before a mean/avg all-reduce, which NCCL `ReduceOp.AVG` rejects."""
    global _int_avg_patch_applied
    if _int_avg_patch_applied:
        return

    _orig_sync_ddp = dist._sync_ddp

    def _sync_ddp_int_safe(result: Any, *args: Any, **kwargs: Any) -> Any:
        reduce_op = kwargs.get("reduce_op", args[1] if len(args) > 1 else None)
        is_avg = isinstance(reduce_op, str) and reduce_op.lower() in ("avg", "mean")
        if is_avg and isinstance(result, torch.Tensor) and not torch.is_floating_point(result):
            result = result.float()

        return _orig_sync_ddp(result, *args, **kwargs)

    dist._sync_ddp = _sync_ddp_int_safe
    _int_avg_patch_applied = True
    logging.info("Patched lightning._sync_ddp to handle integer mean/avg all-reduce under NCCL.")


def _resolve_strategy(experiment_conf: Any) -> Any:
    """Resolve the Lightning strategy."""
    strategy = experiment_conf.get("strategy", "auto")
    if not _is_distributed_run(experiment_conf):
        return strategy

    acc = str(experiment_conf.accelerator).lower()
    if acc not in ("gpu", "cuda") and not (acc == "auto" and torch.cuda.is_available()):
        return strategy  # CPU runs already use a CPU-capable backend (gloo)

    strat = str(strategy).lower()
    if strat != "auto" and not strat.startswith("ddp"):
        return strategy  # respect explicit non-DDP strategies (deepspeed, fsdp, ...)

    _patch_ddp_integer_avg()

    logging.info("Using DDPStrategy with process_group_backend='cuda:nccl,cpu:gloo'.")
    return DDPStrategy(
        process_group_backend="cuda:nccl,cpu:gloo",
        find_unused_parameters=bool(experiment_conf.get("find_unused_parameters", False)),
    )


def _available_device_count(experiment_conf: Any) -> int:
    """Number of devices `devices='auto'`/`-1` would actually claim."""
    acc = str(experiment_conf.get("accelerator", "auto")).lower()
    if acc in ("gpu", "cuda"):
        return torch.cuda.device_count()

    if acc == "auto":
        return torch.cuda.device_count() if torch.cuda.is_available() else 1

    return 1


def _is_distributed_run(experiment_conf: Any) -> bool:
    """Best-effort check for whether the run spawns more than one process."""
    if int(experiment_conf.get("num_nodes", 1)) > 1:
        return True

    strategy = str(experiment_conf.get("strategy", "auto")).lower()
    if any(tag in strategy for tag in ("ddp", "fsdp", "deepspeed")):
        return True

    devices = experiment_conf.devices
    if isinstance(devices, bool):
        return False

    if isinstance(devices, int):
        return devices != 1  # -1 (all) or >1 are multi-process

    if not isinstance(devices, str):
        # list / tuple / OmegaConf ListConfig of device ids
        try:
            return len(devices) > 1
        except TypeError:
            return True

    dev_str = devices.strip().lower().replace(" ", "").strip("[]")
    if dev_str in ("0", "1"):
        return False

    if "," in dev_str:
        return len([x for x in dev_str.split(",") if x]) > 1

    if dev_str.isdigit():
        return int(dev_str) > 1  # a bare count like '2'

    return _available_device_count(experiment_conf) > 1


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
    log_device_info()

    precision = experiment_conf.get("precision", "32-true")

    float32_matmul_precision = experiment_conf.get("float32_matmul_precision", "high")
    torch.set_float32_matmul_precision(float32_matmul_precision)

    # user override from config takes priority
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

    # `experiment_config.profiler` (optional) selects a Lightning profiler:
    #   - "simple"   per-action wallclock summary (recommended for first cut)
    #   - "advanced" per-function cProfile dump
    #   - "pytorch"  PyTorch profiler (CUDA + CPU traces)
    #   - null/none  no profiling (default)
    profiler = experiment_conf.get("profiler", None)
    if profiler is not None and str(profiler).lower() in ("none", "null", ""):
        profiler = None

    plugins: list = []
    if bool(experiment_conf.get("async_checkpointing", True)):
        if _is_distributed_run(experiment_conf):
            logging.info("Distributed run detected - disabling AsyncCheckpointIO (unsafe under DDP).")
        else:
            logging.info("Enabling AsyncCheckpointIO (checkpoint writes happen on a background thread).")
            plugins.append(AsyncCheckpointIO())

    trainer = L.Trainer(
        max_epochs=training_conf.max_epochs,
        accelerator=experiment_conf.accelerator,
        devices=experiment_conf.devices,
        strategy=_resolve_strategy(experiment_conf),
        num_nodes=experiment_conf.get("num_nodes", 1),
        sync_batchnorm=experiment_conf.get("sync_batchnorm", False),
        use_distributed_sampler=False,
        check_val_every_n_epoch=check_val_every_n_epoch,
        log_every_n_steps=experiment_conf.log_every_n_steps,
        num_sanity_val_steps=experiment_conf.num_sanity_val_steps,
        val_check_interval=val_check_interval,
        logger=logger,
        callbacks=callbacks,
        plugins=plugins or None,
        precision=precision,
        gradient_clip_val=training_conf.get("gradient_clip_val", None),
        accumulate_grad_batches=training_conf.get("accumulate_grad_batches", 1),
        limit_train_batches=experiment_conf.get("limit_train_batches", None),
        limit_val_batches=experiment_conf.get("limit_val_batches", None),
        profiler=profiler,
    )

    root_logger.handlers = saved_handlers
    root_logger.setLevel(saved_level)

    return trainer
