import json
import os
from datetime import timedelta
from pathlib import Path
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
from lightning.pytorch.loggers.logger import DummyLogger
from lightning.pytorch.plugins.io import AsyncCheckpointIO
from lightning.pytorch.strategies import DDPStrategy
from lightning.pytorch.utilities import rank_zero_only
from mlflow.system_metrics.system_metrics_monitor import SystemMetricsMonitor
from omegaconf import DictConfig

from seesawml.training.ema import EMACallback
from seesawml.training.lr_plateau import LRPlateauTrigger
from seesawml.training.model_summary import FilteredModelSummary
from seesawml.utils.helpers import log_device_info
from seesawml.utils.logging import logger
from seesawml.utils.logging.progress_bar import CustomRichProgressBar


class PeriodicCheckpoint(ModelCheckpoint):
    """A `ModelCheckpoint` that looks at the clock only every `log_every_n_steps` steps.

    With several GPUs, all ranks wait for the answer of rank zero whenever it does.
    """

    def on_train_batch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        if self._train_time_interval is None or trainer.global_step % trainer.log_every_n_steps == 0:  # type: ignore[attr-defined]
            super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)


def _build_periodic_checkpoint(
    model_save_path: str,
    every_n_train_steps: int | None,
    train_time_interval_minutes: float | None,
) -> ModelCheckpoint | None:
    """A second ModelCheckpoint that refreshes `last.ckpt` on a step or wall-clock."""
    if every_n_train_steps is None and train_time_interval_minutes is None:
        return None

    if every_n_train_steps is not None and train_time_interval_minutes is not None:
        raise ValueError(
            "Set only one of `every_n_train_steps` or `train_time_interval_minutes` for periodic checkpointing."
        )

    train_time_interval = (
        timedelta(minutes=float(train_time_interval_minutes)) if train_time_interval_minutes is not None else None
    )
    ref = (
        f"every {every_n_train_steps} steps"
        if every_n_train_steps is not None
        else f"every {train_time_interval_minutes} min"
    )
    logger.info(f"Periodic checkpoint enabled: refreshing last.ckpt {ref} (full state).")

    return PeriodicCheckpoint(
        dirpath=model_save_path,
        save_top_k=0,  # rolling last.ckpt only - no monitored top-k, so no "metric not found" path
        save_last=True,
        save_weights_only=False,  # resuming needs optimizer/scheduler state
        every_n_train_steps=every_n_train_steps,
        train_time_interval=train_time_interval,
    )


def get_callbacks(
    training_conf: DictConfig,
    model_save_path: str,
    run_name: str,
    monitor: str = "val_metrics/loss",
    monitor_mode: str = "min",
    refresh_rate: int = 10,
    epoch_progress_bar: bool = False,
) -> list[L.Callback]:
    logger.info(f"Monitoring {monitor_mode} {monitor} for early stopping and model checkpointing.")

    sanitized_monitor = monitor.replace("/", "_")
    # `step` is in the name because the manual WSD cooldown run needs the exact global step
    file_name = run_name + "_epoch={epoch}_step={step}_" + sanitized_monitor + "={" + monitor + ":.5f}"

    os.makedirs(model_save_path, exist_ok=True)

    extra_callbacks: list[L.Callback] = []

    ema_config = training_conf.get("ema", None)
    use_ema = ema_config is not None

    if use_ema:
        logger.info("EMA callback enabled.")
        extra_callbacks.append(
            EMACallback(
                average=str(ema_config.get("average", "ema")),
                decay=ema_config.get("decay", None),
                window_steps=ema_config.get("window_steps", None),
                start_at_step=ema_config.get("start_at_step", None),
                tasks=ema_config.get("tasks", None),
                until_decay=bool(ema_config.get("until_decay", False)),
            )
        )

    save_weights_only = bool(training_conf.get("save_weights_only", False))
    if save_weights_only and use_ema:
        logger.warning(
            "save_weights_only=True with EMA enabled: the averaged weights are not persisted, "
            "a resumed run restarts the average from the loaded weights."
        )

    write_last = bool(training_conf.get("save_last", False))

    # optional second checkpoint that keeps `last.ckpt` fresh on a step/time
    periodic_conf = training_conf.get("periodic_checkpointing", None) or {}
    periodic_checkpoint = _build_periodic_checkpoint(
        model_save_path=model_save_path,
        every_n_train_steps=periodic_conf.get("every_n_train_steps", None),
        train_time_interval_minutes=periodic_conf.get("train_time_interval_minutes", None),
    )

    plateau_conf = training_conf.get("lr_plateau", None)
    if plateau_conf is not None:
        extra_callbacks.append(
            LRPlateauTrigger(
                mode=str(plateau_conf.get("mode", "cooldown")),
                monitor=str(plateau_conf.get("monitor", "val_metrics/loss")),
                monitor_mode=str(plateau_conf.get("monitor_mode", "min")),
                patience=int(plateau_conf.get("patience", 3)),
                min_delta=float(plateau_conf.get("min_delta", 0.0)),
                factor=float(plateau_conf.get("factor", 0.3)),
                min_lr=float(plateau_conf.get("min_lr", 1e-6)),
            )
        )
        logger.info(f"LR plateau trigger enabled (mode={plateau_conf.get('mode', 'cooldown')}).")

    # `null` patience means the run has no fixed length, so nothing should stop it early.
    early_stop_patience = training_conf.get("early_stop_patience", None)
    early_stopping: list[L.Callback] = []
    if early_stop_patience is None:
        logger.info("early_stop_patience is null: early stopping disabled.")
    else:
        min_delta = float(training_conf.get("early_stop_min_delta", 0.0))
        if min_delta < 0.0:
            raise ValueError(f"early_stop_min_delta must be >= 0, got {min_delta}.")

        early_stopping.append(
            EarlyStopping(monitor=monitor, mode=monitor_mode, patience=int(early_stop_patience), min_delta=min_delta)
        )

    callbacks: list[L.Callback] = [
        DataModuleEpochHooks(),  # make sure set epoch hooks run
        LearningRateMonitor(logging_interval="step"),
        *early_stopping,
        ModelCheckpoint(
            dirpath=model_save_path,
            filename=file_name,
            auto_insert_metric_name=False,
            save_weights_only=save_weights_only,
            mode=monitor_mode,
            monitor=monitor,
            save_top_k=training_conf.get("save_top_k", 3),
            save_last=write_last and periodic_checkpoint is None,
        ),
        CustomRichProgressBar(refresh_rate=refresh_rate, epoch_progress_bar=epoch_progress_bar),
        FilteredModelSummary(max_depth=3),
        *extra_callbacks,
    ]

    if periodic_checkpoint is not None:
        callbacks.append(periodic_checkpoint)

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
        logger.warning("MLflow run_id is None after experiment access. System metrics not started.")
        return None

    monitor = SystemMetricsMonitor(
        run_id,
        sampling_interval=sampling_interval,
        samples_before_logging=samples_before_logging,
        tracking_uri=mlf_logger._tracking_uri,
    )
    monitor.start()


def _load_logger_state(path: Path | None) -> dict[str, str]:
    """Read the persisted logger ids (mlflow run / comet experiment) for resuming, or `{}`."""
    if path is None or not path.exists():
        return {}

    try:
        state = json.loads(path.read_text())
        return state if isinstance(state, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _save_logger_state(path: Path | None, updates: dict[str, str | None]) -> None:
    """Merge `updates` into the persisted logger-id file so later runs can resume the it."""
    if path is None:
        return None

    state = _load_logger_state(path)
    state.update({k: v for k, v in updates.items() if v is not None})

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state, indent=2))
    except OSError as exc:
        logger.warning(f"Could not persist logger state to {path}: {exc}")


def get_logger(
    experiment_name: str,
    run_name: str,
    save_dir: str,
    comet_api_key: str | None = None,
    comet_project_name: str | None = None,
    mlflow_tracking_uri: str | None = None,
    resume_state_path: Path | None = None,
) -> Logger:
    # only rank 0 logs, the others would create the same database and write the same ids at the same time
    if rank_zero_only.rank > 0:  # type: ignore[attr-defined]
        return DummyLogger()

    state = _load_logger_state(resume_state_path)

    if comet_api_key is not None:
        logger.opt(colors=True).info("<green>Using Comet logger!</green>")
        experiment_key = state.get("comet_experiment_key", None)
        comet_logger = CometLogger(
            api_key=comet_api_key,
            project_name=comet_project_name,
            experiment_name=run_name,
            experiment_key=experiment_key,
            mode="get_or_create" if experiment_key else None,
        )
        setattr(comet_logger, "_run_name", run_name)
        _save_logger_state(resume_state_path, {"comet_experiment_key": comet_logger.experiment.get_key()})

        return comet_logger
    else:
        logger.opt(colors=True).info("<green>Using MLflow logger!</green>")
        disable_mlflow_tracking()

        os.makedirs(save_dir, exist_ok=True)

        if mlflow_tracking_uri is None:
            mlflow_tracking_uri = f"sqlite:///{save_dir}/mlflow.sqlite"

        mlf_logger = MLFlowLogger(
            experiment_name=experiment_name,
            run_name=run_name,
            tracking_uri=mlflow_tracking_uri,
            artifact_location=save_dir,
            log_model=False,
            run_id=state.get("mlflow_run_id"),
        )

        _ = mlf_logger.experiment  # force the run to start so run_id is populated
        _save_logger_state(resume_state_path, {"mlflow_run_id": mlf_logger.run_id})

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
    logger.info("Patched lightning._sync_ddp to handle integer mean/avg all-reduce under NCCL.")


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

    logger.info("Using DDPStrategy with process_group_backend='cuda:nccl,cpu:gloo'.")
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


def _parse_device_indices(devices: Any, count: int) -> list[int]:
    """Parse an `experiment_config.devices` value into explicit CUDA indices.

    Mirrors Lightning's `devices` shapes: `auto`/`-1` claim all visible devices,
    a bare int `K` claims the first `K`, an explicit list/`"0,2"` string claims
    exactly those indices. Indices are logical (post-`CUDA_VISIBLE_DEVICES`).
    """
    if isinstance(devices, bool):
        return [0]

    if isinstance(devices, int):
        if devices == -1:
            return list(range(count))
        return list(range(min(devices, count)))

    if isinstance(devices, str):
        token = devices.strip().lower().replace(" ", "").strip("[]")
        if token in ("auto", "-1", ""):
            return list(range(count))

        if "," in token:
            return [int(x) for x in token.split(",") if x]

        if token.isdigit():
            return list(range(min(int(token), count)))

        return list(range(count))

    # list / tuple / OmegaConf ListConfig of device ids
    return [int(x) for x in devices]


def resolve_device_list(experiment_conf: Any) -> list[str]:
    """Resolve `experiment_config` (accelerator + devices) into a device-string list.

    Returns `["cpu"]` for CPU runs, otherwise an explicit `["cuda:0", "cuda:1", ...]`
    list. Used to fan inference across GPUs (see InferenceServer's `devices` arg).
    """
    acc = str(experiment_conf.get("accelerator", "auto")).lower()
    use_cuda = acc in ("gpu", "cuda") or (acc == "auto" and torch.cuda.is_available())
    if not use_cuda:
        return ["cpu"]

    count = torch.cuda.device_count()
    if count == 0:
        logger.warning("Accelerator requests a GPU but torch.cuda.device_count() is 0, falling back to cuda:0.")
        return ["cuda:0"]

    indices = _parse_device_indices(experiment_conf.get("devices", "auto"), count)

    # drop any out-of-range logical indices so a stale `devices: [0,2]` on a
    # 2-GPU box surfaces a warning instead of a cryptic CUDA index error
    valid = [i for i in indices if 0 <= i < count]
    if len(valid) != len(indices):
        logger.warning(f"Ignoring out-of-range device indices in {indices} (only {count} GPU(s) visible).")

    if not valid:
        logger.warning(f"No usable device indices resolved from devices={indices}, falling back to cuda:0.")
        return ["cuda:0"]

    return [f"cuda:{i}" for i in valid]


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


def validate_at_epoch_end(trainer: L.Trainer) -> None:
    """Make a trainer also validate at the end of every training epoch.

    With `val_check_interval` Lightning validates every N training batches of an epoch, and not when the epoch ends.
    The trackers with `on_epoch_end: true` then never run. This adds one validation after the last batch of every
    epoch. A validation of the interval that falls on that batch is not run twice.

    Parameters
    ----------
    trainer : L.Trainer
        The trainer to change. Its validations of `val_check_interval` stay as they are.
    """
    epoch_loop = trainer.fit_loop.epoch_loop
    should_check_val = epoch_loop._should_check_val_fx

    def should_check_val_or_epoch_end(data_fetcher: Any) -> bool:
        if should_check_val(data_fetcher):
            return True

        # the last batch of the epoch, the test of `UnifiedLightningModule.on_validation_start`
        return epoch_loop._should_check_val_epoch() and epoch_loop._num_ready_batches_reached()

    epoch_loop._should_check_val_fx = should_check_val_or_epoch_end  # type: ignore[method-assign]


def get_trainer(
    experiment_conf: DictConfig,
    training_conf: DictConfig,
    experiment_logger: Logger,
    callbacks: list[L.Callback],
    val_check_interval: int | float | None = None,
) -> L.Trainer:
    """Set up the PyTorch Lightning trainer.

    See: https://lightning.ai/docs/pytorch/stable/common/trainer.html#trainer-class-api
    """
    log_device_info()

    precision = experiment_conf.get("precision", "32-true")
    if precision == "bf16-mixed" and torch.cuda.is_available():
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            logger.warning("This GPU has no bf16, training with 16-mixed instead of bf16-mixed.")
            precision = "16-mixed"

    float32_matmul_precision = experiment_conf.get("float32_matmul_precision", "high")
    torch.set_float32_matmul_precision(float32_matmul_precision)

    # user override from config takes priority
    config_val_check_interval = experiment_conf.get("val_check_interval", None)
    if config_val_check_interval is not None:
        val_check_interval = config_val_check_interval

    if val_check_interval is None:
        check_val_every_n_epoch = experiment_conf.check_eval_n_epoch
    else:
        logger.info(f"Setting val_check_interval to {val_check_interval}.")
        # count the interval within each epoch, so every epoch gets the same validations
        check_val_every_n_epoch = 1

    # `experiment_config.profiler` (optional) selects a Lightning profiler
    profiler = experiment_conf.get("profiler", None)
    if profiler is not None and str(profiler).lower() in ("none", "null", ""):
        profiler = None

    plugins: list = []
    if bool(experiment_conf.get("async_checkpointing", True)):
        if _is_distributed_run(experiment_conf):
            logger.info("Distributed run detected - disabling AsyncCheckpointIO (unsafe under DDP).")
        else:
            logger.info("Enabling AsyncCheckpointIO (checkpoint writes happen on a background thread).")
            plugins.append(AsyncCheckpointIO())

    max_epochs = training_conf.get("max_epochs", None)
    if max_epochs is None:
        max_epochs = -1
        logger.info("max_epochs is null - training is unbounded (stop it with max_steps, max_time or by hand).")
    else:
        max_epochs = int(max_epochs)

    max_steps = int(training_conf.get("max_steps", -1))
    max_time = training_conf.get("max_time", None)

    trainer = L.Trainer(
        max_epochs=max_epochs,
        max_steps=max_steps,
        max_time=max_time,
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
        logger=experiment_logger,
        callbacks=callbacks,
        plugins=plugins or None,
        precision=precision,
        gradient_clip_val=training_conf.get("gradient_clip_val", None),
        accumulate_grad_batches=training_conf.get("accumulate_grad_batches", 1),
        limit_train_batches=experiment_conf.get("limit_train_batches", None),
        limit_val_batches=experiment_conf.get("limit_val_batches", None),
        profiler=profiler,
    )

    if val_check_interval is not None:
        validate_at_epoch_end(trainer)

    # with several GPUs, Lightning's SIGTERM check makes the CPU wait for the GPU at every step
    epoch_loop = trainer.fit_loop.epoch_loop
    ask_rank_zero = epoch_loop._broadcast_sigterm_tensor

    def ask_rank_zero_at_logged_steps() -> None:
        if trainer.global_step % trainer.log_every_n_steps == 0:  # type: ignore[attr-defined]
            ask_rank_zero()

    epoch_loop._broadcast_sigterm_tensor = ask_rank_zero_at_logged_steps  # type: ignore[method-assign]

    return trainer
