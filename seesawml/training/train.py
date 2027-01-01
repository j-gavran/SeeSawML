import argparse
import os
from pathlib import Path

import lightning as L
import torch
from f9columnar.ml.lightning_data_module import LightningCombinedSourcesDataModule
from omegaconf import DictConfig, OmegaConf, open_dict

from seesawml.commands import Command
from seesawml.configuration import Configuration
from seesawml.inference.topk_model_average import CheckpointEnsemble
from seesawml.models.embeddings.composer import ComposerAux
from seesawml.monitoring.export_metrics import export_metrics
from seesawml.registry import PROCESSORS_REGISTRY, ensure_processors_registered
from seesawml.training.pretrained import PretrainedCheckpoint, PretrainedConfig
from seesawml.training.trainer_utils import get_callbacks, get_logger, get_trainer
from seesawml.training.unified import UnifiedLightningModule, build_unified_module
from seesawml.training.walltime import WalltimeCheckpoint
from seesawml.utils.helpers import write_resolved_config
from seesawml.utils.logging import logger


def _build_dm(config: Configuration) -> LightningCombinedSourcesDataModule:
    """Build the Lightning data module from a `Configuration`."""
    sources_yaml = OmegaConf.to_container(config.dataset_config, resolve=True)
    if not isinstance(sources_yaml, dict):
        raise TypeError(f"dataset_config must resolve to a dict, got {type(sources_yaml).__name__}.")

    # filler rows give all batches the same sizes, which the CUDA graphs of a compiled model need
    for source in sources_yaml["sources"]:
        source["collate"]["fill"] = True

    dm_name = config.experiment_config.get("experiment_name", "seesawml")
    # a resumed run takes the seed of its checkpoint (all ranks agree), should be set for DDP jobs
    seed = config.experiment_config.get("seed", None)
    ensure_processors_registered()
    return LightningCombinedSourcesDataModule(
        name=dm_name,
        config=sources_yaml,  # type: ignore[arg-type]
        extra_processors=list(PROCESSORS_REGISTRY.values()),
        seed=None if seed is None else int(seed),
    )


def _prepare_config(config: Configuration) -> None:
    """Seed RNGs and resolve `run_name` / output dirs on `config` (must run before _build_trainer)."""
    if config.experiment_config.get("seed", None) is not None:
        L.seed_everything(int(config.experiment_config.seed), workers=True)

    config.set_run_name()
    config.setup_dirs(verbose=True)


def _build_module_and_dm(
    config: Configuration,
) -> tuple[UnifiedLightningModule, LightningCombinedSourcesDataModule]:
    """Build the unified module + Lightning data module from a `Configuration`.

    Assumes `_prepare_config` has already been run on `config`.
    """
    unified = config.to_unified()

    run_name = config.experiment_config.get("run_name", None)
    plot_dir = config.experiment_config.get("tracker_path", None)

    # resolved as in a checkpoint, because mlflow refuses a resumed run whose hyperparameters look different
    dataset_conf = DictConfig(OmegaConf.to_container(config.dataset_config, resolve=True))

    model = build_unified_module(
        model_conf=unified,
        sources_conf=OmegaConf.to_container(config.dataset_config, resolve=True),  # type: ignore[arg-type]
        dataset_conf=dataset_conf,
        run_name=run_name,
        plot_dir=plot_dir,
        check_metrics_n_epoch=config.experiment_config.get("check_metrics_n_epoch", 1),
        plot_metrics_n_epoch=config.experiment_config.get("plot_metrics_n_epoch", 1),
    )

    return model, _build_dm(config)


def load_checkpoint(
    ckpt_path: str,
    plot_dir: str | None = None,
    run_name: str | None = None,
    disable_compile: bool = False,
    disable_trackers: bool = False,
    check_metrics_n_epoch: int | None = 1,
    plot_metrics_n_epoch: int | None = 1,
) -> UnifiedLightningModule:
    """Build a `UnifiedLightningModule` from a self-contained Lightning checkpoint.

    ``disable_trackers`` is for inference-only consumers. Trackers are training
    instrumentation, are not needed to run the backbone, and may refer to kinds
    retired after a checkpoint was written. Training/resume loads remain strict
    by default.
    """
    if not Path(ckpt_path).exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    logger.info(f"Loading checkpoint: {ckpt_path}")
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    hparams = blob.get("hyper_parameters")
    if not hparams:
        raise RuntimeError(f"Checkpoint {ckpt_path} has no `hyper_parameters` payload.")

    model_conf = hparams.get("model_conf")
    sources_conf = hparams.get("sources_conf")
    dataset_conf = hparams.get("dataset_conf")
    if model_conf is None or sources_conf is None or dataset_conf is None:
        raise RuntimeError(f"Checkpoint {ckpt_path} hparams missing required keys.")

    composer_aux = blob.get("composer_aux")
    if not isinstance(composer_aux, ComposerAux):
        raise RuntimeError(f"Checkpoint {ckpt_path} has no `composer_aux` payload.")

    if disable_compile and OmegaConf.select(model_conf, "backbone.compile"):
        logger.info("Disabling `backbone.compile` for the rebuilt module.")
        with open_dict(model_conf):
            model_conf.backbone.compile = False

    if disable_trackers and model_conf.get("trackers"):
        logger.info("Disabling training trackers for the inference-only checkpoint load.")
        if OmegaConf.is_config(model_conf):
            with open_dict(model_conf):
                model_conf.trackers = {}
        else:
            model_conf["trackers"] = {}

    model = build_unified_module(
        model_conf=model_conf,
        sources_conf=sources_conf,
        dataset_conf=dataset_conf,
        run_name=run_name,
        plot_dir=plot_dir,
        composer_aux=composer_aux,
        check_metrics_n_epoch=check_metrics_n_epoch,
        plot_metrics_n_epoch=plot_metrics_n_epoch,
    )

    if "ensemble" in blob:
        model.model = CheckpointEnsemble.load(ckpt_path, blob=blob)
        model.eval()
        return model

    state_dict = blob.get("state_dict", blob)

    missing_keys = model.load_state_dict(state_dict, strict=False).missing_keys
    missing = [key for key in missing_keys if key.startswith("model.")]
    if missing:
        raise RuntimeError(f"Checkpoint {ckpt_path} lacks the weights {missing}.")

    model.eval()

    return model


def _build_trainer(
    config: Configuration, extra_callbacks: list[L.Callback] | None = None, resume_logger: bool = True
) -> L.Trainer:
    exp = config.experiment_config
    training = config.training_config.training
    save_path = config.backbone_config.checkpoint.save_path

    callbacks = get_callbacks(
        training_conf=training,
        model_save_path=save_path,
        run_name=exp.run_name,
        monitor=training.get("monitor", "val_metrics/loss"),
        monitor_mode=training.get("monitor_mode", "min"),
        refresh_rate=int(exp.get("refresh_rate", 10)),
        epoch_progress_bar=bool(exp.get("epoch_progress_bar", False)),
    )

    if extra_callbacks:
        callbacks.extend(extra_callbacks)

    experiment_name = exp.get("experiment_name", "seesawml")
    save_dir = exp.get("save_dir", None) or os.environ.get("ANALYSIS_ML_LOGS_DIR")
    if not save_dir:
        raise ValueError("save_dir must be specified in the experiment config or ANALYSIS_ML_LOGS_DIR")

    experiment_logger = get_logger(
        experiment_name=experiment_name,
        run_name=exp.run_name,
        save_dir=save_dir,
        comet_api_key=exp.get("comet_api_key", None),
        comet_project_name=exp.get("comet_project_name", None),
        resume_state_path=(Path(save_path) / "logger_state.json") if save_path and resume_logger else None,
    )

    return get_trainer(
        experiment_conf=exp,
        training_conf=training,
        experiment_logger=experiment_logger,
        callbacks=callbacks,
    )


def _should_load_checkpoint(ckpt: str | None, resume_if_exists: bool) -> str | None:
    """Resolve which checkpoint to load, or `None` to start fresh."""
    if ckpt and resume_if_exists and not Path(ckpt).exists():
        logger.warning(f"resume_if_exists: checkpoint {ckpt} not found. Starting fresh training.")
        return None
    return ckpt


def _continue_last(config: Configuration) -> None:
    """Continue from `last.ckpt` of this run. Without one the run starts as the config says."""
    checkpoint = config.backbone_config.checkpoint
    training = config.training_config.training

    with open_dict(checkpoint), open_dict(training):
        training.save_last = True

        if (Path(checkpoint.save_path) / "last.ckpt").exists():
            checkpoint.load = "last.ckpt"
            checkpoint.continue_training = True


def _fit(
    cfg: DictConfig,
    args: argparse.Namespace,
    extra_callbacks: list[L.Callback] | None = None,
    resume: bool = False,
) -> L.Trainer:
    """Run one training job and return the fitted trainer.

    `tune` reads the monitored score off the returned trainer, `_train_run` is the CLI entry point.
    """
    config = Configuration.from_omegaconf(cfg)
    _prepare_config(config)  # _build_trainer reads run_name, must be set first

    if resume:
        _continue_last(config)

    resume_if_exists = bool(config.backbone_config.checkpoint.get("resume_if_exists", False))
    ckpt = _should_load_checkpoint(config.resolve_load_path(), resume_if_exists)
    continue_training = bool(config.backbone_config.checkpoint.get("continue_training", False))

    pretrained_cfg = config.backbone_config.get("pretrained", None)
    if ckpt and pretrained_cfg is not None and not continue_training:
        raise ValueError(
            f"backbone_config.pretrained.path and checkpoint.load={ckpt!r} are both set. Drop one of them, or set "
            "checkpoint.continue_training: true to resume a finetune run (the transfer is not applied again)."
        )

    pretrained: PretrainedCheckpoint | None = None
    if pretrained_cfg is not None:
        pretrained_config = PretrainedConfig.from_yaml(OmegaConf.to_container(pretrained_cfg, resolve=True))  # type: ignore[arg-type]
        pretrained = PretrainedCheckpoint.load(pretrained_config)
        pretrained.apply_architecture(config)

    if ckpt:
        if pretrained is not None:
            logger.info(
                "Resuming a finetune run: the architecture follows the pretrained checkpoint, "
                "the transfer is not applied again."
            )

        model = load_checkpoint(
            ckpt,
            plot_dir=config.experiment_config.get("tracker_path", None),
            run_name=config.experiment_config.get("run_name", None),
            check_metrics_n_epoch=config.experiment_config.get("check_metrics_n_epoch", 1),
            plot_metrics_n_epoch=config.experiment_config.get("plot_metrics_n_epoch", 1),
        )
        dm = _build_dm(config)
    else:
        model, dm = _build_module_and_dm(config)
        if pretrained is not None:
            pretrained.load_weights(model)

    trainer = _build_trainer(config, extra_callbacks)

    # save the fully-resolved config next to the checkpoints
    save_path = config.backbone_config.checkpoint.get("save_path", None)
    if save_path:
        written = write_resolved_config(cfg, Path(save_path) / "config.yaml")
        logger.info(f"Wrote resolved training config to {written}.")

    # training must run in train mode when resuming
    model.train()

    if ckpt and continue_training:
        logger.info(f"Resuming from checkpoint {ckpt}")

        seed = config.experiment_config.get("seed", None)
        if seed is not None:
            # new random numbers for every start, the order of the events keeps the seed of the checkpoint
            step = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)["global_step"]
            L.seed_everything(int(seed) + step, workers=True)

        trainer.fit(model, dm, ckpt_path=ckpt, weights_only=False)
    else:
        if ckpt:
            logger.info(f"Loading weights from {ckpt} (no resume)")
        trainer.fit(model, dm)

    if save_path and trainer.is_global_zero:
        try:
            written = export_metrics(Path(save_path), config.experiment_config)
            logger.info(f"Wrote training metrics to {written}.")
        except Exception as error:  # noqa: BLE001 - a failed metrics export must not fail a finished training
            logger.warning(f"Failed to write training metrics: {type(error).__name__}: {error}")

    return trainer


def _train_add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from `last.ckpt` of the run `experiment_config.run_name`, or start it when there is none.",
    )


def _train_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    if args.resume and (cfg.experiment_config.get("run_name", None) or "+").startswith("+"):
        raise ValueError("--resume needs experiment_config.run_name, the name of the run to continue.")

    walltime = WalltimeCheckpoint.from_environment()
    if walltime is None:
        _fit(cfg, args, resume=args.resume)
        return None

    try:
        trainer = _fit(cfg, args, [walltime], resume=args.resume)
    except RuntimeError as error:
        if not walltime.stopped:
            raise

        logger.info(str(error))
        return None

    walltime.write_progress(trainer, "done")


def _validate_or_test_run(cfg: DictConfig, *, mode: str) -> None:
    config = Configuration.from_omegaconf(cfg)

    ckpt = config.resolve_load_path()
    if not ckpt:
        raise RuntimeError(f"`seesawml {mode}` requires a checkpoint via `backbone_config.checkpoint.load`.")

    _prepare_config(config)
    model = load_checkpoint(
        ckpt,
        plot_dir=config.experiment_config.get("tracker_path", None),
        run_name=config.experiment_config.get("run_name", None),
    )
    dm = _build_dm(config)

    trainer = _build_trainer(config, resume_logger=False)

    # state_dict is already loaded by load_checkpoint, so don't pass ckpt_path
    if mode == "validate":
        trainer.validate(model, dm)
    else:
        trainer.test(model, dm)


def _validate_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    _validate_or_test_run(cfg, mode="validate")


def _test_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    _validate_or_test_run(cfg, mode="test")


train = Command(
    name="train",
    help=(
        "Fit the model on the configured data sources.\n"
        "\n"
        "Checkpoint behaviour (requires `backbone_config.checkpoint`):\n"
        "  - continue_training=true   resume from checkpoint (restores optimizer, scheduler, step).\n"
        "  - continue_training=false  load weights only, start a fresh training run.\n"
        "  - load unset               fresh training run, no checkpoint loaded.\n"
        "  - resume_if_exists=true    if `load` is missing on disk, start fresh instead of erroring\n"
        "  - --resume                 continue from `last.ckpt` of the same run_name, if there is one\n"
        "\n"
        "Finetuning (requires `backbone_config.pretrained`):\n"
        "  - pretrained.path set      read the architecture from that checkpoint into the config (every change\n"
        "                             logged), build the model, copy the `transfer` blocks and `embedder_map`\n"
        "                             embedders, start a fresh run.\n"
        "  - with checkpoint.load     only together with continue_training=true (resume, the architecture still\n"
        "                             follows the pretrained checkpoint, no transfer).\n"
    ),
    add_args=_train_add_args,
    run=_train_run,
)

validate = Command(
    name="validate",
    help="Run validation only (requires a checkpoint via `backbone_config.checkpoint.load`).",
    run=_validate_run,
)

test = Command(
    name="test",
    help="Run test only (requires a checkpoint via `backbone_config.checkpoint.load`).",
    run=_test_run,
)
