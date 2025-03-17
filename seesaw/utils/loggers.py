import datetime
import logging
import logging.handlers
import os
import warnings
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf
from rich.logging import RichHandler

FILE_NAME_FORMAT = "{year:04d}{month:02d}{day:02d}-" + "{hour:02d}{minute:02d}{second:02d}.log"
DATE_FORMAT = "%d %b %Y | %H:%M:%S"
LOGGER_FORMAT = "%(asctime)s | %(message)s"
LOGGING_LEVEL = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
    "critical": logging.CRITICAL,
}
CUSTOM_LOGGERS = [
    logging.getLogger("lightning.pytorch"),
    logging.getLogger("lightning.fabric"),
    logging.getLogger("lightning.pytorch.core"),
]


class LoggerConfig:
    def __init__(self, handlers, log_format, date_format=None, level="info"):
        self.handlers = handlers
        self.log_format = log_format
        self.date_format = date_format
        self.level = LOGGING_LEVEL[level.lower()]


def get_logger_config(
    min_level: str,
    override: bool,
    logger_path: str = os.path.join(os.environ.get("ANALYSIS_ML_LOGS_DIR", "."), "stdout"),
    file_name_format: str = FILE_NAME_FORMAT,
    date_format: str = DATE_FORMAT,
    logger_format: str = LOGGER_FORMAT,
    append_custom_loggers: list[logging.Logger] | None = None,
    **kwargs: Any,
) -> LoggerConfig:

    t = datetime.datetime.now()

    file_name = file_name_format.format(
        year=t.year,
        month=t.month,
        day=t.day,
        hour=t.hour,
        minute=t.minute,
        second=t.second,
    )

    Path(logger_path).mkdir(parents=True, exist_ok=True)

    file_name = os.path.join(logger_path, file_name)

    output_file_handler = logging.handlers.RotatingFileHandler(file_name, maxBytes=1024**2, backupCount=100)

    handler_format = logging.Formatter(logger_format, datefmt=date_format)
    output_file_handler.setFormatter(handler_format)

    rich_handler = RichHandler(
        rich_tracebacks=True,
        tracebacks_show_locals=True,
        show_time=False,
        markup=True,
        **kwargs,
    )

    if override:
        custom_loggers = CUSTOM_LOGGERS + (append_custom_loggers or [])

        for log in custom_loggers:
            log.handlers.clear()
            log.addHandler(output_file_handler)
            log.addHandler(rich_handler)

    return LoggerConfig(
        handlers=[rich_handler, output_file_handler],
        log_format=logger_format,
        date_format=date_format,
        level=min_level,
    )


def reset_loggers() -> None:
    logger = logging.getLogger()

    while logger.hasHandlers():
        logger.removeHandler(logger.handlers[0])


def filter_lightning_warnings() -> None:
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        module="lightning.pytorch.trainer.configuration_validator",
    )
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        module="lightning.pytorch.loops.utilities",
    )
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        module="lightning.pytorch.loops.optimization.automatic",
    )


def setup_logger(
    min_level: str = "info",
    override: bool = True,
    only_logger: bool = True,
    ignore_lightning_warnings: bool = True,
    **kwargs: Any,
) -> None:
    if only_logger:
        reset_loggers()

    if ignore_lightning_warnings:
        filter_lightning_warnings()

    logger_config = get_logger_config(min_level, override, **kwargs)

    logging.basicConfig(
        level=logger_config.level,
        format=logger_config.log_format,
        datefmt=logger_config.date_format,
        handlers=logger_config.handlers,
    )


def log_hydra_config(config: DictConfig) -> None:
    log_file = logging.getLogger().handlers[1].baseFilename  # type: ignore

    log_dir, log_name = os.path.dirname(log_file), os.path.basename(log_file).split(".")[0]

    hydra_dir = os.path.join("/".join(log_dir.split("/")[:-1]), "hydra")
    os.makedirs(hydra_dir, exist_ok=True)

    hydra_yaml = os.path.join(hydra_dir, f"{log_name}.yaml")

    with open(hydra_yaml, "w") as f:
        OmegaConf.save(config, f)
