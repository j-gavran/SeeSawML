from __future__ import annotations

import logging
import os
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, Any

from rich.console import Console
from rich.highlighter import ReprHighlighter
from rich.text import Text
from rich.traceback import Traceback

if TYPE_CHECKING:
    from loguru import Logger, Record

from loguru import logger

CONSOLE = Console(stderr=True, soft_wrap=True)


class MessageHighlighter(ReprHighlighter):
    highlights = [rule for rule in ReprHighlighter.highlights if "tag_start" not in rule]  # noqa: RUF012 - rich declares it as a plain list


class InterceptHandler(logging.Handler):
    """Hand every standard library record to loguru." """

    def emit(self, record: logging.LogRecord) -> None:
        try:
            level: str | int = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        frame: FrameType | None = logging.currentframe()
        depth = 0
        while frame is not None and (depth == 0 or frame.f_code.co_filename == logging.__file__):
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())


@dataclass(frozen=True)
class LoggerSettings:
    """Settings for the logger builder."""

    levels: tuple[str, ...] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")

    # `rank_suffix` is empty on rank zero, so two DDP processes can never write the same file
    file_name_format: str = "{year:04d}{month:02d}{day:02d}-{hour:02d}{minute:02d}{second:02d}{rank_suffix}.log"

    time_width: int = 8
    level_width: int = 7
    origin_width: int = 44
    separator: str = " \N{BOX DRAWINGS LIGHT VERTICAL} "

    # a file has no terminal width, so the origin is pushed to this column instead
    file_width: int = 140

    quiet_libraries: tuple[str, ...] = ("matplotlib", "numexpr")
    noise: tuple[str, ...] = ("\N{ELECTRIC LIGHT BULB} Tip",)

    level_styles: dict[str, str] = field(
        default_factory=lambda: {
            "DEBUG": "dim",
            "INFO": "bold cyan",
            "WARNING": "bold yellow",
            "ERROR": "bold red",
            "CRITICAL": "bold white on red",
        }
    )

    # read in this order, the way Lightning reads the rank before any process group exists
    rank_variables: tuple[str, ...] = ("RANK", "LOCAL_RANK", "SLURM_PROCID", "JSM_NAMESPACE_RANK")

    @property
    def continuation(self) -> str:
        """The indent of the lines of a block, which keeps the separator and starts under the message."""
        indent = self.time_width + len(self.separator) + self.level_width
        return " " * (indent + 1) + "\N{BOX DRAWINGS LIGHT VERTICAL} "


class LoggerBuilder:
    """Build the logger of a run: a coloured console sink and a plain file sink.

    Parameters
    ----------
    min_level : str
        One of `"debug"`, `"info"`, `"warning"`, `"error"`, `"critical"`.
    ignore_lightning_warnings : bool
        Suppress the Lightning `UserWarning` categories that say nothing about this run.
    settings : LoggerSettings or None
        The settings for the logger. `None` takes the defaults.
    """

    # a class variable, set once when the class is defined
    RUN_STARTED = datetime.now().astimezone()

    _logged: str | None = None

    def __init__(
        self,
        min_level: str = "info",
        ignore_lightning_warnings: bool = False,
        settings: LoggerSettings | None = None,
    ) -> None:
        self.settings = LoggerSettings() if settings is None else settings

        # every DDP process runs the CLI and builds a logger of its own, so each has to know which it is
        self.rank = self.read_rank()
        self.node_rank = int(os.environ.get("NODE_RANK", os.environ.get("GROUP_RANK", 0)))
        self.is_rank_zero = self.rank == 0 and self.node_rank == 0

        self.level = str(min_level).upper()
        if self.level not in self.settings.levels:
            raise ValueError(
                f"Log level {min_level!r} is not one of {', '.join(name.lower() for name in self.settings.levels)}."
            )

        self.console = CONSOLE
        self.highlighter = MessageHighlighter()

        self.ignore_lightning_warnings = bool(ignore_lightning_warnings)

    def read_rank(self) -> int:
        """The rank of this process from the environment, `0` when no launcher set one."""
        for name in self.settings.rank_variables:
            value = os.environ.get(name)
            if value is not None:
                return int(value)

        return 0

    def log_file_path(self) -> Path:
        """The file this process writes to: `$ANALYSIS_ML_LOGS_DIR/stdout/<date>-<time>[-node<n>-rank<r>].log`."""
        file_name = self.settings.file_name_format.format(
            year=self.RUN_STARTED.year,
            month=self.RUN_STARTED.month,
            day=self.RUN_STARTED.day,
            hour=self.RUN_STARTED.hour,
            minute=self.RUN_STARTED.minute,
            second=self.RUN_STARTED.second,
            rank_suffix="" if self.is_rank_zero else f"-node{self.node_rank}-rank{self.rank}",
        )

        return Path(os.environ.get("ANALYSIS_ML_LOGS_DIR", ".")) / "stdout" / file_name

    def shorten_origin(self, name: str, line: int) -> str:
        """`module.path:line`, kept to `origin_width`"""
        origin = f"{name}:{line}"
        if len(origin) <= self.settings.origin_width:
            return origin

        package, _, rest = name.partition(".")
        if not rest:
            return origin

        # `package. ...` in front and `:line` behind are what the kept segments have to fit around
        width = len(package) + 2 + len(f":{line}")
        kept: list[str] = []
        for segment in reversed(rest.split(".")):
            if width + len(segment) + 1 > self.settings.origin_width:
                break

            kept.insert(0, segment)
            width += len(segment) + 1

        return f"{package}...{'.'.join(kept)}:{line}"

    def patch_record(self, record: Record) -> None:
        """Add the `module:line` the record came from."""
        record["extra"]["origin"] = self.shorten_origin(record["name"] or "-", record["line"])

        # a captured warning carries a trailing newline, which would draw an empty line of its own
        record["message"] = record["message"].rstrip()

    def is_worth_logging(self, record: Record) -> bool:
        """Drop the lines in `noise`, whoever logged them."""
        for phrase in self.settings.noise:
            if phrase in record["message"]:
                return False

        return True

    def compose_line(self, record: Record, width: int) -> Text:
        """Time, level and message on the left, and the `module:line` pushed to column `width`."""
        level = record["level"].name
        separator = self.settings.separator
        lines = record["message"].split("\n")

        text = Text()
        text.append(f"{record['time']:%H:%M:%S}", style="green")
        text.append(separator, style="grey50")
        text.append(f"{level: <{self.settings.level_width}}", style=self.settings.level_styles.get(level, "white"))
        text.append(separator, style="grey50")

        # a warning that reaches the terminal from another rank has to say which one sent it
        if not self.is_rank_zero:
            text.append(f"[rank {self.rank}] ", style="magenta")

        text.append_text(self.highlighter(Text(lines[0])))

        origin = record["extra"]["origin"]
        text.append(" " * max(width - text.cell_len - len(origin), 1))
        text.append(origin, style="dim")

        for line in lines[1:]:
            text.append("\n")
            text.append(self.settings.continuation, style="grey50")
            text.append_text(self.highlighter(Text(line)))

        return text

    def write_console(self, message: Any) -> None:
        """Write one record to the terminal, coloured, with its origin at the right edge."""
        record = message.record
        self.console.print(self.compose_line(record, self.console.width))

        # a function sink is handed the record alone, so the traceback has to be drawn here or it is lost
        error = record["exception"]
        if error is not None and error.type is not None:
            self.console.print(Traceback.from_exception(error.type, error.value, error.traceback))

    def format_file(self, record: Record) -> str:
        """The template of one file line: the composed line without colour, then any traceback."""
        record["extra"]["line"] = self.compose_line(record, self.settings.file_width).plain
        return "{extra[line]}\n{exception}"

    @staticmethod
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
        warnings.filterwarnings(
            "ignore",
            category=UserWarning,
            module="lightning.pytorch.callbacks.model_checkpoint",
        )
        warnings.filterwarnings(
            "ignore",
            message=r"`isinstance\(treespec, LeafSpec\)` is deprecated",
        )
        warnings.filterwarnings(
            "ignore",
            message=r"It is recommended to use `self\.log\(.*sync_dist=True\)` when logging on epoch level",
            module="lightning.pytorch.trainer.connectors.logger_connector.result",
        )

    def build(self) -> Logger:
        """Replace every sink loguru has with the two of this run, and return the logger."""
        file_path = self.log_file_path()

        # every rank would print every line: the others keep their whole log in their own file, and
        # the terminal only gets what may need someone's attention
        console_level = self.level
        if not self.is_rank_zero and self.settings.levels.index(self.level) < self.settings.levels.index("WARNING"):
            console_level = "WARNING"

        logger.remove()
        logger.configure(patcher=self.patch_record)
        logger.add(
            self.write_console,
            level=console_level,
            format="{message}",
            filter=self.is_worth_logging,
            backtrace=True,
            diagnose=False,
        )
        logger.add(
            file_path,
            level=self.level,
            format=self.format_file,
            filter=self.is_worth_logging,
            rotation="1 MB",
            retention=100,
            enqueue=True,
        )

        logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)

        for name in list(logging.root.manager.loggerDict):
            library_logger = logging.getLogger(name)
            library_logger.handlers.clear()
            library_logger.propagate = True

        logging.captureWarnings(True)

        for name in self.settings.quiet_libraries:
            logging.getLogger(name).setLevel(logging.WARNING)

        logging.getLogger("matplotlib.mathtext").setLevel(logging.ERROR)

        if self.ignore_lightning_warnings:
            self.filter_lightning_warnings()

        if LoggerBuilder._logged != self.level:
            logger.info(
                f"Logging at {self.level} from {self.RUN_STARTED:%d %b %Y %H:%M:%S}, saving to {file_path.parent}."
            )
            LoggerBuilder._logged = self.level

        return logger


def setup_logger(min_level: str = "info", ignore_lightning_warnings: bool = False) -> Logger:
    """Build the logger of a run with `LoggerBuilder` and return it."""
    return LoggerBuilder(min_level=min_level, ignore_lightning_warnings=ignore_lightning_warnings).build()
