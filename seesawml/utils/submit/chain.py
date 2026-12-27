import argparse
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

import pynvml
from omegaconf import DictConfig, OmegaConf

from seesawml.commands import COMMAND_REGISTRY, Command
from seesawml.utils.helpers import load_config
from seesawml.utils.logging import logger
from seesawml.utils.submit.freeze import (
    TRAINING_SUBCOMMANDS,
    data_path_overrides,
    freeze_resolved_config,
    inject_trainer_overrides,
)
from seesawml.utils.submit.progress import (
    PROGRESS_DIR,
    PROGRESS_FILE_VARIABLE,
    STOP_TIME_VARIABLE,
    read_progress,
    update_progress,
)

_POLL_SECONDS = 2.0
_TERMINATE_SECONDS = 20.0
_LAST_START_SECONDS = 600.0
_FAILED_LOG_LINES = 20


@dataclass
class Step:
    """One command of a chain. Without `vram` it runs alone."""

    name: str
    command: str
    config_name: str
    overrides: list[str] = field(default_factory=list)
    args: str = ""
    vram: float | None = None
    cpus: int | None = None

    def __post_init__(self) -> None:
        # the name is the run name, the name of the log and of the frozen config
        if re.fullmatch(r"[\w.-]+", self.name) is None:
            raise ValueError(f"The step name {self.name!r} may only hold letters, digits, '_', '.' and '-'.")

    def argv(self, config_dir: str) -> list[str]:
        """The process that runs this step."""
        config_flags = ["--config-dir", config_dir, "--config-name", self.config_name]

        return [
            sys.executable,
            "-m",
            "seesawml.cli",
            *config_flags,
            self.command,
            *self.overrides,
            *shlex.split(self.args),
        ]


@dataclass
class Chain:
    """The steps of a chain file, in the order they start."""

    steps: list[Step]
    keep_going: bool = False


@dataclass
class RunningStep:
    """A started step and what it holds until it ends."""

    step: Step
    process: subprocess.Popen
    log_path: Path
    started: float
    gpu: str | None
    cpus: set[int]


def read_chain(config_dir: str, name: str, config_name: str, overrides: list[str]) -> Chain:
    """Read `chain_config/<name>.yaml`. `config_name` is the default of its steps, each of which gets `overrides`."""
    path = Path(config_dir) / "chain_config" / f"{name}.yaml"
    raw = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(raw, dict) or not raw.get("steps"):
        raise ValueError(f"{path} has no `steps`.")

    unknown = sorted(set(map(str, raw)) - {"command", "config_name", "overrides", "keep_going", "steps"})
    if unknown:
        raise ValueError(f"{path} has unknown key(s) {unknown}.")

    steps: list[Step] = []
    trained: list[str] = []
    for entry in raw["steps"]:
        unknown = sorted(set(entry) - set(Step.__dataclass_fields__))
        if unknown:
            raise ValueError(f"A step of {path} has unknown key(s) {unknown}.")

        if "name" not in entry:
            raise ValueError(f"A step of {path} has no name.")

        step = Step(
            **{
                "command": raw.get("command", "train"),
                "config_name": raw.get("config_name", config_name),
                **entry,
                "overrides": [*(raw.get("overrides") or []), *(entry.get("overrides") or []), *overrides],
            }
        )

        if step.command in TRAINING_SUBCOMMANDS:
            key = "experiment_config.run_name="
            run_names = [o.partition("=")[2] for o in step.overrides if o.lstrip("+").startswith(key)]
            if not run_names:
                step.overrides.append(f"++{key}{step.name}")
                run_names.append(step.name)

            if step.command in ("train", "train-kfold"):
                trained.append(run_names[-1])

        steps.append(step)

    names = [step.name for step in steps]
    if len(set(names)) != len(names):
        raise ValueError(f"The step names of {path} are not unique: {names}.")

    # the run name is the directory of the checkpoints, so one training would overwrite those of the other
    if len(set(trained)) != len(trained):
        raise ValueError(f"The run names of the trainings in {path} are not unique: {trained}.")

    return Chain(steps=steps, keep_going=bool(raw.get("keep_going", False)))


def freeze_chain(chain: Chain, config_dir: str, frozen_dir: Path, tag: str, dataset_files: list[str]) -> list[Path]:
    """Write the resolved config of every step and the chain file that runs them, which comes first in the paths."""
    entries: list[dict[str, Any]] = []
    paths: list[Path] = []
    for step in chain.steps:
        frozen_name = f"{tag}_{step.name}"
        # a step that runs alone gets all GPUs of the job
        devices = "auto" if step.vram is None else 1
        overrides = inject_trainer_overrides(step.command, step.overrides, devices=devices, num_nodes=1)
        path = freeze_resolved_config(config_dir, step.config_name, overrides, frozen_dir, frozen_name)
        paths.append(path)

        cfg = OmegaConf.load(path)
        runtime_overrides = data_path_overrides(cfg.dataset_config.sources, dataset_files)

        # the run name is in the frozen config, the step would add it again from its own name
        if step.command in TRAINING_SUBCOMMANDS:
            runtime_overrides.append(f"++experiment_config.run_name={cfg.experiment_config.run_name}")

        entries.append({**asdict(step), "config_name": frozen_name, "overrides": runtime_overrides})

    chain_path = frozen_dir / f"{tag}.yaml"
    chain_path.write_text(OmegaConf.to_yaml({"keep_going": chain.keep_going, "steps": entries}))

    return [chain_path, *paths]


def create_mlflow_experiment(cfg: DictConfig) -> None:
    """Create the MLflow database and experiment of a training, as two trainings that start together cannot."""
    from mlflow.tracking import MlflowClient

    from seesawml.training.trainer_utils import disable_mlflow_tracking

    disable_mlflow_tracking()

    # the same places as in `Configuration.setup_dirs` and `get_logger`
    save_dir = cfg.experiment_config.get("save_dir") or os.path.join(os.environ["ANALYSIS_ML_LOGS_DIR"], "mlruns")
    os.makedirs(save_dir, exist_ok=True)

    client = MlflowClient(tracking_uri=f"sqlite:///{save_dir}/mlflow.sqlite")
    name = cfg.experiment_config.get("experiment_name", "seesawml")
    if client.get_experiment_by_name(name) is None:
        client.create_experiment(name, artifact_location=save_dir)


def free_gpu_memory() -> dict[str, float]:
    """The free memory in GB of every GPU this process may use, keyed by its UUID."""
    pynvml.nvmlInit()

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        names = [str(index) for index in range(pynvml.nvmlDeviceGetCount())]
    else:
        names = [name.strip() for name in visible.split(",") if name.strip()]

    free: dict[str, float] = {}
    for name in names:
        if name.isdigit():
            handle = pynvml.nvmlDeviceGetHandleByIndex(int(name))
        else:
            handle = pynvml.nvmlDeviceGetHandleByUUID(name)

        free[pynvml.nvmlDeviceGetUUID(handle)] = pynvml.nvmlDeviceGetMemoryInfo(handle).free / 1024**3

    return free


def signal_group(process: subprocess.Popen, signum: int) -> None:
    """Send a signal to a step and every process it started."""
    try:
        os.killpg(process.pid, signum)
    except ProcessLookupError:
        # all of them have ended
        return None


class ChainRunner:
    """Starts the steps in their order, each as soon as its GPU memory and CPUs are free.

    The state of every step is kept in `progress_dir`. With `resume` the steps that are done there are skipped.
    """

    def __init__(self, chain: Chain, config_dir: str, log_dir: Path, progress_dir: Path, resume: bool = False) -> None:
        self.chain = chain
        self.config_dir = config_dir
        self.log_dir = log_dir
        self.progress_dir = progress_dir
        self.resume = resume
        self.stop_time = float(os.environ.get(STOP_TIME_VARIABLE, "inf"))

        self.free_vram: dict[str, float] = {}
        if any(step.vram is not None for step in chain.steps):
            self.free_vram = free_gpu_memory()

        self.free_cpus: set[int] = set(range(os.cpu_count() or 1))
        if hasattr(os, "sched_getaffinity"):
            self.free_cpus = os.sched_getaffinity(0)

        self.running: list[RunningStep] = []
        self.failed: list[str] = []
        self.stopped: list[str] = []
        self.terminated = False

        for step in chain.steps:
            if (step.vram or 0.0) > max(self.free_vram.values(), default=0.0):
                raise ValueError(f"Step {step.name} needs {step.vram} GB, no GPU has that much free.")

            if (step.cpus or 0) > len(self.free_cpus):
                raise ValueError(f"Step {step.name} needs {step.cpus} CPUs, there are {len(self.free_cpus)}.")

    def progress_file(self, step: Step) -> Path:
        return self.progress_dir / f"{step.name}.json"

    def steps_to_run(self) -> list[Step]:
        steps: list[Step] = []
        for step in self.chain.steps:
            path = self.progress_file(step)
            if not self.resume:
                path.unlink(missing_ok=True)
            elif read_progress(path).get("state") == "done":
                logger.info(f"{step.name} is done, skipping it.")
                continue

            update_progress(path, state="waiting")
            steps.append(step)

        return steps

    def fits(self, step: Step) -> bool:
        """Whether `step` can start next to the running ones."""
        if not self.running:
            return True

        if step.vram is None or any(running.step.vram is None for running in self.running):
            return False

        return step.vram <= max(self.free_vram.values()) and (step.cpus or 0) <= len(self.free_cpus)

    def start(self, step: Step) -> None:
        env = {**os.environ, PROGRESS_FILE_VARIABLE: str(self.progress_file(step))}

        gpu = None
        if step.vram is not None:
            # the emptiest GPU, so the steps spread over all of them
            gpu = max(self.free_vram, key=lambda name: self.free_vram[name])
            self.free_vram[gpu] -= step.vram
            env["CUDA_VISIBLE_DEVICES"] = gpu

        cpus = set(sorted(self.free_cpus)[: step.cpus or 0])
        self.free_cpus -= cpus

        def keep_to_cpus() -> None:
            if cpus and hasattr(os, "sched_setaffinity"):
                os.sched_setaffinity(0, cpus)

        log_path = self.log_dir / f"{step.name}.log"
        with log_path.open("a" if self.resume else "w") as log:
            # a process of its own gives all its GPU memory back when it ends
            process = subprocess.Popen(
                step.argv(self.config_dir),
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                preexec_fn=keep_to_cpus,
                start_new_session=True,
            )

        self.running.append(RunningStep(step, process, log_path, time.monotonic(), gpu, cpus))
        update_progress(self.progress_file(step), state="running")
        logger.info(f"Started {step.name} ({step.command}), its output is in {log_path}.")

    def release(self, running: RunningStep) -> None:
        """Free what an ended step held."""
        # the dataloader workers of a crashed training can outlive it
        signal_group(running.process, signal.SIGKILL)

        self.running.remove(running)
        self.free_cpus |= running.cpus
        if running.gpu is not None and running.step.vram is not None:
            self.free_vram[running.gpu] += running.step.vram

    def collect(self) -> None:
        """Release the ended steps and write down how they ended."""
        for running in list(self.running):
            code = running.process.poll()
            if code is None:
                continue

            self.release(running)

            path = self.progress_file(running.step)
            minutes = (time.monotonic() - running.started) / 60
            if code == 0:
                # a training that ran out of time ends well, but it is not done
                if read_progress(path)["state"] == "stopped":
                    self.stopped.append(running.step.name)
                    logger.info(f"Stopped {running.step.name} after {minutes:.1f} min, --resume continues it.")
                else:
                    update_progress(path, state="done")
                    logger.info(f"Finished {running.step.name} after {minutes:.1f} min.")

                continue

            update_progress(path, state="failed")
            self.failed.append(running.step.name)
            last_lines = running.log_path.read_text(errors="replace").splitlines()[-_FAILED_LOG_LINES:]
            output = "\n".join(last_lines)
            logger.error(f"{running.step.name} failed with exit code {code} after {minutes:.1f} min:\n{output}")

    def end(self, steps: list[RunningStep]) -> None:
        """End running steps and every process they started."""
        for running in steps:
            signal_group(running.process, signal.SIGTERM)

        for running in steps:
            try:
                running.process.wait(timeout=_TERMINATE_SECONDS)
            except subprocess.TimeoutExpired:
                logger.warning(f"{running.step.name} did not stop in {_TERMINATE_SECONDS:.0f} s, killing it.")

            signal_group(running.process, signal.SIGKILL)

    def end_unresumable(self) -> None:
        """End the steps that would run into the end of the job. Only a training saves itself and stops."""
        steps = [running for running in self.running if running.step.command != "train"]
        self.end(steps)

        for running in steps:
            self.release(running)
            self.stopped.append(running.step.name)
            update_progress(self.progress_file(running.step), state="waiting")
            logger.info(f"Out of time, ended {running.step.name}. With --resume it starts again.")

    def terminate(self, *_: object) -> None:
        """Let `run` end the steps, an exception from here could miss a step that is just starting."""
        self.terminated = True

    def run(self) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # `kill` and the batch systems end a job with SIGTERM, which would leave the steps running
        signal.signal(signal.SIGTERM, self.terminate)

        waiting = self.steps_to_run()
        try:
            while (waiting or self.running) and not self.terminated:
                self.collect()

                if time.time() >= self.stop_time:
                    self.end_unresumable()

                # a training also stops long before the end if a validation would not fit in any more
                late = bool(self.stopped) or time.time() >= self.stop_time - _LAST_START_SECONDS
                if late or (self.failed and not self.chain.keep_going):
                    if not self.running:
                        break
                elif waiting and self.fits(waiting[0]):
                    self.start(waiting.pop(0))

                time.sleep(_POLL_SECONDS)
        finally:
            self.end(self.running)

        if self.terminated:
            sys.exit(128 + signal.SIGTERM)

        not_started = [step.name for step in waiting]
        if self.failed:
            raise RuntimeError(f"Failed steps: {self.failed}, not started: {not_started}.")

        if self.stopped or not_started:
            logger.info(f"Out of time. Stopped steps: {self.stopped}, not started: {not_started}.")


def add_chain_arg(parser: argparse.ArgumentParser, required: bool) -> None:
    parser.add_argument(
        "--chain",
        type=str,
        required=required,
        help="Name of a file in the `chain_config` directory of the config, without `.yaml`.",
    )


def _chain_add_args(parser: argparse.ArgumentParser) -> None:
    add_chain_arg(parser, required=True)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check the config of every step and show the commands, run nothing.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip the steps that are done and continue the trainings from their `last.ckpt`. "
        "Pass it from the start to have one.",
    )


def _chain_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    if not args.config_dir:
        raise ValueError("chain needs --config-dir or ANALYSIS_ML_CONFIG_DIR.")

    chain = read_chain(args.config_dir, args.chain, args.config_name, args.overrides)
    if args.resume:
        for step in chain.steps:
            if step.command == "train":
                step.args = f"{step.args} --resume"

    # a typo in the last step shows up now, not after hours
    commands = {*entry_points(group="seesawml.commands").names, *COMMAND_REGISTRY}
    training_configs: list[DictConfig] = []
    for step in chain.steps:
        if step.command not in commands:
            raise ValueError(f"Step {step.name} has the unknown command {step.command!r}.")

        step_config = load_config(args.config_dir, step.config_name, overrides=step.overrides)
        if step.command in TRAINING_SUBCOMMANDS and step_config.experiment_config.get("comet_api_key") is None:
            training_configs.append(step_config)

    if args.dry_run:
        for step in chain.steps:
            resources = "alone" if step.vram is None else f"{step.vram} GB"
            logger.info(f"{step.name} ({resources}): {shlex.join(step.argv(args.config_dir)[2:])}")

        return None

    for step_config in training_configs:
        create_mlflow_experiment(step_config)

    logs_dir = Path(os.environ.get("ANALYSIS_ML_LOGS_DIR", "."))
    progress_dir = logs_dir / PROGRESS_DIR / args.chain
    ChainRunner(chain, args.config_dir, logs_dir / "chain", progress_dir, args.resume).run()


chain = Command(
    name="chain",
    help="Run the commands of a YAML file one after another, or at once where the GPU memory allows it.",
    add_args=_chain_add_args,
    run=_chain_run,
    needs_config=False,
)
