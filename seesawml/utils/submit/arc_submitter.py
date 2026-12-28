import contextlib
import fcntl
import json
import math
import os
import re
import shutil
import subprocess
import tarfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TextIO

from rich.box import SIMPLE_HEAD
from rich.live import Live
from rich.table import Table

from seesawml.utils.logging import logger
from seesawml.utils.logging.loggers import CONSOLE
from seesawml.utils.submit.arc_handler import WorkerSpec
from seesawml.utils.submit.progress import PROGRESS_DIR

_CLOSED = ("done", "out of time", "failed", "killed")

_STYLES = {"running": "cyan", "done": "green", "out of time": "yellow", "failed": "red", "killed": "red"}


@dataclass(frozen=True)
class SubmitSpec:
    """The states, times and limits that are the same for every series."""

    # after these ARC does nothing more with a job
    ended_states: tuple[str, ...] = ("Finished", "Failed", "Killed", "Deleted")

    # checkpoints of several GB go through this machine
    transfer_seconds: int = 3600

    # a broken node is always free, so it can get the next job as well
    retry_seconds: int = 600
    # how many times in a row a job without progress is sent again
    max_resubmit: int = 2
    # after so many broken nodes in a row it is more likely the image than the nodes
    max_broken: int = 3

    # how much of the output of a failed job goes into the log
    last_lines: int = 40


@dataclass
class JobSeries:
    """A command that runs as one job after another, each of which continues the one before."""

    tag: str  # its name, and that of its directory
    walltime: int  # seconds one job may take
    jobs: int  # how many jobs it may use, without those that are sent again
    clusters: list[str]  # the sites `arcsub` can choose from
    steps: list[str] = field(default_factory=list)  # names of the steps of a chain, empty for any other command

    state: str = "waiting"  # `waiting`, the ARC state of its job, or one of `_CLOSED`
    since: float = 0.0  # when `state` last changed, in seconds since the epoch
    job: int = 1  # which of the `jobs` it is at, the same one when a job is sent again
    tries: int = 0  # how many jobs in a row ended without progress
    broken: int = 0  # how many jobs in a row made way on a broken node
    submitted: int = 0  # how many jobs were sent, with those that were sent again
    job_id: str = ""  # address of the job on the site, empty without one
    held: list[str] = field(default_factory=list)  # addresses of the jobs that still wait on broken nodes
    send_after: float = 0.0  # no job is sent before this time, in seconds since the epoch
    progress: dict[str, dict[str, Any]] = field(default_factory=dict)  # of the last results, keyed by training

    @property
    def is_open(self) -> bool:
        return self.state not in _CLOSED


def read_results(path: Path, tag: str) -> dict[str, dict[str, Any]]:
    """The progress files in the results of a job, keyed by the name of the training."""
    folder = f"output/logs/{PROGRESS_DIR}/{tag}"

    progress: dict[str, dict[str, Any]] = {}
    with tarfile.open(path) as archive:
        for member in archive:
            name = Path(member.name)
            file = archive.extractfile(member)
            if file is not None and str(name.parent) == folder and name.suffix == ".json":
                progress[name.stem] = json.load(file)

    return progress


def read_site_error(job_dir: Path) -> str:
    """Why a job failed, as the site says it, for example because it was over its limit."""
    failed = job_dir / "arc" / "failed"
    if not failed.exists():
        return ""

    return failed.read_text().strip()


def read_printed_progress(output: str, progress_line: str) -> dict[str, dict[str, Any]]:
    """The last progress that a job printed for each of its trainings."""
    # there can be a progress bar in front of them, and the last one may be half written
    lines = re.findall(rf"{progress_line} (\S+) (\{{.*\}})$", output, flags=re.MULTILINE)

    return {name: json.loads(values) for name, values in lines}


def has_progressed(before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]]) -> bool:
    """Whether a training has a later checkpoint than before, or a step of a chain got done."""
    for name, values in after.items():
        old = before.get(name, {})
        if values["state"] == "done" and old.get("state") != "done":
            return True

        if values.get("saved", 0) > old.get("saved", 0):
            return True

    return False


class ArcSubmitter:
    """Send commands to an ARC site as series of short jobs, and track them until they are done.

    A short job starts much sooner than a long one. Each series has the directory `<directory>/<tag>`, with its job
    files in `batch`, the logs of every job, the results of the last one and `state.json`. Nothing else is needed to go
    on, so the process that tracks the jobs can end at any time.

    Parameters
    ----------
    directory : Path
        Where the directories of the series are.
    poll_interval : int
        Seconds between two looks at the jobs.
    """

    def __init__(self, directory: Path, poll_interval: int = 30) -> None:
        self.directory = directory
        self.poll_interval = poll_interval
        self.worker_spec = WorkerSpec()
        self.submit_spec = SubmitSpec()
        self.joblist = directory / "jobs.joblist"

        self.arc_dir, self.arc_env = self._resolve_arc_client()

        # what the running jobs print, only for the table
        self._printed: dict[str, dict[str, dict[str, Any]]] = {}
        self._locks: dict[str, TextIO] = {}
        self._warned: set[str] = set()

    def _resolve_arc_client(self, system_dir: str = "/usr/bin") -> tuple[str, dict[str, str] | None]:
        """Where to run the `arc*` clients from, and the environment to give them."""
        library_path = os.environ.get("LD_LIBRARY_PATH", "")
        if "/emi/" not in library_path:
            return "", None

        if not Path(system_dir, "arcsub").exists():
            return "", None

        kept: list[str] = []
        for entry in library_path.split(":"):
            if "/emi/" not in entry:
                kept.append(entry)

        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = ":".join(kept)

        logger.info(f"Arc commands from `lsetup rucio` cannot run in this environment, using {system_dir} instead.")

        return system_dir, env

    def _run_arc(self, argv: list[str], timeout: int = 300) -> str:
        """Run an ARC command and return what it prints."""
        name = argv[0]
        if self.arc_dir:
            argv = [str(Path(self.arc_dir, name)), *argv[1:]]

        try:
            result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=self.arc_env)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(f"{name} took more than {timeout} s.") from error

        if result.returncode != 0:
            raise RuntimeError(f"{name} exited {result.returncode}: {(result.stderr or result.stdout).strip()}")

        return result.stdout

    def _state_file(self, tag: str) -> Path:
        return self.directory / tag / "state.json"

    def _killed_file(self, tag: str) -> Path:
        return self.directory / tag / "killed"

    def exists(self, tag: str) -> bool:
        return self._state_file(tag).exists()

    def save(self, series: JobSeries) -> None:
        path = self._state_file(series.tag)
        partial = path.with_suffix(".tmp")
        partial.write_text(json.dumps(asdict(series), indent=2))
        partial.replace(path)

    def load(self, tags: list[str]) -> list[JobSeries]:
        """The series with these tags, all of them when there are no tags."""
        paths = [self._state_file(tag) for tag in tags]
        if not tags:
            paths = sorted(self.directory.glob("*/state.json"))

        all_series: list[JobSeries] = []
        for path in paths:
            if not path.exists():
                raise ValueError(f"There are no jobs with the tag {path.parent.name!r} in {self.directory}.")

            all_series.append(JobSeries(**json.loads(path.read_text())))

        return all_series

    def lock(self, series: JobSeries) -> bool:
        """Whether this process may send the jobs of a series, only one can. It holds the lock until the series ends."""
        file = (self.directory / series.tag / "lock").open("w")
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            file.close()
            return False

        self._locks[series.tag] = file
        return True

    def _set_state(self, series: JobSeries, state: str) -> None:
        if state != series.state:
            series.state = state
            series.since = time.time()

        self.save(series)

        # another process may take it up again or delete it while this one goes on with the others
        if not series.is_open and series.tag in self._locks:
            self._locks.pop(series.tag).close()

    def check_proxy(self, seconds: int) -> None:
        """Raise without a valid proxy, and warn when it ends before `seconds` are over."""
        left = int(self._run_arc(["arcproxy", "-i", "validityLeft"]))
        if left <= 0:
            raise RuntimeError("Your grid proxy has ended, make a new one with `arcproxy`.")

        if left < seconds:
            logger.warning(
                f"Your grid proxy ends in {left / 3600:.0f} h and the jobs can take {seconds / 3600:.0f} h. "
                "Make a new one before that, the jobs go on with it."
            )

    def submit(self, series: JobSeries) -> None:
        """Send the next job of a series."""
        batch = self.directory / series.tag / "batch"
        continues = (self.directory / series.tag / self.worker_spec.results_name).exists()
        ids_file = batch / f"{series.tag}.ids"

        def known_ids() -> list[str]:
            return ids_file.read_text().split() if ids_file.exists() else []

        # there is one more id when this process ended right after it had sent the job
        if len(known_ids()) <= series.submitted:
            argv = ["arcsub"]
            for cluster in series.clusters:
                argv += ["-C", cluster]

            xrsl = batch / (f"{series.tag}_continue.xrsl" if continues else f"{series.tag}.xrsl")
            output = self._run_arc(
                [*argv, "-j", str(self.joblist), "-o", str(ids_file), str(xrsl)],
                timeout=self.submit_spec.transfer_seconds,
            )
            if len(known_ids()) <= series.submitted:
                raise RuntimeError(f"arcsub gave no job id for {xrsl}: {output.strip()}")

        ids = known_ids()
        series.submitted = len(ids)
        series.job_id = ids[-1]
        self._set_state(series, "submitted")
        logger.info(f"{series.tag}: sent job {series.job}/{series.jobs}, {series.job_id}")

    def query(self, all_series: list[JobSeries]) -> dict[str, str]:
        """The state of every job, keyed by its id. It also reads what the running jobs print."""
        ids: list[str] = []
        for series in all_series:
            ids += [job_id for job_id in (series.job_id, *series.held) if job_id]

        if not ids:
            return {}

        output = self._run_arc(["arcstat", "-J", "-j", str(self.joblist), *ids])
        # its warnings come first, such as the one about a job that was ended by hand
        states = {job["id"]: job["state"] for job in json.loads(output[output.index("{") :])["jobs"]}

        for series in all_series:
            if states.get(series.job_id) == "Running":
                # there is no output yet in the first moments
                with contextlib.suppress(RuntimeError):
                    printed = self._run_arc(["arccat", "-j", str(self.joblist), series.job_id])
                    self._printed[series.tag] = read_printed_progress(printed, self.worker_spec.progress_line)
                    if self.worker_spec.holding_line in printed:
                        states[series.job_id] = "Holding"

        return states

    def fetch(self, series: JobSeries, arc_state: str) -> tuple[dict[str, dict[str, Any]] | None, bool]:
        """Download an ended job. Returns its progress, `None` when it left no results, and whether all of it came."""
        directory = self.directory / series.tag
        download = directory / "download"
        job_dir = directory / f"job_{series.submitted}"

        # both are left over when this process ended while it fetched the job
        for path in (download, job_dir):
            shutil.rmtree(path, ignore_errors=True)

        download.mkdir()
        is_complete = True
        try:
            # the site keeps the job until its results are safe here
            argv = ["arcget", "-k", "-j", str(self.joblist), "-D", str(download), series.job_id]
            self._run_arc(argv, timeout=self.submit_spec.transfer_seconds)
        except RuntimeError as error:
            if arc_state == "Finished":
                raise

            is_complete = False
            logger.warning(f"{series.tag}: could not get all of {series.job_id}, it stays on the site: {error}")

        for path in download.iterdir():
            path.rename(job_dir)

        download.rmdir()

        results = job_dir / self.worker_spec.results_name
        if not results.exists():
            return None, is_complete

        try:
            progress = read_results(results, series.tag)
        except tarfile.ReadError as error:
            logger.warning(f"{series.tag}: {results} is damaged: {error}")
            return None, is_complete

        results.replace(directory / self.worker_spec.results_name)

        return progress, is_complete

    def end_job(self, series: JobSeries, arc_state: str) -> None:
        """Fetch an ended job and decide what comes after it.

        A job that made progress counts, however it ended. Without progress the same job is sent again. If its node
        was broken or the batch system ended it before it could start, that is not a failure of the job.
        """
        progress, is_complete = self.fetch(series, arc_state)
        job_id = series.job_id
        job_dir = self.directory / series.tag / f"job_{series.submitted}"

        if arc_state != "Finished":
            logger.warning(f"{series.tag}: the job {arc_state.lower()}. {self._reason(job_dir)}")

        is_done = False
        output = job_dir / "run.out"
        if output.exists():
            has_started = self.worker_spec.broken_line not in output.read_text(errors="replace")
        else:
            has_started = not read_site_error(job_dir).startswith("LRMS error")

        if not has_started:
            retry_seconds = self.submit_spec.retry_seconds
            series.send_after = time.time() + retry_seconds
            logger.info(f"{series.tag}: it never started, sending it again in {retry_seconds // 60} minutes.")
        elif progress is None or not has_progressed(series.progress, progress):
            series.tries += 1
        else:
            series.tries = 0

        if has_started:
            series.broken = 0

        if progress is not None:
            series.progress = progress
            # only a training and a chain write their progress, for any other command it is enough to end well
            is_done = arc_state == "Finished" and all(values["state"] == "done" for values in progress.values())

        series.job_id = ""
        self._printed.pop(series.tag, None)

        if not has_started:
            self._set_state(series, "waiting")
        elif is_done:
            self.close(series, "done")
        elif series.tries > self.submit_spec.max_resubmit:
            self.close(series, "failed")
        elif series.tries > 0:
            self._set_state(series, "waiting")
        elif series.job < series.jobs:
            series.job += 1
            self._set_state(series, "waiting")
        else:
            self.close(series, "failed" if arc_state == "Failed" else "out of time")

        if is_complete:
            self._clean_job(job_id)

    def _clean_job(self, job_id: str) -> None:
        """Remove an ended job from the site, which does it itself after some days."""
        with contextlib.suppress(RuntimeError):
            self._run_arc(["arcclean", "-j", str(self.joblist), job_id])

    def close(self, series: JobSeries, state: str) -> None:
        """End a series and unpack its results."""
        directory = self.directory / series.tag
        self._set_state(series, state)

        message = f"{series.tag}: {state} after {series.submitted} job(s)."
        results = directory / self.worker_spec.results_name
        if results.exists():
            # for example without space on the disk, which must not end the other series
            if subprocess.run(["tar", "-xf", results.name, "output"], cwd=directory).returncode == 0:
                message += f" The results are in {directory / 'output'}."
            else:
                message += f" Could not unpack the results in {results}."

        if state == "done":
            logger.info(message)
        else:
            logger.warning(f"{message} To go on: seesawml arc track {series.tag} --total <hours>")

    def _reason(self, job_dir: Path) -> str:
        """What the site says about a failed job, and the last lines of its output."""
        reason = ""
        error = read_site_error(job_dir)
        if error:
            reason = f"The site says: {error}. "

        output = job_dir / "run.out"
        if not output.exists():
            return f"{reason}It left no output."

        lines: list[str] = []
        for line in output.read_text(errors="replace").splitlines():
            if f"{self.worker_spec.progress_line} " not in line:
                lines.append(line)

        last_lines = "\n".join(lines[-self.submit_spec.last_lines :])
        return f"{reason}Its last lines:\n{last_lines}"

    def update(self, all_series: list[JobSeries]) -> None:
        """Do what is due now: fetch the jobs that ended and send the next ones."""
        open_series = [series for series in all_series if series.is_open]
        states = self.query(open_series)

        for series in open_series:
            held: list[str] = []
            for job_id in series.held:
                if states.get(job_id) in self.submit_spec.ended_states:
                    self._clean_job(job_id)
                elif job_id in states:
                    # one that was ended by hand has no state
                    held.append(job_id)

            series.held = held

            # one that fails must not hold up the others
            try:
                self._update_one(series, states.get(series.job_id))
            except RuntimeError as error:
                self._warn(f"{series.tag}: {error}")

    def _leave_broken_node(self, series: JobSeries) -> None:
        """Make way for the next job. The one on the broken node waits for it, keeps it away from there and ends."""
        printed = self._run_arc(["arccat", "-j", str(self.joblist), series.job_id])
        for line in printed.splitlines():
            if self.worker_spec.broken_line in line:
                logger.warning(f"{series.tag}: {line}")

        # it is not fetched, and nothing else names the node
        job_dir = self.directory / series.tag / f"job_{series.submitted}"
        job_dir.mkdir(exist_ok=True)
        (job_dir / "run.out").write_text(printed)

        series.broken += 1
        if series.broken >= self.submit_spec.max_broken:
            retry_seconds = self.submit_spec.retry_seconds
            series.send_after = time.time() + retry_seconds
            logger.warning(
                f"{series.tag}: {series.broken} broken nodes in a row, sending it again in {retry_seconds // 60} minutes."
            )

        series.held.append(series.job_id)
        series.job_id = ""
        self._printed.pop(series.tag, None)
        self._set_state(series, "waiting")

    def _update_one(self, series: JobSeries, arc_state: str | None) -> None:
        if self._killed_file(series.tag).exists():
            # the process that wrote the file could not end a job that this one had only just sent
            self._kill_jobs(series)
            self._set_state(series, "killed")
            return None

        if series.job_id and arc_state is None:
            # `arcstat` says the same when it cannot reach the site, so the job may still run
            raise RuntimeError(
                f"The site gives no state for {series.job_id}. "
                f"If it has forgotten the job: seesawml arc kill {series.tag}"
            )

        if arc_state in self.submit_spec.ended_states:
            self.end_job(series, arc_state)
        elif arc_state == "Holding":
            self._leave_broken_node(series)
        elif arc_state is not None and arc_state.lower() != series.state:
            self._set_state(series, arc_state.lower())
            logger.info(f"{series.tag}: job {series.job}/{series.jobs} is {series.state}.")

        if series.state == "waiting" and time.time() >= series.send_after:
            self.submit(series)

    def _warn(self, message: str) -> None:
        """Log an error that may go away. The same one can come at every look for hours."""
        if message not in self._warned:
            self._warned.add(message)
            logger.warning(f"{message}\nTrying again every {self.poll_interval} s.")

    def track(self, all_series: list[JobSeries]) -> None:
        """Keep the jobs going until every series has ended, and show them in a table."""
        with Live(console=CONSOLE, get_renderable=lambda: self.table(all_series), refresh_per_second=1):
            while True:
                try:
                    self.update(all_series)
                except RuntimeError as error:
                    self._warn(str(error))

                if not any(series.is_open for series in all_series):
                    break

                time.sleep(self.poll_interval)

        failed = [series.tag for series in all_series if series.state == "failed"]
        if failed:
            raise RuntimeError(f"Failed: {', '.join(failed)}.")

    def reopen(self, series: JobSeries, total: int | None) -> None:
        """Let a series that has ended go on from its last results, for `total` seconds in all its jobs."""
        if series.state == "done":
            return None

        if total is not None:
            series.jobs = math.ceil(total / series.walltime)

        if series.state == "out of time":
            series.job += 1

        if series.job > series.jobs:
            raise ValueError(f"{series.tag} has used up its {series.jobs} job(s), give it more with --total.")

        self._killed_file(series.tag).unlink(missing_ok=True)

        if not series.is_open:
            series.tries = 0
            series.broken = 0
            series.job_id = ""
            self._set_state(series, "waiting")

        self.save(series)

    def _kill_jobs(self, series: JobSeries) -> None:
        """End the jobs of a series. One that the site no longer has does not run either."""
        errors: list[str] = []
        for job_id in (series.job_id, *series.held):
            if not job_id:
                continue

            try:
                self._run_arc(["arckill", "-j", str(self.joblist), job_id])
            except RuntimeError as error:
                if "Job not found" not in str(error):
                    errors.append(str(error))

        if errors:
            raise RuntimeError("\n".join(errors))

        series.job_id = ""
        series.held = []

    def kill(self, series: JobSeries) -> None:
        """End a series and its jobs. A process that tracks it finds the file and sends nothing more."""
        self._killed_file(series.tag).touch()
        self._kill_jobs(series)
        self.close(series, "killed")

    def clean(self, series: JobSeries) -> None:
        """Delete the directory of a series that has ended, with its results."""
        directory = self.directory / series.tag
        shutil.rmtree(directory)
        logger.info(f"{series.tag}: deleted {directory}.")

    def look(self, all_series: list[JobSeries]) -> None:
        """Read the state of the jobs for the table, without doing anything about it."""
        states = self.query(all_series)
        for series in all_series:
            series.state = states.get(series.job_id, series.state).lower()

    def table(self, all_series: list[JobSeries]) -> Table:
        table = Table(box=SIMPLE_HEAD, pad_edge=False)
        for name in ("Training", "Job", "State", "For", "Step", "Loss", "Left"):
            table.add_column(name, no_wrap=True)

        for series in all_series:
            progress = self._printed.get(series.tag, series.progress)

            duration = ""
            if series.is_open and series.since:
                minutes = int(time.time() - series.since) // 60
                duration = f"{minutes // 60}:{minutes % 60:02d}"

            cells = _progress_cells(progress, series.tag)
            table.add_row(series.tag, f"{series.job}/{series.jobs}", _state_text(series.state), duration, *cells)

            for step in series.steps:
                state = progress.get(step, {}).get("state", "waiting")
                table.add_row(f"  {step}", "", _state_text(state), "", *_progress_cells(progress, step))

        return table


def _state_text(state: str) -> str:
    style = _STYLES.get(state)

    return state if style is None else f"[{style}]{state}[/{style}]"


def _progress_cells(progress: dict[str, dict[str, Any]], name: str) -> tuple[str, str, str]:
    """The step, the loss and the time left of one training."""
    values = progress.get(name, {})
    if "step" not in values:
        return "", "", ""

    step = str(values["step"])
    if "steps" in values:
        step += f"/{values['steps']} {100 * values['step'] // values['steps']}%"

    loss = f"{values['loss']:.4f}" if "loss" in values else ""

    left = ""
    if values["state"] == "running" and "seconds_left" in values:
        left = f"{values['seconds_left'] / 3600:.1f} h"

    return step, loss, left
