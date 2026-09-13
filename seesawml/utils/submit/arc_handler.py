import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from seesawml.utils.logging import logger

# rootless build with `always use nv = no` and `use nvidia-container-cli = no`.
APPTAINER = "/cvmfs/oasis.opensciencegrid.org/mis/apptainer/current/bin/apptainer"

# the container has to see the filesystem the symlink points at
CACHE_FILESYSTEMS = ("/cvmfs", "/exa5", "/ceph")

IMAGE_NAME = "seesawml.sif"
RESULTS_NAME = "results.tar"
PREPARED_NAME = "arc_prepared.tar"

# what `seesawml prepare` leaves in ANALYSIS_ML_RESULTS_DIR and training reads back
PREPARED_DIRS = ("scalers", "class_weights", "mc_class_weights")


class ArcHandler:
    def __init__(
        self,
        batch_path: str,
        log_path: str,
        base_dir: str,
        gpus: int = 1,
        binds: list[tuple[str, str]] | None = None,
    ) -> None:
        """A class to describe batch jobs for a NorduGrid ARC computing element.

        Attributes
        ----------
        batch_path : Path
            Path where the xRSL and the two shell scripts which are created will
            be stored.
        log_path : Path
            Path where the downloaded job logs will be stored.
        base_dir : Path
            Directory the submitting side stages from. The job itself always
            runs in the session directory ARC gives it.
        gpus : int
            GPUs the job asks for. Shapes the generated bash, not the xRSL.
        binds : list of (source, destination)
            Extra paths to bind into the container.

        Methods
        -------
        send_job(command: str, tag: str = "ml_job"):
            Write the worker script, the payload script and the xRSL.

        References
        ----------
        [1] - https://www.nordugrid.org/arc/arc7/users/xrsl.html
        [2] - https://doc.vega.izum.si/arc/

        """
        self.batch_path = Path(batch_path)
        self.log_path = Path(log_path)
        self.base_dir = Path(base_dir) if base_dir else Path.cwd()
        self.gpus = gpus
        self.binds = binds or []
        self._tag = "ml_job"

        self._xrsl_options: dict[str, Any] = {}
        self._input_files: dict[str, tuple[str, str | None]] = {}
        self._output_files: dict[str, str] = {}
        self._runtime_environments: list[tuple[str, str | None]] = []

    def __setitem__(self, key: str, value: Any) -> None:
        self._xrsl_options[key] = value

    def add_input(self, target: str, source: str, cache: str | None = None) -> None:
        """Stage `source` into the session directory as `target`.

        `cache` is the ARC cache policy without its keyword, so `invariant` or
        `check`. `invariant` stages the file as a symlink into the cache and
        copies no bytes.
        """
        if "/" in target:
            raise ValueError(f"inputFiles target {target!r} has a '/' in it. Give it a flat name.")

        if target in self._input_files:
            raise ValueError("Two sources cannot share one flat name.")

        self._input_files[target] = (source, cache)

    def staged_targets(self) -> list[str]:
        """The names the job stages, in the flat session directory."""
        return list(self._input_files)

    def add_output(self, source: str, destination: str = "") -> None:
        """Bring `source` back from the session directory. An empty destination
        leaves the file for `arcget` to download.
        """
        if "/" in source:
            raise ValueError("outputFiles has a '/' in it. Collect the results into one flat archive first.")

        self._output_files[source] = destination

    def add_runtime_environment(self, name: str, argument: str | None = None) -> None:
        """Ask for one runtime environment. ENV/SINGULARITY reads its argument as
        the image to use, and `NULL` switches the site container off.
        """
        self._runtime_environments.append((name, argument))

    def worker_file_path(self, tag: str) -> Path:
        """Path of the worker script written for `tag` (single source of the naming scheme)."""
        return self.batch_path / f"arc_{tag}.sh"

    def payload_file_path(self, tag: str) -> Path:
        """Path of the payload script written for `tag`, run inside the container."""
        return self.batch_path / f"arc_payload_{tag}.sh"

    def xrsl_file_path(self, tag: str) -> Path:
        """Path of the job description written for `tag`."""
        return self.batch_path / f"{tag}.xrsl"

    def build_wheel(self, source_dir: str) -> Path:
        """Build a SeeSawML wheel and return its path."""
        if shutil.which("uv") is None:
            raise RuntimeError("uv is not on PATH, so the SeeSawML wheel cannot be built.")

        result = subprocess.run(
            ["uv", "build", "--wheel", "--out-dir", str(self.batch_path), source_dir],
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            raise RuntimeError(f"`uv build --wheel` failed for {source_dir}:\n{result.stderr}")

        wheels = sorted(self.batch_path.glob("*.whl"), key=lambda path: path.stat().st_mtime)
        if not wheels:
            raise RuntimeError(f"`uv build --wheel` reported success but left no wheel in {self.batch_path}.")

        logger.info(f"Built wheel {wheels[-1]}")

        return wheels[-1]

    def build_prepared_archive(self, results_dir: str, tag: str) -> Path | None:
        """Pack the prepared inputs `seesawml prepare` left in `results_dir` into a tarball."""
        present: list[str] = []
        for name in PREPARED_DIRS:
            if (Path(results_dir) / name).is_dir():
                present.append(name)

        if not present:
            return None

        archive = self.batch_path / f"prepared_{tag}.tar"
        result = subprocess.run(
            ["tar", "-cf", str(archive), "-C", results_dir, *present],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Could not pack {present} from {results_dir}:\n{result.stderr}")

        logger.info(f"Packed {', '.join(present)} from {results_dir} into {archive}")

        return archive

    def _format_value(self, value: Any) -> str:
        if isinstance(value, int):
            return str(value)

        return f'"{value}"'

    def _input_files_block(self) -> str:
        lines = ["(inputFiles="]
        for target, (source, cache) in self._input_files.items():
            if cache is None:
                lines.append(f'  ("{target}" "{source}")')
            else:
                lines.append(f'  ("{target}" "{source}" "cache={cache}")')

        lines.append(")")

        return "\n".join(lines)

    def _output_files_block(self) -> str:
        lines = ["(outputFiles="]
        for source, destination in self._output_files.items():
            lines.append(f'  ("{source}" "{destination}")')

        lines.append(")")

        return "\n".join(lines)

    def _runtime_environment_block(self) -> str:
        lines: list[str] = []
        for name, argument in self._runtime_environments:
            if argument is None:
                lines.append(f'(runtimeenvironment="{name}")')
            else:
                lines.append(f'(runtimeenvironment="{name}" "{argument}")')

        return "\n".join(lines)

    def _bind_block(self) -> str:
        lines = ['BINDS=(--bind "${WORK}:${WORK}")']

        # the staged inputs are symlinks into the ARC cache, so the filesystem
        # they point at has to be visible inside the container
        lines.append(f"for mount in {' '.join(CACHE_FILESYSTEMS)}; do")
        lines.append('    if [ -d "${mount}" ]; then')
        lines.append('        BINDS+=(--bind "${mount}")')
        lines.append("    fi")
        lines.append("done")

        for source, destination in self.binds:
            lines.append(f'BINDS+=(--bind "{source}:{destination}")')

        return "\n".join(lines)

    def _make_worker_script(self) -> Path:
        worker_file = self.worker_file_path(self._tag)
        payload_name = self.payload_file_path(self._tag).name
        nv_flag = "--nv " if self.gpus > 0 else ""

        with worker_file.open("w") as fw:
            fw.write(
                f"""#!/bin/bash
# {self._tag} ARC worker script
set -uo pipefail

APPTAINER={APPTAINER}
IMAGE={IMAGE_NAME}
export WORK=$(pwd)

echo "Hostname:    $(hostname)"
echo "Session dir: ${{WORK}}"
echo "CUDA_VISIBLE_DEVICES: ${{CUDA_VISIBLE_DEVICES:-<none>}}"
ls -la

if [ ! -x "${{APPTAINER}}" ]; then
    echo "FATAL: ${{APPTAINER}} is missing, CVMFS is not mounted on this node"
    exit 1
fi
if [ ! -f "${{IMAGE}}" ]; then
    echo "FATAL: ${{IMAGE}} was not staged"
    exit 1
fi

# the site sets these for its own container and they would leak into ours
unset APPTAINER_BIND SINGULARITY_BIND APPTAINER_CONTAINER SINGULARITY_CONTAINER
unset APPTAINER_NAME SINGULARITY_NAME APPTAINER_ENVIRONMENT SINGULARITY_ENVIRONMENT
export APPTAINER_TMPDIR="${{WORK}}/apptainer_tmp"
export APPTAINER_CACHEDIR="${{WORK}}/apptainer_cache"

# matplotlib and uv write into home, which for a grid pool account is a path on
# a read-only filesystem. Keep their caches in the session directory.
export MPLCONFIGDIR="${{WORK}}/tmp/matplotlib"
export XDG_CACHE_HOME="${{WORK}}/tmp/cache"

# only the session directory is writable, and it is wiped when the job ends
export ANALYSIS_ML_CONFIG_DIR="${{WORK}}"
export ANALYSIS_ML_DATA_DIR="${{WORK}}"
export ANALYSIS_ML_NTUPLES_DIR="${{WORK}}"
export ANALYSIS_ML_OUTPUT_DIR="${{WORK}}/output"
export ANALYSIS_ML_RESULTS_DIR="${{ANALYSIS_ML_OUTPUT_DIR}}/results"
export ANALYSIS_ML_MODELS_DIR="${{ANALYSIS_ML_OUTPUT_DIR}}/models"
export ANALYSIS_ML_LOGS_DIR="${{ANALYSIS_ML_OUTPUT_DIR}}/logs"

# TmpStager copies the parent directory of every source and dereferences
# symlinks, which would pull the whole dataset off the cache onto this node
unset ANALYSIS_ML_USE_TMP

export TMPDIR="${{WORK}}/tmp"
export OMP_NUM_THREADS=1
export COLUMNS=200
export PYTHONFAULTHANDLER=1

mkdir -p "${{APPTAINER_TMPDIR}}" "${{APPTAINER_CACHEDIR}}" "${{TMPDIR}}" \\
    "${{ANALYSIS_ML_RESULTS_DIR}}" "${{ANALYSIS_ML_MODELS_DIR}}" "${{ANALYSIS_ML_LOGS_DIR}}" \\
    "${{MPLCONFIGDIR}}" "${{XDG_CACHE_HOME}}"

# scalers and class weights fitted elsewhere, see --prepared
if [ -f {PREPARED_NAME} ]; then
    echo "Unpacking prepared inputs into ${{ANALYSIS_ML_RESULTS_DIR}}"
    tar -xf {PREPARED_NAME} -C "${{ANALYSIS_ML_RESULTS_DIR}}"
    ls "${{ANALYSIS_ML_RESULTS_DIR}}"
fi

{self._bind_block()}

{self._nproc_block()}

"${{APPTAINER}}" exec {nv_flag}--home "${{WORK}}" "${{BINDS[@]}}" --pwd "${{WORK}}" \\
    "${{IMAGE}}" /bin/bash "./{payload_name}"
RC=$?
echo "Payload exit code: ${{RC}}"

cp "{self._tag}.yaml" "${{ANALYSIS_ML_OUTPUT_DIR}}/" 2> /dev/null
echo "Creating the results archive..."
tar -cf {RESULTS_NAME} -C "${{WORK}}" output
ls -lh {RESULTS_NAME}

exit ${{RC}}
"""
            )
        worker_file.chmod(0o755)
        logger.info(f"Created worker file {worker_file}")

        return worker_file

    def _nproc_block(self) -> str:
        """Bash that counts the GPUs the batch system really gave us.

        ENV/MULTIGPU is marked installednotverified by the site, so a job that
        asks for four can still be given one. Counting on the node keeps that
        case running instead of failing in Lightning.
        """
        if self.gpus < 1:
            return "export SEESAWML_NPROC=0"

        return f"""REQUESTED_GPUS={self.gpus}
VISIBLE_GPUS="${{SLURM_GPUS_ON_NODE:-}}"
if [ -z "${{VISIBLE_GPUS}}" ] && command -v nvidia-smi > /dev/null; then
    VISIBLE_GPUS=$(nvidia-smi -L | wc -l)
fi
if [ -z "${{VISIBLE_GPUS}}" ] || [ "${{VISIBLE_GPUS}}" -lt 1 ]; then
    VISIBLE_GPUS=1
fi
if [ "${{VISIBLE_GPUS}}" -gt "${{REQUESTED_GPUS}}" ]; then
    export SEESAWML_NPROC="${{REQUESTED_GPUS}}"
else
    export SEESAWML_NPROC="${{VISIBLE_GPUS}}"
fi
echo "Asked for ${{REQUESTED_GPUS}} GPU(s), the node gave ${{VISIBLE_GPUS}}, running ${{SEESAWML_NPROC}} rank(s)."
export NCCL_DEBUG=INFO"""

    def _make_payload_script(self, command: str) -> Path:
        payload_file = self.payload_file_path(self._tag)

        with payload_file.open("w") as fp:
            fp.write(
                f"""#!/bin/bash
# {self._tag} payload, runs inside the SeeSawML container
set -uo pipefail

{command}
"""
            )
        payload_file.chmod(0o755)
        logger.info(f"Created payload file {payload_file}")

        return payload_file

    def _make_xrsl(self, worker_file: Path) -> Path:
        xrsl_file = self.xrsl_file_path(self._tag)

        lines = ["&", f'(executable="{worker_file.name}")']
        for key, value in self._xrsl_options.items():
            if value is None:
                continue

            lines.append(f"({key}={self._format_value(value)})")

        lines.append(self._input_files_block())
        lines.append(self._output_files_block())
        lines.append(self._runtime_environment_block())

        # arccat and the downloaded logs depend on these, so they are not options
        lines.append('(stdout="run.out")')
        lines.append("(join=yes)")
        lines.append('(gmlog="arc")')

        xrsl_file.write_text("\n".join(lines) + "\n")
        logger.info(f"Created job description {xrsl_file}")

        return xrsl_file

    def send_job(self, command: str, tag: str = "ml_job") -> Path:
        self._tag = tag

        payload_file = self._make_payload_script(command)
        worker_file = self._make_worker_script()

        self.add_input(worker_file.name, str(worker_file))
        self.add_input(payload_file.name, str(payload_file))
        self.add_output(RESULTS_NAME)

        xrsl_file = self._make_xrsl(worker_file)

        logger.info("Generated job files successfully.")

        return xrsl_file


class ArcDriver:
    def __init__(
        self,
        clusters: list[str],
        out_dir: str,
        joblist: str,
        max_resubmit: int = 0,
        poll_interval: int = 60,
    ) -> None:
        """Submit an xRSL job to one of `clusters`, follow it, and download its results."""
        self.clusters = clusters
        self.out_dir = Path(out_dir)
        self.joblist = Path(joblist)
        self.ids_file = self.joblist.with_suffix(".ids")
        self.max_resubmit = max_resubmit
        self.poll_interval = poll_interval

        self.arc_dir, self.arc_env = self._resolve_arc_client()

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

    def _run_arc(self, argv: list[str], timeout: int = 300) -> subprocess.CompletedProcess[str]:
        if self.arc_dir:
            argv = [str(Path(self.arc_dir, argv[0])), *argv[1:]]

        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=self.arc_env)

    def _known_ids(self) -> list[str]:
        if not self.ids_file.exists():
            return []

        ids: list[str] = []
        for line in self.ids_file.read_text().splitlines():
            stripped = line.strip()
            if stripped:
                ids.append(stripped)

        return ids

    def submit(self, xrsl_path: Path) -> str:
        """Submit `xrsl_path` and return the new job id."""
        before = len(self._known_ids())

        argv = ["arcsub"]
        for cluster in self.clusters:
            argv += ["-C", cluster]

        argv += ["-j", str(self.joblist), "-o", str(self.ids_file), str(xrsl_path)]

        result = self._run_arc(argv)
        if result.returncode != 0:
            raise RuntimeError(
                f"arcsub exited {result.returncode} for {xrsl_path}:\n{result.stderr}\n"
                f"Check your proxy with `arcproxy -I`, and the job description with "
                f"`arcsub -x -C {self.clusters[0]} {xrsl_path}`."
            )

        after = self._known_ids()
        if len(after) <= before:
            raise RuntimeError(
                f"arcsub exited 0 but appended no job id to {self.ids_file}. Its output was:\n{result.stdout}"
            )

        return after[-1]

    def select(self, job_ids: list[str], state: str) -> list[str]:
        """Job ids that are in the ARC general state `state`."""
        result = self._run_arc(["arcstat", "-j", str(self.joblist), "-s", state, "-p", *job_ids])

        selected: list[str] = []
        for line in result.stdout.splitlines():
            stripped = line.strip()
            if stripped in job_ids:
                selected.append(stripped)

        return selected

    def status_text(self, job_ids: list[str]) -> str:
        """The human-readable status block for `job_ids`."""
        return self._run_arc(["arcstat", "-j", str(self.joblist), *job_ids]).stdout.strip()

    def tail(self, job_id: str, lines: int = 60) -> str:
        """The last `lines` of a job's standard output, while it is still on the site."""
        result = self._run_arc(["arccat", "-j", str(self.joblist), job_id])

        return "\n".join(result.stdout.splitlines()[-lines:])

    def collect(self, job_ids: list[str]) -> list[Path]:
        """Download `job_ids` into the output directory and return the new directories."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        before = set(self.out_dir.iterdir())

        result = self._run_arc(
            ["arcget", "-j", str(self.joblist), "-D", str(self.out_dir), *job_ids],
            timeout=3600,
        )
        if result.returncode != 0:
            raise RuntimeError(f"arcget exited {result.returncode}:\n{result.stderr}")

        downloaded: list[Path] = []
        for path in sorted(self.out_dir.iterdir()):
            if path not in before:
                downloaded.append(path)

        return downloaded

    def clean(self, job_ids: list[str]) -> None:
        """Remove `job_ids` from the site. There is no `arcresub` in ARC 7, so a
        resubmission is a clean followed by a fresh submit.
        """
        self._run_arc(["arcclean", "-j", str(self.joblist), *job_ids])

    def run(self, xrsl_path: Path) -> Path:
        """Submit, follow, and download. Returns the downloaded job directory."""
        job_ids = [self.submit(xrsl_path)]
        logger.info(f"Submitted {job_ids[0]}")
        self.log_follow_commands(job_ids[0])

        resubmits = 0
        while True:
            logger.info(self.status_text(job_ids))

            finished = self.select(job_ids, "Finished")
            if finished:
                downloaded = self.collect(finished)
                logger.info(f"Results in {downloaded[0]}")

                return downloaded[0]

            failed = self.select(job_ids, "Failed") + self.select(job_ids, "Killed")
            if failed:
                logger.info(f"Last lines of {failed[0]}:\n{self.tail(failed[0])}")

                if resubmits >= self.max_resubmit:
                    raise RuntimeError(
                        f"Job {failed[0]} failed {resubmits + 1} time(s). Its last lines are above and "
                        f"the full log is under {self.out_dir}. Raise --max-resubmit to keep trying."
                    )

                self.clean(failed)
                job_ids = [self.submit(xrsl_path)]
                resubmits += 1
                logger.info(f"Resubmitted as {job_ids[0]} ({resubmits}/{self.max_resubmit})")
                continue

            time.sleep(self.poll_interval)

    def log_follow_commands(self, job_id: str) -> None:
        """Print the commands that follow the job by hand."""
        logger.opt(colors=True).info(f"Follow it with:  <bold>arcstat -j {self.joblist} {job_id}</bold>")
        logger.opt(colors=True).info(f"Read it with:    <bold>arccat -j {self.joblist} {job_id}</bold>")
        logger.opt(colors=True).info(
            f"Download it:     <bold>arcget -j {self.joblist} -D {self.out_dir} {job_id}</bold>"
        )
        logger.opt(colors=True).info(f"Stop it with:    <bold>arckill -j {self.joblist} {job_id}</bold>")
