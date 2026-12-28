import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from seesawml.utils.logging import logger
from seesawml.utils.submit.progress import PROGRESS_DIR, PROGRESS_FILE_VARIABLE, STOP_TIME_VARIABLE


@dataclass(frozen=True)
class WorkerSpec:
    """The names, directories and times that are the same in every job."""

    # rootless build with `always use nv = no` and `use nvidia-container-cli = no`
    apptainer: str = "/cvmfs/oasis.opensciencegrid.org/mis/apptainer/current/bin/apptainer"

    # the container has to see the filesystem the symlink points at
    cache_filesystems: tuple[str, ...] = ("/cvmfs", "/exa5", "/ceph")

    # the session directory has another path in every job, but a training continues only with the same data paths
    job_dir: str = "/job"

    image_name: str = "seesawml.sif"
    results_name: str = "results.tar"

    # the results of the job before, for one that continues it
    previous_name: str = "arc_previous.tar"
    # the code PyTorch compiled, which goes to the next job with the results because compiling takes minutes
    compiled_name: str = "compiled"

    # what `seesawml prepare` leaves in ANALYSIS_ML_RESULTS_DIR and training reads back
    prepared_name: str = "arc_prepared.tar"
    prepared_dirs: tuple[str, ...] = ("scalers", "class_weights", "mc_class_weights")

    # what a job needs after its training stopped, to pack the results and copy them back from the node
    pack_seconds: int = 300
    # a command that did not stop by then is ended, because a job that reaches its walltime loses everything
    end_seconds: int = 150

    # the first word of the lines in which a job prints its progress files
    progress_line: str = "PROGRESS"
    # the first words of the line in which a job says that its node cannot run it
    broken_line: str = "BROKEN NODE"
    # the file in which it names the node
    broken_name: str = "broken_nodes"
    # the first words of the line in which it says that it waits for the next job, to keep that away from the node
    holding_line: str = "HOLDING NODE"
    # how long it waits, the site first has to stage the files of the next job
    holding_seconds: int = 1200


class ArcHandler:
    def __init__(
        self,
        batch_path: str,
        walltime: int,
        gpus: int = 1,
        nodes: int = 1,
        needs_all_gpus: bool = False,
    ) -> None:
        """A class to describe batch jobs for a NorduGrid ARC computing element.

        Attributes
        ----------
        batch_path : Path
            Path where the job descriptions and the two shell scripts which are
            created will be stored.
        walltime : int
            Seconds the job may take. The worker script stops it in time.
        gpus : int
            GPUs the job asks for on a node. Shapes the generated bash, not the xRSL.
        nodes : int
            Nodes the job asks for, which all run the payload. Also only for the bash.
        needs_all_gpus : bool
            End the job when the node gives fewer GPUs than asked for.

        Methods
        -------
        send_job(command: str, previous: Path, tag: str = "ml_job"):
            Write the worker script, the payload script, and the job
            descriptions of the first job and of one that continues it.

        References
        ----------
        [1] - https://www.nordugrid.org/arc/arc7/users/xrsl.html
        [2] - https://doc.vega.izum.si/arc/

        """
        self.batch_path = Path(batch_path)
        self.walltime = walltime
        self.gpus = gpus
        self.nodes = nodes
        self.needs_all_gpus = needs_all_gpus
        self.worker_spec = WorkerSpec()
        self._tag = "ml_job"

        self._xrsl_options: dict[str, Any] = {"walltime": f"{walltime // 60} minutes"}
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

    def xrsl_file_path(self, tag: str, continues: bool = False) -> Path:
        """Path of the job description written for `tag`, for the first job or for one that continues it."""
        return self.batch_path / (f"{tag}_continue.xrsl" if continues else f"{tag}.xrsl")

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
        for name in self.worker_spec.prepared_dirs:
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
        # the staged inputs are symlinks into the ARC cache, so the filesystem
        # they point at has to be visible inside the container
        lines = ["BINDS=()"]
        lines.append(f"for mount in {' '.join(self.worker_spec.cache_filesystems)}; do")
        lines.append('    if [ -d "${mount}" ]; then')
        lines.append('        BINDS+=(--bind "${mount}")')
        lines.append("    fi")
        lines.append("done")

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

APPTAINER={self.worker_spec.apptainer}
IMAGE={self.worker_spec.image_name}
SESSION=$(pwd)

# the session directory inside the container
export WORK={self.worker_spec.job_dir}

# the site counts the time before this script too, so its own number comes first
JOB_END="${{SLURM_JOB_END_TIME:-$(($(date +%s) + {self.walltime}))}}"
export {STOP_TIME_VARIABLE}=$((JOB_END - {self.worker_spec.pack_seconds}))

echo "Hostname:    $(hostname)"
echo "Session dir: ${{SESSION}}"
echo "Job ends at: $(date -d "@${{JOB_END}}")"
echo "CUDA_VISIBLE_DEVICES: ${{CUDA_VISIBLE_DEVICES:-<none>}}"
ls -la

{self._leave_node_block()}

if [ ! -x "${{APPTAINER}}" ]; then
    echo "{self.worker_spec.broken_line}: ${{APPTAINER}} is missing, CVMFS is not mounted on $(hostname)"
    hostname -s > {self.worker_spec.broken_name}
    leave_node
    exit 1
fi
if [ ! -f "${{IMAGE}}" ]; then
    echo "FATAL: ${{IMAGE}} was not staged"
    exit 1
fi

# the site sets these for its own container and they would leak into ours
unset APPTAINER_BIND SINGULARITY_BIND APPTAINER_CONTAINER SINGULARITY_CONTAINER
unset APPTAINER_NAME SINGULARITY_NAME APPTAINER_ENVIRONMENT SINGULARITY_ENVIRONMENT
export APPTAINER_TMPDIR="${{SESSION}}/apptainer_tmp"
export APPTAINER_CACHEDIR="${{SESSION}}/apptainer_cache"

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
export TORCHINDUCTOR_CACHE_DIR="${{WORK}}/{self.worker_spec.compiled_name}"

PROGRESS_DIR="output/logs/{PROGRESS_DIR}/{self._tag}"
export {PROGRESS_FILE_VARIABLE}="${{WORK}}/${{PROGRESS_DIR}}/{self._tag}.json"

# TmpStager copies the parent directory of every source and dereferences
# symlinks, which would pull the whole dataset off the cache onto this node
unset ANALYSIS_ML_USE_TMP

export OMP_NUM_THREADS=1
export COLUMNS=200
export PYTHONFAULTHANDLER=1

mkdir -p "${{APPTAINER_TMPDIR}}" "${{APPTAINER_CACHEDIR}}" tmp/matplotlib tmp/cache \\
    output/results output/models "${{PROGRESS_DIR}}" {self.worker_spec.compiled_name}

# scalers and class weights fitted elsewhere, see --prepared
if [ -f {self.worker_spec.prepared_name} ]; then
    echo "Unpacking prepared inputs into ${{ANALYSIS_ML_RESULTS_DIR}}"
    tar -xf {self.worker_spec.prepared_name} -C output/results
    ls output/results
fi

if [ -f {self.worker_spec.previous_name} ]; then
    echo "Continuing from the results of the job before"
    if ! tar -xf {self.worker_spec.previous_name}; then
        # without its checkpoint a training would start again, and replace the good results
        echo "FATAL: could not unpack {self.worker_spec.previous_name}"
        exit 1
    fi
    tar -xf {self.worker_spec.compiled_name}.tar.gz
    rm {self.worker_spec.previous_name}
fi

{self._bind_block()}

{self._nproc_block()}

{self._nodes_block()}

# only this output can be read while the job runs, `seesawml arc status` takes the progress from it
print_progress() {{
    for file in "${{PROGRESS_DIR}}"/*.json; do
        [ -f "${{file}}" ] && echo "{self.worker_spec.progress_line} $(basename "${{file}}" .json) $(cat "${{file}}")"
    done
}}
# a sleep that outlives this script must not keep its output open
(while sleep 60 &> /dev/null; do print_progress; done) &
PRINTER=$!

# the container has a TMPDIR of its own, the one of the node belongs to the site
timeout --kill-after=30 $((JOB_END - {self.worker_spec.end_seconds} - $(date +%s))) "${{ON_ALL_NODES[@]}}" \\
    "${{APPTAINER}}" exec {nv_flag}--home "${{SESSION}}:${{WORK}}" "${{BINDS[@]}}" --pwd "${{WORK}}" \\
    --env TMPDIR="${{WORK}}/tmp" "${{IMAGE}}" /bin/bash "./{payload_name}"
RC=$?
echo "Payload exit code: ${{RC}}"

kill "${{PRINTER}}"
print_progress

if [ -f {self.worker_spec.broken_name} ]; then
    leave_node
fi

cp "{self._tag}.yaml" output/ 2> /dev/null
echo "Creating the results archive..."
tar -I "gzip -1" -cf {self.worker_spec.compiled_name}.tar.gz {self.worker_spec.compiled_name}
tar -cf {self.worker_spec.results_name} output {self.worker_spec.compiled_name}.tar.gz
ls -lh {self.worker_spec.results_name}

exit ${{RC}}
"""
            )
        worker_file.chmod(0o755)
        logger.info(f"Created worker file {worker_file}")

        return worker_file

    def _leave_node_block(self) -> str:
        """Bash for a job on a broken node, which is always free and would get the next job as well.

        Slurm can keep a waiting job away from a node, but ARC has no option for it. So the job on the broken node stays
        until the next one with its name is in the queue, and does it for that one. The next one can also start at once,
        and its node can be broken too. Then the first one still stays, until a job waits or has run for 3 minutes.
        """
        interval = 10
        return f"""excluded_nodes() {{
    scontrol show job "$1" | grep -oP 'ExcNodeList=\\K[^(\\s]\\S*'
}}

leave_node() {{
    if ! command -v scontrol > /dev/null; then
        echo "There is no scontrol here, the next job can get this node again"
        return
    fi

    # with the nodes that this job was kept away from itself
    NODES=$( (cat {self.worker_spec.broken_name}; excluded_nodes "${{SLURM_JOB_ID}}") | paste -sd,)
    echo "{self.worker_spec.holding_line} until the next job is kept away from ${{NODES}}"

    # under another name, so that this one is not taken for the next one
    scontrol update JobId="${{SLURM_JOB_ID}}" JobName="broken_${{SLURM_JOB_NAME}}"
    QUEUE=(squeue --noheader --user="$(id -un)" --name="${{SLURM_JOB_NAME}}")

    for _ in $(seq {self.worker_spec.holding_seconds // interval}); do
        for NEXT in $("${{QUEUE[@]}}" --states=PENDING --format=%i); do
            ALL=$( (echo "${{NODES}}"; excluded_nodes "${{NEXT}}") | paste -sd,)
            if scontrol update JobId="${{NEXT}}" ExcNodeList="${{ALL}}"; then
                echo "Kept job ${{NEXT}} away from ${{ALL}}"
                return
            fi
        done
        if "${{QUEUE[@]}}" --states=RUNNING --format=%M | grep -qE '^([3-9]|[1-9][0-9]):|:..:'; then
            echo "The next job has a node that works"
            return
        fi
        sleep {interval}
    done
}}"""

    def _nproc_block(self) -> str:
        """Bash that counts the GPUs the batch system really gave us.

        A job that is given fewer than it asked for runs on those, instead of
        failing in Lightning.
        """
        if self.gpus < 1:
            return "export SEESAWML_NPROC=0"

        check = ""
        if self.needs_all_gpus:
            check = """if [ "${SEESAWML_NPROC}" -lt "${REQUESTED_GPUS}" ]; then
    echo "FATAL: a training continues only on as many GPUs as it started on"
    exit 1
fi
"""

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
{check}export NCCL_DEBUG=INFO"""

    def _nodes_block(self) -> str:
        """Bash for what starts the payload on every node, nothing for a job on one.

        The site runs a job with several nodes in a directory that all of them share.
        """
        if self.nodes == 1:
            return "ON_ALL_NODES=()"

        return f"""export MASTER_ADDR=$(hostname)
# srun would leave out the environment as the site does, and start one payload per slot
ON_ALL_NODES=(srun --export=ALL --nodes={self.nodes} --ntasks={self.nodes} --ntasks-per-node=1 --kill-on-bad-exit=1)"""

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

    def _make_xrsl(self, worker_file: Path, continues: bool = False) -> Path:
        xrsl_file = self.xrsl_file_path(self._tag, continues)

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

    def send_job(self, command: str, previous: Path, tag: str = "ml_job") -> Path:
        """Write the job files and return the description of the first job.

        A job that continues it takes `previous`, the results archive of the job before.
        """
        self._tag = tag

        payload_file = self._make_payload_script(command)
        worker_file = self._make_worker_script()

        self.add_input(worker_file.name, str(worker_file))
        self.add_input(payload_file.name, str(payload_file))
        self.add_output(self.worker_spec.results_name)

        xrsl_file = self._make_xrsl(worker_file)

        self.add_input(self.worker_spec.previous_name, str(previous))
        self._make_xrsl(worker_file, continues=True)

        logger.info("Generated job files successfully.")

        return xrsl_file
