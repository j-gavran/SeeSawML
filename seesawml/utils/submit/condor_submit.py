import argparse
import os
from pathlib import Path

from seesawml.utils.loggers import setup_logger
from seesawml.utils.setup.run_setup import EXPORTED
from seesawml.utils.submit.condor_handler import CondorHandler

VALID_COMMANDS = {
    "convert_signal": "seesawml.signal.dataset.hdf5_converter",
    "scale_signal": "seesawml.signal.dataset.dataset_scaling",
    "calculate_class_weights": "seesawml.signal.dataset.class_weights",
    "calculate_quantiles": "seesawml.signal.dataset.quantiles",
    "train_signal": "seesawml.signal.training.sig_bkg_trainer",
    "calibrate_signal": "seesawml.signal.training.calibrate",
    "onnx_signal": "seesawml.signal.models.model_to_onnx",
}


def get_job_command(job_name: str, command_args: list[str] | None = None) -> str:
    valid_command = VALID_COMMANDS[job_name]
    command_path = Path("/".join(valid_command.replace(".", "/").split("/")[1:]) + ".py")

    current_dir = Path(os.path.dirname(os.path.abspath(__file__))).parents[1]

    job_path = current_dir / command_path
    job_str = str(job_path)

    if command_args:
        job_str += f" {' '.join(command_args)}"

    job_str = f"python {job_str}"

    return job_str


def main() -> None:
    setup_logger()

    parser = argparse.ArgumentParser(
        description="Submit batch jobs to HTCondor. "
        "Resources scale automatically by CPU count (3 GB RAM + 20 GB disk per core). "
        "Docs: https://batchdocs.web.cern.ch/index.html."
    )
    parser.add_argument(
        "-c",
        "--command",
        required=True,
        type=str,
        choices=VALID_COMMANDS.keys(),
        help="Command to submit.",
    )
    parser.add_argument(
        "-a",
        "--command-args",
        nargs="*",
        default=None,
        type=str,
        help="Arguments for the submitted command.",
    )
    parser.add_argument(
        "-t",
        "--tag",
        default="seesawml_job",
        type=str,
        help="Tag for the job. Used to identify the job by name.",
    )
    parser.add_argument(
        "--universe",
        default="vanilla",
        type=str,
        help="Universe for the job.",
    )
    parser.add_argument(
        "--cpu",
        default=1,
        type=int,
        help="Number of CPUs to use.",
    )
    parser.add_argument(
        "--gpu",
        default=None,
        type=int,
        help="Number of GPUs to use.",
    )
    parser.add_argument(
        "-f",
        "--jobflavour",
        default=None,
        choices=["espresso", "microcentury", "longlunch", "workday", "tomorrow", "testmatch", "nextweek"],
        type=str,
        help="Job flavour for the job. Espresso = 20 minutes, microcentury = 1 hour, longlunch = 2 hours, "
        "workday = 8 hours, tomorrow = 1 day, testmatch = 3 days, nextweek = 1 week",
    )
    parser.add_argument(
        "--runtime",
        default=None,
        type=int,
        help="Runtime in seconds.",
    )
    parser.add_argument(
        "--maxruntime",
        default=None,
        type=int,
        help="Max runtime in seconds.",
    )
    parser.add_argument(
        "--requirements",
        default=None,
        type=str,
        choices=["AlmaLinux9", "CentOS7"],
        help="Requirements for OS. Defaults to any.",
    )
    args = parser.parse_args()

    if args.jobflavour is None and args.runtime is None and args.maxruntime is None:
        raise ValueError("Specify job flavour or run time!")

    # define directories
    base_dir = os.environ["ANALYSIS_ML_OUTPUT_DIR"]

    batch_dir = Path(base_dir) / "condor"
    batch_path = batch_dir / "batch"
    log_path = batch_dir / "batch_logs"

    for directory in [batch_path, log_path]:
        directory.mkdir(parents=True, exist_ok=True)

    # HTCondor options
    handler = CondorHandler(
        batch_path=str(batch_path),
        log_path=str(log_path),
        base_dir=base_dir,
    )

    handler["universe"] = args.universe
    handler["cpu"] = args.cpu
    handler["gpu"] = args.gpu
    handler["jobflavour"] = args.jobflavour
    handler["runtime"] = args.runtime
    handler["maxruntime"] = args.maxruntime

    if args.requirements:
        handler["requirements"] = f'OpSysAndVer == "{args.requirements}"'

    # use the Singularity container
    handler["container"] = '"/eos/user/j/jgavrano/containers/seesawml.sif"'
    nv_flag = "--nv " if args.gpu else ""
    handler["containerargs"] = f'"{nv_flag}--writable-tmpfs --bind /eos --bind /afs"'

    # construct and submit the job command
    command = "export OMP_NUM_THREADS=1\nexport COLUMNS=200\n"

    # environment variables
    for export in EXPORTED.keys():
        add_export = os.environ.get(export, None)
        if add_export is not None:
            command += f"\nexport {export}={add_export}"

    # job path and python setup — install seesawml to /tmp with --target
    seesawml_dir = Path(os.path.dirname(os.path.abspath(__file__))).parents[2]

    username = os.environ.get("USER", os.getlogin())
    site_packages = f"/tmp/{username}/site-packages"

    command += '\necho "Installing SeeSawML..."\n'
    command += f"uv pip install --system {seesawml_dir} --no-deps --no-cache --target={site_packages}\n"
    command += f"export PYTHONPATH={site_packages}:$PYTHONPATH\n"
    command += "python -m seesawml.utils.setup.run_setup\n"

    command += "cd ${BASE_DIR}\n"

    # construct the job command with the specified job name and arguments
    job_command = get_job_command(args.command, command_args=args.command_args)

    # run the command as a job
    if args.gpu:
        command += 'echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"\n'
        command += 'echo "Checking CUDA version..."\n'
        command += "(nvcc --version || nvidia-smi)\n"

    command += 'echo "Running job"\n'
    command += f"{job_command}\n"
    command += 'echo "Job done"\n'

    command += "cd ${CURRENT_DIR}"

    handler.send_job(command, args.tag)


if __name__ == "__main__":
    main()
