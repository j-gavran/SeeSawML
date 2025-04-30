import argparse
import logging
import os
from pathlib import Path

from seesaw.utils.setup.run_setup import EXPORTED
from seesaw.utils.submit.condor_handler import CondorHandler

logging.basicConfig(level=logging.INFO)


def main() -> None:
    # Set up argument parser
    parser = argparse.ArgumentParser(description="Submit batch jobs to HTCondor.")
    parser.add_argument(
        "-m",
        "--main",
        required=True,
        type=Path,
        help="Main file for job.",
    )
    parser.add_argument(
        "-t",
        "--tag",
        default="ml_job",
        type=str,
        help="Tag for job to be submitted.",
    )
    parser.add_argument(
        "--dry_run",
        default=False,
        type=bool,
        help="Flag for dry run.",
    )

    # HTCondor options
    parser.add_argument(
        "--universe",
        default="vanilla",
        type=str,
        help="Universe for job to be submitted.",
    )
    parser.add_argument(
        "--cpu",
        default=1,
        type=int,
        help="Number of CPUs for job to be submitted.",
    )
    parser.add_argument(
        "--gpu",
        default=None,
        type=int,
        help="Number of GPUs for job to be submitted.",
    )
    parser.add_argument(
        "--memory",
        default=2000,
        type=int,
        help="Memory in MiB for job to be submitted.",
    )
    parser.add_argument(
        "-f",
        "--jobflavour",
        default=None,
        choices=["espresso", "microcentury", "longlunch", "workday", "tomorrow", "testmatch", "nextweek"],
        type=str,
        help="Job flavour for job to be submitted.",
    )
    parser.add_argument(
        "--runtime",
        default=None,
        type=int,
        help="Runtime in seconds for job to be submitted.",
    )
    parser.add_argument(
        "--requirements",
        default="AlmaLinux9",
        type=str,
        choices=["AlmaLinux9", "CentOS7"],
        help="Requirements for OS.",
    )

    args = parser.parse_args()

    # Define directories
    batch_dir = Path(os.environ["ANALYSIS_DIR"]) / "condor"
    batch_path = batch_dir / "batch"
    log_path = batch_dir / "batch_logs"

    for directory in [batch_path, log_path]:
        directory.mkdir(parents=True, exist_ok=True)

    # Set up HTCondor options
    job_basedir = os.environ["ANALYSIS_DIR"]

    handler = CondorHandler(str(batch_path), str(log_path), str(job_basedir))

    # HTCondor options
    handler["universe"] = args.universe
    handler["cpu"] = args.cpu
    handler["memory"] = args.memory
    handler["jobflavour"] = args.jobflavour
    handler["requirements"] = f'OpSysAndVer == "{args.requirements}"'

    if args.gpu:
        handler["gpu"] = args.gpu

    if args.jobflavour is None and args.runtime is None:
        raise ValueError("Specify job flavour or run time!")

    if args.jobflavour:
        handler["jobflavour"] = args.jobflavour

    if args.runtime:
        handler["runtime"] = args.runtime

    # Construct and submit the job command
    command = "export OMP_NUM_THREADS=1"

    # Set up environment variables
    for export in EXPORTED.keys():
        if export == "ANALYSIS_ML_DATA_DIR":
            continue
        add_export = os.environ.get(export)
        if add_export:
            command += f" && export {export}={add_export}"

    command += ' && export ANALYSIS_ML_DATA_DIR="${CURRENT_DIR}" && '

    # Set up the environment
    command += 'echo "Unpacking environment" && '
    command += "mkdir venv && "
    command += "tar -xzf batch_venv.tar.gz -C venv && "
    command += "source venv/bin/activate && "
    command += "conda-unpack && "
    command += 'echo "Unpacking done" && '

    # Set up the job path
    command += "cd ${BASE_DIR} && "
    command += "export PYTHONPATH=${PYTHONPATH}:${BASE_DIR}/SeeSawAnalysis/modules/SeeSawML && "

    # Run the main file
    command += 'echo "Running job" && '
    command += f"python {args.main.resolve()}"

    command = command.replace("&& ", "\n").replace(" \n", "\n")

    if args.dry_run:
        handler.activate_testmode()

    handler.send_job(command, args.tag)


if __name__ == "__main__":
    # put your data files on eos, and add export ANALYSIS_ML_DATA_DIR="/eos/user/j/jgavrano/ml_data" (replace with your path)
    # all data in this eos folder will be copied to the condor job with xrdcp
    # cd to modules/SeeSawML
    # fix python path as: export PYTHONPATH=.
    # this script should be called with full path and using python: python3 seesaw/utils/submit/condor_submit.py <arguments>
    # example: python3 seesaw/utils/submit/condor_submit.py -f espresso -m seesaw/signal/dataset/dataset_scaling.py
    # this will make a condor folder in the current directory with submit job file and bash script
    # monitor job with: condor_q
    main()
