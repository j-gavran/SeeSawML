from pathlib import Path
from typing import Any

from seesawml.utils.logging import logger


class CondorHandler:
    def __init__(self, batch_path: str, log_path: str, base_dir: str) -> None:
        """A class to submit batch jobs to a HTCondor scheduler.

        Attributes
        ----------
        batch_path : Path
            Path where the batch config files which are created will be stored.
        log_path : Path
            Path where the batch log files will be stored.
        base_dir : Path
            Directory in which batch job will execute its command.

        Methods
        -------
        send_job(command: str, tag: str = "ml_job"):
            Generate config files (bash file and HTCondor submission file) for submission.

        References
        ----------
        [1] - https://htcondor.readthedocs.io/en/latest/
        [2] - https://batchdocs.web.cern.ch/index.html

        """
        self.batch_path = Path(batch_path)
        self.log_path = Path(log_path)
        self.base_dir = Path(base_dir) if base_dir else Path.cwd()
        self._tag = "ml_job"

        # keywords to be used in HTCondor configuration file
        self._condor_options_dict = {
            "universe": "Universe",
            "jobflavour": "+JobFlavour",
            "project": "+MyProject",
            "runtime": "+RequestRuntime",
            "maxruntime": "+MaxRuntime",
            "cpu": "Request_CPUs",
            "gpu": "Request_GPUs",
            "memory": "Request_Memory",
            "disk": "Request_Disk",
            "requirements": "Requirements",
            "container": "MY.SingularityImage",
            "containerargs": "MY.SingularityArgs",
        }

        self._condor_options: dict[str, Any] = {}

    def __setitem__(self, key: str, value: Any) -> None:
        self._condor_options[key] = value

    def _make_bash_file(self, command: str) -> Path:
        run_file = self.batch_path / f"batch_{self._tag}.sh"

        with run_file.open("w") as fr:
            fr.write(
                f"""#!/bin/bash
# {self._tag} batch run script
BASE_DIR={self.base_dir}
CURRENT_DIR=$(pwd)
pwd
ls -l
{command}
pwd
ls -l
"""
            )
        run_file.chmod(0o755)
        logger.info(f"Created run file {run_file}")

        return run_file

    def _make_job_file(self, run_file: Path) -> Path:
        batch_file = self.batch_path / f"batch_{self._tag}.job"

        with batch_file.open("w") as fs:
            for key, value in self._condor_options.items():
                if key in self._condor_options_dict:
                    if value is None:
                        continue

                    if key in ["jobflavour"]:
                        write_str = f'{self._condor_options_dict[key]}="{value}"\n'
                    else:
                        write_str = f"{self._condor_options_dict[key]}={value}\n"

                    fs.write(write_str)

            fs.write(
                f"""Executable           = {run_file}
Output               = {self.log_path}/stdout_{self._tag}_$(ClusterId).txt
Error                = {self.log_path}/stderr_{self._tag}_$(ClusterId).txt
Log                  = {self.log_path}/batch_{self._tag}_$(ClusterId).log

queue
"""
            )

        logger.info(f"Created job file {batch_file}")

        return batch_file

    def send_job(self, command: str, tag: str = "ml_job") -> None:
        self._tag = tag

        bash_file = self._make_bash_file(command)
        job_file = self._make_job_file(bash_file)

        logger.info("Generated job files successfully.")
        logger.opt(colors=True).info(f"Use outside of container: <bold>condor_submit {job_file}</bold>")
