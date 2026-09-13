from pathlib import Path
from typing import Any

from seesawml.utils.logging import logger


class SlurmHandler:
    def __init__(self, batch_path: str, log_path: str, base_dir: str) -> None:
        """A class to submit batch jobs to a Slurm scheduler.

        Attributes
        ----------
        batch_path : Path
            Path where the batch config file which is created will be stored.
        log_path : Path
            Path where the batch log files will be stored.
        base_dir : Path
            Directory in which the batch job will execute its command.

        Methods
        -------
        send_job(command: str, tag: str = "ml_job"):
            Generate the sbatch submission script for the given command.

        References
        ----------
        [1] - https://slurm.schedmd.com/sbatch.html
        [2] - https://docs.nersc.gov/systems/perlmutter/

        """
        self.batch_path = Path(batch_path)
        self.log_path = Path(log_path)
        self.base_dir = Path(base_dir) if base_dir else Path.cwd()
        self._tag = "ml_job"

        self._sbatch_options: dict[str, Any] = {}

    def __setitem__(self, key: str, value: Any) -> None:
        self._sbatch_options[key] = value

    def _sbatch_header(self) -> str:
        lines: list[str] = []
        for key, value in self._sbatch_options.items():
            if value is None:
                lines.append(f"#SBATCH --{key}")
            else:
                lines.append(f"#SBATCH --{key}={value}")

        return "\n".join(lines)

    def batch_file_path(self, tag: str) -> Path:
        """Path of the sbatch script written for `tag` (single source of the naming scheme)."""
        return self.batch_path / f"sbatch_{tag}.sh"

    def _make_batch_file(self, command: str) -> Path:
        batch_file = self.batch_file_path(self._tag)

        with batch_file.open("w") as fb:
            fb.write(
                f"""#!/bin/bash
# {self._tag} batch run script
{self._sbatch_header()}

set -euo pipefail

BASE_DIR={self.base_dir}
CURRENT_DIR=$(pwd)
echo "Hostname:    $(hostname)"
echo "Job ID:      ${{SLURM_JOB_ID:-<none>}}"
echo "Working dir: ${{CURRENT_DIR}}"

{command}

echo "Job done"
"""
            )
        batch_file.chmod(0o755)
        logger.info(f"Created batch file {batch_file}")

        return batch_file

    def send_job(self, command: str, tag: str = "ml_job") -> None:
        self._tag = tag

        batch_file = self._make_batch_file(command)

        logger.info("Generated job file successfully.")
        logger.opt(colors=True).info(f"Submit from a login node: <bold>sbatch {batch_file}</bold>")
