import json
from pathlib import Path
from typing import Any

# set in a job: when everything in it has to stop (seconds since the epoch), and where a training writes its progress
STOP_TIME_VARIABLE = "SEESAWML_STOP_TIME"
PROGRESS_FILE_VARIABLE = "SEESAWML_PROGRESS_FILE"

# in ANALYSIS_ML_LOGS_DIR, with one folder for each job or chain and in it one file for each training or step
PROGRESS_DIR = "progress"


def read_progress(path: Path) -> dict[str, Any]:
    """Read a progress file, `{}` when nothing was written yet."""
    if not path.exists():
        return {}

    return json.loads(path.read_text())


def update_progress(path: Path, **values: Any) -> None:
    """Change some values of a progress file and keep the others.

    `state` is `waiting`, `running`, `stopped` (out of time, can continue), `failed` or `done`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    # the job prints the file while it runs and must never see half of it
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps({**read_progress(path), **values}))
    partial.replace(path)
