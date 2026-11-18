import json
import os
from pathlib import Path

import comet_ml
import pandas as pd
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig


def mlflow_metrics(run_id: str, save_dir: str) -> list[dict[str, str | int | float]]:
    """Return the logged values of an mlflow run, without the `system/` metrics of the machine."""
    database = Path(save_dir) / "mlflow.sqlite"
    if not database.is_file():
        raise FileNotFoundError(f"No mlflow database {database}.")

    client = MlflowClient(tracking_uri=f"sqlite:///{database}")

    rows: list[dict[str, str | int | float]] = []
    for key in client.get_run(run_id).data.metrics:
        if key.startswith("system/"):
            continue

        for metric in client.get_metric_history(run_id, key):
            rows.append({"metric": key, "step": metric.step, "timestamp": metric.timestamp, "value": metric.value})

    return rows


def comet_metrics(experiment_key: str, api_key: str) -> list[dict[str, str | int | float]]:
    """Return the logged values of a comet experiment, without the `sys.` metrics of the machine."""
    experiment = comet_ml.API(api_key=api_key).get_experiment_by_key(experiment_key)
    if experiment is None:
        raise ValueError(f"No comet experiment {experiment_key}.")

    metrics = experiment.get_metrics()
    if metrics is None:
        metrics = []

    rows: list[dict[str, str | int | float]] = []
    for metric in metrics:
        if metric["metricName"].startswith("sys."):
            continue

        rows.append(
            {
                "metric": metric["metricName"],
                "step": metric["step"],
                "timestamp": metric["timestamp"],
                "value": float(metric["metricValue"]),
            }
        )

    return rows


def export_metrics(run_dir: Path, experiment_config: DictConfig) -> Path:
    """Write the logged values of a training run to `metrics.csv` in the run directory, one row for each value.

    The run is read from the logger that training used: comet when `comet_api_key` is set, otherwise mlflow.
    """
    state = json.loads((run_dir / "logger_state.json").read_text())

    comet_api_key = experiment_config.get("comet_api_key")
    if comet_api_key is not None:
        rows = comet_metrics(state["comet_experiment_key"], str(comet_api_key))
    else:
        # the same save_dir as in training
        save_dir = experiment_config.get("save_dir") or os.environ.get("ANALYSIS_ML_LOGS_DIR")
        rows = mlflow_metrics(state["mlflow_run_id"], str(save_dir))

    frame = pd.DataFrame(rows, columns=["metric", "step", "timestamp", "value"])

    path = run_dir / "metrics.csv"
    frame.sort_values(["metric", "step"], kind="stable").to_csv(path, index=False)

    return path
