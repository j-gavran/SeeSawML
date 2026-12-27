import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from mlflow.tracking import MlflowClient
from omegaconf import OmegaConf
from seesawml.utils.submit import chain as chain_module
from seesawml.utils.submit.chain import Chain, ChainRunner, Step, create_mlflow_experiment, freeze_chain, read_chain
from seesawml.utils.submit.progress import PROGRESS_FILE_VARIABLE, STOP_TIME_VARIABLE, read_progress

_SIZES = """
command: train
config_name: part
overrides: [experiment_config.max_epochs=1]
keep_going: true
steps:
  - {name: prepare, command: prepare, args: "--folds 0"}
  - {name: part_128, vram: 4, cpus: 2, overrides: [backbone_config.embedding_dim=128]}
  - {name: part_192, vram: 5, overrides: [experiment_config.run_name=other]}
"""


def _write(config_dir, text):
    """Write the chain `sizes` and return the config directory."""
    path = config_dir / "chain_config/sizes.yaml"
    path.parent.mkdir()
    path.write_text(text)

    return config_dir


def test_steps_take_the_defaults_and_their_own_overrides(tmp_path):
    chain = read_chain(_write(tmp_path, _SIZES), "sizes", "config", ["a=1"])
    prepare, part_128, part_192 = chain.steps

    assert chain.keep_going
    assert (prepare.command, prepare.config_name, prepare.vram) == ("prepare", "part", None)
    assert prepare.overrides == ["experiment_config.max_epochs=1", "a=1"]
    assert prepare.argv("/configs")[-1:] == ["0"]

    # the later override wins in Hydra, and a training is named after its step unless it names itself
    assert part_128.overrides == [
        "experiment_config.max_epochs=1",
        "backbone_config.embedding_dim=128",
        "a=1",
        "++experiment_config.run_name=part_128",
    ]
    assert part_192.overrides[-2:] == ["experiment_config.run_name=other", "a=1"]


def test_the_worker_can_run_a_chain(tmp_path):
    """A job runs `python -m seesawml.cli`, where importing `seesawml.cli` again would register its commands twice."""
    (tmp_path / "config.yaml").write_text("a: 1")
    _write(tmp_path, "steps: [{name: a, command: scale}, {name: b, command: trian}]")

    argv = [sys.executable, "-m", "seesawml.cli", "--config-dir", str(tmp_path), "chain", "--chain", "sizes"]
    result = subprocess.run([*argv, "--dry-run"], capture_output=True, text=True, timeout=120)

    assert "Step b has the unknown command 'trian'" in result.stderr


def test_the_config_name_of_the_command_line_is_the_default(tmp_path):
    chain = read_chain(_write(tmp_path, "steps: [{name: a}]"), "sizes", "from_cli", [])

    assert chain.steps[0].config_name == "from_cli"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("command: train", "no `steps`"),
        ("step: []\nsteps: [{name: a}]", "unknown key"),
        ("steps: [{name: a, gpu: 1}]", "unknown key"),
        ("steps: [{command: train}]", "no name"),
        ("steps: [{name: a}, {name: a}]", "step names .* not unique"),
        ("{overrides: [experiment_config.run_name=x], steps: [{name: a}, {name: b}]}", "run names .* not unique"),
        ("steps: [{name: a}, {name: b, overrides: [+experiment_config.run_name=a]}]", "run names .* not unique"),
        ("steps: [{name: a/b}]", "may only hold"),
    ],
)
def test_a_wrong_chain_file_raises(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        read_chain(_write(tmp_path, text), "sizes", "config", [])


def test_freezing_gives_every_step_its_config(tmp_path, monkeypatch):
    def freeze(config_dir, config_name, overrides, frozen_dir, tag):
        path = frozen_dir / f"{tag}.yaml"
        run_name = tag.removeprefix("job_")
        config = {
            "dataset_config": {"sources": [{}]},
            "experiment_config": {"run_name": run_name},
            "used": overrides,
        }
        path.write_text(json.dumps(config))
        return path

    monkeypatch.setattr(chain_module, "freeze_resolved_config", freeze)
    text = "steps: [{name: a, vram: 4}, {name: b, command: scale}, {name: c}]"
    chain = read_chain(_write(tmp_path, text), "sizes", "part", [])

    paths = freeze_chain(chain, "/configs", tmp_path, "job", ["p0.hdf5"])

    assert [path.name for path in paths] == ["job.yaml", "job_a.yaml", "job_b.yaml", "job_c.yaml"]
    assert "++experiment_config.devices=1" in OmegaConf.load(paths[1]).used
    # it runs alone, so it gets all GPUs
    assert "++experiment_config.devices=auto" in OmegaConf.load(paths[3]).used

    # the worker reads the staged file like any other chain
    paths[0].rename(tmp_path / "chain_config/job.yaml")
    staged = read_chain(tmp_path, "job", "config", [])
    assert [step.config_name for step in staged.steps] == ["job_a", "job_b", "job_c"]
    assert staged.steps[0].overrides == [
        "++dataset_config.sources.0.data.paths=[*.hdf5]",
        "++experiment_config.run_name=a",
    ]
    # not a training, so it has no run name
    assert staged.steps[1].overrides == staged.steps[0].overrides[:1]
    assert staged.steps[0].vram == 4


def test_the_mlflow_experiment_exists_before_the_first_training(tmp_path):
    cfg = OmegaConf.create({"experiment_config": {"save_dir": str(tmp_path / "mlruns"), "experiment_name": "sizes"}})

    create_mlflow_experiment(cfg)
    create_mlflow_experiment(cfg)

    client = MlflowClient(tracking_uri=f"sqlite:///{tmp_path}/mlruns/mlflow.sqlite")
    assert client.get_experiment_by_name("sizes").artifact_location == str(tmp_path / "mlruns")


@pytest.fixture
def runner(tmp_path, monkeypatch):
    """Build a runner on two GPUs of 10 GB. Every step runs its `args` as Python code and notes when it ran."""
    monkeypatch.setattr(chain_module, "_POLL_SECONDS", 0.02)
    monkeypatch.setattr(chain_module, "free_gpu_memory", lambda: {"gpu0": 10.0, "gpu1": 10.0})

    code = (
        "import os, sys, time; start = time.time(); time.sleep(0.4); "
        "open(sys.argv[1], 'w').write(f'{start} {time.time()} ' + os.environ.get('CUDA_VISIBLE_DEVICES', '-')); "
        "sys.exit(int(sys.argv[2]))"
    )
    monkeypatch.setattr(
        Step, "argv", lambda self, _: [sys.executable, "-c", code, str(tmp_path / self.name), self.args or "0"]
    )
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def build(*steps, keep_going=False, resume=False):
        steps = [Step(**{"command": "train", "config_name": "config", **step}) for step in steps]
        return ChainRunner(Chain(steps, keep_going), "/configs", tmp_path / "logs", tmp_path / "progress", resume)

    return build


def _times(tmp_path, name):
    start, end, gpu = (tmp_path / name).read_text().split()

    return float(start), float(end), gpu


def test_steps_share_the_gpus_as_far_as_the_memory_goes(runner, tmp_path):
    runner({"name": "a", "vram": 6}, {"name": "b", "vram": 6}, {"name": "c", "vram": 6}).run()

    a, b, c = (_times(tmp_path, name) for name in "abc")
    assert {a[2], b[2]} == {"gpu0", "gpu1"}
    assert b[0] < a[1]
    assert c[0] > min(a[1], b[1])


def test_a_step_without_vram_runs_alone(runner, tmp_path):
    runner({"name": "a", "vram": 1}, {"name": "b"}, {"name": "c", "vram": 1}).run()

    a, b, c = (_times(tmp_path, name) for name in "abc")
    assert a[1] < b[0] and b[1] < c[0]
    assert b[2] == "-"


def test_a_failed_step_stops_the_chain(runner, tmp_path):
    with pytest.raises(RuntimeError, match=r"Failed steps: \['a'\], not started: \['b'\]"):
        runner({"name": "a", "args": "3"}, {"name": "b"}).run()

    assert not (tmp_path / "b").exists()


def test_keep_going_runs_the_steps_after_a_failed_one(runner, tmp_path):
    with pytest.raises(RuntimeError, match=r"Failed steps: \['a'\], not started: \[\]"):
        runner({"name": "a", "args": "3"}, {"name": "b"}, keep_going=True).run()

    assert (tmp_path / "b").exists()


def _is_running(pid):
    try:
        # a zombie has ended, nobody has collected it yet
        return Path("/proc", pid, "stat").read_text().split()[2] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False


def test_the_workers_of_a_crashed_step_end_with_it(runner, tmp_path, monkeypatch):
    code = (
        "import pathlib, subprocess, sys; worker = subprocess.Popen(['sleep', '60']); "
        "pathlib.Path(sys.argv[1]).write_text(str(worker.pid)); sys.exit(1)"
    )
    monkeypatch.setattr(Step, "argv", lambda self, _: [sys.executable, "-c", code, str(tmp_path / "worker")])

    with pytest.raises(RuntimeError, match="Failed steps"):
        runner({"name": "a"}).run()

    # a killed process needs a moment to end
    deadline = time.monotonic() + 5
    while _is_running((tmp_path / "worker").read_text()):
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_a_terminated_chain_ends_its_steps(runner, tmp_path):
    chain_runner = runner({"name": "a"}, {"name": "b"})
    previous = signal.getsignal(signal.SIGTERM)
    threading.Timer(0.2, os.kill, (os.getpid(), signal.SIGTERM)).start()

    try:
        with pytest.raises(SystemExit):
            chain_runner.run()
    finally:
        signal.signal(signal.SIGTERM, previous)

    assert chain_runner.running[0].process.wait(timeout=5) == -signal.SIGTERM
    assert not (tmp_path / "a").exists()


def test_a_step_that_can_never_fit_raises_before_the_start(runner):
    with pytest.raises(ValueError, match="no GPU has that much free"):
        runner({"name": "a", "vram": 1}, {"name": "b", "vram": 11})


def _states(tmp_path):
    return {path.stem: read_progress(path)["state"] for path in (tmp_path / "progress").glob("*.json")}


def test_a_chain_continues_in_the_next_job(runner, tmp_path, monkeypatch):
    # only a training ends at the stop time and says so
    code = (
        "import json, os, pathlib, sys, time; path = pathlib.Path(os.environ['PROGRESS']); "
        "stop = float(os.environ['STOP']) if sys.argv[2] == 'train' else float('inf'); "
        "needed = float(sys.argv[1]); saved = json.loads(path.read_text()); "
        "left = needed - saved.get('ran', 0); wait = min(left, max(stop - time.time(), 0)); time.sleep(wait); "
        "state = 'stopped' if wait < left else saved['state']; "
        "path.write_text(json.dumps({'state': state, 'ran': needed - left + wait}))"
    )
    code = code.replace("PROGRESS", PROGRESS_FILE_VARIABLE).replace("STOP", STOP_TIME_VARIABLE)
    monkeypatch.setattr(Step, "argv", lambda self, _: [sys.executable, "-c", code, self.args, self.command])
    monkeypatch.setattr(chain_module, "_LAST_START_SECONDS", 0.5)

    steps = [
        {"name": "short", "vram": 5, "args": "0.1"},
        {"name": "long", "vram": 5, "args": "2.5"},
        {"name": "test", "vram": 5, "args": "2.5", "command": "test"},
        {"name": "alone", "args": "0.1"},
    ]

    monkeypatch.setenv(STOP_TIME_VARIABLE, str(time.time() + 1.5))
    first = runner(*steps)
    first.run()

    assert _states(tmp_path) == {"short": "done", "long": "stopped", "test": "waiting", "alone": "waiting"}
    assert sorted(first.stopped) == ["long", "test"]

    monkeypatch.setenv(STOP_TIME_VARIABLE, str(time.time() + 20))
    runner(*steps, resume=True).run()

    assert set(_states(tmp_path).values()) == {"done"}
    # it went on where it was, so both jobs together ran for as long as it needs
    assert read_progress(tmp_path / "progress" / "long.json")["ran"] == pytest.approx(2.5)


def test_no_step_starts_after_a_training_that_ran_out_of_time(runner, tmp_path, monkeypatch):
    # it stops long before the end of the job when a validation would not fit in any more
    code = f"import os; open(os.environ['{PROGRESS_FILE_VARIABLE}'], 'w').write('{{\"state\": \"stopped\"}}')"
    monkeypatch.setattr(Step, "argv", lambda self, _: [sys.executable, "-c", code])
    monkeypatch.setenv(STOP_TIME_VARIABLE, str(time.time() + 3600))
    runner({"name": "a"}, {"name": "b"}).run()

    assert _states(tmp_path) == {"a": "stopped", "b": "waiting"}


def test_a_failed_step_is_tried_again(runner, tmp_path):
    with pytest.raises(RuntimeError, match="Failed steps"):
        runner({"name": "a"}, {"name": "b", "args": "3"}).run()

    assert _states(tmp_path) == {"a": "done", "b": "failed"}
    (tmp_path / "a").unlink()

    runner({"name": "a"}, {"name": "b"}, resume=True).run()

    assert _states(tmp_path) == {"a": "done", "b": "done"}
    assert not (tmp_path / "a").exists()


def test_a_new_chain_forgets_the_progress_of_the_last_one(runner, tmp_path):
    runner({"name": "a"}).run()
    (tmp_path / "a").unlink()

    runner({"name": "a"}).run()

    assert (tmp_path / "a").exists()
