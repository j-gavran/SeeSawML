import json
import shutil
import subprocess
import tarfile
import time

import pytest
from seesawml.utils.submit.arc_handler import ArcHandler, WorkerSpec


@pytest.fixture
def handler(tmp_path):
    batch_path = tmp_path / "batch"
    batch_path.mkdir()

    return ArcHandler(batch_path=str(batch_path), walltime=7200)


def _written(handler, gpus=1, command="echo hello"):
    """Write the job files for a small job and return (worker, payload, xrsl) text."""
    handler.gpus = gpus
    handler.add_runtime_environment("ENV/SINGULARITY", "NULL")
    if gpus > 0:
        handler.add_runtime_environment("ENV/GPU", str(gpus))

    xrsl_path = handler.send_job(command, handler.batch_path / "results.tar", "job")

    return (
        handler.worker_file_path("job").read_text(),
        handler.payload_file_path("job").read_text(),
        xrsl_path.read_text(),
    )


def test_nested_input_target_raises(handler):
    # ENV/LRMS-SCRATCH drops such a file without an error, so this has to be caught here
    with pytest.raises(ValueError, match="flat name"):
        handler.add_input("rucio_inputs/p0.hdf5", "rucio://example/p0.hdf5")


def test_flat_input_target_renders_with_its_cache_policy(handler):
    handler.add_input("p0.hdf5", "rucio://example/p0.hdf5", cache="invariant")
    _, _, xrsl = _written(handler)

    assert '("p0.hdf5" "rucio://example/p0.hdf5" "cache=invariant")' in xrsl


def test_input_without_a_cache_policy_renders_two_fields(handler):
    handler.add_input("config.yaml", "/local/config.yaml")
    _, _, xrsl = _written(handler)

    assert '("config.yaml" "/local/config.yaml")' in xrsl


def test_duplicate_input_target_raises(handler):
    handler.add_input("p0.hdf5", "rucio://one/p0.hdf5")

    with pytest.raises(ValueError, match="cannot share one flat name"):
        handler.add_input("p0.hdf5", "rucio://two/p0.hdf5")


def test_nested_output_source_raises(handler):
    with pytest.raises(ValueError, match="flat archive"):
        handler.add_output("output/results.tar")


def test_site_container_is_always_switched_off(handler):
    _, _, xrsl = _written(handler)

    assert '(runtimeenvironment="ENV/SINGULARITY" "NULL")' in xrsl


def test_gpu_runtime_environment_carries_the_card_count(tmp_path):
    # the gpu partition rejects a job whose script has no --gres, and the site no
    # longer adds one for us
    for gpus in (0, 1, 4):
        expected = f'(runtimeenvironment="ENV/GPU" "{gpus}")' if gpus else None
        batch_path = tmp_path / f"gres{gpus}"
        batch_path.mkdir()
        handler = ArcHandler(batch_path=str(batch_path), walltime=7200)
        _, _, xrsl = _written(handler, gpus=gpus)

        if expected is None:
            assert "ENV/GPU" not in xrsl
        else:
            assert expected in xrsl


def test_payload_is_started_through_bash(handler):
    # ARC gives the execute bit only to the file named in `executable`
    worker, _, _ = _written(handler)

    assert '/bin/bash "./arc_payload_job.sh"' in worker
    assert "./arc_payload_job.sh\n" not in worker.replace('/bin/bash "./arc_payload_job.sh"', "")


def test_worker_uses_the_cvmfs_apptainer(handler):
    worker, _, _ = _written(handler)

    assert handler.worker_spec.apptainer in worker
    assert "\napptainer exec" not in worker
    assert "\nsingularity exec" not in worker


def test_worker_keeps_home_in_the_session_dir(handler):
    # apptainer reads home from /etc/passwd, which for a grid pool account is a
    # read-only path that does not exist, and mounting it fails
    worker, _, _ = _written(handler)

    assert '--home "${SESSION}:${WORK}"' in worker
    # apptainer refuses APPTAINERENV_HOME, --home is the supported way
    assert "APPTAINERENV_HOME" not in worker
    assert 'export MPLCONFIGDIR="${WORK}/tmp/matplotlib"' in worker


def test_worker_binds_the_cache_filesystems(handler):
    worker, _, _ = _written(handler)

    assert "for mount in /cvmfs /exa5 /ceph; do" in worker


def test_the_session_dir_has_the_same_path_in_every_job(handler):
    # the data loader refuses to continue an epoch when the paths of its files changed
    worker, _, _ = _written(handler)

    assert "export WORK=/job" in worker
    assert '--pwd "${WORK}"' in worker


def test_worker_disables_tmp_staging_and_stays_in_the_session_dir(handler):
    worker, _, _ = _written(handler)

    assert "unset ANALYSIS_ML_USE_TMP" in worker
    for variable in ("ANALYSIS_ML_OUTPUT_DIR", "ANALYSIS_ML_DATA_DIR", "ANALYSIS_ML_CONFIG_DIR"):
        assert f'export {variable}="${{WORK}}' in worker


def test_results_are_archived_even_when_the_payload_fails(handler):
    worker, _, _ = _written(handler)

    assert "\nset -e" not in worker
    assert worker.index("RC=$?") < worker.index("tar -cf results.tar")
    assert worker.rstrip().endswith("exit ${RC}")


def test_walltime_is_quoted_but_slot_counts_are_not(handler):
    handler["count"] = 32
    _, _, xrsl = _written(handler)

    assert '(walltime="120 minutes")' in xrsl
    assert "(count=32)" in xrsl


def test_stdout_and_gmlog_are_fixed(handler):
    # arccat and the downloaded logs depend on them
    _, _, xrsl = _written(handler)

    assert '(stdout="run.out")' in xrsl
    assert '(gmlog="arc")' in xrsl
    assert "(join=yes)" in xrsl


def test_cpu_job_drops_the_nv_flag(tmp_path):
    handler = ArcHandler(batch_path=str(tmp_path), walltime=7200)
    worker, _, _ = _written(handler, gpus=0)

    assert "--nv" not in worker
    assert "export SEESAWML_NPROC=0" in worker


def test_gpu_job_caps_the_rank_count_at_what_was_asked_for(handler):
    worker, _, _ = _written(handler, gpus=4)

    assert "REQUESTED_GPUS=4" in worker
    assert 'VISIBLE_GPUS="${SLURM_GPUS_ON_NODE:-}"' in worker
    assert "FATAL: a training" not in worker


def test_a_training_does_not_run_on_fewer_gpus(handler):
    # its checkpoint holds the data position of every rank
    handler.needs_all_gpus = True
    worker, _, _ = _written(handler, gpus=4)

    assert 'if [ "${SEESAWML_NPROC}" -lt "${REQUESTED_GPUS}" ]; then' in worker


def test_prepared_archive_packs_only_what_exists(handler, tmp_path):
    results = tmp_path / "ml_results"
    (results / "scalers").mkdir(parents=True)
    (results / "scalers" / "categorical_abc_2L_jet.p").write_text("pickle")
    (results / "metrics").mkdir()

    archive = handler.build_prepared_archive(str(results), "job")

    assert archive is not None
    packed = subprocess.run(["tar", "-tf", str(archive)], capture_output=True, text=True).stdout
    assert "scalers/categorical_abc_2L_jet.p" in packed
    # metrics are written by the job itself, carrying them in would be waste
    assert "metrics" not in packed


def test_prepared_archive_is_none_when_nothing_was_fitted(handler, tmp_path):
    empty = tmp_path / "ml_results"
    empty.mkdir()

    assert handler.build_prepared_archive(str(empty), "job") is None


def test_worker_unpacks_prepared_into_the_results_dir(handler):
    worker, _, _ = _written(handler)

    assert f"if [ -f {handler.worker_spec.prepared_name} ]; then" in worker
    assert f"tar -xf {handler.worker_spec.prepared_name} -C output/results" in worker
    # the unpack has to happen before the container starts
    assert worker.index(handler.worker_spec.prepared_name) < worker.index('/bin/bash "./arc_payload_job.sh"')


def test_only_the_job_that_continues_takes_the_results_of_another(handler):
    _, _, first = _written(handler)
    continues = handler.xrsl_file_path("job", continues=True).read_text()

    assert handler.worker_spec.previous_name not in first
    assert f'("{handler.worker_spec.previous_name}" "{handler.batch_path}/results.tar")' in continues


@pytest.fixture
def run_job(tmp_path):
    """Run the worker script in a new session directory, without the container."""
    # it gets the arguments of apptainer and only runs the payload, which are the last two
    apptainer = tmp_path / "apptainer"
    apptainer.write_text('#!/bin/bash\n"${@: -2}"\n')
    apptainer.chmod(0o755)

    def run(name, command, previous=None, prepared=None, nodes=1, **env):
        batch = tmp_path / f"batch_{name}"
        batch.mkdir()
        handler = ArcHandler(batch_path=str(batch), walltime=7200, nodes=nodes)
        _written(handler, gpus=0, command=command)

        session = tmp_path / name
        session.mkdir()
        (session / handler.worker_spec.image_name).touch()
        for path in (handler.worker_file_path("job"), handler.payload_file_path("job")):
            text = path.read_text().replace(handler.worker_spec.apptainer, str(apptainer))
            (session / path.name).write_text(text)

        if previous is not None:
            shutil.copy(previous / "results.tar", session / handler.worker_spec.previous_name)

        if prepared is not None:
            shutil.copy(prepared, session / handler.worker_spec.prepared_name)

        result = subprocess.run(
            ["bash", "arc_job.sh"], cwd=session, capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", **env}
        )
        return session, result

    return run


# the session directory is not `/job` here, so the payload uses the relative paths
_COUNT = (
    'f=output/logs/progress/job/job.json; n=$(cat $f 2> /dev/null | tr -dc 0-9); echo "{\\"step\\": $((n + 1))}" > $f; '
    "ls compiled; touch compiled/kernel"
)


def test_a_job_continues_from_the_results_of_the_one_before(run_job):
    first, result = run_job("first", f"{_COUNT}; exit 3")

    # the results of a job that failed come back as well, with its exit code
    assert result.returncode == 3
    assert result.stdout.splitlines().count('PROGRESS job {"step": 1}') == 1
    assert "kernel" not in result.stdout.splitlines()

    second, result = run_job("second", _COUNT, previous=first)

    assert result.returncode == 0
    # what the first job compiled is there
    assert "kernel" in result.stdout.splitlines()
    assert not (second / WorkerSpec().previous_name).exists()
    with tarfile.open(second / "results.tar") as archive:
        assert json.load(archive.extractfile("output/logs/progress/job/job.json")) == {"step": 2}


def test_a_job_ends_without_the_results_of_the_one_before(run_job):
    first, _ = run_job("first", "head -c 100000 /dev/zero > output/models/last.ckpt")
    archive = (first / "results.tar").read_bytes()
    (first / "results.tar").write_bytes(archive[: len(archive) // 2])
    second, result = run_job("second", "echo started", previous=first)

    # a training that starts again would replace the good results
    assert result.returncode == 1
    assert "started" not in result.stdout.splitlines()
    assert not (second / "results.tar").exists()


def test_what_a_chain_fitted_is_kept_in_the_next_job(run_job, handler, tmp_path):
    scaler = tmp_path / "ml_results/scalers/a.p"
    scaler.parent.mkdir(parents=True)
    scaler.write_text("old")
    prepared = handler.build_prepared_archive(str(tmp_path / "ml_results"), "job")

    show = 'echo "scaler: $(cat output/results/scalers/a.p)"'
    first, result = run_job("first", f"{show}; echo new > output/results/scalers/a.p", prepared=prepared)
    assert "scaler: old" in result.stdout.splitlines()

    _, result = run_job("second", show, previous=first, prepared=prepared)
    assert "scaler: new" in result.stdout.splitlines()


def test_the_command_runs_on_every_node(run_job, tmp_path):
    # the last arguments are what it starts, once for every node
    srun = tmp_path / "bin/srun"
    srun.parent.mkdir()
    srun.write_text('#!/bin/bash\nfor n in 0 1; do SLURM_NODEID=$n "${@:6}"; done\n')
    srun.chmod(0o755)

    _, result = run_job("nodes", 'echo "node $SLURM_NODEID"', nodes=2, PATH=f"{srun.parent}:/usr/bin:/bin")

    assert result.returncode == 0
    assert [line for line in result.stdout.splitlines() if line.startswith("node ")] == ["node 0", "node 1"]


@pytest.fixture
def slurm(tmp_path):
    """Fake Slurm commands. A file for every state holds what `squeue` prints, one answer in a line."""

    def write(pending, running):
        commands = {
            "scontrol": f"""echo "$@" >> {tmp_path}/scontrol.log
case "$*" in "show job 8") echo "  ExcNodeList=gwn04" ;; "show job 12") echo "  ExcNodeList=gwn[01-02]" ;; esac""",
            "squeue": f"""case "$*" in *PENDING*) F=pending ;; *) F=running ;; esac
head -n 1 {tmp_path}/$F; sed -i 1d {tmp_path}/$F""",
            "sleep": "true",
        }
        for name, script in commands.items():
            path = tmp_path / "bin" / name
            path.parent.mkdir(exist_ok=True)
            path.write_text(f"#!/bin/bash\n{script}\n")
            path.chmod(0o755)

        (tmp_path / "pending").write_text("\n".join(pending))
        (tmp_path / "running").write_text("\n".join(running))
        (tmp_path / "scontrol.log").write_text("")

        return {"PATH": f"{tmp_path}/bin:/usr/bin:/bin", "SLURM_JOB_ID": "8", "SLURM_JOB_NAME": "job"}

    return write


def test_a_job_on_a_broken_node_keeps_the_next_one_away_from_it(run_job, slurm, tmp_path):
    # the first one starts at once and also gets a broken node, so there is another one
    env = slurm(pending=["", "", "", "12"], running=["", "0:05", "1:30", ""])
    _, result = run_job("broken", "echo gwn09 >> broken_nodes; exit 1", **env)

    assert result.returncode == 1
    assert f"{WorkerSpec.holding_line} until the next job is kept away from gwn09,gwn04" in result.stdout
    updates = [line for line in (tmp_path / "scontrol.log").read_text().splitlines() if line.startswith("update")]
    assert updates == ["update JobId=8 JobName=broken_job", "update JobId=12 ExcNodeList=gwn09,gwn04,gwn[01-02]"]


def test_a_job_leaves_its_broken_node_when_the_next_one_works(run_job, slurm, tmp_path):
    env = slurm(pending=[], running=["", "0:05", "2:59", "3:01"])
    _, result = run_job("broken", "echo gwn09 >> broken_nodes; exit 1", **env)

    assert "The next job has a node that works" in result.stdout
    assert "JobId=12" not in (tmp_path / "scontrol.log").read_text()


def test_a_job_without_cvmfs_also_keeps_the_next_one_away(run_job, slurm, tmp_path):
    (tmp_path / "apptainer").unlink()
    _, result = run_job("broken", "echo started", **slurm(pending=["12"], running=[]))

    assert result.returncode == 1 and "started" not in result.stdout.splitlines()
    assert WorkerSpec.broken_line in result.stdout
    assert "update JobId=12 ExcNodeList=" in (tmp_path / "scontrol.log").read_text()


@pytest.mark.skipif(shutil.which("scontrol", path="/usr/bin:/bin") is not None, reason="This machine has Slurm.")
def test_a_job_leaves_a_broken_node_at_once_without_slurm(run_job):
    _, result = run_job("broken", "echo gwn09 >> broken_nodes; exit 1")

    assert WorkerSpec.holding_line not in result.stdout
    assert "no scontrol" in result.stdout


def test_the_command_stops_before_the_job_ends(run_job):
    end = int(time.time()) + 152
    session, result = run_job("late", "echo $SEESAWML_STOP_TIME > output/stop; sleep 30", SLURM_JOB_END_TIME=str(end))

    # five minutes before the end for the training, and the last word 150 seconds before it
    assert (session / "output/stop").read_text().strip() == str(end - 300)
    assert result.returncode == 124
    assert (session / "results.tar").exists()
