import subprocess

import pytest

from seesawml.utils.submit.arc_handler import APPTAINER, PREPARED_NAME, ArcHandler


@pytest.fixture
def handler(tmp_path):
    batch_path = tmp_path / "batch"
    log_path = tmp_path / "logs"
    batch_path.mkdir()
    log_path.mkdir()

    return ArcHandler(batch_path=str(batch_path), log_path=str(log_path), base_dir=str(tmp_path))


def _written(handler, gpus=1):
    """Write the job files for a small job and return (worker, payload, xrsl) text."""
    handler.gpus = gpus
    handler.add_runtime_environment("ENV/SINGULARITY", "NULL")
    if gpus > 0:
        handler.add_runtime_environment("ENV/GPU", str(gpus))
    if gpus > 1:
        handler.add_runtime_environment("ENV/MULTIGPU")

    xrsl_path = handler.send_job("echo hello", "job")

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
        handler = ArcHandler(batch_path=str(batch_path), log_path=str(tmp_path), base_dir=str(tmp_path))
        _, _, xrsl = _written(handler, gpus=gpus)

        if expected is None:
            assert "ENV/GPU" not in xrsl
        else:
            assert expected in xrsl


def test_multigpu_runtime_environment_only_above_one_gpu(tmp_path):
    for gpus, expected in ((0, False), (1, False), (4, True)):
        batch_path = tmp_path / f"batch{gpus}"
        batch_path.mkdir()
        handler = ArcHandler(batch_path=str(batch_path), log_path=str(tmp_path), base_dir=str(tmp_path))
        _, _, xrsl = _written(handler, gpus=gpus)

        assert ('(runtimeenvironment="ENV/MULTIGPU")' in xrsl) is expected


def test_payload_is_started_through_bash(handler):
    # ARC gives the execute bit only to the file named in `executable`
    worker, _, _ = _written(handler)

    assert '/bin/bash "./arc_payload_job.sh"' in worker
    assert "./arc_payload_job.sh\n" not in worker.replace('/bin/bash "./arc_payload_job.sh"', "")


def test_worker_uses_the_cvmfs_apptainer(handler):
    worker, _, _ = _written(handler)

    assert APPTAINER in worker
    assert "\napptainer exec" not in worker
    assert "\nsingularity exec" not in worker


def test_worker_keeps_home_in_the_session_dir(handler):
    # apptainer reads home from /etc/passwd, which for a grid pool account is a
    # read-only path that does not exist, and mounting it fails
    worker, _, _ = _written(handler)

    assert '--home "${WORK}"' in worker
    # apptainer refuses APPTAINERENV_HOME, --home is the supported way
    assert "APPTAINERENV_HOME" not in worker
    assert 'export MPLCONFIGDIR="${WORK}/tmp/matplotlib"' in worker


def test_worker_binds_the_cache_filesystems_and_keeps_paths(handler):
    worker, _, _ = _written(handler)

    assert 'BINDS=(--bind "${WORK}:${WORK}")' in worker
    assert "for mount in /cvmfs /exa5 /ceph; do" in worker
    # a :/work bind would break every ANALYSIS_ML_* path the worker exports
    assert ":/work" not in worker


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


def test_extra_binds_are_added_after_the_cache_filesystems(tmp_path):
    handler = ArcHandler(
        batch_path=str(tmp_path),
        log_path=str(tmp_path),
        base_dir=str(tmp_path),
        binds=[("/data0", "/data0")],
    )
    worker, _, _ = _written(handler)

    assert 'BINDS+=(--bind "/data0:/data0")' in worker


def test_walltime_is_quoted_but_slot_counts_are_not(handler):
    handler["walltime"] = "24 hours"
    handler["count"] = 32
    _, _, xrsl = _written(handler)

    assert '(walltime="24 hours")' in xrsl
    assert "(count=32)" in xrsl


def test_stdout_and_gmlog_are_fixed(handler):
    # arccat and the downloaded logs depend on them
    _, _, xrsl = _written(handler)

    assert '(stdout="run.out")' in xrsl
    assert '(gmlog="arc")' in xrsl
    assert "(join=yes)" in xrsl


def test_cpu_job_drops_the_nv_flag(tmp_path):
    handler = ArcHandler(batch_path=str(tmp_path), log_path=str(tmp_path), base_dir=str(tmp_path))
    worker, _, _ = _written(handler, gpus=0)

    assert "--nv" not in worker
    assert "export SEESAWML_NPROC=0" in worker


def test_gpu_job_caps_the_rank_count_at_what_was_asked_for(handler):
    worker, _, _ = _written(handler, gpus=4)

    assert "REQUESTED_GPUS=4" in worker
    assert 'VISIBLE_GPUS="${SLURM_GPUS_ON_NODE:-}"' in worker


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

    assert f"if [ -f {PREPARED_NAME} ]; then" in worker
    assert f'tar -xf {PREPARED_NAME} -C "${{ANALYSIS_ML_RESULTS_DIR}}"' in worker
    # the unpack has to happen before the container starts
    assert worker.index(PREPARED_NAME) < worker.index('/bin/bash "./arc_payload_job.sh"')
