import argparse
import shutil
import subprocess

import pytest
from omegaconf import OmegaConf
from seesawml.utils.submit import arc_submit
from seesawml.utils.submit.arc_submit import (
    _build_payload,
    _quote_override,
    _runtime_overrides,
    _validate,
    check_data_glob,
    data_glob,
    read_file_list,
    rucio_file_names,
    select_files,
)
from seesawml.utils.submit.freeze import check_sources_take_glob

_RUCIO_OUTPUT = """\
+------------------------------------+--------------------------------------+-------------+------------+
| SCOPE:NAME                         | GUID                                 | ADLER32     | FILESIZE   |
|------------------------------------+--------------------------------------+-------------+------------|
| user.jgavrano:p0.hdf5              | 6C6E0A4E-6C7F-4E4E-9C1D-3E0F5A2B1C4D | ad:1a2b3c4d | 1.000 GB   |
| user.jgavrano:p10.hdf5             | 7D7F1B5F-7D80-5F5F-AD2E-4F1069 3C2D5E | ad:2b3c4d5e | 1.000 GB   |
| user.jgavrano:p2.hdf5              | 8E802C60-8E91-6060-BE3F-501A7A4D3E6F | ad:3c4d5e6f | 1.000 GB   |
+------------------------------------+--------------------------------------+-------------+------------+
Total files : 3
"""


def _args(**overrides):
    defaults = dict(
        subcommand="train",
        steps=None,
        gpus=1,
        max_resubmit=0,
        walltime="24 hours",
        priority=100,
        file_list=None,
        did="user.jgavrano:piles",
        checkpoint=None,
        keep_data_paths=False,
        max_files=None,
        data_glob=None,
    )
    defaults.update(overrides)

    return argparse.Namespace(**defaults)


def test_select_files_orders_piles_numerically_not_lexicographically():
    names = ["p10.hdf5", "p2.hdf5", "p1.hdf5"]

    assert select_files(names, 2) == ["p1.hdf5", "p2.hdf5"]


def test_select_files_orders_the_names_of_a_rucio_upload_by_pile():
    names = ["v1.fold_0.p10.hdf5", "v1.fold_1.p1.hdf5", "v1.fold_0.p2.hdf5", "v1.fold_0.p1.hdf5"]

    assert select_files(names, 3) == ["v1.fold_0.p1.hdf5", "v1.fold_1.p1.hdf5", "v1.fold_0.p2.hdf5"]


def test_select_files_without_a_limit_keeps_everything():
    names = ["p1.hdf5", "p0.hdf5"]

    assert select_files(names, None) == ["p0.hdf5", "p1.hdf5"]


def test_select_files_orders_a_root_dataset_by_name():
    names = ["b.tree.root", "a.tree.root", "c.tree.root"]

    assert select_files(names, 2) == ["a.tree.root", "b.tree.root"]


def test_select_files_falls_back_to_names_for_a_mixed_dataset():
    names = ["p1.hdf5", "summary.root"]

    assert select_files(names, None) == ["p1.hdf5", "summary.root"]


def test_data_glob_follows_the_staged_extension():
    assert data_glob(["p0.hdf5", "p1.hdf5"], None) == "*.hdf5"
    assert data_glob(["a.tree.root", "b.tree.root"], None) == "*.root"


def test_data_glob_falls_back_when_extensions_differ():
    assert data_glob(["p0.hdf5", "summary.root"], None) == "*"


def test_data_glob_respects_an_explicit_pattern():
    assert data_glob(["p0.hdf5"], "p*.hdf5") == "p*.hdf5"


def test_rucio_file_names_strips_the_scope_and_drops_duplicates(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/rucio")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, _RUCIO_OUTPUT, ""),
    )

    assert rucio_file_names("user.jgavrano:piles") == ["p0.hdf5", "p10.hdf5", "p2.hdf5"]


def test_rucio_missing_points_at_the_file_list_escape_hatch(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)

    with pytest.raises(RuntimeError, match="--file-list"):
        rucio_file_names("user.jgavrano:piles")


def test_did_without_a_scope_raises():
    with pytest.raises(ValueError, match="<scope>:<name>"):
        rucio_file_names("piles")


def test_rucio_listing_nothing_raises(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/rucio")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, "Total files : 0\n", ""),
    )

    with pytest.raises(RuntimeError, match="listed no file"):
        rucio_file_names("user.jgavrano:piles")


def test_read_file_list_skips_blanks_and_comments(tmp_path):
    path = tmp_path / "files.txt"
    path.write_text("# piles\np0.hdf5\n\n  p1.hdf5  \n")

    assert read_file_list(path) == ["p0.hdf5", "p1.hdf5"]


def test_bare_number_walltime_raises():
    with pytest.raises(ValueError, match="minutes"):
        _validate(_args(walltime="1440"))


@pytest.mark.parametrize("priority", [0, 101])
def test_priority_outside_the_range_of_arc_raises(priority):
    with pytest.raises(ValueError, match="1 to 100"):
        _validate(_args(priority=priority))


def test_gpus_above_a_node_raises():
    with pytest.raises(ValueError, match="A100"):
        _validate(_args(gpus=8))


def test_negative_gpus_raises():
    with pytest.raises(ValueError, match="cannot be negative"):
        _validate(_args(gpus=-1))


def test_file_list_without_a_did_raises():
    with pytest.raises(ValueError, match="scope"):
        _validate(_args(file_list="files.txt", did=None))


def test_data_glob_may_not_catch_the_jobs_own_files():
    # ARC stages everything flat, so a wide glob reaches the image and the scripts
    staged = ["p0.hdf5", "p1.hdf5", "arc_payload_job.sh", "seesawml.sif"]

    with pytest.raises(ValueError, match="also matches"):
        check_data_glob("*", ["p0.hdf5", "p1.hdf5"], staged)


def test_data_glob_may_not_catch_a_staged_checkpoint():
    # --checkpoint pretrained.ckpt sits next to the piles, and `p*` finds it
    staged = ["p0.hdf5", "pretrained.ckpt", "arc_payload_job.sh"]

    with pytest.raises(ValueError, match=r"pretrained.ckpt"):
        check_data_glob("p*", ["p0.hdf5"], staged)


def test_a_narrow_data_glob_is_accepted():
    staged = ["p0.hdf5", "p1.hdf5", "arc_payload_job.sh", "arc_prepared.tar", "seesawml.sif"]

    check_data_glob("*.hdf5", ["p0.hdf5", "p1.hdf5"], staged)


def test_the_arc_prefix_keeps_a_pile_glob_safe():
    # the job's own files are named so that even `p*` no longer reaches them
    staged = ["p0.hdf5", "arc_payload_job.sh", "arc_prepared.tar", "arc_job.sh"]

    check_data_glob("p*.hdf5", ["p0.hdf5"], staged)


def test_quote_override_protects_a_glob():
    assert _quote_override("a.paths=[p*.hdf5]") == "'a.paths=[p*.hdf5]'"
    assert _quote_override("experiment_config.max_epochs=5") == "experiment_config.max_epochs=5"


def test_devices_is_resolved_on_the_worker():
    # the batch system only tells us how many GPUs we got once the job runs
    overrides = _runtime_overrides(_args(), sources=1, glob="*.hdf5")

    assert "++experiment_config.devices=${SEESAWML_NPROC}" in overrides


def test_cpu_job_does_not_set_devices():
    overrides = _runtime_overrides(_args(gpus=0), sources=1, glob="*.hdf5")

    assert not any(o.startswith("++experiment_config.devices") for o in overrides)


def test_data_paths_are_rewritten_per_source():
    overrides = _runtime_overrides(_args(), sources=2, glob="*.hdf5")

    assert "++dataset_config.sources.0.data.paths=[*.hdf5]" in overrides
    assert "++dataset_config.sources.1.data.paths=[*.hdf5]" in overrides


def test_data_paths_take_a_root_glob_just_as_well():
    overrides = _runtime_overrides(_args(), sources=1, glob="*.root")

    assert "++dataset_config.sources.0.data.paths=[*.root]" in overrides


@pytest.mark.parametrize("key", ["stage_paths", "folds_path"])
def test_a_source_with_stages_does_not_take_one_glob(key):
    check_sources_take_glob(OmegaConf.create([{"data": {"paths": ["a"], key: None}}, {}]))

    with pytest.raises(ValueError, match=f"Source 1 sets data.{key}.*--keep-data-paths"):
        check_sources_take_glob(OmegaConf.create([{"data": {"paths": ["a"]}}, {"data": {key: "b"}}]))


def test_keep_data_paths_leaves_the_config_alone():
    overrides = _runtime_overrides(_args(keep_data_paths=True), sources=2, glob="*.hdf5")

    assert not any("data.paths" in o for o in overrides)


def test_payload_single_quotes_the_glob_override():
    payload = _build_payload(
        "train", "job", ["seesawml-1.0-py3-none-any.whl"], _runtime_overrides(_args(), 1, "p*.hdf5")
    )

    assert "'++dataset_config.sources.0.data.paths=[p*.hdf5]'" in payload


def test_payload_installs_the_wheel_and_picks_a_launcher():
    payload = _build_payload("train", "job", ["seesawml-1.0-py3-none-any.whl"], [])

    assert "seesawml-1.0-py3-none-any.whl" in payload
    assert "torchrun --standalone --nproc-per-node=${SEESAWML_NPROC}" in payload
    assert 'if [ "${SEESAWML_NPROC}" -gt 1 ]; then' in payload
    # sourcing setup.sh would try an editable install into the read-only image
    assert "setup.sh" not in payload


def test_payload_installs_the_plugin_wheels_with_seesawml():
    payload = _build_payload("plot", "job", ["seesawml-1.0-py3-none-any.whl", "nnsf-0.1.0-py3-none-any.whl"], [])

    # a checkpoint of a plugin model loads only when the plugin registered its backbone
    assert '"${WORK}/seesawml-1.0-py3-none-any.whl" "${WORK}/nnsf-0.1.0-py3-none-any.whl"; then' in payload


def test_payload_exits_with_the_training_status():
    payload = _build_payload("train", "job", ["seesawml-1.0-py3-none-any.whl"], [])
    lines = payload.splitlines()

    # `echo` would otherwise mask a crash and ARC would call the job finished
    assert lines[-3] == "RC=$?"
    assert lines[-1] == "exit ${RC}"
    assert lines[-4].startswith("${LAUNCHER}")


def test_a_chain_is_one_process_that_reads_the_staged_steps():
    payload = _build_payload("chain", "sizes", ["seesawml-1.0-py3-none-any.whl"], [])

    # under torchrun every rank would run the whole chain
    assert "torchrun" not in payload
    assert payload.splitlines()[-4].endswith('chain --steps "${WORK}/sizes.yaml"')


@pytest.mark.parametrize(("subcommand", "steps"), [("chain", None), ("train", "sizes.yaml")])
def test_only_a_chain_takes_steps(subcommand, steps):
    with pytest.raises(ValueError, match="needs --steps"):
        _validate(_args(subcommand=subcommand, steps=steps))


def test_image_cache_defaults_to_invariant_and_takes_check():
    parser = argparse.ArgumentParser()
    arc_submit._arc_add_args(parser)

    assert parser.parse_args(["train"]).image_cache == "invariant"
    assert parser.parse_args(["train", "--image-cache", "check"]).image_cache == "check"


def test_queue_follows_the_gpu_count():
    parser = argparse.ArgumentParser()
    arc_submit._arc_add_args(parser)

    # a CPU job on the gpu partition would wait for a GPU it never uses
    assert parser.parse_args(["train"]).queue is None
    assert parser.parse_args(["prepare", "--queue", "cpu"]).queue == "cpu"


def test_slot_defaults_follow_the_gpu_count():
    assert arc_submit._SLOTS_ONE_GPU == 32
    assert arc_submit._SLOTS_WHOLE_NODE == 64


def test_payload_forwards_the_allocator_config_when_set(monkeypatch):
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    payload = _build_payload("train", "job", ["seesawml-1.0-py3-none-any.whl"], [])
    lines = payload.splitlines()

    export = "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
    assert export in lines
    # torch reads it at import, so it has to precede the launcher
    assert lines.index(export) < lines.index("python -m seesawml.utils.setup.run_setup")


def test_payload_leaves_the_allocator_alone_when_unset(monkeypatch):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    payload = _build_payload("train", "job", ["seesawml-1.0-py3-none-any.whl"], [])

    assert "PYTORCH_CUDA_ALLOC_CONF" not in payload
