import argparse
import re
import shutil
import subprocess

import pytest
from omegaconf import OmegaConf
from seesawml.utils import rucio_utils
from seesawml.utils.submit import arc_submit
from seesawml.utils.submit.arc_handler import ArcHandler, WorkerSpec
from seesawml.utils.submit.arc_submit import (
    _build_payload,
    _dataset_files,
    _quote_override,
    _runtime_overrides,
    _submit,
    _validate,
    _write_job,
    rucio_file_names,
    walltime_seconds,
)
from seesawml.utils.submit.arc_submitter import ArcSubmitter
from seesawml.utils.submit.freeze import data_path_overrides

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
        chain=None,
        tag=None,
        gpus=1,
        gpu_type="a100",
        nodes=1,
        cpus=None,
        walltime="2 hours",
        total=None,
        priority=100,
        did="user.jgavrano:piles",
        checkpoint=None,
    )
    defaults.update(overrides)

    return argparse.Namespace(**defaults)


def test_rucio_file_names_strips_the_scope_and_drops_duplicates(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/rucio")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, _RUCIO_OUTPUT, ""),
    )

    assert rucio_file_names("user.jgavrano:piles") == ["p0.hdf5", "p10.hdf5", "p2.hdf5"]


def test_rucio_is_set_up_when_the_shell_has_none(tmp_path, monkeypatch):
    setup = tmp_path / "user" / "atlasLocalSetup.sh"
    setup.parent.mkdir()
    setup.write_text('lsetup() { rucio() { echo "$2.p0.hdf5"; }; }\n')
    monkeypatch.setattr(rucio_utils, "_ATLAS_SETUP", tmp_path)
    monkeypatch.setattr(shutil, "which", lambda name: None)

    assert rucio_file_names("user.jgavrano:piles") == ["piles.p0.hdf5"]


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


def test_a_walltime_is_in_hours_or_has_its_unit():
    walltimes = ("2", "0.5", "2 hours", "90 minutes", "PT24H", "1 day")

    assert [walltime_seconds(text) for text in walltimes] == [7200, 1800, 7200, 5400, 86400, 86400]


def test_a_walltime_without_time_to_run_raises():
    with pytest.raises(ValueError, match="leaves no time"):
        _validate(_args(walltime="5 minutes"))


@pytest.mark.parametrize("subcommand", ["test", "tune"])
def test_only_what_continues_takes_more_than_one_job(subcommand):
    with pytest.raises(ValueError, match="train or train-kfold or chain"):
        _validate(_args(subcommand=subcommand, total="24 hours"))


@pytest.mark.parametrize("priority", [0, 101])
def test_priority_outside_the_range_of_arc_raises(priority):
    with pytest.raises(ValueError, match="1 to 100"):
        _validate(_args(priority=priority))


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"gpus": -1}, "one of"),
        ({"gpus": 8}, r"--gpu-type a100 it can be one of \[0, 1, 2, 3, 4\]"),
        ({"gpu_type": "h100", "gpus": 3}, r"--gpu-type h100 it can be one of \[1, 2, 4\]"),
        ({"gpu_type": "v100", "gpus": 0}, r"one of \[1, 2\]"),
        # as many as a node with a V100 has
        ({"gpu_type": "h100", "cpus": 24}, "could end up on other nodes"),
        ({"nodes": 0}, "needs one or more"),
        ({"nodes": 2, "subcommand": "plot"}, "runs on one node"),
        ({"nodes": 2, "subcommand": "chain"}, "runs on one node"),
    ],
)
def test_gpus_and_nodes_that_a_job_cannot_have_raise(values, message):
    with pytest.raises(ValueError, match=message):
        _validate(_args(**values))


def test_quote_override_protects_a_glob():
    assert _quote_override("a.paths=[p*.hdf5]") == "'a.paths=[p*.hdf5]'"
    assert _quote_override("experiment_config.max_epochs=5") == "experiment_config.max_epochs=5"


def test_devices_is_resolved_on_the_worker():
    # the batch system only tells us how many GPUs we got once the job runs
    assert _runtime_overrides(_args()) == ["++experiment_config.devices=${SEESAWML_NPROC}"]


def test_cpu_job_does_not_set_devices():
    assert _runtime_overrides(_args(gpus=0)) == []


_UPLOADED = [f"v1.{source}.fold_{fold}.p{pile}.hdf5" for source in "ab" for fold in range(3) for pile in range(2)]


def test_a_source_that_reads_a_directory_gets_the_staged_files():
    for source in ({"data": {"paths": ["/data/a/*.hdf5"], "folds_path": None}}, {}):
        overrides = data_path_overrides(OmegaConf.create([source]), _UPLOADED)
        assert overrides == ["++dataset_config.sources.0.data.paths=[*.hdf5]"]


def test_several_sources_have_to_name_their_files():
    # each of them would read the files of all
    sources = OmegaConf.create([{"data": {"paths": ["v1.a.*.hdf5"]}}, {"data": {"paths": ["/data/b/*.hdf5"]}}])

    with pytest.raises(ValueError, match="Source 1 would also read the files of the other sources"):
        data_path_overrides(sources, _UPLOADED)


@pytest.mark.parametrize(
    "data",
    [
        {"paths": ["v1.a.*.hdf5"]},
        {"paths": "v1.a.*.hdf5"},
        {"folds_path": "v1.a.fold_{fold}.p*.hdf5"},
        {"stage_paths": {"train": ["v1.a.fold_0.*", "v1.a.fold_1.*"], "val": ["v1.a.fold_2.*"]}},
    ],
)
def test_a_source_that_names_its_files_keeps_them(data):
    sources = OmegaConf.create([{"data": data}, {"data": {"paths": ["v1.b.*.hdf5"]}}])

    assert data_path_overrides(sources, _UPLOADED) == []
    with pytest.raises(ValueError, match=r"Source 0 reads 'v1\.a\..* no such file"):
        data_path_overrides(sources, ["v1.b.fold_0.p0.hdf5"])


def test_a_source_that_reads_all_files_needs_one_extension():
    sources = OmegaConf.create([{"data": {"paths": ["/data/a/*"]}}])

    assert data_path_overrides(sources, ["a.tree.root", "b.tree.root"]) == [
        "++dataset_config.sources.0.data.paths=[*.root]"
    ]
    with pytest.raises(ValueError, match=r"Source 0 would read all \.hdf5 and \.root files"):
        data_path_overrides(sources, ["p0.hdf5", "summary.root"])


@pytest.mark.parametrize("data", [{"folds_path": "/data/a"}, {"stage_paths": {"train": ["train/*.root"]}}])
def test_stages_in_directories_cannot_read_one_pattern(data):
    with pytest.raises(ValueError, match=f"Source 0 sets data.{next(iter(data))} with a directory"):
        data_path_overrides(OmegaConf.create([{"data": data}]), _UPLOADED)


def test_a_job_without_data_raises():
    with pytest.raises(ValueError, match="--did"):
        _dataset_files(_args(did=None))

    assert _dataset_files(_args(did=None, subcommand="onnx-export")) == []


def test_payload_single_quotes_the_glob_override():
    overrides = ["++dataset_config.sources.0.data.paths=[p*.hdf5]"]
    payload = _build_payload("train", "job", ["seesawml-1.0-py3-none-any.whl"], overrides)

    assert "'++dataset_config.sources.0.data.paths=[p*.hdf5]'" in payload


def test_payload_installs_the_wheel_and_picks_a_launcher():
    payload = _build_payload("train", "job", ["seesawml-1.0-py3-none-any.whl"], [])

    assert "seesawml-1.0-py3-none-any.whl" in payload
    assert "torchrun --standalone --nproc-per-node=${SEESAWML_NPROC}" in payload
    assert 'if [ "${SEESAWML_NPROC}" -gt 1 ]; then' in payload
    # on a node with broken GPUs the command never runs
    assert payload.index(WorkerSpec.broken_line) < payload.index("LAUNCHER")
    # sourcing setup.sh would try an editable install into the read-only image
    assert "setup.sh" not in payload


def test_payload_names_a_node_whose_gpus_do_not_work(tmp_path):
    for name, script in (
        ("uv", ""),
        ("python", 'case "$2" in *torch.empty*) exit 1 ;; esac'),
        ("hostname", "echo gwn09"),
    ):
        (tmp_path / name).write_text(f"#!/bin/bash\n{script}\n")
        (tmp_path / name).chmod(0o755)

    payload = _build_payload("train", "job", ["seesawml-1.0-py3-none-any.whl"], [])
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin"}
    result = subprocess.run(["bash", "-c", payload], cwd=tmp_path, capture_output=True, text=True, env=env)

    # the worker script reads the file, and the command never runs
    assert (tmp_path / WorkerSpec.broken_name).read_text() == "gwn09\n"
    assert WorkerSpec.broken_line in result.stdout
    assert result.returncode == 1 and "Running seesawml" not in result.stdout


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
    # so Lightning starts the ranks of a step, which it leaves to Slurm in any other job
    assert "export SLURM_JOB_NAME=interactive" in payload
    assert 'cp "${WORK}/sizes.yaml" "${WORK}/chain_config/"' in payload
    assert payload.splitlines()[-4].endswith("chain --chain sizes --resume")


def test_a_training_continues_in_the_next_job():
    wheels = ["seesawml-1.0-py3-none-any.whl"]

    assert _build_payload("train", "job", wheels, []).splitlines()[-4].endswith("train --resume")
    assert "--resume" not in _build_payload("test", "job", wheels, [])


def test_an_export_writes_into_the_results():
    payload = _build_payload("onnx-export", "job", ["seesawml-1.0-py3-none-any.whl"], [])

    # nothing else comes back, and its default is the directory of the checkpoint
    assert payload.splitlines()[-4].endswith('onnx-export --output-dir "${ANALYSIS_ML_RESULTS_DIR}/onnx"')


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"subcommand": "chain"}, "needs --chain"),
        ({"subcommand": "test", "chain": "sizes"}, "takes no --chain"),
        ({"chain": "sizes", "tag": "a"}, "leave out --tag"),
    ],
)
def test_chains_that_do_not_fit_raise(values, message):
    with pytest.raises(ValueError, match=message):
        _validate(_args(**values))


@pytest.mark.parametrize("tag", ["a/b", None])
def test_a_tag_that_is_no_file_name_raises(tmp_path, monkeypatch, tag):
    monkeypatch.setattr(arc_submit, "load_config", lambda *args, **kwargs: OmegaConf.create({}))
    # without --tag it is the run name
    monkeypatch.setattr(arc_submit, "resolve_run_name", lambda cfg: "my run")

    with pytest.raises(ValueError, match=f"{tag or 'my run'}' may only hold"):
        _write_job(ArcSubmitter(tmp_path), _args(config_dir=""), tag, "config", [], [])


def test_image_cache_defaults_to_invariant_and_takes_check():
    parser = argparse.ArgumentParser()
    arc_submit._arc_add_args(parser)

    assert parser.parse_args(["train"]).image_cache == "invariant"
    assert parser.parse_args(["train", "--image-cache", "check"]).image_cache == "check"


def test_prepared_files_go_along_by_default():
    parser = argparse.ArgumentParser()
    arc_submit._arc_add_args(parser)

    assert parser.parse_args(["train"]).prepared
    assert not parser.parse_args(["train", "--no-prepared"]).prepared


@pytest.mark.parametrize(("gpus", "queue"), [("1", "gpu"), ("2", "gpu"), ("0", "cpu")])
def test_a_test_job_loads_the_checkpoint_that_goes_along(tmp_path, monkeypatch, gpus, queue):
    (tmp_path / "config.yaml").write_text(
        "dataset_config: {sources: [{data: {paths: [/data/*.hdf5]}}]}\n"
        "backbone_config: {checkpoint: {load: null}}\n"
        "experiment_config: {run_name: evaluation}\n"
        "features_config: {}\ntasks_config: {}\ntrackers_config: {}\ntraining_config: {}\n"
    )
    checkpoint = tmp_path / "step=3_loss=1.5.ckpt"
    checkpoint.touch()
    monkeypatch.setattr(ArcHandler, "build_wheel", lambda self, source_dir: tmp_path / "seesawml.whl")

    parser = argparse.ArgumentParser()
    arc_submit._arc_add_args(parser)
    argv = ["test", "--did", "me:data", "--no-prepared", "--gpus", gpus, "--checkpoint", str(checkpoint)]
    args = parser.parse_args(argv, argparse.Namespace(config_dir=str(tmp_path)))
    _write_job(ArcSubmitter(tmp_path), args, None, "config", [], ["p0.hdf5"])

    batch = tmp_path / "evaluation/batch"
    xrsl = (batch / "evaluation.xrsl").read_text()
    assert f'("{checkpoint.name}" "{checkpoint}")' in xrsl
    assert f'(queue="{queue}")' in xrsl
    assert (f'(runtimeenvironment="ENV/GPU" "{gpus}")' in xrsl) is (gpus != "0")
    assert "MULTIGPU" not in xrsl
    assert OmegaConf.load(batch / "evaluation.yaml").backbone_config.checkpoint.load == f"/job/{checkpoint.name}"


def test_every_fold_is_a_training_with_its_own_jobs(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text(
        "dataset_config:\n"
        "  sources: [{data: {folds_path: 'fold_{fold}.p*.hdf5'}}]\n"
        "  k_folding: {current_fold: 0, n_folds: 3}\n"
        "features_config: {}\ntasks_config: {}\ntrackers_config: {}\ntraining_config: {}\nbackbone_config: {}\n"
        "experiment_config: {run_name: cross_validation}\n"
    )
    monkeypatch.setattr(ArcHandler, "build_wheel", lambda self, source_dir: tmp_path / "seesawml.whl")
    monkeypatch.setattr(arc_submit, "rucio_file_names", lambda did: [f"fold_{fold}.p0.hdf5" for fold in range(3)])

    parser = argparse.ArgumentParser()
    arc_submit._arc_add_args(parser)
    argv = ["train-kfold", "--did", "me:data", "--no-prepared", "--walltime", "2", "--total", "24", "--dry-run"]
    settings = argparse.Namespace(config_dir=str(tmp_path), config_name="config", overrides=[])
    _submit(ArcSubmitter(tmp_path / "arc"), parser.parse_args(argv, settings))

    job_names = set()
    for fold in range(3):
        name = f"cross_validation_fold{fold}"
        batch = tmp_path / "arc" / name / "batch"
        cfg = OmegaConf.load(batch / f"{name}.yaml")
        assert (cfg.dataset_config.k_folding.current_fold, cfg.experiment_config.run_name) == (fold, name)
        assert f"--config-name {name} train " in (batch / f"arc_payload_{name}.sh").read_text()
        # ARC keeps 15 characters, and a job on a broken node finds its next one by the name
        job_names.add(re.search(r'\(jobname="(.*)"\)', (batch / f"{name}.xrsl").read_text()).group(1)[:15])

    assert len(job_names) == 3


@pytest.mark.parametrize(
    ("flags", "site", "expected"),
    [
        ("", "arc01.vega.izum.si", ["(count=32)", '(runtimeenvironment="ENV/GPU" "1")', "/seesawml.sif"]),
        ("--gpus 4", "arc01.vega.izum.si", ["(count=64)", '(runtimeenvironment="ENV/GPU" "4")']),
        ("--gpu-type h100", "hpc.arnes.si", ["(count=26)", '(runtimeenvironment="ENV/GPU")', "/seesawml.sif"]),
        ("--gpu-type h100 --gpus 2", "hpc.arnes.si", ["(count=32)", '(runtimeenvironment="ENV/MULTIGPU")']),
        (
            "--gpu-type h100 --gpus 4",
            "hpc.arnes.si",
            ["(count=96)", '(runtimeenvironment="ENV/MULTIGPU")', '(exclusiveexecution="yes")'],
        ),
        # the last environment sets the kind of node
        (
            "--gpu-type v100 --nodes 12",
            "hpc.arnes.si",
            [
                "(count=96)\n(countpernode=8)",
                '(runtimeenvironment="ENV/GPU")\n(runtimeenvironment="ENV/ZEN2")',
                "/legacy_seesawml.sif",
            ],
        ),
    ],
)
def test_a_job_asks_for_its_gpus_the_way_of_the_site(tmp_path, monkeypatch, flags, site, expected):
    (tmp_path / "config.yaml").write_text(
        "dataset_config: {sources: [{data: {paths: [/data/*.hdf5]}}]}\n"
        "experiment_config: {run_name: training}\n"
        "features_config: {}\ntasks_config: {}\ntrackers_config: {}\ntraining_config: {}\nbackbone_config: {}\n"
    )
    monkeypatch.setattr(ArcHandler, "build_wheel", lambda self, source_dir: tmp_path / "seesawml.whl")

    parser = argparse.ArgumentParser()
    arc_submit._arc_add_args(parser)
    argv = ["train", "--did", "me:data", "--no-prepared", *flags.split()]
    args = parser.parse_args(argv, argparse.Namespace(config_dir=str(tmp_path)))
    _validate(args)
    series = _write_job(ArcSubmitter(tmp_path), args, None, "config", [], ["p0.hdf5"])

    xrsl = (tmp_path / "training/batch/training.xrsl").read_text()
    assert series.clusters[0] == site
    for text in expected:
        assert text in xrsl

    cfg = OmegaConf.load(tmp_path / "training/batch/training.yaml")
    assert cfg.experiment_config.num_nodes == args.nodes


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
