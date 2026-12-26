import argparse

import pytest
from omegaconf import OmegaConf
from seesawml.preprocessing import rucio_dataset_upload
from seesawml.preprocessing.rucio_dataset_upload import flat_names
from seesawml.utils import rucio_utils
from seesawml.utils.rucio_utils import fill_dataset

SCOPE = "user.jdoe"


@pytest.fixture
def data_dir(tmp_path):
    """Two sources with the same file names in two folds."""
    for source in ("Run2", "Run3"):
        for fold in (0, 1):
            folder = tmp_path / "ml_data" / source / f"fold_{fold}"
            folder.mkdir(parents=True)
            for pile in (0, 1):
                (folder / f"p{pile}.hdf5").write_bytes(b"x")

    return tmp_path / "ml_data"


@pytest.fixture
def rucio(monkeypatch):
    """Replace `rucio` by a dictionary with the files and the state of one dataset."""
    state = {"files": [], "open": True, "uploads": [], "commands": []}

    def run_rucio(*args):
        state["commands"].append(args[0])
        if args[0] == "stat":
            return f"scope: {SCOPE}\nopen:                                 {state['open']}\n"

        if args[0] == "list-content":
            return "\n".join(f"{SCOPE}:{name}" for name in state["files"])

        if args[0] == "list-dids":
            return args[2] if state["files"] else ""

        if args[0] == "close":
            state["open"] = False

        return ""

    def upload_files(scope, did, rse, files):
        state["uploads"].append(list(files))
        state["files"].extend(files)

    monkeypatch.setattr(rucio_utils, "run_rucio", run_rucio)
    monkeypatch.setattr(rucio_dataset_upload, "run_rucio", run_rucio)
    monkeypatch.setattr(rucio_utils, "upload_files", upload_files)

    return state


def test_flat_names_hold_the_folders(data_dir):
    (data_dir / "p0.hdf5").write_bytes(b"x")
    (data_dir / "notes.txt").write_text("not a pile")

    files = flat_names(data_dir, "ttHcc.v4.r1")

    assert len(files) == 9
    assert files["ttHcc.v4.r1.p0.hdf5"] == data_dir / "p0.hdf5"
    assert files["ttHcc.v4.r1.Run3.fold_1.p0.hdf5"] == data_dir / "Run3" / "fold_1" / "p0.hdf5"


def test_flat_names_go_into_linked_folders(data_dir, tmp_path):
    (data_dir / "Run2").rename(tmp_path / "elsewhere")
    (data_dir / "Run2").symlink_to(tmp_path / "elsewhere")

    assert "v1.Run2.fold_1.p0.hdf5" in flat_names(data_dir, "v1")


def test_flat_names_refuses_two_files_with_one_name(data_dir):
    (data_dir / "Run2.fold_0.p0.hdf5").write_bytes(b"x")

    with pytest.raises(ValueError, match="same flat name"):
        flat_names(data_dir, "ttHcc.v4.r1")


def test_flat_names_refuses_a_name_that_rucio_does_not_take(data_dir):
    with pytest.raises(ValueError, match="not a valid rucio name"):
        flat_names(data_dir, "ttH(cc).r1")


def test_flat_names_without_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="No HDF5 file"):
        flat_names(tmp_path, "ttHcc.v4.r1")


def test_fill_dataset_continues_in_batches_and_closes(data_dir, rucio, monkeypatch):
    monkeypatch.setattr(rucio_utils, "_FILES_PER_UPLOAD", 3)
    files = flat_names(data_dir, "ttHcc.v4.r1")
    names = list(files)
    rucio["files"] = names[:3]

    fill_dataset(SCOPE, "piles", files, "RSE", exists=True)

    assert rucio["uploads"] == [names[3:6], names[6:]]
    assert rucio["commands"][-1] == "close"

    # a second call finds the complete and closed dataset
    fill_dataset(SCOPE, "piles", files, "RSE", exists=True)

    assert len(rucio["uploads"]) == 2
    assert rucio["commands"].count("close") == 1


def test_fill_dataset_refuses_a_closed_dataset_without_all_files(data_dir, rucio):
    files = flat_names(data_dir, "ttHcc.v4.r1")
    rucio["files"] = list(files)[:3]
    rucio["open"] = False

    with pytest.raises(RuntimeError, match="closed without 5 of its files"):
        fill_dataset(SCOPE, "piles", files, "RSE", exists=True)

    assert rucio["uploads"] == []


@pytest.mark.parametrize("dry_run", [True, False])
def test_command(data_dir, rucio, monkeypatch, dry_run):
    monkeypatch.setenv("RUCIO_ACCOUNT", "jdoe")
    monkeypatch.setattr(rucio_utils.shutil, "which", lambda name: name)
    args = argparse.Namespace(data_dir=data_dir, tag="ttHcc.v4", revision=1, rse="RSE", dry_run=dry_run)

    rucio_dataset_upload.rucio_dataset_upload.run(OmegaConf.create(), args)

    if dry_run:
        assert rucio["commands"] == [] and rucio["uploads"] == []
    else:
        assert rucio["commands"] == ["list-dids", "close"]
        assert len(rucio["files"]) == 8
