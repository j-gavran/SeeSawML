import shutil
import tempfile

import pytest
from seesawml.utils.helpers import TmpStager


def test_an_interrupted_copy_is_not_taken_for_a_staged_file(tmp_path, monkeypatch):
    source, tmp = tmp_path / "source", tmp_path / "tmp"
    source.mkdir()
    tmp.mkdir()
    (source / "p0.hdf5").write_text("whole")
    monkeypatch.setenv("ANALYSIS_ML_USE_TMP", "1")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))

    def interrupted(_, dst):
        with open(dst, "w") as f:
            f.write("wh")
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(shutil, "copy2", interrupted)
        TmpStager(input_dir=str(source), tag="a")

    assert not list(tmp.glob("*/*.hdf5"))

    TmpStager(input_dir=str(source), tag="a")
    assert [path.read_text() for path in tmp.glob("*/*.hdf5")] == ["whole"]
