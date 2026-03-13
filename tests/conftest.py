import os
import urllib.request
from pathlib import Path

import pytest

# set environment variables needed by seesawml at import time
_tests_dir = Path(__file__).parent
_seesawml_dir = _tests_dir.parent

_env_defaults = {
    "ANALYSIS_ML_CODE_DIR": str(_seesawml_dir.parent.parent),
    "ANALYSIS_ML_OUTPUT_DIR": str(_tests_dir / "output"),
    "ANALYSIS_ML_DATA_DIR": str(_tests_dir / "output" / "ml_data"),
    "ANALYSIS_ML_CONFIG_DIR": str(_tests_dir / "configs"),
    "ANALYSIS_ML_RESULTS_DIR": str(_tests_dir / "output" / "ml_results"),
    "ANALYSIS_ML_MODELS_DIR": str(_tests_dir / "output" / "ml_results" / "models"),
    "ANALYSIS_ML_LOGS_DIR": str(_tests_dir / "output" / "ml_results" / "logs"),
}

for key, value in _env_defaults.items():
    os.environ.setdefault(key, value)


class TestData:
    """Base class for managing test ROOT and HDF5 files from EOS."""

    ROOT_CERNBOX_BASE: str = ""
    ROOT_FILES: list[str] = []

    HDF5_CERNBOX_BASE: str = ""
    HDF5_FILES: list[str] = []

    def __init__(
        self,
        root_data_dir: Path | None = None,
        hdf5_data_dir: Path | None = None,
    ) -> None:
        root_base = root_data_dir or Path(__file__).parent / "data" / "root"
        hdf5_base = hdf5_data_dir or Path(__file__).parent / "data" / "hdf5"

        self.root_data_dir = root_base / type(self).__name__
        self.hdf5_data_dir = hdf5_base / type(self).__name__

    @staticmethod
    def _download_file(url: str, dst: Path) -> None:
        urllib.request.urlretrieve(url, dst)

    def _download_files(self, data_dir: Path, cernbox_base: str, files: list[str]) -> None:
        data_dir.mkdir(parents=True, exist_ok=True)
        missing = [f for f in files if not (data_dir / f).exists()]
        if not missing:
            print("All test files already exist locally. No download needed.")
            return None

        print(f"\nDownloading {len(missing)} test file(s) from CERNBox...")
        for filename in missing:
            print(f"  {filename}")
            self._download_file(f"{cernbox_base}/{filename}", data_dir / filename)

        print("Downloads complete.")

    def download(self) -> None:
        if self.ROOT_FILES:
            self._download_files(self.root_data_dir, self.ROOT_CERNBOX_BASE, self.ROOT_FILES)

        if self.HDF5_FILES:
            self._download_files(self.hdf5_data_dir, self.HDF5_CERNBOX_BASE, self.HDF5_FILES)

    def root_file(self, name: str) -> Path:
        return self.root_data_dir / name

    def hdf5_file(self, name: str) -> Path:
        return self.hdf5_data_dir / name


class ttHcc2L(TestData):
    ROOT_CERNBOX_BASE = "https://cernbox.cern.ch/remote.php/dav/public-files/fyPmyYHfKLZQjP7"
    HDF5_CERNBOX_BASE = "https://cernbox.cern.ch/remote.php/dav/public-files/1PeSkc9NtOjkjG9"

    # 1% of actual ttHcc 2L dataset, for testing purposes only
    ROOT_FILES = [
        "data.Nominal.root",
        "EWK.Nominal.root",
        "othertop_nottX.Nominal.root",
        "ttbar_bb_HF1b1B.Nominal.root",
        "ttbar_bb_HF2bNo1B.Nominal.root",
        "ttbar_enhanced_HF1c1C.Nominal.root",
        "ttbar_enhanced_HF2cNo1C.Nominal.root",
        "ttbar_enhanced_HFlight.Nominal.root",
        "ttH_bb.Nominal.root",
        "ttH_cc.Nominal.root",
        "ttH_other.Nominal.root",
        "ttW.Nominal.root",
        "ttZ_bb.Nominal.root",
        "ttZ_cc.Nominal.root",
        "ttZ_other.Nominal.root",
        "VH.Nominal.root",
    ]
    HDF5_FILES = [f"p{i}.hdf5" for i in range(11)]


@pytest.fixture(scope="session")
def tthcc_2l() -> ttHcc2L:
    """Download ttHcc 2L test files and return the dataset."""
    ds = ttHcc2L()
    ds.download()
    return ds
