import logging
import os
import tarfile
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from seesawml.utils.logging import logger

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

TAR_URLS = [
    "https://cernbox.cern.ch/s/BKMojNxpXCI8hy5/download",
    "https://unilj-my.sharepoint.com/personal/jg14501_student_uni-lj_si/_layouts/15/download.aspx?share=IQAynOh5piIqSolg7A07l1POAWIyYtONcSVz45EuEVrbR8s",
]
DATA_DIR = _tests_dir / "data"


class TestData:
    """Base class for managing test ROOT and HDF5 files from a CERNBox tar archive."""

    TAR_PREFIX: str = ""

    def __init__(self) -> None:
        self.root_data_dir = DATA_DIR / self.TAR_PREFIX / "root"
        self.hdf5_data_dir = DATA_DIR / self.TAR_PREFIX / "hdf5"
        self.hdf5_varlen_data_dir = DATA_DIR / self.TAR_PREFIX / "hdf5_varlen"

    def _download_and_extract(self) -> None:
        if self.root_data_dir.exists() and self.hdf5_data_dir.exists():
            print("Test data already extracted. No download needed.")
            return

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        tar_path = DATA_DIR / "seesawml_test_files.tar"
        if not tar_path.exists():
            for url in TAR_URLS:
                try:
                    print(f"\nDownloading test data tar from {url}...")
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})  # noqa: S310
                    # without a timeout an unreachable mirror hangs the test session
                    with urllib.request.urlopen(req, timeout=60) as resp, open(tar_path, "wb") as f:  # noqa: S310
                        f.write(resp.read())
                    break
                except urllib.error.URLError as e:
                    print(f"  Failed: {e}")
            else:
                raise RuntimeError("All download URLs failed!")
        else:
            print(f"\nTar already exists at {tar_path}, skipping download.")

        print("Extracting...")
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path) as tf:
            # strip the top-level "seesawml_test_files/" prefix on extraction
            for member in tf.getmembers():
                # skip the top-level directory itself
                parts = Path(member.name).parts
                if len(parts) <= 1:
                    continue
                member.name = str(Path(*parts[1:]))
                tf.extract(member, DATA_DIR)

        # keep the tar for future re-extraction
        print("Download and extraction complete.")

    def download(self) -> None:
        self._download_and_extract()

    def root_file(self, name: str) -> Path:
        return self.root_data_dir / name

    def hdf5_file(self, name: str) -> Path:
        return self.hdf5_data_dir / name

    def hdf5_varlen_file(self, name: str) -> Path:
        return self.hdf5_varlen_data_dir / name


class ttHcc2L(TestData):
    TAR_PREFIX = "tthcc/2L"


@pytest.fixture(scope="session")
def tthcc_2l() -> ttHcc2L:
    """Download ttHcc 2L test files and return the dataset."""
    ds = ttHcc2L()
    ds.download()
    return ds


class PropagateHandler(logging.Handler):
    """Hand a loguru record back to the standard library, which is where `caplog` reads from."""

    def emit(self, record: logging.LogRecord) -> None:
        logging.getLogger(record.name).handle(record)


@pytest.fixture
def caplog(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    """`caplog` sees what seesawml logs, which goes through loguru rather than the standard library.

    Nothing loops back: a test never calls `setup_logger`, so the `InterceptHandler` that carries
    standard library records into loguru is not installed while this sink is.
    """
    handler_id = logger.add(PropagateHandler(), format="{message}", level=0)
    yield caplog
    logger.remove(handler_id)


@pytest.fixture
def compiler_settings() -> Iterator[None]:
    """Start a test with the default settings of `torch.compile`, and undo what it changes, as `compile_backbone` does.

    `monkeypatch` cannot do this. It undoes a change by deleting the setting, and then torch no longer knows it.
    """
    with (
        torch._dynamo.config.patch(optimize_ddp=True, recompile_limit=8, specialize_float=False),
        torch._inductor.config.patch({"triton.cudagraph_or_error": False}),
    ):
        yield
