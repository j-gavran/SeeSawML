import argparse
import re
import tarfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError, URLError

from omegaconf import DictConfig
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TaskID,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

from seesawml.commands import Command
from seesawml.datasets.collection import COLLECTION, Dataset, get_dataset
from seesawml.datasets.sources import RemoteFile, open_url
from seesawml.utils.logging import logger

# HTTP status codes worth another attempt, every other 4xx or 5xx answer is final
TRANSIENT_HTTP_STATUS = (408, 425, 429, 500, 502, 503, 504)


class DownloadError(RuntimeError):
    """A file could not be fetched or did not pass verification."""


def list_dataset_files(dataset: Dataset, include: str | None = None) -> list[RemoteFile]:
    """Resolve every source of `dataset`, keeping the files whose relative path matches `include`."""
    pattern = None
    if include is not None:
        pattern = re.compile(include)

    files = []
    for source in dataset.sources:
        logger.info(f"Listing {source.describe()}")
        for remote_file in source.list_files():
            if pattern is not None and pattern.search(remote_file.relative_path) is None:
                continue

            files.append(remote_file)

    if not files:
        raise ValueError(f"{dataset.name}: no file matches --include {include!r}. ")

    return files


class Downloader:
    """Fetch the files of a `Dataset` over HTTPS into `root/<dataset name>/`.

    Every file streams into a `.part` file that is renamed once complete, so an interrupted run
    resumes with an HTTP range request instead of starting over. A file that already exists with
    the listed size is skipped.
    """

    def __init__(
        self,
        root: Path,
        workers: int = 4,
        retries: int = 5,
        chunk_size: int = 1 << 20,
        timeout: float = 120.0,
    ) -> None:
        self.root = Path(root)
        self.workers = int(workers)
        self.retries = int(retries)
        self.chunk_size = int(chunk_size)
        self.timeout = float(timeout)
        self._stop = threading.Event()

        if self.workers < 1:
            raise ValueError(f"Downloader: workers is {self.workers}, pass at least 1.")

        if self.retries < 0:
            raise ValueError(f"Downloader: retries is {self.retries}, pass 0 or more.")

    def download(self, dataset: Dataset, include: str | None = None) -> list[Path]:
        """Download `dataset` below `root` and return the local paths, archives unpacked."""
        files = list_dataset_files(dataset, include)
        target_dir = self.root / dataset.name
        target_dir.mkdir(parents=True, exist_ok=True)

        paths = self.download_files(files, target_dir)

        if dataset.extract_archives:
            for path in paths:
                if path.suffix == ".tar":
                    _extract_archive(path)

        return paths

    def download_files(self, files: list[RemoteFile], target_dir: Path) -> list[Path]:
        """Download `files` into `target_dir`, `workers` at a time, and raise if any of them failed."""
        self._stop.clear()

        total = 0
        for remote_file in files:
            total += remote_file.size or 0

        paths: list[Path] = []
        failures: list[str] = []
        progress = _download_progress()
        with progress, ThreadPoolExecutor(max_workers=self.workers) as pool:
            overall = progress.add_task("total", total=total)

            futures: dict[Future[Path], RemoteFile] = {}
            for remote_file in files:
                future = pool.submit(self._download_one, remote_file, target_dir, progress, overall)
                futures[future] = remote_file

            try:
                for future, remote_file in futures.items():
                    try:
                        paths.append(future.result())
                    except DownloadError as error:
                        failures.append(f"{remote_file.relative_path}: {error}")
            except KeyboardInterrupt:
                # stop the workers after their current chunk, the .part files stay for the next run
                self._stop.set()
                pool.shutdown(cancel_futures=True)
                raise

        if failures:
            joined = "\n  ".join(failures)
            raise DownloadError(
                f"{len(failures)} of {len(files)} files failed in {target_dir}:\n  {joined}\n"
                "Run the same command again to retry them."
            )

        return paths

    def _download_one(self, remote_file: RemoteFile, target_dir: Path, progress: Progress, overall: TaskID) -> Path:
        path = target_dir / remote_file.relative_path
        if path.exists() and (remote_file.size is None or path.stat().st_size == remote_file.size):
            progress.update(overall, advance=remote_file.size or 0)
            return path

        path.parent.mkdir(parents=True, exist_ok=True)
        part_path = path.with_name(path.name + ".part")
        if part_path.exists():
            progress.update(overall, advance=part_path.stat().st_size)

        task = progress.add_task(remote_file.relative_path, total=remote_file.size)
        attempt = 0
        while True:
            try:
                self._stream(remote_file, part_path, progress, task, overall)
                break
            except (URLError, TimeoutError, IncompleteRead, ConnectionResetError) as error:
                attempt += 1
                if not _is_transient(error) or attempt > self.retries:
                    raise DownloadError(f"{error} ({remote_file.url})") from error

                delay = min(2**attempt, 60)
                logger.warning(f"{remote_file.relative_path}: {error}, retry {attempt}/{self.retries} in {delay} s")
                time.sleep(delay)

        progress.remove_task(task)
        part_path.replace(path)
        return path

    def _stream(
        self,
        remote_file: RemoteFile,
        part_path: Path,
        progress: Progress,
        task: TaskID,
        overall: TaskID,
    ) -> None:
        offset = 0
        if part_path.exists():
            offset = part_path.stat().st_size

        if remote_file.size is not None and offset > remote_file.size:
            # a partial file longer than the listed size cannot be resumed
            logger.warning(f"{remote_file.relative_path}: partial file is longer than the listed size, starting over")
            progress.update(overall, advance=-offset)
            part_path.unlink()
            offset = 0

        if offset and offset == remote_file.size:
            # an earlier run fetched everything but was interrupted before the rename
            return

        headers = {}
        if offset:
            headers["Range"] = f"bytes={offset}-"

        with open_url(remote_file.url, headers=headers, timeout=self.timeout) as response:
            if offset and response.status != 206:
                # the host ignored the range request and sends the file from the start
                logger.warning(
                    f"{remote_file.relative_path}: host answered {response.status} instead of 206, starting over"
                )
                progress.update(overall, advance=-offset)
                offset = 0

            progress.update(task, completed=offset)
            mode = "ab" if offset else "wb"
            with part_path.open(mode) as out:
                while True:
                    if self._stop.is_set():
                        raise DownloadError("interrupted, the partial file is kept for the next run")

                    chunk = response.read(self.chunk_size)
                    if not chunk:
                        break

                    out.write(chunk)
                    progress.update(task, advance=len(chunk))
                    progress.update(overall, advance=len(chunk))

            # a connection that drops early ends the stream without an error, report the missing bytes
            if response.length:
                raise IncompleteRead(b"", response.length)


def _is_transient(error: Exception) -> bool:
    if isinstance(error, HTTPError):
        return error.code in TRANSIENT_HTTP_STATUS

    return True


def _extract_archive(path: Path) -> None:
    """Unpack `path` next to itself once, leaving a `.extracted` marker behind."""
    marker = path.with_name(path.name + ".extracted")
    if marker.exists():
        return

    logger.info(f"Extracting {path}")
    with tarfile.open(path) as archive:
        archive.extractall(path.parent, filter="data")

    marker.touch()


def _download_progress() -> Progress:
    return Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        transient=True,
    )


def _human_size(size: int | None) -> str:
    if size is None:
        return "unknown size"

    value = float(size)
    for unit in ("B", "kB", "MB", "GB"):
        if value < 1000:
            return f"{value:.1f} {unit}"

        value /= 1000

    return f"{value:.1f} TB"


def _print_collection() -> None:
    for name in sorted(COLLECTION):
        dataset = COLLECTION[name]
        sources = ", ".join(source.describe() for source in dataset.sources)
        logger.opt(colors=True).info(
            f"<bold>{name}</bold>: {dataset.description}\n    sources: {sources}\n    reference: {dataset.reference}"
        )


def _print_files(name: str, include: str | None) -> None:
    files = list_dataset_files(get_dataset(name), include=include)

    total = 0
    for remote_file in files:
        logger.info(f"{remote_file.relative_path}  {_human_size(remote_file.size)}")
        total += remote_file.size or 0

    logger.info(f"{name}: {len(files)} files, {_human_size(total)}")


def _download_dataset_add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-d",
        "--dataset",
        nargs="+",
        default=[],
        help=f"Names of the datasets to download. Known: {', '.join(sorted(COLLECTION))}.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="Directory that receives one sub-directory per dataset.",
    )
    parser.add_argument(
        "--include",
        type=str,
        default=None,
        help="Regular expression, only files whose path inside the dataset matches are downloaded.",
    )
    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=4,
        help="Number of files downloaded in parallel.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List the files and their sizes without downloading.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Print the collection of known datasets and exit.",
    )


def _download_dataset_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    if args.list:
        _print_collection()
        return None

    if not args.dataset:
        raise RuntimeError("download-dataset: no dataset given. Pass --dataset NAME, or --list to see the collection.")

    if args.dry_run:
        for name in args.dataset:
            _print_files(name, args.include)

        return None

    if args.output_dir is None:
        raise RuntimeError(
            "download-dataset: --output-dir is required to download. Pass -o DIR, or --dry-run to only list the files."
        )

    downloader = Downloader(root=args.output_dir, workers=args.workers)
    for name in args.dataset:
        paths = downloader.download(get_dataset(name), include=args.include)
        logger.info(f"{name}: {len(paths)} files in {downloader.root / name}")


download_dataset = Command(
    name="download-dataset",
    help="Download an open dataset from its original host (Zenodo, CERN Open Data, Hugging Face, ...).\n",
    add_args=_download_dataset_add_args,
    run=_download_dataset_run,
    needs_config=False,
)
