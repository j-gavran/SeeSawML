import hashlib
import io
import json
import multiprocessing
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf
from rich import box
from rich.console import Console
from rich.table import Table

from seesawml.utils.logging import logger

# custom OmegaConf resolvers available in every config
if not OmegaConf.has_resolver("len"):
    # `${len:<list>}` -> list length
    OmegaConf.register_resolver("len", lambda items: len(items))

if not OmegaConf.has_resolver("exclude"):
    # `${exclude:<list>,<drop>}` -> list without the dropped items (e.g. background = classes minus the signal)
    OmegaConf.register_resolver("exclude", lambda items, drop: [x for x in items if x not in drop])

if not OmegaConf.has_resolver("floordiv"):
    # `${floordiv:<a>,<b>}` -> a // b (e.g. half the backbone width for the pairwise embedder)
    OmegaConf.register_resolver("floordiv", lambda a, b: int(a) // int(b))


def _hashed_feature_scaling(feature_scaling: Any) -> Any:
    """`feature_scaling` without `save_path`."""
    if not isinstance(feature_scaling, Mapping):
        return feature_scaling

    kept = dict(feature_scaling)
    kept.pop("save_path", None)

    return kept


def get_hash_key(
    dataset_conf: DictConfig | Mapping[str, Any],
    to_hash: bool = False,
    extra_str: str = "",
) -> str:
    if isinstance(dataset_conf, DictConfig):
        container = OmegaConf.to_container(dataset_conf, resolve=True)
    else:
        container = OmegaConf.to_container(OmegaConf.create(dict(dataset_conf)), resolve=True)

    if not isinstance(container, dict):
        raise TypeError(f"dataset_conf must resolve to a mapping, got {type(container).__name__}.")

    dataset_dct = container

    # deliberately no file paths, no ANALYSIS_ML_DATA_DIR and no scaler save_path
    hash_dct: dict[str, Any] = {
        "name": dataset_dct.get("name", ""),
        "extra_str": extra_str,
    }

    k_folding = dataset_dct.get("k_folding", None)
    if k_folding is not None:
        hash_dct["k_folding"] = k_folding

    sources = dataset_dct.get("sources", None)
    if sources is not None:
        sources_name_dct: dict[str, Any] = {}
        for src in sources:
            src_name = src["name"]

            if src_name in sources_name_dct:
                raise ValueError(f"Duplicate source name {src_name!r} found in dataset config!")

            sources_name_dct[src_name] = src

        source_payload: dict[str, Any] = {}
        for src_name, src in sources_name_dct.items():
            data = src.get("data") or {}
            source_payload[src_name] = {
                "key": data.get("key", ""),
                "partitioned": src.get("partitioned"),
                "processors": src.get("processors"),
                "feature_scaling": _hashed_feature_scaling(src.get("feature_scaling")),
            }

        hash_dct["sources"] = source_payload

    # hash a single JSON
    hash_key = json.dumps(hash_dct, sort_keys=True, default=str)

    if to_hash:
        return hashlib.md5(hash_key.encode(), usedforsecurity=False).hexdigest()

    return hash_key


def get_commit_hash() -> str | None:
    """Return the SeeSawML git commit hash (HEAD), or `None` if it can't be resolved."""
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    try:
        out = subprocess.run(
            ["git", "-C", repo_dir, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as e:
        logger.warning(f"Could not resolve SeeSawML git commit hash ({e}).")
        return None

    return out.stdout.strip() or None


def load_config(config_dir: str | Path, config_name: str, overrides: list[str] | None = None) -> DictConfig:
    """Compose a Hydra config tree from disk.

    Parameters
    ----------
    config_dir : str or pathlib.Path
        Directory containing the entry-point YAML. Resolved to an absolute
        path before being handed to Hydra.
    config_name : str
        File stem of the entry-point YAML, without the `.yaml` extension.
    overrides : list of str, optional
        Hydra-style `key=value` overrides applied after composition
        (e.g. `["model_config.training.max_epochs=10"]`). Defaults to
        `None`, treated as an empty list.

    Returns
    -------
    omegaconf.DictConfig
        The fully-resolved Hydra config tree.

    """
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()

    config_dir_abs = str(Path(config_dir).resolve())

    with initialize_config_dir(config_dir=config_dir_abs):
        cfg = compose(config_name=config_name, overrides=overrides or [])

    return cfg


def write_resolved_config(cfg: DictConfig, file_path: str | Path) -> Path:
    """Write the fully-resolved Hydra `cfg` to `file_path` as YAML, returning the path."""
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(OmegaConf.to_yaml(cfg, resolve=True))
    return file_path


def verify_num_workers(num_workers: int, stage_split_piles: dict[str, int | list[int]]) -> None:
    if num_workers == -1:
        num_workers = multiprocessing.cpu_count()

    for key, values in stage_split_piles.items():
        if isinstance(values, list):
            value = len(values)
        else:
            value = values

        if num_workers > value and value != 0:
            raise ValueError(
                f"Number of workers {num_workers} cannot be greater than the number of {key} samples {value}!"
            )


def _copy_with_retry(src: str, dst: str, retries: int = 3, delay: float = 5.0) -> None:
    for attempt in range(retries):
        try:
            if os.path.isdir(src):
                shutil.copytree(src, dst, dirs_exist_ok=True, copy_function=shutil.copy2)
            else:
                shutil.copy2(src, dst)

            return None

        except OSError as e:
            if attempt < retries - 1:
                logger.warning(f"Copy failed ({e}), retrying in {delay}s... (attempt {attempt + 1}/{retries})")
                time.sleep(delay)
            else:
                raise RuntimeError(f"Failed to copy {src} to {dst} after {retries} attempts: {e}") from e


class TmpStager:
    def __init__(
        self,
        input_dir: str | None = None,
        output_dir: str | None = None,
        tag: str | None = None,
    ) -> None:
        """Manages staging files to/from a local /tmp directory.

        When `ANALYSIS_ML_USE_TMP=1` is set, input files are staged to /tmp
        and output is written to /tmp then copied back on [`finalize`][].
        Otherwise the original directories are used as-is.

        Parameters
        ----------
        input_dir : str, optional
            Directory to read input files from. If None, no input staging
            is performed (e.g. when only output staging is needed).
        output_dir : str, optional
            Directory to write output files to. If None, no output staging
            is performed (e.g. during training).
        tag : str, optional
            Deterministic suffix for tmp directory names. If None, random names
            are generated.
        """
        self.use_tmp = os.environ.get("ANALYSIS_ML_USE_TMP", "0") == "1"

        self.tag = tag
        self._final_output_dir: str | None = output_dir
        self.output_dir: str | None = None
        self.input_dir: str | None = None

        if self.use_tmp:
            if input_dir is not None:
                self.input_dir = self._stage_input(input_dir)
            if output_dir is not None:
                self.output_dir = self._make_tmp_output_dir()
                logger.info(
                    f"Writing output to tmp dir: {self.output_dir}, will copy to {self._final_output_dir} on finalize."
                )
        else:
            self.input_dir = input_dir
            self.output_dir = output_dir

    @staticmethod
    def make_tag(s: str, length: int = 12) -> str:
        """Create a short, deterministic tag from a string using a hash."""
        return hashlib.sha256(s.encode()).hexdigest()[:length]

    def _make_dir(self, prefix: str) -> str:
        if self.tag is not None:
            d = os.path.join(tempfile.gettempdir(), f"{prefix}{self.tag}")
            os.makedirs(d, exist_ok=True)
            return d

        return tempfile.mkdtemp(prefix=prefix)

    def _stage_input(self, source_dir: str) -> str:
        tmp_dir = self._make_dir("seesawml_staging_")
        files = os.listdir(source_dir)

        if not files:
            raise RuntimeError(f"No files found in {source_dir}!")

        existing = set(os.listdir(tmp_dir))
        to_copy = [f for f in files if f not in existing]

        if not to_copy:
            logger.info(f"All {len(files)} files already staged in {tmp_dir}, skipping.")
            return tmp_dir

        logger.info(f"Staging {len(to_copy)} files from {source_dir} to {tmp_dir} ({len(existing)} already staged)...")

        from f9columnar.utils.loggers import get_progress  # deferred: keeps the CLI import free of f9columnar

        with get_progress() as progress:
            task = progress.add_task("Staging", total=len(to_copy))
            for f in to_copy:
                src = os.path.join(source_dir, f)
                dst = os.path.join(tmp_dir, f)

                _copy_with_retry(src, dst)

                progress.update(task, advance=1)

        logger.info(f"Staging complete. {len(to_copy)} files copied to {tmp_dir}.")

        return tmp_dir

    def _make_tmp_output_dir(self) -> str:
        if self.tag is not None:
            tmp_dir = os.path.join(tempfile.gettempdir(), f"seesawml_output_{self.tag}")
            if os.path.isdir(tmp_dir):
                logger.info(f"Found existing tmp output dir: {tmp_dir}.")
                return tmp_dir

        tmp_dir = self._make_dir("seesawml_output_")

        logger.info(f"Created tmp output dir: {tmp_dir}")
        return tmp_dir

    def finalize(self, remove_output: bool = False) -> None:
        """Copy results from the tmp output directory back to the final destination."""
        if not self.use_tmp or self._final_output_dir is None or self.output_dir is None:
            return None

        os.makedirs(self._final_output_dir, exist_ok=True)
        files = os.listdir(self.output_dir)

        logger.info(f"Copying {len(files)} files from {self.output_dir} to {self._final_output_dir}...")

        from f9columnar.utils.loggers import get_progress  # deferred: keeps the CLI import free of f9columnar

        with get_progress() as progress:
            task = progress.add_task("Copying", total=len(files))
            for f in files:
                src = os.path.join(self.output_dir, f)
                dst = os.path.join(self._final_output_dir, f)

                _copy_with_retry(src, dst)

                progress.update(task, advance=1)

        logger.info(f"Copy complete. {len(files)} files copied to {self._final_output_dir}.")

        if remove_output and self.use_tmp:
            logger.info("Removing tmp output dir...")
            shutil.rmtree(self.output_dir)


def _get_stager(d: str, stagers: dict[str, "TmpStager"]) -> "TmpStager":
    key = os.path.abspath(d)
    if key not in stagers:
        stagers[key] = TmpStager(input_dir=d, tag=TmpStager.make_tag(d))
    return stagers[key]


def _stager_input(stager: "TmpStager") -> str:
    if stager.input_dir is None:
        raise RuntimeError("TmpStager.input_dir is None; cannot resolve source paths through it.")
    return stager.input_dir


def _stage_path_list(
    paths: Any,
    fallback_dir: str | None,
    stagers: dict[str, "TmpStager"],
) -> list[str]:
    """The staged form of one list of source paths."""
    resolved: list[str] = []

    for p in paths:
        if os.path.isabs(p):
            src_dir = os.path.dirname(p)
            basename = os.path.basename(p)
            staged = os.path.join(_stager_input(_get_stager(src_dir, stagers)), basename)
        else:
            if fallback_dir is None:
                raise RuntimeError(
                    f"Relative source path {p!r} requires a fallback directory, but none was provided "
                    "(set ANALYSIS_ML_NTUPLES_DIR or ANALYSIS_ML_DATA_DIR depending on the command)."
                )
            staged = os.path.join(_stager_input(_get_stager(fallback_dir, stagers)), p)

        resolved.append(staged)

    return resolved


def stage_source_paths(
    sources: Any,
    fallback_dir: str | None = None,
) -> dict[str, "TmpStager"]:
    """Rewrite each source's `data.paths` or `data.stage_paths` in-place so that, when
    `ANALYSIS_ML_USE_TMP=1`, the paths point at the staged /tmp copies.

    Parameters
    ----------
    sources : Any
        Iterable of source DictConfig entries (each exposing `data.paths` or
        `data.stage_paths`).
    fallback_dir : str, optional
        Base directory used to resolve relative paths. Required only when at
        least one source path is relative.

    Returns
    -------
    dict[str, TmpStager]
        The stagers keyed by absolute source directory, for reuse by callers
        that want to share staging across multiple invocations.
    """
    stagers: dict[str, TmpStager] = {}

    for source in sources:
        data = source.get("data", None)
        if data is None:
            continue

        paths = data.get("paths", None)
        if paths is not None:
            source.data.paths = _stage_path_list(paths, fallback_dir, stagers)

        stage_paths = data.get("stage_paths", None)
        if stage_paths is None:
            continue

        for stage in list(stage_paths):
            source.data.stage_paths[stage] = _stage_path_list(stage_paths[stage], fallback_dir, stagers)

    return stagers


def log_device_info() -> None:
    """Log PyTorch and (if available) GPU information at training startup as a Rich table."""
    import torch

    try:
        if not torch.cuda.is_available():
            logger.info(f"PyTorch {torch.__version__}: CUDA not available, training will run on CPU.")
            return None

        device_count = torch.cuda.device_count()

        table = Table(
            title=f"Device info ({device_count} GPU{'s' if device_count > 1 else ''} available):",
            box=box.SIMPLE_HEAVY,
            header_style="bold cyan",
            title_style="bold",
        )
        table.add_column("GPU", style="bold", justify="right")
        table.add_column("Name", style="green")
        table.add_column("Compute", justify="center")
        table.add_column("Memory", justify="right")
        table.add_column("SMs", justify="right")

        for i in range(device_count):
            props = torch.cuda.get_device_properties(i)
            table.add_row(
                str(i),
                props.name,
                f"{props.major}.{props.minor}",
                f"{props.total_memory / 1024**3:.1f} GB",
                str(props.multi_processor_count),
            )

        cudnn_raw = torch.backends.cudnn.version()
        if cudnn_raw is not None:
            cudnn = f"{cudnn_raw // 10000}.{cudnn_raw % 10000 // 100}.{cudnn_raw % 100}"
        else:
            cudnn = "n/a"

        bf16 = "on" if torch.cuda.is_bf16_supported() else "off"

        buffer = io.StringIO()
        console = Console(file=buffer, width=120, no_color=True)
        console.print(table)

        versions = f"\nPyTorch: {torch.__version__} | CUDA: {torch.version.cuda} | cuDNN: {cudnn} | bf16: {bf16}"

        logger.info(f"{buffer.getvalue().strip()}\n{versions}")
    except RuntimeError as e:
        logger.warning(f"Could not query GPU/device info: {e}")
