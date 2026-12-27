import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from itertools import batched
from pathlib import Path

from seesawml.utils.logging import logger

# the DID name pattern of the ATLAS rucio policy
_DID_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{1,250}")

_ATLAS_SETUP = Path("/cvmfs/atlas.cern.ch/repo/ATLASLocalRootBase")

# `rucio upload` reads the checksums of all its files before it uploads the first one
_FILES_PER_UPLOAD = 100


def user_scope(dry_run: bool) -> str:
    """Return the scope of `RUCIO_ACCOUNT`. A dry run does not need `rucio`."""
    account = os.environ.get("RUCIO_ACCOUNT")
    if not account:
        raise RuntimeError("RUCIO_ACCOUNT is not set. Run `setupATLAS && lsetup rucio` with a valid grid proxy.")

    if not dry_run and shutil.which("rucio") is None:
        raise RuntimeError("rucio is not on PATH. Run `setupATLAS && lsetup rucio` with a valid grid proxy.")

    return f"user.{account}"


def check_did_name(name: str) -> None:
    """Raise if `name` is not a valid rucio name on ATLAS."""
    if _DID_NAME_PATTERN.fullmatch(name) is None or len(name) > 240:
        raise ValueError(f"{name!r} is not a valid rucio name.")


def rucio_environment() -> dict[str, str] | None:
    """Return the environment for `rucio`, with the gfal2 of the host python if `lsetup rucio` brings its own."""
    if "/emi/" not in os.environ.get("LD_LIBRARY_PATH", ""):
        return None

    site_packages = Path(sysconfig.get_path("platlib", vars={"platbase": sys.base_prefix, "base": sys.base_prefix}))
    if not any(site_packages.glob("gfal2*.so")):
        return None

    env = dict(os.environ)
    for name in ("PYTHONPATH", "LD_LIBRARY_PATH"):
        kept: list[str] = []
        for entry in env.get(name, "").split(":"):
            if "/emi/" not in entry and "/xrootd/" not in entry:
                kept.append(entry)

        env[name] = ":".join(kept)

    env.pop("GFAL_PLUGIN_DIR", None)
    env.pop("GFAL_CONFIG_DIR", None)
    env["RUCIO_PYTHONBIN"] = f"{sys.base_prefix}/bin/python{sys.version_info.major}.{sys.version_info.minor}"

    return env


def run_rucio(*args: str) -> str:
    """Run a `rucio` command and return what it prints."""
    command = ["rucio", *args]
    if shutil.which("rucio") is None:
        # in a shell of its own, because `lsetup` changes the paths of everything that runs after it
        setup = f'export ATLAS_LOCAL_ROOT_BASE="{_ATLAS_SETUP}"; source "{_ATLAS_SETUP}/user/atlasLocalSetup.sh" -q'
        command = ["bash", "-c", f'{setup}; lsetup -q rucio; rucio "$@"', *command]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=300,
        env=rucio_environment(),
    )
    if result.returncode != 0:
        raise RuntimeError(f"`rucio {' '.join(args)}` exited {result.returncode}:\n{result.stderr}")

    return result.stdout


def did_names(output: str, scope: str) -> list[str]:
    """Return the names of the `<scope>:<name>` DIDs that start the lines of a `--short` listing."""
    names: list[str] = []
    for line in output.splitlines():
        if line.startswith(f"{scope}:"):
            names.append(line.strip().removeprefix(f"{scope}:"))

    return names


def did_is_open(did: str) -> bool:
    """Return whether a dataset is open, from the `open:` line of `rucio stat`."""
    match = re.search(r"^open:\s+(True|False)\s*$", run_rucio("stat", did), re.MULTILINE)
    if match is None:
        raise RuntimeError(f"`rucio stat {did}` prints no open: line.")

    return match.group(1) == "True"


def upload_files(scope: str, did: str, rse: str, files: dict[str, Path]) -> None:
    """Upload files into a dataset under their DID names."""
    with tempfile.TemporaryDirectory() as staging:
        # rucio names a file after its path, `--name` takes only one file
        links: list[str] = []
        for name, path in files.items():
            link = Path(staging) / name
            link.symlink_to(path.resolve())
            links.append(str(link))

        command = ["rucio", "upload", "--rse", rse, "--scope", scope, "--register-after-upload", did, *links]
        result = subprocess.run(
            command,
            check=False,
            env=rucio_environment(),
        )

    if result.returncode != 0:
        raise RuntimeError(f"`rucio upload` exited {result.returncode} for {did}. Run the command again to continue.")


def total_size(files: dict[str, Path]) -> int:
    """Return the size of the files in bytes."""
    size = 0
    for path in files.values():
        size += path.stat().st_size

    return size


def fill_dataset(scope: str, name: str, files: dict[str, Path], rse: str, exists: bool) -> None:
    """Upload the files that a dataset does not hold yet and close it."""
    did = f"{scope}:{name}"

    # `rucio upload` fails on a file it already holds, and leaves a file it cannot attach to a closed dataset
    # without a rule, so check what the dataset holds first
    is_open = True
    present: set[str] = set()
    if exists:
        is_open = did_is_open(did)
        present = set(did_names(run_rucio("list-content", "--short", did), scope))

    missing: dict[str, Path] = {}
    for file_name, path in files.items():
        if file_name not in present:
            missing[file_name] = path

    if missing and not is_open:
        raise RuntimeError(f"{did} is closed without {len(missing)} of its files. Use a new --revision.")

    if missing:
        logger.info(f"Uploading {len(missing)} of {len(files)} files to {did}.")
    else:
        logger.info(f"{did} holds all its files.")

    uploaded = 0
    for batch in batched(missing.items(), _FILES_PER_UPLOAD):
        upload_files(scope, did, rse, dict(batch))
        uploaded += len(batch)
        logger.info(f"Uploaded {uploaded} of {len(missing)} files.")

    if is_open:
        run_rucio("close", did)
