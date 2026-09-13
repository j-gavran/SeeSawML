import argparse
import json
import subprocess
from pathlib import Path

import atlasopenmagic as atom
from omegaconf import DictConfig

from seesawml.commands import Command
from seesawml.utils.logging import logger


def download_atlas_open_data(download_dir: Path, release: str, skim: str) -> None:
    atom.set_release(release)

    for dataset in atom.available_datasets():
        logger.info(f"Downloading dataset {dataset}")

        # save the dataset metadata
        with (download_dir / f"{dataset}.metadata.json").open("w") as f:
            json.dump(atom.get_metadata(dataset), f, indent=4)

        # download the files for the dataset
        for file in atom.get_urls(dataset, skim=skim, protocol="root"):
            logger.info(file)
            subprocess.run(["xrdcp", file, download_dir], check=True)


def _download_atlas_open_data_add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-d",
        "--download-dir",
        type=Path,
        required=True,
        help="Directory to download the files to.",
    )
    parser.add_argument(
        "-r",
        "--release",
        type=str,
        default="2025e-13tev-beta",
        help="ATLAS Open Data release to download.",
    )
    parser.add_argument(
        "-s",
        "--skim",
        type=str,
        default="1LMET30",
        help="Skim of the release to download.",
    )


def _download_atlas_open_data_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    download_dir: Path = args.download_dir
    if not download_dir.exists():
        logger.info(f"Creating download directory {download_dir}")
        download_dir.mkdir(parents=True)

    download_atlas_open_data(download_dir=download_dir, release=args.release, skim=args.skim)


download_atlas_open_data_cmd = Command(
    name="download-atlas-open-data",
    help="Download ATLAS Open Data ROOT files for a given release/skim.\n",
    add_args=_download_atlas_open_data_add_args,
    run=_download_atlas_open_data_run,
    needs_config=False,
)
