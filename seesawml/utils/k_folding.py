from __future__ import annotations

import argparse
import copy
import functools
import multiprocessing
import os
from dataclasses import dataclass

from omegaconf import DictConfig, OmegaConf, open_dict

from seesawml.commands import RunFn
from seesawml.utils.logging import logger

_PRELOAD = ["__main__", "f9columnar.ml.sources", "seesawml.preprocessing.source_processors"]


@dataclass
class KFolding:
    """One fold of a cross validation: which folds train, which validate, which is held out."""

    current_fold: int
    n_folds: int
    skip_val: bool = False

    def __post_init__(self) -> None:
        self.current_fold = int(self.current_fold)
        self.n_folds = int(self.n_folds)
        self.skip_val = bool(self.skip_val)

        if self.n_folds < 2:
            raise ValueError(f"k_folding.n_folds is {self.n_folds}, it takes 2 or more.")

        if not 0 <= self.current_fold < self.n_folds:
            raise ValueError(f"k_folding.current_fold is {self.current_fold}, the folds are 0 to {self.n_folds - 1}.")

        if not self.skip_val and self.n_folds < 3:
            raise ValueError(f"k_folding.n_folds is {self.n_folds}, too few to train on. Set skip_val: true.")

    @classmethod
    def from_config(cls, dataset_config: DictConfig) -> KFolding | None:
        """The `k_folding` block of `dataset_config`, or `None` when it has none."""
        block = dataset_config.get("k_folding", None)
        if block is None:
            return None

        raw = OmegaConf.to_container(block, resolve=True) if OmegaConf.is_config(block) else block
        if not isinstance(raw, dict):
            raise TypeError(f"k_folding must be a mapping, got {type(raw).__name__}.")

        unknown = sorted(set(map(str, raw)) - {"current_fold", "n_folds", "skip_val"})
        if unknown:
            raise ValueError(f"k_folding has unknown key(s) {unknown}.")

        for key in ("current_fold", "n_folds"):
            if raw.get(key, None) is None:
                raise ValueError(f"k_folding needs {key}.")

        return cls(
            current_fold=raw["current_fold"],
            n_folds=raw["n_folds"],
            skip_val=raw.get("skip_val", False),
        )

    @property
    def test_folds(self) -> list[int]:
        """The held-out fold, the one the model is evaluated on."""
        return [self.current_fold]

    @property
    def val_folds(self) -> list[int]:
        """The fold after the held-out one, or none of them when `skip_val`."""
        if self.skip_val:
            return []

        return [(self.current_fold + 1) % self.n_folds]

    @property
    def train_folds(self) -> list[int]:
        """Every fold that neither validates nor is held out."""
        taken = set(self.test_folds) | set(self.val_folds)

        folds = []
        for fold in range(self.n_folds):
            if fold not in taken:
                folds.append(fold)

        return folds

    def splits(self) -> dict[str, list[int]]:
        """The folds of each stage. `val` is missing when `skip_val`, and no stage holds no fold."""
        stage_folds = {"train": self.train_folds, "val": self.val_folds, "test": self.test_folds}

        splits = {}
        for stage in ("train", "val", "test"):
            if stage_folds[stage]:
                splits[stage] = stage_folds[stage]

        return splits

    def describe(self) -> str:
        """One line naming the fold and the folds of each stage, for the log."""
        parts = []
        for stage, folds in self.splits().items():
            parts.append(f"{stage}={folds}")

        return f"fold {self.current_fold} of {self.n_folds}: " + ", ".join(parts)


class KFoldingManager:
    """Writes a `KFolding` into the config blocks that split the stages.

    A source splits either by event number, through a `StageSplitProcessor` in its chain, or by file,
    through the `fold_{k}` directories of `data.folds_path`, or through the file names when it is a pattern
    with `{fold}` in it. This puts the fold into whichever one the source uses.
    """

    def __init__(self, folding: KFolding) -> None:
        self.folding = folding

    @classmethod
    def from_config(cls, dataset_config: DictConfig) -> KFoldingManager | None:
        """A manager for the `k_folding` block of `dataset_config`, or `None` when it has none."""
        folding = KFolding.from_config(dataset_config)
        if folding is None:
            return None

        return cls(folding)

    @staticmethod
    def is_stage_split_key(yaml_key: str) -> bool:
        """`True` for a `StageSplitProcessor` chain entry, with or without a prefix."""
        return yaml_key == "StageSplitProcessor" or yaml_key.endswith("_StageSplitProcessor")

    def patch_stage_split(self, processors_block: DictConfig | None, where: str) -> int:
        """Point every `StageSplitProcessor` of `processors_block` at the folds, and count them.

        The fold goes into the YAML block rather than the class, so the processor stays a plain
        `branch % divisor` split. `branch` is left as the config set it.
        """
        if processors_block is None:
            return 0

        patched = 0

        for subgraph in processors_block.values():
            chain = subgraph.get("chain", None) if isinstance(subgraph, DictConfig) else None
            if chain is None:
                continue

            for yaml_key in chain:
                if not self.is_stage_split_key(str(yaml_key)):
                    continue

                with open_dict(subgraph):
                    if subgraph.get(yaml_key, None) is None:
                        subgraph[yaml_key] = {}

                    subgraph[yaml_key]["divisor"] = self.folding.n_folds
                    subgraph[yaml_key]["splits"] = self.folding.splits()

                patched += 1

        if patched:
            logger.info(f"{where}: StageSplitProcessor set to {self.folding.describe()}.")

        return patched

    def _expand_folds_path(self, data: DictConfig, source_name: str) -> None:
        """Turn a source's `data.folds_path` into the `stage_paths` of the rotation."""
        folds_path = data.get("folds_path", None)
        if folds_path is None:
            return None

        for key in ("paths", "stage_paths"):
            if data.get(key, None) is not None:
                raise ValueError(f"Source {source_name!r}: data.folds_path replaces data.{key}, drop one.")

        stage_paths: dict[str, list[str]] = {}
        for stage, folds in self.folding.splits().items():
            globs = []
            for fold in folds:
                if "{fold}" in str(folds_path):
                    globs.append(str(folds_path).replace("{fold}", str(fold)))
                else:
                    globs.append(os.path.join(str(folds_path), f"fold_{fold}", "p*.hdf5"))

            stage_paths[stage] = globs

        with open_dict(data):
            data["stage_paths"] = stage_paths
            del data["folds_path"]

        logger.info(f"Source {source_name!r}: reading the folds of {folds_path}.")

        return None

    def apply_to_source(self, source: DictConfig) -> None:
        """Write the fold into one source, and raise when it has nothing to split."""
        source_name = source.get("name", "unknown")
        data = source.get("data", None)

        if data is not None:
            if data.get("stage_split_piles", None) is not None:
                raise ValueError(f"Source {source_name!r}: stage_split_piles holds no folds, use data.folds_path.")

            self._expand_folds_path(data, source_name)

        splits_by_path = data is not None and data.get("stage_paths", None) is not None
        patched = self.patch_stage_split(source.get("processors", None), f"Source {source_name!r}")

        if not splits_by_path and patched == 0:
            raise ValueError(f"Source {source_name!r}: k_folding needs a StageSplitProcessor or data.folds_path.")

        return None

    def apply(self, dataset_config: DictConfig, experiment_config: DictConfig) -> KFolding:
        """Write the fold into every source, and switch validation off when `skip_val`."""
        for source in dataset_config.get("sources", []):
            self.apply_to_source(source)

        if self.folding.skip_val:
            with open_dict(experiment_config):
                experiment_config["limit_val_batches"] = 0

            logger.info("k_folding.skip_val is set, validation is off and its fold trains instead.")

        return self.folding


def parse_folds(raw: str | None, n_folds: int) -> list[int]:
    """The folds named by a `--folds` value, or every fold when it is `None`."""
    if raw is None:
        return list(range(n_folds))

    folds = []
    for part in str(raw).split(","):
        part = part.strip()
        if not part:
            continue

        fold = int(part)
        if not 0 <= fold < n_folds:
            raise ValueError(f"--folds names fold {fold}, the folds are 0 to {n_folds - 1}.")

        if fold not in folds:
            folds.append(fold)

    if not folds:
        raise ValueError("--folds named no fold.")

    return folds


def per_fold(run: RunFn) -> RunFn:
    """Run a command once for each fold when `dataset_config` asks for a rotation."""

    @functools.wraps(run)
    def run_every_fold(cfg: DictConfig, args: argparse.Namespace) -> None:
        multiprocessing.get_context("forkserver").set_forkserver_preload(_PRELOAD)

        dataset_config = cfg.get("dataset_config", None)
        folding = None if dataset_config is None else KFolding.from_config(dataset_config)

        if folding is None:
            run(cfg, args)
            return None

        folds = parse_folds(getattr(args, "folds", None), folding.n_folds)
        logger.info(f"{run.__name__}: running folds {folds} of {folding.n_folds}.")

        for fold in folds:
            fold_cfg = copy.deepcopy(cfg)
            with open_dict(fold_cfg):
                fold_cfg.dataset_config.k_folding.current_fold = fold

            logger.info(f"Fold {fold} of {folding.n_folds}.")
            run(fold_cfg, args)

        return None

    return run_every_fold


def fold_run_name(base_run_name: str, fold: int) -> str:
    """The run name of one fold. It keeps the folds of one rotation apart on disk."""
    return f"{base_run_name}_fold{fold}"


def add_folds_arg(parser: argparse.ArgumentParser) -> None:
    """Wire the `--folds` flag onto a CLI subparser that runs once for each fold."""
    parser.add_argument(
        "--folds",
        default=None,
        type=str,
        help="Comma-separated folds to run instead of all of them, for example '0,3'. Only used with "
        "a `dataset_config.k_folding` block, and useful to repeat one fold that failed.",
    )
