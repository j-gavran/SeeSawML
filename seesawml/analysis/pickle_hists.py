import argparse
import os
import shutil
from typing import Any

import uproot
from f9columnar.utils.helpers import load_pickle
from hist import Hist
from omegaconf import DictConfig

from seesawml.analysis.plot import checkpoint_hparams, plot_run_name, plot_settings
from seesawml.commands import Command
from seesawml.utils.logging import logger


def unpickle_entries(store: dict[str, Any], sample_datasets: dict[str, list[str]] | None) -> dict[str, list[str]]:
    """Return the file of each entry and the groups of `store` that it sums, `{entry: [group, ...]}`.

    An entry of `sample_datasets` sums its groups, and a group that no entry lists is an entry of its own.
    """
    entries: dict[str, list[str]] = {}
    listed = set()
    missing = []
    for entry, groups in (sample_datasets or {}).items():
        entries[str(entry)] = []
        for group in groups:
            listed.add(str(group))
            if group in store:
                entries[str(entry)].append(str(group))
            else:
                missing.append(str(group))

    # a misspelled group would shrink its entry without a trace
    if missing:
        logger.warning(f"sample_datasets lists {missing}, which have no histograms: no events, or a wrong name.")

    for group in store:
        if group in listed:
            continue

        if group in entries:
            raise ValueError(
                f"The group {group!r} is not in its sample_datasets entry, but an entry has its name. Rename the entry "
                "or list the group in it."
            )

        entries[group] = [group]

    return entries


def entry_histograms(store: dict[str, Any], groups: list[str], region: str, template_group: str) -> dict[str, Hist]:
    """Return the sum of the nominal histograms of `groups` in `region`, `{observable: Hist}`.

    An entry with none of its groups, for example the tau fakes of an input without taus, gets empty histograms with
    the binning of `template_group`, so that TRExFitter finds a file in every region.
    """
    out = {}
    for name, template in store[template_group][region]["nominal"].items():
        total = template.copy().reset()
        for group in groups:
            total = total + store[group][region]["nominal"][name]

        out[name] = total

    return out


def write_root_files(store_path: str, out_dir: str, sample_datasets: dict[str, list[str]] | None) -> list[str]:
    """Write the histograms of a `hists.p` as `<out_dir>/<region>/<entry>.Nominal.root` and return the paths."""
    store = load_pickle(store_path)
    if not store:
        raise ValueError(f"{store_path} holds no groups, there is nothing to write.")

    entries = unpickle_entries(store, sample_datasets)
    template_group = list(store)[0]

    # the files of an entry that this run no longer writes must not stay for TRExFitter to read
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)

    paths = []
    for region in store[template_group]:
        region_dir = os.path.join(out_dir, region)
        os.makedirs(region_dir, exist_ok=True)

        for entry, groups in entries.items():
            path = os.path.join(region_dir, f"{entry}.Nominal.root")
            with uproot.recreate(path) as root_file:
                for name, h in entry_histograms(store, groups, region, template_group).items():
                    root_file[name] = h

            paths.append(path)

    return paths


def run_plot_unpickle(cfg: DictConfig, args: argparse.Namespace) -> None:
    settings = plot_settings(cfg)

    # the run name of `seesawml plot`, so that both commands default to the same directory
    hparams = None
    if settings.checkpoints is not None:
        hparams = checkpoint_hparams(settings.checkpoints[0])

    run_name = plot_run_name(args.run_name, settings, hparams)
    run_dir = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "plots", run_name)
    output_dir = args.output_dir if args.output_dir is not None else os.path.join(run_dir, "root")

    names = list(settings.inputs)
    if settings.combine:
        names.append("combined")

    for stage in settings.stages:
        stage_name = stage or "all"
        for name in names:
            store_path = os.path.join(run_dir, stage_name, name, "hists.p")
            if not os.path.exists(store_path):
                raise FileNotFoundError(
                    f"{store_path} is missing. Give --run-name of the plot run, or run `seesawml plot --run-name "
                    f"{run_name}` first."
                )

            out_dir = os.path.join(output_dir, stage_name, name)
            paths = write_root_files(store_path, out_dir, settings.sample_datasets)
            logger.info(f"Wrote {len(paths)} ROOT files of {name!r} to {out_dir}.")


def _plot_unpickle_add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="The plot run to convert, <ANALYSIS_ML_RESULTS_DIR>/plots/<RUN_NAME>/. Default: the training run of the "
        "checkpoints, without checkpoints give the --run-name of the plot.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="The directory of the ROOT files. Default: <ANALYSIS_ML_RESULTS_DIR>/plots/<RUN_NAME>/root.",
    )


plot_unpickle = Command(
    name="plot-unpickle",
    help="Write the histograms of a `seesawml plot` run as ROOT files that TRExFitter reads.",
    add_args=_plot_unpickle_add_args,
    run=run_plot_unpickle,
)
