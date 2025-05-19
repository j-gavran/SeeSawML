import glob
import logging
import os
from typing import Any

import awkward as ak
import hydra
from f9columnar.dataset_builder import RootPhysicsDataset
from f9columnar.hdf5_writer import NtupleHdf5PileWriter
from f9columnar.processors import (
    CheckpointPostprocessor,
    CheckpointProcessor,
    PostprocessorsGraph,
    Processor,
    ProcessorsGraph,
)
from f9columnar.processors_collection import ProcessorsCollection
from f9columnar.run import ColumnarEventLoop
from f9columnar.utils.helpers import dump_json, load_json, open_root_file
from omegaconf import DictConfig

from seesaw.dataset_utils.split_piles import run_split_dataset_piles
from seesaw.utils.loggers import setup_logger


class BranchesProcessor(Processor):
    def __init__(self, analysis_dir: str, contents_config: DictConfig, signal_process: str) -> None:
        super().__init__(name="branchesProcessor")
        self.analysis_dir = analysis_dir
        self.signal_process = signal_process

        self.branch_name = self._get_hdf_inputs(contents_config)

    def _get_hdf_inputs(self, contents_config) -> list[str]:
        branches = list(contents_config["output"]) + list(contents_config.get("extra_input", []))

        self._validate_input_branches(branches)

        return branches

    def _validate_input_branches(self, branches: list[str]) -> None:
        branches_file_name = f"{self.analysis_dir}/{self.signal_process}_branches.json"

        test_branches = load_json(branches_file_name)["branches"]

        for branch in branches:
            if branch not in test_branches:
                raise ValueError(f"Branch {branch} not found in {branches_file_name}!")

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        return {"arrays": arrays}


class WeightsProcessor(Processor):
    def __init__(self) -> None:
        super().__init__(name="weightsProcessor")

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        arrays["weights"] = arrays["eventWeight"]

        arrays = ak.without_field(arrays, "eventWeight")

        return {"arrays": arrays}


class SignalMassProcessor(Processor):
    def __init__(self, ml_mass_branches: list[str] | None) -> None:
        super().__init__(name="signalMassProcessor")
        self.ml_mass_branches = ml_mass_branches

    def _get_ml_mass(self, arrays: ak.Array) -> float:
        if self.ml_mass_branches is not None:
            for i, ml_mass_branch in enumerate(self.ml_mass_branches):
                if i == 0:
                    ml_mass = arrays[ml_mass_branch][0]
                else:
                    ml_mass += arrays[ml_mass_branch][0]

            return ml_mass

        return 0.0

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        if self.reports["name"] == "signal":
            arrays["sig_type"] = self._get_ml_mass(arrays)
        else:
            arrays["sig_type"] = 0.0

        return {"arrays": arrays}


def _build_datasets_list(files: list[str], max_files: int | None, is_signal: bool) -> list[RootPhysicsDataset]:
    name = "signal" if is_signal else "bkg"

    if max_files is None:
        return [RootPhysicsDataset(name, files, is_data=False)]

    if max_files > len(files):
        raise ValueError("max_files should be less than the number of files!")

    n = len(files) // max_files
    if len(files) % max_files != 0:
        n += 1

    datasets = []
    for i in range(n):
        datasets.append(RootPhysicsDataset(f"{name}_{i}", files[i * max_files : (i + 1) * max_files], is_data=False))

    return datasets


def build_datasets(
    input_dir: str, max_files: int | None, signal_process: str
) -> tuple[list[RootPhysicsDataset], list[RootPhysicsDataset]]:

    files = glob.glob(f"{input_dir}/**/*.root", recursive=True)

    if len(files) == 0:
        raise RuntimeError(f"No files found in {input_dir}!")

    logging.info(f"Recursively found {len(files)} root files in {input_dir}.")

    signal_files, bkg_files = [], []
    for f in files:
        if signal_process in f:
            signal_files.append(f)
        else:
            bkg_files.append(f)

    signal_datasets = _build_datasets_list(signal_files, max_files, is_signal=True)
    bkg_datasets = _build_datasets_list(bkg_files, max_files, is_signal=False)

    return signal_datasets, bkg_datasets


def build_hdf_writer_analysis(
    analysis_dir: str,
    contents_config: DictConfig,
    output_file: str,
    n_piles: int,
    pile_assignment: str,
    chunk_shape: int,
    signal_process: str,
    ml_mass_branches: list[str] | None = None,
) -> tuple[ProcessorsCollection, ProcessorsGraph, PostprocessorsGraph]:

    if ml_mass_branches is None:
        logging.warning("No MLMass branches found!")
    else:
        logging.info(f"MLMass branches: {ml_mass_branches}")

    analysis_collection = ProcessorsCollection("analysisCollection")

    analysis_collection += BranchesProcessor(analysis_dir, contents_config, signal_process)
    analysis_collection += WeightsProcessor()
    analysis_collection += SignalMassProcessor(ml_mass_branches)

    analysis_graph = ProcessorsGraph()
    analysis_graph.add(
        CheckpointProcessor("input"),
        *analysis_collection.as_list(),
        CheckpointProcessor("output", save_arrays=True),
    )
    analysis_graph.chain()

    analysis_graph.draw(os.path.join(os.environ["ANALYSIS_ML_LOGS_DIR"], "hdf_signal_analysis_graph.pdf"))

    hdf5_writer = NtupleHdf5PileWriter(
        file_path=output_file,
        n_piles=n_piles,
        chunk_shape=chunk_shape,
        mc_column_names=list(contents_config["output"]) + list(contents_config.get("extra", [])),
        pile_assignment=pile_assignment,
        save_node="output",
        dataset_names_map={"mc": "bkg", "data": "sig"},
    )

    postprocessors_graph = PostprocessorsGraph()
    postprocessors_graph.add(
        CheckpointPostprocessor("input"),
        hdf5_writer,
    )
    postprocessors_graph.chain()

    postprocessors_graph.draw(os.path.join(os.environ["ANALYSIS_ML_LOGS_DIR"], "hdf_signal_post_analysis_graph.pdf"))

    return analysis_collection, analysis_graph, postprocessors_graph


def dump_branches(root_file: str, analysis_dir: str, key: str, signal_process: str) -> list[str]:
    f_data = open_root_file(root_file, to_arrays=False, key=key)
    branches = f_data.keys()

    file_name = os.path.join(analysis_dir, f"{signal_process}_branches")

    dump_json({"branches": branches}, f"{file_name}.json")

    return branches


def convert_to_hdf5(
    analysis_dir: str,
    ntuples_dir: str,
    signal_process: str,
    contents_config: DictConfig,
    dataloader_config: dict[str, Any],
    max_files: int | None,
    n_piles: int,
    pile_assignment: str,
    chunk_shape: int,
    output_file: str,
) -> None:

    signal_datasets, bkg_datasets = build_datasets(ntuples_dir, max_files, signal_process)

    branches = dump_branches(
        bkg_datasets[0].root_files[0],
        analysis_dir,
        key=dataloader_config["key"],
        signal_process=signal_process,
    )

    ml_mass_branches = []
    for branch in branches:
        if "mlmass" in branch.lower():
            ml_mass_branches.append(branch)

    analysis_collection, analysis_graph, postprocessors_graph = build_hdf_writer_analysis(
        analysis_dir,
        contents_config,
        output_file,
        n_piles,
        pile_assignment,
        chunk_shape,
        signal_process,
        ml_mass_branches=ml_mass_branches if len(ml_mass_branches) != 0 else None,
    )

    branch_filter = analysis_collection.branch_name_filter
    dataloader_config["filter_name"] = branch_filter

    logging.info("[green]Setting up data dataloaders...[/green]")
    for signal_dataset in signal_datasets:
        signal_dataset.setup_dataloader(**dataloader_config)
        signal_dataset.init_dataloader(processors=analysis_graph)

    logging.info("[green]Setting up mc dataloaders...[/green]")
    for bkg_dataset in bkg_datasets:
        bkg_dataset.setup_dataloader(**dataloader_config)
        bkg_dataset.init_dataloader(processors=analysis_graph)

    exepected_events = chunk_shape * n_piles
    sig_events, bkg_events = signal_dataset.num_entries, bkg_dataset.num_entries

    if exepected_events > bkg_events:
        logging.critical("Decrease chunk shape or number of piles to avoid empty piles.")
        raise ValueError(f"HDF5 expected events ({exepected_events}) > background events ({bkg_events}).")

    if exepected_events > sig_events:
        logging.critical("Decrease chunk shape or number of piles to avoid empty piles.")
        raise ValueError(f"HDF5 expected events ({exepected_events}) > signal events ({sig_events}).")

    event_loop = ColumnarEventLoop(
        mc_datasets=bkg_datasets,
        data_datasets=signal_datasets,  # actually mc that is signal
        postprocessors_graph=postprocessors_graph,
        fit_postprocessors=True,
        cut_flow=False,
    )
    event_loop.run()


@hydra.main(
    config_path=os.path.join(os.environ["ANALYSIS_ML_CONFIG_DIR"], "signal"),
    config_name="convert_config",
    version_base=None,
)
def main(config: DictConfig) -> None:
    setup_logger(min_level=config.min_logging_level)

    cfg = config.convert_config
    ml_data_dir = os.environ["ANALYSIS_ML_DATA_DIR"]

    dataloader_config = {
        "step_size": cfg.step_size,
        "key": cfg.key,
        "num_workers": cfg.num_workers,
        "dataloader_kwargs": {"multiprocessing_context": cfg.multiprocessing_context},
    }

    signal_process = config.hdf5_config.signal_process
    logging.info(f"Signal process: {signal_process}")

    ntuples_dir = cfg.ntuples_dir
    if ntuples_dir is None:
        ntuples_dir = os.environ["ANALYSIS_ML_NTUPLES_DIR"]
        logging.info(f"Using default ntuples dir: {ntuples_dir}.")

    output_dir = cfg.output_dir
    if output_dir is None:
        output_dir = ml_data_dir
        logging.info(f"Using default output dir: {output_dir}. Make sure to have write access.")

    if "/eos/" in ntuples_dir:
        ntuples_dir = ml_data_dir
        logging.info(f"Detected eos, changed ntuples dir: {ntuples_dir}.")

    output_file = os.path.join(output_dir, cfg.output_file)

    convert_to_hdf5(
        analysis_dir=ml_data_dir,
        ntuples_dir=ntuples_dir,
        signal_process=signal_process,
        contents_config=config.hdf5_config,
        dataloader_config=dataloader_config,
        max_files=cfg.max_files,
        n_piles=cfg.n_piles,
        pile_assignment=cfg.get("pile_assignment", "random"),
        chunk_shape=cfg.chunk_shape,
        output_file=os.path.join(output_dir, cfg.output_file),
    )

    split_piles = cfg.get("split_piles", False)

    if split_piles:
        logging.info("Splitting dataset into separate files.")
        run_split_dataset_piles(output_file, output_dir, workers=cfg.num_workers)

        logging.info("Splitting done, removing the original file.")
        os.remove(output_file)


if __name__ == "__main__":
    main()
