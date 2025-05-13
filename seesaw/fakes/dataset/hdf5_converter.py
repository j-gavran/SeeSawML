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

from seesaw.utils.loggers import setup_logger


class BranchesProcessor(Processor):
    def __init__(self, analysis_dir: str, contents_config: DictConfig, is_legacy: bool = False) -> None:
        super().__init__(name="branchesProcessor")
        self.analysis_dir = analysis_dir
        self.is_legacy = is_legacy

        self.particle_type = contents_config.particle_type

        input_data_branches, input_mc_branches = self._get_hdf_inputs(contents_config)

        self.branch_name = list(set(input_data_branches + input_mc_branches))

    def _get_hdf_inputs(self, contents_config) -> tuple[list[str], list[str]]:
        input_data_branches = contents_config["data"]
        input_mc_branches = contents_config["mc"]

        self._validate_input_branches(input_data_branches, input_mc_branches)

        return input_data_branches, input_mc_branches

    def _validate_input_branches(self, input_data_branches: list[str], input_mc_branches: list[str]) -> None:
        data_file_name = f"{self.analysis_dir}/data_branches"
        mc_file_name = f"{self.analysis_dir}/mc_branches"

        if self.is_legacy:
            data_file_name += "_legacy"
            mc_file_name += "_legacy"

        data_branches = load_json(f"{data_file_name}.json")["branches"]
        mc_branches = load_json(f"{mc_file_name}.json")["branches"]

        if not set(input_data_branches).issubset(set(data_branches)):
            raise ValueError("Mismatch in data branches!")

        if not set(input_mc_branches).issubset(mc_branches):
            raise ValueError("Mismatch in mc branches!")

        if self.particle_type == "el":
            if not len([b for b in input_data_branches if "mu_" in b]) == 0:
                raise ValueError("Invalid config!")

            if not len([b for b in input_mc_branches if "mu_" in b]) == 0:
                raise ValueError("Invalid config!")

        if self.particle_type == "mu":
            if not len([b for b in input_data_branches if "el_" in b]) == 0:
                raise ValueError("Invalid config!")

            if not len([b for b in input_mc_branches if "el_" in b]) == 0:
                raise ValueError("Invalid config!")

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        return {"arrays": arrays}


class WeightProcessor(Processor):
    def __init__(self, is_legacy: bool = False) -> None:
        super().__init__(name="weightProcessor")
        self.data_weights = ["correctionWeight"]
        self.mc_weights = ["correctionWeight", "generatorWeight", "pileupWeight", "luminosityWeight"]

        if not is_legacy:
            self.mc_weights.append("weight_beamspot")

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        if self.is_data:
            weight_names = self.data_weights
        else:
            weight_names = self.mc_weights

        weight_prod = ak.ones_like(arrays[self.data_weights[0]])
        for weight_name in weight_names:
            weight_prod = weight_prod * arrays[weight_name]

        arrays["weights"] = weight_prod

        for weight_name in weight_names:
            arrays = ak.without_field(arrays, weight_name)

        return {"arrays": arrays}


class AbsEtaProcessor(Processor):
    def __init__(self) -> None:
        super().__init__(name="absEtaProcessor")

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        for branch in arrays.fields:
            if "eta" in branch:
                split_branch_name = branch.split("_")
                eta_branch_name = split_branch_name[0] + "_abs_" + "_".join(split_branch_name[1:])
                arrays[eta_branch_name] = abs(arrays[branch])

        return {"arrays": arrays}


class METProcessor(Processor):
    def __init__(self, is_legacy: bool = False) -> None:
        super().__init__(name="METProcessor")
        self.is_legacy = is_legacy

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        if self.is_legacy:
            arrays["met"] = arrays["met"][:, -1]
            arrays["met_phi"] = arrays["met_phi"][:, -1]

        return {"arrays": arrays}


class NJetsProcessor(Processor):
    def __init__(self) -> None:
        super().__init__(name="nJetsProcessor")

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        arrays["N_jets"] = ak.num(arrays["jet_selected"])

        arrays = ak.without_field(arrays, "jet_selected")

        return {"arrays": arrays}


class RavelProcessor(Processor):
    def __init__(self) -> None:
        super().__init__(name="ravelProcessor")

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        for branch in arrays.fields:
            arrays[branch] = ak.ravel(arrays[branch])

        return {"arrays": arrays}


def _build_datasets_list(files: list[str], max_files: int | None, is_data: bool) -> list[RootPhysicsDataset]:
    name = "data" if is_data else "mc"

    if max_files is None:
        return [RootPhysicsDataset(name, files, is_data=is_data)]

    if max_files > len(files):
        raise ValueError("max_files should be less than the number of files!")

    n = len(files) // max_files
    if len(files) % max_files != 0:
        n += 1

    datasets = []
    for i in range(n):
        datasets.append(RootPhysicsDataset(f"{name}_{i}", files[i * max_files : (i + 1) * max_files], is_data=is_data))

    return datasets


def build_datasets(input_dir: str, max_files: int | None) -> tuple[list[RootPhysicsDataset], list[RootPhysicsDataset]]:
    dirs = glob.glob(f"{input_dir}/*/", recursive=True)
    files = [os.path.join(d, "hist.root") for d in dirs]

    if len(files) == 0:
        raise RuntimeError(f"No files found in {input_dir}!")

    logging.info(f"Found {len(files)} files in {input_dir}.")

    data_files, mc_files = [], []

    for f, d in zip(files, dirs):
        base = os.path.basename(d[:-1])
        if "data" in base:
            data_files.append(f)
        else:
            mc_files.append(f)

    data_datasets = _build_datasets_list(data_files, max_files, is_data=True)
    mc_datasets = _build_datasets_list(mc_files, max_files, is_data=False)

    return data_datasets, mc_datasets


def build_hdf_writer_analysis(
    analysis_dir: str,
    contents_config: DictConfig,
    output_file: str,
    n_piles: int,
    pile_assignment: str,
    chunk_shape: int,
    is_legacy: bool = False,
) -> tuple[ProcessorsCollection, ProcessorsGraph, PostprocessorsGraph]:

    analysis_collection = ProcessorsCollection("analysisCollection")

    analysis_collection += BranchesProcessor(analysis_dir, contents_config)
    analysis_collection += WeightProcessor(is_legacy)
    analysis_collection += AbsEtaProcessor()
    analysis_collection += METProcessor(is_legacy)
    analysis_collection += NJetsProcessor()
    analysis_collection += RavelProcessor()

    analysis_graph = ProcessorsGraph()
    analysis_graph.add(
        CheckpointProcessor("input"),
        *analysis_collection.as_list(),
        CheckpointProcessor("output", save_arrays=True),
    )
    analysis_graph.chain()

    analysis_graph.draw(os.path.join(os.environ["ANALYSIS_ML_LOGS_DIR"], "hdf_analysis_graph.pdf"))

    hdf5_writer = NtupleHdf5PileWriter(
        file_path=output_file,
        n_piles=n_piles,
        chunk_shape=chunk_shape,
        mc_column_names=list(contents_config["output"]),
        pile_assignment=pile_assignment,
        save_node="output",
    )

    postprocessors_graph = PostprocessorsGraph()
    postprocessors_graph.add(
        CheckpointPostprocessor("input"),
        hdf5_writer,
    )
    postprocessors_graph.chain()

    postprocessors_graph.draw(os.path.join(os.environ["ANALYSIS_ML_LOGS_DIR"], "hdf_post_analysis_graph.pdf"))

    return analysis_collection, analysis_graph, postprocessors_graph


def dump_branches(root_file: str, analysis_dir: str, is_data: bool, key: str, is_legacy: bool = False) -> list[str]:
    name = "data" if is_data else "mc"

    f_data = open_root_file(root_file, to_arrays=False, key=key)
    branches = f_data.keys()

    file_name = os.path.join(analysis_dir, f"{name}_branches")

    if is_legacy:
        file_name += "_legacy"

    dump_json({"branches": branches}, f"{file_name}.json")

    return branches


def convert_to_hdf5(
    analysis_dir: str,
    ntuples_dir: str,
    is_legacy: bool,
    contents_config: DictConfig,
    dataloader_config: dict[str, Any],
    max_files: int | None,
    n_piles: int,
    pile_assignment: str,
    chunk_shape: int,
    output_file: str,
) -> None:

    particle_type = contents_config.particle_type

    if particle_type not in ["el", "mu"]:
        raise ValueError("Invalid particle type!")

    data_datasets, mc_datasets = build_datasets(ntuples_dir, max_files)

    dump_branches(
        data_datasets[0].root_files[0],
        analysis_dir,
        is_data=True,
        key=dataloader_config["key"],
        is_legacy=is_legacy,
    )
    dump_branches(
        mc_datasets[0].root_files[0],
        analysis_dir,
        is_data=False,
        key=dataloader_config["key"],
        is_legacy=is_legacy,
    )

    analysis_collection, analysis_graph, postprocessors_graph = build_hdf_writer_analysis(
        analysis_dir,
        contents_config,
        output_file,
        n_piles,
        pile_assignment,
        chunk_shape,
        is_legacy=is_legacy,
    )

    branch_filter = analysis_collection.branch_name_filter
    dataloader_config["filter_name"] = branch_filter

    logging.info("[green]Setting up data dataloaders...[/green]")
    for data_dataset in data_datasets:
        data_dataset.setup_dataloader(**dataloader_config)
        data_dataset.init_dataloader(processors=analysis_graph)

    logging.info("[green]Setting up mc dataloaders...[/green]")
    for mc_dataset in mc_datasets:
        mc_dataset.setup_dataloader(**dataloader_config)
        mc_dataset.init_dataloader(processors=analysis_graph)

    exepected_events = chunk_shape * n_piles
    data_events, mc_events = data_dataset.num_entries, mc_dataset.num_entries

    if exepected_events > data_events:
        logging.critical("Decrease chunk shape or number of piles to avoid empty piles.")
        raise ValueError(f"HDF5 expected events ({exepected_events}) > data events ({data_events}).")

    if exepected_events > mc_events:
        logging.critical("Decrease chunk shape or number of piles to avoid empty piles.")
        raise ValueError(f"HDF5 expected events ({exepected_events}) > MC events ({mc_events}).")

    event_loop = ColumnarEventLoop(
        mc_datasets=mc_datasets,
        data_datasets=data_datasets,
        postprocessors_graph=postprocessors_graph,
        fit_postprocessors=True,
        cut_flow=False,
    )
    event_loop.run()


@hydra.main(
    config_path=os.path.join(os.environ["ANALYSIS_ML_CONFIG_DIR"], "fakes"),
    config_name="convert_config",
    version_base=None,
)
def main(config: DictConfig) -> None:
    setup_logger(min_level=config.min_logging_level)

    cfg = config.convert_config

    dataloader_config = {
        "step_size": cfg.step_size,
        "key": cfg.key,
        "num_workers": cfg.num_workers,
        "dataloader_kwargs": {"multiprocessing_context": cfg.multiprocessing_context},
    }

    ntuples_dir = cfg.ntuples_dir
    if ntuples_dir is None:
        ntuples_dir = os.environ.get("ANALYSIS_ML_NTUPLES_DIR", None)

    if ntuples_dir is None:
        raise ValueError("Ntuples directory not set!")

    output_dir = cfg.output_dir
    if output_dir is None:
        output_dir = os.environ.get("ANALYSIS_ML_DATA_DIR", None)

    if "/eos/" in ntuples_dir:
        logging.info("Detected eos path, output will be on eos as well.")
        output_dir = ntuples_dir

    convert_to_hdf5(
        analysis_dir=os.environ["ANALYSIS_ML_DATA_DIR"],
        ntuples_dir=ntuples_dir,
        is_legacy=cfg.is_legacy,
        contents_config=config.hdf5_config,
        dataloader_config=dataloader_config,
        max_files=cfg.max_files,
        n_piles=cfg.n_piles,
        pile_assignment=cfg.get("pile_assignment", "random"),
        chunk_shape=cfg.chunk_shape,
        output_file=os.path.join(output_dir, cfg.output_file),
    )


if __name__ == "__main__":
    main()
