import glob
import logging
import os
from typing import Any

import awkward as ak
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
from f9columnar.utils.helpers import dump_json, load_json, load_yaml, open_root_file
from f9columnar.utils.loggers import setup_logger


class BranchesProcessor(Processor):
    def __init__(self, analysis_dir: str, particle_type: str, is_legacy: bool = False) -> None:
        super().__init__(name="branchesProcessor")
        self.analysis_dir = analysis_dir
        self.particle_type = particle_type
        self.is_legacy = is_legacy

        input_data_branches, input_mc_branches = self._get_hdf_inputs()

        self.branch_name = list(set(input_data_branches + input_mc_branches))

    def _get_hdf_inputs(self) -> tuple[list[str], list[str]]:
        file_name = f"{self.analysis_dir}/config/hdf5_config/hdf_{self.particle_type}_config"

        if self.is_legacy:
            file_name += "_legacy"

        config = load_yaml(f"{file_name}.yaml")

        input_data_branches = config["data"]
        input_mc_branches = config["mc"]

        self._validate_input_branches(input_data_branches, input_mc_branches)

        return input_data_branches, input_mc_branches

    def _validate_input_branches(self, input_data_branches: list[str], input_mc_branches: list[str]) -> None:
        data_file_name = f"{self.analysis_dir}/data/data_branches"
        mc_file_name = f"{self.analysis_dir}/data/mc_branches"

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
    analysis_dir: str, particle_type: str, output_file: str, n_piles: int, chunk_shape: int, is_legacy: bool = False
) -> tuple[ProcessorsCollection, ProcessorsGraph, PostprocessorsGraph]:
    analysis_collection = ProcessorsCollection("analysisCollection")

    analysis_collection += BranchesProcessor(analysis_dir, particle_type)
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

    analysis_graph.draw(file_path="logs/hdf_analysis_graph.pdf")

    hdf5_writer = NtupleHdf5PileWriter(
        file_path=output_file,
        n_piles=n_piles,
        chunk_shape=chunk_shape,
        mc_column_names=load_yaml(f"{analysis_dir}/config/hdf5_config/hdf_{particle_type}_config.yaml")["output"],
        save_node="output",
    )

    postprocessors_graph = PostprocessorsGraph()
    postprocessors_graph.add(
        CheckpointPostprocessor("input"),
        hdf5_writer,
    )
    postprocessors_graph.chain()

    postprocessors_graph.draw(file_path="logs/hdf_post_analysis_graph.pdf")

    return analysis_collection, analysis_graph, postprocessors_graph


def dump_branches(root_file: str, analysis_dir: str, is_data: bool, key: str, is_legacy: bool = False) -> list[str]:
    name = "data" if is_data else "mc"

    f_data = open_root_file(root_file, to_arrays=False, key=key)
    branches = f_data.keys()

    file_name = f"{analysis_dir}/data/{name}_branches"

    if is_legacy:
        file_name += "_legacy"

    dump_json({"branches": branches}, f"{file_name}.json")

    return branches


def convert_to_hdf5(
    analysis_dir: str,
    ntuples_dir: str,
    is_legacy: bool,
    particle_type: str,
    dataloader_config: dict[str, Any],
    max_files: int | None,
    n_piles: int,
    chunk_shape: int,
    output_file: str,
) -> None:

    if particle_type not in ["el", "mu"]:
        raise ValueError("Invalid particle type!")

    data_datasets, mc_datasets = build_datasets(ntuples_dir, max_files)

    dump_branches(
        data_datasets[0].root_files[0], analysis_dir, is_data=True, key=dataloader_config["key"], is_legacy=is_legacy
    )
    dump_branches(
        mc_datasets[0].root_files[0], analysis_dir, is_data=False, key=dataloader_config["key"], is_legacy=is_legacy
    )

    analysis_collection, analysis_graph, postprocessors_graph = build_hdf_writer_analysis(
        analysis_dir, particle_type, output_file, n_piles, chunk_shape, is_legacy=is_legacy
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

    event_loop = ColumnarEventLoop(
        mc_datasets=mc_datasets,
        data_datasets=data_datasets,
        postprocessors_graph=postprocessors_graph,
        fit_postprocessors=True,
        cut_flow=False,
    )
    event_loop.run()


if __name__ == "__main__":
    import argparse

    setup_logger(min_level="info")

    parser = argparse.ArgumentParser(description="Convert light ml ntuples to hdf5 format.")

    parser.add_argument(
        "--particle_type",
        type=str,
        default="el",
        help="The particle type to consider.",
    )
    parser.add_argument(
        "--analysis_dir",
        type=str,
        default="seesaw/fakes",
        help="Directory where the ml analysis is.",
    )
    parser.add_argument(
        "--ntuples_dir",
        type=str,
        default="/ceph/grid/home/atlas/jang/seesaw-ntuples/R25/SeeSaw/Fakes_ML_Preselection/jobs/download",
        help="Directory of the ntuple root files.",
    )
    parser.add_argument(
        "--is_legacy",
        type=bool,
        default=False,
        help="If True will use R25 else it will use R21.",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="/ceph/grid/home/atlas/jang/seesaw-ntuples/v1/ml/Fakes_ML_Preselection_R25_el_v1.hdf5",
        help="Output file where to save the hdf5 data.",
    )
    parser.add_argument(
        "--max_files",
        type=int,
        default=0,
        help="Maximum number of files to consider per dataloader. If None, all files are considered.",
    )
    parser.add_argument(
        "--step_size",
        type=int,
        default=2**17,
        help="Step size for the dataloader.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=-1,
        help="Number of workers for the dataloader.",
    )
    parser.add_argument(
        "--n_piles",
        type=int,
        default=500,
        help="Number of datasets in the final hdf5 file.",
    )
    parser.add_argument(
        "--chunk_shape",
        type=int,
        default=2000,
        help="Number of events to write to the pile in one iteration.",
    )

    args = parser.parse_args()

    dataloader_config = {
        "step_size": args.step_size,
        "key": "NOSYS/physics",
        "num_workers": args.num_workers,
        "dataloader_kwargs": {"multiprocessing_context": "spawn"},
    }

    convert_to_hdf5(
        args.analysis_dir,
        args.ntuples_dir,
        args.is_legacy,
        args.particle_type,
        dataloader_config,
        max_files=args.max_files if args.max_files > 0 else None,
        n_piles=args.n_piles,
        chunk_shape=args.chunk_shape,
        output_file=args.output_file,
    )
