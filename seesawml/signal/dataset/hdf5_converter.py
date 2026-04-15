import glob
import json
import logging
import os
import re
from typing import Any

import awkward as ak
import h5py
import hydra
import numpy as np
from f9columnar.dataset_builder import RootPhysicsDataset
from f9columnar.hdf5_writer import Hdf5WriterProcessor
from f9columnar.processors import (
    CheckpointProcessor,
    Processor,
    ProcessorsGraph,
)
from f9columnar.processors_collection import ProcessorsCollection
from f9columnar.run import ColumnarEventLoop
from f9columnar.utils.hdf5_dataloader_helpers import get_hdf5_writer_branches
from f9columnar.utils.helpers import open_root_file
from f9columnar.utils.regex_helpers import extract_dataset_from_job
from omegaconf import DictConfig

from seesawml.utils.helpers import TmpStager
from seesawml.utils.loggers import setup_logger


class BranchesProcessor(Processor):
    def __init__(self, config_branches: list[str], input_branches: list[str]) -> None:
        super().__init__(name="branchesProcessor")

        for branch in config_branches:
            if branch not in input_branches:
                raise ValueError(f"Branch {branch} not found in input branches: {input_branches}!")

        self.branch_names = config_branches

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        return {"arrays": arrays}


class WeightsProcessor(Processor):
    def __init__(self) -> None:
        super().__init__(name="weightsProcessor")

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        if "weights" in arrays.fields:
            return {"arrays": arrays}
        elif "eventWeight" in arrays.fields:
            weights = arrays["eventWeight"]
            arrays["weights"] = weights

            new_arrays = ak.without_field(arrays, "eventWeight")
        else:
            raise RuntimeError("No weights branch found in arrays!")

        return {"arrays": new_arrays}


class SignalMassProcessor(Processor):
    def __init__(
        self,
        signal_label: str | None = None,
        ml_mass_branches: list[str] | None = None,
        ml_mass_config: DictConfig | None = None,
    ) -> None:
        super().__init__(name="signalMassProcessor")
        self.signal_label = signal_label
        self.ml_mass_branches = ml_mass_branches
        self.ml_mass_config = ml_mass_config

        self.add_ml_mass = True if ml_mass_config is not None else False

        if signal_label is not None:
            logging.info(f"Signal name set to {signal_label}.")

        if ml_mass_branches is not None and self.add_ml_mass:
            raise ValueError("Cannot specify ml_mass_branches and add_ml_mass at the same time!")

        if ml_mass_branches is not None:
            logging.info(f"Using ML mass branches: {ml_mass_branches}.")

        if self.ml_mass_config is not None:
            logging.info("Adding ML mass to arrays with branch name 'mlmass'.")
            self.ml_mass_names = set(self.ml_mass_config.keys())
            self.lower_bound, self.upper_bound = self.ml_mass_config.lower_bound, self.ml_mass_config.upper_bound

    def _get_ml_mass(self, arrays: ak.Array) -> float:
        for i, ml_mass_branch in enumerate(self.ml_mass_branches):  # type: ignore[arg-type]
            if i == 0:
                ml_mass = arrays[ml_mass_branch][0]
            else:
                ml_mass += arrays[ml_mass_branch][0]

        return ml_mass

    def _current_dataset_name(self) -> str:
        current_file = self.reports["file_path"]
        parsed_job_info = extract_dataset_from_job(current_file)

        if parsed_job_info is None:
            raise RuntimeError(f"Could not extract dataset name from file {current_file}!")

        return parsed_job_info.dataset

    def _add_ml_mass(self, arrays: ak.Array) -> None:
        ml_mass: np.ndarray | float

        dataset_name = self._current_dataset_name()
        matched = next((name for name in self.ml_mass_names if name == dataset_name), None)
        if matched is not None:
            ml_mass = float(self.ml_mass_config[matched].mass)  # type: ignore[union-attr, index]
            arrays["sig_type"] = ml_mass
        else:
            ml_mass = np.random.uniform(self.lower_bound, self.upper_bound, len(arrays))
            arrays["sig_type"] = -1.0

        arrays["mlmass"] = ml_mass

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        if self.add_ml_mass:
            self._add_ml_mass(arrays)
            return {"arrays": arrays}

        if self.signal_label is None:
            arrays["sig_type"] = -1.0
        elif self.signal_label == self._current_dataset_name():
            arrays["sig_type"] = self._get_ml_mass(arrays)
        else:
            arrays["sig_type"] = -1.0

        return {"arrays": arrays}


class LabelsProcessor(Processor):
    def __init__(self, labels: list[str], other_label: bool = False) -> None:
        super().__init__(name="labelsProcessor")
        self.labels = labels
        self.other_label = other_label

        self.offset = 1 if other_label else 0

        _label_dct = {label: i + self.offset for i, label in enumerate(self.labels)}
        logging.info(f"Labels: {_label_dct}.")

        if self.other_label:
            logging.info("Label 0 will be assigned to events that do not match any label.")

    def _get_label(self) -> int:
        current_file = self.reports["file_path"]
        parsed_job_info = extract_dataset_from_job(current_file)

        if parsed_job_info is None:
            raise RuntimeError(f"Could not extract dataset name from file {current_file}!")

        dataset_name = parsed_job_info.dataset

        for i, label in enumerate(self.labels):
            if label == dataset_name:
                return i + self.offset

        if not self.other_label:
            raise RuntimeError(f"Label not found in file {current_file}!")

        return 0

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        arrays["label_type"] = self._get_label()
        return {"arrays": arrays}


class TypeFieldProcessor(Processor):
    """Filter invalid particles and events, then pad type fields.

    Performs three operations:

    1. Particle filtering: If `remove_invalid=True`, removes individual particles
       with invalid type values from all related fields.
    2. Event filtering: After particle filtering, removes events with zero valid particles.
    3. Type field padding: Pads type fields to `max_length` with 0 (invalid).

    Parameters
    ----------
    max_lengths : dict[str, int]
        Maximum number of objects per event for each object type.
        Keys are object names (e.g., "jets", "electrons").
    type_field_config : dict[str, dict[str, Any]]
        Per-object configuration with keys:

        - `type_field` : str - Field name (e.g., "jet_type")
        - `valid_type_values` : list[int] - Valid values (e.g., [2] for Tight)
        - `remove_invalid` : bool - Whether to filter invalid particles and events
    """

    def __init__(
        self,
        max_lengths: dict[str, int],
        type_field_config: dict[str, dict[str, Any]],
    ) -> None:
        super().__init__(name="typeFieldProcessor")
        self.max_lengths = max_lengths
        self.type_field_config = type_field_config

        self.prefix = {"jets": "jet", "electrons": "el", "muons": "mu", "taus": "tau"}

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        event_mask = None

        for obj_name, config in self.type_field_config.items():
            type_field = config.get("type_field")
            valid_type_values = config.get("valid_type_values", [])
            remove_invalid = config.get("remove_invalid", False)

            if not type_field or type_field not in arrays.fields:
                continue
            if not valid_type_values:
                continue

            type_values = arrays[type_field]
            is_valid = ak.zeros_like(type_values, dtype=bool)
            for valid_val in valid_type_values:
                is_valid = is_valid | (type_values == valid_val)

            if remove_invalid:
                # Step 1: Compute event mask BEFORE filtering particles
                has_valid = ak.sum(is_valid, axis=-1) >= 1
                event_mask = has_valid if event_mask is None else (event_mask & has_valid)

                # Step 2: Filter individual particles - apply mask to ALL fields with same prefix
                prefix = self.prefix.get(obj_name)
                if prefix:
                    for field in arrays.fields:
                        if field.startswith(f"{prefix}_"):
                            arrays[field] = arrays[field][is_valid]

        if event_mask is not None:
            arrays = arrays[event_mask]

        # Step 3: Pad type fields with 0 (invalid value for masking)
        for obj_name, config in self.type_field_config.items():
            type_field = config.get("type_field")
            if not type_field or type_field not in arrays.fields:
                continue

            max_len = self.max_lengths.get(obj_name)
            if max_len is None:
                raise ValueError(f"No max_length for '{obj_name}' but type_field is set")

            padded = ak.pad_none(arrays[type_field], max_len, clip=True)
            arrays[type_field] = ak.fill_none(padded, 0)

        return {"arrays": arrays}


class ScaleBranchProcessor(Processor):
    def __init__(self, scale_dct: dict[str, float]) -> None:
        super().__init__(name="scaleBranchProcessor")
        self.scale_dct = scale_dct

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        for branch, scale in self.scale_dct.items():
            if branch in arrays.fields:
                elements_type = str(ak.type(arrays[branch])).split("*")[-1].strip()
                arrays[branch] = arrays[branch] * getattr(np, elements_type)(scale)
            else:
                raise RuntimeError(f"Branch {branch} not found in arrays, cannot scale!")

        return {"arrays": arrays}


class ScaleWZjetsProcessor(Processor):
    def __init__(self) -> None:
        super().__init__(name="scaleWjetsProcessor")

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        if "Wjets" in self.reports["file_path"] or "Zjets" in self.reports["file_path"]:
            arrays["weights"] = arrays["weights"] * 0.95

        return {"arrays": arrays}


class SameSignProcessor(Processor):
    def __init__(self) -> None:
        super().__init__(name="sameSignProcessor")

    @staticmethod
    def same_sign_pairs_mask(*charge_arrays: ak.Array) -> ak.Array:
        charges = ak.concatenate(charge_arrays, axis=1)

        # count number of +1 and -1
        count_pos = ak.sum(charges == 1, axis=1)
        count_neg = ak.sum(charges == -1, axis=1)

        # count how many full same-sign pairs we can form
        same_sign_pairs = (count_pos // 2) + (count_neg // 2)

        # total number of full pairs we can possibly form from all charges
        total_pairs = ak.num(charges) // 2

        # it's valid only if all pairs we can form are same-sign pairs
        result = same_sign_pairs == total_pairs

        return result

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        charge_fields = [f for f in ("el_charge", "mu_charge", "tau_charge") if f in arrays.fields]

        if len(charge_fields) >= 2:
            ss_pair_mask = self.same_sign_pairs_mask(*[arrays[f] for f in charge_fields])
            return {"arrays": arrays[ss_pair_mask]}

        return {"arrays": arrays}


class ExtraJaggedFieldsProcessor(Processor):
    def __init__(self) -> None:
        super().__init__(name="extraJaggedFieldsProcessor")

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        for f in arrays.fields:
            if "_pt" in f:
                obj_name = f.split("_")[0]
                arrays[f"{obj_name}_log_pt"] = np.log(arrays[f])
            elif "_phi" in f:
                obj_name = f.split("_")[0]
                arrays[f"{obj_name}_sin_phi"] = np.sin(arrays[f])
                arrays[f"{obj_name}_cos_phi"] = np.cos(arrays[f])
            else:
                continue

        return {"arrays": arrays}


def build_datasets(
    input_dir: str,
    filter_labels: list[str] | None = None,
    disable_other_label: bool = False,
    filter_file_name: str | None = None,
) -> tuple[dict[str, RootPhysicsDataset], bool]:
    files = sorted(glob.glob(f"{input_dir}/**/*.root", recursive=True))

    if filter_file_name is not None:
        logging.info(f"Initially found {len(files)} files, filtering with pattern '{filter_file_name}'.")
        filter_pattern = re.compile(filter_file_name)
        files = [file for file in files if filter_pattern.search(os.path.basename(file).split(".")[0])]

    if len(files) == 0:
        raise RuntimeError(f"No files found in {input_dir}!")

    logging.info(f"Recursively found {len(files)} root files in {input_dir}.")

    other_label = False
    dataset_groups: dict[str, list[str]] = {}

    if filter_labels is not None:
        filter_files = []
        for file in files:
            parsed_job_info = extract_dataset_from_job(file)
            if parsed_job_info is None:
                raise RuntimeError(f"Could not extract dataset name from file {file}!")

            dataset_name = parsed_job_info.dataset

            for label in filter_labels:
                if label == dataset_name:
                    filter_files.append(file)
                    dataset_groups.setdefault(label, []).append(file)
                    break

        other_label_files = set(files) - set(filter_files)

        if len(other_label_files) != 0:
            if disable_other_label:
                logging.info("Disabling other label, not using files that do not match any labels.")
                files = filter_files
            else:
                logging.warning(f"Using label 0 for {len(other_label_files)} files.")
                dataset_groups["other"] = list(other_label_files)
                other_label = True

    datasets: dict[str, RootPhysicsDataset] = {}
    for label, files in dataset_groups.items():
        is_data = True if "data" in label.lower() else False

        if is_data:
            datasets[label] = RootPhysicsDataset(label, files, is_data=is_data)
        else:
            datasets[label] = RootPhysicsDataset(label, files, is_data=is_data)

    return datasets, other_label


def build_hdf_writer_analysis(
    input_branches: list[str],
    contents_config: DictConfig,
    output_files_path: str,
    n_piles: int,
    pile_assignment: str,
    chunk_shape: int,
    labels: list[str],
    custom_chunk_shapes_dct: dict[str, int] | None = None,
    signal_label: str | None = None,
    other_label: bool = False,
    ml_mass_branches: list[str] | None = None,
    ml_mass_config: DictConfig | None = None,
    enforced_types_dct: dict[str, str] | None = None,
    scale_dct: dict[str, float] | None = None,
    same_sign_leptons: bool = False,
    scale_wzjets: bool = False,
    num_workers: int = 1,
    use_varlen: bool = False,
    enable_extra_jagged_fields: bool = False,
) -> tuple[ProcessorsCollection, ProcessorsGraph]:
    analysis_collection = ProcessorsCollection("analysisCollection")

    flat_branches, jagged_branches, max_lengths, pad_values = get_hdf5_writer_branches(dict(contents_config))

    config_branches: list[str] = []

    if len(flat_branches) != 0:
        config_branches += flat_branches["output"] + flat_branches["extra_input"]

    for object_dct in jagged_branches.values():
        config_branches += object_dct["output"] + object_dct["extra_input"]

    analysis_collection += BranchesProcessor(config_branches, input_branches)

    if len(flat_branches) != 0:
        analysis_collection += WeightsProcessor()
        analysis_collection += SignalMassProcessor(signal_label, ml_mass_branches, ml_mass_config)
        analysis_collection += LabelsProcessor(labels, other_label)

    # Extract type field config directly from contents_config (not jagged_branches, which is filtered)
    type_field_config: dict[str, dict[str, Any]] = {}
    jagged_config = contents_config.get("jagged", {})
    for obj_name, obj_config in jagged_config.items():
        type_field = obj_config.get("type_field")
        valid_type_values = obj_config.get("valid_type_values")
        remove_invalid = obj_config.get("remove_invalid", False)
        if type_field is not None:
            type_field_config[obj_name] = {
                "type_field": type_field,
                "valid_type_values": list(valid_type_values) if valid_type_values else [],
                "remove_invalid": remove_invalid,
            }

    if len(jagged_branches) != 0:
        if same_sign_leptons and "el_charge" in config_branches and "mu_charge" in config_branches:
            logging.info("Same sign leptons enabled.")
            analysis_collection += SameSignProcessor()
        elif same_sign_leptons and ("el_charge" not in config_branches or "mu_charge" not in config_branches):
            logging.warning("Same sign leptons enabled, but charge branches are not present in the input data.")
        else:
            logging.info("No restriction on lepton charges.")

    if enable_extra_jagged_fields:
        logging.info("Adding extra jagged fields (log_pt, sin_phi, cos_phi).")
        analysis_collection += ExtraJaggedFieldsProcessor()

    if scale_dct is not None:
        analysis_collection += ScaleBranchProcessor(scale_dct)

    if scale_wzjets:
        logging.info("Scaling Wjets and Zjets events by k-factor.")
        analysis_collection += ScaleWZjetsProcessor()

    if len(flat_branches) != 0:
        flat_output_columns = flat_branches["output"] + flat_branches["extra_output"]
    else:
        flat_output_columns = []

    jagged_object_output_columns = {}
    for key, object_dct in jagged_branches.items():
        jagged_object_output_columns[key] = object_dct["output"] + object_dct["extra_output"]

    # Filter events and pad type fields
    if len(jagged_branches) != 0 and type_field_config:
        analysis_collection += TypeFieldProcessor(max_lengths, type_field_config)

    existing_files = glob.glob(os.path.join(output_files_path, "p*.hdf5"))
    for file in existing_files:
        os.remove(file)

    if len(existing_files) > 0:
        logging.warning(f"Removed {len(existing_files)} existing HDF5 files in {output_files_path}.")

    hdf5_writer = Hdf5WriterProcessor(
        output_files_path=output_files_path,
        flat_column_names=flat_output_columns,
        jagged_column_names=jagged_object_output_columns,
        default_chunk_shape=chunk_shape,
        custom_chunk_shape_dct=custom_chunk_shapes_dct,
        max_lengths=max_lengths,
        pad_values=pad_values,
        n_piles=n_piles,
        pile_assignment=pile_assignment,
        enforce_dtypes=enforced_types_dct,
        max_workers=num_workers,
        append=True,
        varlen=use_varlen,
    )
    analysis_collection += hdf5_writer

    analysis_graph = ProcessorsGraph()
    analysis_graph.add(
        CheckpointProcessor("input"),
        *analysis_collection.as_list(),
        CheckpointProcessor("output", save_arrays=True),
    )
    analysis_graph.chain()

    return analysis_collection, analysis_graph


def convert_to_hdf5(
    *,
    ntuples_dir: str,
    signal_label: str | None,
    labels: list[str],
    contents_config: DictConfig,
    dataloader_config: dict[str, Any],
    n_piles: int,
    pile_assignment: str,
    chunk_shape: int,
    custom_chunk_shapes_dct: dict[str, int] | None,
    enforced_types_dct: dict[str, str] | None,
    scale_dct: dict[str, float] | None,
    same_sign_leptons: bool = False,
    scale_wzjets: bool = False,
    disable_other_label: bool = False,
    filter_file_name: str | None = None,
    ml_mass_config: DictConfig | None = None,
    use_varlen: bool = False,
    enable_extra_jagged_fields: bool = False,
    output_files_path: str,
) -> bool:
    filter_labels = None if len(labels) == 0 else labels

    datasets, other_label = build_datasets(
        ntuples_dir,
        filter_labels=filter_labels,
        disable_other_label=disable_other_label,
        filter_file_name=filter_file_name,
    )

    if len(datasets) == 0:
        raise RuntimeError("No datasets found after filtering!")

    example_file = datasets[labels[0]].root_files[0]
    f_data = open_root_file(example_file, to_arrays=False, key=dataloader_config["key"])
    input_branches = f_data.keys()

    ml_mass_branches = []
    for branch in input_branches:
        if "mlmass" in branch.lower():
            ml_mass_branches.append(branch)

    if len(ml_mass_branches) > 0 and ml_mass_config is not None:
        raise ValueError("Cannot specify ml_mass_branches and ml_mass_config at the same time!")

    if len(ml_mass_branches) > 0 and signal_label is None:
        raise ValueError("signal_label is required when specifying ml_mass_branches!")

    analysis_collection, analysis_graph = build_hdf_writer_analysis(
        input_branches,
        contents_config,
        output_files_path,
        n_piles,
        pile_assignment,
        chunk_shape,
        labels,
        custom_chunk_shapes_dct=custom_chunk_shapes_dct,
        signal_label=signal_label,
        other_label=other_label,
        ml_mass_branches=ml_mass_branches if len(ml_mass_branches) != 0 else None,
        ml_mass_config=ml_mass_config,
        enforced_types_dct=enforced_types_dct,
        scale_dct=scale_dct,
        same_sign_leptons=same_sign_leptons,
        scale_wzjets=scale_wzjets,
        num_workers=dataloader_config["num_workers"],
        use_varlen=use_varlen,
        enable_extra_jagged_fields=enable_extra_jagged_fields,
    )

    dataloader_config["filter_name"] = analysis_collection.get_branch_name_filter()

    num_entries = 0
    logging.info("[green]Initializing dataloaders...[/green]")
    for ds in datasets.values():
        ds.setup_dataloader(**dataloader_config)
        ds.init_dataloader(processors=analysis_graph)
        num_entries += ds.num_entries

    if n_piles is not None:
        exepected_events = chunk_shape * n_piles

        if exepected_events > num_entries:
            logging.critical("Decrease chunk shape or number of piles to avoid empty piles.")
            raise ValueError(f"HDF5 expected events ({exepected_events}) > events ({num_entries}).")

    data_datasets = [ds for ds in datasets.values() if ds.is_data]
    mc_datasets = [ds for ds in datasets.values() if not ds.is_data]

    has_data, has_mc = len(data_datasets) > 0, len(mc_datasets) > 0

    event_loop = ColumnarEventLoop(
        mc_datasets=mc_datasets if has_mc else None,
        data_datasets=data_datasets if has_data else None,
        postprocessors_graph=None,
        fit_postprocessors=False,
        cut_flow=False,
    )
    event_loop.run(data_only=has_data and not has_mc, mc_only=has_mc and not has_data)

    analysis_graph.processors["hdf5WriterProcessor"].close()  # type: ignore[attr-defined]

    pile_files = glob.glob(os.path.join(output_files_path, "p*.hdf5"))
    total_written = 0
    for pile_file in pile_files:
        with h5py.File(pile_file, "r") as f:
            total_written += f["events"].shape[0]

    if total_written != num_entries:
        logging.info(f"Events written: {total_written}, events total: {num_entries}.")
    else:
        logging.info(f"All {total_written} events written successfully.")

    return other_label


def add_labels_to_metadata(output_files_path: str, labels: list[str], other_label: bool = False) -> None:
    logging.info("Adding labels to metadata.")

    labels_dct: dict[str, int] = {}
    if other_label:
        labels_dct["other"] = 0

    offset = 1 if other_label else 0
    labels_dct = labels_dct | {label: i + offset for i, label in enumerate(labels)}

    logging.info(f"Labels dictionary: {labels_dct}")

    pile_files = glob.glob(os.path.join(output_files_path, "p*.hdf5"))

    if len(pile_files) == 0:
        raise RuntimeError("No piles found in the output directory!")

    for pile_file in pile_files:
        with h5py.File(pile_file, "r+") as f:
            metadata = json.loads(f["metadata"][()])
            metadata["labels"] = labels_dct

            del f["metadata"]
            f.create_dataset("metadata", data=json.dumps(metadata))


@hydra.main(
    config_path=os.path.join(os.environ["ANALYSIS_ML_CONFIG_DIR"], "signal"),
    config_name="convert_config",
    version_base=None,
)
def main(config: DictConfig) -> None:
    setup_logger(min_level=config.min_logging_level)

    convert_config = config.convert_config
    ml_data_dir = os.environ["ANALYSIS_ML_DATA_DIR"]

    dataloader_config = {
        "step_size": convert_config.step_size,
        "key": convert_config.key,
        "num_workers": convert_config.num_workers,
        "multiprocessing_context": convert_config.get("multiprocessing_context", "forkserver"),
    }

    signal_label = config.hdf5_config.get("signal_label", None)
    labels = sorted(config.hdf5_config.get("labels", []), key=len, reverse=True)

    ntuples_dir = convert_config.ntuples_dir
    if ntuples_dir is None:
        ntuples_dir = os.environ["ANALYSIS_ML_NTUPLES_DIR"]
        logging.info(f"Using environment ntuples dir: {ntuples_dir}.")
    else:
        logging.info(f"Using config ntuples dir: {ntuples_dir}.")

    output_dir = convert_config.output_dir
    if output_dir is None:
        output_dir = ml_data_dir
        logging.info(f"Using environment output dir: {output_dir}.")
    else:
        logging.info(f"Using config output dir: {output_dir}.")

    stager = TmpStager(input_dir=ntuples_dir, output_dir=output_dir, tag=TmpStager.make_tag(ml_data_dir) + "_hdf5")

    ntuples_dir = stager.input_dir
    if stager.output_dir is None:
        raise RuntimeError("TmpStager output_dir is None, but output_dir is required for conversion.")

    output_dir = stager.output_dir

    if not os.path.exists(output_dir):
        raise FileNotFoundError(f"Output directory {output_dir} does not exist!")

    custom_chunk_shapes_dct = config.hdf5_config.get("custom_chunk_shapes", None)
    enforced_types_dct = config.hdf5_config.get("enforce_types", None)
    scale_dct = config.hdf5_config.get("scale", None)

    other_label = convert_to_hdf5(
        ntuples_dir=ntuples_dir,
        signal_label=signal_label,
        labels=labels,
        contents_config=config.hdf5_config,
        dataloader_config=dataloader_config,
        n_piles=convert_config.get("n_piles", None),
        pile_assignment=convert_config.get("pile_assignment", "random"),
        chunk_shape=convert_config.chunk_shape,
        custom_chunk_shapes_dct=custom_chunk_shapes_dct,
        enforced_types_dct=enforced_types_dct,
        scale_dct=scale_dct,
        same_sign_leptons=convert_config.get("same_sign_leptons", False),
        scale_wzjets=convert_config.get("scale_wzjets", False),
        ml_mass_config=config.hdf5_config.get("ml_mass_config", None),
        disable_other_label=convert_config.get("disable_other_label", False),
        filter_file_name=convert_config.get("filter_file_name", None),
        use_varlen=convert_config.get("use_varlen", False),
        enable_extra_jagged_fields=convert_config.get("enable_extra_jagged_fields", False),
        output_files_path=output_dir,
    )

    add_labels_to_metadata(output_dir, labels, other_label)

    stager.finalize(remove_output=True)


if __name__ == "__main__":
    main()
