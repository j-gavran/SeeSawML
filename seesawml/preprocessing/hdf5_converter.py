import argparse
import copy
import glob
import logging
import os
import re
from typing import Any

from f9columnar.analysis.analysis_builder import AnalysisBuilder
from f9columnar.dataset_builder import RootPhysicsDataset
from f9columnar.ml.sources import (
    PartitionedRootConfig,
    SourceConfig,
    SourcesConfig,
    filter_chain_by_reader,
    parse_sources_config,
)
from f9columnar.processors import ProcessorsGraph
from f9columnar.processors_collection import BranchFilter
from f9columnar.run import ColumnarEventLoop
from f9columnar.utils.hdf5_dataloader_helpers import get_hdf5_writer_branches
from omegaconf import DictConfig, OmegaConf, open_dict

from seesawml.commands import Command
from seesawml.registry import PROCESSORS_REGISTRY, ensure_processors_registered
from seesawml.utils.helpers import TmpStager, stage_source_paths


def _filter_files(paths: list[str], filter_file_name: str | None) -> list[str]:
    if filter_file_name is None:
        return paths

    pattern = re.compile(filter_file_name)
    out: list[str] = []
    for p in paths:
        if pattern.search(os.path.basename(p).split(".")[0]):
            out.append(p)

    return out


def _split_data_mc(paths: list[str]) -> tuple[list[str], list[str]]:
    mc: list[str] = []
    data: list[str] = []
    for path in paths:
        if "data" in os.path.basename(path).lower():
            data.append(path)
        else:
            mc.append(path)

    return mc, data


def _group_files_by_partition(
    partitioned_config: PartitionedRootConfig | None,
    paths: list[str],
) -> dict[str, list[str]]:
    """Group `paths` into partitions for per-class dataset construction.

    When the source has a `partitioned:` block, the regex patterns under
    `partitions:` are matched against each file basename and the file is
    assigned to its matching partition. Files matching no partition are
    silently skipped (paired with `LabelProcessor.skip_unmatched=true`,
    which would also drop them downstream).

    When `partitioned_config` is None, all files land in a single
    "default" partition (one dataset for the whole source).
    """
    if partitioned_config is None:
        return {"default": list(paths)}

    spec = partitioned_config.resolve_partitions(paths)

    compiled: dict[str, list[re.Pattern[str]]] = {
        name: [re.compile(p) for p in patterns] for name, patterns in spec.items()
    }

    grouped: dict[str, list[str]] = {name: [] for name in compiled}
    unmatched: list[str] = []

    for path in paths:
        basename = os.path.basename(path)
        matched: str | None = None
        for name, patterns in compiled.items():
            for pat in patterns:
                if pat.match(basename):
                    if matched is not None:
                        raise RuntimeError(f"File {basename!r} matches multiple partitions ({matched!r} and {name!r})!")
                    matched = name
                    break

        if matched is None:
            unmatched.append(basename)
        else:
            grouped[matched].append(path)

    if unmatched:
        logging.info(f"Skipping {len(unmatched)} file(s) that match no partition: {sorted(unmatched)}.")

    # drop empty partitions so the event loop doesn't see datasets with zero files
    return {name: files for name, files in grouped.items() if files}


def _build_branch_filter(contents_config: dict[str, Any]) -> BranchFilter:
    flat_branches, jagged_branches, _, _ = get_hdf5_writer_branches(contents_config)

    branches: set[str] = set()
    if flat_branches:
        branches.update(flat_branches.get("output", []))
        branches.update(flat_branches.get("extra_input", []))

    for obj_dct in jagged_branches.values():
        branches.update(obj_dct.get("output", []))
        branches.update(obj_dct.get("extra_input", []))

    bf = BranchFilter(nominal_only=True)
    for b in branches:
        bf.add_branch(b, is_varied=False)

    return bf


def _labels_metadata(labels: list[str], other_label: bool) -> dict[str, int]:
    out: dict[str, int] = {}
    if other_label:
        out["other"] = 0

    offset = 1 if other_label else 0

    for i, lbl in enumerate(labels):
        out[lbl] = i + offset

    return out


def _writer_kwargs(
    contents_config: dict[str, Any],
    output_files_path: str,
    enforce_types: dict[str, str] | None,
    scale_dct: dict[str, float] | None,
    labels_metadata: dict[str, int],
    num_workers: int,
) -> dict[str, Any]:
    flat_branches, jagged_branches, max_lengths, pad_values = get_hdf5_writer_branches(contents_config)

    flat_output: list[str] = []
    if flat_branches:
        flat_output = list(flat_branches.get("output", [])) + list(flat_branches.get("extra_output", []))

    jagged_output: dict[str, list[str]] = {}
    for key, obj_dct in jagged_branches.items():
        jagged_output[key] = list(obj_dct.get("output", [])) + list(obj_dct.get("extra_output", []))

    valid_type_fields: dict[str, tuple[str, list[int]]] = {}
    for obj_name, obj_cfg in contents_config.get("jagged", {}).items():
        type_field = obj_cfg.get("type_field")
        valid_values = obj_cfg.get("valid_type_values")
        if type_field is not None and valid_values:
            valid_type_fields[obj_name] = (type_field, [int(v) for v in valid_values])

    extra_metadata: dict[str, Any] = {
        "scale": scale_dct,
        "valid_type_fields": valid_type_fields if valid_type_fields else None,
        "labels": labels_metadata,
    }

    return {
        "output_files_path": output_files_path,
        "flat_column_names": flat_output,
        "jagged_column_names": jagged_output,
        "max_lengths": max_lengths,
        "pad_values": pad_values,
        "enforce_dtypes": enforce_types,
        "max_workers": num_workers,
        "valid": valid_type_fields if valid_type_fields else True,
        "extra_metadata": extra_metadata,
    }


def _inject_into_processors_cfg(
    processors_cfg: dict[str, Any],
    source_id: int,
    source_name: str,
    writer_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Auto-inject `SourceIdProcessor` immediately before `Hdf5WriterProcessor`."""
    cfg = copy.deepcopy(processors_cfg)

    for subgraph in cfg.values():
        if not isinstance(subgraph, dict):
            continue

        chain = subgraph.get("chain", None)
        if not isinstance(chain, list):
            continue

        for yaml_key in chain:
            if yaml_key == "SourceIdProcessor" or yaml_key.endswith("_SourceIdProcessor"):
                raise ValueError(
                    f"Source {source_name!r}: `SourceIdProcessor` must not be declared in the user "
                    "`processors` block; it is auto-injected before `Hdf5WriterProcessor`."
                )

        if "Hdf5WriterProcessor" in chain:
            idx = chain.index("Hdf5WriterProcessor")
            chain.insert(idx, "SourceIdProcessor")
        else:
            chain.append("SourceIdProcessor")

        subgraph["SourceIdProcessor"] = {"source_id": source_id}

        if "Hdf5WriterProcessor" in chain:
            existing = dict(subgraph.get("Hdf5WriterProcessor", {}) or {})
            existing.update(writer_kwargs)
            subgraph["Hdf5WriterProcessor"] = existing

    return cfg


def _build_processors_graph(source: SourceConfig, writer_kwargs: dict[str, Any]) -> ProcessorsGraph:
    if source.processors_config is None:
        raise ValueError(f"Source {source.name!r}: `processors:` block is required.")

    cfg = filter_chain_by_reader(source.processors_config, "root")
    cfg = _inject_into_processors_cfg(cfg, source.source_id, source.name, writer_kwargs)

    builder = AnalysisBuilder(cfg)
    ensure_processors_registered()
    builder.add_processors(*PROCESSORS_REGISTRY.values())

    graph, _ = builder.build()
    return graph


def _writer_node_name(graph: ProcessorsGraph) -> str:
    for name in graph.processors:
        if name == "hdf5WriterProcessor" or name.startswith("hdf5WriterProcessor__"):
            return name
    raise RuntimeError("Hdf5WriterProcessor node not found in graph!")


def convert_to_hdf5(hdf5_cfg: DictConfig | dict[str, Any], output_root: str) -> None:
    """Run multi-source HDF5 conversion.

    Each source writes to `<output_root>/<source.name>`. Pre-existing
    `p*.hdf5` files in those subdirectories are removed first.
    """
    if OmegaConf.is_config(hdf5_cfg):
        hdf5_dct: dict[str, Any] = OmegaConf.to_container(hdf5_cfg, resolve=True)  # type: ignore[assignment]
    else:
        hdf5_dct = dict(hdf5_cfg)

    convert_config = dict(hdf5_dct.get("convert_config", {}) or {})

    overrides = dict(hdf5_dct.get("preprocessing_overrides") or {})
    if overrides:
        for key in ("num_workers", "step_size", "multiprocessing_context"):
            if key in overrides:
                convert_config[key] = overrides[key]

    contents_config: dict[str, Any] = {
        "flat": hdf5_dct.get("flat", {}),
        "jagged": hdf5_dct.get("jagged", {}),
    }
    enforce_types = hdf5_dct.get("enforce_types") or None
    scale_dct = hdf5_dct.get("scale") or None
    labels = list(hdf5_dct.get("labels", []))
    if not labels:
        raise ValueError("hdf5_config must declare a top-level `labels:` list.")

    filter_file_name = convert_config.get("filter_file_name")
    num_workers = int(convert_config.get("num_workers", 0))
    step_size = int(convert_config.get("step_size", 4096))
    multiprocessing_context = convert_config.get("multiprocessing_context", "forkserver")
    step_size_split = bool(convert_config.get("step_size_split", True))

    sources_cfg: SourcesConfig = parse_sources_config({"sources": hdf5_dct["sources"]})

    branch_filter = _build_branch_filter(contents_config)
    labels_metadata = _labels_metadata(labels, other_label=False)

    mc_datasets: list[RootPhysicsDataset] = []
    data_datasets: list[RootPhysicsDataset] = []
    writers: list[Any] = []

    for source in sources_cfg.sources:
        source_paths = _filter_files(source.data.paths, filter_file_name)
        if not source_paths:
            logging.warning(f"Source {source.name!r}: no files matched after filter, skipping.")
            continue

        source_output = os.path.join(output_root, source.name)
        os.makedirs(source_output, exist_ok=True)

        existing = glob.glob(os.path.join(source_output, "p*.hdf5"))
        for f in existing:
            os.remove(f)

        if existing:
            logging.warning(f"Removed {len(existing)} existing HDF5 files in {source_output}.")

        writer_kwargs = _writer_kwargs(
            contents_config,
            source_output,
            enforce_types,
            scale_dct,
            labels_metadata,
            num_workers,
        )

        graph = _build_processors_graph(source, writer_kwargs)

        partition_groups = _group_files_by_partition(source.partitioned_config, source_paths)

        for partition_name, partition_files in partition_groups.items():
            mc_files, data_files = _split_data_mc(partition_files)

            for files, is_data in ((mc_files, False), (data_files, True)):
                if not files:
                    continue

                ds_name = f"{source.name}__{partition_name}{'_data' if is_data else '_mc'}"
                ds = RootPhysicsDataset(ds_name, files, is_data=is_data)
                ds.setup_dataloader(
                    step_size=step_size,
                    key=source.data.key,
                    num_workers=num_workers,
                    multiprocessing_context=multiprocessing_context,
                    step_size_split=step_size_split,
                    filter_name=branch_filter,
                )
                ds.init_dataloader(processors=graph)

                if is_data:
                    data_datasets.append(ds)
                else:
                    mc_datasets.append(ds)

        writers.append(graph.processors[_writer_node_name(graph)])
        logging.info(
            f"Source {source.name!r}: {source_output} "
            f"({len(source_paths)} files, {len(partition_groups)} partition(s))."
        )

    has_mc, has_data = bool(mc_datasets), bool(data_datasets)
    if not (has_mc or has_data):
        raise RuntimeError("No source produced any datasets; nothing to convert!")

    event_loop = ColumnarEventLoop(
        mc_datasets=mc_datasets if has_mc else None,
        data_datasets=data_datasets if has_data else None,
        postprocessors_graph=None,
        fit_postprocessors=False,
        cut_flow=False,
    )
    event_loop.run(data_only=has_data and not has_mc, mc_only=has_mc and not has_data)

    for writer in writers:
        writer.close()  # type: ignore[attr-defined]


def _convert_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    if "hdf5_config" not in cfg:
        raise RuntimeError(
            "convert command expects an `hdf5_config` group in the resolved config "
            "(add `- hdf5_config: <region>` to the main config.yaml defaults)."
        )

    hdf5_cfg = cfg.hdf5_config
    convert_config = hdf5_cfg.convert_config

    output_dir = convert_config.get("output_dir")
    if output_dir is None:
        output_dir = os.environ.get("ANALYSIS_ML_DATA_DIR")
        if output_dir is None:
            raise RuntimeError(
                "convert needs an output directory: set `hdf5_config.convert_config.output_dir` "
                "in the config or export ANALYSIS_ML_DATA_DIR."
            )
        logging.info(f"Using environment output dir: {output_dir}.")
    else:
        logging.info(f"Using output dir from config: {output_dir}.")

    with open_dict(hdf5_cfg):
        stage_source_paths(hdf5_cfg.sources, fallback_dir=os.environ.get("ANALYSIS_ML_NTUPLES_DIR"))

    stager = TmpStager(output_dir=output_dir, tag=TmpStager.make_tag(output_dir) + "_hdf5")

    if stager.output_dir is None:
        raise RuntimeError("TmpStager output_dir is None, but output_dir is required for conversion.")

    if not os.path.exists(stager.output_dir):
        raise FileNotFoundError(f"Output directory {stager.output_dir} does not exist!")

    convert_to_hdf5(hdf5_cfg, output_root=stager.output_dir)

    stager.finalize(remove_output=True)


convert = Command(
    name="convert",
    help="Convert ROOT ntuples to HDF5 piles via a per-source processors graph.",
    run=_convert_run,
)
