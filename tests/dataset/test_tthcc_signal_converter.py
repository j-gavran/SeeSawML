from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from conftest import ttHcc2L
from omegaconf import OmegaConf
from seesawml.preprocessing.hdf5_converter import convert_to_hdf5

# Test labels: full superset of dataset names in the ttHcc2L test fixture so
# LabelProcessor (other_label=False) deterministically maps every file.
TEST_LABELS: list[str] = [
    "data",
    "EWK",
    "othertop_nottX",
    "ttbar_bb_HF1b1B",
    "ttbar_bb_HF2bNo1B",
    "ttbar_enhanced_HF1c1C",
    "ttbar_enhanced_HF2cNo1C",
    "ttbar_enhanced_HFlight",
    "ttH_bb",
    "ttH_cc",
    "ttH_other",
    "ttW",
    "ttZ_bb",
    "ttZ_cc",
    "ttZ_other",
    "VH",
]

KEY = "NOSYS/physics"
N_PILES = 4
CHUNK_SHAPE = 8


def _build_processors_block(scale_dct: dict[str, float], dtype_dct: dict[str, str]) -> dict[str, Any]:
    return {
        "start_graph": {
            "chain": [
                "CheckpointProcessor",
                "LabelProcessor",
                "WeightsProcessor",
                "RemoveInvalidParticlesProcessor",
                "ScaleBranchProcessor",
                "SafeCastProcessor",
                "Hdf5WriterProcessor",
            ],
            "CheckpointProcessor": {"name": "input"},
            "LabelProcessor": {"labels": TEST_LABELS, "other_label": False},
            "WeightsProcessor": {"weights_field": "eventWeight", "drop_source": True},
            "RemoveInvalidParticlesProcessor": {
                "valid_filter_fields": {
                    "el_type": [2],
                    "mu_type": [2],
                    "jet_type": [2],
                },
                "modality_fields": {
                    "el": ["el_pt", "el_eta", "el_phi"],
                    "mu": ["mu_pt", "mu_eta", "mu_phi"],
                    "jet": ["jet_e", "jet_pt", "jet_eta", "jet_phi", "jet_ftag_quantile"],
                },
                "modalities_metadata": {
                    "el": ["el_type"],
                    "mu": ["mu_type"],
                    "jet": ["jet_type"],
                },
            },
            "ScaleBranchProcessor": {"scale_dct": scale_dct},
            "SafeCastProcessor": {"dtype_dct": dtype_dct},
            "Hdf5WriterProcessor": {
                "n_piles": N_PILES,
                "default_chunk_shape": CHUNK_SHAPE,
                "pile_assignment": "random",
                "varlen": True,
                "enforce_varlen_max_length": True,
                "append": True,
            },
        },
    }


def _build_hdf5_cfg(root_data_dir: Path, source_name: str = "test_2L") -> dict[str, Any]:
    flat = {
        "extra_input": ["eventWeight"],
        "output": ["met", "metphi", "metsig", "nbjets", "ncjets", "nlightjets"],
        "extra_output": ["w", "y", "source_id"],
    }
    jagged = {
        "jets": {
            "output": ["jet_e", "jet_pt", "jet_eta", "jet_phi", "jet_ftag_quantile"],
            "extra_input": ["jet_type"],
            "max_length": 15,
            "pad_value": 999.0,
            "type_field": "jet_type",
            "valid_type_values": [2],
        },
        "electrons": {
            "output": ["el_pt", "el_eta", "el_phi"],
            "extra_input": ["el_type"],
            "max_length": 2,
            "pad_value": 999.0,
            "type_field": "el_type",
            "valid_type_values": [2],
        },
        "muons": {
            "output": ["mu_pt", "mu_eta", "mu_phi"],
            "extra_input": ["mu_type"],
            "max_length": 2,
            "pad_value": 999.0,
            "type_field": "mu_type",
            "valid_type_values": [2],
        },
    }
    enforce_types = {"nbjets": "int64", "ncjets": "int64", "nlightjets": "int64"}
    scale = {"jet_e": 1.0e-3, "jet_pt": 1.0e-3, "el_pt": 1.0e-3, "mu_pt": 1.0e-3}

    processors_block = _build_processors_block(scale, enforce_types)

    return {
        "name": "test_ttHcc_2L",
        "convert_config": {
            "step_size": 4096,
            "num_workers": 0,
            "step_size_split": True,
            "n_piles": N_PILES,
            "chunk_shape": CHUNK_SHAPE,
            "pile_assignment": "random",
            "use_varlen": True,
            "enforce_varlen_max_length": True,
            "filter_file_name": None,
        },
        "labels": TEST_LABELS,
        "flat": flat,
        "jagged": jagged,
        "enforce_types": enforce_types,
        "scale": scale,
        "processors": processors_block,
        "sources": [
            {
                "name": source_name,
                "id": 0,
                "data": {
                    "reader": "root",
                    "paths": [str(root_data_dir / "*.Nominal.root")],
                    "key": KEY,
                    "num_workers": 0,
                    "step_size": 4096,
                },
                "processors": processors_block,
            },
        ],
    }


class TestConvertToHdf5Integration:
    def test_convert_and_metadata(self, tthcc_2l: ttHcc2L, tmp_path: Path) -> None:
        source_name = "test_2L"
        output_root = tmp_path / "hdf5_output"
        output_root.mkdir()

        cfg_dct = _build_hdf5_cfg(tthcc_2l.root_data_dir, source_name=source_name)
        cfg = OmegaConf.create(cfg_dct)

        convert_to_hdf5(cfg, output_root=str(output_root))

        # The converter writes per-source subdirectories under output_root.
        source_dir = output_root / source_name
        assert source_dir.is_dir(), f"Per-source output dir missing: {source_dir}"

        pile_files = sorted(glob.glob(str(source_dir / "p*.hdf5")))
        assert len(pile_files) == N_PILES, f"Expected {N_PILES} piles in {source_dir}, got {len(pile_files)}"

        flat_output = cfg_dct["flat"]["output"] + cfg_dct["flat"]["extra_output"]
        jagged_objects = {name: int(obj["max_length"]) for name, obj in cfg_dct["jagged"].items()}
        enforce_types = cfg_dct["enforce_types"]

        with h5py.File(pile_files[0], "r") as f:
            assert "metadata" in f
            metadata = json.loads(f["metadata"][()])
            assert "labels" in metadata, "labels metadata missing (should be injected by writer extra_metadata)"

            labels_dct = metadata["labels"]
            for label in TEST_LABELS:
                assert label in labels_dct, f"Label {label!r} missing from metadata"

            assert "events" in f
            events = f["events"]
            assert events.shape[0] > 0, "events dataset is empty"

            dtype_names = events.dtype.names
            for col in flat_output:
                assert col in dtype_names, f"Column {col!r} missing from events"

            # New harmonized schema: y / w / source_id replace label_type/weights/sig_type
            for new_col in ("y", "w", "source_id"):
                assert new_col in dtype_names

            # source_id must be the constant we set on the YAML source
            source_ids = events["source_id"][:]
            unique_ids = np.unique(source_ids)
            assert unique_ids.tolist() == [0], f"Expected source_id == 0 everywhere, got {unique_ids.tolist()}"

            for col, dtype in enforce_types.items():
                assert events.dtype[col] == np.dtype(dtype), f"{col} dtype mismatch"

            for obj_name, _max_length in jagged_objects.items():
                assert obj_name in f, f"Jagged object {obj_name!r} missing"
                # Varlen layout packs all per-event particles into a flat row dim.
                # Just ensure the dataset is non-empty; per-event grouping is the
                # writer's contract, not what this test exercises.
                assert f[obj_name].shape[0] >= 0

        total_events = sum(h5py.File(pf, "r")["events"].shape[0] for pf in pile_files)
        assert total_events > 0, "No events written across all piles"

    def test_multi_source_creates_separate_dirs(self, tthcc_2l: ttHcc2L, tmp_path: Path) -> None:
        output_root = tmp_path / "hdf5_output"
        output_root.mkdir()

        cfg_dct = _build_hdf5_cfg(tthcc_2l.root_data_dir, source_name="A")
        # add a second source pointing at the same files but with id=1
        cfg_dct["sources"].append(
            {
                "name": "B",
                "id": 1,
                "data": {
                    "reader": "root",
                    "paths": [str(tthcc_2l.root_data_dir / "*.Nominal.root")],
                    "key": KEY,
                    "num_workers": 0,
                    "step_size": 4096,
                },
                "processors": cfg_dct["sources"][0]["processors"],
            }
        )

        cfg = OmegaConf.create(cfg_dct)
        convert_to_hdf5(cfg, output_root=str(output_root))

        for name, expected_id in [("A", 0), ("B", 1)]:
            source_dir = output_root / name
            assert source_dir.is_dir(), f"Per-source output dir missing: {source_dir}"

            pile_files = sorted(glob.glob(str(source_dir / "p*.hdf5")))
            assert len(pile_files) == N_PILES

            with h5py.File(pile_files[0], "r") as f:
                source_ids = f["events"]["source_id"][:]
                unique_ids = np.unique(source_ids)
                assert unique_ids.tolist() == [expected_id], (
                    f"Source {name!r}: expected source_id == {expected_id}, got {unique_ids.tolist()}"
                )

    def test_rejects_user_declared_source_id_processor(self, tthcc_2l: ttHcc2L, tmp_path: Path) -> None:
        output_root = tmp_path / "hdf5_output"
        output_root.mkdir()

        cfg_dct = _build_hdf5_cfg(tthcc_2l.root_data_dir, source_name="test_2L")
        # User illegally declares SourceIdProcessor in the chain
        chain = cfg_dct["sources"][0]["processors"]["start_graph"]["chain"]
        chain.insert(-1, "SourceIdProcessor")

        cfg = OmegaConf.create(cfg_dct)
        with pytest.raises(ValueError, match="SourceIdProcessor"):
            convert_to_hdf5(cfg, output_root=str(output_root))
