from __future__ import annotations

import glob
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from conftest import ttHcc2L
from omegaconf import DictConfig, OmegaConf
from seesawml.signal.dataset.hdf5_converter import add_labels_to_metadata, convert_to_hdf5


class ConvertConfig:
    """Base configuration for HDF5 converter integration tests."""

    LABELS: list[str] = []
    KEY: str = ""
    SIGNAL_LABEL: str | None = None
    N_PILES: int = 4
    CHUNK_SHAPE: int = 8
    HDF5_CONFIG: DictConfig

    @classmethod
    def labels(cls) -> list[str]:
        return cls.LABELS

    @classmethod
    def key(cls) -> str:
        return cls.KEY

    @classmethod
    def signal_label(cls) -> str | None:
        return cls.SIGNAL_LABEL

    @classmethod
    def n_piles(cls) -> int:
        return cls.N_PILES

    @classmethod
    def chunk_shape(cls) -> int:
        return cls.CHUNK_SHAPE

    @classmethod
    def hdf5_config(cls) -> DictConfig:
        return cls.HDF5_CONFIG

    @classmethod
    def flat_columns(cls) -> list[str]:
        cfg = cls.hdf5_config()
        return list(cfg.flat.output) + list(cfg.flat.extra_output)

    @classmethod
    def enforce_types(cls) -> dict[str, str]:
        return dict(cls.hdf5_config().get("enforce_types", {}))

    @classmethod
    def scale(cls) -> dict[str, float]:
        return dict(cls.hdf5_config().get("scale", {}))

    @classmethod
    def jagged_objects(cls) -> dict[str, int]:
        return {name: int(obj.max_length) for name, obj in cls.hdf5_config().jagged.items()}


class ttHcc2LConfig(ConvertConfig):
    LABELS = [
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
    SIGNAL_LABEL = None
    N_PILES = 64
    CHUNK_SHAPE = 32

    HDF5_CONFIG = OmegaConf.create(
        {
            "labels": LABELS,
            "flat": {
                "extra_input": ["eventWeight"],
                "output": ["met", "metphi", "metsig", "nbjets", "ncjets", "nlightjets"],
                "extra_output": ["weights", "sig_type", "label_type"],
            },
            "jagged": {
                "jets": {
                    "output": ["jet_e", "jet_pt", "jet_eta", "jet_phi", "jet_ftag_quantile"],
                    "extra_input": [],
                    "max_length": 15,
                    "pad_value": 999.0,
                },
                "electrons": {
                    "output": ["el_pt", "el_eta", "el_phi"],
                    "extra_input": [],
                    "max_length": 2,
                    "pad_value": 999.0,
                },
                "muons": {
                    "output": ["mu_pt", "mu_eta", "mu_phi"],
                    "extra_input": [],
                    "max_length": 2,
                    "pad_value": 999.0,
                },
            },
            "enforce_types": {"nbjets": "int64", "ncjets": "int64", "nlightjets": "int64"},
            "scale": {"jet_e": 1.0e-3, "jet_pt": 1.0e-3, "el_pt": 1.0e-3, "mu_pt": 1.0e-3},
        }
    )


@pytest.fixture(
    params=[
        ttHcc2LConfig,
    ],
    ids=lambda c: c.__name__,
)
def convert_cfg(request: pytest.FixtureRequest) -> type[ConvertConfig]:
    param: type[ConvertConfig] = request.param
    return param


class TestConvertToHdf5Integration:
    def test_convert_and_metadata(self, convert_cfg: type[ConvertConfig], tthcc_2l: ttHcc2L, tmp_path: Path) -> None:
        output_dir = str(tmp_path / "hdf5_output")
        Path(output_dir).mkdir()

        dataloader_config = {
            "step_size": 4096,
            "key": convert_cfg.key(),
            "num_workers": 0,
            "partition_size": convert_cfg.n_piles(),
        }

        other_label = convert_to_hdf5(
            ntuples_dir=str(tthcc_2l.root_data_dir),
            signal_label=convert_cfg.signal_label(),
            labels=convert_cfg.labels(),
            contents_config=convert_cfg.hdf5_config(),
            dataloader_config=dataloader_config,
            max_files=None,
            n_piles=convert_cfg.n_piles(),
            pile_assignment="random",
            chunk_shape=convert_cfg.chunk_shape(),
            custom_chunk_shapes_dct=None,
            enforced_types_dct=convert_cfg.enforce_types(),
            scale_dct=convert_cfg.scale(),
            output_files_path=output_dir,
        )

        # Check pile files were created
        pile_files = sorted(glob.glob(f"{output_dir}/p*.hdf5"))
        assert len(pile_files) == convert_cfg.n_piles()

        # Check HDF5 structure of first pile
        with h5py.File(pile_files[0], "r") as f:
            assert "metadata" in f
            metadata = json.loads(f["metadata"][()])
            assert len(metadata) > 0

            # Flat columns
            assert "events" in f
            events = f["events"]
            assert events.shape[0] > 0, "Events dataset is empty"

            dtype_names = events.dtype.names
            for col in convert_cfg.flat_columns():
                assert col in dtype_names, f"Column '{col}' missing from events"

            # Enforced types
            for col, dtype in convert_cfg.enforce_types().items():
                assert events.dtype[col] == np.dtype(dtype), f"{col} dtype mismatch"

            # Jagged objects
            for obj_name, max_length in convert_cfg.jagged_objects().items():
                assert obj_name in f, f"'{obj_name}' dataset missing"
                assert f[obj_name].shape[0] == events.shape[0]
                assert f[obj_name].shape[1] == max_length

        # Add labels to metadata
        add_labels_to_metadata(
            output_dir,
            convert_cfg.labels(),
            signal_label=convert_cfg.signal_label(),
            other_label=other_label,
        )

        # Verify labels were written
        with h5py.File(pile_files[0], "r") as f:
            metadata = json.loads(f["metadata"][()])
            assert "labels" in metadata
            labels_dct = metadata["labels"]

            for label in convert_cfg.labels():
                if label != "data":
                    assert label in labels_dct, f"Label '{label}' missing from metadata"

            if "data" in labels_dct:
                assert labels_dct["data"] == max(labels_dct.values())

        # Check total events across all piles
        total_events = sum(h5py.File(pf, "r")["events"].shape[0] for pf in pile_files)
        assert total_events > 0, "No events written across all piles"
