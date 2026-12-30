from pathlib import Path

import pytest
from omegaconf import OmegaConf
from seesawml.models.embeddings.composer import _build_composer
from seesawml.utils.helpers import load_config
from seesawml.utils.setup.first_time_setup import FORMATS, write_templates

_MISSING = {
    "dataset_config.name",
    "dataset_config.labels",
    "dataset_config.sources[0].data.paths",
    "dataset_config.sources[0].data.key",
    "dataset_config.sources[0].partitioned.partitions",
    "hdf5_config.labels",
    "hdf5_config.sources[0].data.paths",
    "hdf5_config.sources[0].data.key",
}

_FILLED = [
    "dataset_config.name=test",
    "dataset_config.labels=[signal,background]",
    "dataset_config.sources.0.data.paths=[/data/*.root]",
    "dataset_config.sources.0.data.key=tree",
    "dataset_config.sources.0.partitioned.partitions={signal:['^signal'],background:['^background']}",
    "hdf5_config.labels=[signal,background]",
    "hdf5_config.sources.0.data.paths=[/data/*.root]",
    "hdf5_config.sources.0.data.key=tree",
]

# flat has a second features config, the direct one
_N_FILES = {"flat": 12, "jagged": 11}


@pytest.mark.parametrize("data_format", FORMATS)
def test_templates_compose_with_only_the_placeholders_missing(tmp_path: Path, data_format: str) -> None:
    written = write_templates(tmp_path, data_format)

    assert len(written) == _N_FILES[data_format]
    config_name = f"config_{data_format}"
    # the keys that interpolate a placeholder are missing too
    assert _MISSING <= OmegaConf.missing_keys(load_config(tmp_path, config_name))

    cfg = load_config(tmp_path, config_name, overrides=_FILLED)
    assert OmegaConf.missing_keys(cfg) == set()
    # every interpolation resolves
    OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    assert cfg.trackers_config.trackers.multiclass_auroc.n_classes == 2

    # every tune target is a key of the config
    for hyperparameter in cfg.tune_config.hyperparameters.values():
        for target in hyperparameter.targets:
            assert OmegaConf.select(cfg, target) is not None, target

    # the budget of a tune trial, written to `epochs`, reaches `max_epochs` of the trainer
    tuned = load_config(tmp_path, config_name, overrides=[*_FILLED, "training_config.training.epochs=10"])
    assert tuned.training_config.training.max_epochs == 10


@pytest.mark.parametrize("data_format", FORMATS)
def test_hdf5_dataset_config_composes(tmp_path: Path, data_format: str) -> None:
    write_templates(tmp_path, data_format)

    filled = [
        f"dataset_config=default_hdf5_{data_format}",
        "dataset_config.name=test",
        "hdf5_config.labels=[signal,background]",
        "hdf5_config.sources.0.data.paths=[/data/*.root]",
        "hdf5_config.sources.0.data.key=tree",
    ]
    cfg = load_config(tmp_path, f"config_{data_format}", overrides=filled)

    assert OmegaConf.missing_keys(cfg) == set()
    OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    dataset = cfg.dataset_config
    assert list(dataset.labels) == ["signal", "background"]
    assert dataset.k_folding.n_folds == 10
    assert dataset.sources[0].data.folds_path.endswith("/test")


def test_both_formats_share_a_directory(tmp_path: Path) -> None:
    flat = write_templates(tmp_path, "flat")
    jagged = write_templates(tmp_path, "jagged")

    # the second format reuses the shared tasks, training and trackers configs
    assert len(flat) == 12
    assert len(jagged) == 7
    assert (tmp_path / "tasks_config" / "default.yaml") in flat
    assert load_config(tmp_path, "config_flat").backbone_config.backbone.model == "DNN"
    assert load_config(tmp_path, "config_jagged").backbone_config.backbone.model == "ParticleTransformer"


def test_direct_flat_features_compose(tmp_path: Path) -> None:
    write_templates(tmp_path, "flat")

    cfg = load_config(tmp_path, "config_flat", overrides=[*_FILLED, "features_config=direct_flat"])

    assert OmegaConf.missing_keys(cfg) == set()
    assert cfg.features_config.embedders.events.skip_embedder


@pytest.mark.parametrize(
    ("data_format", "overrides"), [("jagged", []), ("flat", []), ("flat", ["features_config=direct_flat"])]
)
def test_the_embedders_of_the_templates_build(tmp_path: Path, data_format: str, overrides: list[str]) -> None:
    """The embedders refuse a key that they do not know."""
    write_templates(tmp_path, data_format)
    features = load_config(tmp_path, f"config_{data_format}", overrides=[*_FILLED, *overrides]).features_config

    composer = _build_composer(features.composer, features.embedders, {"events": {"njets": {"source": 5}}})
    assert list(composer.embedders) == list(features.embedders)


def test_existing_files_are_kept(tmp_path: Path) -> None:
    edited = tmp_path / "config_jagged.yaml"
    edited.write_text("edited: true\n")

    written = write_templates(tmp_path, "jagged")

    assert edited.read_text() == "edited: true\n"
    assert edited not in written
    assert len(written) == 10
