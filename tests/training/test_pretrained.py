"""Tests for the pretrained weight transfer: block copies, embedder maps, and the guards that refuse a silent mismatch."""

import copy
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from conftest import ttHcc2L
from f9columnar.ml.scalers import CategoricalFeatureScaler
from f9columnar.utils.helpers import dump_pickle
from omegaconf import OmegaConf
from seesawml.configuration import Configuration
from seesawml.inference.topk_model_average import CheckpointEnsemble
from seesawml.models.attention.particle_attention.pairwise_features import PairwiseFeaturesEmbedder
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.scaler import get_quantile_bins_path
from seesawml.training.pretrained import EmbedderMap, PretrainedCheckpoint, PretrainedConfig
from seesawml.training.train import load_checkpoint
from seesawml.training.unified import UnifiedLightningModule, build_unified_module
from seesawml.utils.helpers import get_hash_key

from tests.training.test_tthcc_signal_training import _CLASSES, _model_config, _sources_config

# a jet-level event token of the pretrained model (like JetClass's `events`), declared first so its modality row
# differs from the target's `jets`
_OBJECTS: dict[str, Any] = {
    "kind": "event",
    "n_tokens": 1,
    "fields": [
        {"name": "jet_energy", "kind": "continuous", "transform": "log1p"},
        {"name": "jet_pt", "kind": "continuous", "transform": "log1p"},
        {"name": "jet_eta", "kind": "continuous", "transform": "none"},
        {"name": "jet_phi", "kind": "continuous", "transform": "periodic"},
        {"name": "jet_mass", "kind": "continuous", "transform": "log1p"},
    ],
}


@pytest.fixture(scope="module")
def sources_cfg(tthcc_2l: ttHcc2L) -> dict:
    return _sources_config(Path(tthcc_2l.root_data_dir), batch_size=32)


def _config(classes: list[str] | None = None) -> dict[str, Any]:
    cfg = _model_config(pooling="cross", pooling_mode="multi_query")
    if classes is not None:
        cfg["tasks"][0]["classes"] = classes

    return cfg


def _with_objects(cfg: dict[str, Any], fuse: str = "gated_sum") -> dict[str, Any]:
    """The pretrained model: an extra jet-level event embedder declared before every other modality."""
    pretrained = copy.deepcopy(cfg)
    pretrained["embedders"] = {"objects": {**copy.deepcopy(_OBJECTS), "fuse": fuse}, **pretrained["embedders"]}
    return pretrained


def _with_objects_in(sources_cfg: dict) -> dict:
    """The sources of the pretrained model, which have the fields of `objects`."""
    sources = copy.deepcopy(sources_cfg)
    for source in sources["sources"]:
        source["collate"]["modalities"]["objects"] = [field["name"] for field in _OBJECTS["fields"]]

    return sources


def _with_jets_like_objects(cfg: dict[str, Any]) -> dict[str, Any]:
    """The target: `jets` declared like the pretrained `objects`, plus one field the pretrained model never had."""
    target = copy.deepcopy(cfg)
    jets = target["embedders"]["jets"]
    jets["fields"] = [
        {"name": "jet_e", "kind": "continuous", "transform": "log1p"},
        {"name": "jet_pt", "kind": "continuous", "transform": "log1p"},
        {"name": "jet_eta", "kind": "continuous", "transform": "none"},
        {"name": "jet_phi", "kind": "continuous", "transform": "periodic"},
        {"name": "jet_ftag_quantile", "kind": "continuous", "transform": "none"},
    ]
    return target


def _with_fitted_jets(cfg: dict[str, Any]) -> dict[str, Any]:
    """`jets` with two fields that need a fit: the quantile bins of `jet_pt`, the categories of `jet_ftag_quantile`."""
    fitted = copy.deepcopy(cfg)
    for field in fitted["embedders"]["jets"]["fields"]:
        if field["name"] == "jet_pt":
            field["transform"] = "quantile_piecewise"

        if field["name"] == "jet_ftag_quantile":
            field["kind"] = "categorical"

    return fitted


def _fitted_sources(
    tthcc_2l: ttHcc2L,
    save_path: Path,
    names: tuple[str, str] = ("2L_Run2", "2L_Run3"),
    max_pt: float = 100.0,
    n_bins: int = 8,
    categories: tuple[int, ...] = (1, 2, 3),
) -> dict:
    """The test sources under `names` with their own fits on disk, the bins end at `max_pt` and at twice `max_pt`."""
    sources = _sources_config(Path(tthcc_2l.root_data_dir), batch_size=32, scaler_path=str(save_path))
    extra_hash = get_hash_key(OmegaConf.create({}))
    save_path.mkdir()

    for i, (source, name) in enumerate(zip(sources["sources"], names, strict=True)):
        source["name"] = name
        source["feature_scaling"].update(
            {"numer_scaler_type": None, "categ_scaler_type": "categorical", "quantile_bins": n_bins}
        )
        bins = np.linspace(0.0, max_pt * (i + 1), n_bins + 1)
        dump_pickle(get_quantile_bins_path(str(save_path), name, extra_hash, n_bins), {"jets": {"jet_pt": bins}})

        scaler = CategoricalFeatureScaler("categorical", str(save_path))
        scaler.fit(np.array(categories)[:, None])
        scaler.save(["jet_ftag_quantile"], postfix=f"{name}_jets", extra_hash=extra_hash)

    return sources


def _build(sources_cfg: dict, cfg: dict[str, Any], seed: int) -> UnifiedLightningModule:
    torch.manual_seed(seed)
    return build_unified_module(
        OmegaConf.create(cfg),
        sources_cfg,
        dataset_conf=OmegaConf.create({}),
    )


def _save(module: UnifiedLightningModule, path: Path, extra: dict[str, Any] | None = None) -> str:
    blob: dict[str, Any] = {
        "state_dict": module.state_dict(),
        "hyper_parameters": dict(module.hparams),
    }
    if extra is not None:
        blob.update(extra)

    torch.save(blob, path)
    return str(path)


def _pretrained(path: str, transfer: tuple[str, ...] = (), maps: tuple[EmbedderMap, ...] = ()) -> PretrainedConfig:
    return PretrainedConfig(path=path, transfer=transfer, embedder_maps=maps)


def _load(module: UnifiedLightningModule, pretrained: PretrainedConfig) -> dict[str, int]:
    """The weight copy alone, on a module built from an unmerged config."""
    return PretrainedCheckpoint.load(pretrained).load_weights(module)


def _configuration(cfg: dict[str, Any], embedding_dim: int | None = None) -> Configuration:
    """A Hydra-shaped root around a model config, with the `${backbone_config.embedding_dim}` convention when asked."""
    cfg = copy.deepcopy(cfg)
    backbone_config: dict[str, Any] = {"backbone": cfg["backbone"]}
    if embedding_dim is not None:
        backbone_config["embedding_dim"] = embedding_dim
        cfg["composer"]["dim"] = "${backbone_config.embedding_dim}"
        cfg["stream_fuser"]["dim"] = "${backbone_config.embedding_dim}"

    root = OmegaConf.create(
        {
            "experiment_config": {},
            "dataset_config": {},
            "backbone_config": backbone_config,
            "features_config": {
                "embedders": cfg["embedders"],
                "composer": cfg["composer"],
                "stream_fuser": cfg["stream_fuser"],
            },
            "tasks_config": {"tasks": cfg["tasks"]},
            "trackers_config": {},
            "training_config": {"training": cfg["training"]},
        }
    )
    OmegaConf.set_struct(root, True)
    return Configuration.from_omegaconf(root)


def _unified(config: Configuration) -> dict[str, Any]:
    return OmegaConf.to_container(config.to_unified(), resolve=True)  # type: ignore[return-value]


def _backbone(config: Configuration) -> dict[str, Any]:
    return OmegaConf.to_container(config.backbone_config.backbone, resolve=True)  # type: ignore[return-value]


def _keys_under(state: dict[str, torch.Tensor], prefix: str) -> list[str]:
    return [key for key in state if key.startswith(f"model.{prefix}.")]


def _all_equal(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor], keys: list[str]) -> bool:
    for key in keys:
        if not torch.equal(a[key], b[key]):
            return False

    return True


# ---------------------------------------------------------------------------
# PretrainedConfig
# ---------------------------------------------------------------------------


class TestPretrainedConfig:
    def test_path_is_required(self) -> None:
        with pytest.raises(ValueError, match="path is required"):
            PretrainedConfig.from_yaml({"transfer": ["main_encoder"]})

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            PretrainedConfig.from_yaml({"path": str(tmp_path / "none.ckpt"), "transfer": ["main_encoder"]})

    def test_unknown_key_raises(self, tmp_path: Path) -> None:
        ckpt = tmp_path / "a.ckpt"
        ckpt.write_bytes(b"")
        with pytest.raises(ValueError, match="Unknown keys"):
            PretrainedConfig.from_yaml({"path": str(ckpt), "freeze": ["main_encoder"]})

    def test_nothing_to_copy_raises(self, tmp_path: Path) -> None:
        ckpt = tmp_path / "a.ckpt"
        ckpt.write_bytes(b"")
        with pytest.raises(ValueError, match="names nothing to copy"):
            PretrainedConfig.from_yaml({"path": str(ckpt)})

    def test_embedder_map_forms(self, tmp_path: Path) -> None:
        ckpt = tmp_path / "a.ckpt"
        ckpt.write_bytes(b"")
        cfg = PretrainedConfig.from_yaml(
            {
                "path": str(ckpt),
                "transfer": ["main_encoder"],
                "embedder_map": {"jet": {"from": "events", "fields": {"jet_e": "jet_energy"}}, "el": "part"},
            }
        )

        assert cfg.transfer == ("main_encoder",)
        assert cfg.embedder_maps == (
            EmbedderMap(target="jet", source="events", fields={"jet_e": "jet_energy"}),
            EmbedderMap(target="el", source="part", fields={}),
        )
        assert cfg.embedder_maps[0].pretrained_field("jet_e") == "jet_energy"
        assert cfg.embedder_maps[0].pretrained_field("jet_pt") == "jet_pt"

        with pytest.raises(ValueError, match="set `from`"):
            PretrainedConfig.from_yaml({"path": str(ckpt), "embedder_map": {"jet": {"fields": {}}}})


# ---------------------------------------------------------------------------
# Block transfer
# ---------------------------------------------------------------------------


class TestBlockTransfer:
    def test_listed_blocks_are_copied_exactly_and_the_rest_stays_fresh(self, sources_cfg: dict, tmp_path: Path) -> None:
        pretrained = _build(sources_cfg, _config(), seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")
        target = _build(sources_cfg, _config(), seed=1)

        transfer = ("main_encoder", "pool", "query_combiner")
        copied = _load(target, _pretrained(path, transfer))

        pretrained_state = pretrained.state_dict()
        target_state = target.state_dict()
        for block in transfer:
            keys = _keys_under(target_state, block)
            assert keys
            assert _all_equal(pretrained_state, target_state, keys)
            assert copied[block] == sum(target_state[key].numel() for key in keys)

        for block in ("composer", "heads", "pairwise_embedder", "token_conditioning"):
            assert not _all_equal(pretrained_state, target_state, _keys_under(target_state, block))

    def test_copies_land_in_the_live_parameters(self, sources_cfg: dict, tmp_path: Path) -> None:
        pretrained = _build(sources_cfg, _config(), seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")
        target = _build(sources_cfg, _config(), seed=1)

        _load(target, _pretrained(path, ("pool",)))

        pretrained_params = dict(pretrained.named_parameters())
        for name, param in target.named_parameters():
            if name.startswith("model.pool."):
                assert torch.equal(param, pretrained_params[name])

    def test_class_token_brings_its_type(self, sources_cfg: dict, tmp_path: Path) -> None:
        """`composer.cls` works between runs with other embedders and other sources, `composer` does not."""
        cfg = _model_config(add_cls=True)
        pretrained = _build(_with_objects_in(sources_cfg), _with_objects(cfg), seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")

        target_sources = copy.deepcopy(sources_cfg)
        target_sources["sources"][0]["name"] = "3L_Run2"
        target = _build(target_sources, cfg, seed=1)
        fresh = copy.deepcopy(target.state_dict())

        copied = _load(target, _pretrained(path, ("composer.cls",)))

        source, state = pretrained.state_dict(), target.state_dict()
        token, table = "model.composer.cls", "model.token_conditioning.modality_table.weight"
        assert [key for key in state if not torch.equal(state[key], fresh[key])] == [token, table]
        assert torch.equal(state[token], source[token])
        assert torch.equal(state[table][Composer.CLS_ID], source[table][Composer.CLS_ID])
        # the types of all other tokens stay as they are
        assert (state[table] != fresh[table]).any(dim=1).nonzero().tolist() == [[Composer.CLS_ID]]
        assert copied["composer.cls"] == state[token].numel() + state[table].shape[1]

    def test_unknown_block_raises(self, sources_cfg: dict, tmp_path: Path) -> None:
        pretrained = _build(sources_cfg, _config(), seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")
        target = _build(sources_cfg, _config(), seed=1)

        with pytest.raises(ValueError, match=r"not a block of the model.*main_encoder"):
            _load(target, _pretrained(path, ("encoder",)))

    def test_ensemble_checkpoint_raises(self, sources_cfg: dict, tmp_path: Path) -> None:
        pretrained = _build(sources_cfg, _config(), seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt", extra={"ensemble": {}})
        target = _build(sources_cfg, _config(), seed=1)

        with pytest.raises(ValueError, match="ensemble"):
            _load(target, _pretrained(path, ("pool",)))

    def test_architecture_mismatch_raises_naming_the_key(self, sources_cfg: dict, tmp_path: Path) -> None:
        pretrained = _build(sources_cfg, _config(), seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")

        deeper = _config()
        deeper["backbone"]["depth"] = 2
        target = _build(sources_cfg, deeper, seed=1)

        with pytest.raises(ValueError, match="depth: pretrained=1, current=2"):
            _load(target, _pretrained(path, ("pool",)))

    def test_ff_dropout_renumbers_the_block_so_it_must_match(self, sources_cfg: dict, tmp_path: Path) -> None:
        pretrained = _build(sources_cfg, _config(), seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")

        regularised = _config()
        regularised["backbone"]["attention"]["ff_dropout"] = 0.1
        target = _build(sources_cfg, regularised, seed=1)

        with pytest.raises(ValueError, match=r"ff_dropout: pretrained=0.0, current=0.1"):
            _load(target, _pretrained(path, ("main_encoder",)))

    def test_dropout_may_differ(self, sources_cfg: dict, tmp_path: Path) -> None:
        pretrained = _build(sources_cfg, _config(), seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")

        regularised = _config()
        regularised["backbone"]["attention"]["attn_dropout"] = 0.1
        regularised["backbone"]["attention"]["drop_path_rate"] = 0.1
        target = _build(sources_cfg, regularised, seed=1)

        _load(target, _pretrained(path, ("main_encoder",)))
        assert _all_equal(
            pretrained.state_dict(), target.state_dict(), _keys_under(target.state_dict(), "main_encoder")
        )

    def test_other_classes_are_fine_when_the_heads_stay_fresh(self, sources_cfg: dict, tmp_path: Path) -> None:
        pretrained = _build(sources_cfg, _config(), seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")
        target = _build(sources_cfg, _config(classes=_CLASSES[:3]), seed=1)

        _load(target, _pretrained(path, ("main_encoder", "pool", "query_combiner")))

        with pytest.raises(ValueError, match=r"fc_out.weight.*has shape"):
            _load(target, _pretrained(path, ("heads",)))

    def test_token_conditioning_needs_identical_modalities(self, sources_cfg: dict, tmp_path: Path) -> None:
        pretrained = _build(_with_objects_in(sources_cfg), _with_objects(_config()), seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")
        target = _build(sources_cfg, _config(), seed=1)

        with pytest.raises(ValueError, match=r"declaration order.*embedder_map"):
            _load(target, _pretrained(path, ("token_conditioning",)))

        same = _build(sources_cfg, _config(), seed=2)
        same_path = _save(same, tmp_path / "same.ckpt")
        _load(target, _pretrained(same_path, ("token_conditioning",)))
        assert _all_equal(
            same.state_dict(), target.state_dict(), _keys_under(target.state_dict(), "token_conditioning")
        )

    def test_pairwise_embedder_needs_identical_channels(self, sources_cfg: dict, tmp_path: Path) -> None:
        pretrained = _build(sources_cfg, _config(), seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")

        wider = _config()
        wider["backbone"]["particle_attention"]["modalities"][0]["quantities"].append("m_t")
        target = _build(sources_cfg, wider, seed=1)

        with pytest.raises(ValueError, match="pairwise channels differ"):
            _load(target, _pretrained(path, ("pairwise_embedder",)))

        same = _build(sources_cfg, _config(), seed=2)
        _load(same, _pretrained(path, ("pairwise_embedder",)))
        assert _all_equal(
            pretrained.state_dict(), same.state_dict(), _keys_under(same.state_dict(), "pairwise_embedder")
        )

    def test_pairwise_embedder_needs_the_same_momentum_unit(self, sources_cfg: dict, tmp_path: Path) -> None:
        """A checkpoint without `momentum_unit` was trained in GeV, a MeV run would change its pair masses."""
        pretrained = _build(sources_cfg, _config(), seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")

        mev = _config()
        mev["backbone"]["particle_attention"]["momentum_unit"] = "MeV"
        with pytest.raises(ValueError, match="`pairwise_embedder` needs momentum_unit 'gev'"):
            _load(_build(sources_cfg, mev, seed=1), _pretrained(path, ("pairwise_embedder",)))

        gev = _config()
        gev["backbone"]["particle_attention"]["momentum_unit"] = "GeV"
        _load(_build(sources_cfg, gev, seed=2), _pretrained(path, ("pairwise_embedder",)))


# ---------------------------------------------------------------------------
# Embedder map
# ---------------------------------------------------------------------------


class TestEmbedderMap:
    def test_fields_are_copied_by_name_with_the_modality_row(self, sources_cfg: dict, tmp_path: Path) -> None:
        pretrained = _build(_with_objects_in(sources_cfg), _with_objects(_config()), seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")
        target = _build(sources_cfg, _with_jets_like_objects(_config()), seed=1)
        before = {key: value.clone() for key, value in target.state_dict().items()}

        emap = EmbedderMap(target="jets", source="objects", fields={"jet_e": "jet_energy"})
        _load(target, _pretrained(path, ("main_encoder",), (emap,)))

        pretrained_state = pretrained.state_dict()
        target_state = target.state_dict()
        pretrained_head = "model.composer.embedders.objects.field_embed."
        target_head = "model.composer.embedders.jets.field_embed."

        # renamed and same-name fields, encoder and norm alike
        pairs = (("jet_e", "jet_energy"), ("jet_pt", "jet_pt"), ("jet_eta", "jet_eta"), ("jet_phi", "jet_phi"))
        for field, pretrained_field in pairs:
            for group, suffix in (("encoders", "weight"), ("encoders", "bias"), ("per_field_norm", "weight")):
                assert torch.equal(
                    target_state[f"{target_head}{group}.{field}.{suffix}"],
                    pretrained_state[f"{pretrained_head}{group}.{pretrained_field}.{suffix}"],
                )

        # the norm in front of the gates is shared, the field the pretrained model never had stays as it was
        assert torch.equal(
            target_state[f"{target_head}fuse.norm.weight"], pretrained_state[f"{pretrained_head}fuse.norm.weight"]
        )
        assert torch.equal(
            target_state[f"{target_head}encoders.jet_ftag_quantile.weight"],
            before[f"{target_head}encoders.jet_ftag_quantile.weight"],
        )

        # the modality row follows the name: `jets` is row 1 here, `objects` was row 0 in the pretrained
        table = "model.token_conditioning.modality_table.weight"
        target_composer = target.model.composer
        pretrained_composer = pretrained.model.composer
        assert isinstance(target_composer, Composer)
        assert isinstance(pretrained_composer, Composer)
        assert target_composer.modality_registry["jets"] == 1
        assert pretrained_composer.modality_registry["objects"] == 0
        assert torch.equal(target_state[table][1], pretrained_state[table][0])
        assert torch.equal(target_state[table][0], before[table][0])
        assert not torch.equal(target_state[table][1], before[table][1])

    @pytest.mark.parametrize(("fuse", "gate", "n_rows"), [("gated_sum", "gate", 1), ("auto_gate", "gate_out", 8)])
    def test_the_gates_go_with_their_field(
        self, sources_cfg: dict, tmp_path: Path, fuse: str, gate: str, n_rows: int
    ) -> None:
        """The gates are rows of one matrix, and the target has its fields in another order and one more."""
        pretrained = _build(_with_objects_in(sources_cfg), _with_objects(_config(), fuse), seed=0)
        gate = f"field_embed.fuse.{gate}"
        old = pretrained.model.get_submodule(f"composer.embedders.objects.{gate}")
        assert isinstance(old, torch.nn.Linear)
        torch.nn.init.normal_(old.weight)
        torch.nn.init.normal_(old.bias)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")

        cfg = _with_jets_like_objects(_config())
        cfg["embedders"]["jets"]["fuse"] = fuse
        cfg["embedders"]["jets"]["fields"].reverse()
        target = _build(sources_cfg, cfg, seed=1)
        emap = EmbedderMap(target="jets", source="objects", fields={"jet_e": "jet_energy"})
        _load(target, _pretrained(path, (), (emap,)))

        new = target.model.get_submodule(f"composer.embedders.jets.{gate}")
        assert isinstance(new, torch.nn.Linear)
        # jet_phi, jet_eta, jet_pt and jet_e are the fields 3, 2, 1 and 0 of the pretrained embedder
        for field, pretrained_field in ((1, 3), (2, 2), (3, 1), (4, 0)):
            for row in range(n_rows):
                new_row, old_row = field * n_rows + row, pretrained_field * n_rows + row
                assert torch.equal(new.weight[new_row], old.weight[old_row])
                assert torch.equal(new.bias[new_row], old.bias[old_row])

        # the gates of the field that the pretrained model never had start at 1
        assert not new.weight[:n_rows].any() and not new.bias[:n_rows].any()

    def test_cat_needs_the_same_fields(self, sources_cfg: dict, tmp_path: Path) -> None:
        """Its projection has a block of columns for each field, in the order of the fields."""
        pretrained = _build(_with_objects_in(sources_cfg), _with_objects(_config(), "cat"), seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")
        emap = EmbedderMap(
            target="jets", source="objects", fields={"jet_e": "jet_energy", "jet_ftag_quantile": "jet_mass"}
        )

        cfg = _with_jets_like_objects(_config())
        cfg["embedders"]["jets"]["fuse"] = "cat"
        cfg["embedders"]["jets"]["fields"][4]["transform"] = "log1p"
        _load(_build(sources_cfg, cfg, seed=1), _pretrained(path, (), (emap,)))

        cfg["embedders"]["jets"]["fields"].reverse()
        with pytest.raises(ValueError, match="needs the fields of the pretrained embedder in the same order"):
            _load(_build(sources_cfg, cfg, seed=1), _pretrained(path, (), (emap,)))

    def test_field_declared_differently_raises(self, sources_cfg: dict, tmp_path: Path) -> None:
        pretrained = _build(_with_objects_in(sources_cfg), _with_objects(_config()), seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")
        emap = EmbedderMap(target="jets", source="objects", fields={"jet_e": "jet_energy"})

        learned = _with_jets_like_objects(_config())
        learned["embedders"]["jets"]["fields"][1]["encoder"] = "fourier"
        with pytest.raises(ValueError, match="like the pretrained field"):
            _load(_build(sources_cfg, learned, seed=1), _pretrained(path, (), (emap,)))

        periodic = _with_jets_like_objects(_config())
        periodic["embedders"]["jets"]["fields"][1]["transform"] = "periodic"
        wrong_shape = _build(sources_cfg, periodic, seed=1)
        with pytest.raises(ValueError, match=r"jet_pt.weight.*has shape"):
            _load(wrong_shape, _pretrained(path, (), (emap,)))

    @pytest.mark.parametrize("names", [("2L_Run2", "2L_Run3"), ("new_A", "new_B")])
    def test_quantile_bins_stay_those_of_the_run(
        self, tthcc_2l: ttHcc2L, tmp_path: Path, names: tuple[str, str]
    ) -> None:
        """The learned weights are copied, the bins fitted to the data of a source are not, whatever its name."""
        cfg = _with_fitted_jets(_config())
        pretrained = _build(_fitted_sources(tthcc_2l, tmp_path / "old", max_pt=100.0), cfg, seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")
        target = _build(_fitted_sources(tthcc_2l, tmp_path / "new", names, max_pt=700.0), cfg, seed=1)

        _load(target, _pretrained(path, (), (EmbedderMap("jets", "jets", {}),)))

        head = "model.composer.embedders.jets.field_embed.encoders.jet_pt."
        state = target.state_dict()
        assert torch.equal(state[f"{head}projection.weight"], pretrained.state_dict()[f"{head}projection.weight"])
        assert state[f"{head}layers.{names[0]}._finite_bins"][-1] == 700.0
        assert state[f"{head}layers.{names[1]}._finite_bins"][-1] == 1400.0

    def test_another_number_of_quantile_bins_raises(self, tthcc_2l: ttHcc2L, tmp_path: Path) -> None:
        cfg = _with_fitted_jets(_config())
        pretrained = _build(_fitted_sources(tthcc_2l, tmp_path / "old", n_bins=8), cfg, seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")
        target = _build(_fitted_sources(tthcc_2l, tmp_path / "new", n_bins=16), cfg, seed=1)

        with pytest.raises(ValueError, match=r"jet_pt.projection.weight.*has shape"):
            _load(target, _pretrained(path, (), (EmbedderMap("jets", "jets", {}),)))

    @pytest.mark.parametrize("categories", [(0, 1, 2), (0, 1, 2, 3, 4)])
    def test_table_rows_are_copied_by_category(
        self, tthcc_2l: ttHcc2L, tmp_path: Path, caplog: pytest.LogCaptureFixture, categories: tuple[int, ...]
    ) -> None:
        """Row 0 stands for 1 in the pretrained model and for 0 here, a category the checkpoint lacks starts fresh."""
        cfg = _with_fitted_jets(_config())
        pretrained = _build(_fitted_sources(tthcc_2l, tmp_path / "old", categories=(1, 2, 3)), cfg, seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")
        target = _build(_fitted_sources(tthcc_2l, tmp_path / "new", categories=categories), cfg, seed=1)

        key = "model.composer.embedders.jets.field_embed.encoders.jet_ftag_quantile.table.weight"
        fresh = target.state_dict()[key].clone()
        with caplog.at_level(logging.INFO):
            _load(target, _pretrained(path, (), (EmbedderMap("jets", "jets", {}),)))

        old = pretrained.state_dict()[key]
        new = target.state_dict()[key]
        for row, category in enumerate(categories):
            expected = old[category - 1] if category in (1, 2, 3) else fresh[row]
            assert torch.equal(new[row], expected)

        assert torch.equal(new[-1], old[-1])  # the row of the invalid values
        assert "jet_ftag_quantile=0" in caplog.text

    def test_unknown_modalities_raise(self, sources_cfg: dict, tmp_path: Path) -> None:
        pretrained = _build(_with_objects_in(sources_cfg), _with_objects(_config()), seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")
        target = _build(sources_cfg, _with_jets_like_objects(_config()), seed=1)

        with pytest.raises(ValueError, match="pretrained checkpoint has no embedder 'tracks'"):
            _load(target, _pretrained(path, (), (EmbedderMap("jets", "tracks", {}),)))

        with pytest.raises(ValueError, match="model has no embedder 'tracks'"):
            _load(target, _pretrained(path, (), (EmbedderMap("tracks", "objects", {}),)))

    def test_composer_in_transfer_with_a_map_raises(self, sources_cfg: dict, tmp_path: Path) -> None:
        pretrained = _build(sources_cfg, _config(), seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")
        target = _build(sources_cfg, _config(), seed=1)

        with pytest.raises(ValueError, match="Copy embedders through the map"):
            _load(target, _pretrained(path, ("composer",), (EmbedderMap("jets", "jets", {}),)))


# ---------------------------------------------------------------------------
# Architecture from the pretrained checkpoint
# ---------------------------------------------------------------------------


class TestApplyArchitecture:
    def test_shape_keys_follow_the_checkpoint_and_free_keys_stay(
        self, sources_cfg: dict, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        pretrained = _build(sources_cfg, _config(), seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")

        cfg = _config()
        cfg["backbone"]["depth"] = 2
        cfg["backbone"]["attention"]["dim_head"] = 4
        cfg["backbone"]["attention"]["ff_dropout"] = 0.1
        cfg["backbone"]["attention"]["attn_dropout"] = 0.2
        cfg["backbone"]["attention"]["drop_path_rate"] = 0.1
        cfg["backbone"]["compile_kwargs"] = {"fullgraph": True}
        cfg["backbone"]["source_conditioning_mode"] = None
        cfg["backbone"]["particle_attention"]["modalities"][0]["quantities"].append("m_t")
        config = _configuration(cfg)

        with caplog.at_level(logging.INFO):
            PretrainedCheckpoint.load(_pretrained(path, ("main_encoder",))).apply_architecture(config)

        backbone = _backbone(config)
        assert backbone["depth"] == 1
        assert backbone["attention"]["dim_head"] == 8
        assert backbone["attention"]["ff_dropout"] == 0.0
        assert backbone["attention"]["attn_dropout"] == 0.2
        assert backbone["attention"]["drop_path_rate"] == 0.1
        assert backbone["compile_kwargs"] == {"fullgraph": True}
        assert backbone["source_conditioning_mode"] is None
        assert backbone["particle_attention"] == cfg["backbone"]["particle_attention"]
        assert "embedding_dim" not in config.backbone_config
        assert "depth: 2 -> 1" in caplog.text
        assert "attn_dropout" not in caplog.text

        target = _build(sources_cfg, _unified(config), seed=1)
        _load(target, _pretrained(path, ("main_encoder",)))

    def test_identical_architecture_logs_nothing(
        self, sources_cfg: dict, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        pretrained = _build(sources_cfg, _config(), seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")
        config = _configuration(_config())

        with caplog.at_level(logging.INFO):
            PretrainedCheckpoint.load(_pretrained(path, ("main_encoder",))).apply_architecture(config)

        assert "Pretrained architecture" not in caplog.text
        assert _backbone(config) == _config()["backbone"]

    def test_other_backbone_class_raises(self, sources_cfg: dict, tmp_path: Path) -> None:
        pretrained = _build(sources_cfg, _config(), seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")
        cfg = _config()
        cfg["backbone"]["model"] = "DeepSets"

        with pytest.raises(ValueError, match=r"Set `backbone.model`"):
            PretrainedCheckpoint.load(_pretrained(path, ("main_encoder",))).apply_architecture(_configuration(cfg))

    def test_top_level_embedding_dim_follows_the_checkpoint(self, sources_cfg: dict, tmp_path: Path) -> None:
        pretrained = _build(sources_cfg, _config(), seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")

        wide = _config()
        wide["backbone"]["attention"]["embedding_dim"] = 32
        config = _configuration(wide, embedding_dim=32)

        PretrainedCheckpoint.load(_pretrained(path, ("main_encoder",))).apply_architecture(config)

        assert config.backbone_config.embedding_dim == 16
        assert config.to_unified().composer.dim == 16
        target = _build(sources_cfg, _unified(config), seed=1)
        _load(target, _pretrained(path, ("main_encoder",)))

    def test_pairwise_transfer_brings_the_pairwise_net(self, sources_cfg: dict, tmp_path: Path) -> None:
        pretrained_cfg = _config()
        pretrained_cfg["backbone"]["particle_attention"]["log_kind"] = "log"
        pretrained_cfg["backbone"]["particle_attention"]["pairwise_embedder"] = {"depth": 1, "mult": 1, "dropout": 0.1}
        pretrained = _build(sources_cfg, pretrained_cfg, seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")

        cfg = _config()
        cfg["backbone"]["particle_attention"]["pairwise_embedder"] = {
            "depth": 2,
            "dropout": 0.0,
            "zero_init_head": True,
        }

        config = _configuration(cfg)
        PretrainedCheckpoint.load(_pretrained(path, ("pairwise_embedder",))).apply_architecture(config)
        particle_attention = _backbone(config)["particle_attention"]
        assert particle_attention["log_kind"] == "log"
        assert particle_attention["pairwise_embedder"] == {
            "depth": 1,
            "mult": 1,
            "dropout": 0.1,
            "zero_init_head": True,
        }
        assert particle_attention["modalities"] == cfg["backbone"]["particle_attention"]["modalities"]
        target = _build(sources_cfg, _unified(config), seed=1)
        _load(target, _pretrained(path, ("pairwise_embedder",)))

        untouched = _configuration(cfg)
        PretrainedCheckpoint.load(_pretrained(path, ("main_encoder",))).apply_architecture(untouched)
        assert _backbone(untouched)["particle_attention"] == cfg["backbone"]["particle_attention"]

    def test_mapped_embedder_takes_the_fuse_of_the_checkpoint(self, sources_cfg: dict, tmp_path: Path) -> None:
        pretrained = _build(_with_objects_in(sources_cfg), _with_objects(_config()), seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")

        cfg = _with_jets_like_objects(_config())
        cfg["embedders"]["jets"]["fuse"] = "cat"
        config = _configuration(cfg)

        emap = EmbedderMap(target="jets", source="objects", fields={"jet_e": "jet_energy"})
        PretrainedCheckpoint.load(_pretrained(path, ("main_encoder",), (emap,))).apply_architecture(config)

        jets = OmegaConf.to_container(config.features_config.embedders.jets, resolve=True)
        assert isinstance(jets, dict)
        assert jets["fuse"] == "gated_sum"
        assert jets["kind"] == "particle"
        assert jets["fields"] == cfg["embedders"]["jets"]["fields"]
        electrons = OmegaConf.to_container(config.features_config.embedders.electrons, resolve=True)
        assert electrons == cfg["embedders"]["electrons"]

        target = _build(sources_cfg, _unified(config), seed=1)
        _load(target, _pretrained(path, ("main_encoder",), (emap,)))

        with pytest.raises(ValueError, match="pretrained checkpoint has no embedder 'tracks'"):
            PretrainedCheckpoint.load(_pretrained(path, (), (EmbedderMap("jets", "tracks", {}),))).apply_architecture(
                _configuration(cfg)
            )

        with pytest.raises(ValueError, match="config has no embedder 'tracks'"):
            PretrainedCheckpoint.load(
                _pretrained(path, (), (EmbedderMap("tracks", "objects", {}),))
            ).apply_architecture(_configuration(cfg))


# ---------------------------------------------------------------------------
# zero_init_head
# ---------------------------------------------------------------------------


def test_zero_init_head_makes_the_pair_bias_silent(sources_cfg: dict) -> None:
    cfg = _config()
    cfg["backbone"]["particle_attention"]["pairwise_embedder"] = {"zero_init_head": True}
    module = _build(sources_cfg, cfg, seed=0)

    pairwise_embedder = module.model.pairwise_embedder
    assert isinstance(pairwise_embedder, PairwiseFeaturesEmbedder)
    heads = pairwise_embedder.head_projs
    assert len(heads) == 1
    for head in heads:
        assert isinstance(head, torch.nn.Linear)
        assert torch.all(head.weight == 0.0)
        assert torch.all(head.bias == 0.0)

    default = _build(sources_cfg, _config(), seed=0)
    default_embedder = default.model.pairwise_embedder
    assert isinstance(default_embedder, PairwiseFeaturesEmbedder)
    default_head = default_embedder.head_projs[0]
    assert isinstance(default_head, torch.nn.Linear)
    assert not torch.all(default_head.weight == 0.0)


@pytest.mark.parametrize("is_ensemble", [False, True])
def test_a_checkpoint_that_lacks_a_weight_does_not_load(sources_cfg: dict, tmp_path: Path, is_ensemble: bool) -> None:
    """A network whose code has gained a weight since its training is refused, not run with that weight untrained."""
    module = _build(sources_cfg, _config(), seed=0)
    extra: dict[str, Any] = {}
    module.on_save_checkpoint(extra)
    state = module.state_dict()
    if is_ensemble:
        state = CheckpointEnsemble([module.model]).state_dict()
        extra["ensemble"] = {"mode": "mean_prob", "members": ["whole.ckpt"]}

    loaded = load_checkpoint(_save(module, tmp_path / "whole.ckpt", {**extra, "state_dict": state}))
    loaded_state = loaded.model.state_dict() if is_ensemble else loaded.state_dict()
    key = next(key for key in state if "main_encoder" in key)
    assert torch.equal(loaded_state[key], state[key])

    del state[key]
    path = _save(module, tmp_path / "old.ckpt", {**extra, "state_dict": state})
    with pytest.raises(RuntimeError, match=re.escape(key)):
        load_checkpoint(path)
