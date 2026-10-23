"""Tests for the pretrained weight transfer: block copies, embedder maps, and the guards that refuse a silent mismatch."""

import copy
import logging
from pathlib import Path
from typing import Any

import pytest
import torch
from conftest import ttHcc2L
from omegaconf import OmegaConf
from seesawml.configuration import Configuration
from seesawml.models.attention.particle_attention.pairwise_features import PairwiseFeaturesEmbedder
from seesawml.models.embeddings.composer import Composer
from seesawml.training.pretrained import EmbedderMap, PretrainedCheckpoint, PretrainedConfig
from seesawml.training.unified import UnifiedLightningModule, build_unified_module

from tests.training.test_tthcc_signal_training import _CLASSES, _model_config, _sources_config

_FIELD_FUSER = {"fuse": "sum", "activation": "SwiGLU", "mult": 1, "depth": 1, "norm_type": "RMSNorm"}

# a jet-level event token of the pretrained model (like JetClass's `events`), declared first so its modality row
# differs from the target's `jets`; being a side token it is simply absent from the ttHcc2L batches
_OBJECTS = {
    "kind": "event",
    "n_tokens": 1,
    "per_field_norm": True,
    "field_fuser": _FIELD_FUSER,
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


def _with_objects(cfg: dict[str, Any]) -> dict[str, Any]:
    """The pretrained model: an extra jet-level event embedder declared before every other modality."""
    pretrained = copy.deepcopy(cfg)
    pretrained["embedders"] = {"objects": copy.deepcopy(_OBJECTS), **pretrained["embedders"]}
    return pretrained


def _with_jets_like_objects(cfg: dict[str, Any], per_field_norm: bool = True) -> dict[str, Any]:
    """The target: `jets` declared like the pretrained `objects`, plus one field the pretrained model never had."""
    target = copy.deepcopy(cfg)
    jets = target["embedders"]["jets"]
    jets["per_field_norm"] = per_field_norm
    jets["field_fuser"] = _FIELD_FUSER
    jets["fields"] = [
        {"name": "jet_e", "kind": "continuous", "transform": "log1p"},
        {"name": "jet_pt", "kind": "continuous", "transform": "log1p"},
        {"name": "jet_eta", "kind": "continuous", "transform": "none"},
        {"name": "jet_phi", "kind": "continuous", "transform": "periodic"},
        {"name": "jet_ftag_quantile", "kind": "continuous", "transform": "none"},
    ]
    return target


def _build(sources_cfg: dict, cfg: dict[str, Any], seed: int) -> UnifiedLightningModule:
    torch.manual_seed(seed)
    return build_unified_module(
        OmegaConf.create(cfg),
        sources_cfg,
        dataset_conf=OmegaConf.create({}),
        shared_task_kwargs={"classes": _CLASSES},
    )


def _save(module: UnifiedLightningModule, path: Path, extra: dict[str, Any] | None = None) -> str:
    blob: dict[str, Any] = {
        "state_dict": module.state_dict(),
        "hyper_parameters": {"model_conf": module.model_conf, "sources_conf": module.sources_conf, "dataset_conf": {}},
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
        pretrained = _build(sources_cfg, _with_objects(_config()), seed=0)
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
        pretrained = _build(sources_cfg, _with_objects(_config()), seed=0)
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

        # the fuser is shared, the field the pretrained model never had stays as it was
        fuser_keys = [key for key in target_state if key.startswith(f"{target_head}field_fuser_net.")]
        assert fuser_keys
        for key in fuser_keys:
            assert torch.equal(target_state[key], pretrained_state[key.replace(target_head, pretrained_head)])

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

    def test_field_declared_differently_raises(self, sources_cfg: dict, tmp_path: Path) -> None:
        pretrained = _build(sources_cfg, _with_objects(_config()), seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")
        emap = EmbedderMap(target="jets", source="objects", fields={"jet_e": "jet_energy"})

        no_norm = _build(sources_cfg, _with_jets_like_objects(_config(), per_field_norm=False), seed=1)
        with pytest.raises(ValueError, match="like the pretrained field"):
            _load(no_norm, _pretrained(path, (), (emap,)))

        periodic = _with_jets_like_objects(_config())
        periodic["embedders"]["jets"]["fields"][1]["transform"] = "periodic"
        wrong_shape = _build(sources_cfg, periodic, seed=1)
        with pytest.raises(ValueError, match=r"jet_pt.weight.*has shape"):
            _load(wrong_shape, _pretrained(path, (), (emap,)))

    def test_unknown_modalities_raise(self, sources_cfg: dict, tmp_path: Path) -> None:
        pretrained = _build(sources_cfg, _with_objects(_config()), seed=0)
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

    def test_mapped_embedder_takes_the_checkpoint_fuser_settings(self, sources_cfg: dict, tmp_path: Path) -> None:
        pretrained = _build(sources_cfg, _with_objects(_config()), seed=0)
        path = _save(pretrained, tmp_path / "pretrained.ckpt")

        cfg = _with_jets_like_objects(_config(), per_field_norm=False)
        cfg["embedders"]["jets"]["field_fuser"] = {**_FIELD_FUSER, "dropout": 0.1}
        cfg["embedders"]["jets"]["fuse_norm_type"] = "RMSNorm"
        config = _configuration(cfg)

        emap = EmbedderMap(target="jets", source="objects", fields={"jet_e": "jet_energy"})
        PretrainedCheckpoint.load(_pretrained(path, ("main_encoder",), (emap,))).apply_architecture(config)

        jets = OmegaConf.to_container(config.features_config.embedders.jets, resolve=True)
        assert isinstance(jets, dict)
        assert jets["per_field_norm"] is True
        assert jets["field_fuser"] == _FIELD_FUSER
        assert "fuse_norm_type" not in jets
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
