"""End-to-end finetune through the `seesawml train` runner (CPU, no DDP).

Trains a pretrained model for one step, seeds a second model from it through
`backbone_config.pretrained` with a frozen trunk and a mapped embedder, then
resumes that run. Mirrors `test_e2e_pipeline.py`, which covers the plain
pipeline stages.
"""

import argparse
import copy
from pathlib import Path
from typing import Any

import pytest
import torch
from conftest import ttHcc2L
from omegaconf import DictConfig, OmegaConf
from seesawml.training.train import _train_run

from tests.training.test_e2e_pipeline import _experiment_cfg
from tests.training.test_pretrained import _FIELD_FUSER, _config, _with_jets_like_objects, _with_objects
from tests.training.test_tthcc_signal_training import _CLASSES, _sources_config

# the test data has no fields of whole jets, so these event fields take the place of the `objects` fields
_OBJECT_FIELDS = {"jet_energy": "met", "jet_pt": "mll", "jet_eta": "nbjets", "jet_phi": "metphi", "jet_mass": "ncjets"}


def _training(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    training: dict[str, Any] = {
        "loss": {"loss_name": "ce"},
        "optimizer": {"optimizer_name": "AdamW", "optimizer_params": {"lr": 1.0e-3, "weight_decay": 1.0e-4}},
        "max_epochs": 1,
        "monitor": "val_metrics/loss",
        "monitor_mode": "min",
        "early_stop_patience": None,
        "save_top_k": 1,
        "save_weights_only": False,
    }
    if extra is not None:
        training.update(copy.deepcopy(extra))

    return {"training": training}


def _full_cfg(
    root_data_dir: Path,
    model_cfg: dict[str, Any],
    run_name: str,
    training_extra: dict[str, Any] | None = None,
    pretrained: dict[str, Any] | None = None,
    checkpoint: dict[str, Any] | None = None,
) -> DictConfig:
    backbone_block: dict[str, Any] = {
        "backbone": model_cfg["backbone"],
        "checkpoint": checkpoint or {"save_path": None, "load": None, "continue_training": False},
    }
    if pretrained is not None:
        backbone_block["pretrained"] = pretrained

    # the list of the sources holds references to their blocks, as in the configs of the analyses
    dataset_cfg = _sources_config(root_data_dir, batch_size=8)
    blocks = {f"source_{source['name']}": source for source in dataset_cfg["sources"]}
    dataset_cfg |= blocks | {"sources": [f"${{dataset_config.{key}}}" for key in blocks]}

    cfg = {
        "experiment_config": _experiment_cfg(max_epochs=1, run_name=run_name),
        "dataset_config": dataset_cfg,
        "backbone_config": backbone_block,
        "features_config": {
            "embedders": model_cfg["embedders"],
            "composer": model_cfg["composer"],
            "stream_fuser": model_cfg["stream_fuser"],
        },
        "tasks_config": {"tasks": model_cfg["tasks"], "classes": list(_CLASSES)},
        "trackers_config": {"trackers": None},
        "training_config": _training(training_extra),
    }
    return OmegaConf.create(cfg)


def _pretrained_cfg(root_data_dir: Path) -> DictConfig:
    """The training of the pretrained model, with the `objects` embedder declared first."""
    model_cfg = _with_objects(_config())
    for field in model_cfg["embedders"]["objects"]["fields"]:
        field["name"] = _OBJECT_FIELDS[field["name"]]

    cfg = _full_cfg(root_data_dir, model_cfg, run_name="pretrained")
    for source in cfg.dataset_config.sources:
        source.collate.modalities.objects = list(_OBJECT_FIELDS.values())

    return cfg


def _latest_ckpt(ckpt_dir: Path) -> Path:
    ckpts = sorted(ckpt_dir.glob("*.ckpt"))
    assert ckpts, f"no .ckpt files under {ckpt_dir}"
    last = ckpt_dir / "last.ckpt"
    return last if last.is_file() else ckpts[-1]


def _state(path: Path) -> dict[str, torch.Tensor]:
    return torch.load(path, map_location="cpu", weights_only=False)["state_dict"]


def _equal_under(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor], prefix: str) -> bool:
    keys = [key for key in a if key.startswith(prefix)]
    assert keys
    for key in keys:
        if not torch.equal(a[key], b[key]):
            return False

    return True


def test_finetune_train_resume_and_guard(
    tthcc_2l: ttHcc2L,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_root = tmp_path_factory.mktemp("finetune_outputs")
    results_dir = out_root / "results"
    models_dir = out_root / "models"
    logs_dir = out_root / "logs"
    data_dir = out_root / "data"
    for d in (results_dir, models_dir, logs_dir, data_dir):
        d.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("ANALYSIS_ML_RESULTS_DIR", str(results_dir))
    monkeypatch.setenv("ANALYSIS_ML_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("ANALYSIS_ML_LOGS_DIR", str(logs_dir))
    monkeypatch.setenv("ANALYSIS_ML_DATA_DIR", str(data_dir))
    monkeypatch.setenv("ANALYSIS_ML_USE_TMP", "0")

    root_data_dir = Path(tthcc_2l.root_data_dir)
    args = argparse.Namespace(resume=False)

    # 1. the pretrained model, plain training
    _train_run(_pretrained_cfg(root_data_dir), args)
    pretrained_ckpt = _latest_ckpt(models_dir / "checkpoints" / "pretrained")
    pretrained_state = _state(pretrained_ckpt)

    # 2. the finetune run: other embedder order, `jets` reusing `objects`, one more pairwise channel, frozen trunk
    target_cfg = _with_jets_like_objects(_config())
    target_cfg["backbone"]["particle_attention"]["modalities"][0]["quantities"].append("m_t")
    target_cfg["backbone"]["particle_attention"]["pairwise_embedder"] = {"zero_init_head": True}
    # the architecture is read from the pretrained checkpoint, so these deliberate mismatches must not matter
    target_cfg["backbone"]["depth"] = 2
    target_cfg["backbone"]["attention"]["ff_dropout"] = 0.1
    target_cfg["embedders"]["jets"]["field_fuser"] = {**_FIELD_FUSER, "dropout": 0.1}

    pretrained = {
        "path": str(pretrained_ckpt),
        "transfer": ["main_encoder", "pool", "query_combiner"],
        "embedder_map": {
            "jets": {
                "from": "objects",
                "fields": {"jet_e": "met", "jet_pt": "mll", "jet_eta": "nbjets", "jet_phi": "metphi"},
            }
        },
    }
    finetune_training = {
        "optimizer": {"optimizer_name": "AdamW", "optimizer_params": {"lr": 1.0e-3, "no_decay_1d": True}},
        "scheduler": {
            "scheduler_name": "OneCycleLRWithTail",
            "interval": "step",
            "scheduler_params": {"max_lr": 1.0e-3, "total_steps": 100},
        },
        "finetune": {
            "freeze": ["main_encoder", "pool", "query_combiner"],
            "unfreeze_after_steps": 1000,
            "lr_scales": {"composer.embedders.jets": 0.3},
        },
    }
    _train_run(
        _full_cfg(
            root_data_dir, target_cfg, run_name="finetune", training_extra=finetune_training, pretrained=pretrained
        ),
        args,
    )

    ckpt_dir = models_dir / "checkpoints" / "finetune"
    finetune_ckpt = _latest_ckpt(ckpt_dir)
    blob = torch.load(finetune_ckpt, map_location="cpu", weights_only=False)
    assert "pretrained" not in blob["hyper_parameters"]["model_conf"]

    # the architecture followed the pretrained checkpoint: in the written config and in the checkpoint's own config
    written = OmegaConf.load(ckpt_dir / "config.yaml")
    assert written.backbone_config.backbone.depth == 1
    assert written.backbone_config.backbone.attention.ff_dropout == 0.0
    assert OmegaConf.to_container(written.features_config.embedders.jets.field_fuser) == _FIELD_FUSER
    assert "embedding_dim" not in written.backbone_config
    assert blob["hyper_parameters"]["model_conf"]["backbone"]["depth"] == 1

    state = blob["state_dict"]
    # the frozen trunk did not move, the fresh head did
    for block in ("model.main_encoder.", "model.pool.", "model.query_combiner."):
        assert _equal_under(pretrained_state, state, block)

    assert not _equal_under(pretrained_state, state, "model.heads.")
    # the mapped row and encoder came along, and were free to move at their scale
    assert state["model.composer.embedders.jets.field_embed.encoders.jet_e.weight"].shape == (
        pretrained_state["model.composer.embedders.objects.field_embed.encoders.met.weight"].shape
    )

    # 3. resuming the finetune run keeps `pretrained` in the config and does not apply it again
    resume = {"save_path": str(ckpt_dir), "load": finetune_ckpt.name, "continue_training": True}
    _train_run(
        _full_cfg(
            root_data_dir,
            target_cfg,
            run_name="finetune",
            training_extra=finetune_training,
            pretrained=pretrained,
            checkpoint=resume,
        ),
        args,
    )
    assert OmegaConf.load(ckpt_dir / "config.yaml").backbone_config.backbone.depth == 1

    # 4. a weights-only load together with `pretrained` is a mistake
    weights_only = {"save_path": str(ckpt_dir), "load": finetune_ckpt.name, "continue_training": False}
    with pytest.raises(ValueError, match="both set"):
        _train_run(
            _full_cfg(
                root_data_dir,
                target_cfg,
                run_name="finetune",
                training_extra=finetune_training,
                pretrained=pretrained,
                checkpoint=weights_only,
            ),
            args,
        )
