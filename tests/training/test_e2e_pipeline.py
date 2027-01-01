"""End-to-end CLI pipeline test (no DDP).

Drives every training-side `seesawml <stage>` command runner programmatically
in production order, on the `ttHcc2L` fixture, with `accelerator='cpu',
devices=1`.

Pipeline:

    1. quantiles     (PLE bins, skipped if no quantile_piecewise fields)
    2. scale         (NN scalers fitted)
    3. weights       (class-weight pickles)
    4. train         (Lightning fit, ckpt produced)
    5. validate      (reload ckpt, val pass)
    6. test          (reload ckpt, test pass)
    7. onnx_export   (.onnx + metadata)
    8. ONNX load     (onnxruntime session + metadata sanity check)

`convert` (ROOT -> HDF5) is covered separately by
`tests/dataset/test_tthcc_signal_converter.py`.

The test reuses the model + sources fixtures from `test_tthcc_signal_training`
so we don't redeclare a 200-line model config here. Where a stage's contract
guarantees an on-disk artifact, we assert it exists; where the stage is a
no-op for the chosen config (e.g. quantiles with no `quantile_piecewise`
fields), we only assert "ran without exception".
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import pytest
from conftest import ttHcc2L
from omegaconf import DictConfig, OmegaConf

# Import the existing in-memory fixtures verbatim - they're the canonical
# minimal-but-realistic model + sources spec used by every training test.
from tests.models.test_categorical import PerSourceCategoricalEmbedding  # noqa: F401 (force seesawml import)
from tests.training.test_tthcc_signal_training import (
    _CLASSES,
    _model_config,
    _sources_config,
)

# ---------------------------------------------------------------------------
# Config builders
# ---------------------------------------------------------------------------


def _experiment_cfg(*, max_epochs: int = 1, run_name: str = "e2e") -> dict[str, Any]:
    """Minimal experiment block. CPU-only, single-device -> no DDP strategy."""
    return {
        "experiment_name": "e2e_pipeline",
        "run_name": run_name,
        "seed": 0,
        "accelerator": "cpu",
        "devices": 1,
        "precision": "32-true",
        "float32_matmul_precision": "high",
        "check_eval_n_epoch": 1,
        "log_every_n_steps": 1,
        "num_sanity_val_steps": 0,
        "refresh_rate": 0,
        # These three keep runtime bounded on the tiny ttHcc2L fixture.
        "limit_train_batches": 2,
        "limit_val_batches": 1,
        "profiler": None,
    }


def _training_cfg(max_epochs: int = 1) -> dict[str, Any]:
    """`training_config.training` block consumed by `_build_trainer`."""
    return {
        "training": {
            "loss": {"loss_name": "ce"},
            "optimizer": {
                "optimizer_name": "AdamW",
                "optimizer_params": {"lr": 1.0e-3, "weight_decay": 1.0e-4},
            },
            "max_epochs": max_epochs,
            "monitor": "val_metrics/loss",
            "monitor_mode": "min",
            "early_stop_patience": None,
            "save_top_k": 1,
            "save_weights_only": False,
        }
    }


def _full_cfg(
    *,
    root_data_dir: Path,
    scaler_save_path: str,
    max_epochs: int = 1,
    run_name: str = "e2e",
    checkpoint_load: str | None = None,
    checkpoint_save_path: str | None = None,
    inference_block: dict[str, Any] | None = None,
) -> DictConfig:
    """Build the full Hydra-style DictConfig with all 8 groups.

    The model side (composer / embedders / stream_fuser / backbone / tasks) is
    pulled from `_model_config()`; the data side is pulled from
    `_sources_config()`. We extend the per-source feature_scaling so that
    `scale` and `quantiles` runners have something to do, AND attach
    `weights_calc` so the `weights` runner can fit class weights.
    """
    model_cfg = _model_config()
    src_cfg = _sources_config(root_data_dir, batch_size=8, scaler_path=scaler_save_path)

    # one field for every kind of fit, all others are raw
    for modality, name, fit in (
        ("jets", "jet_pt", {"transform": "quantile_piecewise"}),
        ("events", "met", {"transform": "standard"}),
        ("jets", "jet_e", {"transform": "log_standard"}),
        ("jets", "jet_eta", {"transform": "asinh_standard", "asinh_scale": 0.5}),
        ("events", "nbjets", {"kind": "categorical"}),
    ):
        (field,) = [f for f in model_cfg["embedders"][modality]["fields"] if f["name"] == name]
        field.update(fit)

    # the second source has no muons and lacks a field of the jets
    lean = src_cfg["sources"][1]
    del lean["collate"]["modalities"]["muons"]
    lean["collate"]["modalities"]["jets"].remove("jet_ftag_quantile")
    del lean["processors"]["start_graph"]["ScaleBranchProcessor"]["scale_dct"]["mu_pt"]

    for source in src_cfg["sources"]:
        source["feature_scaling"].update({"categ_scaler_type": "categorical", "quantile_bins": 8, "n_max": 256})

    # weights_calc block: required by `_weights_run`.
    src_cfg["weights_calc"] = {"labels": list(_CLASSES), "class": True, "mc": False}

    backbone_block = {
        "backbone": model_cfg["backbone"],
        "checkpoint": {
            # `setup_dirs` only fills save_path when it's None. For validate /
            # test / onnx-export we need it set BEFORE `resolve_load_path` runs
            # (which happens before setup_dirs in `_validate_or_test_run`).
            "save_path": checkpoint_save_path,
            "load": checkpoint_load,
            "continue_training": False,
        },
    }
    if inference_block is not None:
        backbone_block["inference"] = inference_block

    features_block = {
        "embedders": model_cfg["embedders"],
        "composer": model_cfg["composer"],
        "stream_fuser": model_cfg["stream_fuser"],
    }
    tasks_block = {"tasks": model_cfg["tasks"], "classes": list(_CLASSES)}
    trackers_block = {"trackers": None}

    cfg = {
        "experiment_config": _experiment_cfg(max_epochs=max_epochs, run_name=run_name),
        "dataset_config": src_cfg,
        "backbone_config": backbone_block,
        "features_config": features_block,
        "tasks_config": tasks_block,
        "trackers_config": trackers_block,
        "training_config": _training_cfg(max_epochs=max_epochs),
    }
    return OmegaConf.create(cfg)


def _inference_cfg() -> dict[str, Any]:
    """`backbone_config.inference` for ONNX export."""
    return {
        "source_names": {"Run2": "2L_Run2", "Run3": "2L_Run3"},
        "task": "classification",
        "num_classes": len(_CLASSES),
    }


# ---------------------------------------------------------------------------
# THE TEST
# ---------------------------------------------------------------------------


def test_full_cli_pipeline_e2e(
    tthcc_2l: ttHcc2L,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drives every `seesawml` CLI runner in production order, no DDP.

    The `convert` stage (ROOT -> HDF5) is intentionally excluded - it's
    already covered by `tests/dataset/test_tthcc_signal_converter.py`.
    This test focuses on the training-side pipeline: quantiles, scale,
    weights, train, validate, test, onnx-export.
    """
    # ------------------------------------------------------------------
    # 0. Output tree (mirrors what conftest sets in real test runs).
    # ------------------------------------------------------------------
    out_root = tmp_path_factory.mktemp("e2e_outputs")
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
    # Disable the /tmp staging copy - we want paths to resolve verbatim.
    monkeypatch.setenv("ANALYSIS_ML_USE_TMP", "0")

    root_data_dir = tthcc_2l.root_data_dir
    scaler_save_path = str(results_dir / "scalers")

    # ------------------------------------------------------------------
    # All stages share one config rooted at $ANALYSIS_ML_*.
    # ------------------------------------------------------------------
    cfg = _full_cfg(
        root_data_dir=root_data_dir,
        scaler_save_path=scaler_save_path,
        max_epochs=1,
        run_name="e2e",
    )
    args = argparse.Namespace()

    # ------------------------------------------------------------------
    # Stage 1: quantiles. No `quantile_piecewise` fields configured -> the
    # runner iterates sources, finds nothing to fit, and exits cleanly.
    # ------------------------------------------------------------------
    from seesawml.preprocessing.quantiles import _quantiles_run

    _quantiles_run(cfg, args)  # asserts: no exception

    # ------------------------------------------------------------------
    # Stage 2: scale. Fits per-source NN scalers under `save_path`.
    # ------------------------------------------------------------------
    from seesawml.preprocessing.dataset_scaling import _scale_run

    _scale_run(cfg, args)

    # MultiSourceDatasetScaler writes one subdir per (source, scaler_type)
    # under save_path. We just confirm the directory was populated.
    assert os.path.isdir(scaler_save_path), f"scale stage: save_path missing {scaler_save_path}"
    scaler_artifacts = list(Path(scaler_save_path).rglob("*"))
    assert any(p.is_file() for p in scaler_artifacts), (
        f"scale stage: no files written under {scaler_save_path} (got {scaler_artifacts!r})"
    )
    # every type that the fields need, for both sources
    for scaler_type in ("standard", "log_standard", "asinh_standard"):
        assert len(list(Path(scaler_save_path).glob(f"{scaler_type}_*_jets.p"))) == 2

    # ------------------------------------------------------------------
    # Stage 3: weights. Produces per-source class-weight pickles.
    # ------------------------------------------------------------------
    from seesawml.preprocessing.weights import _weights_run

    weights_args = argparse.Namespace(class_weights=True, mc_weights=False)
    _weights_run(cfg, weights_args)

    class_weights_dir = results_dir / "class_weights"
    assert class_weights_dir.is_dir(), f"weights stage: class_weights dir missing {class_weights_dir}"
    weights_pkls = list(class_weights_dir.glob("*.p"))
    assert weights_pkls, f"weights stage: no class-weight pickles under {class_weights_dir}"

    # ------------------------------------------------------------------
    # Stage 4: train. Lightning fit -> at least one checkpoint on disk.
    # ------------------------------------------------------------------
    from seesawml.training.train import _train_run

    _train_run(cfg, argparse.Namespace(resume=False))

    ckpt_dir = models_dir / "checkpoints" / "e2e"
    assert ckpt_dir.is_dir(), f"train stage: checkpoint dir missing {ckpt_dir}"
    ckpts = sorted(ckpt_dir.glob("*.ckpt"))
    assert ckpts, f"train stage: no .ckpt files under {ckpt_dir}"
    assert (ckpt_dir / "metrics.csv").is_file(), f"train stage: no metrics.csv under {ckpt_dir}"

    # The trainer always saves `last.ckpt`; prefer it for downstream stages.
    last_ckpt = ckpt_dir / "last.ckpt"
    if not last_ckpt.is_file():
        last_ckpt = ckpts[-1]

    # ------------------------------------------------------------------
    # Stages 5 & 6: validate + test (load the checkpoint we just wrote).
    # ------------------------------------------------------------------
    from seesawml.training.train import _test_run, _validate_run

    # a new run name, as the CLI gives every evaluation its own timestamped one
    cfg_with_ckpt = _full_cfg(
        root_data_dir=root_data_dir,
        scaler_save_path=scaler_save_path,
        max_epochs=1,
        run_name="e2e_eval",
        checkpoint_load=last_ckpt.name,
        checkpoint_save_path=str(ckpt_dir),
    )

    logger_state = (ckpt_dir / "logger_state.json").read_text()
    _validate_run(cfg_with_ckpt, args)
    _test_run(cfg_with_ckpt, args)
    # validate and test log to their own mlflow run, the training run stays resumable
    assert (ckpt_dir / "logger_state.json").read_text() == logger_state

    # ------------------------------------------------------------------
    # Stage 7: onnx-export. Produces a .onnx file + metadata.json.
    # ------------------------------------------------------------------
    from seesawml.inference.onnx_export import _onnx_export_run

    onnx_out = out_root / "onnx"
    onnx_out.mkdir()

    inference_block = _inference_cfg()
    cfg_for_onnx = _full_cfg(
        root_data_dir=root_data_dir,
        scaler_save_path=scaler_save_path,
        max_epochs=1,
        run_name="e2e",
        checkpoint_load=last_ckpt.name,
        checkpoint_save_path=str(ckpt_dir),
        inference_block=inference_block,
    )
    onnx_args = argparse.Namespace(
        output_dir=str(onnx_out),
        name="e2e_model",
        opset=17,
        checkpoints=None,
        checkpoint="best",
    )
    _onnx_export_run(cfg_for_onnx, onnx_args)

    # <name>.<label>, no fold without k-folding, written into the output directory itself
    onnx_file = onnx_out / "e2e_model.Run2.onnx"
    assert onnx_file.is_file(), f"onnx-export: file missing {onnx_file}"
    metadata_file = onnx_out / "e2e_model.Run2_metadata.json"
    assert metadata_file.is_file(), f"onnx-export: metadata missing {metadata_file}"

    # ------------------------------------------------------------------
    # Stage 8: ONNX session loads + metadata parses.
    #
    # We don't run the graph here because correctly shaping the per-modality
    # jagged inputs is `test_onnx_export.py`'s job. The contract this test
    # cares about is "the export ran, the file is valid ONNX, and the
    # sidecar metadata is parseable". That's enough to catch broken exports
    # without overlapping with the dedicated parity tests.
    # ------------------------------------------------------------------
    import json

    try:
        import onnxruntime as ort
    except ImportError:
        pytest.skip("onnxruntime not installed; skipping ONNX load check")

    sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
    onnx_input_names = [inp.name for inp in sess.get_inputs()]
    assert onnx_input_names, "onnx-export: session has no input tensors"

    with metadata_file.open() as f:
        metadata = json.load(f)
    assert "class_labels" in metadata, "onnx-export: metadata missing class_labels"
    assert "feature_names" in metadata, "onnx-export: metadata missing feature_names"
    assert metadata["source_name"] == "2L_Run2" and metadata["source_label"] == "Run2"
    assert metadata.get("model_type") == "jagged", (
        f"onnx-export: metadata missing model_type=jagged, got {metadata.get('model_type')!r}"
    )
    assert metadata["backbone"] == "ParticleTransformer"
    # TNAnalysis looks up the columns of each graph input by its name
    assert sorted(onnx_input_names) == sorted(metadata["feature_names"])
    assert "muon_features" in onnx_input_names and "jet_ftag_quantile" in metadata["feature_names"]["jet_features"]

    # a graph reads only what its source had in the training
    with (onnx_out / "e2e_model.Run3_metadata.json").open() as f:
        feature_names = json.load(f)["feature_names"]
    assert "muon_features" not in feature_names
    assert feature_names["jet_features"] == ["jet_e", "jet_pt", "jet_eta", "jet_phi"]


def _art_cfg(**kwargs: Any) -> DictConfig:
    """Return the config of the pipeline with an `ART` in place of the `ParticleTransformer`."""
    cfg = _full_cfg(**kwargs)
    cfg.features_config.update({"embedders": None, "composer": None})
    cfg.features_config.stream_fuser.pre_backbone_groups = []

    backbone = cfg.backbone_config.backbone
    backbone.model = "ART"
    backbone.tokens = {
        "bins": 8,
        "alpha": 0.5,
        "frame": "lep",
        "objects": [
            {
                "name": "lep",
                "max_count": 2,
                "features": ["type", "pt", "eta", "phi"],
                "sources": [
                    {"modality": "electrons", "pt": "el_pt", "eta": "el_eta", "phi": "el_phi"},
                    {"modality": "muons", "pt": "mu_pt", "eta": "mu_eta", "phi": "mu_phi"},
                ],
            },
            {
                "name": "jet",
                "max_count": 6,
                "count_token": True,
                "features": ["pt", "eta", "phi", "m"],
                "sources": [
                    {"modality": "jets", "pt": "jet_pt", "eta": "jet_eta", "phi": "jet_phi", "energy": "jet_e"}
                ],
            },
            {
                "name": "met",
                "per_event": True,
                "features": ["pt", "phi"],
                "sources": [{"modality": "events", "pt": "met", "phi": "metphi"}],
            },
        ],
    }
    return cfg


def test_art_from_the_codebook_to_the_validation(
    tthcc_2l: ttHcc2L, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from seesawml.models.autoregressive.generation.codebook import _codebook_run
    from seesawml.preprocessing.dataset_scaling import _scale_run
    from seesawml.preprocessing.quantiles import _quantiles_run
    from seesawml.training.train import _train_run, _validate_run

    for name in ("RESULTS", "MODELS", "LOGS", "DATA"):
        monkeypatch.setenv(f"ANALYSIS_ML_{name}_DIR", str(tmp_path / name.lower()))

    monkeypatch.setenv("ANALYSIS_ML_USE_TMP", "0")

    scalers = tmp_path / "results" / "scalers"
    paths: dict[str, Any] = {"root_data_dir": tthcc_2l.root_data_dir, "scaler_save_path": str(scalers)}
    cfg = _art_cfg(**paths, run_name="art")
    args = argparse.Namespace()

    # without embedders there are no scalers and no quantiles to fit
    _scale_run(cfg, args)
    _quantiles_run(cfg, args)
    assert not scalers.exists()

    _codebook_run(cfg, args)
    (codebook,) = scalers.glob("codebook_*.p")

    _train_run(cfg, argparse.Namespace(resume=False))
    (checkpoint,) = (tmp_path / "models" / "checkpoints" / "art").glob("*.ckpt")

    # a checkpoint carries its codebook
    codebook.unlink()
    load = {"checkpoint_load": checkpoint.name, "checkpoint_save_path": str(checkpoint.parent)}
    _validate_run(_art_cfg(**paths, **load, run_name="art_eval"), args)
