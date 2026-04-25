from __future__ import annotations

from pathlib import Path

import lightning as L
import pytest
import torch
from conftest import ttHcc2L
from f9columnar.ml.dataset_scaling import DatasetScaler
from f9columnar.utils.hdf5_dataloader_helpers import get_hdf5_metadata
from omegaconf import DictConfig, OmegaConf
from seesawml.inference.onnx.export import export_onnx_model
from seesawml.inference.wrappers import RawFlatWrapper, RawJaggedWrapper
from seesawml.signal.training.sig_bkg_trainer import build_sig_bkg_model, get_signal_data_module
from seesawml.signal.utils import get_classifier_labels
from seesawml.utils.batches import FlatBatchHandler, JaggedBatchHandler
from seesawml.utils.helpers import get_hash_key

_CLASSES = [
    "ttH_cc",
    "ttH_bb",
    "ttH_other",
    "ttZ_cc",
    "ttZ_bb",
    "ttZ_other",
    "ttbar_bb_HF1b1B",
    "ttbar_bb_HF2bNo1B",
    "ttbar_enhanced_HF1c1C",
    "ttbar_enhanced_HF2cNo1C",
    "ttbar_enhanced_HFlight",
    "othertop_nottX",
]

_FLAT_FEATURES = [
    "met",
    "metphi",
    "nbjets",
    "ncjets",
    "nlightjets",
    "mll",
    "mbb",
    "mcc",
    "weights",
    "sig_type",
    "label_type",
]

_JAGGED_FEATURES = [
    "jet_e",
    "jet_pt",
    "jet_eta",
    "jet_phi",
    "jet_ftag_quantile",
    "el_pt",
    "el_eta",
    "el_phi",
    "mu_pt",
    "mu_eta",
    "mu_phi",
]


class TrainConfig:
    """Base configuration for signal training integration tests."""

    EVENTS_ONLY: bool = False

    @classmethod
    def features(cls) -> list[str]:
        if cls.EVENTS_ONLY:
            return list(_FLAT_FEATURES)
        return list(_FLAT_FEATURES) + list(_JAGGED_FEATURES)

    @classmethod
    def dataset_config(cls, hdf5_data_dir: Path) -> DictConfig:
        return OmegaConf.create(
            {
                "name": "ttHcc_2L",
                "files": str(hdf5_data_dir / "*"),
                "stage_split_piles": {"train": 5, "val": 5, "test": 0},
                "dataloader_kwargs": {
                    "batch_size": 256,
                    "num_workers": 0,
                },
                "dataset_kwargs": {
                    "imbalanced_sampler": None,
                    "drop_last": True,
                },
                "use_class_weights": False,
                "norm_class_weights": False,
                "use_mc_weights": False,
                "use_ess": False,
                "max_class_weight_ratio": None,
                "ple_bins": None,
                "classes": _CLASSES,
                "features": cls.features(),
                "scores": {
                    "ttH": ["ttH_cc", "ttH_bb", "ttH_other"],
                    "ttZ": ["ttZ_bb", "ttZ_cc", "ttZ_other"],
                    "ttX": [
                        "ttH_cc",
                        "ttH_bb",
                        "ttZ_bb",
                        "ttZ_cc",
                        "ttH_other",
                        "ttZ_other",
                    ],
                },
                "feature_scaling": {
                    "numer_scaler_type": "standard",
                    "categ_scaler_type": "categorical",
                    "save_path": None,
                    "scaler_params": {"partial_fit": True, "copy": True},
                },
            }
        )

    @classmethod
    def model_config(cls) -> DictConfig:
        raise NotImplementedError

    @classmethod
    def events_only(cls) -> bool:
        return cls.EVENTS_ONLY


class MLPConfig(TrainConfig):
    EVENTS_ONLY = True

    @classmethod
    def model_config(cls) -> DictConfig:
        return OmegaConf.create(
            {
                "name": "sigBkgClassifier",
                "load_checkpoint": None,
                "continue_training": False,
                "architecture_config": {
                    "model": "MLP",
                    "n_layers": 2,
                    "n_hidden": 64,
                    "act": "ReLU",
                    "act_out": None,
                    "batchnorm": False,
                    "dropout": 0.0,
                    "disable_embeddings": False,
                    "embeddings": {"ple": None, "reduction": "mean"},
                    "post_embeddings": None,
                    "compile": False,
                },
                "training_config": {
                    "loss": {"loss_name": "ce"},
                    "optimizer": {
                        "optimizer_name": "AdamW",
                        "optimizer_params": {"lr": 1.0e-3, "weight_decay": 1.0e-5},
                    },
                    "scheduler": {
                        "scheduler_name": "ReduceLROnPlateau",
                        "interval": "epoch",
                        "scheduler_params": {"factor": 0.5, "patience": 3},
                    },
                    "reduce_lr_on_epoch": 1.0,
                    "max_epochs": 1,
                    "early_stop_patience": 1,
                    "monitor": "val_loss",
                    "save_top_k": 1,
                    "log_train_memory": False,
                    "model_save_path": None,
                },
            }
        )


class ResNetConfig(TrainConfig):
    EVENTS_ONLY = True

    @classmethod
    def model_config(cls) -> DictConfig:
        return OmegaConf.create(
            {
                "name": "sigBkgClassifier",
                "load_checkpoint": None,
                "continue_training": False,
                "architecture_config": {
                    "model": "ResNet",
                    "num_blocks": 1,
                    "n_hidden": 32,
                    "block_size": 2,
                    "act": "ReLU",
                    "act_out": None,
                    "batchnorm": True,
                    "dropout": 0.1,
                    "compile": False,
                },
                "training_config": {
                    "loss": "ce",
                    "optimizer": {
                        "optimizer_name": "AdamW",
                        "optimizer_params": {"lr": 1.5e-4, "weight_decay": 1e-3},
                    },
                    "scheduler": {
                        "scheduler_name": "CosineWarmup",
                        "interval": "epoch",
                        "scheduler_params": {
                            "n_warmup_steps": 0,
                            "T_max": 2,
                            "max_lr": 1e-3,
                            "min_lr": 1e-9,
                        },
                    },
                    "max_epochs": 1,
                    "early_stop_patience": 1,
                    "monitor": "val_loss",
                    "save_top_k": 1,
                },
            }
        )


class DeepSetsConfig(TrainConfig):
    EVENTS_ONLY = False

    @classmethod
    def model_config(cls) -> DictConfig:
        return OmegaConf.create(
            {
                "name": "sigBkgClassifier",
                "load_checkpoint": None,
                "continue_training": False,
                "architecture_config": {
                    "model": "DeepSets",
                    "embedding_dim": 16,
                    "encoder_layers": 2,
                    "decoder_layers": 1,
                    "n_hidden": 32,
                    "act": "ReLU",
                    "act_out": None,
                    "batchnorm": True,
                    "dropout": 0.1,
                    "mean_pooling": True,
                    "compile": False,
                },
                "training_config": {
                    "loss": "ce",
                    "disco": None,
                    "optimizer": {
                        "optimizer_name": "AdamW",
                        "optimizer_params": {"lr": 1.5e-4, "weight_decay": 1e-3},
                    },
                    "scheduler": {
                        "scheduler_name": "CosineWarmup",
                        "interval": "epoch",
                        "scheduler_params": {
                            "n_warmup_steps": 0,
                            "T_max": 2,
                            "max_lr": 1e-3,
                            "min_lr": 1e-9,
                        },
                    },
                    "max_epochs": 1,
                    "early_stop_patience": 1,
                    "monitor": "val_loss",
                    "save_top_k": 1,
                    "log_train_memory": False,
                    "model_save_path": None,
                },
            }
        )


class SetTransformerConfig(TrainConfig):
    EVENTS_ONLY = False

    @classmethod
    def model_config(cls) -> DictConfig:
        return OmegaConf.create(
            {
                "name": "sigBkgClassifier",
                "load_checkpoint": None,
                "continue_training": False,
                "architecture_config": {
                    "model": "SetTransformer",
                    "embedding_dim": 32,
                    "heads": 4,
                    "dim_head": 8,
                    "attn_dropout": 0.1,
                    "use_setnorm": True,
                    "ff_hidden_mult": 2,
                    "ff_dropout": 0.1,
                    "first_attn_no_residual": False,
                    "seed_strategy": "pooling",
                    "encoder_depth": 2,
                    "decoder_depth": 0,
                    "set_predictor": {"depth": 1, "act": "ReLU", "mean_pooling": True},
                    "embeddings": {"reduction": "reshape", "conv1d_embedding": False},
                    "post_embeddings": None,
                    "compile": False,
                },
                "training_config": {
                    "loss": {"loss_name": "ce"},
                    "optimizer": {
                        "optimizer_name": "AdamW",
                        "optimizer_params": {"lr": 1.5e-4, "weight_decay": 1.0e-3},
                    },
                    "scheduler": {
                        "scheduler_name": "CosineWarmup",
                        "interval": "epoch",
                        "scheduler_params": {"n_warmup_steps": 0, "T_max": 2, "max_lr": 1e-3, "min_lr": 1e-9},
                    },
                    "max_epochs": 1,
                    "early_stop_patience": 1,
                    "monitor": "val_loss",
                    "save_top_k": 1,
                    "log_train_memory": False,
                    "model_save_path": None,
                },
            }
        )


class EventTransformerConfig(TrainConfig):
    EVENTS_ONLY = True

    @classmethod
    def model_config(cls) -> DictConfig:
        return OmegaConf.create(
            {
                "name": "sigBkgClassifier",
                "load_checkpoint": None,
                "continue_training": False,
                "architecture_config": {
                    "model": "EventTransformer",
                    "embedding_dim": 16,
                    "transformer_depth": 2,
                    "heads": 4,
                    "dim_head": 4,
                    "attn_dropout": 0.1,
                    "sdp_backend": None,
                    "remove_first_attn_residual": False,
                    "remove_first_attn_layernorm": True,
                    "ff_hidden_mult": 2,
                    "ff_dropout": 0.1,
                    "use_cls_token": True,
                    "embeddings": {"numer_feature_wise_linear": False},
                    "post_embeddings": None,
                    "compile": False,
                },
                "training_config": {
                    "loss": "ce",
                    "optimizer": {
                        "optimizer_name": "AdamW",
                        "optimizer_params": {"lr": 3.0e-4, "weight_decay": 1.0e-4},
                    },
                    "scheduler": {
                        "scheduler_name": "AttentionWarmup",
                        "scheduler_params": {
                            "lr_mul": 1.0,
                            "d_model": 16,
                            "n_warmup_steps": 10,
                            "freeze_step": None,
                        },
                    },
                    "reduce_lr_on_epoch": 1.0,
                    "max_epochs": 1,
                    "early_stop_patience": 1,
                    "monitor": "val_loss",
                    "save_top_k": 1,
                    "log_train_memory": False,
                    "model_save_path": None,
                },
            }
        )


class ParticleTransformerConfig(TrainConfig):
    EVENTS_ONLY = False

    @classmethod
    def model_config(cls) -> DictConfig:
        embedding_dim = 32

        return OmegaConf.create(
            {
                "name": "sigBkgClassifier",
                "load_checkpoint": None,
                "continue_training": False,
                "architecture_config": {
                    "model": "ParticleTransformer",
                    "embedding_dim": embedding_dim,
                    "heads": 4,
                    "dim_head": 8,
                    "attn_dropout": 0.1,
                    "ff_hidden_mult": 2,
                    "ff_dropout": 0.1,
                    "particle_blocks": 2,
                    "class_blocks": 1,
                    "embeddings": {"conv1d_embedding": True},
                    "flat_fuse": None,
                    "flat_embeddings": {"reduction": "conv1d"},
                    "flat_embeddings_fuse": {"mode": "cat_proj"},
                    "post_flat_embeddings": None,
                    "first_attn_no_residual": True,
                    "particle_attention": {
                        "embedding_layers": 2,
                        "embedding_dim": embedding_dim,
                        "objects": ["jets", "electrons", "muons"],
                        "quantities": ["delta_r", "kt", "z", "m2"],
                    },
                    "sdp_backend": None,
                    "compile": False,
                },
                "training_config": {
                    "loss": {
                        "loss_name": "ce",
                        "loss_params": {"label_smoothing": 0.01},
                    },
                    "optimizer": {
                        "optimizer_name": "AdamW",
                        "optimizer_params": {"lr": 1.0e-3, "weight_decay": 1.0e-3},
                    },
                    "scheduler": {
                        "scheduler_name": "CosineAnnealingLR",
                        "interval": "epoch",
                        "scheduler_params": {"T_max": 1, "eta_min": 1.0e-8},
                    },
                    "max_epochs": 1,
                    "early_stop_patience": 1,
                    "monitor": "val_loss",
                    "monitor_mode": "min",
                    "save_top_k": 1,
                    "log_train_memory": False,
                    "model_save_path": None,
                },
            }
        )


class ParticleTransformerSDPConfig(ParticleTransformerConfig):
    @classmethod
    def model_config(cls) -> DictConfig:
        cfg = super().model_config()
        cfg.architecture_config.sdp_backend = {"enable_math": True}
        return cfg


class ParticleTransformerSetNormConfig(ParticleTransformerConfig):
    @classmethod
    def model_config(cls) -> DictConfig:
        cfg = super().model_config()
        cfg.architecture_config.norm_type = "SetNorm"
        return cfg


class ParticleTransformerConv1dBatchNormConfig(ParticleTransformerConfig):
    @classmethod
    def model_config(cls) -> DictConfig:
        cfg = super().model_config()
        cfg.architecture_config.embeddings.conv1d_norm_type = "batchnorm"
        return cfg


class ParticleTransformerConv1dLayerNormConfig(ParticleTransformerConfig):
    @classmethod
    def model_config(cls) -> DictConfig:
        cfg = super().model_config()
        cfg.architecture_config.embeddings.conv1d_norm_type = "layernorm"
        return cfg


class ParticleTransformerConv1dRMSNormConfig(ParticleTransformerConfig):
    @classmethod
    def model_config(cls) -> DictConfig:
        cfg = super().model_config()
        cfg.architecture_config.embeddings.conv1d_norm_type = "rmsnorm"
        return cfg


class ParticleTransformerConv1dSetNormConfig(ParticleTransformerConfig):
    @classmethod
    def model_config(cls) -> DictConfig:
        cfg = super().model_config()
        cfg.architecture_config.embeddings.conv1d_norm_type = "setnorm"
        return cfg


def _run_scaling(files: str, features: list[str], save_path: str) -> None:
    """Run feature scaling for a given feature set and save scalers."""
    dataset_conf = OmegaConf.create(
        {
            "name": "ttHcc_2L",
            "files": files,
            "classes": _CLASSES,
            "features": features,
        }
    )

    metadata = get_hdf5_metadata(files, resolve_path=True)
    labels = metadata.get("labels", None)

    dataset_kwargs: dict = {}
    if labels is not None:
        _, remap_labels, _ = get_classifier_labels(list(_CLASSES), labels)  # type: ignore[arg-type]
        dataset_kwargs["remap_labels"] = remap_labels
        dataset_kwargs["max_label"] = max(labels.values())

    ds_scaler = DatasetScaler(
        files,
        features,
        numer_scaler_type="standard",
        categ_scaler_type="categorical",
        scaler_save_path=save_path,
        extra_hash=get_hash_key(dataset_conf),
        scaler_kwargs={"partial_fit": True, "copy": True},
        dataset_kwargs=dataset_kwargs if dataset_kwargs else None,
        dataloader_kwargs={"batch_size": 4096, "num_workers": 0},
    )
    ds_scaler.feature_scale()


@pytest.fixture(scope="session")
def scaler_path(tthcc_2l: ttHcc2L, tmp_path_factory: pytest.TempPathFactory) -> str:
    """Run feature scaling once for both feature sets and return the scaler save path."""
    save_path = str(tmp_path_factory.mktemp("scalers"))
    files = str(tthcc_2l.hdf5_data_dir / "*")

    # scale for events-only (flat) models
    _run_scaling(files, list(_FLAT_FEATURES), save_path)

    # scale for full (flat + jagged) models
    _run_scaling(files, list(_FLAT_FEATURES) + list(_JAGGED_FEATURES), save_path)

    return save_path


@pytest.fixture(
    params=[
        MLPConfig,
        DeepSetsConfig,
        ResNetConfig,
        EventTransformerConfig,
        SetTransformerConfig,
        ParticleTransformerConfig,
        ParticleTransformerSDPConfig,
        ParticleTransformerSetNormConfig,
        ParticleTransformerConv1dBatchNormConfig,
        ParticleTransformerConv1dLayerNormConfig,
        ParticleTransformerConv1dRMSNormConfig,
        ParticleTransformerConv1dSetNormConfig,
    ],
    ids=lambda c: c.__name__,
)
def train_cfg(request: pytest.FixtureRequest) -> type[TrainConfig]:
    param: type[TrainConfig] = request.param
    return param


def _get_test_onnx_dir(train_cfg: type[TrainConfig]) -> Path:
    """Return a persistent directory for test artifacts."""
    base_dir = Path(__file__).resolve().parent / "data"
    artifacts_dir = base_dir / "onnx_conversion" / train_cfg.__name__
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    return artifacts_dir


class TestSignalTrainingIntegration:
    def test_build_and_train(
        self,
        train_cfg: type[TrainConfig],
        tthcc_2l: ttHcc2L,
        scaler_path: str,
        tmp_path: Path,
    ) -> None:
        dataset_conf = train_cfg.dataset_config(tthcc_2l.hdf5_data_dir)
        model_conf = train_cfg.model_config()
        is_events_only = train_cfg.events_only()

        # point feature scaling to the pre-computed scalers
        dataset_conf.feature_scaling.save_path = scaler_path

        # set model_save_path before build_sig_bkg_model (needed by build_network)
        checkpoint_dir = tmp_path / "checkpoints"
        checkpoint_dir.mkdir()
        model_conf.training_config.model_save_path = str(checkpoint_dir)

        # build model (creates selection JSON needed by data module)
        model = build_sig_bkg_model(
            model_conf,
            dataset_conf,
            run_name="test_run",
            tracker=None,
            events_only=is_events_only,
        )

        # build data module
        dm = get_signal_data_module(
            dataset_conf,
            dataset_name="ttHcc_2L",
            model_conf=model_conf,
            run_name="test_run",
            events_only=is_events_only,
        )

        # configure a minimal trainer
        trainer = L.Trainer(
            max_epochs=model_conf.training_config.max_epochs,
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            enable_checkpointing=True,
            enable_progress_bar=False,
            logger=False,
            default_root_dir=str(tmp_path),
            fast_dev_run=1,
        )

        # train
        trainer.fit(model, dm)

        # verify model can produce predictions
        trainer.validate(model, dm)

        # save checkpoint, reload, and verify inference on a test batch
        ckpt_path = checkpoint_dir / "test_model.ckpt"
        trainer.save_checkpoint(ckpt_path)

        reload_model_conf = train_cfg.model_config()
        reload_model_conf.training_config.model_save_path = str(checkpoint_dir)

        reload_dataset_conf = train_cfg.dataset_config(tthcc_2l.hdf5_data_dir)
        reload_dataset_conf.feature_scaling.save_path = scaler_path

        loaded_model = build_sig_bkg_model(
            reload_model_conf,
            reload_dataset_conf,
            run_name="test_reload",
            tracker=None,
            events_only=is_events_only,
        )
        loaded_model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"])
        loaded_model.eval()

        # run a single batch through the loaded model
        dm.setup("validate")
        batch = next(iter(dm.val_dataloader()))
        with torch.no_grad():
            loss, y_hat = loaded_model.get_loss(batch, stage="test")  # type: ignore[operator]

        # loss is finite
        assert loss is not None and torch.isfinite(loss)

        # output has correct shape (batch_size, num_classes)
        assert y_hat.ndim == 2
        assert y_hat.shape[1] == len(_CLASSES)

        # logits produce valid probabilities
        probs = torch.softmax(y_hat, dim=1)
        assert torch.allclose(probs.sum(dim=1), torch.ones(probs.shape[0]), atol=1e-5)
        assert (probs >= 0).all()

        # loaded model weights match the trained model
        for (k1, v1), (k2, v2) in zip(model.state_dict().items(), loaded_model.state_dict().items()):
            assert k1 == k2, f"Key mismatch: {k1} != {k2}"
            v1_c, v2_c = v1.cpu(), v2.cpu()
            if v1_c.is_floating_point():
                # NaN-aware comparison: category_keys uses NaN as padding
                assert torch.allclose(v1_c, v2_c, equal_nan=True), f"Weight mismatch for {k1}"
            else:
                assert torch.equal(v1_c, v2_c), f"Weight mismatch for {k1}"

    def test_onnx_conversion(
        self,
        train_cfg: type[TrainConfig],
        tthcc_2l: ttHcc2L,
        scaler_path: str,
        tmp_path: Path,
    ) -> None:

        dataset_conf = train_cfg.dataset_config(tthcc_2l.hdf5_data_dir)
        model_conf = train_cfg.model_config()
        is_events_only = train_cfg.events_only()
        artifacts_dir = _get_test_onnx_dir(train_cfg)

        dataset_conf.feature_scaling.save_path = scaler_path

        # use tmp_path for model_save_path to avoid stale selection JSON across runs;
        # artifacts_dir only persists the .onnx output for inspection
        model_conf.training_config.model_save_path = str(tmp_path)

        model = build_sig_bkg_model(
            model_conf,
            dataset_conf,
            run_name="test_onnx",
            tracker=None,
            events_only=is_events_only,
        )

        dm = get_signal_data_module(
            dataset_conf,
            dataset_name="ttHcc_2L",
            model_conf=model_conf,
            run_name="test_onnx",
            events_only=is_events_only,
        )

        trainer = L.Trainer(
            max_epochs=model_conf.training_config.max_epochs,
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            enable_checkpointing=False,
            enable_progress_bar=False,
            logger=False,
            default_root_dir=str(artifacts_dir),
            fast_dev_run=1,
        )
        trainer.fit(model, dm)

        export_model = model.model

        dm.setup("validate")
        batch = next(iter(dm.val_dataloader()))

        save_path = str(artifacts_dir / f"{train_cfg.__name__.split('Config')[0]}.onnx")

        if is_events_only:
            X, _, _, _, _ = FlatBatchHandler.unpack(batch)

            example_input = X[:1].cpu().float()

            wrapped = RawFlatWrapper(export_model, num_classes=len(_CLASSES))
            wrapped.eval()

            result = export_onnx_model(
                wrapped,
                example_input,
                save_path,
                input_names=["X"],
                output_names=["probabilities"],
                dynamic_axes={"X": {0: "batch_size"}, "probabilities": {0: "batch_size"}},
            )
        else:
            collection_names = [k for k in batch[0].keys() if k != "events"]

            # some jagged models (e.g. ParticleTransformer with flat_embeddings) also
            # consume event-level features as a flat input alongside the collections
            has_events_input = hasattr(export_model, "flat_embeddings") and export_model.flat_embeddings is not None

            example_inputs: list[torch.Tensor] = []
            if has_events_input:
                ev = JaggedBatchHandler.unpack(batch, "events")

                X_ev = ev.X[:1].cpu().float()
                example_inputs.append(X_ev)

            for k in collection_names:
                coll = JaggedBatchHandler.unpack(batch, k)

                X_coll = coll.X[:1].cpu().float()

                if coll.y_aux is not None:
                    type_col = coll.y_aux[:1].cpu().float().unsqueeze(-1)  # (1, N, 1)
                else:
                    type_col = torch.zeros(1, X_coll.shape[1], 1)

                example_inputs.append(torch.cat([X_coll, type_col], dim=-1))  # (1, N, F+1)

            input_names: list[str] = []
            if has_events_input:
                input_names.append("X_events")

            input_names += [f"X_{k}" for k in collection_names]
            dynamic_axes: dict[str, dict[int, str]] = {name: {0: "batch_size"} for name in input_names}
            dynamic_axes["probabilities"] = {0: "batch_size"}

            wrapped_jagged = RawJaggedWrapper(
                export_model,
                collection_names=collection_names,
                has_events_input=has_events_input,
                num_classes=len(_CLASSES),
            )
            wrapped_jagged.eval()

            result = export_onnx_model(
                wrapped_jagged,
                tuple(example_inputs),
                save_path,
                input_names=input_names,
                output_names=["probabilities"],
                dynamic_axes=dynamic_axes,
            )

        assert result.success, f"ONNX export failed for {train_cfg.__name__}: {result.error_message}"

        if not is_events_only:
            valid_type_fields = {k: (f"{k}_type", [1, 2]) for k in collection_names}

            wrapped_jagged_typed = RawJaggedWrapper(
                export_model,
                collection_names=collection_names,
                has_events_input=has_events_input,
                num_classes=len(_CLASSES),
                valid_type_fields=valid_type_fields,
            )
            wrapped_jagged_typed.eval()

            typed_save_path = save_path.replace(".onnx", "_valid_type.onnx")
            typed_result = export_onnx_model(
                wrapped_jagged_typed,
                tuple(example_inputs),
                typed_save_path,
                input_names=input_names,
                output_names=["probabilities"],
                dynamic_axes=dynamic_axes,
            )
            assert typed_result.success, (
                f"valid_type_fields ONNX export failed for {train_cfg.__name__}: {typed_result.error_message}"
            )

            with torch.no_grad():
                out_a = wrapped_jagged_typed(*example_inputs)
                out_b = wrapped_jagged_typed(*example_inputs)
            assert out_a.shape == out_b.shape
            torch.testing.assert_close(out_a, out_b)
