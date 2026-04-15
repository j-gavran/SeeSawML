#!/usr/bin/env python3
"""Rank-3 (triplet) attention ablation study.

All variants use pairwise attention + MET gate injection as the fixed base.
The ablation sweeps over:
  - Scoring function: hadamard / esp / strassen
  - Mixing strategy: gated_residual / product_of_experts
  - Triplet physics bias: on / off
  - Number of rank-3 blocks: 1 / 2
  - Value aggregation mode: minimal / rich

Produces:
  - Train + val loss curves per epoch
  - Per-class accuracy
  - Gradient norm tracking
  - Rank-3 gate activation evolution (per-head)
  - Lambda_2 / lambda_3 bias decomposition scalars
  - Triplet bias statistics and slice heatmaps
  - Attention weight heatmaps (rank-2 layers)
  - Averaged attention over validation set
  - Summary CSV

Usage:
    python test_rank3.py [OPTIONS]

    # Quick run:
    python test_rank3.py --epochs 10 --train-batches 8

    # Full run:
    python test_rank3.py --epochs 50 --train-batches 32 --val-batches 16

    # Specific variants:
    python test_rank3.py --variants baseline r3_esp r3_hadamard
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import glob
import logging
import os
import sys
import time
from dataclasses import dataclass
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf, open_dict
from torch import nn

DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Paths (defaults, overridable via args) ---
DEFAULT_CONFIG_DIR = "/data0/lenartj/Analysis/ttHccAnalysis/ml_config/SeeSawML"
DEFAULT_DATA_DIR = "/data0/lenartj/Analysis/resultsML_2L/ml_data_2L"
DEFAULT_SCALER_PATH = "/data0/lenartj/Analysis/resultsML_2L/ml_results_2L/scalers"
DEFAULT_SCALER_EXTRA_HASH = "/data0/lenartj/Analysis/resultsML_2L/ml_data_2L/*"
DEFAULT_DATASET_CONFIG = os.path.join(DEFAULT_CONFIG_DIR, "signal/dataset_config/ttHcc_2L_jagged.yaml")
DEFAULT_MODEL_CONFIG = os.path.join(DEFAULT_CONFIG_DIR, "signal/model_config/particle_transformer.yaml")
DEFAULT_OUTPUT_DIR = "/data0/lenartj/Analysis/ttHccAnalysis/diagnostics/rank3_ablation"

os.environ.setdefault("ANALYSIS_ML_CONFIG_DIR", DEFAULT_CONFIG_DIR)
os.environ.setdefault(
    "ANALYSIS_ML_RESULTS_DIR",
    "/data0/lenartj/Analysis/resultsML_2L/ml_results_2L",
)

from f9columnar.hdf5_dataloader import full_collate_fn
from f9columnar.hdf5_dataloader import get_hdf5_dataloader as get_ml_hdf5_dataloader
from f9columnar.utils.hdf5_dataloader_helpers import get_hdf5_metadata
from seesawml.models.transformers.part.config import build_particle_attention_config
from seesawml.models.utils import get_ple_config
from seesawml.signal.utils import FullSignalSetupFn, get_classifier_labels
from seesawml.utils.helpers import add_type_fields_to_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

_FULL_SIGNAL_SETUP = FullSignalSetupFn()


def handle_full_signal_dataset(stacked_datasets: Any, ml_iterator: Any) -> Any:
    return _FULL_SIGNAL_SETUP(stacked_datasets, ml_iterator)


def _load_categories(
    scaler_path: str,
    categ_columns: list[str],
    postfix: str,
    extra_hash: str,
) -> tuple[np.ndarray | None, list[dict[float, int]] | None]:
    """Load categorical scaler using the dataloader's extra_hash (file glob).

    ``get_categories`` computes the hash from the full dataset config via
    ``get_hash_key``, which differs from the hash used when scalers were
    *saved* by the preprocessing pipeline (which passes the file glob as
    ``scalers_extra_hash``).  This helper uses the correct extra_hash.
    """
    if not categ_columns:
        return None, None
    from f9columnar.ml.scalers import CategoricalFeatureScaler

    scaler = CategoricalFeatureScaler("categorical", save_path=scaler_path)
    scaler = scaler.load(categ_columns, postfix=postfix, extra_hash=extra_hash)
    if scaler is None:
        raise RuntimeError(
            f"Failed to load categorical scaler for {postfix} (columns={categ_columns}, extra_hash={extra_hash!r})",
        )
    unique = scaler.get_unique_categories()
    num_categories = [len(unique[col]) for col in unique.keys()]
    return np.array(num_categories), scaler.categories


log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Variant definitions
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class VariantConfig:
    name: str
    rank3_enabled: bool = False
    scoring: str = "esp"
    value_mode: str = "minimal"
    mixing: str = "gated_residual"
    triplet_bias: bool = True
    num_blocks: int = 1
    gate_init_bias: float = -1.5
    learnable_temperature: bool = False
    lazy_init_scale: float = 0.01
    use_linear_embedder: bool = True
    triplet_bias_dim: int = 32
    class_attention: bool = False
    triplet_bias_quantities: tuple[str, ...] | None = None  # None = default
    embed_dim_override: int | None = None  # for param-matched PT
    class_value_mode: str = "minimal"  # rich for candy_classonly_rich
    score_clamp: float = 15.0
    separate_rank3_keys: bool = False
    gradient_checkpointing: bool = False
    description: str = ""


# ── Phase 2 ablation: architecture + triplet features + value mode ──
ALL_TRIPLET_FEATURES = ("ln_m_ijk", "dalitz_1", "dalitz_2", "stp", "helicity_angle")
MASS_DALITZ_FEATURES = ("ln_m_ijk", "dalitz_1", "dalitz_2")

VARIANTS = [
    # ══════ Tier 1: MUST RUN (8 variants, 5 seeds each) ══════
    # Axis 1: Does rank-3 help?
    VariantConfig(
        "baseline",
        rank3_enabled=False,
        description="PT baseline, no rank-3 (control)",
    ),
    VariantConfig(
        "pt_wide",
        rank3_enabled=False,
        embed_dim_override=48,
        description="Wider PT (~matched params), no rank-3",
    ),
    VariantConfig(
        "candy_minimal",
        rank3_enabled=True,
        scoring="esp",
        value_mode="minimal",
        mixing="gated_residual",
        triplet_bias=True,
        num_blocks=1,
        description="Minimal CANDY: 1 ESP block, default config",
    ),
    # Axis 2: Scoring function (esp = candy_minimal)
    VariantConfig(
        "score_hadamard",
        rank3_enabled=True,
        scoring="hadamard",
        num_blocks=1,
        description="Hadamard scoring, 1 block",
    ),
    # Axis 3: Triplet features
    VariantConfig(
        "feat_none",
        rank3_enabled=True,
        scoring="esp",
        num_blocks=1,
        triplet_bias=False,
        description="ESP, no triplet physics bias",
    ),
    VariantConfig(
        "feat_all5",
        rank3_enabled=True,
        scoring="esp",
        num_blocks=1,
        triplet_bias=True,
        triplet_bias_quantities=ALL_TRIPLET_FEATURES,
        description="ESP, all 5 triplet features",
    ),
    # Axis 9: Class attention (promoted to Tier 1)
    VariantConfig(
        "candy_full",
        rank3_enabled=True,
        scoring="esp",
        num_blocks=2,
        class_attention=True,
        triplet_bias=True,
        triplet_bias_quantities=ALL_TRIPLET_FEATURES,
        description="Full CANDY: 2 r3 blocks + class r3, all 5 features",
    ),
    VariantConfig(
        "candy_blocksonly",
        rank3_enabled=True,
        scoring="esp",
        num_blocks=2,
        class_attention=False,
        triplet_bias=True,
        triplet_bias_quantities=ALL_TRIPLET_FEATURES,
        description="2 r3 particle blocks, standard class attention",
    ),
    # ══════ Tier 2: SHOULD RUN (10 variants, 5 seeds each) ══════
    # Axis 9: Class-only variants
    VariantConfig(
        "candy_classonly",
        rank3_enabled=True,
        scoring="esp",
        num_blocks=0,
        class_attention=True,
        triplet_bias=True,
        description="Rank-3 class attention only, with triplet bias (O(N^2) readout)",
    ),
    VariantConfig(
        "candy_classonly_rich",
        rank3_enabled=True,
        scoring="esp",
        num_blocks=0,
        class_attention=True,
        triplet_bias=True,
        class_value_mode="rich",
        description="Rank-3 class attention + rich class values",
    ),
    # Axis 4+5: Block count + value mode (deconfounded)
    VariantConfig(
        "candy_rich_2blk",
        rank3_enabled=True,
        scoring="esp",
        value_mode="rich",
        num_blocks=2,
        triplet_bias=True,
        description="2 ESP blocks + rich values (deconfounded: default 3 features)",
    ),
    # Axis 10: Separate keys
    VariantConfig(
        "keys_separate",
        rank3_enabled=True,
        scoring="esp",
        num_blocks=2,
        class_attention=True,
        triplet_bias=True,
        triplet_bias_quantities=ALL_TRIPLET_FEATURES,
        separate_rank3_keys=True,
        description="Full CANDY + separate rank-3 key projections",
    ),
    # Axis 6: Mixing with rich values
    VariantConfig(
        "mix_poe_rich",
        rank3_enabled=True,
        scoring="esp",
        value_mode="rich",
        mixing="product_of_experts",
        num_blocks=1,
        triplet_bias=True,
        description="PoE mixing + rich values, 1 block",
    ),
    # Axis 5+9: Rich everywhere
    VariantConfig(
        "candy_rich_cls",
        rank3_enabled=True,
        scoring="esp",
        value_mode="rich",
        num_blocks=2,
        class_attention=True,
        class_value_mode="rich",
        triplet_bias=True,
        triplet_bias_quantities=ALL_TRIPLET_FEATURES,
        description="Rich values everywhere: particle blocks + class attention",
    ),
    # Axis 3: Mass+Dalitz subset
    VariantConfig(
        "candy_mass_dalitz",
        rank3_enabled=True,
        scoring="esp",
        num_blocks=2,
        class_attention=True,
        triplet_bias=True,
        triplet_bias_quantities=MASS_DALITZ_FEATURES,
        description="Triplet bias = mass + Dalitz only (no STP/helicity)",
    ),
    # Axis 2: Strassen and sum_of_dets (multi-seed verdict)
    VariantConfig(
        "score_strassen",
        rank3_enabled=True,
        scoring="strassen",
        num_blocks=1,
        description="Strassen scoring, 1 block (multi-seed confirmation)",
    ),
    VariantConfig(
        "score_sum_of_dets",
        rank3_enabled=True,
        scoring="sum_of_dets",
        num_blocks=1,
        description="Sum-of-dets scoring, 1 block (multi-seed confirmation)",
    ),
    # Axis 14: Triplet bias dimension
    VariantConfig(
        "tbdim_64",
        rank3_enabled=True,
        scoring="esp",
        num_blocks=2,
        class_attention=True,
        triplet_bias=True,
        triplet_bias_quantities=ALL_TRIPLET_FEATURES,
        triplet_bias_dim=64,
        description="Full CANDY with triplet_bias_dim=64 (production default)",
    ),
    # ══════ Tier 3: NICE TO HAVE (8 variants, 1 seed then promote) ══════
    # Axis 8: Lazy init scale
    VariantConfig(
        "init_0.0",
        rank3_enabled=True,
        scoring="esp",
        num_blocks=2,
        class_attention=True,
        triplet_bias=True,
        triplet_bias_quantities=ALL_TRIPLET_FEATURES,
        lazy_init_scale=0.0,
        description="Full CANDY, production default init (lazy_init_scale=0)",
    ),
    VariantConfig(
        "init_0.001",
        rank3_enabled=True,
        scoring="esp",
        num_blocks=2,
        class_attention=True,
        triplet_bias=True,
        triplet_bias_quantities=ALL_TRIPLET_FEATURES,
        lazy_init_scale=0.001,
        description="Full CANDY, heavily dampened init (lazy_init_scale=0.001)",
    ),
    # Axis 7: Learnable temperature
    VariantConfig(
        "esp_learned_temp",
        rank3_enabled=True,
        scoring="esp",
        num_blocks=2,
        class_attention=True,
        triplet_bias=True,
        triplet_bias_quantities=ALL_TRIPLET_FEATURES,
        learnable_temperature=True,
        description="Full CANDY + per-head learnable temperature",
    ),
    # Axis 4: 3 blocks
    VariantConfig(
        "blocks_3",
        rank3_enabled=True,
        scoring="esp",
        num_blocks=3,
        class_attention=True,
        triplet_bias=True,
        triplet_bias_quantities=ALL_TRIPLET_FEATURES,
        description="3 rank-3 blocks + class r3 (diminishing returns test)",
    ),
    # Axis 3: Spin-only features
    VariantConfig(
        "feat_spin",
        rank3_enabled=True,
        scoring="esp",
        num_blocks=1,
        triplet_bias=True,
        triplet_bias_quantities=("stp", "helicity_angle"),
        description="Triplet bias = STP + helicity angle only",
    ),
    # Axis 12: Gate init bias sensitivity
    VariantConfig(
        "gate_m5",
        rank3_enabled=True,
        scoring="esp",
        num_blocks=2,
        class_attention=True,
        triplet_bias=True,
        triplet_bias_quantities=ALL_TRIPLET_FEATURES,
        gate_init_bias=-5.0,
        description="Full CANDY, gate_init_bias=-5.0 (near-zero r3 at init)",
    ),
    VariantConfig(
        "gate_m1",
        rank3_enabled=True,
        scoring="esp",
        num_blocks=2,
        class_attention=True,
        triplet_bias=True,
        triplet_bias_quantities=ALL_TRIPLET_FEATURES,
        gate_init_bias=-1.0,
        description="Full CANDY, gate_init_bias=-1.0 (aggressive r3 from start)",
    ),
    # Axis 11: Gradient checkpointing parity
    VariantConfig(
        "ckpt_parity",
        rank3_enabled=True,
        scoring="esp",
        num_blocks=2,
        class_attention=True,
        triplet_bias=True,
        triplet_bias_quantities=ALL_TRIPLET_FEATURES,
        gradient_checkpointing=True,
        description="candy_full + gradient_checkpointing=True (parity check)",
    ),
]


def test_rank3_ablation_variants_defined() -> None:
    assert len(VARIANTS) > 0


# ═══════════════════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════════════════


def build_dataloaders(
    args: argparse.Namespace,
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, Any]:
    dataset_cfg = OmegaConf.load(args.dataset_config)
    model_cfg = OmegaConf.load(args.model_config)

    data_glob = os.path.join(args.data_dir, "*")

    with open_dict(dataset_cfg):
        dataset_cfg.files = data_glob
        if args.all_piles:
            n_files = len(get_hdf5_metadata(data_glob, resolve_path=True).get("files", []))
            if n_files == 0:
                n_files = len(glob.glob(os.path.join(args.data_dir, "*.hdf5")))
            n_train = max(1, int(n_files * 0.9))
            n_val = n_files - n_train
            dataset_cfg.stage_split_piles = {"train": n_train, "val": n_val}
            log.info(f"--all-piles: using {n_train} train + {n_val} val piles (of {n_files} total)")

    features = add_type_fields_to_features(
        list(dataset_cfg.features),
        model_cfg.architecture_config.get("valid_type_values", None),
    )

    metadata = get_hdf5_metadata(dataset_cfg.files, resolve_path=True)
    labels = metadata.get("labels", None)
    classes = dataset_cfg.get("classes", None)
    remap_labels, max_label = None, None
    if labels is not None and classes is not None:
        _, remap_labels, _ = get_classifier_labels(classes, labels)
        max_label = max(labels.values())

    def _make_loader(stage: str) -> tuple[torch.utils.data.DataLoader, Any]:
        dataset_kwargs = dict(dataset_cfg.dataset_kwargs)
        dataset_kwargs.update(
            {
                "numer_scaler_type": dataset_cfg.feature_scaling.numer_scaler_type,
                "categ_scaler_type": dataset_cfg.feature_scaling.categ_scaler_type,
                "scaler_path": args.scaler_path,
                "scalers_extra_hash": args.scaler_extra_hash,
                "events_only": False,
                "shuffle": stage == "train",
            },
        )
        if remap_labels is not None:
            dataset_kwargs["remap_labels"] = remap_labels
            dataset_kwargs["max_label"] = max_label

        dl, selection, _ = get_ml_hdf5_dataloader(
            name=f"rank3_ablation_{stage}",
            files=dataset_cfg.files,
            column_names=features,
            stage_split_piles=dataset_cfg.stage_split_piles,
            stage=stage,
            setup_fn=handle_full_signal_dataset,
            collate_fn=full_collate_fn,
            dataset_kwargs=dataset_kwargs,
            dataloader_kwargs={"batch_size": args.batch_size, "num_workers": 0},
        )
        return dl, selection

    train_loader, selection = _make_loader("train")
    val_loader, _ = _make_loader("val")
    return train_loader, val_loader, selection


# ═══════════════════════════════════════════════════════════════════════════════
# Model building
# ═══════════════════════════════════════════════════════════════════════════════


def build_fresh_model(
    selection: Any,
    variant: VariantConfig,
    args: argparse.Namespace,
) -> nn.Module:
    from seesawml.models.transformers.part.particle_transformer import ParticleTransformer

    dataset_cfg = OmegaConf.load(args.dataset_config)
    model_cfg = OmegaConf.load(args.model_config)

    with open_dict(dataset_cfg):
        dataset_cfg.feature_scaling.save_path = args.scaler_path
        dataset_cfg.files = args.scaler_extra_hash

    arch_cfg = copy.deepcopy(model_cfg.architecture_config)
    effective_embed_dim = variant.embed_dim_override if variant.embed_dim_override is not None else args.embed_dim
    with open_dict(arch_cfg):
        arch_cfg.embedding_dim = effective_embed_dim
        arch_cfg.particle_blocks = args.particle_blocks
        arch_cfg.class_blocks = args.class_blocks
        arch_cfg.heads = args.heads
        arch_cfg.dim_head = args.dim_head

        # All variants: pairwise + MET gate
        arch_cfg.particle_attention.embedding_dim = effective_embed_dim
        arch_cfg.particle_attention.met.enabled = True
        arch_cfg.particle_attention.met.injection_mode = "gate"
        arch_cfg.particle_attention.met.gate_init_bias = 0.0
        arch_cfg.particle_attention.met.pairwise_bias = False
        arch_cfg.particle_attention.met.embedding_dim = effective_embed_dim

        # Rank-3 config
        if not hasattr(arch_cfg.particle_attention, "rank3"):
            arch_cfg.particle_attention.rank3 = {}
        arch_cfg.particle_attention.rank3.enabled = variant.rank3_enabled
        if variant.rank3_enabled:
            arch_cfg.particle_attention.rank3.num_blocks = variant.num_blocks
            arch_cfg.particle_attention.rank3.scoring = variant.scoring
            arch_cfg.particle_attention.rank3.value_mode = variant.value_mode
            arch_cfg.particle_attention.rank3.mixing = variant.mixing
            arch_cfg.particle_attention.rank3.triplet_bias = variant.triplet_bias
            arch_cfg.particle_attention.rank3.gate_init_bias = variant.gate_init_bias
            arch_cfg.particle_attention.rank3.learnable_temperature = variant.learnable_temperature
            arch_cfg.particle_attention.rank3.lazy_init_scale = variant.lazy_init_scale
            arch_cfg.particle_attention.rank3.triplet_bias_dim = variant.triplet_bias_dim
            arch_cfg.particle_attention.rank3.use_linear_embedder = variant.use_linear_embedder
            arch_cfg.particle_attention.rank3.class_attention = variant.class_attention
            arch_cfg.particle_attention.rank3.class_value_mode = variant.class_value_mode
            arch_cfg.particle_attention.rank3.score_clamp = variant.score_clamp
            arch_cfg.particle_attention.rank3.separate_rank3_keys = variant.separate_rank3_keys
            arch_cfg.particle_attention.rank3.gradient_checkpointing = variant.gradient_checkpointing

    # Column indices and categories
    numer_idx, categ_idx = {}, {}
    numer_pad: dict[str, float | None] = {}
    categ_pad: dict[str, int | None] = {}
    categories_dct: dict[str, np.ndarray] = {}
    object_dims: dict[str, int] = {}

    for name in selection.keys():
        numer_idx[name] = selection[name].offset_numer_columns_idx
        categ_idx[name] = selection[name].offset_categ_columns_idx

    for name in selection.keys():
        if name == "events":
            continue
        numer_pad[name] = selection[name].pad_value
        object_dims[name] = selection[name].shape[1]

    for name in selection.keys():
        if name == "events":
            continue
        categ_cols = selection[name].categ_columns
        cat_arr, cat_lst = _load_categories(args.scaler_path, categ_cols, f"{name}_0", args.scaler_extra_hash)
        token = numer_pad[name]
        categ_pad[name] = None if (cat_lst is None or token is None) else cat_lst[0][token]

    for name in selection.keys():
        categ_cols = selection[name].categ_columns
        obj_names = ["events_0"] if name == "events" else [f"{name}_{i}" for i in range(selection[name].shape[1])]
        obj_cats = []
        for obj_name in obj_names:
            ca, _ = _load_categories(args.scaler_path, categ_cols, obj_name, args.scaler_extra_hash)
            obj_cats.append(ca if ca is not None else np.array([]))
        categories_dct[name] = obj_cats[0] if name == "events" else np.stack(obj_cats)

    pa_config = build_particle_attention_config(
        selection,
        arch_cfg.get("particle_attention", None),
        args.heads,
    )

    emb_config = dict(arch_cfg.get("embeddings", {}))
    ple_config = get_ple_config(emb_config, dataset_cfg)

    # ── PLE bins hash fix ──
    # get_ple_config computes ple_file_hash_str via get_hash_key(dataset_cfg, ...)
    # which depends on ANALYSIS_ML_DATA_DIR, features, etc.  The bins file was
    # saved under a possibly different hash.  If the expected file doesn't exist,
    # auto-symlink to the real bins file so the model constructor finds it.
    if ple_config is not None and ple_config.ple_file_hash_str:
        import hashlib as _hl

        _expected_md5 = _hl.md5(ple_config.ple_file_hash_str.encode()).hexdigest()
        _bins_dir = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "quantile_bins")
        _expected_path = os.path.join(_bins_dir, f"{_expected_md5}.p")
        if not os.path.exists(_expected_path):
            _real_files = [f for f in glob.glob(os.path.join(_bins_dir, "*.p")) if not os.path.islink(f)]
            if len(_real_files) == 1:
                os.symlink(_real_files[0], _expected_path)
                log.info(
                    "PLE bins: created symlink %s -> %s",
                    os.path.basename(_expected_path),
                    os.path.basename(_real_files[0]),
                )
            else:
                raise RuntimeError(
                    f"PLE bins file not found: {_expected_path}\n"
                    f"Found {len(_real_files)} real .p files in {_bins_dir}: {_real_files}\n"
                    "Cannot auto-resolve; please create the correct symlink manually.",
                )

    emb_config.pop("ple", None)
    emb_config["ple_config"] = ple_config

    vtv_cfg = arch_cfg.get("valid_type_values", None)
    valid_type_values = {k: list(v) for k, v in vtv_cfg.items()} if vtv_cfg else {}

    classes = dataset_cfg.get("classes", None)
    output_dim = len(classes) if classes else 1
    if output_dim == 2:
        output_dim = 1

    common_kwargs = dict(
        embedding_dim=effective_embed_dim,
        numer_idx=numer_idx,
        categ_idx=categ_idx,
        categories=categories_dct,
        numer_padding_tokens=numer_pad,
        categ_padding_tokens=categ_pad,
        object_dimensions=object_dims,
        heads=args.heads,
        dim_head=args.dim_head,
        particle_blocks=args.particle_blocks,
        class_blocks=args.class_blocks,
        ff_hidden_mult=4,
        dim_out=output_dim,
        attn_dropout=0.0,
        ff_dropout=0.0,
        embedding_config_dct=emb_config,
        add_particle_types=arch_cfg.get("add_particle_types", False),
        particle_attention=pa_config,
        first_attn_no_residual=arch_cfg.get("first_attn_no_residual", False),
        sdp_backend=arch_cfg.get("sdp_backend", None),
        valid_type_values=valid_type_values,
    )

    if variant.rank3_enabled:
        from seesawml.models.transformers.rank3_attention.candy import CANDY
        from seesawml.models.transformers.rank3_attention.rank3_config import Rank3Config

        triplet_quantities = variant.triplet_bias_quantities or MASS_DALITZ_FEATURES
        rank3_config = Rank3Config(
            enabled=True,
            num_blocks=variant.num_blocks,
            scoring=variant.scoring,
            value_mode=variant.value_mode,
            mixing=variant.mixing,
            triplet_bias=variant.triplet_bias,
            gate_init_bias=variant.gate_init_bias,
            learnable_temperature=variant.learnable_temperature,
            lazy_init_scale=variant.lazy_init_scale,
            triplet_bias_dim=variant.triplet_bias_dim,
            use_linear_embedder=variant.use_linear_embedder,
            class_attention=variant.class_attention,
            triplet_bias_quantities=triplet_quantities,
            class_value_mode=variant.class_value_mode,
            score_clamp=variant.score_clamp,
            separate_rank3_keys=variant.separate_rank3_keys,
            gradient_checkpointing=variant.gradient_checkpointing,
        )
        model = CANDY(**common_kwargs, rank3_config=rank3_config)
    else:
        model = ParticleTransformer(**common_kwargs)
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ═══════════════════════════════════════════════════════════════════════════════
# Training & evaluation
# ═══════════════════════════════════════════════════════════════════════════════


def unpack_batch(
    weighted_batch: dict,
    object_names: list[str],
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, list[torch.Tensor], list[torch.Tensor | None]]:
    X_events = weighted_batch["events"][0].to(device)
    y = weighted_batch["events"][1].to(device)
    w = weighted_batch["events"][2].to(device) if len(weighted_batch["events"]) > 2 else None
    Xs = [weighted_batch[name][0].to(device) for name in object_names]
    Ts = [weighted_batch[name][3].to(device) for name in object_names]
    return X_events, y, w, Xs, Ts


def train_one_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    dataloader: torch.utils.data.DataLoader,
    max_batches: int,
    object_names: list[str],
    device: torch.device | str = "cpu",
    amp_dtype: torch.dtype | None = None,
    grad_scaler: torch.amp.GradScaler | None = None,
) -> dict[str, float]:
    model.train()
    total_loss, total_n = 0.0, 0
    grad_norms: list[float] = []
    use_amp = amp_dtype is not None
    for i, (wb, _) in enumerate(dataloader):
        if max_batches > 0 and i >= max_batches:
            break
        X_events, y, _w, Xs, Ts = unpack_batch(wb, object_names, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(X_events, *Xs, type_tensors=Ts)
            loss = F.cross_entropy(logits, y)
        if grad_scaler is not None:
            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            grad_scaler.step(optimizer)
            grad_scaler.update()
        else:
            loss.backward()
            total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        grad_norms.append(total_norm.item())
        total_loss += loss.item() * y.size(0)
        total_n += y.size(0)
    return {
        "loss": total_loss / total_n if total_n else float("inf"),
        "grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    max_batches: int,
    object_names: list[str],
    device: torch.device | str = "cpu",
    amp_dtype: torch.dtype | None = None,
    compute_auc: bool = False,
) -> dict[str, Any]:
    model.eval()
    total_loss, total_correct, total_n = 0.0, 0, 0
    class_correct: dict[int, int] = {}
    class_total: dict[int, int] = {}
    use_amp = amp_dtype is not None
    all_probs: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    all_weights: list[torch.Tensor] = []

    for i, (wb, _) in enumerate(dataloader):
        if max_batches > 0 and i >= max_batches:
            break
        X_events, y, w, Xs, Ts = unpack_batch(wb, object_names, device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(X_events, *Xs, type_tensors=Ts)
        total_loss += F.cross_entropy(logits, y, reduction="sum").item()
        preds = logits.argmax(1)
        total_correct += (preds == y).sum().item()
        total_n += y.size(0)

        if compute_auc:
            all_probs.append(torch.softmax(logits.float(), dim=-1).cpu())
            all_labels.append(y.cpu())
            if w is not None:
                all_weights.append(w.cpu())
            else:
                all_weights.append(torch.ones(y.size(0)))

        for cls in y.unique().tolist():
            mask = y == cls
            cls = int(cls)
            class_total[cls] = class_total.get(cls, 0) + int(mask.sum().item())
            class_correct[cls] = class_correct.get(cls, 0) + int((preds[mask] == cls).sum().item())

    per_class_acc = {}
    for cls in sorted(class_total.keys()):
        per_class_acc[cls] = class_correct[cls] / class_total[cls] if class_total[cls] > 0 else 0.0

    result = {
        "loss": total_loss / total_n if total_n else float("inf"),
        "acc": total_correct / total_n if total_n else 0.0,
        "per_class_acc": per_class_acc,
        "per_class_count": class_total,
    }

    if compute_auc and all_probs:
        from sklearn.metrics import roc_auc_score

        probs_cat = torch.cat(all_probs).numpy()
        labels_cat = torch.cat(all_labels).numpy()
        weights_cat = torch.cat(all_weights).numpy()
        n_classes = probs_cat.shape[1]
        per_class_auc = {}
        for cls in range(n_classes):
            binary_labels = (labels_cat == cls).astype(int)
            if 0 < binary_labels.sum() < len(binary_labels):
                per_class_auc[cls] = float(roc_auc_score(binary_labels, probs_cat[:, cls]))
            else:
                per_class_auc[cls] = float("nan")
        result["per_class_auc"] = per_class_auc
        result["macro_auc"] = float(np.nanmean(list(per_class_auc.values())))
        result["per_sample_probs"] = probs_cat
        result["per_sample_labels"] = labels_cat
        result["per_sample_weights"] = weights_cat

    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Rank-3 specific diagnostics
# ═══════════════════════════════════════════════════════════════════════════════


def extract_rank3_diagnostics(model: nn.Module) -> dict[str, Any]:
    """Extract rank-3 specific learned parameters and statistics.

    Returns gate biases, lambda scalars, scoring weight norms, etc.
    """
    from seesawml.models.transformers.rank3_attention.attention import (
        HigherOrderAttention,
        Rank3Attend,
        Rank3ClassAttend,
        Rank3ClassAttentionBlock,
    )

    result: dict[str, Any] = {}

    for name, mod in model.named_modules():
        if isinstance(mod, HigherOrderAttention):
            # Gate: w(x) + bias, sigmoid activation
            gate_bias = mod.gate_w.bias.detach().cpu()
            gate_activation = torch.sigmoid(gate_bias)
            result[f"{name}.gate_bias"] = gate_bias
            result[f"{name}.gate_activation"] = gate_activation

            # Lambda scalars for bias decomposition
            if hasattr(mod, "lambda_2"):
                result[f"{name}.lambda_2"] = mod.lambda_2.detach().cpu()
            result[f"{name}.lambda_3"] = mod.lambda_3.detach().cpu()

        if isinstance(mod, Rank3Attend):
            # Scoring weight norms
            if hasattr(mod, "W_hadamard"):
                w = mod.W_hadamard.detach().cpu()
                result[f"{name}.W_hadamard_norm"] = w.norm(dim=(-2, -1))
            if hasattr(mod, "W_esp"):
                w = mod.W_esp.detach().cpu()
                result[f"{name}.W_esp_norm"] = w.norm(dim=(-2, -1))
            if hasattr(mod, "temperature"):
                result[f"{name}.temperature"] = mod.temperature.detach().cpu()

        if isinstance(mod, Rank3ClassAttentionBlock):
            gate_bias = mod.gate_w.bias.detach().cpu()
            result[f"{name}.cls_gate_bias"] = gate_bias
            result[f"{name}.cls_gate_activation"] = torch.sigmoid(gate_bias)
            result[f"{name}.lambda_pw"] = mod.lambda_pw.detach().cpu()

        if isinstance(mod, Rank3ClassAttend):
            if hasattr(mod, "W_hadamard"):
                result[f"{name}.W_hadamard_norm"] = mod.W_hadamard.detach().cpu().norm(dim=(-2, -1))
            if hasattr(mod, "W_esp"):
                result[f"{name}.W_esp_norm"] = mod.W_esp.detach().cpu().norm(dim=(-2, -1))
            if hasattr(mod, "temperature"):
                result[f"{name}.temperature"] = mod.temperature.detach().cpu()

    return result


class Rank3GateCapture:
    """Capture rank-3 gate activations during forward pass."""

    def __init__(self, model: nn.Module):
        from seesawml.models.transformers.rank3_attention.attention import (
            HigherOrderAttention,
            Rank3ClassAttentionBlock,
        )

        self.gate_values: dict[str, torch.Tensor] = {}
        self._hooks: list[torch.utils.hooks.RemovableHook] = []

        for name, mod in model.named_modules():
            if isinstance(mod, HigherOrderAttention):
                self._hooks.append(mod.gate_w.register_forward_hook(self._make_hook(name)))
            if isinstance(mod, Rank3ClassAttentionBlock):
                self._hooks.append(mod.gate_w.register_forward_hook(self._make_hook(f"{name}.cls_gate")))

    def _make_hook(self, name: str):
        def hook(module, inputs, output):
            # gate_w output: (B, N, H), before sigmoid
            self.gate_values[name] = torch.sigmoid(output.detach().cpu())

        return hook

    def clear(self) -> None:
        self.gate_values.clear()

    def remove(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


class AttentionCapture:
    """Hook-based attention weight capture from Attend modules."""

    def __init__(self, model: nn.Module):
        from seesawml.models.transformers.attention import Attend

        self.weights: dict[str, torch.Tensor] = {}
        self._hooks: list[torch.utils.hooks.RemovableHook] = []
        self._sdp_states: dict[str, bool] = {}

        for name, mod in model.named_modules():
            if isinstance(mod, Attend):
                self._sdp_states[name] = mod.use_sdp
                mod.use_sdp = False
                self._hooks.append(mod.register_forward_hook(self._make_hook(name)))

    def _make_hook(self, name: str):
        def hook(module, inputs, output):
            from einops import rearrange

            q, k, v, scale = inputs[0], inputs[1], inputs[2], inputs[3]
            mask = inputs[4] if len(inputs) > 4 else None
            bias = inputs[5] if len(inputs) > 5 else None
            q = rearrange(q, "b n (h d) -> b h n d", h=module.heads)
            k = rearrange(k, "b n (h d) -> b h n d", h=module.heads)
            dots = torch.einsum("b h i d, b h j d -> b h i j", q, k) * scale
            if mask is not None:
                dots = dots.masked_fill(mask, float("-inf"))
            if bias is not None:
                dots = dots + bias
            attn = torch.nan_to_num(torch.softmax(dots, dim=-1))
            self.weights[name] = attn.detach().cpu()

        return hook

    def clear(self) -> None:
        self.weights.clear()

    def restore_and_remove(self, model: nn.Module) -> None:
        from seesawml.models.transformers.attention import Attend

        for name, mod in model.named_modules():
            if isinstance(mod, Attend) and name in self._sdp_states:
                mod.use_sdp = self._sdp_states[name]
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._sdp_states.clear()


class METGateCapture:
    """Capture MET injection gate values."""

    def __init__(self, model: nn.Module):
        from seesawml.models.transformers.part.met import METInjector

        self.gate_values: torch.Tensor | None = None
        self._hook = None

        for name, mod in model.named_modules():
            if isinstance(mod, METInjector) and mod.mode == "gate":
                self._hook = mod.gate_mlp.register_forward_hook(self._on_gate)
                break

    def _on_gate(self, module, inputs, output):
        self.gate_values = output.detach().cpu()

    def remove(self) -> None:
        if self._hook is not None:
            self._hook.remove()
            self._hook = None


class Rank3AttentionCapture:
    """Capture rank-3 attention weights via _last_alpha attribute."""

    def __init__(self, model: nn.Module):
        self.model = model

    def capture(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Call after a forward pass to collect stored alpha tensors."""
        from seesawml.models.transformers.rank3_attention.attention import (
            HigherOrderAttention,
            Rank3ClassAttend,
        )

        r3_weights: dict[str, torch.Tensor] = {}
        r3_class_weights: dict[str, torch.Tensor] = {}
        for name, mod in self.model.named_modules():
            if isinstance(mod, HigherOrderAttention):
                alpha = getattr(mod.attend_rank3, "_last_alpha", None)
                if alpha is not None:
                    r3_weights[name] = alpha.detach().cpu()
            if isinstance(mod, Rank3ClassAttend):
                alpha = getattr(mod, "_last_alpha", None)
                if alpha is not None:
                    r3_class_weights[name] = alpha.detach().cpu()
        return r3_weights, r3_class_weights


class TripletFeatureGradCapture:
    """Capture gradients w.r.t. triplet features via forward pre-hook."""

    def __init__(self, model: nn.Module):
        self._features_ref: torch.Tensor | None = None
        self._hook = None
        if hasattr(model, "triplet_embedder") and model.triplet_embedder is not None:
            self._hook = model.triplet_embedder.register_forward_pre_hook(self._pre_hook)

    def _pre_hook(self, module, args):
        features = args[0]
        features_grad = features.detach().requires_grad_(True)
        self._features_ref = features_grad
        return (features_grad,) + args[1:]

    def get_feature_grads(self) -> torch.Tensor | None:
        if self._features_ref is not None and self._features_ref.grad is not None:
            return self._features_ref.grad.detach()
        return None

    def clear(self) -> None:
        self._features_ref = None

    def remove(self) -> None:
        if self._hook is not None:
            self._hook.remove()
            self._hook = None


def compute_triplet_feature_gradient_importance(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    max_batches: int,
    object_names: list[str],
    device: torch.device | str = "cpu",
    amp_dtype: torch.dtype | None = None,
) -> dict[str, Any] | None:
    """Compute |d(loss)/d(feature_c)| for each triplet feature channel."""
    if not hasattr(model, "triplet_embedder") or model.triplet_embedder is None:
        return None

    from seesawml.models.transformers.rank3_attention.triplet_features import TripletFeaturesCalculator

    model.eval()
    capture = TripletFeatureGradCapture(model)
    use_amp = amp_dtype is not None

    # Determine which features are active
    r3_cfg = getattr(model, "_rank3_config", None)
    if r3_cfg is not None:
        feature_names = list(r3_cfg.triplet_bias_quantities)
    else:
        feature_names = list(TripletFeaturesCalculator.AVAILABLE)
    C = len(feature_names)
    grad_sum = torch.zeros(C, device=device)
    total_valid = 0

    for batch_idx, (wb, _) in enumerate(dataloader):
        if max_batches > 0 and batch_idx >= max_batches:
            break
        X_events, y, _w, Xs, Ts = unpack_batch(wb, object_names, device)
        model.zero_grad()
        capture.clear()

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(X_events, *Xs, type_tensors=Ts)
            loss = F.cross_entropy(logits, y)
        loss.backward()

        grads = capture.get_feature_grads()
        if grads is not None:
            abs_grad = grads.abs()
            # grads shape: (B, N, N, N, C) or similar
            for c in range(min(C, abs_grad.shape[-1])):
                grad_sum[c] += abs_grad[..., c].sum().item()
            total_valid += abs_grad[..., 0].numel()

    capture.remove()
    model.zero_grad()

    if total_valid == 0:
        return None

    return {
        "feature_names": feature_names,
        "mean_abs_grad": (grad_sum / total_valid).cpu(),
    }


@torch.no_grad()
def extract_full_diagnostics(
    model: nn.Module,
    batch: dict,
    object_names: list[str],
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Full forward pass with all diagnostic captures."""
    model.eval()
    X_events, y, _w, Xs, Ts = unpack_batch(batch, object_names, device)

    result: dict[str, Any] = {}

    x_jagged, x_jagged_valid = model.jagged_preprocessor(*Xs, type_tensors=Ts)
    result["mask"] = x_jagged_valid.cpu()
    result["n_particles"] = (~x_jagged_valid).sum(dim=1).cpu()

    # Pairwise bias
    if model.particle_attention is not None:
        pt, eta, phi, energy, sub_mask = model._extract_kinematics(Xs, x_jagged_valid)
        pairwise_raw, pairwise_mask = model._build_pairwise_features(pt, eta, phi, energy, sub_mask)
        pairwise_bias = model.pairwise_embedder(pairwise_raw, pairwise_mask.unsqueeze(1))
        if model._partial_participation:
            pairwise_bias = model._scatter_pairwise_bias(pairwise_bias, x_jagged.shape[1])
        result["pairwise_bias"] = pairwise_bias.cpu()

        # Triplet features if available (only when particle rank-3 blocks exist)
        if (
            hasattr(model, "_rank3_config")
            and model._rank3_config is not None
            and model._rank3_config.triplet_bias
            and model._rank3_config.num_blocks > 0
        ):
            triplet_raw, triplet_mask = model.triplet_calculator(pt, eta, phi, energy, sub_mask)
            result["triplet_features"] = triplet_raw.cpu()
            result["triplet_mask"] = triplet_mask.cpu()

            triplet_bias = model.triplet_embedder(triplet_raw, triplet_mask)
            result["triplet_bias"] = triplet_bias.cpu()

    # Rank-3 learned parameters
    r3_params = extract_rank3_diagnostics(model)
    result["rank3_params"] = r3_params

    # Forward pass with all hooks
    attn_capture = AttentionCapture(model)
    met_gate_capture = METGateCapture(model)
    r3_gate_capture = Rank3GateCapture(model)
    r3_attn_capture = Rank3AttentionCapture(model)

    _ = model(X_events, *Xs, type_tensors=Ts)

    result["attention_weights"] = dict(attn_capture.weights)
    attn_capture.restore_and_remove(model)

    if met_gate_capture.gate_values is not None:
        result["met_gate_values"] = met_gate_capture.gate_values
    met_gate_capture.remove()

    if r3_gate_capture.gate_values:
        result["r3_gate_values"] = dict(r3_gate_capture.gate_values)
    r3_gate_capture.remove()

    # Rank-3 attention weights (via _last_alpha)
    r3_weights, r3_class_weights = r3_attn_capture.capture()
    if r3_weights:
        result["r3_attention_weights"] = r3_weights
    if r3_class_weights:
        result["r3_class_attention_weights"] = r3_class_weights

    # Weight statistics
    weight_stats: dict[str, dict[str, float]] = {}
    for pname, p in model.named_parameters():
        if p.requires_grad:
            data = p.detach().cpu().float()
            weight_stats[pname] = {
                "mean": data.mean().item(),
                "std": data.std().item(),
                "min": data.min().item(),
                "max": data.max().item(),
                "numel": data.numel(),
            }
    result["weight_stats"] = weight_stats

    return result


@torch.no_grad()
def extract_averaged_attention(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    max_batches: int,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Accumulate attention weights averaged over many events."""
    model.eval()
    object_names = model.object_names
    object_slices = {k: v for k, v in model.object_slices.items()}

    attn_sum: dict[str, torch.Tensor] = {}
    count: torch.Tensor | None = None
    n_events = 0

    for batch_idx, (wb, _) in enumerate(dataloader):
        if max_batches > 0 and batch_idx >= max_batches:
            break

        X_events, y, _w, Xs, Ts = unpack_batch(wb, object_names, device)
        x_jagged, x_jagged_valid = model.jagged_preprocessor(*Xs, type_tensors=Ts)
        valid = (~x_jagged_valid).cpu()
        B, N = valid.shape

        valid_pair = valid.unsqueeze(2) & valid.unsqueeze(1)

        if count is None:
            count = torch.zeros(N, N, dtype=torch.float64)
        count += valid_pair.sum(dim=0).double()

        capture = AttentionCapture(model)
        _ = model(X_events, *Xs, type_tensors=Ts)
        capture.restore_and_remove(model)

        for layer_name, aw in capture.weights.items():
            # Skip class attention layers (non-square: query=CLS, key=CLS+particles)
            if aw.shape[-2] != aw.shape[-1] or aw.shape[-1] != N:
                continue
            aw_cpu = aw.cpu().double()
            if layer_name not in attn_sum:
                attn_sum[layer_name] = torch.zeros_like(aw_cpu[0])
            attn_sum[layer_name] += (aw_cpu * valid_pair.unsqueeze(1).double()).sum(dim=0)

        n_events += B

    assert count is not None
    count_safe = count.clamp(min=1)

    result: dict[str, Any] = {
        "n_events": n_events,
        "object_slices": object_slices,
        "object_names": list(object_names),
        "count": count,
    }

    avg_attn = {}
    for layer_name, s in attn_sum.items():
        avg_attn[layer_name] = (s / count_safe.unsqueeze(0)).float()
    result["avg_attention"] = avg_attn

    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Per-epoch rank-3 tracking
# ═══════════════════════════════════════════════════════════════════════════════


def track_rank3_per_epoch(model: nn.Module) -> dict[str, Any]:
    """Snapshot rank-3 gate and lambda values for per-epoch tracking."""
    snapshot: dict[str, Any] = {}
    r3_params = extract_rank3_diagnostics(model)
    for k, v in r3_params.items():
        if isinstance(v, torch.Tensor):
            snapshot[k] = v.clone()
    return snapshot


# ═══════════════════════════════════════════════════════════════════════════════
# Printing
# ═══════════════════════════════════════════════════════════════════════════════


def print_header(text: str) -> None:
    width = 80
    print(f"\n{'=' * width}")
    print(f"  {text}")
    print(f"{'=' * width}")


def print_variant_table(variants: list[VariantConfig]) -> None:
    print_header("VARIANT CONFIGURATIONS")
    fmt = "{:<24s} {:>3s} {:>6s} {:>8s} {:>4s} {:>3s} {:>3s} {:>4s} {:>5s}  {}"
    print(fmt.format("Name", "R3", "Value", "ClsValue", "Bias", "Blk", "Cls", "Dim", "Feats", "Description"))
    print("-" * 120)
    for v in variants:
        n_feats = "-"
        if v.rank3_enabled and v.triplet_bias:
            n_feats = str(len(v.triplet_bias_quantities)) if v.triplet_bias_quantities else "3"
        dim_str = str(v.embed_dim_override) if v.embed_dim_override else "-"
        print(
            fmt.format(
                v.name,
                "Y" if v.rank3_enabled else "N",
                v.value_mode if v.rank3_enabled else "-",
                v.class_value_mode if v.class_attention else "-",
                "Y" if v.triplet_bias and v.rank3_enabled else "N",
                str(v.num_blocks) if v.rank3_enabled else "-",
                "Y" if v.class_attention else "N",
                dim_str,
                n_feats,
                v.description,
            ),
        )


def print_epoch_table(all_results: dict[str, dict], num_epochs: int) -> None:
    print_header("EPOCH-BY-EPOCH TRAINING / VALIDATION LOSS")
    names = [n for n in all_results if "train_losses" in all_results[n]]
    if not names:
        print("  (no variants completed training)")
        return

    hdr = f"{'Epoch':>5s}"
    for n in names:
        hdr += f"  {n + '_tr':>20s}  {n + '_val':>20s}"
    print(hdr)
    print("-" * (5 + 44 * len(names)))

    for ep in range(num_epochs):
        row = f"{ep + 1:5d}"
        for n in names:
            tl = all_results[n]["train_losses"][ep]
            vl = all_results[n]["val_losses"][ep]
            row += f"  {tl:20.6f}  {vl:20.6f}"
        print(row)


def print_summary_table(all_results: dict[str, dict]) -> None:
    print_header("FINAL SUMMARY")

    # Show failed variants
    failed = {n: r for n, r in all_results.items() if "error" in r and "train_losses" not in r}
    if failed:
        print("  Failed variants:")
        for n, r in failed.items():
            print(f"    {n}: {r['error'][:80]}")
        print()

    # Filter to completed variants for the rest of the table
    completed = {n: r for n, r in all_results.items() if "train_losses" in r}
    if not completed:
        print("  (no variants completed training)")
        return

    baseline = completed.get("baseline")
    baseline_params = baseline["param_count"] if baseline else None
    baseline_val_loss = baseline["val_loss"] if baseline else None

    fmt = "{:<24s} {:>10s} {:>10s} {:>12s} {:>12s} {:>10s} {:>10s} {:>10s} {:>8s}"
    print(
        fmt.format(
            "Variant",
            "Params",
            "+Params",
            "Init Loss",
            "Final Loss",
            "Val Loss",
            "Val Acc",
            "Macro AUC",
            "Time(s)",
        ),
    )
    print("-" * 125)
    for name, r in completed.items():
        dp = ""
        if baseline_params is not None and name != "baseline":
            diff = r["param_count"] - baseline_params
            dp = f"{diff:+,}"
        macro_auc = r.get("macro_auc", float("nan"))
        auc_str = f"{macro_auc:.4f}" if not np.isnan(macro_auc) else "N/A"
        print(
            fmt.format(
                name,
                f"{r['param_count']:,}",
                dp,
                f"{r['train_losses'][0]:.6f}",
                f"{r['train_losses'][-1]:.6f}",
                f"{r['val_loss']:.6f}",
                f"{r['val_acc']:.4f}",
                auc_str,
                f"{r['train_time']:.1f}",
            ),
        )

    # Per-class accuracy
    print_header("PER-CLASS ACCURACY")
    first_result = next(iter(completed.values()))
    classes = sorted(first_result["per_class_acc"].keys())
    class_counts = first_result["per_class_count"]
    hdr = f"{'Variant':22s}"
    for cls in classes:
        hdr += f"  {'cls_' + str(cls) + f'(n={class_counts.get(cls, 0)})':>18s}"
    print(hdr)
    print("-" * (22 + 20 * len(classes)))
    for name, r in completed.items():
        row = f"{name:22s}"
        for cls in classes:
            row += f"  {r['per_class_acc'].get(cls, 0.0):18.4f}"
        print(row)

    # Rankings
    for rank_key, rank_label, reverse in [
        ("train_losses", "final training loss", False),
        ("val_loss", "validation loss", False),
        ("val_acc", "validation accuracy", True),
    ]:
        print_header(f"RANKING (by {rank_label})")
        if rank_key == "train_losses":
            ranked = sorted(completed.items(), key=lambda x: x[1]["train_losses"][-1])
            best = ranked[0][1]["train_losses"][-1]
        else:
            ranked = sorted(
                completed.items(),
                key=lambda x: x[1][rank_key],
                reverse=reverse,
            )
            best = ranked[0][1][rank_key]

        for i, (name, r) in enumerate(ranked):
            val = r["train_losses"][-1] if rank_key == "train_losses" else r[rank_key]
            delta = f"  ({val - best:+.6f})" if i > 0 else ""
            pct = ""
            if baseline_val_loss is not None and rank_key == "val_loss":
                improvement = (baseline_val_loss - r["val_loss"]) / baseline_val_loss * 100
                pct = f"  [{improvement:+.1f}% vs baseline]"
            print(f"  {i + 1}. {name:22s}  {val:.6f}{delta}{pct}")


def print_rank3_diagnostics(all_diagnostics: dict[str, dict]) -> None:
    print_header("RANK-3 DIAGNOSTICS")
    for vname, diag in all_diagnostics.items():
        r3p = diag.get("rank3_params", {})
        if not r3p:
            print(f"\n--- {vname}: no rank-3 parameters ---")
            continue

        print(f"\n--- {vname} ---")

        for k, v in sorted(r3p.items()):
            if (
                "cls_gate_activation" in k
                or "lambda_pw" in k
                or "gate_activation" in k
                or "lambda" in k
                or "norm" in k
                or "temperature" in k
            ):
                print(f"  {k}: [{', '.join(f'{x:.4f}' for x in v.tolist())}]")

        if "r3_gate_values" in diag:
            for layer, gv in diag["r3_gate_values"].items():
                # gv: (B, N, H)
                print(
                    f"  R3 gate [{layer}]: mean={gv.mean():.4f}, "
                    f"std={gv.std():.4f}, "
                    f"per-head=[{', '.join(f'{gv[:, :, h].mean():.4f}' for h in range(gv.shape[-1]))}]",
                )

        if "triplet_bias" in diag:
            tb = diag["triplet_bias"]
            print(
                f"  Triplet bias: shape={list(tb.shape)}, "
                f"min={tb.min():.4f}, max={tb.max():.4f}, "
                f"mean={tb.mean():.4f}, std={tb.std():.4f}",
            )

        if "triplet_features" in diag:
            tf = diag["triplet_features"]
            tm = diag["triplet_mask"]
            valid = tf[~tm]
            print(
                f"  Triplet features: shape={list(tf.shape)}, "
                f"valid range=[{valid.min():.3f}, {valid.max():.3f}], "
                f"mean={valid.mean():.3f}",
            )

        # Attention entropy
        if "attention_weights" in diag:
            for lname, aw in sorted(diag["attention_weights"].items()):
                entropy = -(aw * aw.clamp(min=1e-10).log()).sum(-1).mean(dim=(0, 2))
                print(f"  Attn [{lname}]: entropy/head=[{', '.join(f'{e:.2f}' for e in entropy)}]")


# ═══════════════════════════════════════════════════════════════════════════════
# CSV output
# ═══════════════════════════════════════════════════════════════════════════════


def save_csv(
    all_results: dict[str, dict],
    output_dir: str,
    sig_results: dict[str, dict[str, Any]] | None = None,
) -> str:
    path = os.path.join(output_dir, "summary.csv")
    first_result = next(iter(all_results.values()))
    classes = sorted(first_result["per_class_acc"].keys())

    # Collect feature importance names across all variants
    feat_names: list[str] = []
    for r in all_results.values():
        fi = r.get("feature_importance")
        if fi is not None:
            feat_names = fi["feature_names"]
            break

    fieldnames = [
        "variant",
        "params",
        "init_train_loss",
        "final_train_loss",
        "val_loss",
        "val_acc",
        "macro_auc",
        "train_time_s",
    ] + [f"acc_class_{cls}" for cls in classes]
    fieldnames += [f"auc_class_{cls}" for cls in classes]
    fieldnames += [f"feat_imp_{fn}" for fn in feat_names]
    # Physics significance columns
    if sig_results:
        fieldnames += [
            "scan_Z_sum",
            "scan_Z_disc",
            "binned_Z_sum",
            "binned_Z_disc",
        ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for name, r in all_results.items():
            row = {
                "variant": name,
                "params": r["param_count"],
                "init_train_loss": f"{r['train_losses'][0]:.6f}",
                "final_train_loss": f"{r['train_losses'][-1]:.6f}",
                "val_loss": f"{r['val_loss']:.6f}",
                "val_acc": f"{r['val_acc']:.6f}",
                "macro_auc": f"{r.get('macro_auc', float('nan')):.6f}",
                "train_time_s": f"{r['train_time']:.1f}",
            }
            for cls in classes:
                row[f"acc_class_{cls}"] = f"{r['per_class_acc'].get(cls, 0.0):.6f}"
                row[f"auc_class_{cls}"] = f"{r.get('per_class_auc', {}).get(cls, float('nan')):.6f}"
            fi = r.get("feature_importance")
            for fn in feat_names:
                if fi is not None and fn in fi["feature_names"]:
                    idx = fi["feature_names"].index(fn)
                    row[f"feat_imp_{fn}"] = f"{fi['mean_abs_grad'][idx]:.6f}"
                else:
                    row[f"feat_imp_{fn}"] = ""
            # Physics significance
            if sig_results and name in sig_results:
                s = sig_results[name]
                row["scan_Z_sum"] = f"{s['scan_max_Z_sum']:.4f}"
                row["scan_Z_disc"] = f"{s['scan_max_Z_disc']:.4f}"
                row["binned_Z_sum"] = f"{s['binned_Z_sum']:.4f}"
                row["binned_Z_disc"] = f"{s['binned_Z_disc']:.4f}"
            writer.writerow(row)

    log.info(f"Saved CSV: {path}")
    return path


# ═══════════════════════════════════════════════════════════════════════════════
# Physics significance (Asimov Z)
# ═══════════════════════════════════════════════════════════════════════════════


def compute_physics_significance(
    all_results: dict[str, dict],
    signal_indices: list[int],
    background_indices: list[int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute Asimov significance for each variant.

    Uses SeeSawML's scan_significance (threshold cut) and
    binned_significance (shape-based) on the multiclass softmax output.
    """
    from seesawml.signal.training.significance import (
        binned_significance,
        compute_signal_score,
        scan_significance,
    )

    if background_indices is None:
        # Everything not signal is background
        first = next(iter(all_results.values()))
        probs = first.get("per_sample_probs")
        if probs is None:
            return {}
        n_classes = probs.shape[1]
        background_indices = [i for i in range(n_classes) if i not in signal_indices]

    results: dict[str, dict[str, Any]] = {}
    for name, r in all_results.items():
        probs = r.get("per_sample_probs")
        labels = r.get("per_sample_labels")
        weights = r.get("per_sample_weights")
        if probs is None or labels is None:
            continue

        if weights is None:
            weights = np.ones(len(labels), dtype=np.float64)

        is_signal = np.isin(labels, signal_indices)

        # Sum of signal class probabilities as score
        score_sum = compute_signal_score(probs, signal_indices)
        # Log-likelihood discriminant for better separation
        score_disc = compute_signal_score(
            probs,
            signal_indices,
            background_indices,
            use_discriminant=True,
        )

        scan_sum = scan_significance(score_sum, weights, is_signal)
        scan_disc = scan_significance(score_disc, weights, is_signal)
        binned_sum = binned_significance(score_sum, weights, is_signal)
        binned_disc = binned_significance(score_disc, weights, is_signal)

        results[name] = {
            "scan_max_Z_sum": scan_sum.max_significance,
            "scan_threshold_sum": scan_sum.optimal_threshold,
            "scan_max_Z_disc": scan_disc.max_significance,
            "scan_threshold_disc": scan_disc.optimal_threshold,
            "binned_Z_sum": binned_sum.integrated_significance,
            "binned_Z_disc": binned_disc.integrated_significance,
            # Keep full objects for plotting
            "scan_result_sum": scan_sum,
            "scan_result_disc": scan_disc,
            "binned_result_sum": binned_sum,
            "binned_result_disc": binned_disc,
        }

    return results


def print_significance_table(
    sig_results: dict[str, dict[str, Any]],
    signal_indices: list[int],
) -> None:
    if not sig_results:
        return
    print_header(f"PHYSICS SIGNIFICANCE (signal classes = {signal_indices})")
    fmt = "{:<24s} {:>12s} {:>12s} {:>12s} {:>12s}"
    print(
        fmt.format(
            "Variant",
            "Scan Z(sum)",
            "Scan Z(disc)",
            "Binned Z(sum)",
            "Binned Z(disc)",
        ),
    )
    print("-" * 80)

    # Sort by binned_Z_disc descending
    ranked = sorted(sig_results.items(), key=lambda x: x[1]["binned_Z_disc"], reverse=True)
    for name, s in ranked:
        print(
            fmt.format(
                name,
                f"{s['scan_max_Z_sum']:.3f}",
                f"{s['scan_max_Z_disc']:.3f}",
                f"{s['binned_Z_sum']:.3f}",
                f"{s['binned_Z_disc']:.3f}",
            ),
        )


def plot_significance_scan(
    sig_results: dict[str, dict[str, Any]],
    output_dir: str,
) -> None:
    """Plot significance vs threshold scan for all variants."""
    if not sig_results:
        return

    fig, (ax_sum, ax_disc) = plt.subplots(1, 2, figsize=(14, 6))

    for name, s in sig_results.items():
        scan_sum = s["scan_result_sum"]
        scan_disc = s["scan_result_disc"]
        ax_sum.plot(
            scan_sum.thresholds,
            scan_sum.significances,
            label=f"{name} (Z={scan_sum.max_significance:.2f})",
            linewidth=1.5,
        )
        ax_disc.plot(
            scan_disc.thresholds,
            scan_disc.significances,
            label=f"{name} (Z={scan_disc.max_significance:.2f})",
            linewidth=1.5,
        )

    for ax, title in [(ax_sum, "P(signal) score"), (ax_disc, "Log-discriminant score")]:
        ax.set_xlabel("Threshold")
        ax.set_ylabel("Asimov significance Z")
        ax.set_title(f"Significance scan — {title}")
        ax.legend(fontsize=7, loc="best")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "significance_scan.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log.info(f"Saved significance scan: {path}")


def plot_significance_summary(
    sig_results: dict[str, dict[str, Any]],
    output_dir: str,
) -> None:
    """Bar chart comparing significance metrics across variants."""
    if not sig_results:
        return

    names = list(sig_results.keys())
    n = len(names)
    x = np.arange(n)
    width = 0.2

    fig, ax = plt.subplots(figsize=(max(10, n * 1.2), 6))

    metrics = [
        ("scan_max_Z_sum", "Scan Z (sum)"),
        ("scan_max_Z_disc", "Scan Z (disc)"),
        ("binned_Z_sum", "Binned Z (sum)"),
        ("binned_Z_disc", "Binned Z (disc)"),
    ]
    for i, (key, label) in enumerate(metrics):
        vals = [sig_results[nm][key] for nm in names]
        offset = (i - len(metrics) / 2 + 0.5) * width
        ax.bar(x + offset, vals, width, label=label, alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Asimov significance Z")
    ax.set_title("Physics Significance Comparison")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    path = os.path.join(output_dir, "significance_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log.info(f"Saved significance comparison: {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Plotting
# ═══════════════════════════════════════════════════════════════════════════════


def plot_training_curves(all_results: dict[str, dict], output_dir: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(22, 6))

    for name, r in all_results.items():
        epochs = range(1, len(r["train_losses"]) + 1)
        axes[0].plot(epochs, r["train_losses"], label=name, linewidth=1.5)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training Loss")
    axes[0].legend(fontsize=7, loc="upper right")
    axes[0].grid(True, alpha=0.3)

    for name, r in all_results.items():
        epochs = range(1, len(r["val_losses"]) + 1)
        axes[1].plot(epochs, r["val_losses"], label=name, linewidth=1.5)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].set_title("Validation Loss")
    axes[1].legend(fontsize=7, loc="upper right")
    axes[1].grid(True, alpha=0.3)

    names = list(all_results.keys())
    train_losses = [all_results[n]["train_losses"][-1] for n in names]
    val_losses = [all_results[n]["val_loss"] for n in names]

    x = np.arange(len(names))
    w = 0.35
    axes[2].bar(x - w / 2, train_losses, w, label="Train", alpha=0.8)
    axes[2].bar(x + w / 2, val_losses, w, label="Val", alpha=0.8)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names, rotation=45, ha="right", fontsize=7)
    axes[2].set_ylabel("Loss")
    axes[2].set_title("Final Losses")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    path = os.path.join(output_dir, "training_curves.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log.info(f"Saved training curves: {path}")


def plot_gradient_norms(all_results: dict[str, dict], output_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    for name, r in all_results.items():
        epochs = range(1, len(r["grad_norms"]) + 1)
        ax.plot(epochs, r["grad_norms"], label=name, linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Gradient Norm (pre-clip)")
    ax.set_title("Gradient Norms per Epoch")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, "gradient_norms.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log.info(f"Saved gradient norms: {path}")


def plot_rank3_gate_evolution(all_results: dict[str, dict], output_dir: str) -> None:
    """Plot per-head rank-3 gate activation over training epochs."""
    r3_variants = {k: v for k, v in all_results.items() if v.get("r3_epoch_snapshots")}
    if not r3_variants:
        return

    n_variants = len(r3_variants)
    fig, axes = plt.subplots(1, n_variants, figsize=(6 * n_variants, 5), squeeze=False)

    for i, (vname, r) in enumerate(r3_variants.items()):
        ax = axes[0, i]
        snapshots = r["r3_epoch_snapshots"]
        epochs = range(1, len(snapshots) + 1)

        # Collect gate activations across epochs
        gate_keys = [k for k in snapshots[0].keys() if "gate_activation" in k]
        for gk in gate_keys:
            values = [s[gk] for s in snapshots]
            n_heads = values[0].shape[0]
            for h in range(n_heads):
                vals = [v[h].item() for v in values]
                ax.plot(epochs, vals, label=f"{gk.split('.')[-2]} h{h}", linewidth=1.2)

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Gate activation (sigmoid)")
        ax.set_title(f"{vname} — Rank-3 Gate Evolution")
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.5)
        ax.legend(fontsize=6, loc="best")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)

    plt.tight_layout()
    path = os.path.join(output_dir, "r3_gate_evolution.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log.info(f"Saved rank-3 gate evolution: {path}")


def plot_lambda_evolution(all_results: dict[str, dict], output_dir: str) -> None:
    """Plot lambda_2, lambda_3 bias decomposition scalars over epochs."""
    r3_variants = {k: v for k, v in all_results.items() if v.get("r3_epoch_snapshots")}
    if not r3_variants:
        return

    n_variants = len(r3_variants)
    fig, axes = plt.subplots(2, n_variants, figsize=(6 * n_variants, 8), squeeze=False)

    for i, (vname, r) in enumerate(r3_variants.items()):
        snapshots = r["r3_epoch_snapshots"]
        epochs = range(1, len(snapshots) + 1)

        for row, tag in enumerate(["lambda_2", "lambda_3"]):
            ax = axes[row, i]
            keys = [k for k in snapshots[0].keys() if tag in k]
            for lk in keys:
                values = [s[lk] for s in snapshots]
                n_heads = values[0].shape[0]
                for h in range(n_heads):
                    vals = [v[h].item() for v in values]
                    ax.plot(
                        epochs,
                        vals,
                        label=f"{lk.split('.')[-2]} h{h}",
                        linewidth=1.2,
                    )
            ax.set_xlabel("Epoch")
            ax.set_ylabel(tag)
            ax.set_title(f"{vname} — {tag}")
            ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.5)
            ax.legend(fontsize=6, loc="best")
            ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "lambda_evolution.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log.info(f"Saved lambda evolution: {path}")


def plot_r3_class_gate_evolution(all_results: dict[str, dict], output_dir: str) -> None:
    """Plot per-head rank-3 class gate activation over training epochs."""
    r3_variants = {k: v for k, v in all_results.items() if v.get("r3_epoch_snapshots")}
    # Filter to variants that have cls_gate_activation keys
    r3_variants = {
        k: v
        for k, v in r3_variants.items()
        if v["r3_epoch_snapshots"] and any("cls_gate_activation" in sk for sk in v["r3_epoch_snapshots"][0])
    }
    if not r3_variants:
        return

    n_variants = len(r3_variants)
    fig, axes = plt.subplots(1, n_variants, figsize=(6 * n_variants, 5), squeeze=False)

    for i, (vname, r) in enumerate(r3_variants.items()):
        ax = axes[0, i]
        snapshots = r["r3_epoch_snapshots"]
        epochs = range(1, len(snapshots) + 1)

        gate_keys = [k for k in snapshots[0].keys() if "cls_gate_activation" in k]
        for gk in gate_keys:
            values = [s[gk] for s in snapshots]
            n_heads = values[0].shape[0]
            for h in range(n_heads):
                vals = [v[h].item() for v in values]
                ax.plot(epochs, vals, label=f"{gk.split('.')[-2]} h{h}", linewidth=1.2)

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Gate activation (sigmoid)")
        ax.set_title(f"{vname} — Rank-3 Class Gate Evolution")
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.5)
        ax.legend(fontsize=6, loc="best")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)

    plt.tight_layout()
    path = os.path.join(output_dir, "r3_class_gate_evolution.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log.info(f"Saved rank-3 class gate evolution: {path}")


def plot_lambda_pw_evolution(all_results: dict[str, dict], output_dir: str) -> None:
    """Plot lambda_pw (pairwise bias scaling in class attention) over epochs."""
    r3_variants = {k: v for k, v in all_results.items() if v.get("r3_epoch_snapshots")}
    r3_variants = {
        k: v
        for k, v in r3_variants.items()
        if v["r3_epoch_snapshots"] and any("lambda_pw" in sk for sk in v["r3_epoch_snapshots"][0])
    }
    if not r3_variants:
        return

    n_variants = len(r3_variants)
    fig, axes = plt.subplots(1, n_variants, figsize=(6 * n_variants, 5), squeeze=False)

    for i, (vname, r) in enumerate(r3_variants.items()):
        ax = axes[0, i]
        snapshots = r["r3_epoch_snapshots"]
        epochs = range(1, len(snapshots) + 1)

        keys = [k for k in snapshots[0].keys() if "lambda_pw" in k]
        for lk in keys:
            values = [s[lk] for s in snapshots]
            n_heads = values[0].shape[0]
            for h in range(n_heads):
                vals = [v[h].item() for v in values]
                ax.plot(
                    epochs,
                    vals,
                    label=f"{lk.split('.')[-2]} h{h}",
                    linewidth=1.2,
                )
        ax.set_xlabel("Epoch")
        ax.set_ylabel("lambda_pw")
        ax.set_title(f"{vname} — lambda_pw")
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.5)
        ax.legend(fontsize=6, loc="best")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "r3_class_lambda_pw_evolution.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log.info(f"Saved lambda_pw evolution: {path}")


def plot_triplet_bias_slices(all_diagnostics: dict[str, dict], output_dir: str, sample_idx: int = 0) -> None:
    """Plot 2D slices of the rank-3 triplet bias tensor for selected query particles."""
    tb_variants = {k: v for k, v in all_diagnostics.items() if "triplet_bias" in v}
    if not tb_variants:
        return

    tdir = os.path.join(output_dir, "triplet_bias_slices")
    os.makedirs(tdir, exist_ok=True)

    for vname, diag in tb_variants.items():
        tb = diag["triplet_bias"][sample_idx]  # (H, N, N, N)
        n_particles = int(diag["n_particles"][sample_idx])
        H = tb.shape[0]

        # Show slices for query particles 0, 1, 2 (head 0)
        n_queries = min(3, n_particles)
        fig, axes = plt.subplots(1, n_queries, figsize=(5 * n_queries, 4.5))
        if n_queries == 1:
            axes = [axes]

        for qi in range(n_queries):
            ax = axes[qi]
            sl = tb[0, qi, :n_particles, :n_particles].numpy()
            vmax = max(abs(sl.min()), abs(sl.max()))
            if vmax == 0:
                vmax = 1.0
            im = ax.imshow(sl, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
            ax.set_title(f"query i={qi}, head 0", fontsize=9)
            ax.set_xlabel("Particle k")
            ax.set_ylabel("Particle j")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        fig.suptitle(
            f"{vname} — Triplet bias B_ijk slices (sample {sample_idx})",
            fontsize=11,
        )
        plt.tight_layout()
        path = os.path.join(tdir, f"{vname}_triplet_bias_slices.png")
        fig.savefig(path, dpi=120)
        plt.close(fig)

    log.info(f"Saved triplet bias slices: {tdir}/")


def plot_triplet_feature_distributions(all_diagnostics: dict[str, dict], output_dir: str) -> None:
    """Histogram of each triplet feature channel across all valid triplets."""
    tf_variants = {k: v for k, v in all_diagnostics.items() if "triplet_features" in v}
    if not tf_variants:
        return

    from seesawml.models.transformers.rank3_attention.triplet_features import TripletFeaturesCalculator

    feature_names = list(TripletFeaturesCalculator.AVAILABLE)

    for vname, diag in tf_variants.items():
        tf = diag["triplet_features"]  # (B, N, N, N, C)
        tm = diag["triplet_mask"]  # (B, N, N, N)
        C = tf.shape[-1]
        n_feats = min(C, len(feature_names))

        fig, axes = plt.subplots(1, n_feats, figsize=(4 * n_feats, 4), squeeze=False)

        for c in range(n_feats):
            ax = axes[0, c]
            vals = tf[..., c][~tm].numpy()
            ax.hist(vals, bins=80, alpha=0.7, density=True)
            ax.set_title(feature_names[c], fontsize=9)
            ax.set_xlabel("Value")
            ax.set_ylabel("Density")
            ax.grid(True, alpha=0.3)

        fig.suptitle(f"{vname} — Triplet Feature Distributions (valid triplets)", fontsize=11)
        plt.tight_layout()
        path = os.path.join(output_dir, f"{vname}_triplet_features.png")
        fig.savefig(path, dpi=120)
        plt.close(fig)

    log.info(f"Saved triplet feature distributions: {output_dir}/")


def plot_attention_heatmaps(
    all_diagnostics: dict[str, dict],
    output_dir: str,
    sample_idx: int = 0,
) -> None:
    attn_dir = os.path.join(output_dir, "attention_heatmaps")
    os.makedirs(attn_dir, exist_ok=True)

    for vname, diag in all_diagnostics.items():
        if "attention_weights" not in diag:
            continue

        attn_layers = sorted(diag["attention_weights"].keys())
        # Filter to particle layers
        particle_layers = [
            l for l in attn_layers if "particle" in l or (len(l.split(".")) >= 3 and "block" in l.split(".")[-3])
        ]
        if not particle_layers:
            particle_layers = attn_layers

        for layer_name in particle_layers:
            aw = diag["attention_weights"][layer_name]
            aw_sample = aw[sample_idx]
            n_heads = aw_sample.shape[0]
            n_particles = int(diag["n_particles"][sample_idx])
            aw_valid = aw_sample[:, :n_particles, :n_particles].numpy()

            cols = min(n_heads, 4)
            rows = (n_heads + cols - 1) // cols
            fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows))
            if n_heads == 1:
                axes = np.array([[axes]])
            elif rows == 1:
                axes = axes[np.newaxis, :]
            elif cols == 1:
                axes = axes[:, np.newaxis]

            for h in range(n_heads):
                r, c = h // cols, h % cols
                ax = axes[r, c]
                im = ax.imshow(aw_valid[h], cmap="viridis", vmin=0, aspect="auto")
                ax.set_title(f"Head {h}", fontsize=9)
                ax.set_xlabel("Key")
                ax.set_ylabel("Query")
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            for h in range(n_heads, rows * cols):
                r, c = h // cols, h % cols
                axes[r, c].set_visible(False)

            safe_layer = layer_name.replace(".", "_")
            fig.suptitle(f"{vname} — {layer_name} (sample {sample_idx})", fontsize=11)
            plt.tight_layout()
            path = os.path.join(attn_dir, f"{vname}_{safe_layer}.png")
            fig.savefig(path, dpi=120)
            plt.close(fig)

    log.info(f"Saved attention heatmaps: {attn_dir}/")


def _build_position_labels(
    object_slices: dict[str, slice],
) -> tuple[list[str], list[int]]:
    labels: list[str] = []
    boundaries: list[int] = []
    abbrev: dict[str, str] = {}
    for name in object_slices:
        a = name[0].upper()
        if a in abbrev.values():
            a = name[:2].capitalize()
        abbrev[name] = a

    for name, sl in object_slices.items():
        boundaries.append(sl.start)
        a = abbrev[name]
        for i in range(sl.stop - sl.start):
            labels.append(f"{a}{i}")
    return labels, boundaries


def plot_averaged_attention_heatmaps(all_avg_diagnostics: dict[str, dict], output_dir: str) -> None:
    attn_dir = os.path.join(output_dir, "attention_heatmaps_averaged")
    os.makedirs(attn_dir, exist_ok=True)

    for vname, diag in all_avg_diagnostics.items():
        if "avg_attention" not in diag:
            continue

        object_slices = diag["object_slices"]
        n_events = diag["n_events"]
        pos_labels, boundaries = _build_position_labels(object_slices)

        attn_layers = sorted(diag["avg_attention"].keys())
        particle_layers = [
            l for l in attn_layers if "particle" in l or (len(l.split(".")) >= 3 and "block" in l.split(".")[-3])
        ]
        if not particle_layers:
            particle_layers = attn_layers

        for layer_name in particle_layers:
            avg_aw = diag["avg_attention"][layer_name]
            n_heads = avg_aw.shape[0]
            N = avg_aw.shape[1]

            cols = min(n_heads, 4)
            rows = (n_heads + cols - 1) // cols
            fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4 * rows))
            if n_heads == 1:
                axes = np.array([[axes]])
            elif rows == 1:
                axes = axes[np.newaxis, :]
            elif cols == 1:
                axes = axes[:, np.newaxis]

            for h in range(n_heads):
                r, c = h // cols, h % cols
                ax = axes[r, c]
                aw_h = avg_aw[h, :N, :N].numpy()
                im = ax.imshow(aw_h, cmap="viridis", vmin=0, aspect="auto")
                ax.set_title(f"Head {h}", fontsize=9)
                ax.set_xlabel("Key")
                ax.set_ylabel("Query")
                if len(pos_labels) >= N:
                    ax.set_xticks(range(N))
                    ax.set_yticks(range(N))
                    ax.set_xticklabels(pos_labels[:N], fontsize=5, rotation=90)
                    ax.set_yticklabels(pos_labels[:N], fontsize=5)
                for b in boundaries:
                    if 0 < b < N:
                        ax.axhline(
                            b - 0.5,
                            color="white",
                            linewidth=0.8,
                            linestyle="--",
                            alpha=0.7,
                        )
                        ax.axvline(
                            b - 0.5,
                            color="white",
                            linewidth=0.8,
                            linestyle="--",
                            alpha=0.7,
                        )
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            for h in range(n_heads, rows * cols):
                r, c = h // cols, h % cols
                axes[r, c].set_visible(False)

            safe_layer = layer_name.replace(".", "_")
            fig.suptitle(
                f"{vname} — {layer_name} (avg over {n_events} events)",
                fontsize=11,
            )
            plt.tight_layout()
            path = os.path.join(attn_dir, f"{vname}_{safe_layer}.png")
            fig.savefig(path, dpi=150)
            plt.close(fig)

    log.info(f"Saved averaged attention heatmaps: {attn_dir}/")


def plot_type_level_attention(all_avg_diagnostics: dict[str, dict], output_dir: str) -> None:
    attn_dir = os.path.join(output_dir, "attention_heatmaps_averaged")
    os.makedirs(attn_dir, exist_ok=True)

    for vname, diag in all_avg_diagnostics.items():
        if "avg_attention" not in diag:
            continue

        object_slices = diag["object_slices"]
        type_names = list(object_slices.keys())
        n_types = len(type_names)
        n_events = diag["n_events"]
        count = diag["count"]

        attn_layers = sorted(diag["avg_attention"].keys())
        particle_layers = [
            l for l in attn_layers if "particle" in l or (len(l.split(".")) >= 3 and "block" in l.split(".")[-3])
        ]
        if not particle_layers:
            particle_layers = attn_layers

        for layer_name in particle_layers:
            avg_aw = diag["avg_attention"][layer_name]
            n_heads = avg_aw.shape[0]

            type_attn = np.zeros((n_heads, n_types, n_types))
            for qi, qname in enumerate(type_names):
                sq = object_slices[qname]
                for ki, kname in enumerate(type_names):
                    sk = object_slices[kname]
                    block = avg_aw[:, sq.start : sq.stop, sk.start : sk.stop]
                    block_count = count[sq.start : sq.stop, sk.start : sk.stop]
                    if block_count.sum() > 0:
                        type_attn[:, qi, ki] = (block * block_count.unsqueeze(0)).sum(
                            dim=(1, 2),
                        ).numpy() / block_count.sum().item()

            cols = min(n_heads, 4)
            rows = (n_heads + cols - 1) // cols
            fig, axes = plt.subplots(rows, cols, figsize=(3.5 * cols, 3 * rows))
            if n_heads == 1:
                axes = np.array([[axes]])
            elif rows == 1:
                axes = axes[np.newaxis, :]
            elif cols == 1:
                axes = axes[:, np.newaxis]

            for h in range(n_heads):
                r, c = h // cols, h % cols
                ax = axes[r, c]
                im = ax.imshow(type_attn[h], cmap="viridis", vmin=0, aspect="auto")
                ax.set_xticks(range(n_types))
                ax.set_yticks(range(n_types))
                ax.set_xticklabels(type_names, fontsize=8)
                ax.set_yticklabels(type_names, fontsize=8)
                ax.set_title(f"Head {h}", fontsize=9)
                ax.set_xlabel("Key type")
                ax.set_ylabel("Query type")
                for qi in range(n_types):
                    for ki in range(n_types):
                        ax.text(
                            ki,
                            qi,
                            f"{type_attn[h, qi, ki]:.3f}",
                            ha="center",
                            va="center",
                            fontsize=7,
                            color="white" if type_attn[h, qi, ki] < 0.5 * type_attn[h].max() else "black",
                        )
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            for h in range(n_heads, rows * cols):
                r, c = h // cols, h % cols
                axes[r, c].set_visible(False)

            safe_layer = layer_name.replace(".", "_")
            fig.suptitle(
                f"{vname} — {layer_name} type-level (avg {n_events} events)",
                fontsize=11,
            )
            plt.tight_layout()
            path = os.path.join(attn_dir, f"{vname}_{safe_layer}_type_level.png")
            fig.savefig(path, dpi=150)
            plt.close(fig)

    log.info(f"Saved type-level attention heatmaps: {attn_dir}/")


def plot_r3_gate_distribution(all_diagnostics: dict[str, dict], output_dir: str) -> None:
    """Histogram of rank-3 gate activations per variant."""
    gated = {k: v for k, v in all_diagnostics.items() if "r3_gate_values" in v}
    if not gated:
        return

    n = len(gated)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), squeeze=False)

    for i, (vname, diag) in enumerate(gated.items()):
        ax = axes[0, i]
        for layer, gv in diag["r3_gate_values"].items():
            # gv: (B, N, H) — already sigmoided
            flat = gv.flatten().numpy()
            ax.hist(flat, bins=80, alpha=0.6, density=True, label=layer.split(".")[-2])
        ax.axvline(0.5, color="r", linestyle="--", linewidth=1, label="0.5")
        ax.set_xlabel("Gate value (sigmoid)")
        ax.set_ylabel("Density")
        ax.set_title(f"{vname}\nmean={flat.mean():.4f}")
        ax.legend(fontsize=7)
        ax.set_xlim(0, 1)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "r3_gate_distribution.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log.info(f"Saved rank-3 gate distribution: {path}")


def plot_scoring_weight_comparison(all_diagnostics: dict[str, dict], output_dir: str) -> None:
    """Bar chart comparing scoring weight norms across variants and heads."""
    r3_variants = {
        k: v for k, v in all_diagnostics.items() if any("norm" in kk for kk in v.get("rank3_params", {}).keys())
    }
    if not r3_variants:
        return

    fig, ax = plt.subplots(figsize=(12, 5))
    x_offset = 0
    x_positions = []
    x_labels = []

    for vname, diag in r3_variants.items():
        r3p = diag["rank3_params"]
        norm_keys = sorted(k for k in r3p.keys() if "norm" in k)
        for nk in norm_keys:
            norms = r3p[nk]
            n_heads = norms.shape[0]
            positions = np.arange(n_heads) + x_offset
            ax.bar(positions, norms.numpy(), width=0.7, alpha=0.7)
            for h in range(n_heads):
                x_positions.append(positions[h])
                short_name = nk.split(".")[-1].replace("_norm", "")
                x_labels.append(f"{vname}\n{short_name}\nh{h}")
            x_offset += n_heads + 1

    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels, fontsize=6, rotation=45, ha="right")
    ax.set_ylabel("Frobenius Norm")
    ax.set_title("Scoring Weight Norms per Head")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    path = os.path.join(output_dir, "scoring_weight_norms.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    log.info(f"Saved scoring weight norms: {path}")


def plot_r3_attention_by_type(all_diagnostics: dict[str, dict], output_dir: str) -> None:
    """Heatmap of rank-3 class attention by particle-pair type."""
    for vname, diag in all_diagnostics.items():
        r3_cls = diag.get("r3_class_attention_weights")
        if not r3_cls:
            continue

        obj_slices = None
        for name, mod_diag in all_diagnostics.items():
            if name == vname and "attention_weights" in mod_diag:
                break

        # Try to get object_slices from the model (stored at capture time)
        # For simplicity, use the mask to infer slices from first layer
        for layer_name, alpha in r3_cls.items():
            # alpha: (B, H, N, N)
            alpha_mean = alpha.mean(dim=0)  # (H, N, N) averaged over batch
            H = alpha_mean.shape[0]

            cols = min(H, 4)
            rows = (H + cols - 1) // cols
            fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4 * rows))
            if H == 1:
                axes = np.array([[axes]])
            elif rows == 1:
                axes = axes[np.newaxis, :]
            elif cols == 1:
                axes = axes[:, np.newaxis]

            for h in range(H):
                r, c = h // cols, h % cols
                ax = axes[r, c]
                # alpha_jk: which particle pairs CLS attends to
                aw_h = alpha_mean[h].numpy()
                N = aw_h.shape[0]
                im = ax.imshow(aw_h, cmap="viridis", vmin=0, aspect="auto")
                ax.set_title(f"Head {h}", fontsize=9)
                ax.set_xlabel("Particle k")
                ax.set_ylabel("Particle j")
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            for h in range(H, rows * cols):
                r, c = h // cols, h % cols
                axes[r, c].set_visible(False)

            safe_layer = layer_name.replace(".", "_")
            fig.suptitle(f"{vname} — Rank-3 class attention (batch-avg)", fontsize=11)
            plt.tight_layout()
            path = os.path.join(output_dir, f"{vname}_{safe_layer}_r3_class_attn.png")
            fig.savefig(path, dpi=150)
            plt.close(fig)

    log.info(f"Saved rank-3 class attention plots: {output_dir}/")


def plot_triplet_feature_importance(all_results: dict[str, dict], output_dir: str) -> None:
    """Bar chart of mean |gradient| per triplet feature."""
    feat_variants = {k: v for k, v in all_results.items() if v.get("feature_importance")}
    if not feat_variants:
        return

    n = len(feat_variants)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), squeeze=False)

    for i, (vname, r) in enumerate(feat_variants.items()):
        ax = axes[0, i]
        fi = r["feature_importance"]
        names = fi["feature_names"]
        values = fi["mean_abs_grad"].numpy()
        x = np.arange(len(names))
        ax.bar(x, values, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Mean |gradient|")
        ax.set_title(f"{vname}", fontsize=10)
        ax.grid(True, alpha=0.3, axis="y")

    fig.suptitle("Triplet Feature Gradient Importance", fontsize=12)
    plt.tight_layout()
    path = os.path.join(output_dir, "triplet_feature_importance.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log.info(f"Saved triplet feature importance: {path}")


def plot_per_class_auc(all_results: dict[str, dict], output_dir: str) -> None:
    """Grouped bar chart of per-class AUC across variants."""
    auc_variants = {k: v for k, v in all_results.items() if "per_class_auc" in v}
    if not auc_variants:
        return

    first = next(iter(auc_variants.values()))
    classes = sorted(first["per_class_auc"].keys())
    n_classes = len(classes)
    n_variants = len(auc_variants)
    variant_names = list(auc_variants.keys())

    fig, ax = plt.subplots(figsize=(max(12, n_classes * 1.5), 6))
    x = np.arange(n_classes)
    width = 0.8 / n_variants

    for i, vname in enumerate(variant_names):
        aucs = [auc_variants[vname]["per_class_auc"].get(cls, float("nan")) for cls in classes]
        offset = (i - n_variants / 2 + 0.5) * width
        ax.bar(x + offset, aucs, width, label=vname, alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Class {c}" for c in classes], fontsize=8)
    ax.set_ylabel("AUC (one-vs-rest)")
    ax.set_title("Per-Class AUC")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(0.5, 1.0)

    plt.tight_layout()
    path = os.path.join(output_dir, "per_class_auc.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log.info(f"Saved per-class AUC: {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Data
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    p.add_argument("--scaler-path", default=DEFAULT_SCALER_PATH)
    p.add_argument("--scaler-extra-hash", default=DEFAULT_SCALER_EXTRA_HASH)
    p.add_argument("--dataset-config", default=DEFAULT_DATASET_CONFIG)
    p.add_argument("--model-config", default=DEFAULT_MODEL_CONFIG)

    # Training
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument(
        "--train-batches",
        type=int,
        default=0,
        help="Max batches per training epoch (0 = all)",
    )
    p.add_argument(
        "--val-batches",
        type=int,
        default=0,
        help="Max batches per val epoch (0 = all)",
    )
    p.add_argument(
        "--all-piles",
        action="store_true",
        help="Use all HDF5 piles (90/10 train/val split)",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="Batch size (rank-3 triplet embedder needs ~1GB per 256 events at N=19)",
    )
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--scheduler",
        choices=["none", "cosine"],
        default="none",
    )
    p.add_argument("--deterministic", action="store_true")
    p.add_argument(
        "--compile",
        action="store_true",
        help="Use torch.compile + TF32 for faster training",
    )
    p.add_argument(
        "--amp",
        choices=["off", "bf16", "fp16"],
        default="off",
        help="Mixed precision: bf16 (recommended) or fp16 with grad scaler",
    )
    p.add_argument("--device", default=DEFAULT_DEVICE)

    # Architecture
    p.add_argument("--embed-dim", type=int, default=32)
    p.add_argument("--particle-blocks", type=int, default=2)
    p.add_argument("--class-blocks", type=int, default=1)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dim-head", type=int, default=8)

    # Architecture overrides
    p.add_argument(
        "--pt-wide-dim",
        type=int,
        default=48,
        help="Embedding dim for pt_wide variant (param matching)",
    )

    # Output
    p.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    p.add_argument(
        "--avg-batches",
        type=int,
        default=10,
        help="Number of val batches to average attention over (0 = skip)",
    )
    p.add_argument(
        "--grad-importance-batches",
        type=int,
        default=5,
        help="Number of val batches for triplet feature gradient importance",
    )
    p.add_argument(
        "--signal-classes",
        type=int,
        nargs="*",
        default=None,
        help="Class indices to treat as signal for Asimov significance "
        "(e.g., --signal-classes 0 for ttH_cc). If not set, significance is skipped.",
    )

    # Variants
    p.add_argument(
        "--variants",
        nargs="*",
        default=None,
        help="Subset of variant names to run (default: all)",
    )

    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    if args.deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False

    if args.compile:
        torch.set_float32_matmul_precision("high")
        log.info("torch.compile enabled with TF32 matmul precision")

    # AMP setup
    amp_dtype: torch.dtype | None = None
    grad_scaler: torch.amp.GradScaler | None = None
    if args.amp == "bf16":
        amp_dtype = torch.bfloat16
        log.info("AMP enabled with bfloat16")
    elif args.amp == "fp16":
        amp_dtype = torch.float16
        grad_scaler = torch.amp.GradScaler("cuda")
        log.info("AMP enabled with float16 + GradScaler")

    log.info(f"Using device: {device}")

    # Select variants
    if args.variants:
        variants = [v for v in VARIANTS if v.name in args.variants]
        if not variants:
            log.error(f"No matching variants. Available: {[v.name for v in VARIANTS]}")
            sys.exit(1)
    else:
        variants = list(VARIANTS)

    # Apply CLI overrides to variant configs
    for v in variants:
        if v.name == "pt_wide" and v.embed_dim_override is not None:
            # Allow CLI to override pt_wide embedding dim
            object.__setattr__(v, "embed_dim_override", args.pt_wide_dim)

    print_variant_table(variants)

    log.info("Building dataloaders...")
    train_loader, val_loader, selection = build_dataloaders(args)

    # Grab one batch for diagnostics
    diag_batch_wb, _ = next(iter(val_loader))

    all_results: dict[str, dict] = {}
    all_diagnostics: dict[str, dict] = {}
    all_avg_diagnostics: dict[str, dict] = {}

    for variant in variants:
        print_header(f"TRAINING: {variant.name}")
        log.info(f"  {variant.description}")

        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

        try:
            model = build_fresh_model(selection, variant, args).to(device)
            n_params = count_parameters(model)
            log.info(f"  Parameters: {n_params:,}")

            # Compile for training speed; keep original for hook-based diagnostics
            train_model = torch.compile(model) if args.compile else model

            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
            scheduler = None
            if args.scheduler == "cosine":
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=args.epochs,
                    eta_min=args.lr * 0.01,
                )

            train_losses = []
            val_losses = []
            grad_norms = []
            r3_epoch_snapshots: list[dict] = []

            t0 = time.time()
            for epoch in range(args.epochs):
                train_metrics = train_one_epoch(
                    train_model,
                    optimizer,
                    train_loader,
                    args.train_batches,
                    model.object_names,
                    device,
                    amp_dtype=amp_dtype,
                    grad_scaler=grad_scaler,
                )
                train_losses.append(train_metrics["loss"])
                grad_norms.append(train_metrics["grad_norm"])

                val_metrics = evaluate(
                    train_model,
                    val_loader,
                    args.val_batches,
                    model.object_names,
                    device,
                    amp_dtype=amp_dtype,
                )
                val_losses.append(val_metrics["loss"])

                # Track rank-3 params each epoch
                if variant.rank3_enabled:
                    r3_epoch_snapshots.append(track_rank3_per_epoch(model))

                if scheduler is not None:
                    scheduler.step()
                if (epoch + 1) % 5 == 0 or epoch == 0:
                    gate_info = ""
                    if r3_epoch_snapshots:
                        snap = r3_epoch_snapshots[-1]
                        gate_keys = [k for k in snap.keys() if "gate_activation" in k]
                        if gate_keys:
                            gv = snap[gate_keys[0]]
                            gate_info = f", r3_gate=[{', '.join(f'{x:.3f}' for x in gv.tolist())}]"
                    log.info(
                        f"  Epoch {epoch + 1:3d}/{args.epochs}: "
                        f"train_loss={train_metrics['loss']:.6f}, "
                        f"val_loss={val_metrics['loss']:.6f}, "
                        f"grad_norm={train_metrics['grad_norm']:.4f}"
                        f"{gate_info}",
                    )

            train_time = time.time() - t0

            # Final evaluation (with AUC)
            final_val = evaluate(
                train_model,
                val_loader,
                args.val_batches,
                model.object_names,
                device,
                amp_dtype=amp_dtype,
                compute_auc=True,
            )
            log.info(f"  Val loss={final_val['loss']:.6f}, acc={final_val['acc']:.4f}")
            if "macro_auc" in final_val:
                log.info(f"  Macro AUC: {final_val['macro_auc']:.4f}")
            log.info(f"  Per-class acc: {final_val['per_class_acc']}")
            log.info(f"  Training time: {train_time:.1f}s")

            # Triplet feature gradient importance
            feat_importance = None
            if variant.rank3_enabled and variant.triplet_bias:
                log.info("  Computing triplet feature gradient importance...")
                feat_importance = compute_triplet_feature_gradient_importance(
                    model,
                    val_loader,
                    args.grad_importance_batches,
                    model.object_names,
                    device,
                    amp_dtype=amp_dtype,
                )
                if feat_importance is not None:
                    fi = feat_importance
                    log.info(f"  Feature importance: {dict(zip(fi['feature_names'], fi['mean_abs_grad'].tolist()))}")

            all_results[variant.name] = {
                "train_losses": train_losses,
                "val_losses": val_losses,
                "grad_norms": grad_norms,
                "val_loss": final_val["loss"],
                "val_acc": final_val["acc"],
                "per_class_acc": final_val["per_class_acc"],
                "per_class_count": final_val["per_class_count"],
                "per_class_auc": final_val.get("per_class_auc", {}),
                "macro_auc": final_val.get("macro_auc", float("nan")),
                "param_count": n_params,
                "train_time": train_time,
                "r3_epoch_snapshots": r3_epoch_snapshots if variant.rank3_enabled else [],
                "feature_importance": feat_importance,
                "per_sample_probs": final_val.get("per_sample_probs"),
                "per_sample_labels": final_val.get("per_sample_labels"),
                "per_sample_weights": final_val.get("per_sample_weights"),
            }

            log.info("  Extracting diagnostics...")
            diag = extract_full_diagnostics(model, diag_batch_wb, model.object_names, device)
            all_diagnostics[variant.name] = diag

            if args.avg_batches > 0:
                log.info(f"  Extracting averaged attention over {args.avg_batches} val batches...")
                avg_diag = extract_averaged_attention(model, val_loader, args.avg_batches, device)
                all_avg_diagnostics[variant.name] = avg_diag

        except Exception as e:
            log.error(
                f"  FAILED during training of {variant.name}: {e}",
                exc_info=True,
            )
            all_results.setdefault(variant.name, {})["error"] = str(e)
            continue
        finally:
            # Free GPU memory before next variant
            model = train_model = optimizer = scheduler = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # --- Physics significance ---
    sig_results: dict[str, dict[str, Any]] = {}
    if args.signal_classes:
        log.info(f"Computing physics significance (signal={args.signal_classes})...")
        sig_results = compute_physics_significance(
            all_results,
            signal_indices=args.signal_classes,
        )

    # --- Output ---
    print_epoch_table(all_results, args.epochs)
    print_summary_table(all_results)
    if sig_results:
        print_significance_table(sig_results, signal_indices=args.signal_classes)
    print_rank3_diagnostics(all_diagnostics)

    log.info("Generating plots...")
    plot_training_curves(all_results, args.output_dir)
    plot_gradient_norms(all_results, args.output_dir)
    plot_rank3_gate_evolution(all_results, args.output_dir)
    plot_lambda_evolution(all_results, args.output_dir)
    plot_r3_class_gate_evolution(all_results, args.output_dir)
    plot_lambda_pw_evolution(all_results, args.output_dir)
    plot_r3_gate_distribution(all_diagnostics, args.output_dir)
    plot_scoring_weight_comparison(all_diagnostics, args.output_dir)
    plot_triplet_bias_slices(all_diagnostics, args.output_dir)
    plot_triplet_feature_distributions(all_diagnostics, args.output_dir)
    plot_attention_heatmaps(all_diagnostics, args.output_dir)

    if all_avg_diagnostics:
        plot_averaged_attention_heatmaps(all_avg_diagnostics, args.output_dir)
        plot_type_level_attention(all_avg_diagnostics, args.output_dir)

    # New Phase 2 plots
    plot_r3_attention_by_type(all_diagnostics, args.output_dir)
    plot_triplet_feature_importance(all_results, args.output_dir)
    plot_per_class_auc(all_results, args.output_dir)
    if sig_results:
        plot_significance_scan(sig_results, args.output_dir)
        plot_significance_summary(sig_results, args.output_dir)

    csv_path = save_csv(all_results, args.output_dir, sig_results=sig_results)

    # Save raw results
    results_path = os.path.join(args.output_dir, "results.pt")
    # Exclude large per-sample arrays from saved results
    _skip_keys = {"per_sample_probs", "per_sample_labels", "per_sample_weights"}
    save_data = {
        "results": {k: {kk: vv for kk, vv in v.items() if kk not in _skip_keys} for k, v in all_results.items()},
        "significance": {
            k: {kk: vv for kk, vv in v.items() if not kk.startswith(("scan_result_", "binned_result_"))}
            for k, v in sig_results.items()
        }
        if sig_results
        else {},
        "diagnostics": {k: {kk: vv for kk, vv in v.items()} for k, v in all_diagnostics.items()},
        "args": vars(args),
        "variants": [(v.name, v.__dict__) for v in variants],
    }
    if all_avg_diagnostics:
        save_data["avg_diagnostics"] = {k: {kk: vv for kk, vv in v.items()} for k, v in all_avg_diagnostics.items()}
    torch.save(save_data, results_path)
    log.info(f"Saved raw results: {results_path}")

    print_header("DONE")
    log.info(f"All outputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
