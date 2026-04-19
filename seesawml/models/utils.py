import copy
import dataclasses
import logging
import os
import re
from typing import Any, Type

import numpy as np
import torch
import torch.nn as nn
from f9columnar.hdf5_dataloader import get_column_selection
from f9columnar.ml.nn_scalers import NNDatasetScaler
from f9columnar.ml.scalers import CategoricalFeatureScaler, NumerCategDatasetScaler
from f9columnar.utils.hdf5_dataloader_helpers import ColumnSelection, column_selection_from_dict
from f9columnar.utils.helpers import load_json, load_pickle
from omegaconf import DictConfig, ListConfig, open_dict

from seesawml.models.deep_sets import FlatDeepSets, JaggedDeepsets
from seesawml.models.embeddings.config import (
    FlatPreprocessorConfig,
    PLEConfig,
    PostEmbeddingsConfig,
    build_flat_preprocessor_config,
    build_jagged_preprocessor_config,
)
from seesawml.models.embeddings.preprocessors import FlatPreprocessor
from seesawml.models.ensembles import EnsembleNet
from seesawml.models.mlp import MLP
from seesawml.models.new_embeddings import (
    Composer,
    PerFieldFeatureScaler,
    build_composer,
    collect_field_scaler_types,
    numer_key,
)
from seesawml.models.nn_modules import BaseLightningModule
from seesawml.models.res_net import ResNet
from seesawml.models.stream_fuser import StreamFuser
from seesawml.models.transformers.attention_config import build_attention_config
from seesawml.models.transformers.event_transformer import EventTransformer
from seesawml.models.transformers.part.config import build_particle_attention_config
from seesawml.models.transformers.part.particle_transformer import ParticleTransformer
from seesawml.models.transformers.set_transformer import SetTransformer

# Legacy models awaiting migration to the stream-native ParticleTransformer /
# new attention API. Re-enable once their import chains and forward signatures
# are updated.
# from seesawml.models.transformers.part.low_rank_bias import LowRankBiasParticleTransformer
# from seesawml.models.transformers.rank3_attention.candy import CANDY
# from seesawml.models.transformers.rank3_attention.config import (
#     build_rank3_config_from_particle_attention,
#     build_routing_config_from_particle_attention,
# )
from seesawml.utils.helpers import get_hash_key


def get_categories(
    dataset_conf: DictConfig, categ_columns: list[str], postfix: str
) -> tuple[np.ndarray | None, list[dict[float, int]] | None]:
    if len(categ_columns) == 0:
        return None, None

    feature_scaling = dataset_conf.get("feature_scaling", None)

    if feature_scaling is None:
        raise ValueError("Feature scaling must be enabled! Run the preprocessing script first.")

    scaler_path = feature_scaling.save_path

    if scaler_path is None:
        raise ValueError("Scaler path must be provided!")

    if not os.path.exists(scaler_path):
        scaler_path = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "scalers")
        logging.warning(f"Using fallback scaler path: {scaler_path}")

    categ_scaler: CategoricalFeatureScaler | None

    categ_scaler = CategoricalFeatureScaler("categorical", save_path=scaler_path)
    categ_scaler = categ_scaler.load(categ_columns, postfix=postfix, extra_hash=get_hash_key(dataset_conf))

    if categ_scaler is None:
        raise RuntimeError("Failed to load categorical feature scaler!")

    unique_categories = categ_scaler.get_unique_categories()
    # list of ints with the number of categories for each categorical column
    num_categories = [len(unique_categories[col]) for col in unique_categories.keys()]

    return np.array(num_categories), categ_scaler.categories


def get_ple_config(embedding_config: DictConfig, dataset_conf: DictConfig) -> PLEConfig | None:
    """Utility function to extract PLE config from embedding config and dataset config."""
    if embedding_config.get("ple", None) is None:
        return None

    n_bins = dataset_conf.get("ple_bins", None)

    if n_bins is None:
        raise ValueError("ple_bins must be specified in dataset_config for using PLE!")

    if isinstance(embedding_config["ple"], DictConfig):
        embeddings_ple_config = dict(embedding_config["ple"])
    elif embedding_config["ple"] is True:
        embeddings_ple_config = {}
    else:
        return None

    return PLEConfig(
        n_bins=n_bins,
        ple_file_hash_str=get_hash_key(dataset_conf, extra_str=str(n_bins)),
        learn_bins=embeddings_ple_config.get("learn_bins", False),
        uniform_bins=embeddings_ple_config.get("uniform_bins", False),
        act=embeddings_ple_config.get("act", None),
        dropout=embeddings_ple_config.get("dropout", 0.0),
        norm_type=embeddings_ple_config.get("norm_type", None),
    )


def _infer_composer_cardinalities(
    selection: ColumnSelection, dataset_conf: DictConfig
) -> dict[str, dict[str, int]]:
    """Return ``{modality: {column: cardinality}}`` derived from fitted categorical scalers.

    Used to auto-fill `cardinality` for categorical fields in the composer
    config when it is not set inline in the YAML.
    """
    cardinalities: dict[str, dict[str, int]] = {}
    for modality_name in selection.keys():
        categ_cols = list(selection[modality_name].categ_columns)
        if not categ_cols:
            continue
        try:
            _, categories_list = get_categories(dataset_conf, categ_cols, postfix=modality_name)
        except Exception as exc:  # scaler missing on disk, non-fatal — inline cardinality can still be used
            logging.warning(
                f"Could not derive categorical cardinalities for modality '{modality_name}': {exc}"
            )
            continue
        if categories_list is None:
            continue
        cardinalities[modality_name] = {col: len(cats) for col, cats in zip(categ_cols, categories_list)}
    return cardinalities


def _build_per_field_feature_scaler(
    selection: ColumnSelection,
    dataset_conf: DictConfig,
    field_transforms: dict[str, dict[str, str]],
) -> PerFieldFeatureScaler | None:
    """Load per-type numer scalers + a single categ scaler and wrap them in a
    :class:`PerFieldFeatureScaler`.

    Each distinct scaler type referenced in ``field_transforms`` triggers one
    :class:`NumerCategDatasetScaler` load (numer-only) from disk — the user is
    responsible for having fitted pickle files on disk for every type they
    reference in the composer config.

    The categorical scaler is loaded once (independent of numer type) and
    always applied per-modality, mapping raw category values to sequential
    indices.

    Returns ``None`` if no NN-scaler fields are declared AND no categorical
    scaler is configured.
    """
    feature_scaling = dataset_conf.get("feature_scaling", None)
    if feature_scaling is None:
        return None

    scaler_path = feature_scaling.get("save_path", None)
    extra_hash = get_hash_key(dataset_conf)
    categ_scaler_type = feature_scaling.get("categ_scaler_type", None)

    needed_types: set[str] = {t for ft in field_transforms.values() for t in ft.values()}

    numer_modules: dict[str, nn.Module] = {}
    for scaler_type in sorted(needed_types):
        util = NumerCategDatasetScaler(
            selection,
            numer_scaler_type=scaler_type,
            categ_scaler_type=None,
            scaler_path=scaler_path,
            extra_hash=extra_hash,
        )
        # NNDatasetScaler builds per-modality NN wrappers from `util`; we
        # extract the numer sub-scalers and key them by (modality, type).
        typed = NNDatasetScaler(util, selection)
        for mod_name, sub in typed.numer_scalers.items():
            numer_modules[numer_key(mod_name, scaler_type)] = sub

    categ_modules: dict[str, nn.Module] = {}
    if categ_scaler_type is not None:
        categ_util = NumerCategDatasetScaler(
            selection,
            numer_scaler_type=None,
            categ_scaler_type=categ_scaler_type,
            scaler_path=scaler_path,
            extra_hash=extra_hash,
        )
        categ_wrap = NNDatasetScaler(categ_util, selection)
        for mod_name, sub in categ_wrap.categ_scalers.items():
            categ_modules[mod_name] = sub

    if not numer_modules and not categ_modules:
        return None

    logging.info(
        f"Loaded per-field NN scalers — numer types={sorted(needed_types)} "
        f"({len(numer_modules)} sub-scalers), categ type={categ_scaler_type} ({len(categ_modules)} sub-scalers)."
    )

    return PerFieldFeatureScaler(
        numer_scalers=numer_modules,
        categ_scalers=categ_modules,
        field_transforms=field_transforms,
    )


def build_model_composer(
    model_conf: DictConfig, selection: ColumnSelection, dataset_conf: DictConfig
) -> Composer | None:
    """Build a :class:`Composer` from top-level ``composer`` + ``embedders``
    sections of ``model_conf``.

    Returns ``None`` when ``model_conf`` has neither section. Categorical
    cardinalities are auto-filled from fitted categorical scalers, and a
    :class:`PerFieldFeatureScaler` is loaded with one fitted sklearn scaler
    per ``(modality, type)`` combination declared in the embedders config's
    ``FieldSpec.transform`` values.
    """
    composer_cfg = model_conf.get("composer", None)
    embedders_cfg = model_conf.get("embedders", None)
    if composer_cfg is None and embedders_cfg is None:
        return None
    if composer_cfg is None:
        raise ValueError("Found `embedders:` at top level but no `composer:` section.")
    if embedders_cfg is None:
        raise ValueError("Found `composer:` at top level but no `embedders:` section.")

    cardinalities = _infer_composer_cardinalities(selection, dataset_conf)
    field_transforms = collect_field_scaler_types(embedders_cfg)
    nn_scaler = _build_per_field_feature_scaler(selection, dataset_conf, field_transforms)

    logging.info(
        f"Building Composer (embedders={list(embedders_cfg.keys())}, "
        f"nn_scaler={'on' if nn_scaler is not None else 'off'})."
    )
    return build_composer(composer_cfg, embedders_cfg, cardinalities=cardinalities, nn_scaler=nn_scaler)


_STREAM_FUSER_LIST_KEYS = ("pre_backbone_groups", "cross_attn_groups", "pass_through_groups")


def build_model_stream_fuser(model_conf: DictConfig) -> StreamFuser | None:
    """Build a :class:`StreamFuser` from ``model_conf.stream_fuser``, if configured.

    Returns ``None`` when the model config has no ``stream_fuser`` section.
    The fuser sits between the composer and the backbone, routing side-token
    groups: ``pre_backbone_groups`` get prepended into main before the
    backbone; ``cross_attn_groups`` stay in ``side`` and run a single
    cross-attention block after the backbone; ``pass_through_groups`` are
    left untouched.
    """
    cfg = model_conf.get("stream_fuser", None)
    if cfg is None:
        return None

    # OmegaConf ListConfig → plain list[str] for the group kwargs.
    kwargs = dict(cfg)
    for key in _STREAM_FUSER_LIST_KEYS:
        if key in kwargs and kwargs[key] is not None:
            kwargs[key] = [str(x) for x in kwargs[key]]
    if "sdp_backend" in kwargs and kwargs["sdp_backend"] is not None:
        kwargs["sdp_backend"] = dict(kwargs["sdp_backend"])

    logging.info(
        "Building StreamFuser ("
        f"pre_backbone={kwargs.get('pre_backbone_groups', [])}, "
        f"cross_attn={kwargs.get('cross_attn_groups', [])}, "
        f"pass_through={kwargs.get('pass_through_groups', [])})."
    )
    return StreamFuser(**kwargs)


def get_nn_dataset_scaler(selection: ColumnSelection, dataset_conf: DictConfig) -> NNDatasetScaler | None:
    feature_scaling_config = dataset_conf.get("feature_scaling", None)

    numer_scaler_type = feature_scaling_config.get("numer_scaler_type", None)
    categ_scaler_type = feature_scaling_config.get("categ_scaler_type", None)

    if numer_scaler_type is None and categ_scaler_type is None:
        return None

    scaler_util = NumerCategDatasetScaler(
        selection,
        numer_scaler_type=numer_scaler_type,
        categ_scaler_type=categ_scaler_type,
        scaler_path=feature_scaling_config.get("save_path", None),
        extra_hash=get_hash_key(dataset_conf),
    )

    numer_str = f"numer={numer_scaler_type}" if numer_scaler_type else "numer=disabled"
    categ_str = f"categ={categ_scaler_type}" if categ_scaler_type else "categ=disabled"
    logging.info(f"Loading NNDatasetScaler ({numer_str}, {categ_str}).")

    return NNDatasetScaler(scaler_util, selection)


def _build_events_network(
    selection: ColumnSelection,
    dataset_conf: DictConfig,
    architecture_config: DictConfig,
    override_model_name: str | None = None,  # ignore what is in config and use this model name instead
) -> nn.Module:
    # get selected columns for events dataset and model name
    events_selection = selection["events"]
    model_name = architecture_config.model

    # setup embedding config for jagged models
    if override_model_name is not None:
        model_name = override_model_name

    # setup numer and categ columns
    categ_columns = events_selection.categ_columns
    numer_columns_idx = events_selection.offset_numer_columns_idx
    categ_columns_idx = events_selection.offset_categ_columns_idx

    # setup categories for embedding layers
    categories, _ = get_categories(dataset_conf, categ_columns, postfix="events")

    # setup classes and output dimension
    classes = dataset_conf.get("classes", None)
    if classes is not None:
        output_dim = len(classes)
    else:
        output_dim = 1

    if output_dim == 2:
        output_dim = 1

    output_dim = architecture_config.get("output_dim", output_dim)

    # setup embedding config
    embedding_config = architecture_config.get("embeddings", None)
    post_embeddings_config = architecture_config.get("post_embeddings", None)

    if embedding_config is not None:
        embedding_config = dict(embedding_config)
    else:
        embedding_config = {}

    if post_embeddings_config is not None:
        embedding_config["post_embeddings_dct"] = dict(post_embeddings_config)

    # setup PLE config
    ple_config = get_ple_config(embedding_config, dataset_conf)
    embedding_config.pop("ple", None)

    embedding_config["ple_config"] = ple_config

    # build nn scaler
    nn_scaler = get_nn_dataset_scaler(selection, dataset_conf)

    if ple_config is not None and nn_scaler is not None and nn_scaler.numer_scaling_enabled:
        raise ValueError("PLE scaling cannot be used together with numerical scaling!")

    # build flat preprocessor config (shared across flat models, except "embeddings" which is special)
    flat_embedding_dim = embedding_config.get("embedding_dim", architecture_config.get("n_hidden", 128))
    preprocessor_config = build_flat_preprocessor_config(
        embedding_dim=flat_embedding_dim,
        embedding_config_dct=embedding_config,
        disable_embeddings=architecture_config.get("disable_embeddings", False),
    )

    # build the model
    model: nn.Module
    if model_name == "embeddings":
        flat_embedding_config = architecture_config.get("flat_embeddings", {})
        flat_ple_config = get_ple_config(flat_embedding_config, dataset_conf)

        embedding_dim = flat_embedding_config.get("embedding_dim", None)
        if embedding_dim is None:
            embedding_dim = architecture_config.get("embedding_dim", 64)

        reduction = flat_embedding_config.get("reduction", "mean")

        flat_embeddings_fuse = architecture_config.get("flat_embeddings_fuse", {})
        if flat_embeddings_fuse.get("mode", None) == "attn" or flat_embeddings_fuse.get("mode", None) == "res_attn":
            logging.info("Setting embedding reduction to None for attention-based fusion.")
            reduction = None

        if flat_embeddings_fuse.get("mode", None) == "cat":
            if embedding_dim % 2 != 0:
                raise ValueError("Embedding dimension must be even when using 'cat' fusion for flat embeddings.")
            embedding_dim = embedding_dim // 2

        post_flat_embeddings = architecture_config.get("post_flat_embeddings", None)
        if post_flat_embeddings is not None:
            post_flat_embeddings = PostEmbeddingsConfig(**dict(post_flat_embeddings))

        flat_config = FlatPreprocessorConfig(
            embedding_dim=embedding_dim,
            reduction=reduction,
            numer_feature_wise_linear=flat_embedding_config.get("numer_feature_wise_linear", False),
            post_embeddings=post_flat_embeddings,
            ple=flat_ple_config,
            disable_embeddings=flat_embedding_config.get("disable_embeddings", False),
        )

        model = FlatPreprocessor(
            config=flat_config,
            numer_idx=numer_columns_idx,
            categ_idx=categ_columns_idx,
            categories=categories,
            nn_scaler=nn_scaler,
        )
    elif model_name == "MLP":
        if architecture_config.get("layers_dim", None) is None:
            layers_dim = None
        else:
            layers_dim = [architecture_config["input_dim"]] + architecture_config["layers_dim"] + [output_dim]

        n_layers = architecture_config.get("n_layers", None)

        model = MLP(
            numer_idx=numer_columns_idx,
            categ_idx=categ_columns_idx,
            preprocessor_config=preprocessor_config,
            output_dim=output_dim,
            n_layers=n_layers,
            layers_dim=layers_dim,
            act=architecture_config["act"],
            act_out=architecture_config.get("act_out", None),
            use_batchnorm=architecture_config.get("batchnorm", False),
            dropout=architecture_config.get("dropout", 0.0),
            categories=categories,
            nn_scaler=nn_scaler,
            **architecture_config.get("act_kwargs", {}),
        )
    elif model_name == "ResNet":
        if architecture_config.get("res_layers", None) is None:
            res_layers = None
        else:
            res_layers = architecture_config["res_layers"]

        num_blocks = architecture_config.get("num_blocks", None)
        n_layers = architecture_config.get("n_layers", None)
        block_size = architecture_config.get("block_size", 2)

        if num_blocks is None and n_layers is not None:
            num_blocks = n_layers

        model = ResNet(
            numer_idx=numer_columns_idx,
            categ_idx=categ_columns_idx,
            output_dim=output_dim,
            preprocessor_config=preprocessor_config,
            num_blocks=num_blocks,
            block_size=block_size,
            res_layers=res_layers,
            act=architecture_config["act"],
            act_out=architecture_config.get("act_out", None),
            use_batchnorm=architecture_config.get("batchnorm", True),
            dropout=architecture_config.get("dropout", 0.1),
            categories=categories,
            nn_scaler=nn_scaler,
            **architecture_config.get("act_kwargs", {}),
        )
    elif model_name == "DeepSets":
        encoder_layers = architecture_config.get("encoder_layers", 2)
        decoder_layers = architecture_config.get("decoder_layers", 2)

        if type(encoder_layers) is ListConfig:
            encoder_layers = list(encoder_layers)

        if type(decoder_layers) is ListConfig:
            decoder_layers = list(decoder_layers)

        model = FlatDeepSets(
            numer_idx=numer_columns_idx,
            categ_idx=categ_columns_idx,
            preprocessor_config=dataclasses.replace(preprocessor_config, reduction=None),
            output_dim=output_dim,
            encoder_layers=encoder_layers,
            decoder_layers=decoder_layers,
            n_hidden=architecture_config["n_hidden"],
            act=architecture_config["act"],
            act_out=architecture_config.get("act_out", None),
            use_batchnorm=architecture_config.get("batchnorm", True),
            dropout=architecture_config.get("dropout", 0.0),
            categories=categories,
            nn_scaler=nn_scaler,
            **architecture_config.get("act_kwargs", {}),
        )
    elif model_name == "EventTransformer":
        attn_config = build_attention_config(
            architecture_config,
            depth=architecture_config.get("transformer_depth", 6),
        )

        model = EventTransformer(
            attn_config=attn_config,
            numer_idx=numer_columns_idx,
            categ_idx=categ_columns_idx,
            preprocessor_config=dataclasses.replace(
                preprocessor_config, embedding_dim=attn_config.block.embedding_dim, reduction=None
            ),
            dim_out=output_dim,
            act_out=architecture_config.get("act_out", None),
            categories=categories,
            use_cls_token=architecture_config.get("use_cls_token", True),
            nn_scaler=nn_scaler,
        )
    elif model_name == "EnsembleNet":
        if architecture_config.get("layers_dim", None) is None:
            layers_dim = None
        else:
            layers_dim = [architecture_config["input_dim"]] + architecture_config["layers_dim"] + [output_dim]

        n_layers = architecture_config.get("n_layers", None)

        model = EnsembleNet(
            numer_idx=numer_columns_idx,
            categ_idx=categ_columns_idx,
            preprocessor_config=preprocessor_config,
            output_dim=output_dim,
            n_layers=n_layers,
            layers_dim=layers_dim,
            act=architecture_config["act"],
            act_out=architecture_config.get("act_out", None),
            use_layernorm=architecture_config.get("layernorm", False),
            residual=architecture_config.get("residual", False),
            dropout=architecture_config.get("dropout", 0.0),
            channels=architecture_config.get("channels", 1),
            use_log_var=architecture_config.get("use_log_var", False),
            categories=categories,
            nn_scaler=nn_scaler,
        )
    else:
        raise NotImplementedError("The model set in the params is not yet implemented!")

    return model


def _build_jagged_network(
    selection: ColumnSelection,
    dataset_conf: DictConfig,
    architecture_config: DictConfig,
    composer: Composer | None = None,
    stream_fuser: StreamFuser | None = None,
) -> nn.Module:
    # get model name
    model_name = architecture_config.model

    # setup numer and categ columns
    categ_columns_dct, numer_columns_idx_dct, categ_columns_idx_dct = {}, {}, {}

    for dataset_name in selection.keys():
        categ_columns_dct[dataset_name] = selection[dataset_name].categ_columns
        numer_columns_idx_dct[dataset_name] = selection[dataset_name].offset_numer_columns_idx
        categ_columns_idx_dct[dataset_name] = selection[dataset_name].offset_categ_columns_idx

    # setup padding tokens
    numer_padding_tokens: dict[str, float | None] = {}
    categ_padding_tokens: dict[str, int | None] = {}

    for dataset_name in selection.keys():
        if dataset_name == "events":
            continue

        numer_padding_tokens[dataset_name] = selection[dataset_name].pad_value
        categ_padding_tokens[dataset_name] = selection[dataset_name].pad_value

    # setup categories for embedding layers
    categories_dct: dict[str, np.ndarray | None] = {}

    for dataset_name in selection.keys():
        categories_arr, _ = get_categories(dataset_conf, categ_columns_dct[dataset_name], dataset_name)
        categories_dct[dataset_name] = categories_arr

    # get object dimensions
    object_dims = {}
    for dataset_name in selection.keys():
        if dataset_name == "events":
            continue

        col = selection[dataset_name]
        if len(col.shape) == 2:
            # varlen data: HDF5 shape is (total_entries, n_features), use max_length as object dim
            object_dims[dataset_name] = col.max_length
        else:
            object_dims[dataset_name] = col.shape[1]

        if object_dims[dataset_name] is None:
            logging.warning(
                f"Object dimension for dataset {dataset_name} is None. This may cause issues with some models if not handled properly."
            )

    # setup classes and output dimension
    classes = dataset_conf.get("classes", None)
    if classes is not None:
        output_dim = len(classes)
    else:
        output_dim = 1

    if output_dim == 2:
        output_dim = 1

    output_dim = architecture_config.get("output_dim", output_dim)

    # setup embedding config
    embedding_config = architecture_config.get("embeddings", None)
    post_embeddings_config = architecture_config.get("post_embeddings", None)

    if embedding_config is not None:
        embedding_config = dict(embedding_config)
    else:
        embedding_config = {}

    if post_embeddings_config is not None:
        embedding_config["post_embeddings_dct"] = dict(post_embeddings_config)

    # setup PLE config
    ple_config = get_ple_config(embedding_config, dataset_conf)
    embedding_config.pop("ple", None)

    embedding_config["ple_config"] = ple_config

    # setup MLP mixer config
    mixer_config = architecture_config.get("mixer", None)
    if mixer_config is not None:
        mixer = dict(mixer_config)
        # inherit sdp_backend from architecture_config if not set in mixer
        if "sdp_backend" not in mixer:
            sdp_backend = architecture_config.get("sdp_backend", None)
            if sdp_backend is not None:
                mixer["sdp_backend"] = dict(sdp_backend)
        embedding_config["mixer"] = mixer

    # setup flat embeddings if configured
    if architecture_config.get("flat_embeddings", None) is not None:
        flat_embeddings = _build_events_network(
            selection=selection,
            dataset_conf=dataset_conf,
            architecture_config=architecture_config,
            override_model_name="embeddings",
        )
    else:
        flat_embeddings = None

    # setup flat model if configured
    if architecture_config.get("flat_model_config", None) is not None:
        flat_model_arhitecture = architecture_config.flat_model_config.architecture_config
        events_model = _build_events_network(
            selection=selection,
            dataset_conf=dataset_conf,
            architecture_config=flat_model_arhitecture,
        )
    else:
        events_model = None

    # build nn scaler
    nn_scaler = get_nn_dataset_scaler(selection, dataset_conf)

    if ple_config is not None and nn_scaler is not None and nn_scaler.numer_scaling_enabled:
        raise ValueError("PLE cannot be used together with numerical scaling!")

    # check if model should use varlen inputs
    use_varlen = selection.is_varlen() and not dataset_conf.get("varlen_to_padded", False)

    # build jagged preprocessor config (shared across all jagged models)
    jagged_embedding_dim = architecture_config.get("embedding_dim", architecture_config.get("n_hidden", 128))
    preprocessor_config = build_jagged_preprocessor_config(
        embedding_dim=jagged_embedding_dim,
        embedding_config_dct=embedding_config,
    )

    # build the model
    model: nn.Module
    if model_name == "DeepSets":
        encoder_layers = architecture_config.get("encoder_layers", 2)
        decoder_layers = architecture_config.get("decoder_layers", 2)

        if type(encoder_layers) is ListConfig:
            encoder_layers = list(encoder_layers)

        if type(decoder_layers) is ListConfig:
            decoder_layers = list(decoder_layers)

        model = JaggedDeepsets(
            numer_idx=numer_columns_idx_dct,
            categ_idx=categ_columns_idx_dct,
            categories=categories_dct,
            preprocessor_config=preprocessor_config,
            output_dim=output_dim,
            object_dimensions=object_dims,
            numer_padding_tokens=numer_padding_tokens,
            categ_padding_tokens=categ_padding_tokens,
            encoder_layers=encoder_layers,
            decoder_layers=decoder_layers,
            n_hidden=architecture_config["n_hidden"],
            act=architecture_config["act"],
            act_out=architecture_config.get("act_out", None),
            use_batchnorm=architecture_config.get("batchnorm", True),
            dropout=architecture_config.get("dropout", 0.0),
            mean_pooling=architecture_config.get("mean_pooling", True),
            flat_model=events_model,
            flat_model_fuse=architecture_config.get("flat_model_fuse", {}),
            nn_scaler=nn_scaler,
            **architecture_config.get("act_kwargs", {}),
        )
    elif model_name == "SetTransformer":
        attn_config = build_attention_config(
            architecture_config,
            depth=architecture_config.get("encoder_depth", 2),
        )

        model = SetTransformer(
            attn_config=attn_config,
            numer_idx=numer_columns_idx_dct,
            categ_idx=categ_columns_idx_dct,
            categories=categories_dct,
            preprocessor_config=preprocessor_config,
            numer_padding_tokens=numer_padding_tokens,
            categ_padding_tokens=categ_padding_tokens,
            object_dimensions=object_dims,
            decoder_depth=architecture_config.get("decoder_depth", 2),
            dim_out=output_dim,
            act_out=architecture_config.get("act_out", None),
            seed_strategy=architecture_config.get("seed_strategy", "pooling"),
            set_predictor_dct=dict(architecture_config.get("set_predictor", {})),
            use_setnorm=architecture_config.get("use_setnorm", False),
            flat_embeddings=flat_embeddings,
            flat_embeddings_fuse=architecture_config.get("flat_embeddings_fuse", {}),
            flat_model=events_model,
            flat_model_fuse=architecture_config.get("flat_model_fuse", {}),
            nn_scaler=nn_scaler,
        )
    elif model_name == "ParticleTransformer":
        particle_blocks = architecture_config.get("particle_blocks", 3)

        attn_config = build_attention_config(architecture_config, depth=particle_blocks)

        particle_attention_config = build_particle_attention_config(
            selection,
            architecture_config.get("particle_attention", None),
            attn_config.block.heads,
        )

        # The slim, stream-native ParticleTransformer: tokenization + scaling
        # live in the Composer, side-token routing lives in the optional
        # StreamFuser. Both are passed into __init__ so the particle-attention
        # setup can resolve modality order from `composer.main_names`.
        model = ParticleTransformer(
            attn_config=attn_config,
            composer=composer,
            stream_fuser=stream_fuser,
            particle_blocks=particle_blocks,
            class_blocks=architecture_config.get("class_blocks", 2),
            dim_out=output_dim,
            act_out=architecture_config.get("act_out", None),
            logits_norm_type=architecture_config.get("logits_norm_type", "RMSNorm"),
            particle_attention=particle_attention_config,
            use_varlen=use_varlen,
            layer_scale_init=architecture_config.get("layer_scale_init", None),
        )
    # Legacy branches — awaiting migration to the stream-native particle backbone.
    # Re-enable alongside the `CANDY` / `LowRankBiasParticleTransformer` imports
    # at the top once those subclasses are ported to the slim ParticleTransformer.
    # elif model_name == "CANDY":
    #     particle_blocks = architecture_config.get("particle_blocks", 3)
    #     attn_config = build_attention_config(architecture_config, depth=particle_blocks)
    #     particle_attention_config = build_particle_attention_config(
    #         selection,
    #         architecture_config.get("particle_attention", None),
    #         attn_config.block.heads,
    #     )
    #     if use_varlen:
    #         raise ValueError("CANDY does not currently support variable-length inputs.")
    #     model = CANDY(
    #         attn_config=attn_config,
    #         numer_idx=numer_columns_idx_dct,
    #         categ_idx=categ_columns_idx_dct,
    #         categories=categories_dct,
    #         numer_padding_tokens=numer_padding_tokens,
    #         categ_padding_tokens=categ_padding_tokens,
    #         object_dimensions=object_dims,
    #         particle_blocks=particle_blocks,
    #         class_blocks=architecture_config.get("class_blocks", 2),
    #         dim_out=output_dim,
    #         preprocessor_config=preprocessor_config,
    #         flat_embeddings=flat_embeddings,
    #         flat_embeddings_fuse=architecture_config.get("flat_embeddings_fuse", {}),
    #         flat_model=events_model,
    #         flat_model_fuse=architecture_config.get("flat_model_fuse", {}),
    #         particle_attention=particle_attention_config,
    #         logits_norm_type=architecture_config.get("logits_norm_type", "RMSNorm"),
    #         nn_scaler=nn_scaler,
    #         use_varlen=False,
    #         rank3_config=build_rank3_config_from_particle_attention(
    #             architecture_config.get("particle_attention", None),
    #         ),
    #         routing_config=build_routing_config_from_particle_attention(
    #             architecture_config.get("particle_attention", None),
    #         ),
    #     )
    # elif model_name == "LowRankBiasParticleTransformer":
    #     particle_blocks = architecture_config.get("particle_blocks", 3)
    #     attn_config = build_attention_config(architecture_config, depth=particle_blocks)
    #     model = LowRankBiasParticleTransformer(
    #         attn_config=attn_config,
    #         rank=architecture_config.get("rank", 4),
    #         low_rank_bias_norm_type=architecture_config.get("low_rank_bias_norm_type", "RMSNorm"),
    #         numer_idx=numer_columns_idx_dct,
    #         categ_idx=categ_columns_idx_dct,
    #         categories=categories_dct,
    #         numer_padding_tokens=numer_padding_tokens,
    #         categ_padding_tokens=categ_padding_tokens,
    #         object_dimensions=object_dims,
    #         particle_blocks=particle_blocks,
    #         class_blocks=architecture_config.get("class_blocks", 2),
    #         dim_out=output_dim,
    #         preprocessor_config=preprocessor_config,
    #         flat_embeddings=flat_embeddings,
    #         flat_embeddings_fuse=architecture_config.get("flat_embeddings_fuse", {}),
    #         flat_model=events_model,
    #         flat_model_fuse=architecture_config.get("flat_model_fuse", {}),
    #         logits_norm_type=architecture_config.get("logits_norm_type", "RMSNorm"),
    #         nn_scaler=nn_scaler,
    #         use_varlen=use_varlen,
    #     )
    else:
        raise NotImplementedError("The model set in the params is not yet implemented!")

    return model


def build_network(
    dataset_conf: DictConfig, model_conf: DictConfig, run_name: str | None = None
) -> tuple[nn.Module, str, ColumnSelection, bool]:
    architecture_config = model_conf.architecture_config
    model_name = architecture_config.model

    path_to_selection = os.path.join(model_conf.training_config.model_save_path, f"{run_name}_selection.json")

    features = list(dataset_conf.features)

    is_loaded_selection = False
    if os.path.exists(path_to_selection):
        logging.info(f"Loading saved column selection from {path_to_selection}.")
        selection_dct = load_json(path_to_selection)
        selection = column_selection_from_dict(selection_dct)
        is_loaded_selection = True
    else:
        selection = get_column_selection(dataset_conf.files, features)

    logging.info(f"Using selection {str(selection)}.")

    if run_name is not None and not is_loaded_selection:
        os.makedirs(model_conf.training_config.model_save_path, exist_ok=True)
        selection.to_json(path_to_selection)
        logging.info(f"Saved column selection to {path_to_selection}.")

    if run_name is None and not is_loaded_selection:
        logging.warning("Run name not provided! The selection will not be saved.")

    for c in selection["events"].used_columns:
        if "mlmass" in c:
            logging.info("[yellow]Using parametrized neural network.")
            break

    if len(selection) == 1 and "events" in selection:
        events_only = True
    else:
        events_only = False

    # Composer and StreamFuser must be built BEFORE the backbone so the
    # ParticleTransformer's particle-attention setup can resolve modality order
    # from `composer.main_names` during __init__.
    composer = build_model_composer(model_conf, selection, dataset_conf)
    stream_fuser = build_model_stream_fuser(model_conf)

    if events_only:
        model = _build_events_network(selection, dataset_conf, architecture_config)
    else:
        model = _build_jagged_network(
            selection, dataset_conf, architecture_config, composer=composer, stream_fuser=stream_fuser
        )

    if architecture_config.get("compile", False):
        compile_kwargs = architecture_config.get("compile_kwargs", {})
        logging.info(f"Compiling the model with torch.compile and args: {compile_kwargs}")
        model.compile(**compile_kwargs)

    return model, model_name, selection, events_only


def load_reports(checkpoint_path: str, add_selection: bool = False) -> dict[str, Any]:
    checkpoint_path_split = checkpoint_path.split("/")

    match = re.match(r"^(.*?)_(epoch|last)", checkpoint_path_split[-1])

    if match:
        match_group = match.group(1)
    else:
        raise ValueError("Could not extract reports path from checkpoint path!")

    base_path = "/".join(checkpoint_path_split[:-1])

    reports_path = os.path.join(base_path, f"{match_group}_reports.p")
    selection_path = os.path.join(base_path, f"{match_group}_selection.json")

    reports = load_pickle(reports_path)

    if add_selection:
        selection = load_json(selection_path)
        reports["selection"] = selection

    return reports


def load_model_from_config(
    config: DictConfig,
    model_class: Type[BaseLightningModule],
    model_config: DictConfig | None = None,
    checkpoint_path: str | None = None,
    disable_compile: bool = False,
    model_wrapper: Type[nn.Module] | None = None,
    device: torch.device | None = None,
    **kwargs: Any,
) -> tuple[BaseLightningModule, str]:
    """Load a model from the configuration given load_checkpoint and model_save_path.

    Parameters
    ----------
    config : DictConfig
        Hydra configuration object containing model and dataset configurations.
    model_config : DictConfig | None, optional
        Model configuration. If None, it will be taken from config.model_config.
    model_class : Type[BaseLightningModule]
        The class of the model to be loaded.
    checkpoint_path : str | None, optional
        Direct path to the checkpoint file. If provided, this will override the load_checkpoint in the config.
    disable_compile : bool, optional
        If True, disables model compilation even if it was enabled in the architecture_config, by default False.
    model_wrapper : Type[nn.Module] | None, optional
        A wrapper class to wrap the model after loading. If None, no wrapping is done.
    **kwargs : Any
        Additional keyword arguments to pass to torch.load.

    Note
    ----
    - Make sure to have valid scaler objects saved in the scaler path specified in the configuration.
    - Model is loaded onto the device specified in experiment_config.accelerator and put in eval mode.

    Returns
    -------
    tuple[BaseLightningModule, str]
        The loaded lightning model and the path to the checkpoint.

    """
    config = copy.deepcopy(config)

    if model_config is None:
        model_conf = config.model_config
    else:
        model_conf = copy.deepcopy(model_config)

    if checkpoint_path is None:
        if model_conf.get("load_checkpoint", None) is not None:
            load_checkpoint = os.path.join(model_conf.training_config.model_save_path, model_conf.load_checkpoint)
        else:
            raise ValueError("No checkpoint provided for model!")
    else:
        load_checkpoint = checkpoint_path

    accelerator = config.experiment_config.accelerator

    if device is None:
        if accelerator == "gpu":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(accelerator)

    logging.info(f"Loading model from checkpoint: {load_checkpoint} on {device}")

    loaded = torch.load(load_checkpoint, map_location=device, weights_only=False, **kwargs)
    state_dict, hyper_params = loaded["state_dict"], loaded["hyper_parameters"]

    if "num_model" in hyper_params:
        hyper_params.pop("num_model")

    if "den_model" in hyper_params:
        hyper_params.pop("den_model")

    loaded_features = set(hyper_params["dataset_conf"]["features"])
    config_features = set(config.dataset_config.features)

    if loaded_features != config_features:
        raise ValueError(
            "Dataset features in the loaded model do not match the current dataset configuration! "
            f"Loaded: {loaded_features}, Current: {config_features}"
        )

    # disable compilation inside build_network function
    with open_dict(hyper_params["model_conf"]):
        hyper_params["model_conf"]["architecture_config"]["compile"] = False

    compile_model = model_conf.architecture_config.get("compile", False)
    compile_kwargs = model_conf.architecture_config.get("compile_kwargs", {})

    with open_dict(model_conf):
        model_conf["architecture_config"] = hyper_params["model_conf"]["architecture_config"]

    hyper_params["model_conf"] = model_conf

    model = model_class(**hyper_params).to(device)

    if model_wrapper is not None:
        wrap_lst = list(set(state_dict.keys()) - set(model.state_dict().keys()))
        wrap_kwargs = {}

        for key in wrap_lst:
            wrap_kwargs[key] = state_dict[key]
            state_dict.pop(key)

    model.load_state_dict(state_dict)
    model.eval()

    if model_wrapper is not None:
        model.wrap_model(model_wrapper, **wrap_kwargs)
        model.eval()

    if compile_model and not disable_compile:
        logging.info(f"Compiling the model with torch.compile and args: {compile_kwargs}")
        model.compile(**compile_kwargs)

    return model, load_checkpoint
