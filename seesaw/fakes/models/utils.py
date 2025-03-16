import os
import re
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from f9columnar.utils.helpers import load_pickle
from omegaconf import DictConfig

from seesaw.fakes.models.ft_transformer import FTTransformer
from seesaw.fakes.models.mlp import MLP
from seesaw.fakes.models.res_net import ResNet
from seesaw.fakes.scalers import CategoricalFeatureScaler
from seesaw.fakes.utils import get_column_selection


def get_categories(dataset_conf: DictConfig) -> np.ndarray | None:
    categ_columns = dataset_conf.get("categ_columns", None)

    if categ_columns is None:
        return None

    feature_scaling = dataset_conf.get("feature_scaling", None)

    if feature_scaling is None:
        raise ValueError("Feature scaling must be enabled! Run the preprocessing script first.")

    if feature_scaling.categ_scaling:
        scaler_path = feature_scaling.scaler_config.save_path
    else:
        raise ValueError("Categorical feature scaling must be enabled! Run the preprocessing script first.")

    if scaler_path is None:
        raise ValueError("Scaler path must be provided!")

    categ_scaler: CategoricalFeatureScaler | None

    categ_scaler = CategoricalFeatureScaler("categorical", save_path=scaler_path)
    categ_scaler = categ_scaler.load(categ_columns)

    if categ_scaler is None:
        raise RuntimeError("Failed to load categorical feature scaler!")

    unique_categories = categ_scaler.get_unique_categories()
    # list of ints with the number of categories for each categorical column
    num_categories = [len(unique_categories[col]) for col in unique_categories.keys()]

    return np.array(num_categories)


def build_network(dataset_conf: DictConfig, model_conf: DictConfig, output_dim: int = 1) -> tuple[nn.Module, str]:
    model_name = model_conf["model"]

    categories = get_categories(dataset_conf)

    _, _, _, categ_column_idx, numer_column_idx = get_column_selection(
        dataset_conf.files if type(dataset_conf.files) is str else dataset_conf.files[0],
        dataset_conf.column_names,
        dataset_conf.get("categ_columns", None),
        offset_for_scaler=True,
    )

    model: nn.Module

    if model_name == "MLP":
        if model_conf.get("layers_dim", None) is None:
            layers_dim = None
        else:
            layers_dim = [model_conf["input_dim"]] + model_conf["layers_dim"] + [output_dim]

        n_layers = model_conf.get("n_layers", None)
        n_hidden = model_conf.get("n_hidden", None)

        model = MLP(
            numer_idx=numer_column_idx,
            categ_idx=categ_column_idx,
            output_dim=output_dim,
            n_layers=n_layers,
            n_hidden=n_hidden,
            layers_dim=layers_dim,
            act=model_conf["act"],
            act_out=model_conf.get("act_out", None),
            use_batchnorm=model_conf.get("batchnorm", False),
            use_batchnorm_input=model_conf.get("batchnorm_input", False),
            use_layernorm_input=model_conf.get("layernorm_input", False),
            dropout=model_conf.get("dropout", 0.0),
            reset_last_layer=model_conf.get("reset_last_layer", False),
            categories=categories,
            **model_conf.get("act_kwargs", {}),
        )
    elif model_name == "ResNet":
        if model_conf.get("res_layers", None) is None:
            res_layers = None
        else:
            res_layers = model_conf["res_layers"]

        num_blocks = model_conf.get("num_blocks", None)
        n_layers = model_conf.get("n_layers", None)
        n_hidden = model_conf.get("n_hidden", None)
        block_size = model_conf.get("block_size", 2)

        if num_blocks is None and n_layers is not None:
            num_blocks = n_layers

        model = ResNet(
            numer_idx=numer_column_idx,
            categ_idx=categ_column_idx,
            output_dim=output_dim,
            num_blocks=num_blocks,
            n_hidden=n_hidden,
            block_size=block_size,
            res_layers=res_layers,
            act=model_conf["act"],
            act_out=model_conf.get("act_out", None),
            use_batchnorm=model_conf.get("batchnorm", False),
            use_batchnorm_input=model_conf.get("batchnorm_input", False),
            use_layernorm_input=model_conf.get("layernorm_input", False),
            dropout=model_conf.get("dropout", 0.0),
            reset_last_layer=model_conf.get("reset_last_layer", False),
            categories=categories,
            **model_conf.get("act_kwargs", {}),
        )
    elif model_name == "FTTransformer":
        model = FTTransformer(
            numer_idx=numer_column_idx,
            categ_idx=categ_column_idx,
            embedding_dim=model_conf.get("embedding_dim", 32),
            transformer_depth=model_conf.get("transformer_depth", 6),
            ff_hidden_mult=model_conf.get("ff_hidden_mult", 4),
            heads=model_conf.get("heads", 8),
            dim_head=model_conf.get("dim_head", 16),
            dim_out=1,
            attn_dropout=model_conf.get("attn_dropout", 0.0),
            ff_dropout=model_conf.get("ff_dropout", 0.0),
            reset_last_layer=model_conf.get("reset_last_layer", False),
            act_out=model_conf.get("act_out", None),
            categories=categories,
        )
    else:
        raise NotImplementedError("The model set in the params is not yet implemented!")

    if model_conf.get("compile", False):
        model = torch.compile(model, mode="default")  # type: ignore

    return model, model_name


def load_reports(checkpoint_path: str) -> dict[str, Any]:
    checkpoint_path_split = checkpoint_path.split("/")

    match_epoch = re.match(r"^(.*?)_epoch", checkpoint_path_split[-1])
    match_last = re.match(r"^(.*?)_last", checkpoint_path_split[-1])

    if match_epoch:
        match_group = match_epoch.group(1)
    elif match_last:
        match_group = match_last.group(1)
    else:
        raise ValueError("Could not extract reports path from checkpoint path!")

    reports_path = os.path.join(*checkpoint_path_split[:-1], f"{match_group}_reports.p")

    return load_pickle(reports_path)
