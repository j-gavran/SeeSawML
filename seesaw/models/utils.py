import logging
import os
import re
from typing import Any, Type

import numpy as np
import torch
import torch.nn as nn
from f9columnar.utils.helpers import load_json, load_pickle
from omegaconf import DictConfig, open_dict

from seesaw.dataset_utils.dataloader_helpers import ColumnSelection, column_selection_from_dict
from seesaw.dataset_utils.hdf5_ml_dataloader import get_column_selection
from seesaw.dataset_utils.scalers import CategoricalFeatureScaler
from seesaw.models.ft_transformer import FTTransformer
from seesaw.models.mlp import MLP
from seesaw.models.res_net import ResNet


def get_categories(dataset_conf: DictConfig, categ_columns: list[str], postfix: str) -> np.ndarray | None:
    if len(categ_columns) == 0:
        return None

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
    categ_scaler = categ_scaler.load(categ_columns, postfix=postfix, extra_hash=str(dataset_conf.files))

    if categ_scaler is None:
        raise RuntimeError("Failed to load categorical feature scaler!")

    unique_categories = categ_scaler.get_unique_categories()
    # list of ints with the number of categories for each categorical column
    num_categories = [len(unique_categories[col]) for col in unique_categories.keys()]

    return np.array(num_categories)


def build_events_network(
    dataset_conf: DictConfig, model_conf: DictConfig, run_name: str | None = None
) -> tuple[nn.Module, str, ColumnSelection]:
    architecture_config = model_conf.architecture_config
    model_name = architecture_config["model"]

    path_to_selection = os.path.join(model_conf.training_config.model_save_path, f"{run_name}_selection.json")

    if os.path.exists(path_to_selection):
        logging.info(f"Loading saved column selection from {path_to_selection}.")
        selection_dct = load_json(path_to_selection)
        selection = column_selection_from_dict(selection_dct)
    else:
        selection = get_column_selection(dataset_conf.files, dataset_conf.features)
        logging.info(f"Using selection {str(selection)}.")

        if run_name is not None:
            os.makedirs(model_conf.training_config.model_save_path, exist_ok=True)
            selection.to_json(path_to_selection)
            logging.info(f"Saved column selection to {run_name}_selection.json.")
        else:
            logging.warning("Run name not provided! The selection will not be saved.")

    for c in selection["events"].used_columns:
        if "mlmass" in c:
            logging.info("[yellow]Using parametrized neural network.")
            break

    categ_columns = selection["events"].categ_columns
    numer_column_idx = selection["events"].offset_numer_columns_idx
    categ_column_idx = selection["events"].offset_categ_columns_idx

    categories = get_categories(dataset_conf, categ_columns, postfix="events_0")

    classes = dataset_conf.get("classes", None)
    if classes is not None:
        output_dim = len(classes)
    else:
        output_dim = 1

    if output_dim == 2:
        output_dim = 1

    logging.info(f"Model output dimension {output_dim}.")

    numer_embedding_config = architecture_config.get("numer_embedding", None)
    categ_embedding_config = architecture_config.get("categ_embedding", None)

    ple_config = architecture_config.get("ple", None)

    if numer_embedding_config is not None:
        logging.info("Using numerical embeddings.")
        numer_embedding_config = dict(numer_embedding_config)

    if categ_embedding_config is not None:
        logging.info("Using categorical embeddings.")
        categ_embedding_config = dict(categ_embedding_config)

    if ple_config is not None:
        logging.info("Enabling Piecewise Encoding Layer (PLE).")
        ple_config = dict(ple_config)

    model: nn.Module

    if model_name == "MLP":
        if architecture_config.get("layers_dim", None) is None:
            layers_dim = None
        else:
            layers_dim = [architecture_config["input_dim"]] + architecture_config["layers_dim"] + [output_dim]

        n_layers = architecture_config.get("n_layers", None)
        n_hidden = architecture_config.get("n_hidden", None)

        model = MLP(
            numer_idx=numer_column_idx,
            categ_idx=categ_column_idx,
            output_dim=output_dim,
            n_layers=n_layers,
            n_hidden=n_hidden,
            layers_dim=layers_dim,
            act=architecture_config["act"],
            act_out=architecture_config.get("act_out", None),
            use_batchnorm=architecture_config.get("batchnorm", False),
            use_batchnorm_input=architecture_config.get("batchnorm_input", False),
            use_layernorm_input=architecture_config.get("layernorm_input", False),
            dropout=architecture_config.get("dropout", 0.0),
            input_dropout=architecture_config.get("dropout_input", 0.0),
            categories=categories,
            numer_embedding_config_dct=numer_embedding_config,
            categ_embedding_config_dct=categ_embedding_config,
            ple_config_dct=ple_config,
            **architecture_config.get("act_kwargs", {}),
        )
    elif model_name == "ResNet":
        if architecture_config.get("res_layers", None) is None:
            res_layers = None
        else:
            res_layers = architecture_config["res_layers"]

        num_blocks = architecture_config.get("num_blocks", None)
        n_layers = architecture_config.get("n_layers", None)
        n_hidden = architecture_config.get("n_hidden", None)
        block_size = architecture_config.get("block_size", 2)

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
            act=architecture_config["act"],
            act_out=architecture_config.get("act_out", None),
            use_batchnorm=architecture_config.get("batchnorm", False),
            use_batchnorm_input=architecture_config.get("batchnorm_input", False),
            use_layernorm_input=architecture_config.get("layernorm_input", False),
            dropout=architecture_config.get("dropout_input", 0.0),
            input_dropout=architecture_config.get("input_dropout", 0.0),
            categories=categories,
            numer_embedding_config_dct=numer_embedding_config,
            categ_embedding_config_dct=categ_embedding_config,
            ple_config_dct=ple_config,
            **architecture_config.get("act_kwargs", {}),
        )
    elif model_name == "FTTransformer":
        model = FTTransformer(
            numer_idx=numer_column_idx,
            categ_idx=categ_column_idx,
            embedding_dim=architecture_config.get("embedding_dim", 32),
            transformer_depth=architecture_config.get("transformer_depth", 6),
            ff_hidden_mult=architecture_config.get("ff_hidden_mult", 4),
            heads=architecture_config.get("heads", 8),
            dim_head=architecture_config.get("dim_head", 16),
            dim_out=output_dim,
            attn_dropout=architecture_config.get("attn_dropout", 0.0),
            ff_dropout=architecture_config.get("ff_dropout", 0.0),
            act_out=architecture_config.get("act_out", None),
            categories=categories,
            numer_embedding_config_dct=numer_embedding_config,
            categ_embedding_config_dct=categ_embedding_config,
            ple_config_dct=ple_config,
        )
    else:
        raise NotImplementedError("The model set in the params is not yet implemented!")

    if architecture_config.get("compile", False):
        model = torch.compile(model, mode="default")  # type: ignore

    return model, model_name, selection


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
    config: DictConfig, model_class: Type[torch.nn.Module], checkpoint_path: str | None = None
) -> tuple[torch.nn.Module, str]:
    """Load a model from the configuration given load_checkpoint and model_save_path.

    Parameters
    ----------
    config : DictConfig
        Hydra configuration object containing model and dataset configurations.
    model_class : Type[torch.nn.Module]
        The class of the model to be loaded.
    checkpoint_path : str | None, optional
        Direct path to the checkpoint file. If provided, this will override the load_checkpoint in the config.

    Note
    ----
    Make sure to have valid scaler objects saved in the scaler path specified in the configuration.

    Returns
    -------
    tuple[torch.nn.Module, str]
        The loaded model and the path to the checkpoint.

    """
    model_conf = config.model_config

    if checkpoint_path is None:
        if model_conf.get("load_checkpoint", None) is not None:
            load_checkpoint = os.path.join(model_conf.training_config.model_save_path, model_conf.load_checkpoint)
        else:
            raise ValueError("No checkpoint provided for model!")
    else:
        load_checkpoint = checkpoint_path

    accelerator = config.experiment_config.accelerator
    logging.info(f"Loading model from checkpoint: {load_checkpoint} on {accelerator}")

    if accelerator == "gpu":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(accelerator)

    loaded = torch.load(load_checkpoint, map_location=device, weights_only=False)
    state_dict, hyper_params = loaded["state_dict"], loaded["hyper_parameters"]

    loaded_features = set(hyper_params["dataset_conf"]["features"])
    config_features = set(config.dataset_config.features)

    if loaded_features != config_features:
        raise ValueError(
            "Dataset features in the loaded model do not match the current dataset configuration! "
            f"Loaded: {loaded_features}, Current: {config_features}"
        )

    loaded_scaler_type = hyper_params["dataset_conf"]["feature_scaling"]["scaler_type"]
    config_scaler_type = config.dataset_config.feature_scaling.scaler_type

    if loaded_scaler_type != config_scaler_type:
        raise ValueError(
            "Feature scaling type in the loaded model does not match the current dataset configuration! "
            f"Loaded: {loaded_scaler_type}, Current: {config_scaler_type}"
        )

    with open_dict(model_conf):
        model_conf["architecture_config"] = hyper_params["model_conf"]["architecture_config"]

    hyper_params["dataset_conf"] = config.dataset_config
    hyper_params["model_conf"] = model_conf
    hyper_params["training_conf"] = model_conf.training_config

    model = model_class(**hyper_params)
    model.load_state_dict(state_dict)
    model.eval()

    return model, load_checkpoint
