import torch
import torch.nn as nn
from omegaconf import DictConfig

from seesaw.fakes.models.ft_transformer import FTTransformer
from seesaw.fakes.models.mlp import MLP
from seesaw.fakes.models.res_net import ResNet


def setup_ft_transformer(dataset_conf: DictConfig, model_conf: DictConfig) -> FTTransformer:
    categories = dataset_conf.get("categ_columns", None)

    if categories is None:
        categories = []
    else:
        categories = list(categories.values())

    # subtract 2 for weights and type
    num_continuous = len(dataset_conf["column_names"]) - len(categories) - 2

    if type(categories) is not list:
        raise ValueError("Categories must be a list!")

    if type(num_continuous) is not int:
        raise ValueError("Number of continiuos features must be an integer!")

    return FTTransformer(
        categories=categories,
        num_continuous=num_continuous,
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
    )


def build_network(dataset_conf: DictConfig, model_conf: DictConfig, output_dim: int = 1) -> tuple[nn.Module, str]:
    model: nn.Module

    model_name = model_conf["model"]

    if model_name == "MLP":
        if model_conf.get("layers_dim", None) is None:
            layers_dim = None
        else:
            layers_dim = [model_conf["input_dim"]] + model_conf["layers_dim"] + [output_dim]

        input_dim = model_conf.get("input_dim", None)
        n_layers = model_conf.get("n_layers", None)
        n_hidden = model_conf.get("n_hidden", None)

        model = MLP(
            input_dim=input_dim,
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
            input_dim=model_conf["input_dim"],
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
            **model_conf.get("act_kwargs", {}),
        )
    elif model_name == "FTTransformer":
        model = setup_ft_transformer(dataset_conf, model_conf)
    else:
        raise NotImplementedError("The model set in the params is not yet implemented!")

    if model_conf.get("compile", False):
        model = torch.compile(model, mode="default")  # type: ignore

    return model, model_name
