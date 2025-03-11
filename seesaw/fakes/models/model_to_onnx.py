import logging
import os
import re
import time

import hydra
import onnxruntime
import torch
from f9columnar.utils.helpers import dump_json, load_pickle
from f9columnar.utils.loggers import setup_logger
from omegaconf import DictConfig

from seesaw.fakes.models.fakes_trainer import load_ratio_model
from seesaw.fakes.models.pt_sliced_model import get_dummy_sliced_model_input
from seesaw.fakes.utils import reset_loggers


def get_metadata(checkpoint_path, model_save_name):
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

    reports = load_pickle(reports_path)

    metadata = {
        "column_names": reports["column_names"],
        "numer_column_idx": [int(i) for i in reports["numer_column_idx"]],
        "categ_column_idx": [int(i) for i in reports["categ_column_idx"]],
    }

    scaler, categ_scaler = reports["scaler"], reports["categ_scaler"]

    if scaler is not None:
        scaler_type = scaler.scaler_type
        scaler_metadata = {"scaler_type": scaler_type}

        if scaler_type == "standard":
            scaler_metadata["mu"] = [float(i) for i in scaler.scaler.mean_]
            scaler_metadata["std"] = [float(i) for i in scaler.scaler.scale_]
        elif scaler_type == "minmax":
            scaler_metadata["min"] = [float(i) for i in scaler.scaler.data_min_]
            scaler_metadata["max"] = [float(i) for i in scaler.scaler.data_max_]
        else:
            raise ValueError(f"Scaler type {scaler_type} not supported for ONNX inference!")

        metadata["numer_scaler"] = scaler_metadata
    else:
        metadata["numer_scaler"] = None

    if categ_scaler is not None:
        scaler_type = categ_scaler.scaler_type
        categ_scaler_metadata = {"scaler_type": scaler_type}

        if scaler_type == "categorical":
            categ_scaler_metadata["categories"] = categ_scaler.categories
            categ_scaler_metadata["max_offset"] = categ_scaler.max_offset
            categ_scaler_metadata["inverse_categories"] = categ_scaler.inverse_categories
            categ_scaler_metadata["inverse_max_offset"] = categ_scaler.inverse_max_offset
        else:
            raise ValueError(f"Scaler type {scaler_type} not supported for ONNX inference!")

        metadata["categ_scaler"] = categ_scaler_metadata
    else:
        metadata["categ_scaler"] = None

    logging.info(f"Saved metadata to onnx_export/{model_save_name}_metadata.json")
    dump_json(metadata, f"onnx_export/{model_save_name}_metadata.json")

    return metadata


def test_onnx_export(example_input: torch.Tensor, save_path: str) -> torch.Tensor:
    onnx_input = [example_input]

    ort_session = onnxruntime.InferenceSession(save_path, providers=["CPUExecutionProvider"])

    onnxruntime_input = {}
    for k, v in zip(ort_session.get_inputs(), onnx_input):
        onnxruntime_input[k.name] = v.numpy() if isinstance(v, torch.Tensor) else v

    onnxruntime_outputs = ort_session.run(None, onnxruntime_input)

    return torch.tensor(onnxruntime_outputs[0], dtype=torch.float32)


def convert_ratio_model(config: DictConfig) -> None:
    model_config = config.model_config

    # make export directory and save name
    os.makedirs("onnx_export", exist_ok=True)

    checkpoint = os.path.basename(model_config.load_checkpoint)
    checkpoint_split = checkpoint.split("_")
    model_save_name = f"{checkpoint_split[0]}_{checkpoint_split[1]}_"

    timestamp = time.asctime(time.localtime())
    model_save_name += timestamp.replace("  ", "_").replace(" ", "_").replace(":", "_")

    logging.info("Exporting model to ONNX format!")
    save_path = os.path.join("onnx_export", f"{model_save_name}.onnx")

    # get model
    model_name = model_config.name

    if model_name == "ratioModel":
        lightning_module, checkpoint_path = load_ratio_model(config)
        torch_model = lightning_module.model.eval().cpu()
    else:
        raise ValueError(f"Model {model_name} not supported for ONNX conversion.")

    # get metadata
    metadata = get_metadata(checkpoint_path, model_save_name)

    # get example input
    column_names = metadata["column_names"]

    example_input = torch.rand(1, len(column_names))

    # test torch model
    logging.info(f"Example input: {example_input}")
    with torch.no_grad():
        torch_output = torch_model(example_input)

    logging.info(f"Torch test output: {torch_output}")

    # export model
    torch.onnx.export(
        torch_model,
        args=(example_input,),
        f=save_path,
        input_names=["X"],
        output_names=["output"],
        dynamic_axes={"X": {0: "batch_size"}, "output": {0: "batch_size"}},  # variable length axes
    )

    logging.info(f"Model saved to {save_path}")

    # test_model
    onnx_output = test_onnx_export(example_input, save_path)
    logging.info(f"ONNX test output: {onnx_output}")

    if torch.allclose(torch_output, onnx_output):
        logging.info("[green]Model conversion successful!")
        logging.info("To check the graph upload the onnx file to https://netron.app/.")
    else:
        logging.critical("[red]Model conversion failed!")


def convert_pt_sliced_ratio_model(config: DictConfig) -> None:
    model_config = config.model_config

    # make export directory and save name
    os.makedirs("onnx_export", exist_ok=True)

    pt_sliced_model_checkpoints = [os.path.basename(c) for c in model_config.pt_sliced_model.checkpoints]
    model_save_name = ""

    for model_checkpoint in pt_sliced_model_checkpoints:
        split = model_checkpoint.split("_")
        model_name = f"{split[0]}_{split[1]}"

        match = re.search(r"pt_(\d+)_(\d+)", model_checkpoint)

        if match:
            pt_low, pt_high = match.groups()
        else:
            raise ValueError("Could not extract pt slice from checkpoint name!")

        if model_name not in model_save_name:
            model_save_name += f"{model_name}_"

        model_save_name += f"pt_{pt_low}_{pt_high}_"

    timestamp = time.asctime(time.localtime())
    model_save_name += timestamp.replace("  ", "_").replace(" ", "_").replace(":", "_")

    logging.info("Exporting model to ONNX format!")
    save_path = os.path.join("onnx_export", f"{model_save_name}.onnx")

    # get model
    model_name = model_config.name

    if model_name == "ratioModel":
        torch_model, _ = load_ratio_model(config)
    else:
        raise ValueError(f"Model {model_name} not supported for ONNX conversion.")

    # get metadata
    checkpoint_path = model_config.pt_sliced_model.checkpoints[0]
    get_metadata(checkpoint_path, model_save_name)

    # get example input
    example_input = get_dummy_sliced_model_input(torch_model)  # type: ignore

    # test torch model
    logging.info(f"Example input:\n{example_input}")
    with torch.no_grad():
        torch_output = torch_model(example_input)

    logging.info(f"Torch test output:\n{torch_output}")

    # export model
    torch.onnx.export(
        torch_model,
        args=(example_input,),
        f=save_path,
        input_names=["X"],
        output_names=["output"],
        dynamic_axes={"X": {0: "batch_size"}, "output": {0: "batch_size"}},  # variable length axes
    )

    logging.info(f"Model saved to {save_path}")

    # test_model
    onnx_output = test_onnx_export(example_input, save_path)
    logging.info(f"ONNX test output:\n{onnx_output}")

    if torch.allclose(torch_output, onnx_output):
        logging.info("[green]Model conversion successful!")
        logging.info("To check the graph upload the onnx file to https://netron.app/.")
    else:
        logging.critical("[red]Model conversion failed!")


@hydra.main(config_path="../config/ml_config", config_name="training_config", version_base=None)
def convert(config: DictConfig) -> None:
    reset_loggers()
    setup_logger(config.min_logging_level)

    if config.model_config.get("load_checkpoint", None) is not None:
        convert_ratio_model(config)
    elif config.model_config.get("pt_sliced_model", None) is not None:
        convert_pt_sliced_ratio_model(config)
    else:
        raise ValueError("No model configuration found for ONNX conversion!")


if __name__ == "__main__":
    convert()
