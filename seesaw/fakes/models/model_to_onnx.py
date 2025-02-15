import logging
import os
import re

import hydra
import onnxruntime
import torch
from f9columnar.utils.helpers import dump_json, load_pickle
from f9columnar.utils.loggers import setup_logger
from omegaconf import DictConfig

from seesaw.fakes.fakes_trainer import load_ratio_model
from seesaw.fakes.utils import reset_loggers


def get_metadata(checkpoint_path, model_save_name):
    checkpoint_path_split = checkpoint_path.split("/")

    match = re.match(r"^(.*?\d{4})", checkpoint_path_split[-1])

    if match:
        reports_path = os.path.join(*checkpoint_path_split[:-1], f"{match.group(1)}_reports.p")
    else:
        raise ValueError("Could not extract reports path from checkpoint path!")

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
            categ_scaler_metadata["categories"] = categ_scaler.scaler.categories
            categ_scaler_metadata["max_offset"] = categ_scaler.scaler.max_offset
            categ_scaler_metadata["inverse_map"] = categ_scaler.scaler.inverse_map
            categ_scaler_metadata["max_inverse_offset"] = categ_scaler.scaler.max_inverse_offset
        else:
            raise ValueError(f"Scaler type {scaler_type} not supported for ONNX inference!")

        metadata["categ_scaler"] = categ_scaler_metadata
    else:
        metadata["categ_scaler"] = None

    logging.info(f"Saved metadata to onnx_export/{model_save_name}_metadata.json")
    dump_json(metadata, f"onnx_export/{model_save_name}_metadata.json")

    return metadata


def test_onnx_export(
    example_input: torch.Tensor, categ_idx: torch.Tensor, numer_idx: torch.Tensor, save_path: str
) -> torch.Tensor:

    onnx_input = [example_input, categ_idx, numer_idx]

    ort_session = onnxruntime.InferenceSession(save_path, providers=["CPUExecutionProvider"])

    onnxruntime_input = {}
    for k, v in zip(ort_session.get_inputs(), onnx_input):
        onnxruntime_input[k.name] = v.numpy() if isinstance(v, torch.Tensor) else v

    onnxruntime_outputs = ort_session.run(None, onnxruntime_input)

    return torch.tensor(onnxruntime_outputs[0], dtype=torch.float32)


@hydra.main(config_path="../config/ml_config", config_name="training_config", version_base=None)
def convert(config: DictConfig) -> None:
    reset_loggers()
    setup_logger(config.min_logging_level)

    model_config = config.model_config

    # make export directory and save name
    os.makedirs("onnx_export", exist_ok=True)

    model_save_name = model_config.load_checkpoint
    model_save_name = ".".join(model_save_name.split(".")[:-1])
    model_save_name = model_save_name.replace(".", "_").replace("=", "_")

    logging.info("Exporting model to ONNX format!")
    save_path = os.path.join("onnx_export", f"{model_save_name}.onnx")

    # get model
    model_name = model_config.name

    if model_name == "ratioModel":
        lightning_module, checkpoint_path = load_ratio_model(model_config)
        torch_model = lightning_module.model.eval().cpu()
    else:
        raise ValueError(f"Model {model_name} not supported for ONNX conversion.")

    # get metadata
    metadata = get_metadata(checkpoint_path, model_save_name)

    # get example input
    categ_column_idx, numer_column_idx = metadata["categ_column_idx"], metadata["numer_column_idx"]

    if len(categ_column_idx) == 0:
        example_categ_input = torch.tensor([], dtype=torch.float32)
    else:
        example_categ_input = torch.ones(1, len(categ_column_idx), dtype=torch.float32)

    example_numer_input = torch.ones(1, len(numer_column_idx), dtype=torch.float32)

    example_input = torch.cat([example_categ_input, example_numer_input], dim=1)

    if len(categ_column_idx) == 0:
        categ_idx = torch.tensor([], dtype=torch.int64)
    else:
        categ_idx = torch.tensor(categ_column_idx, dtype=torch.int64)

    numer_idx = torch.tensor(numer_column_idx, dtype=torch.int64)

    # test torch model
    logging.info(f"Example input: {example_input}")
    with torch.no_grad():
        torch_output = torch_model(example_input, categ_idx, numer_idx)

    logging.info(f"Torch test output: {torch_output}")

    # export model
    torch.onnx.export(
        torch_model,
        args=(example_input, categ_idx, numer_idx),
        f=save_path,
        input_names=["X", "categ_idx", "numer_idx"],
        output_names=["output"],
    )

    logging.info(f"Model saved to {save_path}")

    # test_model
    onnx_output = test_onnx_export(example_input, categ_idx, numer_idx, save_path)
    logging.info(f"ONNX test output: {onnx_output}")

    if torch.allclose(torch_output, onnx_output):
        logging.info("[green]Model conversion successful!")
        logging.info("To check the graph upload the onnx file to https://netron.app/.")
    else:
        logging.critical("[red]Model conversion failed!")


if __name__ == "__main__":
    convert()
