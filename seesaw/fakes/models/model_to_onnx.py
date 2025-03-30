import logging
import os
import time

import hydra
import onnxruntime
import torch
from f9columnar.utils.helpers import dump_json
from omegaconf import DictConfig, open_dict

from seesaw.fakes.training.fakes_trainer import load_ratio_model, setup_analysis_dirs
from seesaw.fakes.training.run_pt_sliced_training import TRIGGER_PT
from seesaw.models.utils import load_reports
from seesaw.utils.loggers import setup_logger

TRIGGER_PT_REVERSE = {v: k for k, v in TRIGGER_PT.items()}


def get_metadata(checkpoint_path: str, model_save_name: str, onnx_dir: str, extra_metadata: dict | None = None):
    reports = load_reports(checkpoint_path)

    metadata = {
        "column_names": reports["column_names"],
        "numer_column_idx": [int(i) for i in reports["numer_column_idx"]],
        "categ_column_idx": [int(i) for i in reports["categ_column_idx"]],
    }

    if reports["pt_cut"] is not None:
        pt_cut = [float(reports["pt_cut"][0]), float(reports["pt_cut"][1])]
        logging.info(f"Converting model trained on pt cut: {pt_cut} GeV.")
    else:
        pt_cut = None

    metadata["pt_slice"] = pt_cut

    if type(extra_metadata) is dict:
        metadata.update(extra_metadata)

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

    if metadata["pt_slice"] is not None:
        pt_low, pt_high = TRIGGER_PT_REVERSE[metadata["pt_slice"][0]], TRIGGER_PT_REVERSE[metadata["pt_slice"][1]]
        model_save_name += f"_pt_{pt_low}_{pt_high}"

    metadata_save_path = os.path.join(onnx_dir, f"{model_save_name}_metadata.json")
    logging.info(f"Saved metadata to {metadata_save_path}")
    dump_json(metadata, metadata_save_path)

    return metadata


def test_onnx_export(example_input: torch.Tensor, save_path: str) -> torch.Tensor:
    onnx_input = [example_input]

    ort_session = onnxruntime.InferenceSession(save_path, providers=["CPUExecutionProvider"])

    onnxruntime_input = {}
    for k, v in zip(ort_session.get_inputs(), onnx_input):
        onnxruntime_input[k.name] = v.numpy() if isinstance(v, torch.Tensor) else v

    onnxruntime_outputs = ort_session.run(None, onnxruntime_input)

    return torch.tensor(onnxruntime_outputs[0], dtype=torch.float32)


def convert_ratio_model(
    config: DictConfig,
    onnx_dir: str,
    timestamp: str | None = None,
    name_suffix: str | None = None,
    extra_metadata: dict | None = None,
) -> None:
    logging.info("Exporting model to ONNX format!")

    model_config = config.model_config

    # get save name
    checkpoint = os.path.basename(model_config.load_checkpoint)
    checkpoint_split = checkpoint.split("_")
    model_save_name = f"{checkpoint_split[0]}_{checkpoint_split[1]}_"

    if timestamp is None:
        timestamp = time.asctime(time.localtime())

    model_save_name += timestamp.replace("  ", "_").replace(" ", "_").replace(":", "_")

    if name_suffix is not None:
        model_save_name += f"_{name_suffix}"

    # get model
    model_name = model_config.name

    if model_name == "ratioModel":
        lightning_module, checkpoint_path = load_ratio_model(config)
        torch_model = lightning_module.model.eval().cpu()
    else:
        raise ValueError(f"Model {model_name} not supported for ONNX conversion.")

    # get metadata
    metadata = get_metadata(checkpoint_path, model_save_name, onnx_dir, extra_metadata=extra_metadata)

    # check if pt slice is present
    if metadata["pt_slice"] is not None:
        pt_low, pt_high = TRIGGER_PT_REVERSE[metadata["pt_slice"][0]], TRIGGER_PT_REVERSE[metadata["pt_slice"][1]]
        model_save_name += f"_pt_{pt_low}_{pt_high}"

    save_path = os.path.join(onnx_dir, f"{model_save_name}.onnx")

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


def convert_pt_sliced_ratio_model(config: DictConfig, onnx_dir: str) -> None:
    model_config = config.model_config

    model_checkpoints = model_config.pt_sliced_model.checkpoints

    if model_config.pt_sliced_model.get("model_save_path", None):
        model_save_paths = [model_config.pt_sliced_model.model_save_path] * len(model_checkpoints)
    else:
        model_save_paths = model_config.pt_sliced_model.model_save_paths

    timestamp = time.asctime(time.localtime())

    for checkpoint, save_path in zip(model_checkpoints, model_save_paths):
        with open_dict(config):
            config.model_config.load_checkpoint = checkpoint
            config.model_config.training_config.model_save_path = save_path
            config.model_config.pt_sliced_model = None

        convert_ratio_model(config, onnx_dir, timestamp=timestamp)


@hydra.main(
    config_path=os.path.join(os.environ["ANALYSIS_ML_CONFIG_DIR"], "fakes"),
    config_name="training_config",
    version_base=None,
)
def main(config: DictConfig) -> None:
    setup_logger(config.min_logging_level)
    setup_analysis_dirs(config, verbose=False)

    onnx_dir = os.path.join(os.environ["ANALYSIS_ML_MODELS_DIR"], "onnx_export")
    os.makedirs(onnx_dir, exist_ok=True)

    if config.model_config.get("load_checkpoint", None) is not None:
        convert_ratio_model(config, onnx_dir)
    elif config.model_config.get("pt_sliced_model", None) is not None:
        convert_pt_sliced_ratio_model(config, onnx_dir)
    else:
        raise ValueError("No model configuration found for ONNX conversion!")


if __name__ == "__main__":
    main()
