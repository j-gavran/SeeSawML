import logging
import os
import time

import hydra
import torch
from omegaconf import DictConfig

from seesaw.signal.training.sig_bkg_trainer import load_sig_bkg_model
from seesaw.utils.helpers import setup_analysis_dirs
from seesaw.utils.loggers import setup_logger
from seesaw.utils.onnx_utils import get_metadata, test_onnx_export


def convert_sig_bkg_classifier(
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
    lightning_module, checkpoint_path = load_sig_bkg_model(model_config)
    torch_model = lightning_module.model.eval().cpu()

    max_mass = model_config.get("max_mass", None)
    max_masses = model_config.get("max_masses", None)

    if max_mass is not None and max_masses is not None:
        raise ValueError("Both `max_masses` and `max_mass` are set. Please set only one of them.")

    if max_mass is not None:
        max_masses = [max_mass]

    if max_masses is not None:
        if extra_metadata is None:
            extra_metadata = {"max_masses": list(max_masses)}
        else:
            extra_metadata = extra_metadata | {"max_masses": list(max_masses)}

    # get metadata
    metadata = get_metadata(checkpoint_path, model_save_name, onnx_dir, extra_metadata=extra_metadata)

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


@hydra.main(
    config_path=os.path.join(os.environ["ANALYSIS_ML_CONFIG_DIR"], "signal"),
    config_name="training_config",
    version_base=None,
)
def main(config: DictConfig) -> None:
    setup_logger(config.min_logging_level)
    setup_analysis_dirs(config, verbose=False)

    onnx_dir = os.path.join(os.environ["ANALYSIS_ML_MODELS_DIR"], "onnx_export")
    os.makedirs(onnx_dir, exist_ok=True)

    convert_sig_bkg_classifier(config, onnx_dir)


if __name__ == "__main__":
    main()
