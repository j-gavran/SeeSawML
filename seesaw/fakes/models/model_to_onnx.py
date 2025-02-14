import logging
import os

import hydra
import lightning as L
import torch
from f9columnar.utils.loggers import setup_logger
from omegaconf import DictConfig

from seesaw.fakes.fakes_trainer import load_ratio_model
from seesaw.fakes.utils import reset_loggers


class OnnxRatioLighningModule(torch.nn.Module):
    def __init__(self, l_module: L.LightningModule) -> None:
        super().__init__()
        self.ratio_model = l_module.model

    def forward(self, X_categ: torch.Tensor, X_numer: torch.Tensor) -> torch.Tensor:
        model_pred = self.ratio_model(X_categ, X_numer)
        return model_pred


@hydra.main(config_path="../config/ml_config", config_name="training_config", version_base=None)
def convert(config: DictConfig) -> None:
    reset_loggers()
    setup_logger(config.min_logging_level)

    dataset_conf, model_config = config.dataset_config, config.model_config
    model_name = model_config.name

    if model_name == "ratioModel":
        model = load_ratio_model(model_config).eval().cpu()
    else:
        raise ValueError(f"Model {model_name} not supported for ONNX conversion.")

    onnx_model = OnnxRatioLighningModule(model)

    categ_columns = dataset_conf.get("categ_columns", None)

    if categ_columns is None:
        num_continuous = len(dataset_conf["column_names"]) - 2
        num_categorical = 0
    else:
        num_continuous = len(dataset_conf["column_names"]) - len(categ_columns) - 2
        num_categorical = len(categ_columns)

    if categ_columns is not None:
        example_categ_input = torch.ones(1, num_categorical, dtype=torch.long)
    else:
        example_categ_input = None

    example_numer_input = torch.ones(1, num_continuous, dtype=torch.float32)

    os.makedirs("onnx_export", exist_ok=True)

    model_save_name = model_config.load_checkpoint
    model_save_name = ".".join(model_save_name.split(".")[:-1])
    model_save_name = model_save_name.replace(".", "_").replace("=", "_")

    logging.info("Exporting model to ONNX format!")
    save_name = os.path.join("onnx_export", f"{model_save_name}.onnx")

    torch.onnx.export(
        onnx_model,
        args=(example_categ_input, example_numer_input),
        f=save_name,
        input_names=["X_categ", "X_numer"],
        output_names=["output"],
    )

    logging.info(f"Model saved to {save_name}")


if __name__ == "__main__":
    convert()
