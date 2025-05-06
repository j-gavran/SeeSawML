import logging
import os

import onnxruntime
import torch
from f9columnar.utils.helpers import dump_json

from seesaw.models.utils import load_reports


def get_metadata(checkpoint_path: str, model_save_name: str, onnx_dir: str, extra_metadata: dict | None = None):
    reports = load_reports(checkpoint_path)

    metadata = {
        "column_names": reports["column_names"],
        "numer_column_idx": [int(i) for i in reports["numer_column_idx"]],
        "categ_column_idx": [int(i) for i in reports["categ_column_idx"]],
    }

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
