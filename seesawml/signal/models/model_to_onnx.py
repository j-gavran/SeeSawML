from __future__ import annotations

import logging
import os
import time
from typing import Any

import hydra
import torch
from omegaconf import DictConfig, open_dict

from seesawml.inference.onnx.export import (
    ExportResult,
    export_onnx_model,
    extract_valid_type_values,
    has_met_injection,
    prepare_model_for_export,
)
from seesawml.inference.onnx.input_builders import build_jagged_example_inputs
from seesawml.inference.onnx.metadata import save_metadata
from seesawml.inference.wrappers import (
    RawFlatWrapper,
    RawJaggedWrapper,
)
from seesawml.models.nn_modules import BaseLightningModule
from seesawml.models.utils import load_reports
from seesawml.signal.training.sig_bkg_trainer import SigBkgEventsNNClassifier, SigBkgFullNNClassifier
from seesawml.utils.loggers import setup_logger


def _save_metadata_if_success(
    result: ExportResult,
    checkpoint_path: str,
    model_save_name: str,
    onnx_dir: str,
    output_probabilities: bool,
    collection_names: list[str] | None,
) -> None:
    """Save ONNX metadata only if export succeeded.

    Parameters
    ----------
    result : ExportResult
        Export result to check.
    checkpoint_path : str
        Path to source checkpoint.
    model_save_name : str
        Name for saved model.
    onnx_dir : str
        Output directory.
    output_probabilities : bool
        Whether the model outputs probabilities.
    collection_names : list[str] | None
        Collection names for jagged models, None for flat.
    """
    if result.success:
        save_metadata(
            checkpoint_path=checkpoint_path,
            model_save_name=model_save_name,
            onnx_dir=onnx_dir,
            output_probabilities=output_probabilities,
            collection_names=collection_names,
        )


def _detect_model_type(checkpoint_path: str) -> tuple[bool, dict[str, Any]]:
    """Detect if checkpoint contains a jagged (multi-collection) model.

    Parameters
    ----------
    checkpoint_path : str
        Path to the checkpoint file.

    Returns
    -------
    tuple[bool, dict[str, Any]]
        (is_jagged, reports) - True if jagged model, plus loaded reports.

    Raises
    ------
    ValueError
        If checkpoint has no 'selection' in reports (corrupt or incompatible).
    """
    reports = load_reports(checkpoint_path, add_selection=True)
    selection = reports.get("selection")

    # Validate selection exists
    if selection is None:
        raise ValueError(
            f"No 'selection' found in checkpoint reports for {checkpoint_path}. "
            "Checkpoint may be corrupt or from an incompatible version."
        )

    # Jagged models have collections beyond "events"
    collections = [k for k in selection.keys() if k != "events"]
    is_jagged = len(collections) > 0

    logging.info(f"  Detected model type: {'jagged' if is_jagged else 'flat'}")
    if is_jagged:
        logging.info(f"  Collections: {collections}")

    return is_jagged, reports


def _load_model_from_checkpoint(
    checkpoint_path: str,
    jagged: bool,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load model directly from checkpoint without external config.

    Parameters
    ----------
    checkpoint_path : str
        Path to the checkpoint file.
    jagged : bool
        Whether this is a jagged (multi-collection) model.

    Returns
    -------
    tuple[torch.nn.Module, dict[str, Any]]
        Model and hyperparameters from checkpoint.
    """

    logging.info(f"Loading model from checkpoint: {checkpoint_path}")

    loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = loaded["state_dict"]
    hyper_params = loaded["hyper_parameters"]

    # Remove dynamic model references if present
    for key in ["num_model", "den_model"]:
        if key in hyper_params:
            hyper_params.pop(key)

    # Disable torch.compile (if model_conf exists)
    if "model_conf" in hyper_params:
        with open_dict(hyper_params["model_conf"]):
            if "architecture_config" in hyper_params["model_conf"]:
                hyper_params["model_conf"]["architecture_config"]["compile"] = False

    # Determine model class based on detected type
    model: BaseLightningModule
    if jagged:
        model = SigBkgFullNNClassifier(**hyper_params)
    else:
        model = SigBkgEventsNNClassifier(**hyper_params)

    model.load_state_dict(state_dict)
    model.eval()

    return model.model, hyper_params


def _generate_model_name(
    checkpoint_path: str,
    timestamp: str | None,
    name_suffix: str | None,
    jagged: bool,
) -> str:
    """Generate model save name from checkpoint and options.

    Parameters
    ----------
    checkpoint_path : str
        Path to the checkpoint.
    timestamp : str | None
        Optional timestamp override.
    name_suffix : str | None
        Optional suffix.
    jagged : bool
        Whether this is a jagged model.

    Returns
    -------
    str
        Generated model name.
    """
    checkpoint_name = os.path.basename(checkpoint_path)
    checkpoint_split = checkpoint_name.split("_")

    # Robust parsing: handle non-standard checkpoint names
    if len(checkpoint_split) >= 2:
        model_save_name = f"{checkpoint_split[0]}_{checkpoint_split[1]}_"
    else:
        # Fallback: use stem without extension
        stem = os.path.splitext(checkpoint_name)[0]
        logging.warning(f"Non-standard checkpoint name '{checkpoint_name}', using '{stem}_'")
        model_save_name = f"{stem}_"

    if timestamp is None:
        timestamp = time.asctime(time.localtime())

    model_save_name += timestamp.replace("  ", "_").replace(" ", "_").replace(":", "_")

    if name_suffix is not None:
        model_save_name += f"_{name_suffix}"

    if jagged:
        model_save_name += "_jagged"

    return model_save_name


def _export_flat_classifier(
    torch_model: torch.nn.Module,
    reports: dict[str, Any],
    num_classes: int,
    model_save_name: str,
    onnx_dir: str,
    checkpoint_path: str,
    output_probabilities: bool,
) -> ExportResult:
    """Export flat (events-only) classifier to ONNX.

    Parameters
    ----------
    torch_model : torch.nn.Module
        Model prepared for export.
    reports : dict[str, Any]
        Training reports with selection and scaler info.
    num_classes : int
        Number of output classes.
    model_save_name : str
        Name for the saved model file.
    onnx_dir : str
        Output directory.
    checkpoint_path : str
        Path to checkpoint (for metadata).
    output_probabilities : bool
        Whether to apply sigmoid/softmax and output probabilities (True) or raw logits (False).

    Returns
    -------
    ExportResult
        Result with success status and path.
    """
    logging.info(f"Exporting flat classifier (output_probabilities={output_probabilities})...")

    # Log PLE usage for flat models
    preprocessor = getattr(torch_model, "preprocessor", None)
    if preprocessor is not None:
        use_ple = getattr(preprocessor, "use_ple", False)
        if use_ple:
            logging.info("  PLE ENABLED")
        else:
            logging.info("  PLE DISABLED)")

    # Get column names from selection to determine input size
    selection = reports.get("selection", {})
    column_names = selection.get("events", {}).get("offset_used_columns", [])
    example_input = torch.randn(1, len(column_names))

    save_path = os.path.join(onnx_dir, f"{model_save_name}.onnx")

    # Scaling is handled by NNDatasetScaler inside the model.
    # output_probabilities controls whether to output probabilities or raw logits.
    if output_probabilities:
        logging.info("Exporting model with probability output (scaling handled by NNDatasetScaler)...")

        wrapped_model = RawFlatWrapper(base_model=torch_model, num_classes=num_classes)
        wrapped_model.eval()

        dynamic_axes = {"X": {0: "batch_size"}, "probabilities": {0: "batch_size"}}
        result = export_onnx_model(
            wrapped_model,
            example_input,
            save_path,
            input_names=["X"],
            output_names=["probabilities"],
            dynamic_axes=dynamic_axes,
        )
    else:
        logging.info("Exporting model with logits output...")

        wrapped_model = RawFlatWrapper(base_model=torch_model, num_classes=None)
        wrapped_model.eval()

        dynamic_axes = {"X": {0: "batch_size"}, "logits": {0: "batch_size"}}
        result = export_onnx_model(
            wrapped_model,
            example_input,
            save_path,
            input_names=["X"],
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
        )

    _save_metadata_if_success(result, checkpoint_path, model_save_name, onnx_dir, output_probabilities, None)

    logging.info("Flat classifier export complete!")
    logging.info("To check the graph upload the onnx file to https://netron.app/.")

    return result


def _export_jagged_classifier(
    torch_model: torch.nn.Module,
    reports: dict[str, Any],
    num_classes: int,
    model_save_name: str,
    onnx_dir: str,
    checkpoint_path: str,
    output_probabilities: bool,
) -> ExportResult:
    """Export jagged (multi-collection) classifier to ONNX.

    Parameters
    ----------
    torch_model : torch.nn.Module
        Model prepared for export.
    reports : dict[str, Any]
        Training reports with selection and scaler info.
    num_classes : int
        Number of output classes.
    model_save_name : str
        Name for the saved model file.
    onnx_dir : str
        Output directory.
    checkpoint_path : str
        Path to checkpoint (for metadata).
    output_probabilities : bool
        Whether to apply sigmoid/softmax and output probabilities (True) or raw logits (False).

    Returns
    -------
    ExportResult
        Result with success status and path.
    """
    logging.info(f"Exporting jagged classifier (output_probabilities={output_probabilities})...")

    selection = reports.get("selection", {})
    collection_names = [k for k in selection.keys() if k != "events"]
    logging.info(f"  Collections: {collection_names}")

    # Log PLE usage
    jagged_preprocessor = getattr(torch_model, "jagged_preprocessor", None)
    if jagged_preprocessor is not None:
        use_ple = getattr(jagged_preprocessor, "use_ple", False)
        if use_ple:
            logging.info("  PLE ENABLED")
        else:
            logging.info("  PLE DISABLED")

    # Log pairwise attention
    particle_attention = getattr(torch_model, "particle_attention", None)
    if particle_attention is not None:
        logging.info("  PAIRWISE ATTENTION ENABLED")
    else:
        logging.info("  PAIRWISE ATTENTION DISABLED")

    # Check for MET injection
    model_has_met_injection = has_met_injection(torch_model)
    if model_has_met_injection:
        logging.info("  MET INJECTION ENABLED")

    # Get object slices and valid type values
    object_slices = getattr(torch_model, "object_slices", {})
    valid_type_values = extract_valid_type_values(torch_model)

    # Build X_events example input if MET injection is enabled
    # MET injection only uses 2 features: met, metphi
    X_events_example: torch.Tensor | None = None
    if model_has_met_injection:
        logging.info("  Building X_events input with 2 MET features: [met, metphi]")
        X_events_example = torch.zeros(1, 2, dtype=torch.float32)

    # Scaling is handled by NNDatasetScaler inside the model.
    # output_probabilities controls whether to output probabilities or raw logits.
    output_name = "probabilities" if output_probabilities else "logits"

    if output_probabilities:
        logging.info("Exporting model with probability output (scaling handled by NNDatasetScaler)...")
    else:
        logging.info("Exporting model with logits output...")

    # Build example inputs (raw features + type field as last column)
    input_names, example_inputs, dynamic_axes = build_jagged_example_inputs(
        collection_names,
        selection,
        object_slices,
        valid_type_values,
    )

    # Add X_events to inputs if MET injection is enabled
    if X_events_example is not None:
        input_names = ["X_events"] + input_names
        example_inputs = [X_events_example] + example_inputs
        dynamic_axes["X_events"] = {0: "batch_size"}

    wrapper = RawJaggedWrapper(
        base_model=torch_model,
        collection_names=collection_names,
        has_events_input=model_has_met_injection,
        num_classes=num_classes if output_probabilities else None,
    )
    wrapper.eval()

    save_path = os.path.join(onnx_dir, f"{model_save_name}.onnx")
    dynamic_axes[output_name] = {0: "batch_size"}
    result = export_onnx_model(
        wrapper,
        tuple(example_inputs),
        save_path,
        input_names=input_names,
        output_names=[output_name],
        dynamic_axes=dynamic_axes,
    )

    _save_metadata_if_success(
        result, checkpoint_path, model_save_name, onnx_dir, output_probabilities, collection_names
    )

    logging.info("Jagged classifier export complete!")

    return result


def convert_from_checkpoint(
    checkpoint_path: str,
    onnx_dir: str,
    timestamp: str | None = None,
    name_suffix: str | None = None,
    output_probabilities: bool = True,
) -> ExportResult:
    """Export model to ONNX from checkpoint path.

    Parameters
    ----------
    checkpoint_path : str
        Path to the trained model checkpoint.
    onnx_dir : str
        Directory to save ONNX models.
    timestamp : str | None
        Timestamp for model naming.
    name_suffix : str | None
        Additional suffix for model name.
    output_probabilities : bool
        If True, apply sigmoid/softmax (outputs probabilities).
        If False, output raw logits.

    Returns
    -------
    ExportResult
        Result containing success status and save path.

    Notes
    -----
    Model type (flat/jagged) is auto-detected from the checkpoint.
    """
    logging.info("Exporting model to ONNX format!")
    logging.info(f"  Checkpoint: {checkpoint_path}")

    # Auto-detect model type from checkpoint (also loads reports)
    jagged, reports = _detect_model_type(checkpoint_path)

    # Generate model save name
    model_save_name = _generate_model_name(checkpoint_path, timestamp, name_suffix, jagged)

    # Load model and hyperparameters
    torch_model, _ = _load_model_from_checkpoint(checkpoint_path, jagged=jagged)

    # Prepare model for export (deep copy + disable incompatible features)
    export_model = prepare_model_for_export(torch_model)

    logging.info("Loading training reports...")

    # Determine number of classes
    class_labels = reports.get("class_labels", {})
    num_classes = len(class_labels) if class_labels else 2
    logging.info(f"  Number of classes: {num_classes}")

    if jagged:
        return _export_jagged_classifier(
            export_model,
            reports,
            num_classes,
            model_save_name,
            onnx_dir,
            checkpoint_path,
            output_probabilities,
        )
    else:
        return _export_flat_classifier(
            export_model,
            reports,
            num_classes,
            model_save_name,
            onnx_dir,
            checkpoint_path,
            output_probabilities,
        )


@hydra.main(
    config_path=os.path.join(os.environ["ANALYSIS_ML_CONFIG_DIR"], "signal"),
    config_name="training_config",
    version_base=None,
)
def main(config: DictConfig) -> None:
    """Hydra entry point for ONNX export.

    Reads ONNX export settings from model_config.onnx_export_config.

    Parameters
    ----------
    config : DictConfig
        Hydra configuration with model_config.onnx_export_config containing:
        - checkpoint_path: Path to model checkpoint (optional, falls back to model_config.load_checkpoint)
        - output_dir: ONNX output directory (optional)
        - timestamp: Model name timestamp (optional)
        - name_suffix: Model name suffix (optional)
        - output_probabilities: Whether to output probabilities (default: True)

    Raises
    ------
    ValueError
        If no checkpoint path can be resolved.
    FileNotFoundError
        If checkpoint file does not exist.
    RuntimeError
        If ONNX export fails.
    """
    setup_logger(config.min_logging_level)

    onnx_cfg = config.model_config.get("onnx_export_config", {})

    # Resolve checkpoint path: explicit onnx_export_config.checkpoint_path takes priority,
    # then fall back to model_config.load_checkpoint in the default checkpoint directory
    checkpoint_path = onnx_cfg.get("checkpoint_path", None)
    if checkpoint_path is None:
        load_checkpoint = config.model_config.get("load_checkpoint", None)
        if load_checkpoint is None:
            raise ValueError(
                "No checkpoint path found. Set model_config.onnx_export_config.checkpoint_path "
                "or model_config.load_checkpoint."
            )
        model_save_path = config.model_config.training_config.get("model_save_path", None)
        if model_save_path is None:
            model_save_path = os.path.join(os.environ["ANALYSIS_ML_MODELS_DIR"], "checkpoints")
        checkpoint_path = os.path.join(model_save_path, load_checkpoint)

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # Set output directory
    onnx_dir = onnx_cfg.get("output_dir", None)
    if onnx_dir is None:
        onnx_dir = os.path.join(os.environ["ANALYSIS_ML_MODELS_DIR"], "onnx_export")
    os.makedirs(onnx_dir, exist_ok=True)

    result = convert_from_checkpoint(
        checkpoint_path=checkpoint_path,
        onnx_dir=onnx_dir,
        timestamp=onnx_cfg.get("timestamp", None),
        name_suffix=onnx_cfg.get("name_suffix", None),
        output_probabilities=onnx_cfg.get("output_probabilities", True),
    )

    if not result.success:
        raise RuntimeError(f"ONNX export failed: {result.error_message}")


if __name__ == "__main__":
    main()
