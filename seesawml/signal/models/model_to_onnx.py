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
    has_met_injection,
)
from seesawml.inference.onnx.input_builders import build_jagged_example_inputs
from seesawml.inference.onnx.metadata import save_metadata
from seesawml.inference.wrappers import (
    RawFlatWrapper,
    RawJaggedWrapper,
)
from seesawml.models.nn_modules import BaseLightningModule
from seesawml.models.utils import load_reports
from seesawml.signal.models.ml_mass import wrap_fixed_ml_mass
from seesawml.signal.training.sig_bkg_trainer import SigBkgEventsNNClassifier, SigBkgFullNNClassifier
from seesawml.utils.loggers import setup_logger

_FOCAL_LOSS_NAMES = {"multiclass_focal", "MulticlassFocalLoss", "sigmoid_focal", "SigmoidFocalLoss"}

_DEFAULT_FOCAL_GAMMA: float = 2.0


def _save_metadata_if_success(
    result: ExportResult,
    checkpoint_path: str,
    model_save_name: str,
    onnx_dir: str,
    output_probabilities: bool,
    collection_names: list[str] | None,
    focal_gamma: float | None,
    ml_mass: float | None = None,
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
    focal_gamma : float | None
        Non-``None`` when the exported graph embeds the Psi^gamma focal-loss
        posterior correction. Propagated into the metadata JSON so downstream
        consumers (TNAnalysis, validation scripts) have an explicit audit trail
        of whether scores are already Bayes-calibrated.
    """
    if result.success:
        save_metadata(
            checkpoint_path=checkpoint_path,
            model_save_name=model_save_name,
            onnx_dir=onnx_dir,
            output_probabilities=output_probabilities,
            collection_names=collection_names,
            focal_gamma=focal_gamma,
            ml_mass=ml_mass,
        )


def _resolve_focal_gamma_from_hparams(
    hyper_params: dict[str, Any],
    output_probabilities: bool,
    user_override: bool | None,
) -> float | None:
    """Decide whether to apply Psi^gamma at export and with what gamma.

    Resolution rules:

    - If ``user_override`` is ``False`` → disabled regardless of checkpoint config.
    - If ``user_override`` is ``True`` or ``None`` (auto) → consult the checkpoint's
      ``model_conf.training_config.loss`` block:
        * Loss name must be one of :data:`_FOCAL_LOSS_NAMES`, otherwise no-op
          (or error when explicitly forced on).
        * When ``user_override`` is ``None``, also require the ``focal_calibration: true``
          flag in the loss config. This preserves the original intent of the flag —
          opt-in, not automatic — while still letting callers force the correction
          via ``user_override=True`` without touching the training config.
    - ``gamma`` is read from ``loss.loss_params.gamma`` with :data:`_DEFAULT_FOCAL_GAMMA`
      as the fallback (must match ``MulticlassFocalLoss``/``FocalLoss`` defaults).

    Raises
    ------
    ValueError
        If focal correction is requested but ``output_probabilities=False``
        (the correction acts on probabilities, not logits).
    """
    if user_override is False:
        return None

    model_conf = hyper_params.get("model_conf") if isinstance(hyper_params, dict) else None
    if model_conf is None:
        if user_override is True:
            raise ValueError("Cannot force focal_calibration=True: checkpoint does not contain model_conf.")
        return None

    training_cfg = model_conf.get("training_config", {}) if hasattr(model_conf, "get") else {}
    loss_cfg = training_cfg.get("loss", None) if hasattr(training_cfg, "get") else None

    if loss_cfg is None:
        if user_override is True:
            raise ValueError("Cannot force focal_calibration=True: checkpoint has no training_config.loss block.")
        return None

    # ``loss`` can be a plain string shorthand in old configs; treat that as no-focal.
    if isinstance(loss_cfg, str):
        loss_name = loss_cfg
        loss_flag = False
        loss_params: dict[str, Any] = {}
    else:
        loss_name = loss_cfg.get("loss_name", None)
        loss_flag = bool(loss_cfg.get("focal_calibration", False))
        loss_params = dict(loss_cfg.get("loss_params", {}) or {})

    if loss_name not in _FOCAL_LOSS_NAMES:
        if user_override is True:
            raise ValueError(f"Cannot apply focal calibration: training loss '{loss_name}' is not a focal loss.")
        return None

    # Auto mode requires the opt-in flag; forced mode overrides it.
    if user_override is None and not loss_flag:
        return None

    if not output_probabilities:
        raise ValueError(
            "focal_calibration requires output_probabilities=True — the Psi^gamma "
            "correction operates on probabilities, not logits."
        )

    gamma = float(loss_params.get("gamma", _DEFAULT_FOCAL_GAMMA))
    if gamma < 0.0:
        raise ValueError(f"Invalid focal gamma in checkpoint loss config: {gamma}")

    logging.info(f"[green]  Focal calibration: baking Psi^gamma correction into ONNX graph (gamma={gamma})")
    return gamma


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

    # Jagged models have collections beyond "events".
    # Filter to entries that look like DatasetColumn dicts (have "used_columns"),
    # excluding metadata keys patched into the selection JSON (labels, class_weights, etc.).
    collections = [
        k
        for k in selection.keys()
        if k != "events" and isinstance(selection.get(k), dict) and "used_columns" in selection[k]
    ]
    is_jagged = len(collections) > 0

    logging.info(f"  Detected model type: {'jagged' if is_jagged else 'flat'}")
    if is_jagged:
        logging.info(f"  Collections: {collections}")

    return is_jagged, reports


def _patch_embedding_norms_from_state_dict(
    model: torch.nn.Module,
    state_dict: dict[str, Any],
) -> None:
    """Add missing norm sub-modules to embedding layers when the checkpoint has them.

    Walks the full module tree to find embedders whose checkpoint state dict
    contains norm parameters that the reconstructed model lacks.
    """
    from seesawml.models.transformers.norms import select_norm

    # Collect state_dict keys that look like embedding norm parameters
    sd_norm_prefixes: set[str] = set()
    for k in state_dict:
        if "jagged_embeddings" in k and ".norm." in k:
            # e.g. "model.jagged_preprocessor.numer_jagged_embeddings.0.norm._norm.weight"
            #  → prefix = "model.jagged_preprocessor.numer_jagged_embeddings.0"
            sd_norm_prefixes.add(k[: k.index(".norm.")])

    if not sd_norm_prefixes:
        return

    logging.info(f"Checkpoint has embedding norm keys for: {sorted(sd_norm_prefixes)}")

    # Walk model to find the matching modules
    patched = 0
    for name, module in model.named_modules():
        if name not in sd_norm_prefixes:
            continue
        if getattr(module, "use_norm", False):
            continue  # already has norm

        norm_prefix = f"{name}.norm."
        norm_keys = [k for k in state_dict if k.startswith(norm_prefix)]

        has_bias = any(k.endswith(".bias") for k in norm_keys)
        norm_type = "LayerNorm" if has_bias else "RMSNorm"

        # Infer embedding dim from the norm weight in state_dict
        weight_key = next(k for k in norm_keys if k.endswith(".weight"))
        embed_dim = state_dict[weight_key].shape[0]

        module.use_norm = True
        module.norm, _ = select_norm(norm_type, embed_dim, allowed={"LayerNorm", "RMSNorm"})
        patched += 1
        logging.info(f"[yellow]Patched {name} with {norm_type} (detected from checkpoint)[/yellow]")

    if not patched and sd_norm_prefixes:
        # Debug: list what modules exist at those paths
        all_names = {n for n, _ in model.named_modules()}
        for p in sorted(sd_norm_prefixes):
            found = p in all_names
            logging.warning(f"  norm prefix {p!r} found in model.named_modules(): {found}")


def _remap_legacy_embedding_norm_keys(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Remap pre-refactor embedding norm keys to the select_norm() wrapper layout.

    Old checkpoints stored ``nn.LayerNorm`` directly as ``*.norm.weight`` /
    ``*.norm.bias``.  The refactored embedders use ``select_norm()`` which
    wraps the underlying module as ``*.norm._norm.weight``, etc.
    """
    remapped: dict[str, Any] = {}
    n_remapped = 0
    for key, val in state_dict.items():
        if "jagged_embeddings" in key and ".norm." in key and "._norm." not in key:
            new_key = key.replace(".norm.", ".norm._norm.", 1)
            remapped[new_key] = val
            n_remapped += 1
        else:
            remapped[key] = val

    if n_remapped > 0:
        logging.info(f"[yellow]Remapped {n_remapped} legacy embedding norm key(s)[/yellow]")

    return remapped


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

    # Remap old-style embedding norm keys: pre-refactor checkpoints stored
    # LayerNorm parameters as ``*.norm.weight`` / ``*.norm.bias`` while the
    # refactored select_norm() wrapper stores them under ``*.norm._norm.*``.
    state_dict = _remap_legacy_embedding_norm_keys(state_dict)

    # Determine model class based on detected type
    model: BaseLightningModule
    if jagged:
        model = SigBkgFullNNClassifier(**hyper_params)
    else:
        model = SigBkgEventsNNClassifier(**hyper_params)

    # Patch missing embedding norm layers onto the model before loading weights
    _patch_embedding_norms_from_state_dict(model, state_dict)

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
    focal_gamma: float | None = None,
    ml_mass: float | None = None,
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
            logging.info("[green]  PLE enabled")
        else:
            logging.info("  PLE disabled")

    # Get column names from selection to determine input size
    selection = reports.get("selection", {})
    column_names = selection.get("events", {}).get("offset_used_columns", [])
    example_input = torch.randn(1, len(column_names))

    save_path = os.path.join(onnx_dir, f"{model_save_name}.onnx")

    # Pin mlmass to a fixed hypothesis (parametrized NN inference) before wrapping.
    torch_model = wrap_fixed_ml_mass(torch_model, selection, events_only=True, ml_mass=ml_mass)

    # Scaling is handled by NNDatasetScaler inside the model.
    # output_probabilities controls whether to output probabilities or raw logits.
    if output_probabilities:
        logging.info("Exporting model with probability output (scaling handled by NNDatasetScaler)...")

        wrapped_model = RawFlatWrapper(
            base_model=torch_model,
            num_classes=num_classes,
            focal_gamma=focal_gamma,
        )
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

        # focal_gamma is rejected upstream when output_probabilities=False, so
        # we pass None here and rely on the wrapper to validate.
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

    _save_metadata_if_success(
        result, checkpoint_path, model_save_name, onnx_dir, output_probabilities, None, focal_gamma, ml_mass=ml_mass
    )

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
    focal_gamma: float | None = None,
    valid_type_fields: dict[str, tuple[str, list[int]]] | None = None,
    ml_mass: float | None = None,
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
    valid_type_fields : dict[str, tuple[str, list[int]]] | None
        Per-collection type field configuration for computing valid masks at inference time.
        Maps collection name to ``(type_field_name, keep_values)``.
        Example: ``{"jets": ("jet_type", [2]), "electrons": ("el_type", [2])}``.

    Returns
    -------
    ExportResult
        Result with success status and path.
    """
    logging.info(f"Exporting jagged classifier (output_probabilities={output_probabilities})...")

    selection = reports.get("selection", {})

    # Derive collection names from the model's preprocessor (authoritative source).
    # The selection JSON may contain metadata keys (labels, class_weights, etc.)
    # that are not actual object collections.
    jagged_preprocessor = getattr(torch_model, "jagged_preprocessor", None)
    if jagged_preprocessor is not None and hasattr(jagged_preprocessor, "object_names"):
        collection_names = list(jagged_preprocessor.object_names)
    else:
        # Fallback: filter to entries that look like DatasetColumn dicts
        collection_names = [
            k
            for k in selection.keys()
            if k != "events" and isinstance(selection.get(k), dict) and "used_columns" in selection[k]
        ]
    logging.info(f"  Collections: {collection_names}")
    if jagged_preprocessor is not None:
        use_ple = getattr(jagged_preprocessor, "use_ple", False)
        if use_ple:
            logging.info("[green]  PLE enabled")
        else:
            logging.info("  PLE disabled")

    # Log pairwise attention
    particle_attention = getattr(torch_model, "particle_attention", None)
    if particle_attention is not None:
        logging.info("[green]  Pairwise attention enabled")
    else:
        logging.info("  Pairwise attention disabled")

    # Check for MET injection
    model_has_met_injection = has_met_injection(torch_model)
    if model_has_met_injection:
        logging.info("[green]  MET injection enabled")

    # Get object slices
    object_slices = getattr(torch_model, "object_slices", {})

    # Build X_events example input.
    # Two ways the model can need an events tensor:
    # - MET injection: a fixed (B, 2) tensor for [met, metphi].
    # - Flat events features (e.g. parametrized `mlmass`): (B, n_used) where
    #   the column count comes from the events selection.
    # If both are configured, the flat-features shape wins — MET features are
    # included in the events selection and the flat embedder consumes them.
    events_used_cols = list(selection.get("events", {}).get("offset_used_columns", []))
    X_events_example: torch.Tensor | None = None
    if len(events_used_cols) > 0:
        logging.info(f"  Building X_events input with {len(events_used_cols)} flat features: {events_used_cols}")
        X_events_example = torch.zeros(1, len(events_used_cols), dtype=torch.float32)
    elif model_has_met_injection:
        logging.info("  Building X_events input with 2 MET features: [met, metphi]")
        X_events_example = torch.zeros(1, 2, dtype=torch.float32)

    has_events_input = X_events_example is not None

    # Scaling is handled by NNDatasetScaler inside the model.
    # output_probabilities controls whether to output probabilities or raw logits.
    output_name = "probabilities" if output_probabilities else "logits"

    if output_probabilities:
        logging.info("Exporting model with probability output (scaling handled by NNDatasetScaler)...")
    else:
        logging.info("Exporting model with logits output...")

    # Pin mlmass to a fixed hypothesis (parametrized NN inference) before wrapping.
    torch_model = wrap_fixed_ml_mass(torch_model, selection, events_only=False, ml_mass=ml_mass)

    # Build example inputs (raw features + type field / valid as last column)
    input_names, example_inputs, dynamic_axes = build_jagged_example_inputs(
        collection_names,
        selection,
        object_slices,
        valid_type_fields=valid_type_fields,
    )

    # Add X_events to inputs if any events tensor is needed (MET or flat).
    if X_events_example is not None:
        input_names = ["X_events"] + input_names
        example_inputs = [X_events_example] + example_inputs
        dynamic_axes["X_events"] = {0: "batch_size"}

    wrapper = RawJaggedWrapper(
        base_model=torch_model,
        collection_names=collection_names,
        has_events_input=has_events_input,
        num_classes=num_classes if output_probabilities else None,
        focal_gamma=focal_gamma if output_probabilities else None,
        valid_type_fields=valid_type_fields,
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
        result,
        checkpoint_path,
        model_save_name,
        onnx_dir,
        output_probabilities,
        collection_names,
        focal_gamma,
        ml_mass=ml_mass,
    )

    logging.info("Jagged classifier export complete!")

    return result


def convert_from_checkpoint(
    checkpoint_path: str,
    onnx_dir: str,
    timestamp: str | None = None,
    name_suffix: str | None = None,
    output_probabilities: bool = True,
    focal_calibration: bool | None = None,
    valid_type_fields: dict[str, tuple[str, list[int]]] | None = None,
    ml_mass: float | None = None,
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
    focal_calibration : bool | None
        Controls whether the Psi^gamma focal-loss posterior correction
        (arXiv:2011.09172) is baked into the exported ONNX graph.

        - ``None`` (auto, default): enable iff the checkpoint's loss config has
          both a focal loss name and ``focal_calibration: true``.
        - ``True`` (force on): enable regardless of the opt-in flag; still errors
          out if the training loss is not focal or ``output_probabilities`` is False.
        - ``False`` (force off): never apply, even if the flag is set.
    valid_type_fields : dict[str, tuple[str, list[int]]] | None
        Per-collection type field configuration for computing valid masks at inference time.
        Maps collection name to ``(type_field_name, keep_values)``.
        Example: ``{"jets": ("jet_type", [2]), "electrons": ("el_type", [2])}``.
        Only used for jagged models.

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
    torch_model, hyper_params = _load_model_from_checkpoint(checkpoint_path, jagged=jagged)

    # Resolve focal calibration gamma once for both export paths. This also
    # validates the (focal_calibration, output_probabilities) combination
    # up-front so we fail before spending time on ONNX tracing.
    focal_gamma = _resolve_focal_gamma_from_hparams(hyper_params, output_probabilities, focal_calibration)

    logging.info("Loading training reports...")

    # Determine number of classes
    class_labels = reports.get("class_labels", {})
    num_classes = len(class_labels) if class_labels else 2
    logging.info(f"  Number of classes: {num_classes}")

    if jagged:
        return _export_jagged_classifier(
            torch_model,
            reports,
            num_classes,
            model_save_name,
            onnx_dir,
            checkpoint_path,
            output_probabilities,
            focal_gamma=focal_gamma,
            valid_type_fields=valid_type_fields,
            ml_mass=ml_mass,
        )
    else:
        return _export_flat_classifier(
            torch_model,
            reports,
            num_classes,
            model_save_name,
            onnx_dir,
            checkpoint_path,
            output_probabilities,
            focal_gamma=focal_gamma,
            ml_mass=ml_mass,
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
        - focal_calibration: Override auto-detected focal calibration behaviour.
          ``null`` (default) honours the ``training_config.loss.focal_calibration``
          flag baked into the checkpoint; ``True`` forces the correction on;
          ``False`` forces it off.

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

    # Parse valid_type_fields from config: {obj_name: {type_field: str, values: [int]}} -> {obj_name: (type_field, [int])}
    valid_type_fields: dict[str, tuple[str, list[int]]] | None = None
    vtf_cfg = onnx_cfg.get("valid_type_fields", None)
    if vtf_cfg is not None:
        valid_type_fields = {}
        for obj_name, obj_cfg in vtf_cfg.items():
            valid_type_fields[obj_name] = (str(obj_cfg["type_field"]), [int(v) for v in obj_cfg["values"]])

    ml_mass_cfg = onnx_cfg.get("ml_mass", None)
    ml_mass = float(ml_mass_cfg) if ml_mass_cfg is not None else None

    result = convert_from_checkpoint(
        checkpoint_path=checkpoint_path,
        onnx_dir=onnx_dir,
        timestamp=onnx_cfg.get("timestamp", None),
        name_suffix=onnx_cfg.get("name_suffix", None),
        output_probabilities=onnx_cfg.get("output_probabilities", True),
        focal_calibration=onnx_cfg.get("focal_calibration", None),
        valid_type_fields=valid_type_fields,
        ml_mass=ml_mass,
    )

    if not result.success:
        raise RuntimeError(f"ONNX export failed: {result.error_message}")


if __name__ == "__main__":
    main()
