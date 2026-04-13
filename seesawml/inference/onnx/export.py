"""Generic ONNX export utilities.

This module provides reusable components for exporting PyTorch models to ONNX format,
including validation, output comparison, and error handling.
"""

from __future__ import annotations

import copy
import logging
import os
from dataclasses import dataclass
from typing import Any, no_type_check

import onnx
import onnxruntime
import torch

from seesawml.inference.onnx.constants import ONNX_ATOL, ONNX_OPSET_VERSION, ONNX_RTOL
from seesawml.inference.onnx.utils import test_onnx_export
from seesawml.models.transformers.attention import (
    Attend,
    Attention,
    AttentionBlock,
    ClassAttention,
    VarlenAttend,
    VarlenAttention,
    VarlenAttentionBlock,
    VarlenClassAttention,
)
from seesawml.models.transformers.part.config import METConfig, METFeatureSpec


@dataclass
class ExportResult:
    """Result of an ONNX export operation.

    Attributes
    ----------
    success : bool
        Whether export succeeded.
    save_path : str
        Path where ONNX model was saved (or attempted).
    error_message : str | None
        Error message if export failed.
    """

    success: bool
    save_path: str
    error_message: str | None = None


def to_tensor_list(x: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...]) -> list[torch.Tensor]:
    """Convert model output to a list of tensors.

    Parameters
    ----------
    x : torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...]
        Model output as single tensor, list, or tuple.

    Returns
    -------
    list[torch.Tensor]
        Output tensors as a list.

    Raises
    ------
    TypeError
        If x is not a tensor, list, or tuple.
    """
    if isinstance(x, torch.Tensor):
        return [x]

    if isinstance(x, (list, tuple)):
        return list(x)

    raise TypeError(f"Unsupported output type: {type(x)}")


def validate_onnx_model(save_path: str) -> tuple[bool, str | None]:
    """Validate ONNX model using onnx.checker, with ORT as a pragmatic fallback.

    The strict ONNX checker may reject models that ORT can load and run correctly
    (e.g. PyTorch 2.9 TorchScript exporter generates graphs with empty-string
    node inputs that newer onnx checkers flag but ORT handles fine).  When the
    strict checker fails we therefore attempt an ORT load as a second opinion.

    Parameters
    ----------
    save_path : str
        Path to the ONNX model file.

    Returns
    -------
    tuple[bool, str | None]
        (is_valid, error_message) - True if valid, error message if not.
    """
    try:
        onnx_model = onnx.load(save_path)
        onnx.checker.check_model(onnx_model)
        return True, None
    except Exception as checker_error:
        # Strict checker failed — try ORT as a pragmatic validator.
        # If ORT can load the model it is runnable despite the structural warning.

        try:
            onnxruntime.InferenceSession(save_path, providers=["CPUExecutionProvider"])
            logging.warning(f"ONNX strict checker failed but ORT loaded successfully (proceeding): {checker_error}")
            return True, None
        except Exception as ort_error:
            return False, f"ONNX validation failed: checker={checker_error}; ORT={ort_error}"


def export_onnx_model(
    model: torch.nn.Module,
    example_input: torch.Tensor | tuple[torch.Tensor, ...],
    save_path: str,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
    atol: float = ONNX_ATOL,
    rtol: float = ONNX_RTOL,
    opset_version: int = ONNX_OPSET_VERSION,
) -> ExportResult:
    """Export model to ONNX and verify output matches.

    Parameters
    ----------
    model : torch.nn.Module
        Model to export.
    example_input : torch.Tensor | tuple[torch.Tensor, ...]
        Example input(s) for tracing.
    save_path : str
        Path to save the ONNX model.
    input_names : list[str]
        Names for ONNX inputs.
    output_names : list[str]
        Names for ONNX outputs.
    dynamic_axes : dict[str, dict[int, str]]
        Dynamic axes specification.
    atol : float
        Absolute tolerance for output comparison.
    rtol : float
        Relative tolerance for output comparison.
    opset_version : int
        ONNX opset version.

    Returns
    -------
    ExportResult
        Result containing success status and path.
    """
    logging.info(f"Exporting to {save_path}")

    model = prepare_model_for_export(model)

    with torch.no_grad():
        if isinstance(example_input, tuple):
            torch_output = model(*example_input)
        else:
            torch_output = model(example_input)

    args = example_input if isinstance(example_input, tuple) else (example_input,)

    try:
        torch.onnx.export(
            model,
            args=args,
            f=save_path,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=opset_version,
            external_data=False,  # Keep weights embedded in the ONNX file
        )
    except RuntimeError:
        # Fall back to the legacy TorchScript exporter.
        torch.onnx.export(
            model,
            args=args,
            f=save_path,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=opset_version,
            dynamo=False,
        )

    logging.info(f"Model saved to {save_path}")

    # Validate ONNX model structure
    is_valid, validation_error = validate_onnx_model(save_path)
    if not is_valid:
        logging.critical(validation_error)
        if os.path.exists(save_path):
            os.remove(save_path)
        return ExportResult(success=False, save_path=save_path, error_message=validation_error)

    # Test ONNX inference and compare outputs
    onnx_output = test_onnx_export(example_input, save_path)

    torch_out_list = [t.detach().cpu() for t in to_tensor_list(torch_output)]
    onnx_out_list = [t.detach().cpu() for t in to_tensor_list(onnx_output)]

    # Use both absolute and relative tolerance for robust comparison
    success = len(torch_out_list) == len(onnx_out_list) and all(
        torch.allclose(t, o, atol=atol, rtol=rtol) for t, o in zip(torch_out_list, onnx_out_list)
    )

    if success:
        logging.info(f"Export successful: {save_path}")
        return ExportResult(success=True, save_path=save_path)

    # Log detailed error info
    error_lines = [f"Export verification failed: {save_path}"]
    for i, (t, o) in enumerate(zip(torch_out_list, onnx_out_list)):
        max_diff = (t - o).abs().max().item()
        mean_diff = (t - o).abs().mean().item()
        error_lines.append(f"  Output {i}: max_diff={max_diff:.6e}, mean_diff={mean_diff:.6e}")
        error_lines.append(f"    PyTorch: min={t.min():.4f}, max={t.max():.4f}, shape={t.shape}")
        error_lines.append(f"    ONNX:    min={o.min():.4f}, max={o.max():.4f}, shape={o.shape}")

    error_message = "\n".join(error_lines)
    logging.critical(error_message)

    # Clean up failed export
    if os.path.exists(save_path):
        os.remove(save_path)
        logging.warning(f"Removed failed export: {save_path}")

    return ExportResult(success=False, save_path=save_path, error_message=error_message)


def prepare_model_for_export(torch_model: torch.nn.Module) -> torch.nn.Module:
    """Prepare model by deep copying and configuring for ONNX compatibility.

    Parameters
    ----------
    torch_model : torch.nn.Module
        Original model (will NOT be modified).

    Returns
    -------
    torch.nn.Module
        Copy of model ready for export.

    Notes
    -----
    Configures:
    - torch.compile wrapper (unwrapped)
    - Pairwise attention features (switched to ONNX-compatible full-matrix mode)

    """
    # Deep copy to avoid mutating the original
    model = copy.deepcopy(torch_model)

    # Unwrap torch.compile if present
    if hasattr(model, "_orig_mod") and model._orig_mod is not None:
        logging.info("Detected torch.compile wrapper; unwrapping.")
        model = model._orig_mod  # type: ignore[assignment]

    model = model.eval().cpu()

    # Convert varlen attention modules to batched equivalents
    _convert_varlen_to_batched(model)

    # Force all Attend modules to MATH-only SDP backend (flash/mem_efficient are not ONNX-traceable)
    _force_math_sdp_backend(model)

    # Enable ONNX-safe masking paths for higher-order CANDY attention.
    _enable_rank3_onnx_mode(model)
    _enable_routing_onnx_mode(model)

    # Update MET spec indices (X_events has only 2 features: met, metphi)
    _update_met_spec_for_export(model)

    return model


@no_type_check
def _update_met_spec_for_export(model: torch.nn.Module) -> None:
    """Update MET spec indices.

    ONNX export uses a simplified X_events with only 2 features: [met, metphi].
    This updates the model's MET config spec to use indices 0, 1 instead of the
    original training indices.
    """

    for module in model.modules():
        if hasattr(module, "_met_config") and module._met_config is not None:
            old_config = module._met_config
            new_spec = METFeatureSpec(
                object_name=old_config.spec.object_name,
                pt_index=0,
                phi_index=1,
            )
            module._met_config = METConfig(
                spec=new_spec,
                quantities=old_config.quantities,
                injection_mode=old_config.injection_mode,
                gate_init_bias=old_config.gate_init_bias,
                embedding_dim=old_config.embedding_dim,
                pairwise_bias=old_config.pairwise_bias,
                pairwise_dim=old_config.pairwise_dim,
                pairwise_symmetric=old_config.pairwise_symmetric,
            )
            logging.info("  Updated MET config spec: indices=[0, 1]")


def _split_module_path(path: str) -> tuple[str, str]:
    """Split 'a.b.c' into ('a.b', 'c'). For top-level 'c', returns ('', 'c')."""
    parts = path.rsplit(".", 1)
    if len(parts) == 1:
        return "", parts[0]

    return parts[0], parts[1]


def _convert_varlen_to_batched(model: torch.nn.Module) -> None:
    """Convert varlen attention modules to batched equivalents.

    Varlen attention (`varlen_attn`) is not supported by ONNX.  The varlen and
    batched attention classes share identical learnable parameters via
    `_AttentionBase`, so we can swap module classes in-place.  The `Attend`
    module that replaces `VarlenAttend` already falls back to
    `_manual_attention` when `torch.onnx.is_in_onnx_export()` is True.

    For varlen models, the CLS token from `VarlenCLS.cls_token` (shape `(1, D)`)
    is transferred to a batched `cls_token` parameter (shape `(1, 1, D)`).

    Parameters
    ----------
    model : torch.nn.Module
        Model to convert (modified in-place).
    """
    logging.info("Converting varlen attention modules to batched equivalents for ONNX export.")

    converted = 0
    for name, module in model.named_modules():
        # Swap VarlenAttend -> Attend (no learnable params)
        if isinstance(module, VarlenAttend):
            parent_name, attr_name = _split_module_path(name)
            parent = model.get_submodule(parent_name) if parent_name else model
            new_attend = Attend(
                heads=module.heads,
                dim_head=module.dim_head,
                dropout_p=0.0,
                qk_norm_type=module.qk_norm_type,
                sdp_backend={"enable_math": True},
            )
            setattr(parent, attr_name, new_attend)
            converted += 1

        # Swap higher-level module classes (same state dict layout)
        elif isinstance(module, VarlenAttention):
            module.__class__ = Attention  # type: ignore[assignment]

        elif isinstance(module, VarlenClassAttention):
            module.__class__ = ClassAttention  # type: ignore[assignment]

        elif isinstance(module, VarlenAttentionBlock):
            module.__class__ = AttentionBlock  # type: ignore[assignment]

    # Convert varlen CLS handling on any module that supports it
    cls_converted = 0
    for module in model.modules():
        try:
            module.convert_varlen_cls_to_batched()
            cls_converted += 1
        except AttributeError:
            pass

    if converted > 0:
        logging.info(f"  Converted {converted} VarlenAttend module(s) to Attend.")

    if cls_converted > 0:
        logging.info(f"  Converted varlen CLS tokens to batched format in {cls_converted} module(s).")


def _force_math_sdp_backend(model: torch.nn.Module) -> None:
    """Force all Attend modules to use the MATH SDP backend.

    Flash and mem-efficient backends are CUDA-specific custom kernels that are
    not ONNX-traceable. The MATH backend decomposes into standard ops that ONNX
    can represent.

    Parameters
    ----------
    model : torch.nn.Module
        Model to configure (modified in-place).
    """
    logging.info("Forcing MATH-only SDP backend on Attend modules for ONNX export.")

    _onnx_sdp_backend = {"enable_math": True}
    count = 0

    for module in model.modules():
        if isinstance(module, Attend) and module.use_sdp:
            module._setup_sdp_attention(_onnx_sdp_backend)
            count += 1

    if count > 0:
        logging.info(f"  Forced MATH-only SDP backend on {count} Attend module(s).")


def _enable_rank3_onnx_mode(model: torch.nn.Module) -> None:
    """Enable ONNX-compatible mode for rank-3 attention modules."""
    try:
        from seesawml.models.transformers.rank3_attention.attention import Rank3Attend, Rank3ClassAttend
    except ImportError:
        return

    if hasattr(model, "_partial_participation") and model._partial_participation:
        logging.warning("CANDY with _partial_participation=True has untested 5D ScatterND indexing for ONNX export.")

    r3_count = r3c_count = 0
    for module in model.modules():
        if isinstance(module, Rank3Attend):
            module.onnx_safe = True
            r3_count += 1
        elif isinstance(module, Rank3ClassAttend):
            module.onnx_safe = True
            r3c_count += 1

    if r3_count + r3c_count > 0:
        logging.info(
            f"  Enabled ONNX-compatible rank-3 attention: {r3_count} Rank3Attend, {r3c_count} Rank3ClassAttend"
        )


def _enable_routing_onnx_mode(model: torch.nn.Module) -> None:
    """Prepare routing modules for ONNX export."""
    # Current routing uses standard ONNX-traceable ops only.


@no_type_check
def extract_valid_type_values(torch_model: torch.nn.Module) -> dict[str, list[float]]:
    """Extract valid type values from model's jagged preprocessor.

    These values are used to set the type field in example inputs,
    preventing 100% masking which causes attention softmax NaN.

    Parameters
    ----------
    torch_model : torch.nn.Module
        Model with jagged_preprocessor attribute.

    Returns
    -------
    dict[str, list[float]]
        Mapping of collection name to valid type values.
    """
    valid_type_values: dict[str, list[float]] = {}

    if not hasattr(torch_model, "jagged_preprocessor"):
        return valid_type_values

    prep = torch_model.jagged_preprocessor
    if not hasattr(prep, "_valid_type_tensors") or not hasattr(prep, "object_names"):
        return valid_type_values

    for i, obj_name in enumerate(prep.object_names):
        if i < len(prep._valid_type_tensors) and len(prep._valid_type_tensors[i]) > 0:
            valid_type_values[obj_name] = prep._valid_type_tensors[i].tolist()
            logging.info(f"  Found valid_types for {obj_name}: {valid_type_values[obj_name]}")

    return valid_type_values


@no_type_check
def has_met_injection(model: torch.nn.Module) -> bool:
    """Check if model has MET injection enabled.

    Parameters
    ----------
    model : torch.nn.Module
        Model to check (may be wrapped).

    Returns
    -------
    bool
        True if the model uses MET injection.
    """
    if hasattr(model, "_met_config"):
        return model._met_config is not None
    if hasattr(model, "base_model"):
        return has_met_injection(model.base_model)
    return False


def get_met_spec(model: torch.nn.Module) -> METFeatureSpec | None:
    """Get MET spec from a model or wrapped base model if present."""
    if hasattr(model, "_met_config"):
        return model._met_config.spec if model._met_config is not None else None
    if hasattr(model, "base_model"):
        return get_met_spec(model.base_model)
    return None
