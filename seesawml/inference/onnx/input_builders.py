"""Build example inputs for ONNX export tracing."""

from __future__ import annotations

import logging
from typing import Any

import torch

from seesawml.inference.onnx.constants import DEFAULT_MAX_OBJECTS, VALID_FIELD_INDEX


def get_collection_max_objects(
    coll_name: str,
    object_slices: dict[str, slice],
) -> int:
    """Get max objects for a collection from object slices.

    Parameters
    ----------
    coll_name : str
        Collection name.
    object_slices : dict[str, slice]
        Object slices from model.

    Returns
    -------
    int
        Max objects for this collection.
    """
    obj_slice = object_slices.get(coll_name)
    if obj_slice is not None:
        return obj_slice.stop - obj_slice.start
    logging.warning(f"  No object_slice found for {coll_name}, using default {DEFAULT_MAX_OBJECTS}")
    return DEFAULT_MAX_OBJECTS


def create_collection_example_input(
    max_objects: int,
    coll_selection: dict[str, Any],
    keep_values: list[int] | None = None,
) -> torch.Tensor:
    """Create example input tensor for a single collection.

    Parameters
    ----------
    max_objects : int
        Maximum objects in this collection.
    coll_selection : dict[str, Any]
        Selection info for this collection.
    keep_values : list[int] | None
        Valid type values for the last column. If provided, the last column is
        filled with the first keep value (so the example has all-valid particles).
        If None, the last column is set to 1.0 (pre-computed valid boolean).

    Returns
    -------
    torch.Tensor
        Example input of shape (1, max_objects, n_features).
    """
    n_features = len(coll_selection.get("offset_used_columns", [])) + 1
    example_input = torch.zeros(1, max_objects, n_features, dtype=torch.float32)

    # Fill numerical features with non-trivial values
    numer_idx = list(coll_selection.get("offset_numer_columns_idx", []))
    if len(numer_idx) > 0:
        example_input[:, :, numer_idx] = torch.randn(1, max_objects, len(numer_idx))

    # Last column: type field value (if valid_type_fields configured) or valid=True
    if keep_values is not None:
        example_input[:, :, VALID_FIELD_INDEX] = float(keep_values[0])
    else:
        example_input[:, :, VALID_FIELD_INDEX] = 1.0

    return example_input


def build_jagged_example_inputs(
    collection_names: list[str],
    selection: dict[str, Any],
    object_slices: dict[str, slice],
    valid_type_fields: dict[str, tuple[str, list[int]]] | None = None,
) -> tuple[list[str], list[torch.Tensor], dict[str, dict[int, str]]]:
    """Build example inputs for jagged model export.

    Parameters
    ----------
    collection_names : list[str]
        Names of collections to build inputs for.
    selection : dict[str, Any]
        Selection info from reports.
    object_slices : dict[str, slice]
        Object slices from model.
    valid_type_fields : dict[str, tuple[str, list[int]]] | None
        Per-collection type field configuration. If provided, example inputs
        use type field values; otherwise they use valid=True.

    Returns
    -------
    tuple[list[str], list[torch.Tensor], dict[str, dict[int, str]]]
        Input names, example inputs, and dynamic axes.
    """
    input_names: list[str] = []
    example_inputs: list[torch.Tensor] = []
    dynamic_axes: dict[str, dict[int, str]] = {}

    for coll_name in collection_names:
        logging.info(f"  Processing collection: {coll_name}")

        max_objects = get_collection_max_objects(coll_name, object_slices)
        logging.info(f"    max_objects: {max_objects}")

        coll_selection = selection.get(coll_name, {})

        keep_values = None
        if valid_type_fields is not None:
            spec = valid_type_fields.get(coll_name)
            if spec is not None:
                keep_values = spec[1]

        example_input = create_collection_example_input(
            max_objects=max_objects,
            coll_selection=coll_selection,
            keep_values=keep_values,
        )

        input_name = f"X_{coll_name}"
        input_names.append(input_name)
        example_inputs.append(example_input)
        dynamic_axes[input_name] = {0: "batch_size", 1: f"max_objects_{coll_name}"}

    return input_names, example_inputs, dynamic_axes
