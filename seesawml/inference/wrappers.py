"""Inference wrappers for ONNX export.

Overview
--------
Feature scaling (numerical standardization, categorical encoding) is handled
by ``NNDatasetScaler`` which lives **inside** the model as an ``nn.Module``.
This means the ONNX graph already contains all scaling operations, and C++
inference code can pass raw features directly without external preprocessing.

The wrappers in this module handle the remaining ONNX-specific concerns:

- **Valid mask computation**: Jagged inputs arrive as (B, N, F+1) tensors where
  the last column is either a pre-computed ``valid`` boolean or a type field
  (e.g. ``jet_type``). When ``valid_type_fields`` is configured, the wrapper
  computes the ``valid`` mask from the type field using the same logic as the
  HDF5 writer. Otherwise it treats the last column as a boolean.
- **Output activation**: Converts raw logits to probabilities via sigmoid
  (binary) or softmax (multiclass).

Wrappers
--------
``RawFlatWrapper``
    For flat (events-only) models. Passes input through and applies
    sigmoid/softmax.
``RawJaggedWrapper``
    For jagged (multi-collection) models. Computes valid masks, routes
    collections, and applies sigmoid/softmax.

ONNX Export Flow
----------------
1. Train the model normally — ``NNDatasetScaler`` is built during model
   construction and becomes part of ``state_dict``.
2. Run ``model_to_onnx`` (or ``convert_from_checkpoint``):
   - Loads the checkpoint (model already contains the scaler).
   - Wraps with ``RawFlatWrapper`` or ``RawJaggedWrapper``.
   - Calls ``torch.onnx.export`` to trace the full graph.
3. The resulting ``.onnx`` file accepts raw features and outputs probabilities.

C++ Inference
-------------
The exported ONNX model expects:

- **Flat models**: A single tensor ``X`` of shape ``(B, F)`` with raw
  numerical + categorical features in the column order from training.
- **Jagged models**: One tensor per collection ``X_<name>`` of shape
  ``(B, N, F+1)`` where the last column is the type field (e.g. ``jet_type``).
  Optionally ``X_events`` for MET injection. The wrapper computes the valid
  mask internally from the type field values.

All feature scaling, categorical encoding, and padding handling is performed
inside the ONNX graph — no external preprocessing is needed.
"""

from __future__ import annotations

import logging

import torch
from torch import nn

from seesawml.inference.onnx.constants import VALID_FIELD_INDEX
from seesawml.models.focal_calibration import focal_posterior_correction


def _maybe_apply_focal_correction(
    probs: torch.Tensor,
    focal_gamma: float | None,
) -> torch.Tensor:
    """Apply Psi^gamma correction in-place on the forward graph if requested.

    The wrapper layer is the right place to fold the correction in — it runs
    downstream of the softmax/sigmoid that produced ``probs`` and upstream of
    the ONNX output, so the exported graph naturally carries the correction.

    ``focal_gamma`` semantics:
    - ``None`` or ``0.0`` → identity (CE is strictly proper; no correction needed).
    - ``> 0.0`` → apply the analytic correction from arXiv:2011.09172.
    - ``< 0.0`` → caller error, surfaced by ``focal_posterior_correction``.
    """
    if focal_gamma is None or focal_gamma == 0.0:
        return probs
    return focal_posterior_correction(probs, focal_gamma)


def split_features_and_last_column(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a jagged tensor into features and the last column.

    Parameters
    ----------
    x : torch.Tensor
        Input tensor of shape (batch, max_objects, features+1).

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        features : Tensor of shape (batch, max_objects, features)
        last_col : Tensor of shape (batch, max_objects)
    """
    return x[:, :, :VALID_FIELD_INDEX], x[:, :, VALID_FIELD_INDEX]


class RawFlatWrapper(nn.Module):
    """Thin wrapper for flat (events-only) models — signature adaptation only.

    Since scaling is handled inside the model via NNDatasetScaler,
    this wrapper only applies sigmoid/softmax to produce probabilities.

    Parameters
    ----------
    base_model : nn.Module
        The trained PyTorch model.
    num_classes : int
        Number of output classes. If > 2, applies softmax; otherwise sigmoid.
        If None, returns raw logits.
    focal_gamma : float | None
        If set and > 0, bake the Psi^gamma focal-loss posterior correction
        (arXiv:2011.09172) into the ONNX graph after softmax/sigmoid.
        Only meaningful when ``num_classes is not None`` (i.e. probability
        output); rejected otherwise because the correction acts on probabilities.
    """

    def __init__(
        self,
        base_model: nn.Module,
        num_classes: int | None = None,
        focal_gamma: float | None = None,
    ) -> None:
        super().__init__()
        if focal_gamma is not None and num_classes is None:
            raise ValueError(
                "focal_gamma requires num_classes to be set (the correction acts on probabilities, not logits)."
            )
        self.base_model = base_model
        self.num_classes = num_classes
        self.focal_gamma = focal_gamma

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        logits = self.base_model(X)

        if self.num_classes is None:
            return logits
        if self.num_classes > 2:
            probs = torch.softmax(logits, dim=-1)
            return _maybe_apply_focal_correction(probs, self.focal_gamma)

        probs = torch.sigmoid(logits).squeeze(-1)
        return _maybe_apply_focal_correction(probs, self.focal_gamma)


class RawJaggedWrapper(nn.Module):
    """Thin wrapper for jagged models — valid mask computation and optional probability output.

    When ``valid_type_fields`` is provided, the wrapper computes the ``valid`` mask
    from the type field (last column) using the same logic as the HDF5 writer:
    ``valid = (type_value == keep[0]) | (type_value == keep[1]) | ...``.
    When not provided, the last column is treated as a pre-computed boolean mask.

    Parameters
    ----------
    base_model : nn.Module
        The trained PyTorch model.
    collection_names : list[str]
        Names of collections in order.
    has_events_input : bool
        Whether the model expects X_events as first input (for MET injection).
    num_classes : int | None
        Number of output classes. If > 2, applies softmax; if <= 2, sigmoid.
        If None, returns raw logits.
    focal_gamma : float | None
        If set and > 0, bake the Psi^gamma focal-loss posterior correction
        (arXiv:2011.09172) into the ONNX graph after softmax/sigmoid.
        Only meaningful when ``num_classes is not None``.
    valid_type_fields : dict[str, tuple[str, list[int]]] | None
        Per-collection type field configuration, same format as the HDF5 writer.
        Maps collection name to ``(type_field_name, keep_values)``.
        Example: ``{"jets": ("jet_type", [2]), "electrons": ("el_type", [2])}``.
    """

    def __init__(
        self,
        base_model: nn.Module,
        collection_names: list[str],
        has_events_input: bool = False,
        num_classes: int | None = None,
        focal_gamma: float | None = None,
        valid_type_fields: dict[str, tuple[str, list[int]]] | None = None,
    ) -> None:
        super().__init__()
        if focal_gamma is not None and num_classes is None:
            raise ValueError(
                "focal_gamma requires num_classes to be set (the correction acts on probabilities, not logits)."
            )
        self.base_model = base_model
        self.collection_names = collection_names
        self.has_events_input = has_events_input
        self.num_classes = num_classes
        self.focal_gamma = focal_gamma

        # Build per-collection keep_values tensors (aligned with collection_names)
        self._keep_values: nn.ParameterList = nn.ParameterList()
        self._has_type_field: list[bool] = []

        for coll_name in collection_names:
            spec = valid_type_fields.get(coll_name) if valid_type_fields else None
            if spec is not None:
                _, keep_values = spec
                self._keep_values.append(
                    nn.Parameter(torch.tensor(keep_values, dtype=torch.float32), requires_grad=False)
                )
                self._has_type_field.append(True)
                logging.info(f"  ONNX valid: {coll_name} -> type field in {keep_values}")
            else:
                # Placeholder (not used), ParameterList needs consistent length
                self._keep_values.append(nn.Parameter(torch.empty(0, dtype=torch.float32), requires_grad=False))
                self._has_type_field.append(False)

    def _compute_valid(self, type_col: torch.Tensor, coll_idx: int) -> torch.Tensor:
        """Compute valid mask from type field values.

        Parameters
        ----------
        type_col : torch.Tensor
            Type field values of shape (batch, max_objects).
        coll_idx : int
            Index into collection_names / _keep_values.

        Returns
        -------
        torch.Tensor
            Boolean valid mask of shape (batch, max_objects).
        """
        if not self._has_type_field[coll_idx]:
            return type_col.bool()

        keep = self._keep_values[coll_idx]
        return (type_col.unsqueeze(-1) == keep).any(dim=-1)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        # Extract X_events if present
        if self.has_events_input:
            X_events = inputs[0]
            Xs = inputs[1:]
        else:
            X_events = None
            Xs = inputs

        expected_collections = len(self.collection_names)
        if len(Xs) != expected_collections:
            raise ValueError(
                f"Expected {expected_collections} collection tensors for {self.collection_names}, but got {len(Xs)}"
            )

        feature_Xs = []
        valid_tensors = []

        for i, X in enumerate(Xs):
            features, last_col = split_features_and_last_column(X)
            feature_Xs.append(features)
            valid_tensors.append(self._compute_valid(last_col, i))

        logits = self.base_model(X_events, feature_Xs, valid=valid_tensors)

        if self.num_classes is None:
            return logits
        if self.num_classes > 2:
            probs = torch.softmax(logits, dim=-1)
            return _maybe_apply_focal_correction(probs, self.focal_gamma)

        probs = torch.sigmoid(logits).squeeze(-1)
        return _maybe_apply_focal_correction(probs, self.focal_gamma)
