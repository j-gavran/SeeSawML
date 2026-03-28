"""Inference wrappers for ONNX export.

Overview
--------
Feature scaling (numerical standardization, categorical encoding) is handled
by ``NNDatasetScaler`` which lives **inside** the model as an ``nn.Module``.
This means the ONNX graph already contains all scaling operations, and C++
inference code can pass raw features directly without external preprocessing.

The wrappers in this module handle the remaining ONNX-specific concerns:

- **Type field extraction**: Jagged inputs arrive as (B, N, F+1) tensors where
  the last column is the particle type field. The wrapper splits this off and
  passes it as ``type_tensors`` to the model.
- **Output activation**: Converts raw logits to probabilities via sigmoid
  (binary) or softmax (multiclass).

Wrappers
--------
``RawFlatWrapper``
    For flat (events-only) models. Passes input through and applies
    sigmoid/softmax.
``RawJaggedWrapper``
    For jagged (multi-collection) models. Extracts type fields, routes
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
  ``(B, N, F+1)`` where the last column is the type field. Optionally
  ``X_events`` for MET injection.

All feature scaling, categorical encoding, and padding handling is performed
inside the ONNX graph — no external preprocessing is needed.
"""

from __future__ import annotations

import torch
from torch import nn

from seesawml.inference.onnx.constants import TYPE_FIELD_INDEX


def split_features_and_type(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract features and type field from jagged tensor.

    Parameters
    ----------
    x : torch.Tensor
        Input tensor of shape (batch, max_objects, features+1) where
        the last column is the type field.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        features : Tensor of shape (batch, max_objects, features)
        type_tensor : Tensor of shape (batch, max_objects)
    """
    return x[:, :, :TYPE_FIELD_INDEX], x[:, :, TYPE_FIELD_INDEX]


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
    """

    def __init__(self, base_model: nn.Module, num_classes: int | None = None) -> None:
        super().__init__()
        self.base_model = base_model
        self.num_classes = num_classes

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        logits = self.base_model(X)

        if self.num_classes is None:
            return logits
        if self.num_classes > 2:
            return torch.softmax(logits, dim=-1)

        return torch.sigmoid(logits).squeeze(-1)


class RawJaggedWrapper(nn.Module):
    """Thin wrapper for jagged models — type field extraction and optional probability output.

    Since scaling is handled inside the model via NNDatasetScaler,
    this wrapper only extracts type fields from the last column and
    optionally applies sigmoid/softmax.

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
    """

    def __init__(
        self,
        base_model: nn.Module,
        collection_names: list[str],
        has_events_input: bool = False,
        num_classes: int | None = None,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.collection_names = collection_names
        self.has_events_input = has_events_input
        self.num_classes = num_classes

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
        type_tensors = []

        for X in Xs:
            features, type_t = split_features_and_type(X)
            feature_Xs.append(features)
            type_tensors.append(type_t)

        logits = self.base_model(X_events, feature_Xs, type_tensors=type_tensors)

        if self.num_classes is None:
            return logits
        if self.num_classes > 2:
            return torch.softmax(logits, dim=-1)

        return torch.sigmoid(logits).squeeze(-1)
