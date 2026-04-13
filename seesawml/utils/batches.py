from __future__ import annotations

from typing import Any

import torch
from f9columnar.hdf5_dataloader import FullWeightedBatchType, WeightedBatchType


def unpack_weighted_batch(
    batch: WeightedBatchType,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, dict[str, Any]]:
    """Return ``(X, y, w, y_aux, reports)`` from a weighted batch."""

    batch_dict, reports = batch
    return (
        batch_dict.get("X"),
        batch_dict.get("y"),
        batch_dict.get("w"),
        batch_dict.get("y_aux"),
        reports,
    )


def unpack_dataset_batch(
    ds_batch: dict[str, torch.Tensor | None],
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Return ``(X, y, w, y_aux, culens)`` for a per-dataset batch dict.

    Prefers ``varlen_combined_culens`` when present, falling back to ``culens``.
    """

    culens = ds_batch.get("varlen_combined_culens")
    if culens is None:
        culens = ds_batch.get("culens")

    return (
        ds_batch.get("X"),
        ds_batch.get("y"),
        ds_batch.get("w"),
        ds_batch.get("y_aux"),
        culens,
    )


def prepare_jagged_model_inputs(
    batch: FullWeightedBatchType,
) -> tuple[
    torch.Tensor | None,
    list[torch.Tensor],
    list[torch.Tensor | None] | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Return ``(X_events, Xs, type_tensors, culens, culens_perm)`` for jagged batches."""

    Xs: list[torch.Tensor] = []
    type_tensors: list[torch.Tensor | None] = []

    for dataset_name, ds_batch in batch[0].items():
        if dataset_name == "events":
            continue

        X, _, _, type_tensor, _ = unpack_dataset_batch(ds_batch)
        if X is None:
            raise ValueError(f"X is None for dataset {dataset_name}, cannot prepare model inputs.")

        Xs.append(X)
        if type_tensor is not None:
            type_tensors.append(type_tensor)

    events_batch = batch[0]["events"]
    X_events, _, _, _, events_culens = unpack_dataset_batch(events_batch)
    combine_varlen_objects = batch[1].get("combine_varlen_objects", False)

    if batch[1].get("is_varlen", False) and not combine_varlen_objects:
        raise RuntimeError("Varlen objects must be combined by the dataloader!")

    return (
        X_events,
        Xs,
        type_tensors if type_tensors else None,
        events_culens if combine_varlen_objects else None,
        events_batch.get("varlen_combined_perm") if combine_varlen_objects else None,
    )
