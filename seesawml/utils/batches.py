from typing import Any, NamedTuple

import torch
from f9columnar.hdf5_dataloader import FullWeightedBatchType, WeightedBatchType


class UnpackedWeightedBatch(NamedTuple):
    X: torch.Tensor
    y: torch.Tensor
    w: torch.Tensor
    y_aux: torch.Tensor | None
    reports: dict[str, Any]


class UnpackedDatasetBatch(NamedTuple):
    X: torch.Tensor
    y: torch.Tensor | None  # None for object datasets
    w: torch.Tensor | None  # None for object datasets
    y_aux: torch.Tensor | None
    culens: torch.Tensor | None
    culens_perm: torch.Tensor | None
    reports: dict[str, Any]


class JaggedPaddedInputs(NamedTuple):
    X_events: torch.Tensor
    Xs: list[torch.Tensor]
    type_tensors: list[torch.Tensor | None] | None


class JaggedVarlenInputs(NamedTuple):
    X_events: torch.Tensor
    Xs: list[torch.Tensor]
    type_tensors: list[torch.Tensor | None] | None
    culens: torch.Tensor
    culens_perm: torch.Tensor
    max_len: int


class FlatBatchHandler:
    """Handler for flat `WeightedBatchType` batches."""

    @staticmethod
    def unpack(batch: WeightedBatchType) -> UnpackedWeightedBatch:
        batch_dict, reports = batch

        X, y, w = batch_dict["X"], batch_dict["y"], batch_dict["w"]

        if X is None or y is None or w is None:
            missing = [k for k, v in (("X", X), ("y", y), ("w", w)) if v is None]
            raise ValueError(f"Flat batch is missing required tensor(s): {', '.join(missing)}")

        return UnpackedWeightedBatch(
            X=X,
            y=y,
            w=w,
            y_aux=batch_dict.get("y_aux", None),
            reports=reports,
        )


class JaggedBatchHandler:
    """Handler for `FullWeightedBatchType` (multi-dataset / jagged) batches."""

    @staticmethod
    def _collect_object_inputs(
        batch: FullWeightedBatchType,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor | None] | None]:
        datasets = batch[0]

        Xs: list[torch.Tensor] = []
        type_tensors: list[torch.Tensor | None] = []

        for dataset_name, ds_batch in datasets.items():
            if dataset_name == "events":
                continue

            X = ds_batch["X"]
            if X is None:
                raise RuntimeError(f"Dataset '{dataset_name}' is missing 'X' tensor!")

            type_tensor = ds_batch.get("y_aux", None)
            if type_tensor is not None:
                type_tensors.append(type_tensor)

            Xs.append(X)

        X_events = datasets["events"]["X"]
        if X_events is None:
            raise RuntimeError("Events dataset is missing 'X' tensor!")

        return X_events, Xs, type_tensors if len(type_tensors) > 0 else None  # type: ignore[return-value]

    @staticmethod
    def unpack(batch: FullWeightedBatchType, ds_name: str) -> UnpackedDatasetBatch:
        ds_batch = batch[0][ds_name]

        X = ds_batch["X"]
        if X is None:
            raise ValueError(f"Dataset '{ds_name}' batch is missing required tensor: X")

        culens = ds_batch.get("varlen_combined_culens")
        if culens is None:
            culens = ds_batch.get("culens")

        return UnpackedDatasetBatch(
            X=X,
            y=ds_batch.get("y", None),
            w=ds_batch.get("w", None),
            y_aux=ds_batch.get("y_aux", None),
            culens=culens,
            culens_perm=ds_batch.get("culens_perm", None),
            reports=batch[1],
        )

    def prepare_padded_inputs(self, batch: FullWeightedBatchType) -> JaggedPaddedInputs:
        X_events, Xs, type_tensors = self._collect_object_inputs(batch)

        return JaggedPaddedInputs(
            X_events=X_events,
            Xs=Xs,
            type_tensors=type_tensors,
        )

    def prepare_varlen_inputs(self, batch: FullWeightedBatchType) -> JaggedVarlenInputs:
        _, metadata = batch

        if not metadata["combine_varlen_objects"]:
            raise RuntimeError("Varlen objects must be combined by the dataloader!")

        X_events, Xs, type_tensors = self._collect_object_inputs(batch)

        events = batch[0]["events"]
        culens = events["varlen_combined_culens"]
        culens_perm = events["varlen_combined_perm"]

        if culens is None or culens_perm is None:
            raise RuntimeError("Varlen combined 'culens' and 'culens_perm' tensors are required!")

        max_len = int((culens[1:] - culens[:-1]).max().item())  # type: ignore[index]

        return JaggedVarlenInputs(
            X_events=X_events,
            Xs=Xs,
            type_tensors=type_tensors,
            culens=culens,
            culens_perm=culens_perm,
            max_len=max_len,
        )
