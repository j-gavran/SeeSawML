from typing import Any, NamedTuple

import torch
from f9columnar.hdf5_dataloader import FullWeightedBatchType, WeightedBatchType
from f9columnar.utils.data_containers import ModalityDict

_LAYOUT_KEYS = {"cu_seqlens", "max_seqlen", "valid"}
_RESERVED_MODALITY_KEYS = {"events", "metadata"}


class UnpackedFlatBatch(NamedTuple):
    """Flat (events-only) batch view.

    `events` is the raw per-column dict yielded by the dataloader (including
    `y` and `w`). The `y`/`w` tensors are also surfaced directly for
    convenience so callers don't have to reach into the dict.
    """

    events: ModalityDict
    y: torch.Tensor
    w: torch.Tensor
    reports: dict[str, Any]


class UnpackedJaggedBatch(NamedTuple):
    """Multi-modality batch view.

    `modalities` is `{modality_name: per-column dict}` exactly as yielded
    by the dataloader. `events` is a direct handle to `modalities["events"]`.
    """

    modalities: dict[str, ModalityDict]
    events: ModalityDict
    y: torch.Tensor
    w: torch.Tensor
    reports: dict[str, Any]


class ModalityView(NamedTuple):
    """Feature columns + layout metadata for a single modality.

    `cu_seqlens`/`max_seqlen` are set for packed varlen modalities,
    `valid` is set for padded (dense) object modalities, and all three are
    `None` for flat (event-level) modalities.
    """

    columns: ModalityDict
    cu_seqlens: torch.Tensor | None
    max_seqlen: int | None
    valid: torch.Tensor | None


class CombinedVarlen(NamedTuple):
    """Combined varlen reorder perm + lengths produced by `combine_varlen_objects`."""

    cu_seqlens: torch.Tensor
    perm: torch.Tensor
    max_seqlen: int


def _feature_columns(modality: ModalityDict) -> ModalityDict:
    return {k: v for k, v in modality.items() if k not in _LAYOUT_KEYS}


class FlatBatchHandler:
    """Handler for flat (events-only) batches."""

    @staticmethod
    def unpack(batch: WeightedBatchType) -> UnpackedFlatBatch:
        events, reports = batch

        y = events.get("y")
        w = events.get("w")

        if y is None or w is None:
            missing = [k for k, v in (("y", y), ("w", w)) if v is None]
            raise ValueError(f"Flat batch is missing required tensor(s): {', '.join(missing)}")

        return UnpackedFlatBatch(events=events, y=y, w=w, reports=reports)


class JaggedBatchHandler:
    """Handler for multi-modality dict batches."""

    @staticmethod
    def unpack(batch: FullWeightedBatchType) -> UnpackedJaggedBatch:
        modalities, reports = batch

        events = modalities.get("events")
        if events is None:
            raise RuntimeError("Jagged batch is missing 'events' modality!")

        y = events.get("y")
        w = events.get("w")

        if y is None or w is None:
            missing = [k for k, v in (("y", y), ("w", w)) if v is None]
            raise ValueError(f"Jagged batch events is missing required tensor(s): {', '.join(missing)}")

        return UnpackedJaggedBatch(modalities=modalities, events=events, y=y, w=w, reports=reports)

    @staticmethod
    def view_modality(batch: FullWeightedBatchType, ds_name: str) -> ModalityView:
        """Return feature columns + layout metadata for a single modality."""
        modalities, _ = batch
        mod = modalities[ds_name]

        return ModalityView(
            columns=_feature_columns(mod),
            cu_seqlens=mod.get("cu_seqlens"),
            max_seqlen=mod.get("max_seqlen"),
            valid=mod.get("valid"),
        )

    @staticmethod
    def object_modalities(batch: FullWeightedBatchType) -> dict[str, ModalityView]:
        """Return views for every object modality (everything except reserved keys)."""
        modalities, _ = batch
        return {
            name: ModalityView(
                columns=_feature_columns(mod),
                cu_seqlens=mod.get("cu_seqlens"),
                max_seqlen=mod.get("max_seqlen"),
                valid=mod.get("valid"),
            )
            for name, mod in modalities.items()
            if name not in _RESERVED_MODALITY_KEYS
        }

    @staticmethod
    def combined_varlen(batch: FullWeightedBatchType) -> CombinedVarlen:
        """Extract the combined varlen reorder info from the `metadata` key."""
        modalities, reports = batch

        if not reports.get("combine_varlen_objects", False):
            raise RuntimeError("Varlen objects must be combined by the dataloader!")

        meta = modalities.get("metadata")
        if meta is None:
            raise RuntimeError("Missing 'metadata' entry — enable `combine_varlen_objects=True`.")

        cu_seqlens = meta.get("combined_cu_seqlens")
        perm = meta.get("combined_perm")

        if cu_seqlens is None or perm is None:
            raise RuntimeError("Missing 'combined_cu_seqlens' / 'combined_perm' in metadata!")

        max_seqlen_t = meta.get("combined_max_seqlen")
        if max_seqlen_t is not None:
            max_seqlen = int(max_seqlen_t.item()) if isinstance(max_seqlen_t, torch.Tensor) else int(max_seqlen_t)
        else:
            lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            max_seqlen = int(lengths.max().item()) if lengths.numel() > 0 else 0

        return CombinedVarlen(cu_seqlens=cu_seqlens, perm=perm, max_seqlen=max_seqlen)
