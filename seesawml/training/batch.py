from dataclasses import dataclass
from typing import Any

import torch
from f9columnar.ml.collate import ModalitiesDict, SourceBatchTuple

from seesawml.utils.constants import METADATA_MODALITY

# what the dataloader yields in a step: the collate output of every source by its name, `None` for a source
# that has no batch in this step
LoaderBatch = dict[str, SourceBatchTuple | None]


@dataclass(slots=True)
class ModalityInputs:
    """Hold the columns of one modality.

    Attributes
    ----------
    columns : dict[str, torch.Tensor]
        One tensor per field, keyed by the field name of the dataset config. `(B,)` for a modality with one row per
        event. `(T,)` for a modality of objects, with one event after the other and the filler rows at the end.
    cu_seqlens : torch.Tensor | None
        `(B + 1,)` int32. The objects of event `b` are the rows from `cu_seqlens[b]` to `cu_seqlens[b + 1]`, and the
        rows from `cu_seqlens[B]` on are filler. `None` for a modality with one row per event.
    """

    columns: dict[str, torch.Tensor]
    cu_seqlens: torch.Tensor | None = None


@dataclass(slots=True)
class CombinedLayout:
    """Hold the order that packs the objects of all modalities event by event.

    The collate counts the two sizes on the CPU, so the model does not wait for the GPU to read them.

    Attributes
    ----------
    perm : torch.Tensor
        `(T,)` long. `rows[perm]` is the packed stream, where `rows` holds the rows of every modality of objects, one
        modality after the other. The filler of all modalities comes last.
    cu_seqlens : torch.Tensor
        `(B + 1,)` int32, where each event starts in the packed stream. The rows from `cu_seqlens[B]` on are filler.
    max_seqlen : int
        Number of objects of the largest event, or more in a batch with filler.
    num_pairs : int
        Number of object pairs within the events, or more in a batch with filler. An object also pairs with itself.
    """

    perm: torch.Tensor
    cu_seqlens: torch.Tensor
    max_seqlen: int
    num_pairs: int


@dataclass(slots=True)
class ModelInputs:
    """Hold the batch of one source, as the `forward` of every model reads it.

    Attributes
    ----------
    modalities : dict[str, ModalityInputs]
        The columns of each modality, keyed by the modality name of the dataset config.
    combined : CombinedLayout | None
        The packed order of all objects, `None` for a batch without objects.
    source_name : str | None
        Name of the source. The model picks the scalers, the bins and the embeddings of the source by it.

    Examples
    --------
    Two events, the first with two jets and the second with one, and one filler row:

    ```python
    cu_seqlens = torch.tensor([0, 2, 3], dtype=torch.int32)

    ModelInputs(
        modalities={
            "events": ModalityInputs({"met": torch.tensor([35.0, 80.0])}),
            "jet": ModalityInputs({"jet_pt": torch.tensor([90.0, 40.0, 60.0, 60.0])}, cu_seqlens),
        },
        combined=CombinedLayout(perm=torch.arange(4), cu_seqlens=cu_seqlens, max_seqlen=2, num_pairs=4),
        source_name="2L_Run2",
    )
    ```
    """

    modalities: dict[str, ModalityInputs]
    combined: CombinedLayout | None = None
    source_name: str | None = None


@dataclass(slots=True)
class SourceBatchView:
    """Hold the batch of one source with its labels, as the tasks and the trackers read it.

    Attributes
    ----------
    inputs : ModelInputs
        What the model reads.
    metadata : dict[str, torch.Tensor]
        Metadata fields of the modalities in one dict, `y` and `w` among them.
    source_index : int
        Index of the source name in the model. It selects what is kept per name: the class weights, the source weights
        and the statistics of the weight head.
    """

    inputs: ModelInputs
    metadata: dict[str, torch.Tensor]
    source_index: int

    @property
    def y(self) -> torch.Tensor:
        """Class label of every event, `(B,)` long."""
        return self.metadata["y"]

    @property
    def w(self) -> torch.Tensor:
        """Weight of every event, `(B,)` float32."""
        return self.metadata["w"]


def model_inputs(modalities: ModalitiesDict, source_name: str | None) -> ModelInputs:
    """Build the model inputs from the collated modalities of one source.

    Parameters
    ----------
    modalities : ModalitiesDict
        Collate output of one source: a `(columns, layout, metadata)` triple per modality. The entry `metadata`
        holds the combined layout of all objects in its second slot.
    source_name : str | None
        Name of the source, for the scalers, the bins and the embeddings of the model.

    Returns
    -------
    ModelInputs
        The inputs of the model.

    Raises
    ------
    ValueError
        If the combined layout does not have one entry for every object.
    """
    inputs = ModelInputs(modalities={}, source_name=source_name)
    n_objects = 0

    for name, (columns, layout_dict, _) in modalities.items():
        # f9columnar types every entry of a layout as `torch.Tensor | int`
        layout: dict[str, Any] = layout_dict

        if name == METADATA_MODALITY:
            inputs.combined = CombinedLayout(
                perm=layout["combined_perm"],
                cu_seqlens=layout["combined_cu_seqlens"],
                max_seqlen=layout["combined_max_seqlen"],
                num_pairs=layout["combined_num_pairs"],
            )
        elif columns:
            # a modality with metadata only, such as the labels, is not an input
            inputs.modalities[name] = ModalityInputs(columns, layout.get("cu_seqlens"))
            if layout.get("cu_seqlens") is not None:
                n_objects += next(iter(columns.values())).shape[0]

    # in the compiled model, this check would make the length of a source a sum of one size per modality, and PyTorch
    # cannot compile a pass over all sources whose length is a sum of more than 20 sizes
    if inputs.combined is not None and inputs.combined.perm.shape[0] != n_objects:
        raise ValueError(
            f"The combined layout of source {source_name!r} orders {inputs.combined.perm.shape[0]} objects, but its "
            f"modalities have {n_objects}."
        )

    return inputs


def source_views(batch: LoaderBatch, source_name_to_index: dict[str, int]) -> list[SourceBatchView]:
    """Build the view of every source from a batch of the dataloader that has labels.

    Every event of a source without `w` in its metadata has the weight one.

    Parameters
    ----------
    batch : LoaderBatch
        The collate output of every source, see `model_inputs`.
    source_name_to_index : dict[str, int]
        Index of every source name in the model.

    Returns
    -------
    list[SourceBatchView]
        The views, without the sources that have no batch in this step.

    Raises
    ------
    RuntimeError
        If the metadata of a source has no `y`, or its batch is empty.
    """
    views: list[SourceBatchView] = []

    for source_name, source_batch in batch.items():
        if source_batch is None:
            continue

        modalities, _ = source_batch
        metadata: dict[str, torch.Tensor] = {}
        for _, _, fields in modalities.values():
            metadata.update(fields)

        if "y" not in metadata:
            raise RuntimeError(f"Metadata of source {source_name!r} is missing 'y'.")

        metadata["y"] = metadata["y"].to(torch.long)

        if metadata["y"].numel() == 0:
            raise RuntimeError(f"Got an empty batch for source {source_name!r}.")

        if "w" in metadata:
            metadata["w"] = metadata["w"].to(torch.float32)
        else:
            metadata["w"] = torch.ones_like(metadata["y"], dtype=torch.float32)

        views.append(
            SourceBatchView(
                inputs=model_inputs(modalities, source_name),
                metadata=metadata,
                source_index=source_name_to_index[source_name],
            )
        )

    return views
