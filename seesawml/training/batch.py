from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from seesawml.utils.constants import LAYOUT_KEYS, METADATA_MODALITY


@dataclass(slots=True)
class SourceBatchView:
    """Hold the batch of one source in the form that the model, the tasks and the trackers read.

    Several source names can share one source id, for example `2L_Run2` and `2L_Run3`. The id selects the
    parameters that these sources share. The name and its index select what every source keeps for itself.

    Attributes
    ----------
    inputs : dict[str, dict[str, torch.Tensor]]
        Model inputs, one dict of tensors per modality: its columns and its layout fields.
    metadata : dict[str, torch.Tensor]
        Metadata fields of the modalities in one dict, `y`, `w` and `source_id` among them.
    reports : Any
        Reports of the collate function, passed on unchanged.
    y : torch.Tensor
        Class label of every event, `(B,)` long.
    w : torch.Tensor
        Weight of every event, `(B,)` float32.
    source_id : int
        Id of the source in the model, `-1` for a name that the model does not know.
    source_ids : torch.Tensor
        Source id of every event, `(B,)` long. The model conditions on it.
    source_name : str
        Name of the source, the key of its loader. The composer picks the scalers, the bins and the embeddings
        of the source by it.
    source_name_indices : torch.Tensor
        Index of the source name for every event, `(B,)` long. It indexes what is kept per name: the class
        weights, the source weights and the statistics of the weight head.

    Examples
    --------
    The sources `2L_Run2` and `2L_Run3`, in this order in the dataset config, have the name indices 0 and 1.
    What `source_ids` holds depends on the `id` of each source. The values in the batches of the two sources:

    | `id` of `2L_Run2` | `id` of `2L_Run3` | `source_ids` | `source_name_indices` |
    |-------------------|-------------------|--------------|-----------------------|
    | 0                 | 1                 | 0 and 1      | 0 and 1               |
    | 0                 | 0                 | 0 and 0      | 0 and 1               |

    With the same `id`, the two sources share the parameters that the model keeps per id. Each still has its
    own class weights, scalers and tracker plots.
    """

    inputs: dict[str, dict[str, torch.Tensor]]
    metadata: dict[str, torch.Tensor]
    reports: Any
    y: torch.Tensor
    w: torch.Tensor
    source_id: int
    source_ids: torch.Tensor
    source_name: str
    source_name_indices: torch.Tensor


def _flatten_modality(triple: tuple[Mapping, Mapping, Mapping]) -> dict[str, torch.Tensor]:
    """Merge the columns of a modality and its layout fields into one dict.

    Parameters
    ----------
    triple : tuple[Mapping, Mapping, Mapping]
        The `(columns, layout, metadata)` triple of one modality, as the collate function gives it.

    Returns
    -------
    dict[str, torch.Tensor]
        The columns, and the layout fields of `LAYOUT_KEYS` that the modality has. The metadata is left out.
    """
    columns, layout, _ = triple
    out: dict[str, torch.Tensor] = dict(columns)
    if layout:
        for key in LAYOUT_KEYS:
            if key in layout:
                out[key] = layout[key]
    return out


def model_inputs(
    modalities: Mapping[str, Any],
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, torch.Tensor]]:
    """Split the collated modalities of one source into the model inputs and the metadata fields.

    Parameters
    ----------
    modalities : Mapping[str, Any]
        Collate output of one source: a `(columns, layout, metadata)` triple per modality. The entry `metadata`
        holds the fields of the whole batch in its second slot.

    Returns
    -------
    tuple[dict[str, dict[str, torch.Tensor]], dict[str, torch.Tensor]]
        The model inputs, one dict per modality with its columns and layout fields, and the metadata of all
        modalities in one dict (`y`, `w`, `source_id` and the rest).
    """
    inputs: dict[str, dict[str, torch.Tensor]] = {}
    flat_meta: dict[str, torch.Tensor] = {}

    for name, item in modalities.items():
        if name == METADATA_MODALITY:
            inputs[name] = dict(item[1])
            continue

        columns, layout, meta = item
        inputs[name] = _flatten_modality((columns, layout, meta))
        if meta:
            flat_meta.update(meta)

    return inputs, flat_meta


def unpack_source_batch(
    source_batch: tuple[Mapping[str, Any], dict],
    source_name: str,
    source_id: int,
    source_name_index: int,
) -> SourceBatchView:
    """Build the `SourceBatchView` of one source from its collate output.

    Parameters
    ----------
    source_batch : tuple[Mapping[str, Any], dict]
        The `(modalities, reports)` pair that the collate function gives for one source.
    source_name : str
        Name of the source, the key of its loader.
    source_id : int
        Id of the source in the model.
    source_name_index : int
        Index of the source name in the model, written into `source_name_indices` for every event.

    Returns
    -------
    SourceBatchView
        The model inputs, the metadata, the labels `y`, the weights `w` and the identity of the source.

    Raises
    ------
    RuntimeError
        If the metadata has no `y`, `w` or `source_id`, or the batch is empty.
    """
    modalities, reports = source_batch

    inputs, flat_meta = model_inputs(modalities)

    for required in ("y", "w", "source_id"):
        if required not in flat_meta:
            raise RuntimeError(f"Source batch metadata is missing {required!r}.")

    src_id = flat_meta["source_id"]
    if src_id.numel() == 0:
        raise RuntimeError("Empty source_id tensor - got an empty batch.")

    source_ids = src_id.to(torch.long)

    return SourceBatchView(
        inputs=inputs,
        metadata=flat_meta,
        reports=reports,
        y=flat_meta["y"].to(torch.long),
        w=flat_meta["w"].to(torch.float32),
        source_id=source_id,
        source_ids=source_ids,
        source_name=source_name,
        source_name_indices=source_ids.new_full(source_ids.shape, int(source_name_index)),
    )


def iter_combined_batch(batch: Any) -> list[tuple[str, tuple[Mapping[str, Any], dict]]]:
    """Return the `(source_name, source_batch)` pairs of the payload that Lightning hands to a step.

    Parameters
    ----------
    batch : Any
        What the dataloader yields. A `CombinedLoader` over `{name: DataLoader}` gives a dict
        `{name: (modalities, reports)}`, with `None` for a source that has no batch in this step. A single loader
        gives the `(modalities, reports)` tuple itself.

    Returns
    -------
    list[tuple[str, tuple[Mapping[str, Any], dict]]]
        One `(source_name, (modalities, reports))` pair per source that has a batch. The names are the keys of
        the dict: they are unique, while several sources can share a `source_id`. The tuple of a single loader
        comes back as one pair with the empty name.

    Raises
    ------
    RuntimeError
        If the payload has neither form, or a source gives something that is not a tuple.
    """
    if isinstance(batch, dict) and batch:
        out: list[tuple[str, tuple[Mapping[str, Any], dict]]] = []
        for name, v in batch.items():
            if v is None:
                continue

            if not isinstance(v, tuple):
                raise RuntimeError(f"Unexpected per-source payload type {type(v).__name__}!")

            out.append((str(name), v))

        if out:
            return out

    if isinstance(batch, tuple) and len(batch) == 2:
        return [("", batch)]

    raise RuntimeError(f"Unexpected batch payload type {type(batch).__name__}!")
