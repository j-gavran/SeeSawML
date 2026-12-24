import awkward as ak
import torch
from f9columnar.ml.collate import AwkwardCollate
from lightning.fabric.utilities import move_data_to_device
from seesawml.training.batch import ModelInputs, model_inputs


class FillerCollate:
    """Put batches through the collate of a training, which gives them filler rows and the same sizes."""

    def __init__(self) -> None:
        self.collate: AwkwardCollate | None = None

    def __call__(self, batch: ModelInputs) -> ModelInputs:
        columns: dict[str, ak.Array] = {}
        device = torch.device("cpu")
        for modality in batch.modalities.values():
            for name, column in modality.columns.items():
                device = column.device
                values = ak.from_numpy(column.cpu().numpy())
                if modality.cu_seqlens is not None:
                    values = ak.unflatten(values, modality.cu_seqlens.diff().cpu().numpy())
                columns[name] = values

        if self.collate is None:
            fields = {name: list(modality.columns) for name, modality in batch.modalities.items()}
            self.collate = AwkwardCollate(fields, fill=True)

        modalities, _ = self.collate((ak.zip(columns, depth_limit=1), {}))
        return model_inputs(move_data_to_device(modalities, device), batch.source_name)


def batch_sizes(batch: ModelInputs) -> dict[str, int]:
    """The sizes of a batch that a CUDA graph is recorded for, next to the number of events."""
    assert batch.combined is not None
    sizes = {"max_seqlen": batch.combined.max_seqlen, "num_pairs": batch.combined.num_pairs}
    for name, modality in batch.modalities.items():
        sizes[name] = next(iter(modality.columns.values())).shape[0]

    return sizes
