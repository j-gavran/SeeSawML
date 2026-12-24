import torch
from seesawml.training.batch import ModelInputs, SourceBatchView


def make_view(
    y: torch.Tensor,
    w: torch.Tensor | None = None,
    source_index: int = 0,
    metadata: dict[str, torch.Tensor] | None = None,
    inputs: ModelInputs | None = None,
) -> SourceBatchView:
    """The batch of one source, with weights of one and without any fields unless given."""
    y = y.long()
    w = torch.ones_like(y, dtype=torch.float32) if w is None else w.float()
    return SourceBatchView(
        inputs=ModelInputs({}) if inputs is None else inputs,
        metadata={**(metadata or {}), "y": y, "w": w},
        source_index=source_index,
    )
