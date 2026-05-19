from collections.abc import Sequence

import torch
from torch import nn


class FixedMlMassInferenceWrapper(nn.Module):
    """Adapter that sets the `mlmass` column of the flat input X.

    The ONNX wrapper's signature is `forward(X, *Xs)` where `X` is the
    row-wise concatenation of every flat modality's columns. This adapter
    overwrites the configured column in `X` with a constant before calling
    the inner wrapper, baking the mass hypothesis into the ONNX graph.
    """

    ml_mass_value: torch.Tensor

    def __init__(
        self,
        inner: nn.Module,
        ml_mass_feature_idx: int,
        ml_mass: float,
    ) -> None:
        super().__init__()
        self.inner = inner
        self.ml_mass_feature_idx = int(ml_mass_feature_idx)
        self.register_buffer("ml_mass_value", torch.tensor(float(ml_mass), dtype=torch.float32))

    def forward(self, X: torch.Tensor, *Xs: torch.Tensor) -> torch.Tensor:
        out = X.clone()
        out[:, self.ml_mass_feature_idx] = self.ml_mass_value.to(X.dtype)
        return self.inner(out, *Xs)


def find_ml_mass_column_idx(flat_columns: Sequence[str]) -> int | None:
    """Return the global index of the `mlmass` column inside the concatenated flat X tensor.

    Matches case-insensitive substring `"mlmass"` so column names like
    `mlmass`, `MLmass`, `mlmass_GeV` all resolve. Returns ``None`` when no
    flat column contains the substring.
    """
    for i, name in enumerate(flat_columns):
        if "mlmass" in name.lower():
            return i
    return None
