from collections.abc import Sequence

import torch
from torch import nn


class FixedMlMassInferenceWrapper(nn.Module):
    """Set the `mlmass` column of the event input to a constant, so that the graph holds the mass hypothesis.

    Parameters
    ----------
    inner : nn.Module
        The wrapper of the model, whose first input is the `(1, F)` event input.
    event_columns : Sequence[str]
        The columns of the event input. The first name that contains `mlmass`, in any case, is the one to set.
    ml_mass : float
        The mass hypothesis in GeV.
    """

    ml_mass_value: torch.Tensor

    def __init__(self, inner: nn.Module, event_columns: Sequence[str], ml_mass: float) -> None:
        super().__init__()
        self.inner = inner
        self.column = self._find_column(event_columns)
        self.register_buffer("ml_mass_value", torch.tensor(float(ml_mass), dtype=torch.float32))

    @staticmethod
    def _find_column(event_columns: Sequence[str]) -> int:
        for i, name in enumerate(event_columns):
            if "mlmass" in name.lower():
                return i

        raise ValueError(f"`inference.ml_mass` needs an event column with `mlmass` in its name, got {event_columns}.")

    def forward(self, X: torch.Tensor, *Xs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        out = X.clone()
        out[:, self.column] = self.ml_mass_value.to(X.dtype)
        return self.inner(out, *Xs)
