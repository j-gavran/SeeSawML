import math
from typing import ClassVar

import torch
from torch import nn

from seesawml.models.components.activations import get_activation


class FourierEncodingLayer(nn.Module):
    """Encode one standardized value with the sine and cosine of several frequencies, projected to `dim`.

    The projection reads the value itself, its sines and cosines, and a flag that marks a missing value. The
    frequencies start evenly spaced on a log scale, from 0.05 to `max_frequency` cycles per unit of the value.

    Parameters
    ----------
    dim : int
        Width of the output embedding.
    n_frequencies : int, default 16
        Number of frequencies.
    max_frequency : float, default 1.0
        Highest frequency at the start. It sets how fine the layer can resolve a value.
    learn_frequencies : bool, default True
        Whether to train the frequencies.
    act : str or None, default "SiLU"
        Activation after the projection. None makes the embedding linear in its inputs.

    References
    ----------
    - Gorishniy et al., "On Embeddings for Numerical Features in Tabular Deep Learning" (arXiv:2203.05556)
    """

    use_value: ClassVar[bool] = True  # whether the projection also reads the value itself

    frequencies: torch.Tensor  # nn.Parameter when `learn_frequencies=True`, else a buffer

    def __init__(
        self,
        dim: int,
        n_frequencies: int = 16,
        max_frequency: float = 1.0,
        learn_frequencies: bool = True,
        act: str | None = "SiLU",
    ) -> None:
        super().__init__()
        if n_frequencies < 1:
            raise ValueError(f"Required n_frequencies >= 1, got {n_frequencies}!")

        self.max_frequency = max_frequency

        init = self._initial_frequencies(n_frequencies)
        if learn_frequencies:
            self.frequencies = nn.Parameter(init)
        else:
            self.register_buffer("frequencies", init)

        n_inputs = 2 * n_frequencies + 1 + int(self.use_value)  # +1 for the flag of a missing value
        self.projection = nn.Linear(n_inputs, dim, bias=False)
        self.act = get_activation(act) if act is not None else None

    def _initial_frequencies(self, n_frequencies: int) -> torch.Tensor:
        """Return the frequencies in cycles per unit of the input, `(n_frequencies,)`."""
        return torch.logspace(math.log10(0.05), math.log10(self.max_frequency), n_frequencies)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode `x` of shape `(...)` as `(..., dim)`. Any non-finite value counts as missing."""
        x = x.unsqueeze(-1)
        missing = ~torch.isfinite(x)
        x = x.masked_fill(missing, 0.0)

        phase = 2.0 * math.pi * x * self.frequencies  # (..., N)
        features = [torch.sin(phase), torch.cos(phase)]
        if self.use_value:
            features.append(x)

        # a missing value keeps only its flag, so it gets its own learned vector
        h = torch.cat(features, dim=-1).masked_fill(missing, 0.0)
        z = self.projection(torch.cat([h, missing.to(h.dtype)], dim=-1))

        return z if self.act is None else self.act(z)


class AngleEncodingLayer(FourierEncodingLayer):
    """Encode one angle in radians, with the same embedding at -pi and +pi.

    The frequencies are the harmonics 1 to `n_frequencies`. They stay fixed and the projection does not read the angle
    itself, because either would break the wrap.

    Use it only if the smallest and largest values mean the same thing, as for phi or a delta phi over the full
    circle, but not for eta, theta or a delta phi within a jet.

    Parameters
    ----------
    dim : int
        Width of the output embedding.
    n_frequencies : int, default 4
        Number of harmonics.
    act : str or None, default "SiLU"
        Activation after the projection. None makes the embedding linear in its inputs.
    """

    use_value: ClassVar[bool] = False

    def __init__(self, dim: int, n_frequencies: int = 4, act: str | None = "SiLU") -> None:
        super().__init__(dim, n_frequencies=n_frequencies, learn_frequencies=False, act=act)

    def _initial_frequencies(self, n_frequencies: int) -> torch.Tensor:
        """Return the harmonics in cycles per radian, `(n_frequencies,)`."""
        return torch.arange(1, n_frequencies + 1) / (2.0 * math.pi)
