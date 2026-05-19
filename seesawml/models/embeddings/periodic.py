from dataclasses import dataclass

import torch
import torch.nn as nn

from seesawml.models.components.activations import get_activation


@dataclass(frozen=True)
class PeriodicSpec:
    n_frequencies: int = 24
    sigma_init: float = 0.1
    learn_frequencies: bool = True
    act: str | None = None


class PeriodicEncodingLayer(nn.Module):
    """`P(x) = [sin(2pi c_i x), cos(2pi c_i x)]` for learnable `c`.

    **Reference:** Gorishniy et al. (2203.05556).
    """

    frequencies: torch.Tensor  # nn.Parameter when `learn_frequencies=True`, else a buffer

    def __init__(self, n_frequencies: int = 24, sigma_init: float = 0.1, learn_frequencies: bool = True) -> None:
        super().__init__()
        if n_frequencies < 1:
            raise ValueError(f"Required n_frequencies >= 1, got {n_frequencies}!")

        self.n_frequencies = n_frequencies

        init = torch.randn(n_frequencies) * sigma_init
        if learn_frequencies:
            self.frequencies = nn.Parameter(init)
        else:
            self.register_buffer("frequencies", init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phase = 2.0 * torch.pi * x.unsqueeze(-1) * self.frequencies  # (..., N)
        return torch.cat([torch.sin(phase), torch.cos(phase)], dim=-1)  # (..., 2N)


class LearnablePeriodicEncodingLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        n_frequencies: int = 24,
        sigma_init: float = 0.1,
        learn_frequencies: bool = True,
        act: str | None = None,
    ) -> None:
        super().__init__()
        self.periodic = PeriodicEncodingLayer(n_frequencies, sigma_init, learn_frequencies)
        # +1 for the garbage bit appended per-token before projection
        self.projection = nn.Linear(2 * n_frequencies + 1, dim, bias=False)
        self.act = get_activation(act) if act is not None else None

    def forward(self, x: torch.Tensor, invalid: torch.Tensor | None = None) -> torch.Tensor:
        bad = ~torch.isfinite(x)
        if invalid is not None:
            bad = bad | invalid

        # finite sentinel so sin/cos produce finite numbers that we then zero out
        x_safe = torch.where(bad, torch.zeros_like(x), x)
        p = self.periodic(x_safe)  # (..., 2N)

        bad_f = bad.unsqueeze(-1).to(p.dtype)
        p = p * (1.0 - bad_f)
        z = torch.cat([p, bad_f], dim=-1)  # (..., 2N + 1)

        z = self.projection(z)
        if self.act is not None:
            z = self.act(z)

        return z


def build_periodic_encoder(
    transform: str,
    periodic_spec: PeriodicSpec | None,
    dim: int,
    field_name: str,
) -> nn.Module:
    cfg: PeriodicSpec = periodic_spec if periodic_spec is not None else PeriodicSpec()

    if transform == "learnable_periodic":
        return LearnablePeriodicEncodingLayer(
            dim=dim,
            n_frequencies=cfg.n_frequencies,
            sigma_init=cfg.sigma_init,
            learn_frequencies=cfg.learn_frequencies,
            act=cfg.act,
        )

    raise ValueError(f"Field '{field_name}': unsupported periodic transform '{transform}'.")
