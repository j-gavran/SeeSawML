"""A random pair bias for the tests of the attention, and the full table that it stands for."""

import torch
from seesawml.models.attention.attend import PairBias


def random_pair_bias(
    lens: list[int],
    heads: int,
    n_free: int = 0,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> PairBias:
    """Return the bias of events with `lens` tokens. In each event `n_free` tokens have no object, the others have one
    in random order."""
    generator = torch.Generator().manual_seed(0)
    slots: list[torch.Tensor] = []
    n_pairs: list[int] = []
    for length in lens:
        n_objects = max(length - n_free, 0)
        slots.append((torch.randperm(length, generator=generator) - length + n_objects).clamp(min=-1))
        n_pairs.append(n_objects * (n_objects + 1) // 2)

    rows = torch.randn(sum(n_pairs), heads, generator=generator)
    counts = torch.tensor(n_pairs)
    return PairBias(
        rows=rows.to(device, dtype).requires_grad_(True),
        starts=(counts.cumsum(0) - counts).to(device),
        slots=torch.cat(slots).to(device),
    )


def full_table(bias: PairBias, lens: list[int]) -> torch.Tensor:
    """Return the `(B, H, L, L)` bias of events with `lens` tokens, one entry after the other."""
    row = torch.zeros(len(lens), max(lens), max(lens), dtype=torch.long)  # row 0 for the pairs without a bias
    slots, starts = bias.slots.tolist(), bias.starts.tolist()
    first = 0
    for event, length in enumerate(lens):
        own = slots[first : first + length]
        for x, i in enumerate(own):
            for y, j in enumerate(own):
                if i >= 0 and j >= 0:
                    row[event, x, y] = 1 + starts[event] + max(i, j) * (max(i, j) + 1) // 2 + min(i, j)
        first += length

    rows = torch.cat([bias.rows.new_zeros(1, bias.rows.shape[1]), bias.rows])
    return rows[row.to(rows.device)].permute(0, 3, 1, 2)
