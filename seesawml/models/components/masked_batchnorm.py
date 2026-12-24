import torch
from torch import nn


class MaskedBatchNorm1d(nn.Module):
    """Standardise each channel of `(T, C)` rows over the entries that a mask keeps.

    The running statistics are the cumulative average over the training batches. A training batch first moves them
    and is then normalised with them, not with its own, so training and evaluation apply the same transform.

    It is no `nn.BatchNorm1d`, which `sync_batchnorm` would replace by a layer that takes no mask. Under DDP, every
    step starts from the statistics of the first rank.
    """

    running_mean: torch.Tensor
    running_var: torch.Tensor
    num_batches_tracked: torch.Tensor

    def __init__(self, num_features: int) -> None:
        super().__init__()
        self.eps = 1e-5
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        self.register_buffer("num_batches_tracked", torch.tensor(0))

    def forward(self, x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        """Normalise `x` `(T, C)`. `keep` is a bool mask that broadcasts to it, a dropped entry gives 0."""
        x = x.masked_fill(~keep, 0.0)
        if self.training:
            self._update_statistics(x, keep)

        out = (x - self.running_mean) * (1.0 / torch.sqrt(self.running_var + self.eps))
        return (out * self.weight + self.bias).masked_fill(~keep, 0.0)

    @torch.no_grad()
    def _update_statistics(self, x: torch.Tensor, keep: torch.Tensor) -> None:
        """Move the running statistics by the batch. A channel without an entry in it keeps its own."""
        n = keep.sum(dim=0)  # (C,)
        count = n.clamp(min=1)
        mean = x.sum(dim=0) / count  # (C,)
        var = (x - mean).masked_fill(~keep, 0.0).square().sum(dim=0) / count  # (C,)

        # in place, as DDP broadcasts the buffers that it cached at construction
        self.num_batches_tracked.add_(1)
        momentum = 1.0 / self.num_batches_tracked  # a tensor, so that it does not sync the GPU
        for running, batch in ((self.running_mean, mean), (self.running_var, var)):
            moved = running * (1 - momentum) + momentum * batch
            running.copy_(torch.where(n > 0, moved, running))
