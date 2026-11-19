import torch
from torch import nn

from seesawml.utils.varlen_ops import varlen_seq_index


class DropPath(nn.Module):
    """Stochastic depth: drop the entire residual branch per sample during training.

    Rescales kept samples by `1/(1 - drop_prob)` to keep expected magnitude constant.

    Reference: Huang et al., "Deep Networks with Stochastic Depth" (arxiv:1603.09382).
    """

    keep_prob: torch.Tensor

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob
        self.use_drop_path = drop_prob > 0.0
        self.register_buffer("keep_prob", torch.torch.tensor(1.0 - drop_prob), persistent=False)

    def extra_repr(self) -> str:
        return f"drop_prob={self.drop_prob:.4f}"

    def forward(self, x: torch.Tensor, cu_seqlens: torch.Tensor | None = None) -> torch.Tensor:
        """Drop the residual branch of a random subset of samples.

        Parameters
        ----------
        x : torch.Tensor
            Residual branch, dense `(B, ...)` or packed `(T_total, D)`.
        cu_seqlens : torch.Tensor | None
            Cumulative sequence lengths `(B + 1,)` of a packed `x`. Without it
            the first dimension of `x` is taken as the sample dimension.

        Returns
        -------
        torch.Tensor
            `x` with the dropped samples zeroed and the kept ones scaled by `1 / keep_prob`.
        """
        if not self.training or not self.use_drop_path:
            return x

        if cu_seqlens is None:
            shape = (x.shape[0],) + (1,) * (x.ndim - 1)
            mask = torch.bernoulli(self.keep_prob.view(1).expand(shape))
        else:
            # packed tokens: one draw per sample, shared by all of its tokens
            n_samples = cu_seqlens.shape[0] - 1
            seq_id, _ = varlen_seq_index(cu_seqlens, x.shape[0])
            mask = torch.bernoulli(self.keep_prob.view(1).expand(n_samples, 1))[seq_id]  # (T_total, 1)

        return x * mask / self.keep_prob


class LayerScale(nn.Module):
    """Per-channel learned gamma multiplied onto a residual branch.

    Each residual branch gets its own `gamma` vector of shape `(dim,)`
    initialised near zero (default 1e-4). Deep transformers train stably
    without careful learning-rate warmup because every branch starts
    out as an approximate no-op.

    Intended use: wrap the branch before DropPath (LayerScale always
    runs - DropPath may zero the whole branch at training time).

    Reference: Touvron et al., "Going deeper with Image Transformers" (CaiT, arxiv:2103.17239).
    """

    def __init__(self, dim: int, init_value: float = 1e-4) -> None:
        super().__init__()
        self.gamma = nn.Parameter(init_value * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma
