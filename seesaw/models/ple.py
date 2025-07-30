import torch
import torch.nn as nn


class PiecewiseEncodingLayer(nn.Module):
    def __init__(self, bins: int, learn_bins: bool = True, num_features: int | None = None) -> None:
        """Learnable piecewise linear encoding layer.

        Source: https://github.com/OpenTabular/DeepTabular/blob/master/mambular/arch_utils/learnable_ple.py
        Reference: https://arxiv.org/abs/2203.05556

        Parameters
        ----------
        bins : int
            Number of bins for the periodic encoding.
        learn_bins : bool, optional
            If True, the bin boundaries are learnable parameters, by default True.
        num_features : int | None, optional
            Number of features to apply the piecewise encoding to. If None, the encoding is applied
            to all features. If specified, the encoding is applied per feature, by default None.

        Note
        ----
        Use as a preprocessing step to convert continuous features into a new representation.

        """
        super().__init__()
        self.bins = bins
        self.learn_bins = learn_bins
        self.num_features = num_features

        self.bin_boundaries: torch.Tensor

        if num_features is None:
            if self.learn_bins:
                init_bins = torch.linspace(0, 1, bins + 1)
                self.bin_boundaries_param = nn.Parameter(init_bins)
            else:
                fixed_bins = torch.linspace(-1, 1, bins + 1)
                self.register_buffer("bin_boundaries", fixed_bins)
        else:
            if self.learn_bins:
                init_bins = torch.linspace(0, 1, bins + 1).unsqueeze(0).repeat(num_features, 1)
                self.bin_boundaries_param = nn.Parameter(init_bins)
            else:
                fixed_bins = torch.linspace(-1, 1, bins + 1).unsqueeze(0).repeat(num_features, 1)
                self.register_buffer("bin_boundaries", fixed_bins)

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.learn_bins:
            sorted_bins = torch.sort(self.bin_boundaries_param)[0]
        else:
            sorted_bins = self.bin_boundaries

        batch_size, num_features = x.shape
        z = torch.zeros(batch_size, num_features, self.bins, dtype=x.dtype, device=x.device)

        for t in range(1, self.bins + 1):
            b_t_1 = sorted_bins[t - 1]
            b_t = sorted_bins[t]
            mask1 = x < b_t_1
            mask2 = x >= b_t
            mask3 = (x >= b_t_1) & (x < b_t)

            z[..., t - 1][mask1] = 0
            z[..., t - 1][mask2] = 1
            z[..., t - 1][mask3] = (x[mask3] - b_t_1) / (b_t - b_t_1 + 1e-6)

        return z

    def _forward_per_feature(self, x: torch.Tensor) -> torch.Tensor:
        if self.learn_bins:
            sorted_bins = torch.sort(self.bin_boundaries_param, dim=1)[0]
        else:
            sorted_bins = self.bin_boundaries

        batch_size, num_features = x.shape
        z = torch.zeros(batch_size, num_features, self.bins, dtype=x.dtype, device=x.device)

        for t in range(1, self.bins + 1):
            b_t_1 = sorted_bins[:, t - 1].unsqueeze(0).expand(batch_size, -1)  # (batch_size, num_features)
            b_t = sorted_bins[:, t].unsqueeze(0).expand(batch_size, -1)

            mask1 = x < b_t_1
            mask2 = x >= b_t
            mask3 = (x >= b_t_1) & (x < b_t)

            z_t = torch.zeros_like(x)
            z_t[mask1] = 0
            z_t[mask2] = 1
            z_t[mask3] = (x[mask3] - b_t_1[mask3]) / (b_t[mask3] - b_t_1[mask3] + 1e-6)

            z[..., t - 1] = z_t

        return z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_features is None:
            return self._forward(x)
        else:
            return self._forward_per_feature(x)
