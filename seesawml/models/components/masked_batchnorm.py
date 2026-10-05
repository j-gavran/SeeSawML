import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.batchnorm import _BatchNorm


def masked_batch_norm(
    input: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    running_mean: torch.Tensor | None,
    running_var: torch.Tensor | None,
    training: bool,
    momentum: float | torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Applies Masked Batch Normalization for each channel in each data sample in a batch.

    Source: https://gist.github.com/ilya16/c622461000480e66ae906dd9dbe8ea26

    """
    if not training and (running_mean is None or running_var is None):
        raise ValueError("Expected running_mean and running_var to be not None when training=False")

    num_dims = len(input.shape[2:])
    _dims = (0,) + tuple(range(-num_dims, 0))
    _slice = (None, ...) + (None,) * num_dims

    # Replace masked (padded) positions with zeros so they don't contribute to
    # statistics or produce extreme values during normalization
    mask_bool = mask > 0.5
    input = torch.where(mask_bool, input, torch.zeros_like(input))

    if training:
        num_elements = mask.sum(_dims)
        # A channel without an entry in this batch has no statistics, its running statistics stay.
        has_elements = num_elements > 0
        num_elements = num_elements.clamp(min=1)
        mean = input.sum(_dims) / num_elements  # (C,)
        centered = torch.where(mask_bool, input - mean[_slice], torch.zeros_like(input))
        var = centered.pow(2).sum(_dims) / num_elements  # (C,)

        if running_mean is not None:
            updated_mean = running_mean * (1 - momentum) + momentum * mean.detach()
            running_mean.copy_(torch.where(has_elements, updated_mean, running_mean))

        if running_var is not None:
            updated_var = running_var * (1 - momentum) + momentum * var.detach()
            running_var.copy_(torch.where(has_elements, updated_var, running_var))
    else:
        if running_mean is None or running_var is None:
            raise RuntimeError("Expected running_mean and running_var to be not None when training=False")

        mean, var = running_mean, running_var
        centered = torch.where(mask_bool, input - mean[_slice], torch.zeros_like(input))

    # Normalize only valid (unmasked) positions. torch.where avoids large
    # intermediate values on masked positions that cause NaN gradients
    inv_std = 1.0 / torch.sqrt(var[_slice] + eps)
    out = centered * inv_std  # (N, C, ...)

    if weight is not None and bias is not None:
        out = out * weight[_slice] + bias[_slice]
        out = torch.where(mask_bool, out, torch.zeros_like(out))

    return out


class _MaskedBatchNorm(_BatchNorm):
    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float | None = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
        train_with_running_stats: bool = False,
    ) -> None:
        super(_MaskedBatchNorm, self).__init__(num_features, eps, momentum, affine, track_running_stats)
        self.train_with_running_stats = bool(train_with_running_stats)

    def forward(self, input: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        self._check_input_dim(input)
        if mask is not None:
            self._check_input_dim(mask)

        exponential_average_factor: float | torch.Tensor
        if self.momentum is None:
            exponential_average_factor = 0.0
        else:
            exponential_average_factor = self.momentum

        if self.training and self.track_running_stats:
            if self.num_batches_tracked is not None:  # type: ignore
                # In place, like `nn.BatchNorm`: DDP broadcasts the buffer tensors it cached at
                # construction, a rebound attribute would leave that copy behind
                self.num_batches_tracked.add_(1)  # type: ignore
                if self.momentum is None:  # use cumulative moving average, a tensor so that it does not sync the GPU
                    exponential_average_factor = 1.0 / self.num_batches_tracked  # type: ignore
                else:  # use exponential moving average
                    exponential_average_factor = self.momentum

        # Decide whether the mini-batch stats should be used for normalization rather than the buffers.
        # Mini-batch stats are used in training mode, and in eval mode when buffers are None.
        if self.training:
            bn_training = True
        else:
            bn_training = (self.running_mean is None) and (self.running_var is None)

        # The batch only moves the running statistics, then they normalise it as in eval, so training and
        # evaluation apply the same transform whatever the batch holds. Without a mask every entry counts: one
        # update path keeps one variance convention (biased) and the momentum on the device.
        if self.training and self.track_running_stats and self.train_with_running_stats:
            update_mask = mask if mask is not None else torch.ones_like(input[:, :1])
            with torch.no_grad():
                masked_batch_norm(
                    input,
                    update_mask,
                    None,
                    None,
                    self.running_mean,
                    self.running_var,
                    True,
                    exponential_average_factor,
                    self.eps,
                )

            bn_training = False

        # Buffers are only updated if they are to be tracked and we are in training mode. Thus they only need to be
        # passed when the update should occur (i.e. in training mode when they are tracked), or when buffer stats are
        # used for normalization (i.e. in eval mode when buffers are not None).
        if mask is None:
            # The momentum moves the buffers only with the batch statistics, `float` of a tensor would sync the GPU.
            momentum = float(exponential_average_factor) if bn_training else 0.0
            return F.batch_norm(
                input,
                # If buffers are not to be tracked, ensure that they won't be updated
                self.running_mean if not self.training or self.track_running_stats else None,
                self.running_var if not self.training or self.track_running_stats else None,
                self.weight,
                self.bias,
                bn_training,
                momentum,
                self.eps,
            )
        else:
            return masked_batch_norm(
                input,
                mask,
                self.weight,
                self.bias,
                self.running_mean if not self.training or self.track_running_stats else None,
                self.running_var if not self.training or self.track_running_stats else None,
                bn_training,
                exponential_average_factor,
                self.eps,
            )


class MaskedBatchNorm1d(nn.BatchNorm1d, _MaskedBatchNorm):
    """Applies Batch Normalization over a masked 3D input
    (a mini-batch of 1D inputs with additional channel dimension)..

    With `train_with_running_stats`, training also normalises with the running statistics, after the
    batch moved them. Use it with `momentum=None` (a cumulative average) for a fixed standardisation
    learned from the data.

    Shape:
        - Input: :math:`(N, C, L)`
        - Mask: :math:`(N, 1, L)`
        - Output: :math:`(N, C, L)` (same shape as input)
    """

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float | None = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
        train_with_running_stats: bool = False,
    ) -> None:
        super(MaskedBatchNorm1d, self).__init__(
            num_features,
            eps,
            momentum,
            affine,
            track_running_stats,
            train_with_running_stats=train_with_running_stats,
        )


class MaskedBatchNorm2d(nn.BatchNorm2d, _MaskedBatchNorm):
    """Applies Batch Normalization over a masked 4D input
    (a mini-batch of 2D inputs with additional channel dimension)..

    Shape:
        - Input: :math:`(N, C, H, W)`
        - Mask: :math:`(N, 1, H, W)`
        - Output: :math:`(N, C, H, W)` (same shape as input)
    """

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
    ) -> None:
        super(MaskedBatchNorm2d, self).__init__(num_features, eps, momentum, affine, track_running_stats)


class MaskedBatchNorm3d(nn.BatchNorm3d, _MaskedBatchNorm):
    """Applies Batch Normalization over a masked 5D input
    (a mini-batch of 3D inputs with additional channel dimension).

    Shape:
        - Input: :math:`(N, C, D, H, W)`
        - Mask: :math:`(N, 1, D, H, W)`
        - Output: :math:`(N, C, D, H, W)` (same shape as input)
    """

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
    ) -> None:
        super(MaskedBatchNorm3d, self).__init__(num_features, eps, momentum, affine, track_running_stats)
