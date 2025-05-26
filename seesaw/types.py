from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch
from omegaconf import DictConfig

from seesaw.dataset_utils.dataset_scaling import FeatureScalingClosure
from seesaw.dataset_utils.imbalanced_sampler import ImbalancedSampler
from seesaw.dataset_utils.scalers import CategoricalFeatureScaler, NumericalFeatureScaler

ColumnSelectionType = tuple[
    list[str],
    list[str],
    np.ndarray,
    np.ndarray,
    np.ndarray,
]

IteratorReturnType = tuple[
    tuple[
        torch.Tensor,  # feature matrix X
        torch.Tensor,  # labels y
        torch.Tensor,  # weights w
        torch.Tensor,  # auxiliary labels y_aux
    ],
    dict[str, Any],  # reports dictionary
]

MemoryBatchSamplerType = list[
    tuple[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        dict[str, Any],
    ]
]

WeightedBatchType = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    dict[str, Any],
]

DatasetFuncType = Callable[
    [
        np.ndarray,  # first dataset
        np.ndarray,  # second dataset
        int,  # first dataset label
        int,  # second dataset label
        int,  # type column index
        int,  # weights column index
        np.ndarray,  # rescale column values
        bool,  # shuffle flag
        ImbalancedSampler | None,  # imbalanced sampler
    ],
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
]

LossReturnType = tuple[
    torch.Tensor,
    torch.Tensor | None,
]

ScalingFunctionType = Callable[
    [
        DictConfig,
        DictConfig,
        NumericalFeatureScaler | None,
        CategoricalFeatureScaler | None,
        FeatureScalingClosure | None,
    ],
    None,
]
