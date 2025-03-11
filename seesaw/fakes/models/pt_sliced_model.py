import os

import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig

from seesaw.fakes.models.dre_classifiers import RatioClassifier
from seesaw.fakes.scalers import NumericalFeatureScaler
from seesaw.fakes.utils import get_column_selection, get_hydra_config


class PtSlicedModelLoader:
    def __init__(
        self, checkpoint_path: str, pt_slice: tuple[float, float], pt_idx: int, column_names: list[str]
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.pt_slice = pt_slice
        self.pt_idx = pt_idx
        self.column_names = column_names

    def load_model(self, map_location: str = "cpu") -> nn.Module:
        lightning_module = RatioClassifier.load_from_checkpoint(
            self.checkpoint_path,
            map_location=map_location,
            strict=True,
        )
        return lightning_module.model.eval()

    def __repr__(self) -> str:
        basename = os.path.basename(self.checkpoint_path)
        model_name = ".".join(basename.split(".")[:-1])
        return f"PtSlicedModel({model_name}, pt_slice={self.pt_slice} @ {self.column_names})"

    def __str__(self) -> str:
        return self.__repr__()


def get_pt_idx(column_names: list[str]) -> int:
    pt_idx, pt_idx_count = None, 0
    for i, c in enumerate(column_names):
        if "pt" in c:
            pt_idx = i
            pt_idx_count += 1

    if pt_idx_count > 1:
        raise ValueError("Multiple pt columns found in dataset")

    if pt_idx is None:
        raise ValueError("pt column not found in dataset")

    return pt_idx


def get_numer_scaler(config: DictConfig, numer_column_names: list[str]) -> NumericalFeatureScaler | None:
    scaler_type = config.dataset_config.feature_scaling.scaler_config.scaler_type
    scaler_path = config.dataset_config.feature_scaling.scaler_config.save_path

    numer_scaler = NumericalFeatureScaler(scaler_type, save_path=scaler_path).load(numer_column_names)

    if numer_scaler is None:
        return None

    return numer_scaler


def scale_pt_slice(
    numer_scaler: NumericalFeatureScaler, pt_slice: tuple[float, float], pt_idx: int, numer_column_idx: np.ndarray
) -> tuple[float, float]:

    X = np.ones((2, len(numer_column_idx)), dtype=np.float32)
    X[0, pt_idx], X[1, pt_idx] = pt_slice[0], pt_slice[1]

    X_scaled = numer_scaler.transform(X)

    pt_slice_scaled = (float(X_scaled[0, pt_idx]), float(X_scaled[1, pt_idx]))

    return pt_slice_scaled


def collect_pt_sliced_models(config: DictConfig | None = None) -> list[PtSlicedModelLoader]:
    if config is None:
        config = get_hydra_config("config/ml_config", overrides=["model_config=ratio"])

    pt_sliced_model_config = config.model_config.get("pt_sliced_model", None)

    if pt_sliced_model_config is None:
        raise ValueError("pt_sliced_model config not found in model_config")

    dataset_config = config.dataset_config
    _, column_names, _, _, numer_column_idx = get_column_selection(
        dataset_config.files if type(dataset_config.files) is str else dataset_config.files[0],
        dataset_config.column_names,
        dataset_config.get("categ_columns", None),
        offset_for_scaler=True,
    )

    numer_column_names = np.array(column_names)[numer_column_idx].tolist()

    pt_idx = get_pt_idx(column_names)
    pt_numer_idx = get_pt_idx(numer_column_names)

    numer_scaler = get_numer_scaler(config, numer_column_names)

    checkpoints, pt_slices = pt_sliced_model_config.checkpoints, pt_sliced_model_config.pt_slices

    pt_models = []
    for checkpoint, pt_slice in zip(checkpoints, pt_slices):
        pt_slice_split = pt_slice.split(":")
        pt_slice_float = (float(pt_slice_split[0]), float(pt_slice_split[1]))

        if numer_scaler is not None:
            pt_slice_scaled = scale_pt_slice(numer_scaler, pt_slice_float, pt_numer_idx, numer_column_idx)
        else:
            pt_slice_scaled = pt_slice_float

        pt_model = PtSlicedModelLoader(checkpoint, pt_slice_scaled, pt_idx, column_names)
        pt_models.append(pt_model)

    return pt_models


class PtSlicedModel(nn.Module):
    def __init__(self, pt_models: list[PtSlicedModelLoader]) -> None:
        super().__init__()

        self.pt_models = nn.ModuleList()
        self.low_pt, self.high_pt = nn.ParameterList(), nn.ParameterList()

        for pt_model in pt_models:
            self.pt_models.append(pt_model.load_model())

            pt_slice = pt_model.pt_slice

            low_pt = nn.parameter.Parameter(torch.tensor(pt_slice[0], dtype=torch.float32), requires_grad=False)
            high_pt = nn.parameter.Parameter(torch.tensor(pt_slice[1], dtype=torch.float32), requires_grad=False)

            self.low_pt.append(low_pt)
            self.high_pt.append(high_pt)

        self.pt_idx = nn.Parameter(torch.tensor(pt_models[0].pt_idx, dtype=torch.int64), requires_grad=False)
        self.column_names = pt_models[0].column_names

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        X_pt = X[:, self.pt_idx]

        pt_splits = len(self.pt_models)

        pt_idx_masks = []
        for i, (low, high) in enumerate(zip(self.low_pt, self.high_pt)):
            if i == pt_splits - 1:
                pt_idx_masks.append((X_pt >= low) & (X_pt <= high))
            else:
                pt_idx_masks.append((X_pt >= low) & (X_pt < high))

        pt_model_results, selected_indices = [], []

        for pt_idx_mask, pt_model in zip(pt_idx_masks, self.pt_models):
            pt_idx_slice = torch.nonzero(pt_idx_mask, as_tuple=True)[0]
            selected_indices.append(pt_idx_slice)

            pt_model_result = pt_model(X[pt_idx_slice])
            pt_model_results.append(pt_model_result)

        stack_pt_model_results = torch.cat(pt_model_results, dim=0)
        stack_idx_slices = torch.cat(selected_indices, dim=0)

        return stack_pt_model_results[torch.argsort(stack_idx_slices)]


def load_pt_sliced_model(config: DictConfig | None = None) -> PtSlicedModel:
    pt_models = collect_pt_sliced_models(config)
    return PtSlicedModel(pt_models)


def get_dummy_sliced_model_input(pt_sliced_model: PtSlicedModel) -> torch.Tensor:
    column_names = pt_sliced_model.column_names
    low_pts, high_pts = pt_sliced_model.low_pt, pt_sliced_model.high_pt
    pt_idx = pt_sliced_model.pt_idx

    dummy_input = torch.ones(size=(len(low_pts) + len(high_pts), len(column_names)), dtype=torch.float32)

    i = 0
    for low_pt in low_pts:
        dummy_input[i, pt_idx] = low_pt.item()
        i += 1

    for high_pt in high_pts:
        dummy_input[i, pt_idx] = high_pt.item()
        i += 1

    return dummy_input
