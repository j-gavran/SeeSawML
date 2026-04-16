from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from seesawml.models.focal_calibration import focal_posterior_correction


class TemperatureScaling(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1), requires_grad=True)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature


class VectorScaling(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.ones(num_classes), requires_grad=True)
        self.b = nn.Parameter(torch.zeros(num_classes), requires_grad=True)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits * self.w + self.b


class MatrixScaling(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.W = nn.Parameter(torch.eye(num_classes), requires_grad=True)
        self.b = nn.Parameter(torch.zeros(num_classes), requires_grad=True)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits @ self.W.T + self.b


class EventsTemperatureWrapperModel(nn.Module):
    def __init__(self, model: nn.Module, temperature: torch.Tensor) -> None:
        super().__init__()
        self.model = model
        self.temperature = nn.Parameter(temperature, requires_grad=False)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        logits = self.model(X)
        return logits / self.temperature


class EventsVectorScalingWrapperModel(nn.Module):
    def __init__(self, model: nn.Module, w: torch.Tensor, b: torch.Tensor) -> None:
        super().__init__()
        self.model = model
        self.w = nn.Parameter(w, requires_grad=False)
        self.b = nn.Parameter(b, requires_grad=False)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        logits = self.model(X)
        return logits * self.w + self.b


class EventsMatrixScalingWrapperModel(nn.Module):
    def __init__(self, model: nn.Module, W: torch.Tensor, b: torch.Tensor) -> None:
        super().__init__()
        self.model = model
        self.W = nn.Parameter(W, requires_grad=False)
        self.b = nn.Parameter(b, requires_grad=False)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        logits = self.model(X)
        return logits @ self.W.T + self.b


class FullTemperatureWrapperModel(nn.Module):
    def __init__(self, model: nn.Module, temperature: torch.Tensor) -> None:
        super().__init__()
        self.model = model
        self.temperature = nn.Parameter(temperature, requires_grad=False)

    def forward(self, X_events: torch.Tensor, Xs: list[torch.Tensor], **kwargs: Any) -> torch.Tensor:
        logits = self.model(X_events, Xs, **kwargs)
        return logits / self.temperature


class FullVectorScalingWrapperModel(nn.Module):
    def __init__(self, model: nn.Module, w: torch.Tensor, b: torch.Tensor) -> None:
        super().__init__()
        self.model = model
        self.w = nn.Parameter(w, requires_grad=False)
        self.b = nn.Parameter(b, requires_grad=False)

    def forward(self, X_events: torch.Tensor, Xs: list[torch.Tensor], **kwargs: Any) -> torch.Tensor:
        logits = self.model(X_events, Xs, **kwargs)
        return logits * self.w + self.b


class FullMatrixScalingWrapperModel(nn.Module):
    def __init__(self, model: nn.Module, W: torch.Tensor, b: torch.Tensor) -> None:
        super().__init__()
        self.model = model
        self.W = nn.Parameter(W, requires_grad=False)
        self.b = nn.Parameter(b, requires_grad=False)

    def forward(self, X_events: torch.Tensor, Xs: list[torch.Tensor], **kwargs: Any) -> torch.Tensor:
        logits = self.model(X_events, Xs, **kwargs)
        return logits @ self.W.T + self.b


def _extract_gamma(gamma: float | torch.Tensor) -> float:
    """Extract a Python float from a gamma value that may arrive as a scalar tensor.

    ``load_model_from_config`` routes wrapper-specific state_dict entries back to
    the wrapper constructor as kwargs, so gamma reaches ``__init__`` as a tensor
    when reloaded from a checkpoint and as a plain float on first construction.
    """
    if isinstance(gamma, torch.Tensor):
        return float(gamma.detach().cpu().item())
    return float(gamma)


class EventsFocalWrapperModel(nn.Module):
    """Wrapper applying Psi^gamma focal correction (events-only model).

    ``gamma`` is stored as a non-trainable ``nn.Parameter`` so that it survives
    checkpoint round-trips via ``load_model_from_config`` — the loader diffs
    the saved state_dict against the fresh base model and forwards any extra
    keys (``gamma`` here) as wrapper kwargs. Storing as a plain Python float
    would drop the value on reload.
    """

    def __init__(self, model: nn.Module, gamma: float | torch.Tensor) -> None:
        super().__init__()
        self.model = model
        self.gamma = nn.Parameter(torch.tensor(_extract_gamma(gamma), dtype=torch.float32), requires_grad=False)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        logits = self.model(X)
        probs = F.softmax(logits, dim=-1)
        # ``focal_posterior_correction`` takes a Python float; ``.item()`` on a
        # scalar Parameter is evaluated at trace time during ONNX export, so the
        # exported graph sees ``gamma`` as a compile-time constant. This matches
        # the training-time semantics (gamma is fixed once training chose it).
        return focal_posterior_correction(probs, float(self.gamma.item())).log()


class EventsFocalTemperatureWrapperModel(nn.Module):
    """Wrapper applying temperature scaling then Psi^gamma focal correction (events-only)."""

    def __init__(
        self,
        model: nn.Module,
        temperature: torch.Tensor,
        gamma: float | torch.Tensor,
    ) -> None:
        super().__init__()
        self.model = model
        self.temperature = nn.Parameter(temperature, requires_grad=False)
        self.gamma = nn.Parameter(torch.tensor(_extract_gamma(gamma), dtype=torch.float32), requires_grad=False)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        logits = self.model(X) / self.temperature
        probs = F.softmax(logits, dim=-1)
        return focal_posterior_correction(probs, float(self.gamma.item())).log()


class FullFocalWrapperModel(nn.Module):
    """Wrapper applying Psi^gamma focal correction (full jagged model).

    See :class:`EventsFocalWrapperModel` for the rationale behind storing
    ``gamma`` as a non-trainable Parameter.
    """

    def __init__(self, model: nn.Module, gamma: float | torch.Tensor) -> None:
        super().__init__()
        self.model = model
        self.gamma = nn.Parameter(torch.tensor(_extract_gamma(gamma), dtype=torch.float32), requires_grad=False)

    def forward(self, X_events: torch.Tensor, Xs: list[torch.Tensor], **kwargs: Any) -> torch.Tensor:
        logits = self.model(X_events, Xs, **kwargs)
        probs = F.softmax(logits, dim=-1)
        return focal_posterior_correction(probs, float(self.gamma.item())).log()


class FullFocalTemperatureWrapperModel(nn.Module):
    """Wrapper applying temperature scaling then Psi^gamma focal correction (full jagged)."""

    def __init__(
        self,
        model: nn.Module,
        temperature: torch.Tensor,
        gamma: float | torch.Tensor,
    ) -> None:
        super().__init__()
        self.model = model
        self.temperature = nn.Parameter(temperature, requires_grad=False)
        self.gamma = nn.Parameter(torch.tensor(_extract_gamma(gamma), dtype=torch.float32), requires_grad=False)

    def forward(self, X_events: torch.Tensor, Xs: list[torch.Tensor], **kwargs: Any) -> torch.Tensor:
        logits = self.model(X_events, Xs, **kwargs) / self.temperature
        probs = F.softmax(logits, dim=-1)
        return focal_posterior_correction(probs, float(self.gamma.item())).log()


def get_calibration_wrapper(method: str, events_only: bool) -> type[nn.Module]:
    if events_only:
        if method == "temperature":
            return EventsTemperatureWrapperModel
        if method == "vector":
            return EventsVectorScalingWrapperModel
        if method == "matrix":
            return EventsMatrixScalingWrapperModel
        if method == "focal":
            return EventsFocalWrapperModel
        if method == "focal_temperature":
            return EventsFocalTemperatureWrapperModel
        raise ValueError(f"Unknown calibration method '{method}'")
    if method == "temperature":
        return FullTemperatureWrapperModel
    if method == "vector":
        return FullVectorScalingWrapperModel
    if method == "matrix":
        return FullMatrixScalingWrapperModel
    if method == "focal":
        return FullFocalWrapperModel
    if method == "focal_temperature":
        return FullFocalTemperatureWrapperModel
    raise ValueError(f"Unknown calibration method '{method}'")


@torch.no_grad()
def expected_binary_calibration_error(
    probs: torch.Tensor,
    true_labels: torch.Tensor,
    weights: torch.Tensor | None = None,
    M: int = 15,
) -> torch.Tensor:
    """Compute the expected calibration error (ECE) for binary classification.

    Parameters
    ----------
    probs : torch.Tensor
        Predicted probabilities for the positive class.
    true_labels : torch.Tensor
        True binary labels (0 or 1).
    weights : torch.Tensor | None, optional
        Sample weights, by default None.
    M : int, optional
        Number of bins to use, by default 15.

    """
    N = probs.size(0)

    # normalize weights (or uniform)
    if weights is None:
        sample_weights = torch.ones(N, dtype=probs.dtype, device=probs.device) / N
    else:
        sample_weights = weights / weights.sum()

    # bin boundaries
    bin_boundaries = torch.linspace(0, 1, M + 1, device=probs.device)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    accuracies = true_labels.float()
    ece = torch.tensor(0.0, dtype=probs.dtype, device=probs.device)

    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (probs > bin_lower) & (probs <= bin_upper)

        w_bin = sample_weights[in_bin].sum()

        if w_bin > 0:
            acc_bin = (sample_weights[in_bin] * accuracies[in_bin]).sum() / w_bin
            conf_bin = (sample_weights[in_bin] * probs[in_bin]).sum() / w_bin

            ece = ece + torch.abs(conf_bin - acc_bin) * w_bin

    return ece


@torch.no_grad()
def expected_multiclass_calibration_error(
    probs: torch.Tensor,
    true_labels: torch.Tensor,
    weights: torch.Tensor | None = None,
    M: int = 15,
) -> torch.Tensor:
    """Compute the expected calibration error (ECE) for multiclass classification.

    Parameters
    ----------
    probs : torch.Tensor
        Predicted probabilities for each class.
    true_labels : torch.Tensor
        True class labels.
    weights : torch.Tensor | None, optional
        Sample weights, by default None.
    M : int, optional
        Number of bins to use, by default 15.

    """
    N = probs.size(0)

    # normalize weights (or create uniform weights)
    if weights is None:
        sample_weights = torch.ones(N, dtype=probs.dtype, device=probs.device) / N
    else:
        sample_weights = weights / weights.sum()

    # bin boundaries
    bin_boundaries = torch.linspace(0, 1, M + 1, device=probs.device)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    # confidences and correctness
    confidences, predicted_labels = probs.max(dim=1)
    accuracies = (predicted_labels == true_labels).float()

    ece = torch.tensor(0.0, dtype=probs.dtype, device=probs.device)

    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)

        w_bin = sample_weights[in_bin].sum()

        if w_bin > 0:
            acc_bin = (sample_weights[in_bin] * accuracies[in_bin]).sum() / w_bin
            conf_bin = (sample_weights[in_bin] * confidences[in_bin]).sum() / w_bin

            ece = ece + torch.abs(conf_bin - acc_bin) * w_bin

    return ece


CALIBRATION_METHODS = ("temperature", "vector", "matrix", "focal", "focal_temperature")

_FOCAL_METHODS = {"focal", "focal_temperature"}


class Calibrator:
    def __init__(
        self,
        method: str,
        optimizer: str = "lbfgs",
        lr: float = 0.1,
        max_iter: int = 200,
        is_binary: bool = False,
        gamma: float | None = None,
    ) -> None:
        """Temperature scaling calibrator class.

        Parameters
        ----------
        method : str
            Calibration method to use. Options are 'temperature', 'vector',
            'matrix', 'focal', or 'focal_temperature'.
        optimizer : str, optional
            Optimizer to use for calibration. Options are 'lbfgs', 'lbfgs_line_search', by default 'lbfgs'.
        lr : float, optional
            Learning rate for the optimizer, by default 0.1.
        max_iter : int, optional
            Maximum number of iterations for the optimizer, by default 200.
        is_binary : bool, optional
            Whether the classification task is binary or multiclass, by default False.
        gamma : float | None, optional
            Focal-loss focusing parameter. Required when ``method`` is
            ``focal`` or ``focal_temperature``; ignored otherwise.

        Note
        -----
        Binary classification only supports 'temperature' scaling.

        Focal calibration
        -----------------
        For ``method="focal"`` there is nothing to fit — the Psi^gamma map is a
        closed-form function of the (known) training gamma. :meth:`fit` records
        the gamma and computes ECE before/after for diagnostics; :meth:`params`
        returns ``{"gamma": tensor}``.

        For ``method="focal_temperature"`` a scalar temperature is fitted via
        LBFGS (as in ``temperature``), and :meth:`params` returns
        ``{"temperature": tensor, "gamma": tensor}``. The wrapper applies the
        temperature first, then Psi^gamma on the softmax of the rescaled logits.

        References
        ----------
        - On Calibration of Modern Neural Networks: https://arxiv.org/abs/1706.04599
        - Probmetrics: Classification metrics and post-hoc calibration: https://github.com/dholzmueller/probmetrics
        - Temperature Scaling: https://github.com/gpleiss/temperature_scaling
        - Torch Uncertainty: https://torch-uncertainty.github.io/api.html#scaling-methods
        - Focal posterior correction (Charoenphakdee et al.): https://arxiv.org/abs/2011.09172

        """
        if method not in CALIBRATION_METHODS:
            raise ValueError(f"Unknown calibration method '{method}'. Choose from {list(CALIBRATION_METHODS)}.")

        if optimizer not in ["lbfgs", "lbfgs_line_search"]:
            raise ValueError(f"Unknown optimizer '{optimizer}' for calibration.")

        if is_binary and method not in ("temperature", "focal", "focal_temperature"):
            raise ValueError(
                "Only 'temperature', 'focal', and 'focal_temperature' are supported for binary classification."
            )

        if method in _FOCAL_METHODS:
            if gamma is None:
                raise ValueError(f"Method '{method}' requires a non-null gamma.")
            if gamma < 0.0:
                raise ValueError(f"gamma must be >= 0, got {gamma}")

        self.method = method

        self.opt = optimizer
        self.lr = lr
        self.max_iter = max_iter

        self.is_binary = is_binary
        self.gamma = gamma  # only read when method is focal or focal_temperature

        self._is_fitted = False

    def _raise_fit_error(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("Calibrator has not been fitted yet. Call 'fit' method first!")

    def _fit_lbfgs(self, logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor | None = None) -> None:
        self.param: nn.Module

        num_classes = logits.shape[1]

        if self.method in ("temperature", "focal_temperature"):
            self.param = TemperatureScaling()
        elif self.method == "vector":
            self.param = VectorScaling(num_classes)
        elif self.method == "matrix":
            self.param = MatrixScaling(num_classes)
        else:
            raise ValueError(f"Unknown scaling method '{self.method}' for LBFGS fit.")

        self.param = self.param.to(logits.device)

        criterion: nn.Module
        if self.is_binary:
            criterion = nn.BCEWithLogitsLoss(reduction="none")
        else:
            criterion = nn.CrossEntropyLoss(reduction="none")

        optimizer = torch.optim.LBFGS(
            self.param.parameters(),
            lr=self.lr,
            max_iter=self.max_iter,
            line_search_fn="strong_wolfe" if self.opt == "lbfgs_line_search" else None,
        )

        if weights is None:
            weights = torch.ones_like(labels, dtype=torch.float32)

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            y_pred = self.param(logits)
            loss = torch.mean(criterion(y_pred, labels) * weights)
            loss.backward()
            return loss

        optimizer.step(closure)

        self._is_fitted = True
        self._calculate_ece(logits, labels, weights)

    def _calculate_ece(self, logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor | None = None) -> None:
        self._raise_fit_error()

        # For focal methods we compare pre-correction probabilities (what the
        # network emits) against post-correction probabilities (what the calibrated
        # wrapper will emit). For focal_temperature we also include the fitted
        # scalar temperature so ECE is measured on the actual deployed pipeline.
        if self.is_binary:
            probs_before = torch.sigmoid(logits.squeeze())

            if self.method == "focal":
                assert self.gamma is not None
                probs_after = focal_posterior_correction(probs_before, self.gamma)
            elif self.method == "focal_temperature":
                assert self.gamma is not None
                rescaled = self.param(logits).squeeze()
                probs_after = focal_posterior_correction(torch.sigmoid(rescaled), self.gamma)
            else:
                probs_after = torch.sigmoid(self.param(logits).squeeze())

            targets = labels.to(logits.dtype)

            ece_before = expected_binary_calibration_error(probs_before, targets, weights)
            ece_after = expected_binary_calibration_error(probs_after, targets, weights)
        else:
            probs_before = torch.softmax(logits, dim=-1)

            if self.method == "focal":
                assert self.gamma is not None
                probs_after = focal_posterior_correction(probs_before, self.gamma)
            elif self.method == "focal_temperature":
                assert self.gamma is not None
                probs_after = focal_posterior_correction(torch.softmax(self.param(logits), dim=-1), self.gamma)
            else:
                probs_after = torch.softmax(self.param(logits), dim=-1)

            targets = labels.to(torch.int64)

            ece_before = expected_multiclass_calibration_error(probs_before, targets, weights)
            ece_after = expected_multiclass_calibration_error(probs_after, targets, weights)

        self._ece_score = (ece_before.item(), ece_after.item())

    def fit(self, logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor | None = None) -> None:
        """Fit the calibrator.

        For ``method="focal"`` no optimisation is performed — gamma is a known
        training hyperparameter. We still compute ECE before/after to report
        the impact of the correction. For ``method="focal_temperature"`` a
        scalar temperature is fitted by LBFGS and composed with the Psi^gamma
        correction when evaluating ECE.
        """
        if self.method == "focal":
            # Closed-form correction — flag fitted and compute diagnostic ECE.
            self._is_fitted = True
            self._calculate_ece(logits, labels, weights)
            return

        self._fit_lbfgs(logits, labels, weights)

    def params(self) -> dict[str, torch.Tensor]:
        self._raise_fit_error()

        params: dict[str, torch.Tensor]

        if self.method == "focal":
            # No learned parameters; gamma carries the full calibration state.
            assert self.gamma is not None
            return {"gamma": torch.tensor(float(self.gamma), dtype=torch.float32)}

        params = {k: v.detach() for k, v in self.param.state_dict().items()}

        if self.method == "focal_temperature":
            assert self.gamma is not None
            params["gamma"] = torch.tensor(float(self.gamma), dtype=torch.float32)

        return params

    def ece_score(self) -> tuple[float, float]:
        self._raise_fit_error()

        return self._ece_score


def get_calibration_split(split_dct: dict[str, int], add_calib_train: bool = False) -> dict[str, list[int]]:
    if "calib" not in split_dct:
        raise ValueError("No 'calib' key found in split_dct for calibration split!")

    new_split_dct = {}
    start, stop = 0, 0
    for key, value in split_dct.items():
        stop += value
        new_split_dct[key] = np.arange(start, stop, 1).tolist()
        start += value

    if add_calib_train:
        calib_len = len(new_split_dct["calib"])
        calib_start = new_split_dct["calib"][0]
        new_split_dct["train"] = np.arange(calib_start, calib_start + calib_len, 1).tolist()
        new_split_dct.pop("calib")

    return new_split_dct
