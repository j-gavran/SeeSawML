import logging
import math
from typing import Any

import numpy as np
import torch
from f9columnar.ml.nn_scalers import NNDatasetScaler
from torch import nn

from seesawml.models.activations import get_activation
from seesawml.models.flat_preprocessor import FlatPreprocessor


class StackedLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, channels: int, expand_first: bool = False) -> None:
        """Efficient implementation of linear layers for ensembles of networks.

        Parameters
        ----------
        in_features : int
            Number of input features.
        out_features : int
            Number of output features.
        channels : int
            Number of linear layers (channels) to stack.
        expand_first : bool, optional
            Whether to expand the input tensor along the first dimension, by default False.

        References
        ----------
        [1] - https://github.com/luigifvr/ljubljana_ml4physics_25/blob/main/src/stackedlinear.py

        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.channels = channels
        self.expand_first = expand_first

        self.weight = nn.Parameter(torch.empty((channels, out_features, in_features)))
        self.bias = nn.Parameter(torch.empty((channels, out_features)))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        for i in range(self.channels):
            torch.nn.init.kaiming_uniform_(self.weight[i], a=math.sqrt(5))

            fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(self.weight[i])
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            torch.nn.init.uniform_(self.bias[i], -bound, bound)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, channels={self.channels}"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.expand_first:
            x = x.unsqueeze(0).expand(self.channels, -1, -1)

        ensemble = torch.baddbmm(self.bias[:, None, :], x, self.weight.transpose(1, 2))

        return ensemble  # (channels, batch, out)


class StackedLayerNorm(nn.Module):
    def __init__(self, normalized_shape: int, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        """LayerNorm with per-channel (per-head) learnable affine parameters.

        Input shape: (channels, batch, features)

        parameters
        ----------
        normalized_shape : int
            The number of features in the input tensor (last dimension).
        channels : int
            The number of channels (ensemble members) to stack.
        eps : float, optional
            A value added to the denominator for numerical stability, by default 1e-5.

        """
        self.normalized_shape = normalized_shape
        self.channels = channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels, 1, normalized_shape))
        self.bias = nn.Parameter(torch.zeros(channels, 1, normalized_shape))

    def extra_repr(self) -> str:
        return f"normalized_shape={self.normalized_shape}, channels={self.channels}, eps={self.eps}"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight + self.bias


class StackedLinearBlock(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        channels: int,
        act: str | None,
        dropout: float = 0.0,
        use_layernorm: bool = False,
        residual: bool = False,
    ) -> None:
        super().__init__()
        self.linear = StackedLinear(in_features, out_features, channels)
        self.act = get_activation(act)

        self.use_dropout = dropout > 0.0
        if self.use_dropout:
            self.dropout = nn.Dropout(dropout)

        self.use_layernorm = use_layernorm

        if self.use_layernorm:
            self.norm = StackedLayerNorm(in_features, channels)

        self.residual = residual and (in_features == out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.residual:
            identity = x

        if self.use_layernorm:
            x = self.norm(x)

        x = self.linear(x)
        x = self.act(x)

        if self.use_dropout:
            x = self.dropout(x)

        if self.residual:
            x = x + identity

        return x


class StackedEnsembleNet(nn.Module):
    def __init__(
        self,
        input_dim: int,
        channels: int,
        act: str | None = None,
        act_out: str | None = None,
        hidden_dims: list[int] | None = None,
        output_dim: int = 1,
        dropout: float = 0.0,
        use_layernorm: bool = False,
        residual: bool = False,
        expand_first: bool = True,
        use_log_var: bool = True,
    ) -> None:
        """A neural network for regression with a Gaussian likelihood.

        Parameters
        ----------
        input_dim : int
            Number of input features.
        channels : int
            Number of ensemble members (channels).
        act : str | None, optional
            Activation function to use, by default None (no activation).
        act_out : str | None, optional
            Activation function for the output layer, by default None (Identity).
        hidden_dims : list[int] | None, optional
            List of hidden layer dimensions, by default None (no hidden layers).
        output_dim : int, optional
            Number of output features, by default 1.
        dropout : float, optional
            Dropout rate to use, by default 0.0 (no dropout).
        use_layernorm : bool, optional
            Whether to use layer normalization, by default False.
        residual : bool, optional
            Whether to use residual connections in hidden layers, by default False.
        expand_first : bool, optional
            Whether to expand the input tensor along the first dimension, by default True.
        use_log_var : bool, optional
            Whether to output log variance, by default True. If False, the model will mean only.
            Set to False if using this model for a BCE ensemble, where we only
            care about the mean/logits.
        """
        super().__init__()
        self.channels = channels
        self.expand_first = expand_first

        hidden_dims = [] if hidden_dims is None else hidden_dims

        if use_log_var:
            final_dim = 2 * output_dim
        else:
            final_dim = output_dim

        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(StackedLinearBlock(prev_dim, hidden_dim, channels, act, dropout, use_layernorm, residual))
            prev_dim = hidden_dim

        layers.append(StackedLinearBlock(prev_dim, final_dim, channels, act=act_out, dropout=0.0))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.expand_first:
            x = x.unsqueeze(0).expand(self.channels, -1, -1)

        return self.net(x)  # (channels, batch, 2 * output_dim) or (channels, batch, output_dim)


class EnsembleNet(nn.Module):
    def __init__(
        self,
        numer_idx: np.ndarray,
        categ_idx: np.ndarray,
        output_dim: int | None = None,
        n_layers: int | None = None,
        n_hidden: int | None = None,
        layers_dim: list[int] | None = None,
        act: str = "ReLU",
        act_out: str | None = None,
        use_layernorm: bool = False,
        residual: bool = False,
        dropout: float = 0.0,
        channels: int = 1,
        use_log_var: bool = False,
        categories: np.ndarray | None = None,
        embedding_config_dct: dict[str, Any] | None = None,
        disable_embeddings: bool = False,
        nn_scaler: NNDatasetScaler | None = None,
    ) -> None:
        super().__init__()

        if layers_dim is None:
            if n_layers is None or n_hidden is None or output_dim is None:
                raise ValueError("n_layers, n_hidden and output_dim must be provided if layers_dim is None.")

            layers_dim = [len(numer_idx) + len(categ_idx)] + [n_hidden] * n_layers + [output_dim]
        else:
            if n_layers is not None or n_hidden is not None:
                logging.warning("Ignoring n_layers and n_hidden as layers_dim is provided.")

        embedding_dim = layers_dim[1]

        if embedding_config_dct is None:
            embedding_config_dct = {}

        self.flat_preprocessor = FlatPreprocessor(
            embedding_dim=embedding_dim,
            numer_idx=numer_idx,
            categ_idx=categ_idx,
            categories=categories,
            embedding_reduction=embedding_config_dct.get("reduction", "mean"),
            numer_feature_wise_linear=embedding_config_dct.get("numer_feature_wise_linear", False),
            post_embeddings_dct=embedding_config_dct.get("post_embeddings_dct", None),
            ple_dct=embedding_config_dct.get("ple_config", None),
            disable_embeddings=disable_embeddings,
            nn_scaler=nn_scaler,
        )

        layers_dim[0] = self.flat_preprocessor.output_dim

        self.ensemble_net = StackedEnsembleNet(
            input_dim=layers_dim[0],
            channels=channels,
            act=act,
            act_out=act_out,
            hidden_dims=layers_dim[1:-1],
            output_dim=layers_dim[-1],
            dropout=dropout,
            use_layernorm=use_layernorm,
            residual=residual,
            expand_first=True,
            use_log_var=use_log_var,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flat_preprocessor(x)
        return self.ensemble_net(x)


class StackedEnsembleNetWrapper(nn.Module):
    def __init__(
        self,
        backbone_model: torch.nn.Module,
        backbone_output_dim: int,
        channels: int = 1,
        act: str | None = None,
        act_out: str | None = None,
        hidden_dims: list[int] | None = None,
        ensemble_output_dim: int = 1,
        dropout: float = 0.0,
        use_layernorm: bool = False,
        use_log_var: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_model = backbone_model

        self.ensemble_net = StackedEnsembleNet(
            input_dim=backbone_output_dim,
            channels=channels,
            act=act,
            act_out=act_out,
            hidden_dims=hidden_dims,
            output_dim=ensemble_output_dim,
            dropout=dropout,
            use_layernorm=use_layernorm,
            expand_first=True,
            use_log_var=use_log_var,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone_model(x)
        return self.ensemble_net(x)


@torch.no_grad()
def torch_predict_from_ensemble_gauss_nll(
    model_output: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    re_mean_pred, re_log_var_pred = model_output.chunk(2, dim=-1)

    re_mean_pred = re_mean_pred.squeeze(-1)
    re_var_pred = torch.exp(re_log_var_pred).squeeze(-1)
    # calculate the overall mean and variance of the predictions
    re_mean = torch.mean(re_mean_pred, dim=0)

    # tends to be large where the data is inherently noisy (regardless of how much data you have)
    # how noisy does the model think the data is at this location
    # also called "aleatoric uncertainty"
    re_variance_syst = torch.mean(re_var_pred, dim=0)

    # tends to be large where you have little data (the model is uncertain)
    # how confident/consistent is the model about its prediction
    # also called "epistemic uncertainty"
    re_variance_stat = torch.var(re_mean_pred, dim=0)

    re_std_syst = torch.sqrt(re_variance_syst)
    re_std_stat = torch.sqrt(re_variance_stat)

    re_variance_total = re_variance_syst + re_variance_stat
    re_std_total = torch.sqrt(re_variance_total)

    return re_mean, re_std_syst, re_std_stat, re_std_total


def np_predict_from_ensemble_gauss_nll(
    model_output: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    re_mean_pred, re_log_var_pred = model_output.chunk(2, dim=-1)

    re_mean_pred = re_mean_pred.squeeze(-1).numpy()  # type: ignore[assignment]
    re_var_pred = torch.exp(re_log_var_pred).squeeze(-1).numpy()

    re_mean = np.mean(re_mean_pred, axis=0)

    re_variance_syst = np.mean(re_var_pred, axis=0)
    re_variance_stat = np.var(re_mean_pred, axis=0)

    re_std_syst = np.sqrt(re_variance_syst)
    re_std_stat = np.sqrt(re_variance_stat)

    re_variance_total = re_variance_syst + re_variance_stat
    re_std_total = np.sqrt(re_variance_total)

    return re_mean, re_std_syst, re_std_stat, re_std_total


@torch.no_grad()
def torch_predict_from_ensemble_logits(model_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Ensemble prediction in logit (log-ratio) space for BCE models.

    Returns only the epistemic uncertainty (ensemble disagreement of logits).

    """

    logits = model_output.squeeze(-1)  # (channels, batch)

    re_mean = torch.mean(logits, dim=0)
    re_std = torch.std(logits, dim=0)

    return re_mean, re_std


def np_predict_from_ensemble_logits(model_output: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Ensemble prediction in logit (log-ratio) space for BCE models.

    Returns only the epistemic uncertainty (ensemble disagreement of logits).

    """
    logits = model_output.squeeze(-1).numpy()  # (channels, batch)

    re_mean = np.mean(logits, axis=0)
    re_std = np.std(logits, axis=0)

    return re_mean, re_std


def _bernoulli_entropy(p: torch.Tensor) -> torch.Tensor:
    """H(Bernoulli(p)) = -p log p - (1-p) log(1-p), clamped for stability."""
    p = torch.clamp(p, 1e-6, 1.0 - 1e-6)
    return -p * torch.log(p) - (1.0 - p) * torch.log(1.0 - p)


@torch.no_grad()
def torch_predict_from_ensemble_bce_uncertainty(
    model_output: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decompose ensemble BCE predictions into aleatoric and epistemic uncertainty.

    Uses the mutual-information decomposition of predictive entropy:

        total       = H[p_bar]                          (predictive entropy)
        aleatoric   = mean_k H[p_k]                     (expected member entropy)
        epistemic   = H[p_bar] - mean_k H[p_k]          (mutual information, >= 0)

    where p_k = sigmoid(f_k) is member k's predicted probability and
    p_bar = mean(p_k) is the ensemble-averaged probability.

    Parameters
    ----------
    model_output : torch.Tensor
        Raw ensemble logits of shape `(channels, batch, 1)` or `(channels, batch)`.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        `(mean_logit, total, aleatoric, epistemic)` each of shape `(batch,)`.

    """
    logits = model_output.squeeze(-1)  # (channels, batch)

    p_k = torch.sigmoid(logits)  # (channels, batch)
    p_bar = torch.mean(p_k, dim=0)  # (batch,)

    total = _bernoulli_entropy(p_bar)
    aleatoric = torch.mean(_bernoulli_entropy(p_k), dim=0)
    epistemic = total - aleatoric

    mean_logit = torch.mean(logits, dim=0)

    return mean_logit, total, aleatoric, epistemic


def np_predict_from_ensemble_bce_uncertainty(
    model_output: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Numpy version of :func:`torch_predict_from_ensemble_bce_uncertainty`.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        `(mean_logit, total, aleatoric, epistemic)` each of shape `(batch,)`.

    """
    mean_logit, total, aleatoric, epistemic = torch_predict_from_ensemble_bce_uncertainty(model_output)
    return mean_logit.numpy(), total.numpy(), aleatoric.numpy(), epistemic.numpy()


@torch.no_grad()
def torch_predict_from_ensemble_percentiles(
    model_output: torch.Tensor, lower: float = 0.16, upper: float = 0.84
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits = model_output.squeeze(-1)  # (channels, batch)

    median = torch.median(logits, dim=0).values
    q_lower = torch.quantile(logits, lower, dim=0)
    q_upper = torch.quantile(logits, upper, dim=0)

    return median, q_lower, q_upper


def np_predict_from_ensemble_percentiles(
    model_output: torch.Tensor, lower: float = 16.0, upper: float = 84.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    logits = model_output.squeeze(-1).numpy()  # (channels, batch)

    median = np.median(logits, axis=0)
    p_lower = np.percentile(logits, lower, axis=0)
    p_upper = np.percentile(logits, upper, axis=0)

    return median, p_lower, p_upper
