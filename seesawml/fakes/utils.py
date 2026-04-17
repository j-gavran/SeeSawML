from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from f9columnar.hdf5_dataloader import Hdf5Iterator, StackedDatasets, WeightedBatch, WeightedDatasetBatch

from seesawml.fakes.models.loss import DensityRatio
from seesawml.models.ensembles import _bernoulli_entropy


def handle_fakes_dataset(stacked_datasets: StackedDatasets, ml_iterator: Hdf5Iterator) -> WeightedDatasetBatch | None:
    weighted_datase_batch = WeightedDatasetBatch()

    events_ds = stacked_datasets["events"]
    X = events_ds.X
    w: np.ndarray = events_ds.get_extra("weights")  # type: ignore[assignment]
    y: np.ndarray = events_ds.get_extra("data_type")  # type: ignore[assignment]

    y_lt: np.ndarray

    particle_types = ml_iterator.selection["events"].extra_columns
    if "el_type" in particle_types:
        y_lt = events_ds.get_extra("el_type")  # type: ignore[assignment]
    elif "mu_type" in particle_types:
        y_lt = events_ds.get_extra("mu_type")  # type: ignore[assignment]
    elif "tau_type" in particle_types:
        y_lt = events_ds.get_extra("tau_type")  # type: ignore[assignment]
    elif "toy_type" in particle_types:
        y_lt = events_ds.get_extra("toy_type")  # type: ignore[assignment]
    else:
        raise RuntimeError("Events fakes dataset must contain 'el_type', 'mu_type', 'tau_type', or 'toy_type'.")

    pt_cut = ml_iterator.dataset_kwargs.get("pt_cut", None)
    if pt_cut is not None:
        pt_min, pt_max = pt_cut[0], pt_cut[1]
        pt_idx = ml_iterator.dataset_kwargs["pt_idx"]

        pt = X[:, pt_idx]
        mask = (pt >= pt_min) & (pt <= pt_max)
        X, y, w, y_lt = X[mask], y[mask], w[mask], y_lt[mask]

    tight_label, loose_label = 0, 2
    new_tight_label, new_loose_label = 1, 0

    y_lt[y_lt == tight_label] = new_tight_label  # tight
    y_lt[y_lt == loose_label] = new_loose_label  # loose

    dataset_kwargs = ml_iterator.dataset_kwargs
    use_mc, use_data = dataset_kwargs["use_mc"], dataset_kwargs["use_data"]
    use_tight, use_loose = dataset_kwargs["use_tight"], dataset_kwargs["use_loose"]

    mc_label, data_label = 0, 1

    # handle data and mc combinations
    if use_data and use_mc:
        pass
    elif use_data and not use_mc:
        mask = y == data_label
        X, y, w, y_lt = X[mask], y[mask], w[mask], y_lt[mask]
    elif not use_data and use_mc:
        mask = y == mc_label
        X, y, w, y_lt = X[mask], y[mask], w[mask], y_lt[mask]
    else:
        raise RuntimeError("Need one or both of data or mc!")

    # handle loose and tight combinations
    if use_loose and use_tight:
        pass
    elif use_loose and not use_tight:
        mask = y_lt == new_loose_label
        X, y, w, y_lt = X[mask], y[mask], w[mask], y_lt[mask]
    elif not use_loose and use_tight:
        mask = y_lt == new_tight_label
        X, y, w, y_lt = X[mask], y[mask], w[mask], y_lt[mask]
    else:
        raise RuntimeError("Need one or both of loose or tight!")

    if ml_iterator.dataset_kwargs.get("shuffle", False):
        shuffle_idx = np.random.permutation(len(y))
        X, y = X[shuffle_idx], y[shuffle_idx]
        w, y_lt = w[shuffle_idx], y_lt[shuffle_idx]

    X, y, w, y_lt = X.astype(np.float32), y.astype(np.float32), w.astype(np.float32), y_lt.astype(np.float32)

    weighted_datase_batch["events"] = WeightedBatch(X, y, w, y_lt)

    return weighted_datase_batch


def sample_subtraction_weights(
    model: torch.nn.Module,
    X: torch.Tensor,
    channels: int,
    mc_label: int = 0,
    data_label: int = 1,
    is_data: bool = True,
    training: bool = True,
) -> torch.Tensor:
    """Sample per-channel subtraction weights for ensemble ratio training.

    For each of the `channels` ratio-ensemble members, independently draws
    one complete subtraction-ensemble member and uses its logit output for
    all events:

        k  ~  Uniform{0, ..., channels_sub - 1}
        f_k(x) = logits_{k}(x)

    Sampling a complete member (rather than per-event Gaussian noise)
    preserves the spatial correlation of the subtraction model uncertainty:
    all events seen by ratio member k share the same subtraction network,
    so the uncertainty on integrated quantities (yields, bin counts) is
    correctly propagated.  During validation (`training=False`) every
    channel receives the mean logit across subtraction members.

    Parameters
    ----------
    model : torch.nn.Module
        Trained subtraction ensemble (`StackedEnsembleNetWrapper`) whose
        forward pass returns a `(channels_sub, batch, 1)` logit tensor.
    X : torch.Tensor
        Input feature tensor of shape `(N, D)`.
    channels : int
        Number of ratio-ensemble members (output first dimension).
    mc_label : int, optional
        Label assigned to MC events during subtraction training, by default 0.
    data_label : int, optional
        Label assigned to data events during subtraction training, by default 1.
    is_data : bool, optional
        `True` if `X` consists of data events, by default `True`.
    training : bool, optional
        Whether to sample random members (`True`) or use the member mean
        (`False`), by default `True`.

    Returns
    -------
    torch.Tensor
        Per-channel subtraction weights of shape `(channels, N)`.
    """
    with torch.no_grad():
        logits = model(X).squeeze(-1)  # (channels_sub, N)

    channels_sub = logits.shape[0]

    if training:
        member_idx = torch.randint(0, channels_sub, (channels,), device=X.device)
        f_k = logits[member_idx]  # (channels, N) — spatially correlated
    else:
        f_k = torch.mean(logits, dim=0).unsqueeze(0).expand(channels, -1)  # (channels, N)

    if mc_label == 0 and data_label == 1:
        if is_data:
            return 1.0 - torch.exp(-f_k)  # w = 1 - 1/r = 1 - exp(-f)
        else:
            return torch.exp(f_k) - 1.0  # w = r - 1 = exp(f) - 1
    elif mc_label == 1 and data_label == 0:
        if is_data:
            return 1.0 - torch.exp(f_k)  # w = 1 - r = 1 - exp(f)
        else:
            return torch.exp(-f_k) - 1.0  # w = 1/r - 1 = exp(-f) - 1
    else:
        raise ValueError(f"Invalid labels: mc_label={mc_label}, data_label={data_label}")


@dataclass
class ReweightResult:
    """Density ratio and raw logit from a single-model reweight."""

    r: torch.Tensor
    f: torch.Tensor


@dataclass
class SubtractionResult:
    """Density ratio, raw logit, and subtraction weight."""

    r: torch.Tensor
    f: torch.Tensor
    w: torch.Tensor


class Reweighter:
    """Compute density ratios and subtraction weights from a trained classifier.

    Parameters
    ----------
    density_ratio : DensityRatio
        Converts the raw model output `f` to the density ratio `r`
        via the appropriate link function for the training loss.
    """

    def __init__(self, density_ratio: DensityRatio) -> None:
        self.density_ratio = density_ratio

    @torch.no_grad()
    def reweight(self, model: torch.nn.Module, X: torch.Tensor) -> ReweightResult:
        """Compute the density ratio from input features.

        Parameters
        ----------
        model : torch.nn.Module
            Trained classifier that maps input features to a scalar output.
        X : torch.Tensor
            Input feature tensor of shape `(N, D)`.
        """
        f = model(X)
        r = self.density_ratio(f)
        return ReweightResult(r=r, f=f)

    @staticmethod
    def _subtraction_weight(
        r: torch.Tensor,
        mc_label: int,
        data_label: int,
        is_data: bool,
    ) -> torch.Tensor:
        if mc_label == 1 and data_label == 0:
            return (1.0 - r) if is_data else (1.0 / r - 1.0)
        elif mc_label == 0 and data_label == 1:
            return (1.0 - 1.0 / r) if is_data else (r - 1.0)
        else:
            raise ValueError(f"Invalid labels: mc_label={mc_label}, data_label={data_label}")

    @torch.no_grad()
    def reweight_with_subtraction(
        self,
        model: torch.nn.Module,
        X: torch.Tensor,
        data_label: int = 1,
        mc_label: int = 0,
        is_data: bool = True,
    ) -> SubtractionResult:
        """Compute density ratio and subtraction weights.

        Parameters
        ----------
        model : torch.nn.Module
            Trained classifier that maps input features to a scalar output.
        X : torch.Tensor
            Input feature tensor of shape `(N, D)`.
        data_label : int, optional
            Label assigned to data events during training, by default 1.
        mc_label : int, optional
            Label assigned to MC events during training, by default 0.
        is_data : bool, optional
            `True` if `X` consists of data events, by default `True`.
        """
        result = self.reweight(model, X)
        w = self._subtraction_weight(result.r, mc_label, data_label, is_data)
        return SubtractionResult(r=result.r, f=result.f, w=w)


@dataclass
class PercentileBand:
    """Median and quantile bands for a distribution of samples."""

    median: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor


@dataclass
class EntropyDecomposition:
    """Aleatoric/epistemic decomposition via mutual information of predictive entropy.

    total     = H[p_bar]                (predictive entropy of ensemble mean)
    aleatoric = mean_k H[p_k]           (expected per-member entropy)
    epistemic = total - aleatoric       (mutual information, >= 0)
    """

    total: torch.Tensor
    aleatoric: torch.Tensor
    epistemic: torch.Tensor


@dataclass
class PercentileReweightResult:
    """Percentile bands for density ratio and logit."""

    ratio: PercentileBand
    logit: PercentileBand
    entropy: EntropyDecomposition


@dataclass
class PercentileSubtractionResult:
    """Percentile bands for density ratio, logit, and subtraction weight."""

    ratio: PercentileBand
    logit: PercentileBand
    weight: PercentileBand
    entropy: EntropyDecomposition


class EnsembleReweighter:
    def __init__(self, lower: float = 0.16, upper: float = 0.84) -> None:
        """Compute density ratios and subtraction weights from an ensemble model.

        Parameters
        ----------
        lower : float, optional
            Lower quantile (0-1 scale), by default 0.16.
        upper : float, optional
            Upper quantile (0-1 scale), by default 0.84.
        """
        self.lower = lower
        self.upper = upper

    @staticmethod
    def _percentile_band(
        samples: torch.Tensor,
        lower: float,
        upper: float,
    ) -> PercentileBand:
        return PercentileBand(
            median=torch.median(samples, dim=0).values,
            lower=torch.quantile(samples, lower, dim=0),
            upper=torch.quantile(samples, upper, dim=0),
        )

    @staticmethod
    def _entropy_decomposition(logits: torch.Tensor) -> EntropyDecomposition:
        """Mutual-information decomposition of predictive entropy."""
        p_k = torch.sigmoid(logits)  # (channels, N)
        p_bar = torch.mean(p_k, dim=0)  # (N,)

        H_total = _bernoulli_entropy(p_bar)
        H_aleatoric = torch.mean(_bernoulli_entropy(p_k), dim=0)

        return EntropyDecomposition(
            total=H_total,
            aleatoric=H_aleatoric,
            epistemic=H_total - H_aleatoric,
        )

    @staticmethod
    def _subtraction_weight(
        r: torch.Tensor,
        mc_label: int,
        data_label: int,
        is_data: bool,
    ) -> torch.Tensor:
        """Convert density ratio `r` to subtraction weight `w`."""
        if mc_label == 0 and data_label == 1:
            return (1.0 - 1.0 / r) if is_data else (r - 1.0)
        elif mc_label == 1 and data_label == 0:
            return (1.0 - r) if is_data else (1.0 / r - 1.0)
        else:
            raise ValueError(f"Invalid labels: mc_label={mc_label}, data_label={data_label}")

    @torch.no_grad()
    def reweight(self, model: torch.nn.Module, X: torch.Tensor) -> PercentileReweightResult:
        """Compute density ratio and logit percentile bands.

        Parameters
        ----------
        model : torch.nn.Module
            Trained ensemble classifier whose forward pass returns a
            `(channels, batch, 1)` tensor of per-member logit predictions.
        X : torch.Tensor
            Input feature tensor of shape `(N, D)`.
        """
        logits = model(X).squeeze(-1)  # (channels, N)

        # compute ratio percentile band in log-space to avoid exp overflow
        logit_band = self._percentile_band(logits, self.lower, self.upper)
        ratio_band = PercentileBand(
            median=torch.exp(logit_band.median),
            lower=torch.exp(logit_band.lower),
            upper=torch.exp(logit_band.upper),
        )

        return PercentileReweightResult(
            ratio=ratio_band,
            logit=logit_band,
            entropy=self._entropy_decomposition(logits),
        )

    @torch.no_grad()
    def reweight_with_subtraction(
        self,
        model: torch.nn.Module,
        X: torch.Tensor,
        data_label: int = 1,
        mc_label: int = 0,
        is_data: bool = True,
    ) -> PercentileSubtractionResult:
        """Compute subtraction weights, density ratios, and logit percentile bands.

        Parameters
        ----------
        model : torch.nn.Module
            Trained ensemble classifier whose forward pass returns a
            `(channels, batch, 1)` tensor of per-member logit predictions.
        X : torch.Tensor
            Input feature tensor of shape `(N, D)`.
        data_label : int, optional
            Label assigned to data events during training, by default 1.
        mc_label : int, optional
            Label assigned to MC events during training, by default 0.
        is_data : bool, optional
            `True` if `X` consists of data events, by default `True`.
        """
        logits = model(X).squeeze(-1)  # (channels, N)

        # clamp logits before exp to prevent overflow; 80 ~ exp(80) ~ 5e34
        r_members = torch.exp(logits.clamp(max=80))
        w_members = self._subtraction_weight(r_members, mc_label, data_label, is_data)

        # ratio percentile band from log-space
        logit_band = self._percentile_band(logits, self.lower, self.upper)
        ratio_band = PercentileBand(
            median=torch.exp(logit_band.median),
            lower=torch.exp(logit_band.lower),
            upper=torch.exp(logit_band.upper),
        )

        return PercentileSubtractionResult(
            ratio=ratio_band,
            logit=logit_band,
            weight=self._percentile_band(w_members, self.lower, self.upper),
            entropy=self._entropy_decomposition(logits),
        )
