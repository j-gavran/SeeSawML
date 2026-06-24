from dataclasses import dataclass
from typing import cast

import numpy as np

from seesawml.utils.constants import EPS


@dataclass(frozen=True, slots=True)
class BinnedSignificanceResult:
    """Result of binned significance calculation.

    Attributes
    ----------
    integrated_significance : float
        Quadrature sum of per-bin significances: `sqrt(sum(Z_i^2))`.
    bin_significances : np.ndarray
        Asimov significance in each bin, shape `(n_bins,)`.
    bin_edges : np.ndarray
        Bin edge values, shape `(n_bins + 1,)`.
    bin_centers : np.ndarray
        Bin center values, shape `(n_bins,)`.
    signal_yields : np.ndarray
        Weighted signal yield in each bin, shape `(n_bins,)`.
    background_yields : np.ndarray
        Weighted background yield in each bin, shape `(n_bins,)`.
    """

    integrated_significance: float
    bin_significances: np.ndarray
    bin_edges: np.ndarray
    bin_centers: np.ndarray
    signal_yields: np.ndarray
    background_yields: np.ndarray


def significance(
    s: float | np.ndarray,
    b: float | np.ndarray,
) -> float | np.ndarray:
    """Compute Asimov significance for given signal and background yields.

    Uses the Asimov approximation for discovery significance from a
    profile likelihood ratio test [1].

    Parameters
    ----------
    s : float or np.ndarray
        Weighted sum of signal events.
    b : float or np.ndarray
        Weighted sum of background events.

    Returns
    -------
    float or np.ndarray
        Asimov significance value (in units of standard deviations).
        Returns float if inputs are scalar, array otherwise.

    Notes
    -----
    The Asimov significance formula is:

    $$
    Z = \\sqrt{2 \\left[ (s + b) \\ln\\left(1 + \\frac{s}{b}\\right) - s \\right]}
    $$

    Edge cases:

    - If `b <= 0`: returns 0.0 (no background means no discovery sensitivity)
    - If `s < 0`: clips to 0.0 (can occur with negative MC weights)
    """
    s = np.asarray(s)
    b = np.asarray(b)
    scalar_input = s.ndim == 0 and b.ndim == 0

    s = np.atleast_1d(s).astype(np.float64)
    b = np.atleast_1d(b).astype(np.float64)

    result = np.zeros_like(s)

    valid = b > EPS
    s_valid = np.maximum(s[valid], 0.0)
    b_valid = b[valid]

    ratio = s_valid / b_valid
    inner = 2.0 * ((s_valid + b_valid) * np.log1p(ratio) - s_valid)
    result[valid] = np.sqrt(np.maximum(inner, 0.0))

    if scalar_input:
        return float(result[0])
    return result


def binned_significance(
    scores: np.ndarray,
    weights: np.ndarray,
    is_signal: np.ndarray,
    n_bins: int = 30,
    score_range: tuple[float, float] | None = (0.0, 1.0),
    neff_threshold: float | None = None,
    sb_threshold: float | None = None,
    weight_scale: float = 1.0,
) -> BinnedSignificanceResult:
    """Compute binned and integrated significance.

    Bins the classifier score and computes Asimov significance per bin.
    The integrated significance combines bins in quadrature.

    Parameters
    ----------
    scores : np.ndarray
        Classifier scores, shape `(n_events,)`.
    weights : np.ndarray
        Unscaled MC weights per event, shape `(n_events,)`. The
        minimum-statistics rebinning criteria are evaluated on these raw
        weights, and the final yields are multiplied by `weight_scale`
        before the significance formula is applied.
    is_signal : np.ndarray
        Boolean mask indicating signal events, shape `(n_events,)`.
    n_bins : int, optional
        Number of bins in the fine pre-merge grid. Default is 30. When
        rebinning is requested this is the finest possible granularity at
        the high-score end, since merging can only coarsen.
    score_range : tuple[float, float], optional
        Range `(min, max)` for binning. Defaults to `(0.0, 1.0)`, the
        natural range of the sum-of-signal-probabilities score. `None` is
        also mapped to `(0.0, 1.0)`.
    neff_threshold : float, optional
        If set, merge adjacent bins until each bin's background effective
        sample size `N_eff = (sum w)^2 / sum w^2` is at least this value.
        `N_eff` is invariant under `weight_scale`.
    sb_threshold : float, optional
        If set, merge adjacent bins until each bin's signal+background
        yield is at least this value, evaluated on the unscaled (nominal)
        weights so the threshold is a count of nominal MC events.
    weight_scale : float, optional
        Factor applied to the per-bin signal and background yields before
        the significance formula, e.g. to project a validation split up to
        full luminosity. Default 1.0.

    Returns
    -------
    BinnedSignificanceResult
        Dataclass containing integrated significance, per-bin values,
        bin edges/centers, and signal/background yields per bin. After
        rebinning the bins may have unequal widths.

    Notes
    -----
    The integrated significance is computed as:

    $$
    Z_{\\text{int}} = \\sqrt{\\sum_{i=1}^{N} Z_i^2}
    $$

    This represents the total discriminating power when using the full
    shape of the classifier distribution, as in a binned likelihood fit.
    """
    if score_range is None:
        score_range = (0.0, 1.0)

    bin_edges = np.linspace(score_range[0], score_range[1], n_bins + 1)

    sig_scores, sig_weights = scores[is_signal], weights[is_signal]
    bkg_scores, bkg_weights = scores[~is_signal], weights[~is_signal]

    # raw (unscaled) yields drive both the binning criteria and the shape
    signal_yields, _ = np.histogram(sig_scores, bins=bin_edges, weights=sig_weights)
    background_yields, _ = np.histogram(bkg_scores, bins=bin_edges, weights=bkg_weights)

    if neff_threshold is not None or sb_threshold is not None:
        # sum of squared background weights per bin = the N_eff variance term
        background_var, _ = np.histogram(bkg_scores, bins=bin_edges, weights=bkg_weights**2)
        sb_yields = signal_yields + background_yields

        from f9columnar.histograms import rebin_min_stats

        _, _, bin_edges = rebin_min_stats(
            background_yields,
            background_var,
            bin_edges,
            sb_values=sb_yields,
            neff_threshold=neff_threshold,
            sb_threshold=sb_threshold,
        )

        # rebin_min_stats merges only the background; re-histogram both
        # signal and background onto the merged edges
        signal_yields, _ = np.histogram(sig_scores, bins=bin_edges, weights=sig_weights)
        background_yields, _ = np.histogram(bkg_scores, bins=bin_edges, weights=bkg_weights)

    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    # the significance formula sees full-scale yields; N_eff/S+B floors above
    # were applied on the unscaled yields so they stay physically meaningful
    scaled_signal = signal_yields * weight_scale
    scaled_background = background_yields * weight_scale

    bin_significances = cast(np.ndarray, significance(scaled_signal, scaled_background))

    integrated_significance = float(np.sqrt(np.sum(bin_significances**2)))

    return BinnedSignificanceResult(
        integrated_significance=integrated_significance,
        bin_significances=bin_significances,
        bin_edges=bin_edges,
        bin_centers=bin_centers,
        signal_yields=scaled_signal,
        background_yields=scaled_background,
    )


def compute_signal_score(
    predictions: np.ndarray,
    signal_indices: list[int],
    background_indices: list[int] | None = None,
    use_discriminant: bool = False,
) -> np.ndarray:
    """Compute signal score from multiclass predictions.

    Parameters
    ----------
    predictions : np.ndarray
        Softmax predictions, shape `(n_events, n_classes)`.
    signal_indices : list[int]
        Class indices considered as signal.
    background_indices : list[int], optional
        Class indices considered as background. Required only if
        `use_discriminant=True`.
    use_discriminant : bool, optional
        If True, return `log(sum_sig / sum_bkg)`.
        Otherwise return sum of signal probabilities. Default is False.

    Returns
    -------
    np.ndarray
        Score per event, shape `(n_events,)`.

    Notes
    -----
    The default score (sum of signal probabilities) ranges from 0 to 1
    for well-calibrated softmax outputs. The discriminant form provides
    better separation but is unbounded.
    """
    sum_sig = predictions[:, signal_indices].sum(axis=1)

    if not use_discriminant:
        return sum_sig

    if background_indices is None:
        raise ValueError("background_indices required when use_discriminant=True")

    sum_bkg = predictions[:, background_indices].sum(axis=1)
    return np.log(sum_sig / (sum_bkg + EPS))
