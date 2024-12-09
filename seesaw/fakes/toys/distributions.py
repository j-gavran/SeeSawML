""" Toy example: MC and data distribtuions"""

import hist
import numpy as np


class ToyDistributions:
    def __init__(self, dist_type):
        """Different pt-like shape distributions.

        Parameters
        ---------
        dist_type: str
            type of distribution ('signal', 'background', 'resonance').

        Other Parameters
        ----------------
        dist_x: np.ndarray or None
            x values of the distribution.
        dist_y: np.ndarray or None
            y values of the distribution.
        n_samples: int or None
            Number of samples to generate.
        dist_kwargs
            Additional parameters for the distribution.

        Returns:
        --------
        np.ndarray
            Values of the distribution for the given x.

        """
        self.dist_type = dist_type

        self.n_samples = None
        self.sampled_dist = None

    def signal(self, x, a=2.0, b=10.0, c=3.0, d=0.01):
        """Signal-like shape distribution, drops off at high pt."""
        return a / ((x + b) ** c) * np.exp(-d * x)

    def background(self, x, alpha=1.2, beta=0.2, gamma=0.005):
        """Background: typical shapes for QCD background process."""
        return alpha * (x ** (-beta)) * np.exp(-gamma * x)

    def resonance(self, x, mu=500.0, sigma=30.0, norm=1.0):
        """Gaussian shape for resonance (peaks in particulal kinematic region)."""
        return norm * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

    def evaluate(self, x, tail_boost=None, tail_boost_factor=2.0, **kwargs):
        """Evaluate the distribution function in the given range."""

        if self.dist_type == "signal":
            y = self.signal(x, **kwargs)
        elif self.dist_type == "background":
            y = self.background(x, **kwargs)
        elif self.dist_type == "resonance":
            y = self.resonance(x, **kwargs)
        else:
            raise ValueError(f"Error. Not valid distribution type: {self.dist_type}")

        x_min, x_max = np.min(x), np.max(x)

        if tail_boost is None:
            tail_mask = None
        elif tail_boost == "both":
            lower_mask = x < (x_min + (x_max - x_min) * 0.1)
            upper_mask = x > (x_min + (x_max - x_min) * 0.9)
            tail_mask = lower_mask | upper_mask
        elif tail_boost == "lower":
            tail_mask = x < (x_min + (x_max - x_min) * 0.1)
        elif tail_boost == "upper":
            tail_mask = x > (x_min + (x_max - x_min) * 0.9)
        else:
            raise ValueError("Error. Not valid tail_boost value.")

        if tail_mask is not None:
            y[tail_mask] *= tail_boost_factor  # increase probabilities in tails

        return y

    def sample(self, x_min, x_max, n_samples, x_points=1000, **kwargs):
        self.n_samples = n_samples

        x = np.linspace(x_min, x_max, x_points)
        y = self.evaluate(x, **kwargs)

        y_max = np.max(y)
        samples = []

        while len(samples) < n_samples:
            x_rand = np.random.uniform(x_min, x_max, n_samples - len(samples))
            y_rand = np.random.uniform(0, y_max, n_samples - len(samples))
            samples.extend(x_rand[y_rand < self.evaluate(x_rand, **kwargs)])

        self.sampled_dist = np.array(samples[:n_samples])

        return self

    def fill_hist(self, name, bins):
        """Fill histogram with the sampled distribution."""
        if self.sampled_dist is None:
            raise ValueError("Error. No samples generated yet.")

        h = hist.Hist(hist.axis.Variable(bins, name=name))
        h.fill(self.sampled_dist)

        return h


class WeightedToyDistributions(ToyDistributions):
    def __init__(self, dist_type, weight_type):
        super().__init__(dist_type)
        """Generate weights for the toy distributions.

        Parameters
        ----------
        weight_type: str
            type of weight distribution ('lognormal', 'normal', 'uniform').

        Other Parameters
        ----------------
        weights: np.ndarray or None
            Weights for the samples.

        """
        self.weight_type = weight_type

        self.weights = None

    def lognormal(self, mean=3.5, sigma=0.5):
        """Generate log-normal distributed weights."""
        return np.random.lognormal(mean=mean, sigma=sigma, size=self.n_samples)

    def normal(self, mean=1.0, sigma=0.1):
        """Generate normal distributed weights."""
        return np.random.normal(loc=mean, scale=sigma, size=self.n_samples)

    def cauchy(self, x_0=0.0, gamma=1.0, clip_tails=None):
        """Generate Cauchy distributed weights, https://en.wikipedia.org/wiki/Cauchy_distribution."""
        y = x_0 + gamma * np.random.standard_cauchy(size=self.n_samples)

        if clip_tails is not None:
            y[np.abs(y) > clip_tails] = x_0

        return y

    def uniform(self, low=0.0, high=1.0):
        """Generate uniform distributed weights."""
        return np.random.uniform(low=low, high=high, size=self.n_samples)

    def weight(self, **kwargs):
        if self.n_samples is None:
            raise ValueError("Error. No samples generated yet.")

        if self.weight_type == "lognormal":
            self.weights = self.lognormal(**kwargs)
        elif self.weight_type == "normal":
            self.weights = self.normal(**kwargs)
        elif self.weight_type == "cauchy":
            self.weights = self.cauchy(**kwargs)
        elif self.weight_type == "uniform":
            self.weights = self.uniform(**kwargs)
        elif self.weight_type == "unity":
            self.weights = np.ones(self.n_samples)
        else:
            raise ValueError(f"Error. Not valid weight type: {self.weight_type}")

        return self

    def fill_hist(self, name, bins):
        """Fill histogram with the sampled distribution and weights."""
        if self.sampled_dist is None or self.weights is None:
            raise ValueError("Error. No samples or weights generated yet.")

        h = hist.Hist(hist.axis.Variable(bins, name=name), storage=hist.storage.Weight())
        h.fill(self.sampled_dist, weight=self.weights)

        return h
