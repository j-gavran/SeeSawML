import hist
import numpy as np


def get_weighted_hist(values, weights, x_min, x_max, nbins, name="histogram", log=False):
    if log:
        bins = np.logspace(np.log(x_min), np.log(x_max), nbins, base=np.e)
    else:
        bins = np.linspace(x_min, x_max, nbins)

    h = hist.Hist(hist.axis.Variable(bins, name=name), storage=hist.storage.Weight())
    h.fill(values, weight=weights)

    return h
