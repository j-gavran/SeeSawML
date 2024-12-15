import os

import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np


def save_plot(fig, save_path, use_format="pdf", dpi=300):
    fig.tight_layout()
    fig.savefig(save_path, format=use_format, dpi=dpi)
    plt.close(fig)
