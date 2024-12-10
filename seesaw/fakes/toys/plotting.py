import os

import matplotlib.pyplot as plt
import mplhep as hep


def save_plot(fig, save_path, frmt="pdf", dpi=300):
    fig.tight_layout()
    fig.savefig(save_path, format=frmt, dpi=dpi)
    plt.close(fig)


def plot_training_metrics(history, save_dir, save_prefix=""):
    plt.style.use(hep.style.ATLAS)

    epochs = range(1, len(history["train_accuracy"]) + 1)

    fig, ax = plt.subplots(figsize=(9, 7))

    ax.plot(epochs, history["train_accuracy"], label="Training accuracy", color="steelblue", lw=2)
    ax.plot(epochs, history["val_accuracy"], label="Validation accuracy", color="orange", lw=2)

    ax.set_xlabel("Epochs")
    ax.set_ylabel("Accuracy")
    ax.legend()

    save_plot(fig, os.path.join(save_dir, f"{save_prefix}training_accuracy.pdf"))

    fig, axs = plt.subplots(1, 2, figsize=(18, 7))

    axs[0].plot(epochs, history["train_loss"], color="steelblue", lw=2)
    axs[1].plot(epochs, history["val_loss"], color="orange", lw=2)

    for ax in axs:
        ax.set_xlabel("Epochs")

    axs[0].set_ylabel("Training loss")
    axs[1].set_ylabel("Validation loss")

    save_plot(fig, os.path.join(save_dir, f"{save_prefix}training_loss.pdf"))


def plot_weighted_hists(h_lst, colors, labels, ax, histtye="errorbar", **kwargs):
    hep.histplot(
        h_lst,
        ax=ax,
        stack=False,
        histtype=histtye,
        color=colors,
        label=labels,
        **kwargs,
    )
    return ax
