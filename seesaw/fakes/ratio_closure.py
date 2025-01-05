import logging
import os

import hist
import hydra
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import torch
from f9ml.utils.loggers import setup_logger
from omegaconf import DictConfig, open_dict
from plothist import plot_error_hist
from torch.utils.data import DataLoader
from tqdm import tqdm

from seesaw.fakes.data_modules import SeesawHdf5DataModule
from seesaw.fakes.fakes_trainer import load_ratio_model, reset_loggers
from seesaw.fakes.plotting import atlas_label, save_plot
from seesaw.fakes.utils import get_log_binning, nn_reweight


def get_data_module(dataset_conf: DictConfig, model_conf: DictConfig) -> SeesawHdf5DataModule:
    dataset_kwargs = {
        "use_data": True,
        "use_mc": True,
        "use_loose": True,
        "use_tight": True,
    }

    dataset_kwargs = dataset_kwargs | dict(dataset_conf["dataset_kwargs"])

    logging.info("Setting up closure data module.")

    with open_dict(model_conf):
        batch_size = model_conf.dataloader_config.pop("batch_size")

    dm = SeesawHdf5DataModule(
        "closureDataModule",
        files=dataset_conf.files,
        batch_size=batch_size,
        split_n_piles=dataset_conf.split_n_piles,
        num_workers=dataset_conf.num_workers,
        column_names=dataset_conf.column_names,
        column_names_rescale=dataset_conf.column_names_rescale,
        categ_columns=dataset_conf.categ_columns,
        dataset_kwargs=dataset_kwargs,
        dataloader_kwargs=model_conf.dataloader_config,
    )

    return dm


def get_closure_hists(
    dl: DataLoader, model: torch.nn.Module, use_exp: bool, plotting_conf: DictConfig
) -> dict[str, dict[str, hist.Hist]]:

    if "nn_weight" not in plotting_conf.variables:
        raise ValueError("nn_weight should be present in the plotting config variables!")

    closure_hists: dict[str, dict[str, hist.Hist]] = {}

    for plotting_var, plotting_var_conf in plotting_conf.variables.items():
        if plotting_var == "nn_weight":
            continue

        logx = plotting_var_conf.get("logx", False)

        if logx:
            bins = get_log_binning(plotting_var_conf.x_min, plotting_var_conf.x_max, plotting_var_conf.nbins)
        else:
            bins = np.linspace(plotting_var_conf.x_min, plotting_var_conf.x_max, plotting_var_conf.nbins)

        closure_hists[plotting_var] = {}

        tight_data_h = hist.Hist(hist.axis.Variable(bins, name="tight"), storage=hist.storage.Weight())
        tight_mc_h = hist.Hist(hist.axis.Variable(bins, name="tight"), storage=hist.storage.Weight())

        loose_data_h = hist.Hist(hist.axis.Variable(bins, name="loose"), storage=hist.storage.Weight())
        loose_mc_h = hist.Hist(hist.axis.Variable(bins, name="loose"), storage=hist.storage.Weight())

        closure_hists[plotting_var]["tight_data"] = tight_data_h
        closure_hists[plotting_var]["tight_mc"] = tight_mc_h

        closure_hists[plotting_var]["loose_data"] = loose_data_h
        closure_hists[plotting_var]["loose_mc"] = loose_mc_h

    nn_weight_conf = plotting_conf.variables["nn_weight"]
    bins = np.linspace(nn_weight_conf.x_min, nn_weight_conf.x_max, nn_weight_conf.nbins)

    closure_hists["nn_weight"] = {}
    closure_hists["nn_weight"]["loose_data_weight"] = hist.Hist(hist.axis.Variable(bins, name="nn_weight"))
    closure_hists["nn_weight"]["loose_mc_weight"] = hist.Hist(hist.axis.Variable(bins, name="nn_weight"))

    for batch in tqdm(iter(dl), desc="Processing batches"):
        X, y, w, y_lt, reports = batch

        X, y, w, y_lt = X.numpy(), y.numpy(), w.numpy(), y_lt.numpy()

        data_label, mc_label = reports["data_label"], reports["mc_label"]
        data_mask, mc_mask = y == data_label, y == mc_label
        tight_mask, loose_mask = y_lt == 1, y_lt == 0

        tight_data_mask = data_mask & tight_mask
        tight_data, tight_data_w = X[tight_data_mask], w[tight_data_mask]

        tight_mc_mask = mc_mask & tight_mask
        tight_mc, tight_mc_w = X[tight_mc_mask], w[tight_mc_mask]

        loose_data_mask = data_mask & loose_mask
        loose_data, loose_data_w = X[loose_data_mask], w[loose_data_mask]

        loose_mc_mask = mc_mask & loose_mask
        loose_mc, loose_mc_w = X[loose_mc_mask], w[loose_mc_mask]

        _loose_data = torch.from_numpy(loose_data).cuda()
        _loose_mc = torch.from_numpy(loose_mc).cuda()

        loose_data_nn_w = nn_reweight(model, _loose_data, reports, use_exp=use_exp).cpu().numpy().flatten()
        loose_mc_nn_w = nn_reweight(model, _loose_mc, reports, use_exp=use_exp).cpu().numpy().flatten()

        closure_hists["nn_weight"]["loose_data_weight"].fill(loose_data_nn_w)
        closure_hists["nn_weight"]["loose_mc_weight"].fill(loose_mc_nn_w)

        column_names = reports["column_names"]

        for i, column_name in enumerate(column_names):
            if column_name in closure_hists:
                h_dct = closure_hists[column_name]

                h_dct["tight_data"].fill(tight_data[:, i], weight=tight_data_w)
                h_dct["tight_mc"].fill(tight_mc[:, i], weight=tight_mc_w)

                h_dct["loose_data"].fill(loose_data[:, i], weight=loose_data_w * loose_data_nn_w)
                h_dct["loose_mc"].fill(loose_mc[:, i], weight=-loose_mc_w * loose_mc_nn_w)

    return closure_hists


def plot_nn_weights(closure_hists: dict[str, dict[str, hist.Hist]], plotting_conf: DictConfig, save_dir: str) -> None:
    os.makedirs(save_dir, exist_ok=True)

    plt.style.use(hep.style.ATLAS)

    fig, ax = plt.subplots(figsize=(8, 7))

    data_weight_h = closure_hists["nn_weight"]["loose_data_weight"]
    mc_weight_h = closure_hists["nn_weight"]["loose_mc_weight"]

    hep.histplot(
        [data_weight_h, mc_weight_h],
        ax=ax,
        histtype="step",
        label=["Loose data", "Loose MC"],
        density=True,
        lw=2,
    )

    ax.set_xlabel("NN weight")
    ax.set_ylabel("Events")

    ax.legend()

    if plotting_conf.variables["nn_weight"].get("logy", False):
        ax.set_yscale("log")

    ax.set_ylim(bottom=1e-3)

    atlas_label(ax, loc=0)

    save_plot(fig, f"{save_dir}/nn_weights.pdf")


def plot_closure_hists(
    closure_hists: dict[str, dict[str, hist.Hist]],
    plotting_conf: DictConfig,
    save_dir: str,
) -> None:

    os.makedirs(save_dir, exist_ok=True)

    plt.style.use(hep.style.ATLAS)

    for variable_name, hists in closure_hists.items():
        if variable_name not in plotting_conf.variables:
            logging.warning(f"Variable {variable_name} not found in the plotting config. Skipping.")
            continue

        if variable_name == "nn_weight":
            continue

        variable_plotting_conf = plotting_conf.variables[variable_name]

        tight_data_h, tight_mc_h = hists["tight_data"], hists["tight_mc"]
        loose_data_h, loose_mc_h = hists["loose_data"], hists["loose_mc"]

        fake_counts = loose_data_h + loose_mc_h

        fig, ax = plt.subplots(figsize=(8, 7))

        hep.histplot(
            [tight_mc_h, fake_counts],
            ax=ax,
            stack=True,
            histtype="fill",
            label=["MC", "Fakes"],
        )
        plot_error_hist(tight_data_h, ax=ax, color="black", label="data")

        if "pt" in variable_name:
            ax.set_xlabel(r"$p_{\mathrm{T}}$")
        else:
            ax.set_xlabel("Variable")

        ax.set_ylabel("Events")

        ax.legend()

        if variable_plotting_conf.get("logx", False):
            ax.set_xscale("log")

        if variable_plotting_conf.get("logy", False):
            ax.set_yscale("log")

        atlas_label(ax, loc=0)

        save_plot(fig, f"{save_dir}/ratio_closure_{variable_name}.pdf")


@hydra.main(config_path="config/ml_config", config_name="training_config", version_base=None)
def ratio_closure_test(config: DictConfig):
    reset_loggers()
    setup_logger(config.min_logging_level)

    dataset_config, model_config = config.dataset_config, config.model_config
    plotting_config = config.plotting_config["closure_plot"]

    dm = get_data_module(dataset_config, model_config)
    dm.setup(stage="test")

    dl = dm.test_dataloader()

    if model_config.name != "ratioModel":
        raise ValueError("Model should be a ratioModel!")

    model = load_ratio_model(model_config)

    use_exp = dataset_config.get("use_exp_reweighting", False)
    closure_hists = get_closure_hists(dl, model, use_exp, plotting_config)

    plot_nn_weights(closure_hists, plotting_config, plotting_config.save_dir)
    plot_closure_hists(closure_hists, plotting_config, plotting_config.save_dir)


if __name__ == "__main__":
    ratio_closure_test()
