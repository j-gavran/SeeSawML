import math
import os
import pickle
import re
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import f9columnar.analysis.plotting.plot_merged_hists as plot_merged_hists_module
from f9columnar.analysis.config.analysis_config import PlotConfig
from f9columnar.analysis.merge_hists import MergedHistsBuilder
from f9columnar.analysis.plotting.plot_merged_hists import MergedHistsPlotter, ZMode
from f9columnar.submit.act_merger import ActMerger
from f9columnar.utils.helpers import load_pickle
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from seesawml.utils.logging import logger


def merge_hists(save_path: Path) -> str:
    """Merge per-dataset hist pickles under `save_path` into one store."""
    merger = ActMerger(job_name="closure", job_submit_dir=str(save_path))
    merger.merge()
    return os.path.join(merger.merged_dir, "closure_merged_hists.p")


def _sum_nested_hists(a: Any, b: Any) -> Any:
    """Recursively sum two merged-hist stores (nested dicts of `hist.Hist`)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = dict(a)
        for k, v in b.items():
            out[k] = _sum_nested_hists(out[k], v) if k in out else v
        return out

    return a + b


def combine_merged_hists(per_source_merged: list[str], combined_dir: Path) -> str:
    """Sum per-source merged hist stores bin-by-bin into one combined store."""
    combined: dict[str, Any] = {}
    for path in per_source_merged:
        store: dict[str, Any] = load_pickle(path)
        combined = _sum_nested_hists(combined, store)

    merged_dir = combined_dir / "merged"
    merged_dir.mkdir(parents=True, exist_ok=True)

    out_path = merged_dir / "closure_merged_hists.p"
    with open(out_path, "wb") as f:
        pickle.dump(combined, f)

    return str(out_path)


def _install_label_color_overrides(sample_colors: dict[str, str] | None) -> Any | None:
    if not sample_colors:
        return None

    original_switch_on_label = plot_merged_hists_module.switch_on_label

    def _switch_on_label_with_color(key: str) -> Any:
        label = original_switch_on_label(key)
        color = sample_colors.get(key)
        if color is None:
            return label

        return replace(label, color=color)

    plot_merged_hists_module.switch_on_label = _switch_on_label_with_color
    return original_switch_on_label


def _multi_plot_with_signal_overrides(
    plotter: MergedHistsPlotter,
    plot_configs: dict[str, list[PlotConfig]],
    save_path: str,
    plot_kwargs: dict[str, Any],
    plot_signal_overrides: dict[str, list[str]],
) -> str:
    """Render a multi-page PDF while varying `plot_signals` page-by-page."""

    if not save_path.endswith(".pdf"):
        raise ValueError("save_path must end with .pdf!")

    default_plot_config = PlotConfig()
    base_kwargs = dict(plot_kwargs)
    base_kwargs.pop("plot_configs", None)
    base_kwargs.pop("save_path", None)
    default_plot_signals = base_kwargs.pop("plot_signals", None)

    multi_yields_str = ""
    with PdfPages(save_path) as pdf:
        for variable, configs in plot_configs.items():
            for config in configs or [default_plot_config]:
                kwargs = dict(base_kwargs)
                kwargs["plot_signals"] = plot_signal_overrides.get(variable, default_plot_signals)

                fig, _, _, yields_str = plotter.plot(
                    variable=variable,
                    plot_config=config,
                    **kwargs,
                )

                pdf.savefig(fig)
                plt.close(fig)

                if yields_str is not None:
                    multi_yields_str += f"config: {config}\n\n"
                    multi_yields_str += yields_str + "\n\n"

    # blocks are joined with "\n\n" separators, leave exactly one final newline
    return multi_yields_str.rstrip("\n") + "\n" if multi_yields_str else multi_yields_str


def _plot_merged_hists(
    save_path: Path,
    merged_path: str,
    plot_configs: dict[str, PlotConfig],
    sample_datasets: dict[str, list[str]] | None,
    sample_colors: dict[str, str] | None,
    plot_signals: list[str] | None,
    plot_sb: bool,
    plot_z: bool,
    z_mode: ZMode,
    z_scale: float | None,
    neff_threshold: float | None,
    sb_threshold: float | None,
    stage: str | None,
    pdf_tag: str | None = None,
    plot_signal_overrides: dict[str, list[str]] | None = None,
) -> str:
    # build the plotter on top of the merged store
    builder = MergedHistsBuilder(merged_path, sample_datasets=sample_datasets)
    plotter = MergedHistsPlotter(builder)

    stage_prefix = f"{stage}_" if stage else ""
    # multi-source runs tag each source's PDF/yields so they don't collide at the run root
    tag_suffix = f"_{pdf_tag}" if pdf_tag else ""

    # plot config (one PlotConfig per variable, wrapped in a list as multi_plot expects)
    plot_pdf = save_path / f"{stage_prefix}signal_closure{tag_suffix}.pdf"
    multi_plot_configs = {name: [conf] for name, conf in plot_configs.items()}

    # restrict the plotter to the configured datasets only
    datasets_filter: list[str] | None = None
    keep_names = keep_dataset_names(sample_datasets)
    if keep_names is not None:
        datasets_filter = [f"^{re.escape(name)}$" for name in sorted(keep_names)]

    scale_z = 1.0 / math.sqrt(z_scale) if z_scale is not None else None

    # render the PDF and capture the yields table
    logger.info(f"Using Z mode: {z_mode}, z_scale: {z_scale}, stage: {stage}.")
    multi_plot_kwargs: dict[str, Any] = dict(
        plot_configs=multi_plot_configs,
        save_path=str(plot_pdf),
        yields=True,
        datasets=datasets_filter,
        plot_signals=plot_signals,
        plot_sb=plot_sb,
        plot_z=plot_z,
        z_mode=z_mode,
        scale_z=scale_z,
        neff_threshold=neff_threshold,
        sb_threshold=sb_threshold,
    )

    original_switch_on_label = _install_label_color_overrides(sample_colors)

    if plot_signal_overrides:
        yields_str = _multi_plot_with_signal_overrides(
            plotter=plotter,
            plot_configs=multi_plot_configs,
            save_path=str(plot_pdf),
            plot_kwargs=multi_plot_kwargs,
            plot_signal_overrides=plot_signal_overrides,
        )
    else:
        yields_str = plotter.multi_plot(**multi_plot_kwargs)

    if original_switch_on_label is not None:
        plot_merged_hists_module.switch_on_label = original_switch_on_label

    final_dir = save_path.parent
    final_dir.mkdir(parents=True, exist_ok=True)

    final_pdf = final_dir / plot_pdf.name
    shutil.move(str(plot_pdf), str(final_pdf))

    yields_file = final_dir / f"{stage_prefix}closure_yields{tag_suffix}.txt"
    with open(yields_file, "w") as f:
        f.write(yields_str)

    logger.info(f"Saved closure plots to {final_pdf}.")
    return str(final_pdf)


def render_plots(
    save_path: Path,
    merged_path: str,
    plot_configs: dict[str, PlotConfig],
    pdf_tag_base: str | None,
    plot_kwargs: dict[str, Any],
    per_signal_plots: bool,
    plot_signal_overrides: dict[str, list[str]] | None,
) -> None:
    """Render the closure PDF(s) for one merged store.

    With `per_signal_plots`, render one PDF per `plot_signals` entry, each
    overlaying only that signal (the rest stay in the background, the correct
    per-signal Z convention), otherwise one joint render.
    """
    plot_signals = plot_kwargs.get("plot_signals") or []

    if per_signal_plots and plot_signals:
        for signal in plot_signals:
            kwargs = dict(plot_kwargs)
            kwargs["plot_signals"] = [signal]
            tag = f"{pdf_tag_base}_{signal}" if pdf_tag_base else signal
            _plot_merged_hists(
                save_path=save_path,
                merged_path=merged_path,
                plot_configs=plot_configs,
                pdf_tag=tag,
                plot_signal_overrides=None,
                **kwargs,
            )
        return None

    _plot_merged_hists(
        save_path=save_path,
        merged_path=merged_path,
        plot_configs=plot_configs,
        pdf_tag=pdf_tag_base,
        plot_signal_overrides=plot_signal_overrides,
        **plot_kwargs,
    )


def keep_dataset_names(sample_datasets: dict[str, list[str]] | None) -> set[str] | None:
    if sample_datasets is None:
        return None

    return {name for samples in sample_datasets.values() for name in samples}
