Plotting configuration is specified via YAML files that define the plots to be generated. These files can be found in the `plotting_config/` directory. All the YAML files are composed together inside a main plotting configuration `plotting_config.yaml` and imported to the `training_config.yaml` under the `plotting` section.

## Signal vs Background Plots

### Score Plot

Configuration for tracker score plots when training. Available in `score_plot.yaml`.

- `sigmoid_plot: dict[str, Any]`: Configuration for sigmoid score plots (in range $[0, 1]$).
    - `x_min: float`: Minimum x-axis value.
    - `x_max: float`: Maximum x-axis value.
    - `n_bins: int`: Number of bins.
    - `normalised_weighted: bool`: Plot normalised weighted distributions.
    - `normalised_unweighted: bool`: Plot normalised unweighted distributions.
    - `unnormalised_weighted: bool`: Plot unnormalised weighted distributions.
    - `unnormalised_unweighted: bool`: Plot unnormalised unweighted distributions.
- `logit_plot: dict[str, Any]`: Configuration for logit score plots (in range $(-\infty, +\infty)$).
    - `x_min: float`: Minimum x-axis value.
    - `x_max: float`: Maximum x-axis value.
    - `n_bins: int`: Number of bins.
    - `normalised_weighted: bool`: Plot normalised weighted distributions.
    - `normalised_unweighted: bool`: Plot normalised unweighted distributions.
    - `unnormalised_weighted: bool`: Plot unnormalised weighted distributions.
    - `unnormalised_unweighted: bool`: Plot unnormalised unweighted distributions.

### Signal plot

End-to-end ML closure test for the trained signal-vs-background classifier. Loads a checkpoint, runs inference on the test (or any specified) stage, computes ML discriminants, fills histograms split per label, and produces a single PDF with all configured discriminant variables.

#### Running

The entry point is `seesawml.signal.dataset.plot_signal:main`.

```bash
plot_signal
```

Outputs are written under `<ANALYSIS_ML_RESULTS_DIR>/signal_closure/<checkpoint_stem>/` for a single hypothesis run, or `<...>/signal_closure/<checkpoint_stem>/mass_<m>/` for each mass when `ml_mass` is a list. Each subdir contains:

- `signal_closure.pdf` — multi-page PDF, one page per discriminant variable.
- `closure_yields.txt` — per-sample yields summary.
- `signal_closure_merged_hists.p` — pickled merged hists usable for further analysis or replotting.
- `analysis_graph.pdf` — visualisation of the processor graph used.

#### Configuration (`signal_plot.yaml`)

Top-level keys (read directly by `plot_signal`):

- `weight_field: str` — name of the per-event MC weight column. Default `eventWeight`.
- `hdf5_preselection: bool` — `true` to read pre-selected HDF5 piles from `ANALYSIS_ML_DATA_DIR`, `false` to run preselection on raw ROOT ntuples from `ANALYSIS_ML_NTUPLES_DIR`.
- `stage: str` — pile stage to evaluate (`test`, `val`, `calib`, …). Used by both the HDF5 dataloader and the Z-scale calculator.
- `run_inference: bool` — defaults to `true`; setting `false` skips the event loop and only re-runs the merge + plot step. Useful when iterating on plot styling.
- `valid_type_fields: dict` — per-jagged-object filter that builds the `valid` mask from a type-field column (matches the HDF5 writer's logic). Each entry: `{type_field: <str>, values: [<int>, ...]}`. Required for ROOT inputs that didn't go through the writer; harmless and ignored when HDF5 already carries `_valid_<obj>`.
- `ml_mass: float | list[float] | null` — parametrized-NN mass hypothesis.
  - `null` (default) — no `mlmass` wrapping; the model uses whatever `mlmass` flows in from the input features.
  - scalar (e.g. `1000.0`) — single hypothesis. Output dir: `<ckpt>/`. Model output remains `(B, num_classes)`.
  - list (e.g. `[500.0, 600.0, ..., 2000.0]`) — one full closure run per mass; per-mass output dirs `<ckpt>/mass_<m>/`. A length-1 list is treated as a single iteration with the K-axis preserved (`(B, 1, num_classes)`) — useful for downstream code that always expects the K dimension.
- `score_cut: [min, max] | null` — optional pre-cut applied to the discriminant score.
- `mc_only: bool` — drawn through to each individual plot config; `true` produces MC-only plots (no data overlay).
- `plot_sb: bool`, `plot_z: bool` — toggle the S/B and Asimov-Z significance panels in the plotter.
- `sample_datasets: dict[str, list[str]]` — sample-name → dataset-name(s) mapping. Drives both the per-sample histogram merging and (on the ROOT path) the dataset filter — datasets whose `name` isn't a key here are skipped before the event loop.
- `plot_signals: list[str]` — sample names (must be keys of `sample_datasets`) that should be overlaid as signal in the final plot. Distinct from `signal_classes`, which is the *training* class name used inside the discriminant kwargs.
- `signal_classes`, `background_classes: list[str]` — training class names (must match `dataset_config.classes`). Referenced by YAML anchors (`&signal_classes`, `&background_classes`) inside per-discriminant `kwargs`.
- `plotting_config: dict[str, dict]` — per-discriminant plot specs (see below).

##### Per-discriminant entries (`plotting_config.<name>`)

Each entry is parsed into a `PlotConfig` dataclass. The entry name is also the variable name written into the awkward array, so it's what `MLScoreProcessor` keys on. Common fields:

- `var_name: str` — discriminant key from `MLDiscriminants.DISCRIMINANTS` (e.g. `one_vs_rest_log_ratio`, `groups_log_ratio`, `prior_corrected_groups_log_ratio`, `conditional_signal_probability`, `entropy`, `top1_probability`, `margin_top2`). When the variable is not a discriminant, the histogram is still filled directly from the same-named array column.
- `hist_bins: int` and `hist_range: [lo, hi]`, or `hist_edges: [..]` — binning.
- `xlabel`, `ylabel: str`, `xscale`, `yscale: "lin" | "log"`, `xlim`, `ylim: [lo, hi]` — axis decorations forwarded to the plotter.
- `com: float`, `title: str`, `mc_only: bool` — typically aliased to the top-level anchors (`*com`, `*title`, `*mc_only`).
- `kwargs: dict` — discriminant-specific. Examples:
  - `class_name: str` (one-vs-rest discriminants).
  - `signal_classes`, `background_classes: list[str]` (group-style discriminants).
  - Any other field accepted by the discriminant's dataclass (see `f9columnar/ml/ml_score.py`). Class-name fields are resolved to indices via the model's `used_labels`; weight-prior fields are filled from `mc_class_weights` automatically.

Discriminant kwargs reference *training* class names (matching `dataset_config.classes`), while `sample_datasets` / `plot_signals` reference *sample* names (matching the keys of `sample_datasets`). Mixing the two is a common source of "Label '...' not found in labels dictionary" / silent missing-overlay bugs.

### Pairwise Plot

Pairwise features plotting. Use `plot_pairwise --help` to see available options.

## Fakes Plots

### Subtraction Plot

Configuration for subtraction plots available in `subtraction_plot.yaml`. This config is used for tracker plotting when training.

- `variables: dict[str, dict[str, Any]]`: Dictionary defining the variables to be plotted.
    - `<variable_name>: str`: Name of the variable to plot.
        - `x_min: float`: Minimum x-axis value.
        - `x_max: float`: Maximum x-axis value.
        - `nbins: int`: Number of bins.
        - `logx: bool`: Whether to use logarithmic x-axis.
        - `logy: bool`: Whether to use logarithmic y-axis.
- `weights: dict[str, list[float]]`: Reweighting plots.
    - `data_prescales: list[float]`
    - `data_out: list[float]`
    - `data_density: list[float]`
    - `data_sub: list[float]`
    - `data_reweighted: list[float]`
    - `mc_weights: list[float]`
    - `mc_out: list[float]`
    - `mc_density: list[float]`
    - `mc_sub: list[float]`
    - `mc_reweighted: list[float]`
- `atlas_label: str | None`: ATLAS label to be used in the plot.

### Toy Plot

Configuration for toy plots available in `toy_plot.yaml`.

- `dataset_bins: int`: Number of bins for dataset distributions.
- `weight_bins: int`: Number of bins for fake factor weight.
- `ff_bins: list[float]`: List of fake factor bin edges.
- `pt_min: float`: Minimum $p_\mathrm{T}$ value.
- `pt_max: float`: Maximum $p_\mathrm{T}$ value.
- `mc_variation: float`: MC variation to be applied.
- `atlas_label: str | None`: ATLAS label to be used in the plot.
