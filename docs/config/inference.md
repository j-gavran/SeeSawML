# Inference: `closure` and `onnx-export`

The `inference_config` block configures post-training scoring from a trained checkpoint (set via `backbone_config.checkpoint.load`). It is used by `closure` and `onnx-export`, and is optional - omit it from `defaults` if neither command is needed.

The two commands read it differently, so they are documented separately: [`closure`](#closure) scores a source and plots discriminants, and [`onnx-export`](#onnx-export) bakes a single-source, single-task ONNX graph.

## `closure`

Give closure a trained checkpoint, the source to score, and the discriminants to plot, then run [`seesawml closure`](../start/run.md#seesawml-closure). It produces one PDF with a page per discriminant plus a `closure_yields.txt` table, with optional signal-vs-background and significance overlays. Outputs land in a per-run directory named by `--run-name`.

What you set:

- **`source_name`** and **`task`** — which source to run over and which task head to read. See [Top-level keys](#top-level-keys).
- **`processors`** — the preprocessing chain. It must reproduce the scaling, casting, and fold the model saw at training. See [`processors`](#processors).
- **`sample_datasets`** — which discovered ROOT datasets to show in the plot. See [Sample datasets](#sample-datasets).
- **`plotting_config`** — the discriminants to compute and histogram. See [`plotting_config`](#plotting_config).

Add `plot_signals` together with `plot_sb` and/or `plot_z` for the overlay panels. See [Plot controls](#plot-controls).

!!! warning "Source must use padded layout"
    Closure only runs on the dense layout, so the chosen source needs `collate.layout: padding` in its `dataset_config` entry. A varlen source fails fast.

### Top-level keys

| Key | Default | Description |
|-----|---------|-------------|
| `source_name` | (required) | Source to run over. Must match a `name` in `dataset_config.sources`. May be a **list** to score several sources in one run; see [Multiple sources and stages](#multiple-sources-and-stages). |
| `task` | (required) | Task name. Must match a `name` (or `task_name`) in `tasks_config.tasks`. |
| `stage` | `null` | Fold override: a single stage or a **list** (valid: `train`, `val`, `test`, `none`). Each value is injected into a `StageSplitProcessor` copy, overriding the `processors` block's `stage` (and making CLI `stage=` overrides propagate past the YAML anchor). A list runs one event loop per `(stage, source)`. `null` leaves the `processors` block untouched. |
| `num_classes` | (required) | Use `null` for closure so the wrapper returns raw logits - the discriminant code applies softmax. |
| `ml_mass` | `null` | Parametric mass hypothesis in GeV. When set, the wrapper overrides the flat `mlmass` column on every event so the model is evaluated at this fixed hypothesis. The configured flat modalities must include a column whose name contains `mlmass` (case-insensitive). `null` disables. |
| `compile` | `false` | `torch.compile` the model on the GPU inference server (compiled on-device, lazily on the first forward). |
| `compile_kwargs` | `{}` | Extra kwargs forwarded to `torch.compile(model, **compile_kwargs)`, used only when `compile: true`. For example `{fullgraph: true, dynamic: true}` (`dynamic: true` avoids a recompile on the last short batch). |
| `weight_field` | `eventWeight` | Branch name of the event weight used for histogram fills and the integrated significance computation. |
| `extra_branches` | `[]` | Additional branches the ROOT dataloader must read beyond what the model itself needs. Typical: `[eventNumber]` so `StageSplitProcessor` has the field it splits on. |
| `dataloader_overrides` | `null` | Optional block that retunes the closure dataloader (and the matching `InferenceServer` worker count) without editing the shared dataset config. See [Dataloader overrides](#dataloader-overrides). |

### Multiple sources and stages

`source_name` and `stage` may each be a single value or a list. A list of sources runs one event loop per source (each scored with its own MC priors and conditioning); a list of stages runs one loop per fold. Per-source results land under `<run_name>/<source>[_<stage>]/`, and with several sources a combined (histogram-summed) plot is also written under `combined[_<stage>]/`.

| Key | Default | Description |
|-----|---------|-------------|
| `combine_sources` | `true` | With a list `source_name`, also render the combined plot summing per-source histograms. No effect for a single source. |
| `per_signal_plots` | `false` | Emit one extra PDF per `plot_signals` entry, each overlaying only that signal (everything else as background). Requires `plot_signals`. |
| `source_labels` | `null` | Per-source plot-label overrides keyed by source name (or the literal `combined`); each entry takes `title` and/or `com`. Unknown keys fail loudly. |

```yaml
source_name: [1L_Run2, 2L_Run2]
stage: [test, val]
combine_sources: true
source_labels:
  1L_Run2:  {title: "1L, Run 2"}
  2L_Run2:  {title: "2L, Run 2"}
  combined: {title: "1L + 2L", com: 13.6}
```

### Dataloader overrides

`dataloader_overrides` is an optional block that patches the dataloader settings closure inherits from the chosen source's `data:` defaults in `dataset_config`. It is the closure-side counterpart to the dataset config's [preprocessing overrides](dataset.md#preprocessing-overrides).

| Key | Patches |
|-----|---------|
| `num_workers` | DataLoader worker processes and the matching `InferenceServer` worker count. |
| `step_size` | Events per read step from disk (uproot iterate chunk size). |
| `prefetch_factor` | Batches to prefetch per worker. |
| `pin_memory` | Pin host memory in the DataLoader. |
| `multiprocessing_context` | Worker start method (e.g. `forkserver`, `spawn`). Shared by the DataLoader and the `InferenceServer`. |

Unknown keys are rejected. Omitted keys fall back to the source's `data:` value.

### Plot controls

The closure command produces one PDF page per `plotting_config` entry, optionally overlaid with signal-vs-background ratios and significance curves.

| Key | Default | Description |
|-----|---------|-------------|
| `sample_datasets` | (required) | Dict mapping plot-legend name to list of file-basename patterns. Restricts which discovered ROOT datasets show up in the plot. See [Sample datasets](#sample-datasets). |
| `sample_colors` | `null` | Optional map from `sample_datasets` legend name to a hex color (e.g. `{background: "#8DA0CB"}`). Names not listed fall back to f9columnar's `switch_on_label` color, or plain text for unknown labels. |
| `plot_signals` | `null` | List of class names treated as **signal** in the S/B and significance overlays. Each name must come from the training `classes` list, **not** from `sample_datasets`. |
| `plot_sb` | `false` | Render the signal-over-background panel under each discriminant. Requires `plot_signals`. |
| `plot_z` | `false` | Render the Asimov significance panel under each discriminant. Requires `plot_signals`. |
| `z_mode` | `per_bin` | Significance convention. `per_bin` shows the per-bin local $Z$ (legend reports $\sqrt{\sum_i Z_i^2}$). `integrated` shows the cumulative Asimov $Z$ curve (best single-cut significance). |
| `apply_z_scale` | `true` | When `true`, derive `z_scale = divisor / len(stage_residues)` from the `StageSplitProcessor` block under `processors` and scale the displayed $Z$ to full-stats. Set `false` to display the raw test-fold $Z$ unscaled. Has no effect when `StageSplitProcessor.stage: none`. |
| `neff_threshold` | `null` | Adaptive rebinning. A number (e.g. `25`) merges adjacent bins of the already-transformed histograms until every output bin has effective background entries $N_{\text{eff},b} = (\sum w_b)^2 / \sum w_b^2 \ge$ `neff_threshold`. The same merged axis is then applied to data, MC, and every signal histogram. `null` disables the rebinning. |
| `sb_threshold` | `null` | Adaptive rebinning by yield. A number (e.g. `2`) merges adjacent bins until every output bin has a summed signal-plus-background yield $\sum_b (s_b + b_b) \ge$ `sb_threshold`. Combine with `neff_threshold` to merge until both conditions hold. The same merged axis is applied to data, MC, and every signal histogram. `null` disables it. |

!!! tip "Why `z_scale` exists"
    Closure usually runs on a fraction of the dataset (the held-out test fold). The Asimov formula gives $Z \propto \sqrt{w}$ in the event weight, so a test fold that holds $1/k$ of the events yields a $Z$ smaller than the full-stats expectation by a factor of $\sqrt{k}$. With `apply_z_scale: true` the closure plot multiplies $Z$ by $\sqrt{k}$ using `k = divisor / len(stage_residues)`, projecting back to what the full dataset would show. Disable it when you want the raw test-fold number, or when `StageSplitProcessor.stage: none` (no fold reduction in play).

!!! tip "How `neff_threshold` works"
    `hist_bins` in `plotting_config` is the **input** binning. With `neff_threshold` enabled, the plotter walks the summed-background histogram right-to-left and merges adjacent bins until the running cluster has $N_{\text{eff},b} \ge$ `neff_threshold`. Only the contiguous range of populated bins (where the background has nonzero content) participates - empty tails on either side keep their original edges, so the visible axis range is unchanged. Any leftover at the leftmost edge of the populated range is folded into the last closed bin. The resulting axis is then applied uniformly to data, MC, and signal histograms, so the S/B and $Z$ panels read off the same merged bins as the main panel.

!!! example "Picking a value"
    A threshold of `10` is a soft lower bound (one bin's $N_{\text{eff},b} \ge 10$ means $\sqrt{N_{\text{eff},b}} \le 32\%$ relative MC-stat uncertainty in that bin). For closure plots that feed analysis-style discriminants, `25` is a more conservative starting point. Increase it when the high-score tail still looks ragged in the $Z$ panel, decrease it when too many bins get merged and the discriminant shape is lost.

!!! note "Effective sample size"
    Effective sample size, computed per bin from the per-event weights of MC events falling in that bin:

    $$
    N_{\text{eff},b} = \frac{\left( \sum_{j \in b} w_j \right)^2}{\sum_{j \in b} w_j^2}
    $$

    If all weights in the bin are equal, $N_{\text{eff},b}$ equals the raw count.

    The weighted sum estimator

    $$
    b_b = \sum_{j \in b} w_j
    $$

    has variance

    $$
    \text{Var}(b_b) = \sum_{j \in b} w_j^2
    $$

    so

    $$
    \frac{\sigma_{b_b}}{b_b} = \frac{1}{\sqrt{N_{\text{eff},b}}}
    $$

    is the relative (fractional) uncertainty on the background prediction in that bin - how well you know the expected rate, not how much actual counts fluctuate.

    For unweighted Poisson, $w_j=1$, $\sum_j w_j=N$, $\sum_j w_j^2 = N$, so $N_\text{eff}=N$ and $\sigma/b = 1 / \sqrt{N}$.

#### Sample datasets

`sample_datasets` is what the closure code uses to **filter the datasets discovered by `PreselectionPhysicsAnalysis`**. Each key is the display name shown in the plot legend, each value is a list of file-basename patterns matched against the discovered datasets. Filtering is on the union of the **values**, so a grouped entry (`ttbar: [ttbar_bb_HF1b1B, ttbar_bb_HF2bNo1B]`) is summed under one legend label; closure warns loudly if any member of a group is missing (the group would otherwise be dropped silently).

```yaml
sample_datasets:
  ttH_cc:  [ttH_cc]
  ttH_bb:  [ttH_bb]
  ttbar:   [ttbar_bb_HF1b1B, ttbar_bb_HF2bNo1B]
```

!!! note "Display name vs class name"
    The keys here are **plot labels** - they do not need to match the training `classes` list. Only `plot_signals` (and the `kwargs` inside `plotting_config`) need real class names. This separation lets you regroup samples for display while keeping the class structure the model was trained with intact.

### `processors`

Same structure as `dataset_config.sources[*].processors` - the parser is shared. The chain runs on each batch of raw ROOT arrays before scoring.

A typical closure chain is:

```yaml
processors:
  start_graph:
    chain:
      - CheckpointProcessor
      - StageSplitProcessor
      - ScaleBranchProcessor
      - SafeCastProcessor

    CheckpointProcessor: {name: input}

    StageSplitProcessor:
      stage:   test          # one of: train, val, test, none
      branch:  eventNumber
      divisor: 10
      splits:
        train: [2, 3, 4, 5, 6, 7, 8, 9]
        val:   [0]
        test:  [1]

    ScaleBranchProcessor:
      scale_dct:
        jet_pt: 1.0e-3       # MeV -> GeV
        jet_e:  1.0e-3
        el_pt:  1.0e-3
        mu_pt:  1.0e-3

    SafeCastProcessor:
      dtype_dct: {}
```

!!! warning "Match the training preprocessing"
    Scaling, casting, and any per-event filters applied at training time must be reproduced here. The model expects branches in the same units and dtypes it was trained on. Use the same `ScaleBranchProcessor.scale_dct` and `SafeCastProcessor.dtype_dct` blocks as in `dataset_config`.

!!! tip "`StageSplitProcessor.stage` drives the fold"
    Set `stage: test` (or `train` / `val`) to keep only that fold's events. The closure code auto-derives `z_scale` from `divisor` and the chosen fold's residue count. Set `stage: none` to keep every event (and skip the $Z$ rescaling).

### `plotting_config`

Dict of discriminant definitions. Each key is a histogram name; the value configures both the histogram and (when the `var_name` matches a registered discriminant) the discriminant computation.

| Key | Default | Description |
|-----|---------|-------------|
| `var_name` | (required) | Discriminant kind. See [Discriminants reference](../evaluation/discriminants/) for the full list of registered names and their formulas. When `var_name` doesn't match a registered discriminant, the entry is still plotted (so you can also histogram raw branches that the preprocessing chain stamps onto the arrays). |
| `hist_bins` | `50` | Number of histogram bins. |
| `hist_range` | (required) | `[min, max]` for the histogram x-axis. |
| `xlabel` | - | x-axis label. |
| `ylabel` | - | y-axis label. |
| `xscale` | `lin` | x-axis scale. `lin` or `log`. |
| `yscale` | `log` | y-axis scale. `lin` or `log`. |
| `ylim` | `null` | `[min, max]` y-axis limits. `null` on either bound auto-scales that side. |
| `xlim` | `null` | `[min, max]` visible x-axis window. Distinct from `hist_range`, which sets the binned domain. |
| `com` | `13.0` | Centre-of-mass energy label in TeV (appears on the plot annotation). |
| `title` | - | Plot title. |
| `mc_only` | `true` | Skip the data overlay panel (closure is MC-only by default). |
| `underflow` | `false` | How content below `hist_range[0]` is drawn. `false` (default) folds it into the first visible bin. `true` keeps it as a separate underflow bin just left of the axis. Either way the events are counted in the main panel and in the S/B and $Z$ panels. |
| `overflow` | `false` | Same as `underflow`, for content above `hist_range[1]`: folded into the last visible bin by default, or shown as a separate overflow bin to the right of the axis when `true`. |
| `kwargs` | `{}` | Discriminant-specific arguments forwarded to the `DiscriminantConfig` constructor. See [Discriminant kwargs](#discriminant-kwargs). |

!!! tip "Several instances of one discriminant"
    To plot the same discriminant kind more than once with different `kwargs` (e.g. one prior-corrected ratio per signal), give each entry a **distinct `plotting_config` key** and set `var_name` to the shared discriminant type. The key is the unique output/histogram name; `var_name` is the type. Each entry is a separate instance:

    ```yaml
    plotting_config:
      pcglr_ttH_cc:
        var_name: prior_corrected_groups_log_ratio
        hist_bins: 50
        hist_range: [-16, -1]
        kwargs: {signal_classes: [ttH_cc], background_classes: *background_classes}
      pcglr_ttH_bb:
        var_name: prior_corrected_groups_log_ratio
        hist_bins: 50
        hist_range: [-16, -1]
        kwargs: {signal_classes: [ttH_bb], background_classes: *background_classes}
    ```

#### Discriminant kwargs

The `kwargs` block is forwarded straight to the discriminant. The most common ones:

| Kwarg | Used by | Description |
|-------|---------|-------------|
| `class_name` | one-vs-rest discriminants | Single signal class name (must match a training class). |
| `signal_classes` | group / prior-corrected / conditional discriminants | List of class names treated as signal. |
| `background_classes` | group / prior-corrected / conditional discriminants | List of class names treated as background. Auto-filled as the complement of `signal_classes` when omitted. |

See the [discriminants reference](../evaluation/discriminants/) for the complete list of discriminant kinds, their kwargs, and their formulas:

- [Binary discriminants](../evaluation/discriminants/#binary-discriminants) for sigmoid-output binary classifiers.
- [Multiclass single-class discriminants](../evaluation/discriminants/#multiclass-discriminants-single-class) (`one_vs_rest_ratio`, `one_vs_rest_log_ratio`).
- [Multiclass group discriminants](../evaluation/discriminants/#multiclass-discriminants-class-groups) (`group_vs_rest_*`, `groups_*`, `prior_corrected_groups_*`, `conditional_signal_probability`).
- [Summary statistics](../evaluation/discriminants/#multiclass-discriminants-summary-statistics) (`top1_probability`, `margin_top2`, `entropy`).

!!! note "Prior-corrected discriminants need MC yields"
    Discriminants whose name contains `prior_corrected` use per-class MC training yields read from the **model** (frozen onto the checkpoint at training time) for each scored source — no external pickle. Closure fails fast before the first event loop if a source carries no yields, or if the trained head is wider than the training `classes` (a `LabelProcessor` `other_label`/offset would otherwise silently pair priors with the wrong class).

### `weight_correction` (closure)

Optional block that turns on the [factorized MC-weight correction](../evaluation/weight_correction.md): closure scores the **composed physical posterior** $\pi(k\mid x) = q(k\mid x)\,\bar w_k(x) / \sum_j q(j\mid x)\,\bar w_j(x)$ instead of the raw classifier posterior. The block's **presence** turns it on — there is no `enabled` flag; omit the block to run the ordinary single-task path. When present, closure builds a multi-task wrapper (raw `dict[task -> logits]`) and wraps it in a `FactorizedPosteriorWrapper` emitting $\log\pi$, so the downstream `MLScoreProcessor` softmax is the exact simplex identity.

| Key | Default | Description |
|-----|---------|-------------|
| `mode` | `full` | `full` composes $q \cdot \bar w$ (floored at $\varepsilon Z_k$); `const_z` is the $\bar w_k \equiv Z_k$ limit $\operatorname{softmax}(z + \log Z)$. |
| `classifier_task` | (required) | Task name of the unweighted $q(k\mid x)$ head. |
| `weight_task` | (required) | Task name of the `mean_weight_regression` head. Needed even for `const_z` to recover the baked $Z_k$. |
| `eps` | `1.0e-4` | Inference floor: $\bar w_k \leftarrow \max(\bar w_k,\ \varepsilon Z_k)$. Must be `> 0`. |
| `standardize_by_z` | `true` | Must match how the weight head was trained. |
| `z_per_class` | `null` | Explicit length-$K$ list. Omit to recover the value baked onto the checkpoint by the training pre-pass. |

!!! warning "Mutually exclusive with focal, and read from `inference_config`"
    A `weight_correction` block and a non-zero `focal_gamma` are rejected together (both rewrite the posterior). Closure resolves this block from the top-level `inference_config`; placing it only under the ONNX export block (`backbone_config.inference`) is silently ignored.

```yaml
weight_correction:
  mode: full
  classifier_task: cls
  weight_task: wreg
  eps: 1.0e-4
  standardize_by_z: true
```

### Putting it together

!!! example "Full closure config for a 1L `ttH_cc` analysis"
    ```yaml
    source_name: 1L_Run2
    task: classification

    num_classes: null            # raw logits out of the wrapper
    ml_mass: null
    weight_field: eventWeight
    extra_branches: [eventNumber]

    sample_datasets:
      ttH_cc:                  [ttH_cc]
      ttH_bb:                  [ttH_bb]
      ttZ_cc:                  [ttZ_cc]
      ttbar_bb_HF1b1B:         [ttbar_bb_HF1b1B]
      ttbar_bb_HF2bNo1B:       [ttbar_bb_HF2bNo1B]
      ttbar_enhanced_HF1c1C:   [ttbar_enhanced_HF1c1C]
      ttbar_enhanced_HF2cNo1C: [ttbar_enhanced_HF2cNo1C]
      ttbar_enhanced_HFlight:  [ttbar_enhanced_HFlight]

    plot_signals: [ttH_cc]
    plot_sb: true
    plot_z: true
    apply_z_scale: true

    signal_classes: &signal_classes [ttH_cc]
    background_classes: &background_classes
      - ttH_bb
      - ttZ_cc
      - ttbar_bb_HF1b1B
      - ttbar_bb_HF2bNo1B
      - ttbar_enhanced_HF1c1C
      - ttbar_enhanced_HF2cNo1C
      - ttbar_enhanced_HFlight

    processors:
      start_graph:
        chain: [CheckpointProcessor, StageSplitProcessor, ScaleBranchProcessor, SafeCastProcessor]
        CheckpointProcessor: {name: input}
        StageSplitProcessor:
          stage:   test
          branch:  eventNumber
          divisor: 10
          splits:
            train: [2, 3, 4, 5, 6, 7, 8, 9]
            val:   [0]
            test:  [1]
        ScaleBranchProcessor:
          scale_dct:
            jet_pt: 1.0e-3
            jet_e:  1.0e-3
            el_pt:  1.0e-3
            mu_pt:  1.0e-3
        SafeCastProcessor:
          dtype_dct: {}

    plotting_config:
      one_vs_rest_log_ratio:
        var_name: one_vs_rest_log_ratio
        hist_bins: 50
        hist_range: [-8, 4]
        xlabel: "One-vs-rest log ratio"
        ylabel: Events
        kwargs:
          class_name: ttH_cc

      prior_corrected_groups_log_ratio:
        var_name: prior_corrected_groups_log_ratio
        hist_bins: 50
        hist_range: [-16, -1]
        xlabel: "Prior-corrected groups log ratio"
        ylabel: Events
        kwargs:
          signal_classes:     *signal_classes
          background_classes: *background_classes

      conditional_signal_probability:
        var_name: conditional_signal_probability
        hist_bins: 50
        hist_range: [0.0, 1.0]
        xlabel: "Conditional signal probability"
        ylabel: Events
        kwargs:
          signal_classes:     *signal_classes
          background_classes: *background_classes
    ```

## `onnx-export`

Export a trained checkpoint as a single-source, single-task ONNX graph (softmax baked in) with [`seesawml onnx-export`](../start/run.md#seesawml-onnx-export), alongside a `<name>_metadata.json` sidecar. The export is deliberately narrow, so the inference config is what selects what gets baked.

What you set:

- **`source_name`** — the one source the graph is conditioned on.
- **`task`** — the one task head to export.
- **`num_classes`** — the class count, so softmax is baked into the graph (an integer, unlike closure which uses `null`).

| Key | Default | Description |
|-----|---------|-------------|
| `source_name` | (required) | Source the graph is conditioned on. Must match a `name` in `dataset_config.sources`. Resolved to a `source_id` and written to the metadata. |
| `source_id` | `null` | Optional id-keyed source index. When `null` it is derived from `source_name`. If set, it must agree with the derived value or the export fails. See the tip below. |
| `task` | (required) | Task head to export. Must match a `name` (or `task_name`) in `tasks_config.tasks`. Its name lands in the metadata as `task_name`. |
| `num_classes` | (required) | Integer class count, so softmax is baked into the graph. |
| `ml_mass` | `null` | Parametric mass hypothesis in GeV baked into the graph. Requires a flat column whose name contains `mlmass` (case-insensitive). `null` disables. |

The sidecar carries the resolved `source_id`, `task_name`, class labels, and the per-class training yields (frozen onto the checkpoint at training time) filtered to your source, so they always match the exported bundle. See [the ONNX metadata reference](../evaluation/onnx.md).

!!! tip "Choosing the source to export"
    `source_id` is optional. When omitted it is derived from `source_name` via the backbone's name-to-id map. If you set both, they must agree or the export fails loudly, which catches a mistyped pair early.

### `weight_correction` (export)

`onnx-export` reads the same `weight_correction` block documented for [closure](#weight_correction-closure). When the block is present, the CLI export emits the composed **physical posterior** $\pi(k\mid x)$ (shape $(B, K)$) rather than the raw classifier probabilities — features-only, with the weight head internal to the graph — and the provenance is recorded in the `_metadata.json` sidecar. The `weight_correction` block takes the [same keys as closure](#weight_correction-closure); there is no extra export-only config key.

!!! note "Signal score (programmatic)"
    A 1-D signal score $\sum_{k\in\text{signal}}\pi(k\mid x)$ (shape $(B, 1)$ — the "sum the signal nodes" discriminant for a cut or limit fit) is **not** a CLI config option; it is produced by constructing the exporter directly:
    ```python
    ONNXExporter(..., output_override="signal_score", signal_mask=[False, True, True, ...])
    ```
    where `signal_mask` is a length-$K$ boolean selector of the signal classes. A CLI export always yields the full `physical_posterior`.

!!! warning "`ml_mass` cannot be combined with `weight_correction` on export"
    The parametric-mass override composed with the deploy graph is untested, so `onnx-export` rejects the pair (closure allows it). Export the composed posterior without `ml_mass`, or the parametric model without the correction.

See the [ONNX weight-correction provenance](../evaluation/onnx.md#weight-correction-provenance) for the metadata fields, and the [MC-weight correction guide](../evaluation/weight_correction.md#setup) for the deploy modules.
