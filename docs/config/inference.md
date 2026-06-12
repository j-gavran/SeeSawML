# `inference_config`

Used by: `closure`, `onnx-export`. Optional - omit from `defaults` if neither command is needed.

The inference config drives **post-training scoring**. Most commonly that means the `seesawml closure` workflow: take a trained checkpoint, run it over a chosen source's ROOT files, fill histograms of one or more discriminants, and produce a closure PDF (with optional signal-vs-background and significance overlays). The same block is also consumed by `seesawml onnx-export` to bake the inference graph (with softmax) for deployment.

## How `closure` uses the config

The closure command stitches several pieces together end-to-end. Reading the source ([`seesawml.inference.closure`](../api/inference/closure/#seesawml.inference.closure)) confirms the flow:

1. **Load the checkpoint.** `backbone_config.checkpoint.load` resolves to a `.ckpt`. The `UnifiedLightningModule` is reconstructed and its `model_conf` is read off the checkpoint's hyperparameters.
2. **Resolve the inference shape.** The block under `backbone_config.inference` (used by ONNX export) is overlaid by `inference_config`, then parsed into an [`InferenceConfig`](../api/inference/wrapper/#seesawml.inference.wrapper.InferenceConfig). Setting `inference_config.num_classes: null` keeps the wrapper emitting **raw logits** so the discriminant code can apply softmax cleanly.
3. **Wrap the backbone.** [`InferenceWrapper`](../api/inference/wrapper/#seesawml.inference.wrapper.InferenceWrapper) presents a single-source, single-task forward. A varlen-trained backbone is patched to the dense SDP path (`swap_varlen_to_dense_sdp`) because the closure pipeline feeds dense `(B, N, F)` tensors. If `ml_mass` is set, the wrapper is further wrapped in `FixedMlMassInferenceWrapper` so the parametric-mass column is overridden batch-by-batch.
4. **Pick the source.** `source_name` looks up the dataset entry in `dataset_config.sources`. The source's `collate.layout` **must** be `padding` (closure does not run on varlen). The source's `collate.sort_by_variable` is mirrored so the closure-time per-event particle sort matches training.
5. **Build the preprocessing graph.** The `processors` block under `inference_config` is parsed exactly like a training source's processors block. Typical chain: `CheckpointProcessor -> StageSplitProcessor -> ScaleBranchProcessor -> SafeCastProcessor`. The fold selected by `StageSplitProcessor.stage` is what gets scored.
6. **Score and histogram.** The tail attaches an `MLScoreProcessor` (which calls the model via an `InferenceServer` over IPC), a `DiscriminantArraysSaver`, the closure histogram processor, and a final `CheckpointProcessor`. Each entry in `plotting_config` whose `var_name` matches a known discriminant from [the discriminants reference](../evaluation/discriminants/) is computed and histogrammed.
7. **Plot.** Per-dataset histograms are merged via `ActMerger`, then `MergedHistsPlotter.multi_plot` renders one PDF page per discriminant. `plot_signals` / `plot_sb` / `plot_z` enable signal-vs-background and significance overlays.

The result lands under `signal_closure/<run_name>/` together with a `closure_yields.txt` table. The temporary analysis YAML and per-source hist pickles are cleaned up after the run.

## How `onnx-export` uses the config

`seesawml onnx-export` reads the same block to bake a single-source, single-task inference graph (with softmax) plus a `_metadata.json` sidecar. The export is deliberately narrow, so the inference config is what selects what gets baked:

- **`source_name`** picks the one source the graph is conditioned on. It is resolved to a `source_id` (the value the model was conditioned on at training), and both land in the metadata.
- **`task`** picks the one task head that is exported. Its name lands in the metadata as `task_name`.
- **`num_classes`** must be an integer so softmax is baked into the graph (closure leaves this `null` for raw logits).
- The per-class **training yields** frozen into the checkpoint are filtered to `source_name` and written to the metadata, so they always match the exported bundle.

See [the ONNX metadata reference](../evaluation/onnx.md) for the exact field list and an example sidecar.

!!! tip "Choosing the source to export"
    `source_id` is optional in the inference block. When omitted it is derived from `source_name` via the backbone's name-to-id map. If you set both, they must agree or the export fails loudly, which catches a mistyped pair early.

## Top-level

| Key | Default | Description |
|-----|---------|-------------|
| `source_name` | (required) | Source to run inference on. Must match a `name` in `dataset_config.sources`. Used for unambiguous lookup (`source_id` can be shared across sources, `source_name` cannot). |
| `source_id` | `null` | Optional id-keyed source index. When `null` it is derived from `source_name`. If set, it must agree with the derived value or the run fails. Only `onnx-export` writes it to the metadata. |
| `task` | (required) | Task name. Must match a `name` (or `task_name`) in `tasks_config.tasks`. |
| `num_classes` | (required) | `null` returns raw logits (correct for closure - the discriminant code applies softmax). An integer `N` bakes softmax into the wrapper, which is what ONNX export wants. |
| `ml_mass` | `null` | Parametric mass hypothesis in GeV. When set, the wrapper overrides the flat `mlmass` column on every event so the model is evaluated at this fixed hypothesis. The configured flat modalities must include a column whose name contains `mlmass` (case-insensitive). `null` disables. |
| `weight_field` | `eventWeight` | Branch name of the event weight used for histogram fills and the integrated significance computation. |
| `extra_branches` | `[]` | Additional branches the ROOT dataloader must read beyond what the model itself needs. Typical: `[eventNumber]` so `StageSplitProcessor` has the field it splits on. |
| `dataloader_overrides` | `null` | Optional block that retunes the closure dataloader (and the matching `InferenceServer` worker count) without editing the shared dataset config. See [Dataloader overrides](#dataloader-overrides). |

## Dataloader overrides

`dataloader_overrides` is an optional block that patches the dataloader settings closure inherits from the chosen source's `data:` defaults in `dataset_config`. It is the closure-side counterpart to the dataset config's [preprocessing overrides](dataset.md#preprocessing-overrides).

| Key | Patches |
|-----|---------|
| `num_workers` | DataLoader worker processes and the matching `InferenceServer` worker count. |
| `step_size` | Events per read step from disk (uproot iterate chunk size). |
| `prefetch_factor` | Batches to prefetch per worker. |
| `pin_memory` | Pin host memory in the DataLoader. |
| `multiprocessing_context` | Worker start method (e.g. `forkserver`, `spawn`). Shared by the DataLoader and the `InferenceServer`. |

Unknown keys are rejected. Omitted keys fall back to the source's `data:` value. The block is read only by `closure`. `onnx-export` ignores it.

## Plot controls

The closure command produces one PDF page per `plotting_config` entry, optionally overlaid with signal-vs-background ratios and significance curves.

| Key | Default | Description |
|-----|---------|-------------|
| `sample_datasets` | (required) | Dict mapping plot-legend name to list of file-basename patterns. Restricts which discovered ROOT datasets show up in the plot. See [Sample datasets](#sample-datasets). |
| `plot_signals` | `null` | List of class names treated as **signal** in the S/B and significance overlays. Each name must come from the training `classes` list, **not** from `sample_datasets`. |
| `plot_sb` | `false` | Render the signal-over-background panel under each discriminant. Requires `plot_signals`. |
| `plot_z` | `false` | Render the per-bin and integrated Asimov significance panel. Requires `plot_signals`. |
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

### Sample datasets

`sample_datasets` is what the closure code uses to **filter the datasets discovered by `PreselectionPhysicsAnalysis`**. Each key is the display name shown in the plot legend, each value is a list of file-basename patterns matched against the discovered datasets.

```yaml
sample_datasets:
  ttH_cc:  [ttH_cc]
  ttH_bb:  [ttH_bb]
  ttbar:   [ttbar_bb_HF1b1B, ttbar_bb_HF2bNo1B]
```

!!! note "Display name vs class name"
    The keys here are **plot labels** - they do not need to match the training `classes` list. Only `plot_signals` (and the `kwargs` inside `plotting_config`) need real class names. This separation lets you regroup samples for display while keeping the class structure the model was trained with intact.

## `processors`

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

## `plotting_config`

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
| `com` | `13.0` | Centre-of-mass energy label in TeV (appears on the plot annotation). |
| `title` | - | Plot title. |
| `mc_only` | `true` | Skip the data overlay panel (closure is MC-only by default). |
| `underflow` | `false` | Clamp values below `hist_range[0]` into the first bin instead of dropping them. |
| `overflow` | `false` | Clamp values above `hist_range[1]` into the last bin. |
| `kwargs` | `{}` | Discriminant-specific arguments forwarded to the `DiscriminantConfig` constructor. See [Discriminant kwargs](#discriminant-kwargs). |

### Discriminant kwargs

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

!!! note "Prior-corrected discriminants need MC weights"
    Discriminants whose name contains `prior_corrected` read per-class MC weight sums from the pickle produced by `seesawml weights --mc` for the chosen source. Running closure with one of these in `plotting_config` requires that pickle to exist. The closure command raises with a clear error if it's missing.

## Putting it together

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
