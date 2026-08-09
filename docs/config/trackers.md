# `trackers_config`

Used by: `train`, `validate`, `test`.

A tracker is a per-epoch metric accumulator (and optional plot producer). It receives the same `(logits, view)` tuples as the loss path, but on the validation / test stage only. Trackers do not feed back into the training loss. They exist to log scalars and to produce diagnostic plots.

Each tracker's lifecycle every epoch:

1. `reset()` at the start of the stage,
2. `update(logits, view)` for every batch,
3. `compute()` once at the end to emit scalars,
4. `plot(save_dir, postfix)` if `plot: true`.

## Top-level

!!! example "Tracking classification"
    ```yaml
    trackers:
      my_tracker_name:
        kind: MulticlassAccuracy
        task: classification
        n_classes: 9
        plot: true
    ```

Each key under `trackers` is a tracker **instance name**. It labels the tracker's headline metric (`val_metrics/<name>`) and namespaces the plot output directory. A tracker reporting several metrics logs the others under their own names (`val_metrics/<metric>`), so a metric that already carries the tracker's name in it is not prefixed with it twice.

## Common fields

These keys apply to every tracker entry.

| Key | Default | Description |
|-----|---------|-------------|
| `kind` | (required) | Tracker class. Must match a registered `kind` from the [registry table](#registered-tracker-kinds). |
| `task` | first task | Name of the task whose logits feed this tracker. Required only when `tasks_config.tasks` has more than one entry. Must match `tasks_config.tasks[*].name` (or `task_name`). |
| `name` | (instance key) | Optional override for the tracker's display name. Defaults to the YAML instance key. |
| `plot` | `false` | When `true`, the tracker writes plots into `plot_dir/<name>/` at the end of each eval epoch. When `false`, only scalars are logged. |

!!! note "Tracker output goes to the validation logger"
    Trackers see the **eval-stage** batches only (val and test). Training-time metrics live on each `Task` and are logged separately. Use trackers for things you want to monitor but that are too expensive (AUROC, binned significance) or too noisy (per-class F1) to compute every training step.

!!! tip "Per-tracker plot directory"
    The trainer creates `plot_dir/<tracker name>/` for each tracker that sets `plot: true`. Some trackers also write into sibling directories (`<name>_weighted/`, `multiclass_score/`, `one_vs_rest/`, ...). Those siblings are picked up automatically through each tracker's `extra_save_dirs` hook and uploaded as MLflow artifacts.

## Registered tracker kinds

| `kind` | Class | Use for |
|---|---|---|
| `BinaryROC` | [`BinaryROCTrackerTask`](../api/monitoring/tracker_tasks/#seesawml.monitoring.tracker_tasks.BinaryROCTrackerTask) | Binary AUROC + ROC and 1/FPR-vs-TPR plots. |
| `BinaryConfusionMatrix` | [`BinaryConfusionMatrixTrackerTask`](../api/monitoring/tracker_tasks/#seesawml.monitoring.tracker_tasks.BinaryConfusionMatrixTrackerTask) | Binary confusion matrix at threshold 0.5. |
| `BinaryF1Score` | [`BinaryF1ScoreTrackerTask`](../api/monitoring/tracker_tasks/#seesawml.monitoring.tracker_tasks.BinaryF1ScoreTrackerTask) | Binary F1 at threshold 0.5 (scalar only). |
| `MulticlassAccuracy` | [`MulticlassAccuracyTrackerTask`](../api/monitoring/tracker_tasks/#seesawml.monitoring.tracker_tasks.MulticlassAccuracyTrackerTask) | Top-1 multiclass accuracy. |
| `MulticlassF1Score` | [`MulticlassF1ScoreTrackerTask`](../api/monitoring/tracker_tasks/#seesawml.monitoring.tracker_tasks.MulticlassF1ScoreTrackerTask) | Macro-averaged multiclass F1, optional per-class. |
| `MulticlassAUROC` | [`MulticlassAUROCTrackerTask`](../api/monitoring/tracker_tasks/#seesawml.monitoring.tracker_tasks.MulticlassAUROCTrackerTask) | One-vs-rest multiclass AUROC + score / OVR-ROC plots. |
| `MulticlassConfusionMatrix` | [`MulticlassConfusionMatrixTrackerTask`](../api/monitoring/tracker_tasks/#seesawml.monitoring.tracker_tasks.MulticlassConfusionMatrixTrackerTask) | Multiclass confusion matrix, both unweighted and MC-weighted. |
| `PerSourceMulticlassF1Score` | [`PerSourceMulticlassF1ScoreTrackerTask`](../api/monitoring/tracker_tasks/#seesawml.monitoring.tracker_tasks.PerSourceMulticlassF1ScoreTrackerTask) | Macro F1 broken down by source name. |
| `PerSourceMulticlassAUROC` | [`PerSourceMulticlassAUROCTrackerTask`](../api/monitoring/tracker_tasks/#seesawml.monitoring.tracker_tasks.PerSourceMulticlassAUROCTrackerTask) | OVR AUROC + plots broken down by source name. |
| `PerSourceMulticlassConfusionMatrix` | [`PerSourceMulticlassConfusionMatrixTrackerTask`](../api/monitoring/tracker_tasks/#seesawml.monitoring.tracker_tasks.PerSourceMulticlassConfusionMatrixTrackerTask) | Per-source multiclass confusion matrix (unweighted + weighted). |
| `Significance` | [`SignificanceTrackerTask`](../api/monitoring/tracker_tasks/#seesawml.monitoring.tracker_tasks.SignificanceTrackerTask) | Binned Asimov $Z$ per signal group, with minimum-statistics rebinning. |
| `PerSourceSignificance` | [`PerSourceSignificanceTrackerTask`](../api/monitoring/tracker_tasks/#seesawml.monitoring.tracker_tasks.PerSourceSignificanceTrackerTask) | Same as `Significance`, broken down by source name. |
| `BackgroundRejection` | [`BackgroundRejectionTrackerTask`](../api/monitoring/tracker_tasks/#seesawml.monitoring.tracker_tasks.BackgroundRejectionTrackerTask) | Background rejection at fixed signal efficiency per signal group. |
| `PerSourceBackgroundRejection` | [`PerSourceBackgroundRejectionTrackerTask`](../api/monitoring/tracker_tasks/#seesawml.monitoring.tracker_tasks.PerSourceBackgroundRejectionTrackerTask) | Same as `BackgroundRejection`, broken down by source name. |
| `GroupedMulticlassScores` | [`GroupedMulticlassScoresTrackerTask`](../api/monitoring/tracker_tasks/#seesawml.monitoring.tracker_tasks.GroupedMulticlassScoresTrackerTask) | Multiclass score / discriminant / OVR plots for user-defined class groups. Plot-only, emits no scalars. |
| `MoEExpertHistogram` | [`MoEExpertTokenFractionHistogramTrackerTask`](../api/monitoring/tracker_tasks/#seesawml.monitoring.tracker_tasks.MoEExpertTokenFractionHistogramTrackerTask) | Per-expert token fraction histograms for every MoE block. Plot-only. |
| `predicted_weight` | [`PredictedWeightTrackerTask`](../api/monitoring/weight_regression_trackers/#seesawml.monitoring.weight_regression_trackers.PredictedWeightTrackerTask) | Distribution and closure monitoring of a weight head's conditional-mean prediction, split per source. Binds to either weight head. |
| `composed_significance` | [`ComposedSignificanceTrackerTask`](../api/monitoring/weight_regression_trackers/#seesawml.monitoring.weight_regression_trackers.ComposedSignificanceTrackerTask) | Binned Asimov $Z$ of the **composed** physical posterior $\pi \propto \bar w \cdot q$ — what the `InferenceWrapper` deploys. Use it as the checkpoint monitor for MC-weighted models. |
| `per_source_composed_significance` | [`PerSourceComposedSignificanceTrackerTask`](../api/monitoring/weight_regression_trackers/#seesawml.monitoring.weight_regression_trackers.PerSourceComposedSignificanceTrackerTask) | The same composed $Z$, computed and plotted per source name. |

!!! note "Per-source variants"
    The `PerSource*` trackers key their internal accumulators on `view.source_name` (falling back to `source_<id>` when no name is set). They rely on each per-source dataloader yielding batches homogeneous in `source_name`, which is the default behaviour of the data module. Sources that share a `source_id` (shared id-keyed parameters) still get distinct logging keys when they have different names.

## Binary classification trackers

Used when the task emits a single logit (`n_classes < 2` in a `classification` task). All three apply `sigmoid` to the logit internally.

### `BinaryROC`

| Key | Default | Description |
|-----|---------|-------------|
| (no extra fields) | | Always logs `auroc`. When `plot: true`, writes a ROC curve and a $1/\text{FPR}$ vs $\text{TPR}$ background-rejection curve. |

### `BinaryConfusionMatrix`

| Key | Default | Description |
|-----|---------|-------------|
| `sig_label` | `1` | Class index treated as signal in plot annotations. |
| `bkg_label` | `0` | Class index treated as background in plot annotations. |

Logs `accuracy` = `(TP + TN) / total`. The plot is a $2 \times 2$ matrix at threshold 0.5.

### `BinaryF1Score`

Logs `f1` at threshold 0.5. No extra fields, no plot.

## Multiclass classification trackers

Most multiclass trackers accept the same class-list field. The class list can be either an ordered name list (`[ttH_cc, ttH_bb, ...]`) or an explicit `{name: index}` mapping. When absent, classes are auto-labelled `class_0`, `class_1`, ...

| Key | Default | Description |
|-----|---------|-------------|
| `n_classes` | (required) | Number of output classes. Must equal `tasks_config.tasks[classification].n_classes`. |
| `classes` | `null` | Class labels for log keys and plot axes. Ordered list or `{name: idx}` map. |

### `MulticlassAccuracy`

Logs `accuracy` (top-1). No extra fields, no plot.

### `MulticlassF1Score`

| Key | Default | Description |
|-----|---------|-------------|
| `average` | `macro` | Averaging mode for the scalar F1. One of `macro`, `micro`, `weighted`. |
| `per_class` | `false` | When `true`, additionally logs `f1_<class_name>` for every class. |

### `MulticlassAUROC`

Logs `auroc` (macro-averaged OVR). When `plot: true`, additionally writes:

- one-vs-rest ROC curves into `plot_dir/<name>/`,
- per-class score histograms into a sibling `multiclass_score/` directory,
- one-vs-rest score histograms into a sibling `one_vs_rest/` directory.

The sibling directories are picked up automatically and uploaded with the main artifact set.

### `MulticlassConfusionMatrix`

Logs `accuracy` (matrix trace / total). When `plot: true`, writes both an **unweighted** matrix (counts per cell) and a **weighted** matrix (sum of `view.w` per cell, into a sibling `multiclass_confmat_weighted/` directory) so cells reflect physical yield. Negative-weight NLO events can contribute negatively to the weighted matrix.

!!! tip "Weighted matrix needs MC weights"
    The weighted matrix appears only when `view.w` is present in the batch. That requires the dataset's `WeightsProcessor` to be active. If it is missing, only the unweighted matrix is written and the tracker logs no warning.

## Per-source variants

| `kind` | Logs | Extra plots |
|---|---|---|
| `PerSourceMulticlassF1Score` | `f1_<source>` per source, optional `f1_<class>_<source>` when `per_class: true`. | none |
| `PerSourceMulticlassAUROC` | `auroc_<source>` per source. | Same as `MulticlassAUROC` but suffixed by source name. Sibling directories: `per_source_multiclass_score/`, `per_source_one_vs_rest/`. |
| `PerSourceMulticlassConfusionMatrix` | `accuracy_<source>` per source. | Unweighted matrices per source. When `view.w` is present, weighted matrices into sibling `per_source_multiclass_confmat_weighted/`. |

These accept the same `n_classes` / `classes` fields as the all-events variants, plus the F1 tracker accepts `average` and `per_class`.

## Significance

Asimov significance against a configurable set of **signal groups**. For each group, the tracker computes a single signal score over the listed signal classes, bins it on an equal-population quantile grid, and reports `integrated_<group>` — the quadrature sum $\sqrt{\sum_i Z_i^2}$ of the per-bin Asimov $Z$.

When `plot: true`, each group gets a two-page summary PDF of the per-bin $Z$ with the integrated $Z$ overlaid: one page with a linear $y$-axis and one with a log $y$-axis.

### Asimov formula

Each bin's significance uses the asymptotic profile-likelihood formula:

$$
Z = \sqrt{2 \left[ (s + b) \ln\left(1 + \frac{s}{b}\right) - s \right]}
$$

where $s$ is the weighted signal yield and $b$ is the weighted background yield in that bin. $Z$ can be read as the number of standard deviations by which the data would deviate from the background-only hypothesis if signal is present at the expected rate. $Z = 5$ corresponds to a p-value of approximately $3 \times 10^{-7}$, the conventional discovery threshold in particle physics.

Edge cases handled automatically:

- **$b \leq 0$:** returns $Z = 0$. Removing all background is unphysical and would naively give infinite significance.
- **$s < 0$:** clips to $s = 0$. Negative signal yields can occur from negative MC weights in NLO generators such as MC@NLO.

### Signal score

The signal score for each event is the sum of softmax probabilities over all signal classes in the group:

$$
\text{score} = \sum_{i \in \text{signal}} P_i
$$

This gives a single value in $[0, 1]$ representing how signal-like an event is. Only classes listed under `signal` or `background` in the group contribute — events from other classes are excluded when computing that group's significance.

!!! note "Minimum-statistics rebinning"
    The score is first histogrammed on a fine `n_bins` quantile grid, then adjacent bins are merged until each surviving bin satisfies the requested floors. `neff_threshold` requires a minimum background effective sample size $N_\text{eff} = (\sum w)^2 / \sum w^2$, and `sb_threshold` requires a minimum signal+background yield. Both criteria are evaluated on the **unscaled** weights, so `neff_threshold` counts effective events and `sb_threshold` counts nominal MC events, independent of `weight_scale`. This keeps the signal-rich tail from being dominated by one or two near-empty bins. Set both to `null` to keep the quantile grid without further merging.

### `Significance`

| Key | Default | Description |
|-----|---------|-------------|
| `signal_groups` | (required) | Map of group name to `{signal: [class_names], background: [class_names]}`. Both lists must be non-empty. |
| `classes` | `null` | Class labels for resolving `signal` / `background` class names to indices. Ordered list or `{name: idx}` map. Required when class names are used. |
| `n_classes` | inferred | Number of classes. Inferred from `len(classes)` when omitted. |
| `n_bins` | `50` | Requested number of equal-population score-quantile bins in the fine pre-merge grid. |
| `neff_threshold` | `null` | Minimum background $N_\text{eff}$ per bin. Scale-invariant. |
| `sb_threshold` | `null` | Minimum signal+background yield per bin, in nominal MC events. |
| `weight_scale` | `1.0` | Factor applied to the per-bin yields entering the Asimov formula. Use to project a fractional val / test split up to full-luminosity yields. See the tip below. |

!!! tip "Projecting to full luminosity"
    The Asimov formula scales as $Z \propto \sqrt{w}$ in the event weight, so setting `weight_scale: k` rescales $Z$ by $\sqrt{k}$. Pick `k` from the `StageSplitProcessor` split fraction:

    - `divisor=10, val=[0]` -> val is 1/10 of the data -> `weight_scale: 10.0`
    - `divisor=10, val=[0, 1]` -> val is 2/10 of the data -> `weight_scale: 5.0`
    - `divisor=5, val=[0]` -> val is 1/5 of the data -> `weight_scale: 5.0`

    Update this when you change the split.

### `PerSourceSignificance`

Same configuration as `Significance`. Accumulates and reports per source name: scalars are emitted as `integrated_<group>_<source>`, and plots are suffixed by source name.

### MC weights

All significance calculations use MC event weights from `view.w` (populated by `WeightsProcessor`). The weighted sum $s = \sum w_i$ represents the expected number of events in the analysis region, normalised to the target luminosity — for example, training on Run 2 data scaled to 140 fb$^{-1}$ gives significance at that luminosity. The `weight_scale` field lets you project a fractional validation split back up to full-sample yields without re-running on all data.

## Background rejection

Background rejection $1 / \varepsilon_\text{bkg}$ at fixed signal-efficiency working points, for the same **signal groups** as the significance trackers. Events are restricted to the declared signal and background classes, and the efficiencies are unweighted event fractions, so `weight_scale` does not apply. Each group emits `rej_eff<NN>_<group>` (for `NN` in 30, 50, 70, 85) and, when `plot: true`, a rejection-vs-efficiency curve.

### `BackgroundRejection`

| Key | Default | Description |
|-----|---------|-------------|
| `signal_groups` | (required) | Same schema as `Significance`. Reuse a YAML anchor to share the definition. |
| `classes` | `null` | Class labels for resolving class names to indices. |
| `n_classes` | inferred | Number of classes. Inferred from `len(classes)` when omitted. |

### `PerSourceBackgroundRejection`

Same configuration as `BackgroundRejection`. Scalars are emitted as `rej_eff<NN>_<group>_<source>`, and plots are suffixed by source name. A group whose events are a single class for a given source (only signal or only background) is skipped for that source.

## Plot-only diagnostics

These trackers emit plots but no scalars (their `compute()` returns `{}`).

### `GroupedMulticlassScores`

For each user-defined **signal group** (a list of class names treated as signal versus all other classes as background), writes:

- a grouped score histogram and discriminant,
- a one-vs-rest score histogram per group,
- a one-vs-rest ROC per group,
- a one-vs-rest discriminant per group.

| Key | Default | Description |
|-----|---------|-------------|
| `signal_groups` | (required) | Map of group name to a list of class names treated as signal. Other classes form the background. |
| `classes` | `null` | Class labels for resolving group members to indices. Ordered list or `{name: idx}` map. |
| `n_classes` | inferred | Number of classes. Inferred from `len(classes)` when omitted. |
| `nbins` | `100` | Histogram bin count for the score and discriminant plots. |

!!! note "Only emits when `plot: true`"
    The tracker skips accumulation entirely when `plot: false`, so leaving it disabled costs nothing.

### `MoEExpertHistogram`

Plots per-expert token-fraction histograms for every `MoEFFN` block in the model. Useful for diagnosing expert collapse, mode coverage, and per-source / per-modality routing behaviour. The tracker reads expert utilisation buffers directly off the backbone via the trainer's `bind_model` / `bind_modality_names` hooks, so it does not need access to `logits` or `view`.

| Key | Default | Description |
|-----|---------|-------------|
| (no extra fields) | | Reads utilisation directly from the backbone. Only meaningful when at least one `MoEFFN` block is present. |

!!! note "Includes a per-source / per-modality breakdown"
    The plot shows both global per-expert usage and a per-source / per-modality breakdown. The source / modality axes are labelled with the backbone's `source_names` and the modality-id-to-name map supplied by the data module.

### `composed_significance`

The [`Significance`](#significance) machinery applied to the **composed physical posterior**: per batch it removes the classifier's class-weight tilt, multiplies in the weight head's conditional means with the composition floor, and softmaxes — exactly the `InferenceWrapper` composition. Checkpoint selection on this metric therefore ranks what deploys.

| Key | Default | Description |
|-----|---------|-------------|
| `task` | `classification` | The $q(k\mid x)$ head. |
| `weight_task` | `weight_reg` | `task_name` of the bound `mean_weight_regression` or `mdn_weight_regression` task. |
| `composition_eps` | `1.0e-4` | Floor factor, matching the wrapper's `composition_eps`. |
| (rest) | | As for [`Significance`](#significance): `classes`, `signal_groups`, `n_bins`, `neff_threshold`, `sb_threshold`, `weight_scale`, `plot`. |

Extra scalar: `floored_fraction` -- the fraction of (event, class) cells whose predicted mean hit the composition floor.

### `per_source_composed_significance`

The same composition, sliced by source name. Emits `integrated_<group>_<source>` and one plot per source, plus the shared `floored_fraction`. Takes the same keys as [`composed_significance`](#composed_significance).

### `predicted_weight`

Monitors a weight head's realized-class conditional mean, before the composition floor,
split per source. When the head exposes $Z_{sk}$, the spread, $R^2$, and histogram
scalars use the standardized $\bar w/Z_{sk}$; physical-unit means and closure gaps stay
unscaled.

The plots per source are the binned conditional-mean closure and a closure summary
comparing $\langle\bar w\rangle_k/\langle w\rangle_k$ with 1. In MDN mode an additional
PDF shows the PIT histogram and per-class predicted-vs-observed densities in
$t=\operatorname{asinh}(w/\lambda_{sk})$.

| Key | Default | Description |
|-----|---------|-------------|
| `classes` | `null` | Class labels for the per-class page. Ordered list or `{name: idx}` map. |
| `n_classes` | inferred | Number of classes. Inferred from `len(classes)` when omitted. |
| `n_bins` | `60` | Number of fixed standardized prediction/target and calibration bins. |
| `bin_range` | `[0.0, 2.0]` | Finite increasing range for the standardized fixed histograms. Underflow and overflow are accumulated into the edge bins. |
| `n_sources` | `1` | Fixed source-row capacity; resolved from the bound source-name map before the first batch. A source index outside the bound axis raises at update time (growing there would desynchronize DDP state shapes). |
| `n_pit_bins` | `25` | Fixed PIT bin count for MDN diagnostics. |
| `n_density_bins` | `80` | Fixed transformed-space density grid size for MDN diagnostics. |
| `density_range` | `[-8.0, 8.0]` | Finite increasing $t$ range for the MDN target histogram and predicted-density grid. |

Per source, the tracker logs the inclusive `pred_mean`, `pred_std`, and `target_mean`;
per class the predicted/observed means, closure ratio, gaps and pulls, `pred_spread_*`,
and epoch-level `r2_*`; `r2_global`; and the worst-class summaries (`max_closure_gap`,
`max_abs_closure_pull`, ...). A head that exposes a conditional variance additionally
gets `modeled_variance_*`, and the MDN adds `pit_chi2_*` and `max_pit_chi2`.

Near-zero $R^2$ can still be consistent with a correct conditional mean, so aggregate
closure is the primary check.

## Putting it together

!!! example "Classification trackers for a 9-class multi-source training"
    ```yaml
    classes: &classes
      - ttH_cc
      - ttH_bb
      - ttZ_cc
      - ttZ_bb
      - ttbar_bb_HF1b1B
      - ttbar_bb_HF2bNo1B
      - ttbar_enhanced_HF1c1C
      - ttbar_enhanced_HF2cNo1C
      - ttbar_enhanced_HFlight

    trackers:
      multiclass_accuracy:
        kind: MulticlassAccuracy
        n_classes: 9
        task: classification

      multiclass_auroc:
        kind: MulticlassAUROC
        n_classes: 9
        plot: true
        classes: *classes
        task: classification

      multiclass_confmat:
        kind: MulticlassConfusionMatrix
        n_classes: 9
        plot: true
        classes: *classes
        task: classification

      per_source_multiclass_auroc:
        kind: PerSourceMulticlassAUROC
        n_classes: 9
        plot: true
        classes: *classes
        task: classification

      per_source_multiclass_f1:
        kind: PerSourceMulticlassF1Score
        n_classes: 9
        classes: *classes
        per_class: true
        task: classification

      per_source_multiclass_confmat:
        kind: PerSourceMulticlassConfusionMatrix
        n_classes: 9
        plot: true
        classes: *classes
        task: classification

      per_source_significance:
        kind: PerSourceSignificance
        classes: *classes
        plot: true
        task: classification
        n_bins: 50
        neff_threshold: 10.0
        sb_threshold: 2.0
        weight_scale: 10.0           # val=[0] of divisor=10 -> Z * sqrt(10)
        signal_groups: &signal_groups
          ttH_cc:
            signal: [ttH_cc]
            background:
              - ttH_bb
              - ttZ_cc
              - ttZ_bb
              - ttbar_bb_HF1b1B
              - ttbar_bb_HF2bNo1B
              - ttbar_enhanced_HF1c1C
              - ttbar_enhanced_HF2cNo1C
              - ttbar_enhanced_HFlight

      per_source_background_rejection:
        kind: PerSourceBackgroundRejection
        classes: *classes
        plot: true
        task: classification
        signal_groups: *signal_groups

      moe_expert_histogram:
        kind: MoEExpertHistogram
        plot: true
    ```
