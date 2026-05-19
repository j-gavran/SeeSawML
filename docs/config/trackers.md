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

Each key under `trackers` is a tracker **instance name**. The name is used to label logged metrics (`val_metrics/<name>` or `val_metrics/<name>_<metric>`) and to namespace the plot output directory.

## Common fields

These keys apply to every tracker entry.

| Key | Default | Description |
|-----|---------|-------------|
| `kind` | (required) | Tracker class. Must match a registered `kind` from the [registry table](#registered-tracker-kinds). |
| `task` | first task | Name of the task whose logits feed this tracker. Required only when `tasks_config.tasks` has more than one entry. Must match `tasks_config.tasks[*].name` (or `task_name`). |
| `name` | (instance key) | Optional override for the tracker's display name. Defaults to the YAML instance key. |
| `plot` | `false` | When `true`, the tracker writes plots into `plot_dir/<name>/` at the end of each eval epoch. When `false`, only scalars are logged. |

!!! note "Tracker output goes to the validation logger"
    Trackers see the **eval-stage** batches only (val and test). Training-time metrics live on each `Task` and are logged separately. Use trackers for things you want to monitor but that are too expensive (AUROC scans, significance scans) or too noisy (per-class F1) to compute every training step.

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
| `Significance` | [`SignificanceTrackerTask`](../api/monitoring/tracker_tasks/#seesawml.monitoring.tracker_tasks.SignificanceTrackerTask) | Asimov significance scan and binned $Z$ per signal group. |
| `PerSourceSignificance` | [`PerSourceSignificanceTrackerTask`](../api/monitoring/tracker_tasks/#seesawml.monitoring.tracker_tasks.PerSourceSignificanceTrackerTask) | Same as `Significance`, broken down by source name. |
| `GroupedMulticlassScores` | [`GroupedMulticlassScoresTrackerTask`](../api/monitoring/tracker_tasks/#seesawml.monitoring.tracker_tasks.GroupedMulticlassScoresTrackerTask) | Multiclass score / discriminant / OVR plots for user-defined class groups. Plot-only, emits no scalars. |
| `MoEExpertHistogram` | [`MoEExpertTokenFractionHistogramTrackerTask`](../api/monitoring/tracker_tasks/#seesawml.monitoring.tracker_tasks.MoEExpertTokenFractionHistogramTrackerTask) | Per-expert token fraction histograms for every MoE block. Plot-only. |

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

Asimov significance against a configurable set of **signal groups**. For each group, the tracker computes a single signal score over the listed signal classes and a background score over the listed background classes, then reports:

- `max_<group>` - the highest single-bin Asimov $Z$ from a fine-grained threshold scan,
- `integrated_<group>` - the quadrature sum $\sqrt{\sum_i Z_i^2}$ across `n_bins` equal-width bins of the discriminant.

When `plot: true`, each group gets a two-panel summary plot (scan curve + binned-$Z$ histogram).

### `Significance`

| Key | Default | Description |
|-----|---------|-------------|
| `signal_groups` | (required) | Map of group name to `{signal: [class_names], background: [class_names]}`. Both lists must be non-empty. |
| `classes` | `null` | Class labels for resolving `signal` / `background` class names to indices. Ordered list or `{name: idx}` map. Required when class names are used. |
| `n_classes` | inferred | Number of classes. Inferred from `len(classes)` when omitted. |
| `n_bins` | `10` | Number of equal-width bins for `integrated_<group>`. |
| `weight_scale` | `1.0` | Multiplier applied to per-event `view.w`. Use to project a fractional val / test split up to full-luminosity yields. See the tip below. |

!!! tip "Projecting to full luminosity"
    The Asimov formula scales as $Z \propto \sqrt{w}$ in the event weight, so setting `weight_scale: k` rescales $Z$ by $\sqrt{k}$. Pick `k` from the `StageSplitProcessor` split fraction:

    - `divisor=10, val=[0]` -> val is 1/10 of the data -> `weight_scale: 10.0`
    - `divisor=10, val=[0, 1]` -> val is 2/10 of the data -> `weight_scale: 5.0`
    - `divisor=5, val=[0]` -> val is 1/5 of the data -> `weight_scale: 5.0`

    Update this when you change the split.

### `PerSourceSignificance`

Same configuration as `Significance`. Accumulates and reports per source name: scalars are emitted as `max_<group>_<source>` and `integrated_<group>_<source>`, and plots are suffixed by source name.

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
        n_bins: 10
        weight_scale: 10.0           # val=[0] of divisor=10 -> Z * sqrt(10)
        signal_groups:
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

      moe_expert_histogram:
        kind: MoEExpertHistogram
        plot: true
    ```
