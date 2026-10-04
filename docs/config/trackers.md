# `trackers_config`

A tracker is a per-epoch metric accumulator (and optional plot producer). It receives the same `(logits, view)` tuples as the loss path, but on the validation / test stage only. Trackers do not feed back into the training loss. They exist to log scalars and to produce diagnostic plots.

Each tracker's lifecycle every epoch:

1. `reset()` at the start of the stage,
2. `update(logits, view)` for every batch,
3. `compute()` once at the end to emit scalars,
4. `plot(save_dir, postfix)` if `plot: true`.

## Top-Level

!!! example "Tracking classification"
    ```yaml
    trackers:
      my_tracker_name:
        kind: MulticlassAccuracy
        task: classification
        n_classes: 9
        plot: true
    ```

Each key under `trackers` is a tracker class name. It labels the tracker's metric (`val_metrics/<name>`) and the plot output directory. A tracker reporting several metrics logs the others under their own names (`val_metrics/<metric>`), so a metric that already carries the tracker's name in it is not prefixed with it twice.

## Composed Model Outputs

The `composition` block names the classifier and the weight head that correct it. A tracker opts in
with `remove_priors: true`. It then reads the composed posterior (classifier times weight head, what
the ONNX graph returns) instead of the classifier output, and the class yields are removed from its
scores. The other trackers read the classifier alone, and the loss is unchanged.

| Key | Default | Description |
|-----|---------|-------------|
| `task` | `classification` | The classifier. |
| `weight_task` | (required) | The weight head, its `task_name`. |
| `composition_eps` | `1.0e-4` | Floor of the predicted mean, as in `backbone_config.inference`. |

`remove_priors` works on `MulticlassConfusionMatrix`, `MulticlassAUROC`, `BackgroundRejection` and
`BinaryROC`. For the significance, use `composed_significance`,
which keeps the yields, because the significance needs the physical mix of the backgrounds.

!!! example "One tracker on the classifier, one corrected"
    ```yaml
    composition:
      task: classification
      weight_task: weight_reg

    trackers:
      background_rejection:
        kind: BackgroundRejection
        task: classification
        signal_groups: *signal_groups
      background_rejection_corrected:
        kind: BackgroundRejection
        task: classification
        signal_groups: *signal_groups
        remove_priors: true
    ```

## Event Weights

`BinaryROC`, `MulticlassAUROC`, `BackgroundRejection` and their per-source kinds count events by
default. With `weighted: true` they count every event with its MC weight `w`, signed weights
included, and the ROC curve, the AUROC and the rejection then describe the weighted yields.

With negative weights the ROC curve can step back. The AUROC is then the weighted share of the
(signal, background) pairs in the right order, and the rejection at a signal efficiency comes from
the first cut that reaches it.

## Common Fields

These keys apply to every tracker entry.

| Key | Default | Description |
|-----|---------|-------------|
| `kind` | (required) | Tracker class. |
| `task` | first task | Name of the task whose logits feed this tracker. Required only when `tasks_config.tasks` has more than one entry. See the warning below for which name to write. |
| `name` | (instance key) | Optional override for the tracker's display name. Defaults to the YAML instance key. |
| `plot` | `false` | When `true`, the tracker writes plots into `plot_dir/<name>/` at the end of each eval epoch. When `false`, only scalars are logged. |
| `remove_priors` | `false` | Read the classifier corrected by the weight head, with the class yields removed. Needs the [`composition`](#composed-model-outputs) block. |

!!! warning "A task with a `task_name` answers only to that name"
    The `task_name` of a task replaces its `name`. Write the `task_name` in `task` when the task has one, and the `name` of the kind when it does not. The other string stops the run with an error that lists the names of the tasks. A weight head with `task_name: weight_reg` therefore takes `task: weight_reg`, not `task: mean_weight_regression`.

!!! note "Tracker output goes to the validation logger"
    Trackers see the eval-stage batches only (val and test). Training-time metrics live on each `Task` and are logged separately. Use trackers for things you want to monitor but that are too expensive (AUROC, binned significance) or too noisy (per-class F1) to compute every training step.

!!! tip "Per-tracker plot directory"
    The trainer creates `plot_dir/<tracker name>/` for each tracker that sets `plot: true`. Some trackers also write into sibling directories (`<name>_weighted/`, `multiclass_score/`, `one_vs_rest/`, ...). Those siblings are picked up automatically through each tracker's `extra_save_dirs` hook and uploaded as MLflow artifacts.

## Registered Tracker Kinds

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
| `predicted_weight` | [`PredictedWeightTrackerTask`](../api/monitoring/weight_regression_trackers/#seesawml.monitoring.weight_regression_trackers.PredictedWeightTrackerTask) | Distribution and closure monitoring of a weight head's conditional-mean prediction, split per source.   |
| `composed_significance` | [`ComposedSignificanceTrackerTask`](../api/monitoring/weight_regression_trackers/#seesawml.monitoring.weight_regression_trackers.ComposedSignificanceTrackerTask) | Binned Asimov $Z$ of the composed physical posterior $\pi \propto \bar w \cdot q$. Use it as the checkpoint monitor for MC-weighted models. |
| `per_source_composed_significance` | [`PerSourceComposedSignificanceTrackerTask`](../api/monitoring/weight_regression_trackers/#seesawml.monitoring.weight_regression_trackers.PerSourceComposedSignificanceTrackerTask) | The same composed $Z$, computed and plotted per source name. |

!!! note "Per-source variants"
    The `PerSource*` trackers key their internal accumulators on `view.source_name` (falling back to `source_<id>` when no name is set). They rely on each per-source dataloader yielding batches in `source_name`, which is the default behaviour of the data module. Sources that share a `source_id` (shared id-keyed parameters) still get distinct logging keys when they have different names.

!!! note "Signal-efficiency working points"
    `BackgroundRejection` and `PerSourceBackgroundRejection` report how strongly the model rejects the background at a signal efficiency you fix in advance. Set the points with `working_points`, as a list of fractions between 0 and 1. Leave the key out to keep the default `[0.3, 0.5, 0.7, 0.85]`.

    Each point becomes one scalar named `rej_eff<percent>_<group>`, so `working_points: [0.5, 0.995]` logs `rej_eff50_<group>` and `rej_eff99p5_<group>`.

    The rejection ROC uses the two-class score `p_S / (p_S + p_B)` from the ParT paper ([arXiv:2202.03772](https://arxiv.org/abs/2202.03772)). Classes outside the group do not enter the score.

## Putting It Together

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
