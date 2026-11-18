# `trackers_config`

A tracker is a per-epoch metric accumulator (and optional plot producer). It receives the same `(logits, view)` tuples as the loss path, but on the validation / test stage only. Trackers do not feed back into the training loss. They exist to log scalars and to produce diagnostic plots.

Each tracker's lifecycle every epoch:

1. `reset()` at the start of the stage,
2. `update(logits, view)` for every batch,
3. `compute()` once at the end to emit scalars,
4. `plot(save_dir, postfix)` if `plot: true`.

Trackers that need every event at `compute()`, such as the ROC, AUROC and significance trackers, keep the scores of the
whole stage. `update` copies each batch to the CPU, so a large validation set uses RAM instead of filling the GPU.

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
the ONNX graph returns) instead of the classifier output. The other trackers read the classifier
alone, and the loss is unchanged.

| Key | Default | Description |
|-----|---------|-------------|
| `task` | `classification` | The classifier. |
| `weight_task` | (required) | The weight head, its `task_name`. |
| `composition_eps` | `1.0e-4` | Floor of the predicted mean, as in `backbone_config.inference`. |

`remove_priors` works on `MulticlassConfusionMatrix`, `MulticlassAUROC`, `BackgroundRejection` and
`BinaryROC`, which remove the class yields from the scores. It also works on `Significance`,
`LogRatioLinearity` and `LogRatioReweighting`, which keep the yields: the binned $Z$ needs the
physical mix of the backgrounds, and the [log-ratio tests](#log-ratio-tests) test the yields too.

The per-source versions `PerSourceMulticlassConfusionMatrix`, `PerSourceMulticlassAUROC` and
`PerSourceBackgroundRejection` take `remove_priors` too. Each source then removes its own class yields,
because the sources hold the classes in different shares (for example the analysis channels). A source
without a positive yield for every class gets no metric, with a warning. `PerSourceSignificance`
takes `remove_priors` too, and keeps the yields of each source.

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
| `remove_priors` | `false` | Read the classifier corrected by the weight head. Needs the [`composition`](#composed-model-outputs) block, which also says which trackers remove the class yields. |
| `on_epoch_end` | `true` | Run the tracker only in the validation that ends a training epoch, and in the last validation of the run. With `false` it also runs in the validations that [`val_check_interval`](../start/config_yaml.md) adds within an epoch. Test runs every tracker. |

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
| `LogRatioLinearity` | [`LogRatioLinearityTrackerTask`](../api/monitoring/weight_regression_trackers/#seesawml.monitoring.weight_regression_trackers.LogRatioLinearityTrackerTask) | Checks that the classifier, corrected or alone, learned $D = \log p_S/p_B$: $\log(S/B)$ in bins of $D$ is a line with slope 1. Per source and signal group, see [Log-Ratio Tests](#log-ratio-tests). |
| `LogRatioReweighting` | [`LogRatioReweightingTrackerTask`](../api/monitoring/weight_regression_trackers/#seesawml.monitoring.weight_regression_trackers.LogRatioReweightingTrackerTask) | Checks that the signal weighted by $e^{-D}$ gives the background in each listed histogram. Plot-only, see [Log-Ratio Tests](#log-ratio-tests). |
| `WeightPull` | [`WeightPullTrackerTask`](../api/monitoring/weight_regression_trackers/#seesawml.monitoring.weight_regression_trackers.WeightPullTrackerTask) | Pull of the learned mean weight of the weight head against the MC mean weight, per class and source, see [Weight Pull](#weight-pull). |

!!! note "Per-source variants"
    The `PerSource*` trackers key their internal accumulators on `view.source_name` (falling back to `source_<id>` when no name is set). They rely on each per-source dataloader yielding batches in `source_name`, which is the default behaviour of the data module. Sources that share a `source_id` (shared id-keyed parameters) still get distinct logging keys when they have different names.

!!! note "Signal-efficiency working points"
    `BackgroundRejection` and `PerSourceBackgroundRejection` report how strongly the model rejects the background at a signal efficiency you fix in advance. Set the points with `working_points`, as a list of fractions between 0 and 1. Leave the key out to keep the default `[0.3, 0.5, 0.7, 0.85]`.

    Each point becomes one scalar named `rej_eff<percent>_<group>`, so `working_points: [0.5, 0.995]` logs `rej_eff50_<group>` and `rej_eff99p5_<group>`.

    The rejection ROC uses the two-class score `p_S / (p_S + p_B)` from the ParT paper ([arXiv:2202.03772](https://arxiv.org/abs/2202.03772)). Classes outside the group do not enter the score.

## Log-Ratio Tests

`LogRatioLinearity` and `LogRatioReweighting` test if the corrected classifier learned
$D(x) = \log p_S(x)/p_B(x)$, with $p_S$ and $p_B$ the MC-weighted signal and background distributions.
`LogRatioReweighting` needs `remove_priors: true`. `LogRatioLinearity` also reads the classifier alone,
on the MC weights or on the event counts.

For each group of `signal_groups`, the trackers use the log-odds of the corrected posterior,
$L = D + c$, with $c = \log Y_S/Y_B$. $Y_S$ and $Y_B$ are the sums of the MC weights $w$ of the signal
and the background events of the group, per source, over the epoch. The trackers fill their
histograms in $L$: set the bins with `log_odds_bins` (default `80`) and `log_odds_range` (default
`[-30.0, 10.0]`). Each source has its own histograms, and its name ends the metrics and the files.

### `LogRatioLinearity`

If $D$ is right, $\log(S_b/B_b)$ against $D_b$ is a line with slope 1. A slope above 1 means the
classifier is not sure enough, below 1 too sure. An offset means wrong class totals, for example from
the weight head.

The tracker logs `linearity_chi2ndf_<group>_<source>`, the $\chi^2$ per bin to this line, near 1 when
$D$ is right. Neighbouring bins of $L$ add up until both sides have `neff_threshold` (default `10`)
effective events. It plots `linearity_<group>_<source>_<postfix>.pdf` and
`linearity_residual_<group>_<source>_<postfix>.pdf`.

Without `remove_priors` the tracker reads the classifier alone. Its class priors (class weights,
sampling) shift $L$ by an unknown constant, which the tracker fits, with one degree of freedom less.
The line still bends for a perfect unweighted classifier: it learns the ratio of the event counts, not
of the MC weights, and its class weights change the mix of the backgrounds. The plot shows how much
the weight head has to correct.

#### Event counts

`weighted: false` counts every event once and removes the class weights of the loss from the logits,
so an unweighted classifier is tested on what it learned. The offset $c = \log N_S/N_B$ is known and
nothing is fitted. If this gives the line and the `remove_priors` copy does not, the weight head is
wrong. The metrics and the plots end in `_counts`. It does not work with `remove_priors`.

| Key | Default | Description |
|-----|---------|-------------|
| `weighted` | `true` | `false` counts every event once and reads the classifier without the class weights of its loss. |

!!! example "The classifier alone, on the MC weights and on the event counts"
    ```yaml
    linearity:
      kind: LogRatioLinearity
      task: classification
      classes: *classes
      signal_groups: *signal_groups
      plot: true

    linearity_counts:
      kind: LogRatioLinearity
      task: classification
      classes: *classes
      signal_groups: *signal_groups
      weighted: false
      plot: true
    ```

### `LogRatioReweighting`

If $D$ is right, the signal weighted by $w\,e^{-L}$ has the distribution of the background in every
observable. The tracker plots both, and their ratio, for each listed field. It logs no metric.

| Key | Default | Description |
|-----|---------|-------------|
| `histograms` | (required) | One entry per field: `bins`, `range`, `unit_factor` (default `1.0`, for example `1.0e-3` from MeV to GeV) and `xlabel`. |
| `d_range` | `[-10.0, null]` | Use only the events with $D$ in this window. `null` leaves a side open. |
| `neff_threshold` | `10.0` | Use only the bins of $L$ where the reweighted signal has this many effective events. `0` keeps every bin. |

A field comes from the event metadata (`collate.modalities_metadata.events`), else from the model
inputs, before the scalers. An object field fills once per object. The two cuts remove the region far
into the background, where a few signal events with large weights stand in for the background. The
plots are `reweighting_<group>_<source>_<postfix>.pdf`, one page per field.

!!! tip "Many classes"
    A group tests only the ratio of its two sides. To test every class, give one group per class
    against the same reference class, for example `m500_vs_ttbar: {signal: [m500], background: [ttbar]}`.

!!! example "The two tests on the corrected classifier"
    ```yaml
    linearity_corrected:
      kind: LogRatioLinearity
      task: classification
      remove_priors: true
      classes: *classes
      signal_groups: *signal_groups
      plot: true

    reweighting_corrected:
      kind: LogRatioReweighting
      task: classification
      remove_priors: true
      classes: *classes
      signal_groups: *signal_groups
      plot: true
      histograms:
        met:   {bins: 40, range: [0.0, 500.0], xlabel: "$E_T^{miss}$ [GeV]"}
        el_pt: {bins: 40, range: [0.0, 1000.0], unit_factor: 1.0e-3, xlabel: "Electron $p_T$ [GeV]"}
    ```

## Weight Pull

`WeightPull` compares the learned mean weight $\langle \bar{w}_k(x) \rangle$ of the weight head with the
MC mean weight $\langle w \rangle$, for each class and source. Set `task` to the weight head and `classes` to
its classes. $w$ is the raw MC weight, without the `max_weight_ratio` cap.

The tracker makes 3 plots:

- `weight_offset_<source>_<postfix>.pdf`

    How wrong is the head? The offset $\langle \bar{w} \rangle / \langle w \rangle - 1$ of each class is the
    relative bias of the learned mean weight against the MC mean weight.

- `weight_pull_<source>_<postfix>.pdf`

    Is the bias significant? The pull $(\langle \bar{w} \rangle - \langle w \rangle) / \sigma$ divides the bias
    by $\sigma$, the error of the mean of the residuals $\bar{w}_k(x) - w$. A pull of
    $|\langle \bar{w} \rangle - \langle w \rangle| / \sigma \lesssim 2$ agrees with a statistical fluctuation.
    A class with many events and a narrow weight spread has a small $\sigma$, so a negligible offset gives a
    large pull. Read the offset first.

- `weight_yield_<source>_<postfix>.pdf`

    Does the bias change the yield? The yield share $(\sum \bar{w} - \sum w) / \sum_{\mathrm{all}} w$ is the
    error of the class yield as a fraction of the MC yield of the source. A large offset on a small class, such
    as a signal, is small here. A small offset on a dominant background is not.

The tracker also logs $\varepsilon_s$ as `weight_yield_error_<source>`:

$$
\delta_{sk} = \frac{\sum_{i \in s,k} \left( \bar{w}_k(x_i) - w_i \right)}{\sum_{i \in s} w_i},
\qquad
\varepsilon_s = \sum_{k} \left| \delta_{sk} \right|
$$

The sums over $i \in s,k$ run over the events of class $k$ in source $s$, the sum over $i \in s$ over all
events of the source.

!!! example "The pull of the weight head"
    ```yaml
    weight_pull:
      kind: WeightPull
      task: weight_reg
      classes: *classes
      plot: true
    ```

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
