# `dataset_config`

Used by: `scale`, `quantiles`, `weights`, `train`, `validate`, `test`.

## Top-level

| Key | Default | Description |
|-----|---------|-------------|
| `name` | (required) | Dataset name, used in log output. |
| `sources` | (required) | List of source entries (see [Sources](#sources)). |
| `mixing` | (required) | How batches are assembled across sources (see [Mixing](#mixing)). |
| `weights_calc` | `null` | Settings for `seesawml weights` (see [Weights calculation](#weights-calculation)). |
| `preprocessing_overrides` | `null` | Optional dataloader overrides used only by `scale`, `quantiles`, and `weights` (see [Preprocessing overrides](#preprocessing-overrides)). |
| `merge_source_ids` | `false` | Pool sources that share an `id` during preprocessing (`scale`, `quantiles`, `weights`, `prepare`). Same effect as passing `--merge-source-ids` on the command line. Ignored by training. |

!!! note "How `merge_source_ids` pools sources"
    With the merge enabled, sources sharing an `id` form one group. The preprocessing result (scalers, quantile bins, weight statistics) is fitted once on the union of the group's events and then saved under each member's source name. The first member in YAML order acts as the primary and provides the group's `collate` and `feature_scaling` settings. Use this when multiple source names represent the same physics, for example different run periods.

## Sources

Each entry in `sources` describes one data source (e.g. a run period or analysis channel).

| Key | Default | Description |
|-----|---------|-------------|
| `name` | (required) | Source name. Referenced by `backbone_config.inference.source_name` and tracker configs. |
| `id` | (required) | Integer source ID. Sources sharing the same `id` are treated as the same physics process for source conditioning. |
| `data.paths` | (required) | List of glob patterns pointing to ROOT files (or HDF5 piles). |
| `data.key` | - | TTree key inside the ROOT file, e.g. `NOSYS/physics`. |
| `data.reader` | `root` | `root` for direct ROOT loading or `hdf5` for pre-converted HDF5 piles. |
| `data.num_workers` | `0` | DataLoader worker processes. |
| `data.prefetch_factor` | `null` | Batches to prefetch per worker. Forwarded to the DataLoader only when `num_workers > 0`. |
| `data.step_size` | `null` | Events per read step from disk (HDF5 / uproot iterate chunk size). |
| `data.shuffle` | `false` | Shuffle events within each step. |
| `data.drop_last` | `false` | Drop the final partial batch from each source. |
| `data.<dataloader_kwarg>` | - | Any other key under `data:` is forwarded straight to the PyTorch [`DataLoader`](https://docs.pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader) constructor. Common ones: `pin_memory`, `persistent_workers`, `timeout`, `multiprocessing_context`. |
| `collate` | (required) | Collation settings (see [Collate](#collate)). |
| `partitioned` | (required) | Partition settings (see [Partitioned loader](#partitioned-loader)). |
| `processors` | (required) | Source processor graph (see [Processors](#processors)). |
| `feature_scaling` | (required) | Scaler settings (see [Feature scaling](#feature-scaling)). |
| `sampling.weight` | `1.0` | Relative sampling weight when `mixing.weight_strategy: user_specified`. |
| `sampling.batch_size` | (required) | Per-source batch size. |

## Collate

| Key | Default | Description |
|-----|---------|-------------|
| `modalities` | (required) | Dict mapping modality name to list of branch names to load. |
| `modalities_metadata` | `null` | Dict mapping modality name to list of metadata branches (type flags, event-level fields). |
| `sort_by_variable` | `null` | Per-modality branch name to sort particles by descending, e.g. `jet_pt`. |
| `layout` | `padding` | Token layout. `padding` pads all sequences to `max_lengths`, `varlen` keeps variable-length packing. |
| `max_lengths` | (required for padding) | Per-modality maximum number of particles to keep. |
| `pad_values` | `0.0` | Value used for padding. |
| `combine_varlen_objects` | `true` | Merge all varlen modalities into a single concatenated sequence before passing to the model. |

## Partitioned loader

The partitioned loader splits each source's files into class partitions (matched by filename regex) and assembles batches by drawing one chunk from each partition. See [Partitioning and mixing](#partitioning-and-mixing) for how `partition_mode` interacts with cross-source mixing.

| Key | Default | Description |
|-----|---------|-------------|
| `partitions` | (required) | Dict mapping class name to list of filename regex patterns. |
| `partition_mode` | `max_size` | `max_size`, `max_size_cycle`, or `min_size`. Controls how partitions of unequal size are iterated within a source. See [Partitioning and mixing](#partitioning-and-mixing). |
| `shuffle_partitions` | `true` | Shuffle class order each epoch. |
| `shuffle_batch_partitions` | `true` | Shuffle events within a class partition. |
| `partition_drop_last_batch` | `true` | Drop the incomplete last batch from each partition. |
| `equalize_partition_chunks` | `true` | Split partitions into equal-size chunks so all classes yield the same step count. |

## Processors

A processor graph transforms each source's raw events before they reach the model. Processors run in the order declared in `start_graph.chain`. Each processor is also a key at the same level as `chain`, containing its configuration.

### `CheckpointProcessor`

Entry point of the graph. Attaches the source name to every event batch so downstream processors and the model can identify which source the events came from.

| Key | Default | Description |
|-----|---------|-------------|
| `name` | (required) | Label attached to the batch (usually `input`). |

### `StageSplitProcessor`

Splits events into `train`, `val`, and `test` stages deterministically using `eventNumber % divisor`. The active stage is set at runtime by the data module. The same config is reused for all three stages.

| Key | Default | Description |
|-----|---------|-------------|
| `branch` | (required) | Branch name used for splitting (typically `eventNumber`). |
| `divisor` | (required) | Modulus used for splitting. |
| `splits.train` | (required) | List of remainder values assigned to training. |
| `splits.val` | (required) | List of remainder values assigned to validation. |
| `splits.test` | (required) | List of remainder values assigned to testing. |

!!! tip "Choosing a divisor"
    A `divisor` of 10 gives a 80/10/10 split when `train: [2..9]`, `val: [0]`, `test: [1]`.
    Increase the divisor only if you need a finer-grained split ratio.

### `LabelProcessor`

Assigns an integer class label to each event based on the partition it came from (matched by filename regex in `partitioned.partitions`).

| Key | Default | Description |
|-----|---------|-------------|
| `labels` | (required) | Ordered list of class names. The index in this list becomes the integer label. Must match `tasks_config.classes`. |
| `other_label` | `false` | If `true`, events that do not match any partition get label `-1` instead of being dropped. |

### `WeightsProcessor`

Reads the per-event weight branch and makes it available as `w` in the batch. Optionally removes the raw branch from the feature tensors after extraction.

| Key | Default | Description |
|-----|---------|-------------|
| `weights_field` | (required) | Branch name holding the event weight (e.g. `eventWeight`). |
| `drop_source` | `true` | Remove the raw weight branch from the feature dict after reading. |

### `RemoveInvalidParticlesProcessor`

Filters jagged particle arrays in-place, keeping only particles whose type flag matches an allowed value. Operates on all modalities listed in `modality_fields`.

| Key | Default | Description |
|-----|---------|-------------|
| `valid_filter_fields` | (required) | Dict mapping type-flag branch name to list of accepted integer values (e.g. `jet_type: [2]`). |
| `modality_fields` | (required) | Dict mapping modality name to list of feature branch names (same structure as `collate.modalities` for jagged objects). |
| `modalities_metadata` | (required) | Dict mapping modality name to list of metadata branch names (same structure as `collate.modalities_metadata`). |

### `ScaleBranchProcessor`

Multiplies selected branches by a scalar before feature scaling. Use this to convert units (e.g. MeV to GeV) so that the scaler sees sensibly-ranged values.

| Key | Default | Description |
|-----|---------|-------------|
| `scale_dct` | (required) | Dict mapping branch name to multiplicative scale factor. |

### `SafeCastProcessor`

Casts branches to explicit dtypes. Useful for integer count branches that arrive as float from ROOT but must be `int64` for embedding layers.

| Key | Default | Description |
|-----|---------|-------------|
| `dtype_dct` | (required) | Dict mapping branch name to target dtype string (e.g. `int64`, `float32`). |

### Reader-gated processors

By default every entry in `chain` runs for both ROOT and HDF5 readers. Two optional sibling keys next to `chain` filter that list by reader.

| Key | Default | Description |
|-----|---------|-------------|
| `root_processors` | `null` | Entries that run **only** when `data.reader: root`. They are dropped from the chain for HDF5 sources. |
| `hdf5_processors` | `null` | Entries that run **only** when `data.reader: hdf5`. They are dropped from the chain for ROOT sources. |

The lists must reference processor names already present in `chain`. An entry that appears in both lists is rejected as a contradiction. Anything not listed in either runs for both readers.

!!! example "Same `processors:` block for ROOT and HDF5"
    ```yaml
    processors:
      start_graph:
        chain:
          - CheckpointProcessor
          - StageSplitProcessor
          - LabelProcessor
          - WeightsProcessor
          - RemoveInvalidParticlesProcessor
        root_processors:
          - LabelProcessor
          - WeightsProcessor
          - RemoveInvalidParticlesProcessor
    ```
    For a `data.reader: root` source the chain is the full list. For a `data.reader: hdf5` source it collapses to `CheckpointProcessor` and `StageSplitProcessor`.

### Example

!!! example "Full processor graph for a ROOT-based source"
    ```yaml
    processors:
      start_graph:
        chain:
          - CheckpointProcessor
          - StageSplitProcessor
          - LabelProcessor
          - WeightsProcessor
          - RemoveInvalidParticlesProcessor
          - ScaleBranchProcessor
          - SafeCastProcessor

        CheckpointProcessor:
          name: input

        StageSplitProcessor:
          branch: eventNumber
          divisor: 10
          splits:
            train: [2, 3, 4, 5, 6, 7, 8, 9]
            val:   [0]
            test:  [1]

        LabelProcessor:
          labels:
            - ttH_cc
            - ttH_bb
            - ttZ_cc
            - ttZ_bb
            - ttbar_bb_HF1b1B
            - ttbar_bb_HF2bNo1B
            - ttbar_enhanced_HF1c1C
            - ttbar_enhanced_HF2cNo1C
            - ttbar_enhanced_HFlight
          other_label: false

        WeightsProcessor:
          weights_field: eventWeight
          drop_source: true

        RemoveInvalidParticlesProcessor:
          valid_filter_fields:
            jet_type: [2]
            el_type:  [2]
            mu_type:  [2]
          modality_fields:
            jet: [jet_e, jet_pt, jet_eta, jet_phi, jet_ftag_quantile]
            el:  [el_pt, el_eta, el_phi]
            mu:  [mu_pt, mu_eta, mu_phi]
          modalities_metadata:
            jet: [jet_type]
            el:  [el_type]
            mu:  [mu_type]

        ScaleBranchProcessor:
          scale_dct:
            jet_pt: 1.0e-3   # MeV -> GeV
            jet_e:  1.0e-3
            el_pt:  1.0e-3
            mu_pt:  1.0e-3

        SafeCastProcessor:
          dtype_dct:
            nbjets:    int64
            ncjets:    int64
            nlightjets: int64
    ```

## Feature scaling

| Key | Default | Description |
|-----|---------|-------------|
| `numer_scaler_type` | `standard` | Scaler for continuous features. One of `standard` (z-score), `minmax`, `null` (no scaling). |
| `categ_scaler_type` | `categorical` | Scaler for categorical features. |
| `quantile_bins` | `128` | Number of quantile bins for `piecewise` and `quantile_piecewise` transforms. |
| `quantile_clip` | `[0.0, 0.999]` | Clip range for quantile computation. |
| `n_max` | `null` | Maximum number of events to use for scaler fitting. `null` uses all. |
| `save_path` | `null` | Override output directory for scaler pickles. `null` defaults to `ANALYSIS_ML_RESULTS_DIR`. |

## Preprocessing overrides

`preprocessing_overrides` is a single optional top-level block that patches per-source dataloader fields only during offline preprocessing. Training, validation, and test runs ignore it. The three commands that honor it are `scale`, `quantiles`, and `weights`.

The block exists so that training stays pinned to its tuned `data:` defaults while preprocessing can use, say, fewer workers and a smaller batch size on a busy machine without forking the dataset YAML.

| Key | Patches |
|-----|---------|
| `num_workers` | `data.num_workers` on every source. |
| `prefetch_factor` | `data.prefetch_factor` on every source. |
| `step_size` | `data.step_size` on every source. |
| `multiprocessing_context` | `data.multiprocessing_context` on every source. |
| `pin_memory` | `data.pin_memory` on every source. |
| `persistent_workers` | `data.persistent_workers` on every source. |
| `batch_size` | `sampling.batch_size` on every source. |

Unknown keys are rejected. Omitted keys leave the source's value untouched.

!!! example "Lighter dataloader settings for preprocessing"
    ```yaml
    preprocessing_overrides:
      num_workers: 4
      prefetch_factor: 2
      pin_memory: false
      persistent_workers: false
      batch_size: 8192
    ```
    With this block, `seesawml scale`, `seesawml quantiles`, and `seesawml weights` build dataloaders with these values. `seesawml train` keeps using the per-source `data:` defaults.

!!! note "HDF5 converter has its own override block"
    The `convert` command reads `hdf5_config`, not `dataset_config`, so it picks up its own `preprocessing_overrides` block. See [HDF5 config — Preprocessing overrides](hdf5.md#preprocessing-overrides).

## Mixing

`mixing` controls how the per-source loaders are combined into a single batch stream. See [Partitioning and mixing](#partitioning-and-mixing) for how `combined_mode` and `weight_strategy` interact with per-source partitioning.

| Key | Default | Description |
|-----|---------|-------------|
| `combined_mode` | `max_size` | `max_size`, `max_size_cycle`, or `min_size`. Controls cross-source iteration. See [Partitioning and mixing](#partitioning-and-mixing). |
| `total_batch_size` | (required) | Total batch size assembled from all source batches per step. Ignored when `weight_strategy: user_specified`. |
| `weight_strategy` | `proportional_to_size` | One of `proportional_to_size`, `proportional_to_weight`, `uniform`, `user_specified`. Sets how `total_batch_size` is split across sources. |

### Cross-source batch allocation

The four `weight_strategy` values resolve to different per-source batch sizes:

| Strategy | Per-source batch size | Notes |
|----------|----------------------|-------|
| `proportional_to_size` | $b_i = B \cdot N_i / \sum_j N_j$ | $N_i$ is the event count of source $i$. Requires a pre-pass to measure sizes. Forces `combined_mode: max_size`. |
| `proportional_to_weight` | $b_i = B \cdot w_i / \sum_j w_j$ | $w_i$ is each source's `sampling.weight`. Manual bias control. |
| `uniform` | $b_i = B / n$ | Equal split across $n$ sources. |
| `user_specified` | $b_i$ = each source's `sampling.batch_size` | `total_batch_size` is ignored. Full manual control. |

Here $B$ is `mixing.total_batch_size` and $b_i$ is the batch size used by source $i$. Floor-rounding remainders are distributed to sources with the largest fractional parts so $\sum_i b_i = B$ exactly.

## Partitioning and mixing

SeeSawML has two layers of iteration that work independently:

- **Per-source partitioning** (`partition_mode`) decides how class partitions within one source are iterated (ROOT data loading only, HDF5 files should be pre-partitioned into piles).
- **Cross-source mixing** (`combined_mode`) decides how the per-source loaders are combined into the final batch stream.

Each layer accepts the same three values with the same meaning. They can be set independently per source (for `partition_mode`) and once globally (for `combined_mode`).

| Value | Behavior | Typical use |
|-------|----------|-------------|
| `max_size` | Run until the largest partition (or source) is exhausted. Exhausted partitions are skipped on subsequent steps. Every event is visited at most once. | Offline tasks (weight calculation, quantile fitting). Validation and test (forced). |
| `max_size_cycle` | When a partition (or source) exhausts, restart it from the beginning. Smaller partitions are repeated until the largest finishes. | Training with class or source imbalance. Each batch always contains all partitions and all sources. |
| `min_size` | Stop as soon as the smallest partition (or source) exhausts. Every batch is strictly balanced, but the epoch ends early. | Rare. Useful only when strict per-step balance matters more than coverage. |

!!! warning "Validation and test stages override these settings"
    During `validate` and `test`, both `partition_mode` and `combined_mode` are forced to `max_size` regardless of what the config says. This guarantees every event is evaluated exactly once with no cycling.

!!! tip "Recommended training defaults"
    For training on class-imbalanced data, use `partition_mode: max_size_cycle` so minority classes are repeated within each epoch. For source-imbalanced datasets, either use `combined_mode: max_size_cycle` to repeat smaller sources, or use `weight_strategy: proportional_to_size` with `combined_mode: max_size` so larger sources get larger batches and all sources finish together.

## Weights

Two independent weight mechanisms can be combined:

1. **Class and source weights** correct for class or source imbalance. Both can be set to `auto` in `tasks_config`, in which case they are computed as inverse-frequency weights from the pickles produced by `seesawml weights`.
2. **MC event weights** apply the per-event Monte Carlo weight from the input ROOT files. Enabled per-task via `use_mc_weights: true`. The raw weights are normalized per-class using statistics also cached by `seesawml weights`.

### Computing the cached weight statistics

`seesawml weights` runs one pass over each source (using the `train` stage split) and writes two pickles per source under `$ANALYSIS_ML_RESULTS_DIR`:

| Pickle | Triggered by | Used by |
|--------|--------------|---------|
| `class_weights/{source}_{hash}.p` | `weights_calc.class: true` | `class_weights: auto` and `source_weights: auto` in `tasks_config`. |
| `mc_class_weights/{source}_{hash}.p` | `weights_calc.mc: true` | MC-loss normalization, frozen training yields, and both weight-regression pre-passes. Stores per-class counts, signed and squared sums, normalization values, and `median_abs_w`. |

Both pickles use the same content hash so they stay consistent. Re-run `seesawml weights` whenever the dataset config or the input files change.

The MC cache carries both scales the [weight heads](tasks.md#weight-regression-heads)
use: the signed mean $Z_{sk}$ (from `sum_w` and `counts`) and the robust
$\lambda_{sk}=\operatorname{median}|W|$ (from `median_abs_w`). The training pre-pass
resolves them before task construction and freezes them into the saved config, so
loading a checkpoint does not need the preprocessing pickles.

| Key | Default | Description |
|-----|---------|-------------|
| `class` | `false` | Compute per-source per-class event counts. Required when any task sets `class_weights: auto` or `source_weights: auto`. |
| `mc` | `false` | Compute per-source per-class MC weight statistics. Required when any task sets `use_mc_weights: true`, when a direct-mean head uses `standardize_by_z: true`, or when an MDN uses `lambda_from_weights: true`. |
| `labels` | (required) | Class names in the same order as `tasks_config.classes`. |

### How `class_weights: auto` is applied

For each source $s$ and class $c$, the resolved weight is

$$
w_{s,c} = \left( \frac{N_{s,c}}{\sum_{c'} N_{s,c'}} \right)^{-p}
$$

normalized so the per-event average is 1.0. The exponent $p$ is the `class_weights_power` task setting (default 1.0). The result is a `[n_sources, n_classes]` matrix indexed by source name (not source ID, so sources sharing an ID still get independent rows). The loss is multiplied element-wise per event by `class_weights[src_name_idx, target_class]`.

### How `source_weights: auto` is applied

Same inverse-frequency recipe applied to total event counts per source:

$$
w_s = \left( N_s / \sum_{s'} N_{s'} \right)^{-p}
$$

normalized to per-event mean 1.0. Applied at the cross-source gradient aggregation stage, not as a per-event multiplier.

### How `use_mc_weights: true` is applied

For each event, the raw MC weight $w$ is clipped and normalized per source and class:

$$
\tilde{w} = \min(|w|, w_{\text{clip}}) / \overline{|w|}
$$

where $w_{\text{clip}}$ and $\overline{|w|}$ are the cached per-class clip threshold and mean absolute weight. After this transform the per-class average normalized weight is approximately 1.0. The transformed weight multiplies the loss per event.

The clip and mean tables are a `[n_source_names, n_classes]` matrix indexed by source name (not source ID), so sources sharing an ID still get independent rows. This matches how `class_weights: auto` keys its table.

!!! example "Enabling all three weighting mechanisms"
    In `dataset_config`:

    ```yaml
    weights_calc:
      class: true
      mc: true
      labels: [ttH_cc, ttH_bb, ...]
    ```

    In `tasks_config` for the classification head:

    ```yaml
    classification:
      class_weights: auto
      source_weights: auto
      use_mc_weights: true
    ```

    Then run `seesawml weights` once before training to populate the caches.
