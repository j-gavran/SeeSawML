# `dataset_config`

This block says where the events come from and how they reach the model. [F9Columnar](https://gitlab.cern.ch/ijs-f9-ljubljana/F9Columnar) does that work. It is the columnar analysis backend of SeeSawML. It reads the ROOT and the HDF5 files, runs the processor graph on the raw events, collates the events into tensors, and mixes the sources into one batch stream. SeeSawML gives F9Columnar this block and gets a dataloader back.

F9Columnar reads almost every key on this page. SeeSawML reads `weights_calc`, `weights_2d`, `preprocessing_overrides`, `k_folding`, and `merge_source_ids` itself.

<figure markdown="span">
  [![The place of F9Columnar in the analysis flow](../images/f9columnar_flow.svg){ width="900" }](https://gitlab.cern.ch/ijs-f9-ljubljana/F9Columnar)
  <figcaption>The steps marked <code>f9c</code> run on F9Columnar. It reads the ROOT and the HDF5 inputs of an analysis, and it gives the DataLoader to the ML framework.</figcaption>
</figure>


## Top-Level

| Key | Default | Description |
|-----|---------|-------------|
| `name` | (required) | Dataset name, used in log output and for hashing. |
| `sources` | (required) | List of source entries (see [Sources](#sources)). |
| `mixing` | (required) | How batches are assembled across sources (see [Mixing](#mixing)). |
| `weights_calc` | `null` | Settings for `seesawml weights` (see [Weights calculation](#weights)). |
| `preprocessing_overrides` | `null` | Optional dataloader overrides used only by `scale`, `quantiles`, and `weights` (see [Preprocessing overrides](#preprocessing-overrides)). |
| `k_folding` | `null` | Train one model for each fold of a cross validation, instead of on one fixed split (see [k-folding](#k-folding)). |
| `merge_source_ids` | `false` | Pool sources that share an `id` during preprocessing (`scale`, `quantiles`, `weights`, `prepare`). Same effect as passing `--merge-source-ids` on the command line. Ignored by training. |

!!! note "How `merge_source_ids` pools sources"
    With the merge enabled, sources sharing an `id` form one group. The preprocessing result (scalers, quantile bins, weight statistics) is fitted once on the union of the group's events and then saved under each member's source name. The first member in YAML order acts as the primary and provides the group's `collate` and `feature_scaling` settings. Use this when multiple source names represent the same physics, for example different run periods.

!!! Example "How the config looks like"
    The final config is a single YAML file that contains all the sources, mixing, and weights settings. For example:

    ```yaml
    name: <dataset_name>

    sources:
      - name: <first_source_name>
        id: 0 # used for source conditioning
        data:
          reader: root            # `root` or `piles`, required
          key: NOSYS/physics      # required for `root`
          paths: [...]
        collate:
          modalities: {...}
        partitioned:
          partitions: {...}       # ROOT only
        processors:
          start_graph:
            chain: [...]
        feature_scaling: {...}
        sampling:
          batch_size: 1024

      # more sources with the same shape
      - name: <second_source_name>
        id: 1 # change to 0 if you want to merge this source with the first one
        ...

    mixing:
      # max_size | max_size_cycle | min_size
      combined_mode: max_size
      # proportional_to_size | proportional_to_weight | uniform | user_specified
      weight_strategy: proportional_to_size
      total_batch_size: 2048  # ignored with `user_specified`

    weights_calc:
      class: true
      mc: true
      labels: [...]
    ```

## Sources

Each entry in `sources` describes one data source (e.g. a run period or analysis channel).

| Key | Default | Description |
|-----|---------|-------------|
| `name` | (required) | Source name. Referenced by `backbone_config.inference.source_names` and tracker configs. |
| `id` | (required) | Integer source ID. Sources sharing the same `id` are treated as the same physics process for source conditioning. |
| `data.paths` | (required) | List of glob patterns pointing to the input files (ROOT files, HDF5 piles, or the raw formats listed under `data.reader`). Give either this or `data.stage_paths`. |
| `data.stage_paths` | (required) | The files of every stage, `{train: [...], val: [...], test: [...]}`, one glob list per stage, for a dataset whose splits live in their own directories (`.../train/*.root`) or in their file names (`.../*_train.parquet`). Replaces `data.paths` and makes the `StageSplitProcessor` unnecessary, see [Stage splitting](#stage-splitting). |
| `data.folds_path` | `null` | HDF5 piles only, and only with [`k_folding`](#k-folding): the directory the folds were converted into, holding one `fold_{k}` subdirectory for each fold. For files that hold the fold in their names, a glob pattern with `{fold}`, for example `ttHcc.v4.r1.2L.fold_{fold}.p*.hdf5`. It replaces `data.paths`, and the rotation writes `data.stage_paths` from it. |
| `data.stage_split_piles` | `null` | HDF5 piles only: the piles of every stage, `{train: [0, 1], val: [2]}`, or how many piles each stage gets, `{train: 800, val: 100, test: 124}`. Also makes the `StageSplitProcessor` unnecessary. |
| `data.key` | (required for `root`, `hdfstore`) | TTree key inside the ROOT file, e.g. `NOSYS/physics`, or the table key of a pandas HDFStore. Optional group path for `hdf5`, not allowed for `parquet` and `npz`. |
| `data.reader` | (required) | `piles` for pre-converted HDF5 piles, `root` for direct ROOT loading, or one of `parquet`, `hdf5`, `hdfstore` and `npz` to read that format directly (see [Input formats](hdf5.md#input-formats)). Every reader works for both `seesawml convert` and training. |
| `data.layout` | (required for `hdf5`, `hdfstore`, `npz`) | Mapping from datasets in the file to branch names, see [Input formats](hdf5.md#input-formats). Not allowed for the other readers. |
| `data.num_workers` | `0` | DataLoader worker processes. `-1` uses all the cores of the machine. |
| `data.prefetch_factor` | `null` | Batches to prefetch per worker. Forwarded to the DataLoader only when `num_workers > 0`. |
| `data.step_size` | `null` | Events per read step from disk (HDF5 / uproot iterate chunk size). |
| `data.shuffle` | `false` | Shuffle events within each step. |
| `data.drop_last` | `false` | Drop the final partial batch from each source. With `weight_strategy: proportional_to_size` also the last batches of the epoch that miss a source. Training only. |
| `data.<dataloader_kwargs>` | - | Any other key under `data:` is forwarded straight to the PyTorch [`DataLoader`](https://docs.pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader) constructor. Common ones: `pin_memory`, `persistent_workers`, `timeout`, `multiprocessing_context`. |
| <code style="color:#f44336">collate</code> | <span style="color:#f44336">(required)</span> | <span style="color:#f44336">Collation settings (see [Collate](#collate){ style="color:#f44336" }).</span> |
| <code style="color:#f44336">partitioned</code> | <span style="color:#f44336">(required)</span> | <span style="color:#f44336">Partition settings (see [Partitioned loader](#partitioned-loader){ style="color:#f44336" }).</span> |
| <code style="color:#f44336">processors</code> | <span style="color:#f44336">(required)</span> | <span style="color:#f44336">Source processor graph (see [Processors](#processors){ style="color:#f44336" }).</span> |
| <code style="color:#f44336">feature_scaling</code> | <span style="color:#f44336">(required)</span> | <span style="color:#f44336">Scaler settings (see [Feature scaling](#feature-scaling){ style="color:#f44336" }).</span> |
| `imbalanced_sampler` | `null` | Class resampling of each batch, for sources without a `partitioned` block (see [Imbalanced sampler](#imbalanced-sampler)). |
| `sampling.weight` | `1.0` | Relative sampling weight when `mixing.weight_strategy: user_specified`. |
| `sampling.batch_size` | (required) | Events of the source in one batch, [over all GPUs](#mixing). |

!!! tip "How many workers"
    One CPU thread launches the GPU work of the training, and busy workers slow it down when they share its last-level cache. An AMD Ryzen 9 or EPYC has several of these caches. If the cores outside the first cache are enough for the workers of all sources together, the workers run there and leave the first cache to the training. On a 16-core Ryzen 9 with two caches these are up to 8 workers. With more workers, the log shows a warning with the recommended number.

!!! warning "Rules that stop the run or drop a block"
    Two source names must not be the same. A `root` or `hdfstore` source must set `data.key`, and a `hdf5`, `hdfstore` or `npz` source must set `data.layout`. A `partitioned` block on a `piles` source is ignored, because the piles are already shuffled, and an `imbalanced_sampler` block on a partitioned source is ignored, because partitions balance the classes themselves. Both cases write a warning to the log.

### Collate

| Key | Default | Description |
|-----|---------|-------------|
| `modalities` | (required) | Dict mapping modality name to list of branch names to load. |
| `modalities_metadata` | `null` | Dict mapping modality name to list of metadata branches (type flags, event-level fields). |
| `sort_by_variable` | `null` | Per-modality branch name to sort particles by descending, e.g. `jet_pt`. |
| `max_lengths` | `null` | The most objects of an event to keep, one number or a dict of modality name to number. The first ones after the sort stay. The pairs of an event grow with the square of its length, so a limit saves memory when a few events are very long. |
| `layout` | `varlen` | `varlen` packs the objects of a modality event after event, see [Variable-length attention](../models/particle_transformer.md#variable-length-attention). The models read no other layout, so leave this key out. |
| `combine_varlen_objects` | `true` | Also compute the order that puts the objects of all the modalities together event by event. `ParticleTransformer` and `DeepSets` need it. |
| `fill` | `true` | Add [filler rows](backbone.md#filler-rows) after the last event, so all batches of the source have the same sizes. The training always sets this key, so leave it out. |
| `augmentations` | `null` | Per-modality input augmentations applied in the collate step. The keys are modality names. Each entry names the augmentations of that modality, for example `constituent_dropout`, `phi_rotation`, `flip_sign`, `beam_flip`, `pt_smearing`, `scale_smearing`, `angular_smearing`, `vector_smearing`, and `bin_migration`. |
| `augmentation_strength` | `1.0` | One scale applied to every augmentation. |

### Sources With Different Content

A source has the fields that its `collate.modalities` lists, and the sources of one training can differ. For example, only one of two channels has muons, or only one of two datasets has the flavour tag of its jets.

`seesawml scale`, `seesawml quantiles` and `seesawml codebook` fit only the fields that a source has. The model leaves the others out for this source, and the exported graph of the source has no input for them. The log names the fields that each source lacks. A field that no source lists stops the run with an error, because it is probably a typing mistake.

Every source still has to fit the rest of the config:

- Its `processors` must not use branches that it does not have.
- A modality with [`skip_embedder: true`](features.md#skipping-the-per-field-embedder) needs all its fields in every source that lists the modality.
- The [pairwise features](particle_transformer.md#backboneparticle_attention) need the 4-momentum of every object that a source lists, and the MET and the flavour tag when they use them.
- A task that reads a field, such as the `consistency_field` of [`resonance_regression`](tasks.md#resonance_regression), needs it in every source.
- A [weight head](tasks.md#weight-regression-heads) that corrects the classifier needs events of every class in every source, because a class without events has no mean weight.
- Sources that `merge_source_ids` pools need the same fields.

On several GPUs, set [`find_unused_parameters: true`](../start/config_yaml.md#experiment_config-reference). The last steps of an epoch can lack a source, and then the parameters that only this source uses have no gradient.

### Partitioned Loader

The partitioned loader splits each source's files into class partitions (matched by filename regex) and assembles batches by drawing one chunk from each partition. See [Partitioning and mixing](#partitioning-and-mixing) for how `partition_mode` interacts with cross-source mixing.

| Key | Default | Description |
|-----|---------|-------------|
| `partitions` | `null` | Dict mapping class name to list of filename regex patterns. An integer `N` makes `N` partitions of about the same size. `null` makes one partition of each file. |
| `partition_mode` | `max_size_cycle` | `max_size`, `max_size_cycle`, or `min_size`. Controls how partitions of unequal size are iterated within a source. See [Partitioning and mixing](#partitioning-and-mixing). |
| `shuffle_partitions` | `true` | Shuffle class order each epoch. |
| `partition_batch_size` | `null` | Cut the batch of all the partitions into batches of this size. `null` yields the whole batch at once. |
| `shuffle_batch_partitions` | `false` | Shuffle the events of all the partitions inside each batch. The loader reads this key only with `partition_batch_size`. |
| `shuffle_batch_partitions_in_eval` | `false` | Apply `shuffle_batch_partitions` in the validation and test stages too. Without it each evaluation batch holds one partition at a time. |
| `partition_drop_last_batch` | `false` | Drop the incomplete last batch from each partition. |
| `equalize_partition_chunks` | `false` | Split partitions into equal-size chunks so all classes yield the same step count. Set `partition_mode: max_size` with this key. The other two modes stop the run with an error. |

Every reader that reads files (`root`, `parquet`, `hdf5`, `hdfstore`, `npz`) can use this loader, and it is the only way to balance the classes of a source whose files hold one class each. Without the block those sources build batches by concatenating chunks, which is what a pre-shuffled input wants. A `piles` source ignores the block, because the piles are already shuffled on disk.

<figure markdown="span">
  ![One batch of the partitioned loader](../images/dl_shuffle.png){ width="900" }
  <figcaption>The path of one batch, from the partitioned ROOT files to the loop.</figcaption>
</figure>

### Stage Splitting

A source must send every event to exactly one of the `train`, `val` and `test` stages. There are three ways to say how, and a source picks one.

| Way | Key | Use it when |
|-----|-----|-------------|
| By event number | [`StageSplitProcessor`](#stagesplitprocessor) in the `processors` chain | One set of files holds all three stages, which is the usual case for analysis ntuples. |
| By path | `data.stage_paths` | The dataset ships its splits separately, in their own directories (`.../train/*.root`) or in their file names (`.../*_train.parquet`). Works for every reader. |
| By pile index | `data.stage_split_piles` | The piles of one `seesawml convert` run are to be divided between the stages. HDF5 piles only. |

The last two make the `StageSplitProcessor` unnecessary, and the data module tells the source which stage it is building.

!!! example "One directory per stage"
    ```yaml
    data:
      reader: root
      key: tree
      stage_paths:
        train: ["${oc.env:OPEN_DATA_DIR}/jetclass/*.root"]
        val:   ["${oc.env:OPEN_DATA_DIR}/jetclass/val_5M/*.root"]
        test:  ["${oc.env:OPEN_DATA_DIR}/jetclass/test_20M/*.root"]
    ```

### Processors

A processor graph transforms each source's raw events before they reach the model. Processors run in the order declared in `start_graph.chain`. Each processor is also a key at the same level as `chain`, containing its configuration.

#### Example Graph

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

#### Reader-Gated Processors

By default every entry in `chain` runs for every reader. Optional sibling keys next to `chain`, one per reader, filter that list by reader.

| Key | Default | Description |
|-----|---------|-------------|
| `root_processors` | `null` | Entries that run **only** when `data.reader: root`. They are dropped from the chain for the other readers. |
| `piles_processors` | `null` | Entries that run **only** when `data.reader: piles`. They are dropped from the chain for the other readers. |
| `<reader>_processors` | `null` | The same for `parquet`, `hdf5`, `hdfstore` and `npz`. |

The lists must reference processor names already present in `chain`. An entry listed under several keys runs for each of those readers; an entry listed under every reader is rejected (drop the keys instead). Anything not listed runs for every reader.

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
    For a `data.reader: root` source the chain is the full list. For a `data.reader: piles` source it collapses to `CheckpointProcessor` and `StageSplitProcessor`.

#### Processor List

This list documents the main processors. The analysis processors of `seesawml.analysis.processors` are in the
[API reference](../api/analysis/processors.md).

##### `CheckpointProcessor`

Entry point of the graph. The node passes the events through without a change, and the other processors attach to it.

| Key | Default | Description |
|-----|---------|-------------|
| `name` | (required) | Name of the node in the graph (usually `input`). |
| `save_arrays` | `false` | Keep the arrays of this node in memory for later reading. |

!!! note "The source id comes from a processor you do not declare"
    `SourceIdProcessor` writes the `source_id` of the source onto every batch. SeeSawML adds it to the end of every chain by itself. Do not put it in `chain`. A declared `SourceIdProcessor` stops the run with an error.

##### `StageSplitProcessor`

Splits events into `train`, `val`, and `test` stages deterministically using `eventNumber % divisor`. The active stage is set at runtime by the data module. The same config is reused for all three stages.

| Key | Default | Description |
|-----|---------|-------------|
| `branch` | `eventNumber` | Branch name used for splitting. |
| `divisor` | `10` | Modulus used for splitting. |
| `splits.train` | `[2, 3, 4, 5, 6, 7, 8, 9]` | List of remainder values assigned to training. |
| `splits.val` | `[0]` | List of remainder values assigned to validation. |
| `splits.test` | `[1]` | List of remainder values assigned to testing. |

!!! tip "Choosing a divisor"
    A `divisor` of 10 gives a 80/10/10 split when `train: [2..9]`, `val: [0]`, `test: [1]`.
    Increase the divisor only if you need a finer-grained split ratio.

##### `EventIndexProcessor`

Numbers the events of each input file, for a dataset that has no event number. `StageSplitProcessor` can then split on this branch. The index is the position of the event in its file, so it is the same in every run.

| Key | Default | Description |
|-----|---------|-------------|
| `field` | `event_index` | Name of the index branch. |

Put it in front of `StageSplitProcessor` in the chain, and set `branch: event_index` there. See [Splits](hdf5.md#splits) for an example.

##### `EventModuloProcessor`

Gives each event a fold number, called its bucket.

Why: each event must be scored by the fold that did not train on it. This is a better version of splitting simply on `eventNumber % n`.

What it does: it hashes the event number into a bucket from 0 to `n - 1`. For MC, it also mixes in the sample identifier. Data has no sample identifier, so a data event gets its bucket from the event number only. The bucket of an event is the same in every run, and the buckets hold about the same number of events. For example:

```text
MC:    bucket = splitmix64(splitmix64(eventNumber) ^ mcChannelNumber) % n
data:  bucket = splitmix64(eventNumber) % n
```

| Key | Default | Description |
|-----|---------|-------------|
| `n` | (required) | Number of buckets. Set it to the number of folds. |
| `field` | `eventModulo` | Name of the new branch that holds the bucket. |
| `event_field` | `eventNumber` | Branch with the event number. |
| `channel_field` | `mcChannelNumber` | Branch with the MC sample identifier. Read it with the inputs, for example in `flat.extra_input`. |
| `data_datasets` | `[data]` | Names of the data datasets. Their events use the event number only. Each entry is a regular expression that must match the whole dataset name. |

Put it in front of `PileWriterProcessor` with `kfolds_field: eventModulo`, and in front of `StageSplitProcessor` with `branch: eventModulo`. A plot then scores the folds with `fold_field: eventModulo`. A plot input with its own `processors` replaces the training processors, so its chain needs this processor too.

##### `LabelProcessor`

Assigns an integer class label to each event. The processor reads the dataset name out of the path of the file and compares it with each entry of `labels`. It does not read `partitioned.partitions`.

An entry of `labels` matches when it is the same string as the dataset name. An entry that holds a regular-expression character matches when the whole dataset name matches the pattern.

| Key | Default | Description |
|-----|---------|-------------|
| `labels` | (required) | Ordered list of class names. The position in this list becomes the integer label. Must match `tasks_config.classes`. |
| `label_patterns` | `null` | Optional per-class match patterns, keyed by an entry of `labels`. Use this to keep the class names readable (e.g. `signal`) when one class collects many files (e.g. every `signal_<mass>` sample). The class names go into the metric plots and the ONNX metadata, so short names keep those readable too. |
| `other_label` | `false` | `true` gives the label `0` to the files that match no entry, and moves every entry of `labels` up by one. `false` keeps the first entry at label `0`. |
| `skip_unmatched` | `false` | `true` gives no events from a file that matches no entry. Read only with `other_label: false`. |
| `strip_suffixes` | rucio suffixes | File-name endings removed, in order, when the rucio-style parser cannot find the dataset name. The name is then the rest of the file name. |

!!! warning "A file that matches no entry stops the run"
    With `other_label: false` and `skip_unmatched: false`, a file that matches no entry of `labels` stops the run with an error. Set `other_label: true` to collect those files in one more class, or set `skip_unmatched: true` to drop their events.

##### `ColumnLabelProcessor`

Sets the integer label `y` from a branch in the file, for a dataset that stores the label inside the file and not in the file name. Use it in place of `LabelProcessor`. The keys are in [Labels from a column](hdf5.md#labels-from-a-column).

##### `WeightsProcessor`

Reads the per-event weight branch and makes it available as `w` in the batch. Optionally removes the raw branch from the feature tensors after extraction.

| Key | Default | Description |
|-----|---------|-------------|
| `weights_field` | `eventWeight` | Branch name holding the event weight. |
| `drop_source` | `true` | Remove the raw weight branch from the feature dict after reading. |

Training gives every event the weight one when a source has no `w`. The `seesawml weights` command still needs `w`.

##### `Weights2DProcessor`

Applies a weight map fitted by `seesawml weights-2d` to each event, into the branch `w_2d`. The MC weight `w` stays as it is. Put it in the chain after the label and the two axis branches exist. See [2D weights](#2d-weights) for the fit and the full workflow.

| Key | Default | Description |
|-----|---------|-------------|
| `x_field`, `y_field` | (required) | The branches the lookup reads. |
| `source_name` | `null` | The fitted source whose pickle the processor loads. The command saves `<source>_<hash>.p`, and the processor takes the one pickle of the source. |
| `weights_hash` | `null` | The config hash of the fit, to select one of several pickles of the source. |
| `weights_dir` | `null` | The directory of the pickles. `null` reads `ANALYSIS_ML_RESULTS_DIR/weights_2d`. |
| `weights_path` | `null` | An explicit pickle file, in place of `source_name`. Give one of the two. |
| `label_field` | `y` | Branch of the integer class label. |

`x_field`, `y_field` and `label_field` have to name the branches the map was fitted with. The
pickle carries the config of the fit and the processor raises when they differ, because a lookup
in the wrong variables returns wrong weights instead of failing.

##### `RemoveInvalidParticlesProcessor`

Filters jagged particle arrays in-place, keeping only particles whose type flag matches an allowed value. Operates on all modalities listed in `modality_fields`.

| Key | Default | Description |
|-----|---------|-------------|
| `valid_filter_fields` | (required) | Dict mapping type-flag branch name to list of accepted integer values (e.g. `jet_type: [2]`). |
| `modality_fields` | (required) | Dict mapping modality name to list of feature branch names (same structure as `collate.modalities` for jagged objects). |
| `modalities_metadata` | (required) | Dict mapping modality name to list of metadata branch names (same structure as `collate.modalities_metadata`). |

##### `RemoveEventsProcessor`

Removes every event in which a listed branch takes a listed value. A jagged branch removes the event when one of its objects takes a listed value. Use it for an event selection that the input files do not apply.

| Key | Default | Description |
|-----|---------|-------------|
| `remove_values` | (required) | Dict mapping a branch name to the integer values that remove the event (e.g. `el_type: [1]`). |

!!! example "Keep only the events with tight leptons"
    In the type branches, `1` is a loose lepton and `2` is a tight lepton. The events with a loose lepton are for
    the fake estimate. This removes them:

    ```yaml
    RemoveEventsProcessor:
      remove_values:
        el_type:  [1]
        mu_type:  [1]
        tau_type: [1]
    ```

    `RemoveInvalidParticlesProcessor` with `el_type: [2]` removes only the loose electron and keeps the event. Put
    `RemoveEventsProcessor` before it.

##### `ScaleBranchProcessor`

Multiplies selected branches by a scalar before feature scaling. Use this to convert units (e.g. MeV to GeV) so that the scaler sees sensibly-ranged values.

| Key | Default | Description |
|-----|---------|-------------|
| `scale_dct` | (required) | Dict mapping branch name to multiplicative scale factor. |

##### `SafeCastProcessor`

Casts branches to explicit dtypes. Useful for integer count branches that arrive as float from ROOT but must be `int64` for embedding layers.

| Key | Default | Description |
|-----|---------|-------------|
| `dtype_dct` | (required) | Dict mapping branch name to target dtype string (e.g. `int64`, `float32`). |
| `sanitize` | `true` | Replace the not-a-number and the infinite values before the cast. |

##### `ConstantBranchesProcessor`

Adds branches with one constant value each, for the branches that a dataset does not have. For example, `flat: {w: 1.0}` gives an unweighted dataset a weight, and `flat: {y: -1}` marks an unlabeled dataset. `jagged` branches with zeros fill the track branches for a detector without tracking.

| Key | Default | Description |
|-----|---------|-------------|
| `flat` | `null` | `{branch: value}` of event-level branches, one value for each event. |
| `jagged` | `null` | `{branch: value}` of per-object branches, one value for each object. |
| `like` | `null` | The jagged branch whose objects the `jagged` branches copy. Required with `jagged`. |

Give `flat`, `jagged`, or both. If you give neither, the run stops with an error. The values are written as `float32`. Cast the integer branches with [`SafeCastProcessor`](#safecastprocessor), or with `enforce_types` in a convert chain.

##### `JetFeaturesProcessor`

Computes one common set of jet and constituent branches, the `JetFeaturesLayout`, from the different variables that the open jet datasets store. A config written for these branch names then runs on every converted dataset. The keys and the branches of the layout are in [Jet features layout](hdf5.md#jet-features-layout).

### Feature Scaling

| Key | Default | Description |
|-----|---------|-------------|
| `numer_scaler_type` | `null` | Scaler for continuous features. One of `standard` (z-score), `log_standard` (z-score of the logarithm), `asinh_standard` (z-score of asinh), `minmax`, `null`. `null` scales no continuous feature. If the [transforms](features.md#transforms) of the fields name other types, `seesawml scale` fits those, one pass over the events per type. |
| `categ_scaler_type` | `null` | Scaler for categorical features. `null` scales no categorical feature. |
| `quantile_bins` | `null` | Number of quantile bins of the `quantile_piecewise` transform. `seesawml quantiles` stops with an error when this key is not set. |
| `quantile_clip` | `[0.0, 1.0]` | Clip range for quantile computation. The two values must satisfy `0 <= lo < hi <= 1`. |
| `n_max` | `null` | Maximum number of events to use for scaler fitting. `null` uses all. |
| `quantiles_n_max` | `null` | Number of events of every source to fit the quantiles on, and the codebook of [TokParT](tokenized_particle_transformer.md), in whole batches. `null` uses all. The first events must be a random sample of the source, as in the mixed piles of `seesawml convert`. With fewer events, the outermost edges lie closer together. |
| `save_path` | `null` | Override output directory for scaler pickles. `null` defaults to `ANALYSIS_ML_RESULTS_DIR`. |
| `scaler_params` | `{}` | Extra keyword arguments given to the scaler. |

!!! warning "No scaler is the default"
    `numer_scaler_type` and `categ_scaler_type` are not set by default, and the features then reach the model raw. Set both keys in every source that needs scaling.

### Imbalanced Sampler

The optional per-source `imbalanced_sampler` block resamples each chunk by class label, so the batches follow the class distribution you ask for. Every reader reads the block, except a source that also declares a `partitioned` block: partitions balance the classes themselves with `partition_mode`, so the sampler is ignored there and the run writes a warning. The sampler is not supported under DDP.

The sampler reads the label out of the batch. Declare the label field under `modalities` or `modalities_metadata` in the `collate` block of the source, or the sampler cannot find it.

| Key | Default | Description |
|-----|---------|-------------|
| `sampler_name` | (required) | One of `RandomOverSampler`, `RandomUnderSampler`, and `RandomResampleToTarget`. Another name stops the run with an error. |
| `sampler_kwargs` | `{}` | Keyword arguments given to the sampler, for example `sampling_strategy`. |
| `random_state` | `null` | Seed of the sampler. `null` takes the seed of the dataloader worker. |
| `class_labels` | `null` | Map of class name to integer label. `RandomResampleToTarget` needs it to read the class names of `sampling_strategy`. |
| `label_field` | `y` | Name of the field that holds the integer class label. |

The three samplers do this:

- `RandomOverSampler` and `RandomUnderSampler` come from `imbalanced-learn`. Their `sampling_strategy` must be a string, for example `not majority`.
- `RandomResampleToTarget` brings each class to an exact number of events. It removes events from a class above the target, and it repeats events of a class below the target. Its `sampling_strategy` is a map of class to target count, and the key is required.

!!! example "Bring three classes to a fixed count in each batch"
    ```yaml
    imbalanced_sampler:
      sampler_name: RandomResampleToTarget
      label_field: y
      class_labels: {ttH_cc: 0, ttH_bb: 1, ttbar: 2}
      sampler_kwargs:
        sampling_strategy: {ttH_cc: 512, ttH_bb: 256, ttbar: 256}
    ```

## k-folding

A cross validation trains one model for each fold of the data: every model holds out a different
fold, and is only ever evaluated on the fold it held out. Without this block you would hand-edit the
split for each of those runs, and nothing would record which fold a finished model belongs to.

<figure markdown="span">
  ![One model for each fold of a five-fold cross validation](../images/folds.png){ width="700" }
  <figcaption>Five folds, five models. Each model scores the one fold it did not see. Every event is
  scored exactly once, by the only model that held it out. The picture is the <code>skip_val: true</code>
  layout: with validation on, one of the training folds of each row validates instead.</figcaption>
</figure>

The `k_folding` block names one fold, and everything else follows from it:

```yaml
dataset_config:
  k_folding:
    current_fold: 0   # the held-out fold, the one this model is evaluated on
    n_folds: 10
    skip_val: false   # default
```

| Key | Default | Description |
|-----|---------|-------------|
| `current_fold` | (required) | The held-out fold. A value outside `0` to `n_folds - 1` stops the run. |
| `n_folds` | (required) | How many folds the events are divided into, 2 or more. |
| `skip_val` | `false` | `true` trains on the validation fold as well and switches validation off, for a run that needs no early stopping or model selection. |

The three stages then get these folds:

| Stage | Folds |
|---|---|
| `test` | `current_fold` alone. This is the held-out fold, and the one the ONNX metadata names. |
| `val` | the fold after it, `(current_fold + 1) % n_folds`. None of them with `skip_val`. |
| `train` | every other fold, so `n_folds - 2` of them, or `n_folds - 1` with `skip_val`. |

Because one fold validates and one is held out, `n_folds: 2` leaves nothing to train on unless
`skip_val: true` is set.

The fold reaches the data in whichever way the source already splits its stages, so nothing else in
the config changes:

- A source with a [`StageSplitProcessor`](#stagesplitprocessor) in its chain has its `divisor` and
  `splits` written from the rotation. Its `branch` is left alone, so the folds follow the event
  number as before. This works for every reader, and needs no reconversion.
- A source that reads HDF5 piles converted with
  [`kfolds_modulo`](hdf5.md#pilewriterprocessor) names the output directory with `data.folds_path`,
  and the rotation writes its `data.stage_paths` from the `fold_{k}` subdirectories. When the files lie
  in one directory, as in a job on [the grid](../start/arc.md#3-upload-the-dataset), `data.folds_path` is a
  pattern with `{fold}` in it instead.
- `data.stage_paths` written in the config are fixed. They do not change with `current_fold`.

!!! example "The same rotation, either way"
    ```yaml
    # by event number, over ROOT ntuples or a single set of piles
    sources:
      - name: 2L
        data: {reader: root, key: NOSYS/physics, paths: [".../*.root"]}
        processors:
          start_graph:
            chain: [CheckpointProcessor, StageSplitProcessor, LabelProcessor]
            StageSplitProcessor: {branch: eventNumber}   # divisor and splits come from k_folding

    # by directory, over piles converted with kfolds_modulo: 10
    sources:
      - name: 2L
        data: {reader: piles, folds_path: "${oc.env:ANALYSIS_ML_DATA_DIR}/folds"}
    ```

!!! note "What the fold changes in each command"
    A full cross validation is two commands:

    ```bash
    seesawml prepare        # scalers, quantile bins and weights, for every fold
    seesawml train-kfold    # one model for every fold
    ```

    Each fold trains on different events, so it needs scalers, quantile bins and weights of its own.
    `scale`, `quantiles`, `weights`, `weights-2d`, `codebook` and `prepare` therefore run once for each fold and
    write one set of files per fold, keyed by a hash that holds the fold.

    [`train-kfold`](../start/run.md#seesawml-train-kfold) trains every fold under its own run name.
    `plot` evaluates the stages of `analysis_config.plot.stages`, the held-out `test` fold in the analysis configs, and
    `onnx-export` writes `fold` and `n_folds` beside the graph, read from the checkpoint rather than
    from this config.

## Mixing

`mixing` controls how the per-source loaders are combined into a single batch stream. See [Partitioning and mixing](#partitioning-and-mixing) for how `combined_mode` and `weight_strategy` interact with per-source partitioning.

| Key | Default | Description |
|-----|---------|-------------|
| `combined_mode` | `min_size` | `max_size`, `max_size_cycle`, or `min_size`. Controls cross-source iteration. See [Partitioning and mixing](#partitioning-and-mixing). |
| `total_batch_size` | (required) | Events of one batch, over all sources and all GPUs. Ignored when `weight_strategy: user_specified`. |
| `weight_strategy` | `user_specified` | One of `proportional_to_size`, `proportional_to_weight`, `uniform`, `user_specified`. Sets how `total_batch_size` is split across sources. |

!!! note "More than one GPU"
    The GPUs divide the batch. With `total_batch_size: 4096`, each of four GPUs reads 1024 events per step, so the training takes the same steps as on one GPU. Only a `partition_batch_size` that you set is not divided. The log says how many events a GPU reads. This speeds up a large model. A small one can get slower, because the GPUs wait for each other in every step.

### Cross-Source Batch Allocation

The four `weight_strategy` values resolve to different per-source batch sizes:

| Strategy | Per-source batch size | Notes |
|----------|----------------------|-------|
| `proportional_to_size` | $b_i = B \cdot N_i / \sum_j N_j$ | $N_i$ is the event count of source $i$. Requires a pre-pass to measure sizes. Set `combined_mode: max_size` with this strategy. Every other mode stops the run with an error. |
| `proportional_to_weight` | $b_i = B \cdot w_i / \sum_j w_j$ | $w_i$ is each source's `sampling.weight`. Manual bias control. |
| `uniform` | $b_i = B / n$ | Equal split across $n$ sources. |
| `user_specified` | $b_i$ = each source's `sampling.batch_size` | `total_batch_size` is ignored. Full manual control. |

Here $B$ is `mixing.total_batch_size` and $b_i$ is the batch size used by source $i$. Floor-rounding remainders are distributed to sources with the largest fractional parts so $\sum_i b_i = B$ exactly. With `proportional_to_size` the sizes stay rounded down, so that no source ends early.

### Partitioning and Mixing

SeeSawML has two layers of iteration that work independently:

- Per-source partitioning (`partition_mode`): decides how class partitions within one source are iterated (ROOT data loading only, HDF5 files should be pre-partitioned into piles).
- Cross-source mixing (`combined_mode`): decides how the per-source loaders are combined into the final batch stream.

Each layer accepts the same three values with the same meaning. They can be set independently per source (for `partition_mode`) and once globally (for `combined_mode`).

| Value | Behavior | Typical use |
|-------|----------|-------------|
| `max_size` | Run until the largest partition (or source) is exhausted. Exhausted partitions are skipped on subsequent steps. Every event is visited at most once. | Offline tasks (weight calculation, quantile fitting). Validation and test (forced). |
| `max_size_cycle` | When a partition (or source) exhausts, restart it from the beginning. Smaller partitions are repeated until the largest finishes. | Training with class or source imbalance. Each batch always contains all partitions and all sources. |
| `min_size` | Stop as soon as the smallest partition (or source) exhausts. Every batch is strictly balanced, but the epoch ends early. | Rare. Useful only when strict per-step balance matters more than coverage. |

!!! warning "Validation and test stages override these settings"
    During `validate` and `test`, both `partition_mode` and `combined_mode` are forced to `max_size` regardless of what the config says. This guarantees every event is evaluated exactly once with no cycling.

    With several GPUs (DDP) the ranks can hold different numbers of batches. Training stops every rank when the shortest one runs out, because each training step syncs the gradients of all ranks. Validation and test have no such step, so every rank reads all of its events and none are dropped from the metrics.

!!! tip "Recommended training defaults"
    For training on class-imbalanced data, use `partition_mode: max_size_cycle` so minority classes are repeated within each epoch. For source-imbalanced datasets, either use `combined_mode: max_size_cycle` to repeat smaller sources, or use `weight_strategy: proportional_to_size` with `combined_mode: max_size` so larger sources get larger batches and all sources finish at almost the same time. With `drop_last: true` in every source the epoch then stops at the first source that ends, so that every batch holds all sources.

## Weights

Two independent weight mechanisms can be combined:

1. Class and source weights: Correct for class or source imbalance. Set `class_weights: auto` on a task in `tasks_config`, and `source_weights: auto` in `training_config`. Both are then computed as inverse-frequency weights from the pickles produced by `seesawml weights`.
2. 2D weights: `use_2d_weights: true` on a task multiplies the loss by the weight `w_2d` of `Weights2DProcessor`, which reshapes each class in two variables. See [2D weights](#2d-weights).

The loss does not use the MC weight `w`.

!!! tip "A weight-regression head uses the MC weights"
    A [weight-regression head](tasks.md#weight-regression-heads) uses the MC weights and leaves the training of the classifier alone. The head learns the mean MC weight of each class for each event, and the [`InferenceWrapper`](inference.md#composed-posterior) multiplies that mean into the classifier output in the graph. The result is the physical posterior. The head needs the MC cache of `seesawml weights --mc`.

### Computing the Cached Weight Statistics

`seesawml weights` runs one pass over each source (using the `train` stage split) and writes two pickles per source under `$ANALYSIS_ML_RESULTS_DIR`:

| Pickle | Triggered by | Used by |
|--------|--------------|---------|
| `class_weights/{source}_{hash}.p` | `weights_calc.class: true` | `class_weights: auto` in `tasks_config`, and `source_weights: auto` in `training_config`. |
| `mc_class_weights/{source}_{hash}.p` | `weights_calc.mc: true` | Frozen training yields, and the weight-head pre-passes. Stores per-class counts, signed and squared sums, and the quantiles `w_quantiles` of $W$ for the bins of a `binned_mean` head. |

Both pickles use the same content hash so they stay consistent. Re-run `seesawml weights` whenever the dataset config or the input files change.

The MC cache holds the scale that the [weight head](tasks.md#weight-regression-heads) uses.
The scale is the signed mean $Z_{sk}$. It comes from `sum_w` and `counts`.
A pre-pass of the training resolves the scale before it makes the tasks, and writes it into the saved config.
A checkpoint therefore loads without the pickles of the preprocessing.

| Key | Default | Description |
|-----|---------|-------------|
| `class` | `true` | Compute per-source per-class event counts. Required when a task sets `class_weights: auto`, and when `training_config` sets `source_weights: auto`. |
| `mc` | `true` | Compute per-source per-class MC weight statistics. Required when a weight head uses `standardize_by_z: true` or `binned_mean: true`. |
| `labels` | (required) | Class names in the same order as `tasks_config.classes`. |
| `n_w_quantile_bins` | `64` | Number of quantiles of $W$ that `mc` stores for each class, from the minimum to the maximum. A `binned_mean` weight head gets this many bins for each class. |

!!! note "The command line wins over these two keys"
    `seesawml weights --class` and `seesawml weights --mc` replace `class` and `mc`. With one of the two flags, the command calculates only what the flags name.

### How `class_weights: auto` is Applied

For each source $s$ and class $c$, the resolved weight is

$$
w_{s,c} = \left( \frac{N_{s,c}}{\sum_{c'} N_{s,c'}} \right)^{-p}
$$

normalized so the per-event average is 1.0. The exponent $p$ is the `class_weight_power` task setting (default 1.0). The result is a `[n_sources, n_classes]` matrix indexed by source name (not source ID, so sources sharing an ID still get independent rows). The loss is multiplied element-wise per event by `class_weights[src_name_idx, target_class]`.

### How `source_weights: auto` is Applied

Same inverse-frequency recipe applied to total event counts per source:

$$
w_s = \left( N_s / \sum_{s'} N_{s'} \right)^{-p}
$$

normalized to per-event mean 1.0, with the exponent $p$ from `training_config.source_weight_power` (default 1.0). Applied at the cross-source gradient aggregation stage, not as a per-event multiplier.

!!! example "Enabling the class and source weights"
    In `dataset_config`:

    ```yaml
    weights_calc:
      class: true
      labels: [ttH_cc, ttH_bb, ...]
    ```

    In `tasks_config` for the classification head:

    ```yaml
    tasks:
      - name: classification
        class_weights: auto
    ```

    In `training_config`, which owns the cross-source rebalancing:

    ```yaml
    source_weights: auto
    ```

    Then run `seesawml weights` once before training to populate the caches.

### 2D Weights

The classes of a training mixture can have different distributions in a pair of variables (e.g., `(pT, eta)` in
flavour tagging) so a classifier can use those variables in place of the structure it should
learn. `seesawml weights-2d` fits one 2D weight histogram per class over any two event variables,
which makes the weighted distribution of each class flat, or equal to the average of the classes or
to a reference class. The fit
reads the sources of `dataset_config` through their readers, so the histograms can come from ROOT
files and the weights can go into piles.

[`Weights2DProcessor`](#weights2dprocessor) applies the
fitted map: put it in a convert chain after the label and the axis branches exist, or in the
`processors` graph of a training source. It writes the weight into its own branch `w_2d`, so the MC
weight `w` stays for the yields and the weight heads. Training multiplies the loss by `w_2d` with
`use_2d_weights: true` on the task. Declare `w_2d` in `collate.modalities_metadata.events`, and in a
convert chain list it under `flat.extra_output` too.

| Key (`dataset_config.weights_2d`) | Default | Description |
|-----|---------|-------------|
| `x_field`, `y_field` | (required) | The two axis branches of the fit, which `collate.modalities_metadata.events` must declare. |
| `x_min`, `x_max`, `y_min`, `y_max` | (required) | The axis ranges. Events outside the edges take the boundary bins. |
| `x_bins`, `y_bins` | `50`, `50` | The number of bins per axis. |
| `x_spacing`, `y_spacing` | `linear` | `linear` or `log` bin spacing per axis. `log` needs a positive lower edge. |
| `abs_x`, `abs_y` | `false` | Bin the absolute value of that axis, for example `|eta|`. |
| `label_field` | `y` | Branch of the integer class label. |
| `target` | `flat` | `flat` makes each class flat, `mean` reshapes every class to the average spectrum of the classes. A class name from `labels` reshapes every class to that class. |
| `groups` | `{}` | Classes that share one table, as `group: [class, ...]`. The fit takes a group as one class, also for `target`. A class in no group has a table of its own. Use it for classes with few events, or for classes that only differ in what the classifier should learn. |
| `clip_percentile` | `99.9` | The weights are clipped at this percentile, and then the mean weight of each class is set to one. |
| `save_path` | `null` | Output directory. `null` writes to `ANALYSIS_ML_RESULTS_DIR/weights_2d/`. |

#### How the Map is Fitted

The fit streams every event once and fills one 2D histogram per class, $N_c(i, j)$, over the bins
of the two axes. An event outside the axis ranges falls outside every bin and is dropped from the
fit, while the lookup that applies the map puts it in the boundary bin, so keep the ranges wide
enough to hold the sample. Each histogram becomes the density of that class:

$$
p_c(i, j) = \frac{N_c(i, j)}{\sum_{i', j'} N_c(i', j')}
$$

`target` names the density every class is reshaped onto. `flat` is uniform over the $n_c$ bins the
class occupies. `mean` is the average density of the $C$ classes, in which every class counts the same.
A class name is the density of that reference class $r$, smoothed with a
pseudocount of $\tfrac{1}{2}$ per bin so that no bin has target exactly zero:

$$
t_c(i, j) = \frac{1}{n_c} \quad \text{(flat)},
\qquad
t_c(i, j) = \frac{1}{C} \sum_{c'} p_{c'}(i, j) \quad \text{(mean)},
\qquad
t_c(i, j) = \frac{N_r(i, j) + \tfrac{1}{2}}{\sum_{i', j'} \left( N_r(i', j') + \tfrac{1}{2} \right)} \quad \text{(reference class } r \text{)}
$$

The weight of a bin is the ratio of the two, so a class that is under-represented in a bin is
weighted up and one that is over-represented is weighted down:

$$
w_c(i, j) = \frac{t_c(i, j)}{p_c(i, j)}
$$

An event in a bin the class never occupied cannot be weighted this way, because $p_c$ is zero
there. Those bins, and the tail of the ratio, are handled by the clip: $q_c$ is the
`clip_percentile` percentile of the per-event weight distribution of the class (each bin weight
counted $N_c(i, j)$ times), every weight is capped at it, and the empty bins are set to it.

$$
w^{\text{clip}}_c(i, j) = \min\left(w_c(i, j),\, q_c\right)
$$

Finally each class is divided by its own mean per-event weight, so the mean weight of every class
is exactly one:

$$
\hat{w}_c(i, j) = \frac{w^{\text{clip}}_c(i, j)}{\overline{w}_c},
\qquad
\overline{w}_c = \frac{\sum_{i, j} w^{\text{clip}}_c(i, j)\, N_c(i, j)}{\sum_{i, j} N_c(i, j)}
$$

That last step is why the map reshapes the two variables without rebalancing the classes: the
total weight of each class is left at its event count, so the mixture the model sees is unchanged.
Class rebalancing is a separate mechanism, `class_weights` on the task.

#### Choosing the Target

Reshaping costs statistics, because a weighted sample carries less information than an unweighted
one of the same size. The command reports that cost per class as the effective sample size

$$
\text{ESS}_c = \frac{\left(\sum_{i, j} \hat{w}_c(i, j)\, N_c(i, j)\right)^2}{\sum_{i, j} \hat{w}_c(i, j)^2\, N_c(i, j)}
$$

which is *the number of unweighted events the weighted class is worth*. It equals the event count
when all weights are one, and falls as the weights spread out. Read the percentages the fit logs
per class, they are the price of the target:

- `flat` removes the most, and costs the most. A steeply falling spectrum needs very large weights
  in its sparse tail, so the ESS of a class can drop to a small fraction of its events.
- `mean` and a reference class remove only the differences *between* the classes, which is all a classifier
  can exploit anyway, and leave the shape they already share alone. The weights stay near one and
  most of the sample survives.
- `mean` spreads the cost over all classes, and it has events wherever one of them has. It is a good choice
  for many classes.
- With a reference class, that class keeps all its events and the others pay. Pick the class the discriminant
  is measured against, usually the background.

!!! warning "The reference class should cover the whole fit region"
    A bin can hold events of some class while the reference class has none there. Those events
    get a very small weight, so they nearly drop out of the training. A few of them are fine:
    in that region the events are recognizable by kinematics alone, which is exactly what the
    map is meant to remove. But when a class loses a large share of its events this way, the
    fit region is wrong. The fit logs a warning with the class and the lost share. To fix it,
    shrink `x_min`, `x_max`, `y_min` and `y_max` to the region where the reference class has
    events, use fewer bins, or use `target: flat`.

!!! example
    The flavour-tagging fit, log-spaced in pT and uniform in `|eta|`:

    ```yaml
    dataset_config:
      weights_2d:
        x_field: jet_pt
        x_min: 20.0
        x_max: 6000.0
        x_spacing: log
        y_field: jet_eta
        y_min: 0.0
        y_max: 2.5
        y_bins: 10
        abs_y: true
    ```


## Preprocessing Overrides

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

!!! example "Fast dataloader settings for preprocessing"
    ```yaml
    preprocessing_overrides:
      num_workers: -1
      prefetch_factor: 2
      pin_memory: false
      persistent_workers: false
      batch_size: 32768
      step_size: 32768
    ```
    With this block, `seesawml scale`, `seesawml quantiles`, and `seesawml weights` build dataloaders with these values. `seesawml train` keeps using the per-source `data:` defaults.

!!! note "HDF5 converter has its own override block"
    The `convert` command reads `hdf5_config`, not `dataset_config`, so it picks up its own `preprocessing_overrides` block. See [HDF5 config - Preprocessing overrides](hdf5.md#preprocessing-overrides).
