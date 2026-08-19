# `hdf5_config`

Used by: `convert`.

## Top-Level

The converter reads these keys.

| Key | Default | Description |
|-----|---------|-------------|
| `labels` | (required) | Ordered list of class names. `LabelProcessor` matches the name of a file against the list, and the position of the match is the integer label. The converter stops with an error when the list is absent or empty, and it writes the list into the metadata of every pile. |
| `sources` | (required) | List of sources, with the same shape as [`dataset_config.sources`](dataset.md#sources). Each source declares `data` (with `reader`, `paths`, and `key`), `partitioned`, and `processors`. The piles of one source go to one directory, and the name of the source names that directory. A relative path resolves against `ANALYSIS_ML_NTUPLES_DIR`. |
| `flat` | (required) | Event-level branches to write. See [flat branches](#flat-branches). |
| `jagged` | (required) | Per-particle branches to write. See [jagged branches](#jagged-branches). |
| `convert_config` | `{}` | Settings of the conversion run. See [`convert_config`](#convert_config). |
| `enforce_types` | `null` | Map of branch name to dtype, for example `nbjets: int64`. The writer casts those branches before it stores them. |
| `scale` | `null` | Map of branch name to a factor. The writer puts the factors into the metadata of the piles. |
| `preprocessing_overrides` | `null` | Overrides of three `convert_config` keys. See [preprocessing overrides](#preprocessing-overrides). |

!!! tip "TMP staging"
    When `ANALYSIS_ML_USE_TMP=1`, every source's input directory is staged to `/tmp` independently. Sources that share a directory share a stager, so files are copied only once.

## `convert_config`

The converter reads these six keys.

| Key | Default | Description |
|-----|---------|-------------|
| `output_dir` | `null` | Override `ANALYSIS_ML_DATA_DIR` for this source. |
| `step_size` | `4096` | Events per read step from the ROOT file. |
| `num_workers` | `0` | Worker processes for parallel conversion. `-1` uses all the cores of the machine, and `0` runs one process. |
| `multiprocessing_context` | `forkserver` | Python multiprocessing start method. |
| `filter_file_name` | `null` | Regex pattern to select a subset of input files. `null` processes all. |
| `step_size_split` | `true` | Split each step across worker processes. |

The pile layout is not here. `Hdf5WriterProcessor` owns it, and the
[section below](#hdf5writerprocessor) covers it.

## `Hdf5WriterProcessor`

The last processor of the chain writes the piles. Put it at the end of
`processors.start_graph.chain`, and give its settings under a key of the same name.

| Key | Default | Description |
|-----|---------|-------------|
| `n_piles` | `null` | Number of HDF5 files to write. `null` writes one dataset. |
| `pile_assignment` | `random` | How events go to the piles. `random` sends each event to a pile at random. `deque` fills the piles in turn. |
| `varlen` | `false` | `true` stores each jagged array packed, with a second dataset that holds the lengths. `false` stores padded arrays of a fixed length. |
| `enforce_varlen_max_length` | `false` | `true` stops the run when a packed sequence is longer than the `max_length` of its modality. |
| `default_chunk_shape` | `1024` | Number of events in one HDF5 chunk. |
| `custom_chunk_shape_dct` | `null` | Map of column name to a chunk size of its own. |
| `sort_by_variable` | `null` | Map of modality name to the field that orders its objects, from large to small, before the truncation. For example `{jets: jet_pt}`. A modality that the map does not name keeps the order of the input. |
| `full_metadata` | `true` | `true` writes the full metadata into the piles. `false` writes a short form. |
| `append` | `false` | `true` adds the events to the datasets of an existing file. `false` writes over them. |

!!! note "`SourceIdProcessor` goes in by itself"
    The converter adds `SourceIdProcessor` to the chain, in front of `Hdf5WriterProcessor`,
    so every event carries the ID of its source. Do not put it in `chain` yourself, because
    a declared `SourceIdProcessor` stops the run with an error.

## Flat Branches

Flat (event-level) branches to write into the HDF5 output.

| Key | Default | Description |
|-----|---------|-------------|
| `output` | (required) | List of branch names to store in the flat HDF5 dataset. |
| `extra_input` | `[]` | Branches to read from the ROOT file but not to store, for example the event weight that `WeightsProcessor` consumes. |
| `extra_output` | `[]` | Branches to store that no ROOT file holds, because a processor makes them. The usual three are `w`, `y`, and `source_id`. |

## Jagged Branches

Each key of `jagged` is a modality name, and each value is a mapping with the same
`output`, `extra_input`, and `extra_output` keys as [flat branches](#flat-branches), plus two of its own.

| Key | Default | Description |
|-----|---------|-------------|
| `output` | (required) | List of branch names to store for this modality. |
| `extra_input` | `[]` | Branches to read but not to store, for example the type field that `RemoveInvalidParticlesProcessor` reads. |
| `extra_output` | `[]` | Branches to store that a processor makes. |
| `max_length` | (required) | Maximum number of objects of this modality in one event. |
| `pad_value` | (required) | Value that fills the unused slots. |

```yaml
jagged:
  jets:
    output: [jet_e, jet_pt, jet_eta, jet_phi, jet_ftag_quantile]
    extra_input: [jet_type]
    max_length: 15
    pad_value: 999.0
```

## Preprocessing Overrides

`preprocessing_overrides` is an optional top-level block that patches the `convert_config` keys that drive the conversion run. It exists so the same dataloader-style override block can be shared with `dataset_config` (see [Preprocessing overrides in dataset_config](dataset.md#preprocessing-overrides)) without forking the YAML.

Only the three keys that the converter actually reads are honored. Anything else in the block (for example `batch_size`, `pin_memory`) is silently ignored, since the converter is not a PyTorch DataLoader path.

| Key | Patches |
|-----|---------|
| `num_workers` | `convert_config.num_workers`. |
| `step_size` | `convert_config.step_size`. |
| `multiprocessing_context` | `convert_config.multiprocessing_context`. |

!!! example "Override worker count for conversion"
    ```yaml
    preprocessing_overrides:
      num_workers: 8
      step_size: 2048
    ```
    With this block, `seesawml convert` runs with 8 workers and a 2048-event step regardless of the values declared in `convert_config`.

## Putting It Together

!!! example "A shortened conversion config"
    One `hdf5_config` for the `1L` channel.

    ```yaml
    name: ttHcc_1L
    labels: [ttH_cc, ttH_bb, ttbar_bb_HF1b1B]   # and the rest
    pad_value: 999.0

    convert_config:
      output_dir: null                 # null -> ANALYSIS_ML_DATA_DIR
      step_size: 4096
      num_workers: -1                  # all the cores of the machine
      multiprocessing_context: forkserver
      step_size_split: true
      # the writer below reads these five, through the interpolations
      n_piles: 1024
      chunk_shape: 128
      pile_assignment: random          # `random` or `deque`
      use_varlen: true
      enforce_varlen_max_length: true

    enforce_types:
      nbjets: int64
      # ...

    flat:
      output: [ptl1, etal1, phil1, met, metphi, mbb, mcc, nbjets]   # and the rest
      extra_input: [eventWeight]       # read, not stored
      extra_output: [w, y, source_id]  # stored, made by the processors

    jagged:
      jets:
        output: [jet_e, jet_pt, jet_eta, jet_phi, jet_ftag_quantile]
        extra_input: [jet_type]
        max_length: 15
        pad_value: ${hdf5_config.pad_value}
      electrons:
        output: [el_pt, el_eta, el_phi]
        extra_input: [el_type]
        max_length: 1
        pad_value: ${hdf5_config.pad_value}
      muons:
        # ... same shape as electrons

    partitions:
      ttH_cc: [ttH_cc]
      # ...

    processors:
      start_graph:
        chain:
          - CheckpointProcessor
          - LabelProcessor
          - WeightsProcessor
          - RemoveInvalidParticlesProcessor
          - SafeCastProcessor
          - Hdf5WriterProcessor

        CheckpointProcessor: {name: input}
        LabelProcessor:
          labels: ${hdf5_config.labels}
          skip_unmatched: true
        WeightsProcessor: {weights_field: eventWeight, drop_source: true}
        SafeCastProcessor:
          dtype_dct: ${hdf5_config.enforce_types}

        RemoveInvalidParticlesProcessor:
          valid_filter_fields: {jet_type: [2], el_type: [2], mu_type: [2]}
          modality_fields:
            jet: ${hdf5_config.jagged.jets.output}   # and the other modalities
          modalities_metadata:
            jet: ${hdf5_config.jagged.jets.extra_input}

        Hdf5WriterProcessor:
          n_piles: ${hdf5_config.convert_config.n_piles}
          default_chunk_shape: ${hdf5_config.convert_config.chunk_shape}
          pile_assignment: ${hdf5_config.convert_config.pile_assignment}
          varlen: ${hdf5_config.convert_config.use_varlen}
          enforce_varlen_max_length: ${hdf5_config.convert_config.enforce_varlen_max_length}

    sources:
      - name: 1L_Run2
        id: 0
        data:
          reader: root
          key: NOSYS/physics
          paths: ["${oc.env:ANALYSIS_ML_NTUPLES_DIR}/1L/Run2/*.Nominal.root"]
        partitioned:
          partitions: ${hdf5_config.partitions}
          partition_mode: max_size_cycle
          partition_batch_size: ${hdf5_config.convert_config.step_size}
        processors: ${hdf5_config.processors}

      - name: 1L_Run3
        # ... same shape as above
    ```
