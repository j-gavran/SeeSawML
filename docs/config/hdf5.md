# `hdf5_config`

Used by: `convert`.

## Top-Level

The converter reads these keys.

| Key | Default | Description |
|-----|---------|-------------|
| `labels` | (required) | Ordered list of class names. `LabelProcessor` matches the name of a file against the list, and the position of the match is the integer label. The converter stops with an error when the list is absent or empty, and it writes the list into the metadata of every pile. |
| `sources` | (required) | List of sources, with the same shape as [`dataset_config.sources`](dataset.md#sources). Each source declares `data` (with `reader`, `paths`, and `key`), `partitioned`, and `processors`. The piles of one source go to one directory named by the source, or by the optional `output` key: sources with the same `output` append to the same piles one after the other (see [Shared piles](#shared-piles)). A relative path resolves against `ANALYSIS_ML_NTUPLES_DIR`. |
| `flat` | (required) | Event-level branches to write. See [flat branches](#flat-branches). |
| `jagged` | (required) | Per-particle branches to write. See [jagged branches](#jagged-branches). |
| `convert_config` | `{}` | Settings of the conversion run. See [`convert_config`](#convert_config). |
| `enforce_types` | `null` | Map of branch name to dtype, for example `nbjets: int64`. The writer casts those branches before it stores them. |
| `scale` | `null` | Map of branch name to a factor. The writer puts the factors into the metadata of the piles. |
| `preprocessing_overrides` | `null` | Overrides of three `convert_config` keys. See [preprocessing overrides](#preprocessing-overrides). |

!!! tip "TMP staging"
    When `ANALYSIS_ML_USE_TMP=1`, every source's input directory is staged to `/tmp` independently. Sources that share a directory share a stager, so files are copied only once.

## `convert_config`

The converter reads these seven keys.

| Key | Default | Description |
|-----|---------|-------------|
| `output_dir` | `null` | Override `ANALYSIS_ML_DATA_DIR` for this source. |
| `step_size` | `4096` | Events per read step from the ROOT file. |
| `num_workers` | `0` | Worker processes for parallel conversion. `-1` uses all the cores of the machine, and `0` runs one process. |
| `multiprocessing_context` | `forkserver` | Python multiprocessing start method. |
| `filter_file_name` | `null` | Regex pattern to select a subset of input files. `null` processes all. |
| `step_size_split` | `true` | Deal chunks of `step_size` events from every file round-robin to the workers instead of giving each worker a contiguous block of files. Keeps every class in every pile when each class lives in its own file. Always on for the non-ROOT readers. |
| `shuffle_seed` | `0` | Seed of the mix of the piles after the conversion, see [Mixing](#mixing). |

The pile layout is not here. `PileWriterProcessor` owns it, and the
[section below](#pilewriterprocessor) covers it.

## Input formats

`seesawml convert` reads the files of every source with the reader named by `data.reader`. ROOT files need no extra configuration. The raw formats in which public datasets are published (see the [collection](../api/datasets/collection.md)) map their datasets onto branch names with a `data.layout` block, so the same `flat`, `jagged` and `processors` configuration works for every format.

| `data.reader` | Input | `data.key` | `data.layout` |
|---|---|---|---|
| `root` | ROOT files, read with uproot. | TTree name. | no |
| `parquet` | Parquet files with flat and `list<...>` columns; the column names are the branch names. | no | no |
| `hdf5` | Plain HDF5 files with padded 2-D arrays, structured arrays or `(N, M, F)` blocks. | optional group path | yes |
| `hdfstore` | pandas `HDFStore` tables (`format="table"`). | table key | yes |
| `npz` | numpy `npz` archives. | no | yes |
| `piles` | HDF5 piles, the output of `convert`. Not an input. | no | no |

The layout names the output branches. Every entry produces flat branches (`flat`) or the jagged branches of one modality (`jagged`). Jagged entries must say which padded slots are real with a `mask`.

| Key | Description |
|---|---|
| `flat.<dataset>: <branch>` | A 1-D dataset becomes one flat branch. |
| `flat.<dataset>.prefix` | A 1-D structured dataset becomes one branch per field, named `<prefix><field>`. `fields` restricts the fields. |
| `flat.<dataset>.columns` | An `(N, F)` dataset becomes one branch per column, in order. |
| `jagged.<modality>.datasets` | `{dataset: branch}` pairs of `(N, M)` padded datasets. |
| `jagged.<modality>.dataset` + `prefix` | An `(N, M)` structured dataset becomes one branch per field, named `<prefix><field>`. `fields` restricts the fields. |
| `jagged.<modality>.dataset` + `columns` | An `(N, M, F)` dataset becomes one branch per column, in order. |
| `jagged.<modality>.regex` + `prefix` | (`hdfstore` only) wide columns matched by a regex with two groups `(name, slot)` become one jagged branch per name, named `<prefix><name>`. |
| `jagged.<modality>.mask` | `{kind: field, column: valid}` uses a boolean field of the structured dataset; `{kind: nonzero, column: <branch>}` keeps the slots where that branch is not zero; `{kind: pad_value, column: <branch>, pad_value: <float>}` keeps the slots where it differs from `pad_value`; `{kind: min_value, column: <branch>, min_value: <float>}` keeps the slots with at least `min_value`, which also drops objects of almost no momentum. Under `datasets` the column may also name the dataset itself. |

!!! example "Padded HDF5 (`atlas`), pandas HDFStore (`top`) and npz (`qg`)"
    ```yaml
    data:
      reader: hdf5
      paths: ["/data/atlas/test.h5"]
      layout:
        flat: {labels: label, weights: weights, fjet_pt: fjet_pt, fjet_eta: fjet_eta}
        jagged:
          clus:
            datasets: {fjet_clus_pt: clus_pt, fjet_clus_eta: clus_eta, fjet_clus_phi: clus_phi, fjet_clus_E: clus_e}
            mask: {kind: nonzero, column: clus_pt}
    ```
    ```yaml
    data:
      reader: hdfstore
      paths: ["/data/top/val.h5"]
      key: table
      layout:
        flat: {is_signal_new: is_signal}
        jagged:
          part:
            regex: "^(E|PX|PY|PZ)_(\\d+)$"
            prefix: part_
            mask: {kind: nonzero, column: E}
    ```
    ```yaml
    data:
      reader: npz
      paths: ["/data/qg/QG_jets_*.npz"]
      layout:
        flat: {y: label}
        jagged:
          part:
            dataset: X
            columns: [part_pt, part_y, part_phi, part_pdgid]
            mask: {kind: nonzero, column: part_pt}
    ```

!!! example "Structured HDF5 (`jetset`) and positional blocks (`aspen`)"
    ```yaml
    layout:
      flat: {jets: {prefix: jet_, fields: [pt, eta, HadronConeExclTruthLabelID]}}
      jagged:
        tracks: {dataset: tracks, prefix: trk_, fields: [pt, eta, phi], mask: {kind: field, column: valid}}
    ```
    ```yaml
    layout:
      flat: {jet_kinematics: {columns: [jet_pt, jet_eta, jet_phi, jet_mass]}}
      jagged:
        part:
          dataset: PFCands
          columns: [part_px, part_py, part_pz, part_energy, part_d0val, part_d0err, part_dzval, part_dzerr, part_charge, part_pdgid, part_puppi]
          mask: {kind: nonzero, column: part_energy}
    ```

Only the branches named under `flat` and `jagged` (`output` and `extra_input`) are read from the files. Branches named in the layout but not in the config are ignored. For `parquet` and `npz` the whole file is the unit of work given to a worker, the other readers hand out windows of `step_size` rows. An `npz` file is decompressed in memory once per worker.

### Labels from a column

`LabelProcessor` takes the class from the file name. Datasets that store the label inside the file use `ColumnLabelProcessor` instead; `labels` at the top level still lists the class names in label order for the pile metadata.

| Key | Default | Description |
|-----|---------|-------------|
| `field` | `null` | Branch holding an integer label per event. Give this or `one_hot_fields`. |
| `one_hot_fields` | `null` | Branches holding one class each; the label is the position of the set branch. |
| `value_map` | `null` | `{value in the file: label}` renumbering applied afterwards. Unlisted values stop the run. |
| `offset` | `0` | Added to every label last. Use it to place the classes of one dataset after those of another when several datasets share piles. |
| `drop_source` | `true` | Remove the source branch(es) once `y` is set. |

!!! example
    ```yaml
    ColumnLabelProcessor: {field: label}
    ColumnLabelProcessor: {one_hot_fields: [label_QCD, label_Hbb, label_Hcc]}
    ColumnLabelProcessor: {field: jet_HadronConeExclTruthLabelID, value_map: {0: 0, 4: 1, 5: 2, 15: 3}}
    ```

### 2D weighting

`seesawml weights-2d` fits per-class 2D weight histograms that flatten the spectrum of every
class in two chosen variables, and [`Weights2DProcessor`](dataset.md#weights2dprocessor) applies
them in a convert chain, into the branch `w_2d`. The fit block and the processor are
documented in [2D weights](dataset.md#2d-weights).

### Jet features layout

Every open jet dataset stores different constituent variables under different names. `JetFeaturesProcessor` computes one common set of branches from them, the `JetFeaturesLayout`, so a training config written against these names runs on every converted dataset. The jet-level branches are `jet_pt`, `jet_eta`, `jet_phi`, `jet_energy`, `jet_mass`, `jet_nparticles`. The per-constituent branches of the `part` modality come in three groups: `kinematics` (`part_pt`, `part_eta`, `part_phi`, `part_energy`, `part_deta`, `part_dphi`, `part_delta_r`, `part_log_pt`, `part_log_energy`, `part_log_pt_rel`, `part_log_energy_rel`), always computed, `track` (`part_charge`, `part_d0`, `part_d0_err`, `part_dz`, `part_dz_err`) and `pid` (`part_is_charged_hadron`, `part_is_neutral_hadron`, `part_is_photon`, `part_is_electron`, `part_is_muon`), only for datasets that carry the inputs. Put the input branches under `extra_input` and the layout branches under `output`, the processor drops the inputs once the features exist.

| Key | Default | Description |
|-----|---------|-------------|
| `particles` | (required) | `{role: branch}` of the constituents, roles `px, py, pz, energy` or `pt, eta, phi` plus `energy` or `mass` (massless when neither is given, for example `qg`). For directions measured from the axis of the jet give `deta, dphi` in place of `eta, phi`, together with `jet`. |
| `jet` | `null` | `{role: branch}` of the jet, roles `pt, eta, phi` plus `energy` (`jetclass`) or `mass` (`atlas2`, `aspen`). `null` sums the constituents, for datasets without jet-level branches (`top`, `qg`). |
| `track` | `null` | Any of the roles `charge, d0, d0_err, dz, dz_err`. `charge` comes from `pid.pdgid` when not given. An impact parameter whose error is not positive and finite was not measured, so it is stored as 0 with an error of 0. |
| `pid` | `null` | `{pdgid: branch}` (`qg`, `aspen`) or the five flag branches `charged_hadron, neutral_hadron, photon, electron, muon` (`jetclass`). |
| `split_modalities` | `false` | Write two typed sequences instead of the single `part` modality: `pf_*` holds every candidate with the kinematic branches plus `pf_is_charged`, and `trk_*` holds only the charged candidates, with the kinematic, `track` and `pid` branches. This is the input structure of the GN3 tagger. The charge comes from `track.charge`, from `pid.pdgid`, or from the pid flags; one of them is required. Declare the two modalities in the writer, for example `jagged: {pf: {output: [pf_pt, ...]}, trk: {output: [trk_charge, ...]}}`, and read them as two `collate.modalities` entries in training. |
| `drop_inputs` | `true` | Remove the input branches that are not layout branches. |

!!! example "JetClass"
    ```yaml
    JetFeaturesProcessor:
      particles: {px: part_px, py: part_py, pz: part_pz, energy: part_energy}
      jet: {pt: jet_pt, eta: jet_eta, phi: jet_phi, energy: jet_energy}
      track: {charge: part_charge, d0: part_d0val, d0_err: part_d0err, dz: part_dzval, dz_err: part_dzerr}
      pid: {charged_hadron: part_isChargedHadron, neutral_hadron: part_isNeutralHadron, photon: part_isPhoton, electron: part_isElectron, muon: part_isMuon}
    ```

Branches a dataset does not carry come from [`ConstantBranchesProcessor`](dataset.md#constantbranchesprocessor): `flat: {w: 1.0}` gives unweighted datasets a weight, `flat: {y: -1}` marks unlabeled ones, and `jagged: {part_charge: 0.0, ...}` with `like: part_pt` fills the `track` and `pid` groups with zeros for detectors without tracking, so every dataset can be written with the full layout. Values are written as `float32`, `enforce_types` casts the integer ones.

### Splits

Datasets published with their own train/val/test files keep those splits by declaring one source per split, each with its own `paths` and without `StageSplitProcessor`. To re-split a dataset without an event number, put [`EventIndexProcessor`](dataset.md#eventindexprocessor) (one key, `field`, default `event_index`) in front of `StageSplitProcessor` and split on that branch. The index is the position of the event inside its file, so the split is reproducible.

!!! example "Re-split with the event index"
    ```yaml
    chain: [CheckpointProcessor, EventIndexProcessor, ColumnLabelProcessor, StageSplitProcessor, PileWriterProcessor]
    EventIndexProcessor: {field: event_index}
    StageSplitProcessor: {stage: ${stage}, branch: event_index, divisor: 10}
    ```

### Shared piles

Several sources can write into one pile directory, for example to pretrain on all the open jet
datasets together. Give each of them the same `output` key and write each dataset with the same
`flat` and `jagged` branches. The writer appends the sources one after the other, every pile gets
chunks of every source, and the [mix](#mixing) at the end spreads every source over all the piles.
`source_id` tells the datasets apart in the piles, and `ColumnLabelProcessor.offset` gives the
labels of each dataset their own range.

!!! warning "Shared piles need `append: true`"
    Every source that shares an output must set `append: true` in its `PileWriterProcessor` block.
    Without it a source writes over the piles of the sources before it, and their events are lost.
    The converter refuses such a configuration before it reads a file.

### Mixing

Every worker of the conversion writes piles of its own, so a pile holds only the events of the files
its worker read, and a training that reads its batches from one pile at a time sees a skewed share
of the classes. After the conversion the converter therefore mixes the piles of every output
directory with `PileShuffler`, and with k-folding those of every `fold_{k}` directory on their own.
First every pile is written in a random order into a bucket file. Then every pile is rebuilt from an
equal slice of every bucket and shuffled, and the buckets are deleted. The seed is `shuffle_seed`.
Every pile ends up a random sample of its directory.

A worker of the mix holds about two piles in memory, and the buckets take about as much disk as the
directory being mixed, up to three times as much when it holds many small piles. A mix that stops
before its buckets are complete leaves the piles as they were, and once they are complete, running
the mix again rebuilds the piles from them. The command
`shuffle_piles` of F9Columnar runs the mix on its own, on piles written before, for example
`shuffle_piles $ANALYSIS_ML_DATA_DIR/<name> --glob "fold_*/p*.hdf5"`.

## `PileWriterProcessor`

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
| `kfolds_modulo` | `null` | Number of folds to divide the piles into, 2 or more. Each fold goes into a `fold_{k}` subdirectory of the output, holding a full set of `n_piles` piles of its own. Give it with `kfolds_field`, and read the result with `data.folds_path` (see [k-folding](dataset.md#k-folding)). |
| `kfolds_field` | `null` | Flat integer field that decides the fold of an event, normally the event number: the event goes into fold `field % kfolds_modulo`. Give it with `kfolds_modulo`. |

!!! note "`SourceIdProcessor` goes in by itself"
    The converter adds `SourceIdProcessor` to the chain, in front of `PileWriterProcessor`,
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
          - PileWriterProcessor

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

        PileWriterProcessor:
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
