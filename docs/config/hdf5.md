# `hdf5_config`

Used by: `convert`. Optional — omit from `defaults` if using direct ROOT loading.

## `convert_config`

| Key | Default | Description |
|-----|---------|-------------|
| `ntuples_dir` | `null` | Override `ANALYSIS_ML_NTUPLES_DIR` for this source. |
| `output_dir` | `null` | Override `ANALYSIS_ML_DATA_DIR` for this source. |
| `step_size` | `4096` | Events per read step from the ROOT file. |
| `num_workers` | `-1` | Worker processes for parallel conversion. `-1` = all available cores. |
| `multiprocessing_context` | `forkserver` | Python multiprocessing start method. |
| `n_piles` | `1024` | Number of HDF5 output files (piles) to split the data into. |
| `chunk_shape` | `128` | HDF5 chunk size along the event axis. |
| `pile_assignment` | `random` | How events are assigned to piles. `random` shuffles; `sequential` fills piles in order. |
| `use_varlen` | `true` | Store jagged arrays in variable-length HDF5 datasets. `false` stores padded dense arrays. |
| `enforce_varlen_max_length` | `true` | Raise an error if any sequence exceeds the declared maximum length. |
| `filter_file_name` | `null` | Regex pattern to select a subset of input files. `null` processes all. |
| `step_size_split` | `true` | Split each step across worker processes. |

## `key`

TTree key inside the ROOT files, e.g. `NOSYS/physics`.

## `partitions`

Same format as `dataset_config.sources[*].partitioned.partitions` — a dict mapping class name to filename regex patterns.

## `flat`

Flat (event-level) branches to write into the HDF5 output.

| Key | Default | Description |
|-----|---------|-------------|
| `extra_input` | `[]` | Additional branches to read from the ROOT file (e.g. event weights). |
| `output` | (required) | List of branch names to store in the flat HDF5 dataset. |

## Jagged modalities

Each jagged (per-particle) modality is declared as a dict mapping modality name to a list of branch names to store.

```yaml
jagged:
  jet:
    - jet_pt
    - jet_eta
    - jet_phi
    - jet_e
  el:
    - el_pt
    - el_eta
    - el_phi
```

!!! danger "Prefer using ROOT direct loading over HDF5 conversion"
    The HDF5 data loading step is still in development and may not be fully stable or performant. It is still in the legacy state for now.
