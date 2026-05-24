# `hdf5_config`

Used by: `convert`. Optional — omit from `defaults` if using direct ROOT loading.

## `convert_config`

| Key | Default | Description |
|-----|---------|-------------|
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

## Preprocessing overrides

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

## `key`

TTree key inside the ROOT files, e.g. `NOSYS/physics`.

## `sources`

Same structure as `dataset_config.sources` — each source declares `data.paths` (absolute or relative) plus an optional `partitioned` and `processors` block. Relative paths are resolved against `ANALYSIS_ML_NTUPLES_DIR`.

!!! tip "TMP staging"
    When `ANALYSIS_ML_USE_TMP=1`, every source's input directory is staged to `/tmp` independently. Sources that share a directory share a stager, so files are copied only once.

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
