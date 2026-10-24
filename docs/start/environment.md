# Environment Variables

SeeSawML reads paths and options from shell environment variables. Set them by sourcing a script at the start of every session before running any `seesawml` command:

```shell
source my_config.sh
```

The repository ships `config.sh` as a ready-to-copy starting point.

## Required Variables

These five variables must be set. The setup script does not stop when one of them is missing. It marks the variable red in the table that it prints, and the commands then fail later. Read the table after every `source`.

| Variable | Description |
|---|---|
| `ANALYSIS_ML_OUTPUT_DIR` | Root output directory. Logs, results, and models are written under subdirectories of this path. |
| `ANALYSIS_ML_CONFIG_DIR` | Directory containing your YAML configuration files, e.g. `${ANALYSIS_ML_CODE_DIR}/ml_config/SeeSawML`. |
| `ANALYSIS_ML_RESULTS_DIR` | Directory where results (plots, evaluation metrics, weight pickles) are written. |
| `ANALYSIS_ML_MODELS_DIR` | Directory where model checkpoints are saved. Typically `${ANALYSIS_ML_RESULTS_DIR}/models`. |
| `ANALYSIS_ML_LOGS_DIR` | Directory where Hydra, MLflow, and stdout log files are written. Typically `${ANALYSIS_ML_RESULTS_DIR}/logs`. |

## Optional Variables

| Variable | Default | Description |
|---|---|---|
| `ANALYSIS_ML_VENV_PATH` | `.venv` inside the SeeSawML directory | Path to the Python virtual environment. Set this to keep the venv outside the repository tree. |
| `ANALYSIS_ML_DATA_DIR` |  | Directory holding the preprocessed HDF5 files. Used as the output dir for `seesawml convert`, as the base for relative source paths (e.g. during training), and - when set - bind-mounted into the container and forwarded to the worker by `seesawml slurm` so the data is reachable on the node. Not needed for local runs where every source uses absolute paths. |
| `ANALYSIS_ML_NTUPLES_DIR` |  | Base directory used by `seesawml convert` to resolve relative paths in `hdf5_config.sources[*].data.paths`. Not needed if every source uses absolute paths. |
| `ANALYSIS_ML_USE_TMP` | unset | Set to `"1"` to stage ROOT and HDF5 files to `/tmp` before processing. Useful when data lives on a slow remote filesystem such as EOS. |
| `ANALYSIS_ML_PYTHON` | `3.14` | Python version passed to `uv`, e.g. `3.12`, `3.13`, or `3.14`. |
| `ANALYSIS_ML_TORCH` | `cu130` | PyTorch variant, e.g. `cpu`, `cu126`, or `cu130`. |
| `ANALYSIS_COLUMNAR_DEV` |  | Path to a local [F9Columnar](https://gitlab.cern.ch/ijs-f9-ljubljana/F9Columnar) clone. Only needed for developing the columnar library. If unset, the version pinned in `pyproject.toml` is used. |
| `ANALYSIS_PLUGIN_DIRS` |  | Space-separated paths of local SeeSawML plugin projects installed in editable mode without their dependencies on every setup. The `arc`, `condor` and `slurm` jobs install them too, so a job can load a checkpoint of a plugin model. |
| `UV_CACHE_DIR` | uv default (`~/.cache/uv`) | Override the uv package cache location. Useful on shared clusters where the home directory has a small quota. |

!!! tip "File staging on EOS"
    On lxplus or any system where data lives on EOS, set `ANALYSIS_ML_USE_TMP="1"`. The `TmpStager` will copy files to local `/tmp` before each job, which avoids repeated network round-trips and can cut I/O time significantly.

!!! tip "Variable-length batches and the CUDA allocator"
    The packed (`varlen`) layout gives every batch a different token and pair count, so the allocator keeps asking for blocks of new sizes. The cached memory then fills with holes, `nvidia-smi` climbs, and a large request near the limit forces a synchronizing `cudaFree` of the whole cache (the run logs `memory allocation failed with OOM ... ` and continues). Set

    ```shell
    export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
    ```

    to let the allocator remap freed pages for new block sizes instead.

!!! note "The setup script makes five directories"
    The script makes `ANALYSIS_ML_CONFIG_DIR`, `ANALYSIS_ML_DATA_DIR`, `ANALYSIS_ML_RESULTS_DIR`, `ANALYSIS_ML_MODELS_DIR`, and `ANALYSIS_ML_LOGS_DIR` when they do not exist. The other variables must point at something that exists.

!!! note "Virtual environment location"
    It is strongly recommended to set `ANALYSIS_ML_VENV_PATH` to a directory with sufficient disk space. If it is not set, `uv` creates `.venv` inside the SeeSawML submodule directory, which may be inconvenient when the submodule is shared across projects.

## Example Setup Script

`ExampleMLConfig.sh` (in the analysis repository root) shows a minimal working configuration:

```shell
export ANALYSIS_ML_CODE_DIR="/data0/jang/tthcc_analysis/ttHccAnalysis"

export ANALYSIS_ML_OUTPUT_DIR="/data0/jang/tthcc_analysis"
export ANALYSIS_ML_NTUPLES_DIR="/data0/jang/tthcc_analysis/2L"

export ANALYSIS_ML_CONFIG_DIR="${ANALYSIS_ML_CODE_DIR}/ml_config/SeeSawML"
export ANALYSIS_ML_DATA_DIR="${ANALYSIS_ML_OUTPUT_DIR}/ml_data/tthcc/2L_all"
export ANALYSIS_ML_RESULTS_DIR="${ANALYSIS_ML_OUTPUT_DIR}/ml_results"
export ANALYSIS_ML_MODELS_DIR="${ANALYSIS_ML_RESULTS_DIR}/models"
export ANALYSIS_ML_LOGS_DIR="${ANALYSIS_ML_RESULTS_DIR}/logs"

# export ANALYSIS_ML_USE_TMP="1"    # uncomment on lxplus

export ANALYSIS_ML_PYTHON="3.14"
export ANALYSIS_ML_TORCH="cu130"

export ANALYSIS_ML_VENV_PATH="/data0/jang/columnar_analysis/.venv"
export ANALYSIS_COLUMNAR_DEV="/data0/jang/columnar_analysis/SeeSawColumnar/F9Columnar"

export UV_CACHE_DIR="/data0/jang/uv_cache"

source "${ANALYSIS_ML_CODE_DIR}/modules/SeeSawML/seesawml/utils/setup/setup.sh"
```

Copy the file, replace the paths, and source it instead of the original. The last line runs the SeeSawML setup script which creates or activates the virtual environment and prints the welcome screen.

After a successful `source`, the setup script prints a status table listing every variable and its current value. Required variables that are unset appear in red. Optional ones appear in yellow.
If any required variable is missing, fix the setup script and source it again.
