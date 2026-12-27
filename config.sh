# Path to the analysis code directory (repository)
export ANALYSIS_ML_CODE_DIR="path/to/your/analysis"
export ANALYSIS_ML_OUTPUT_DIR="path/to/your/output" # Use eos if running on lxplus

# Path to the virtual environment, not needed if running from a container, defaults to .venv in SeeSawML project dir
export ANALYSIS_ML_VENV_PATH="${ANALYSIS_ML_OUTPUT_DIR}/venv"

export ANALYSIS_ML_CONFIG_DIR="${ANALYSIS_ML_CODE_DIR}/seesaw/config"
export ANALYSIS_ML_RESULTS_DIR="${ANALYSIS_ML_OUTPUT_DIR}/results"
export ANALYSIS_ML_MODELS_DIR="${ANALYSIS_ML_RESULTS_DIR}/models"
export ANALYSIS_ML_LOGS_DIR="${ANALYSIS_ML_RESULTS_DIR}/logs"

# Directory holding the preprocessed HDF5 files. Output dir for `seesawml convert` and
# base for relative source paths (e.g. during training). When set, `seesawml slurm` also
# bind-mounts it into the job container and forwards it to the worker so the data is
# reachable on the node. Not needed for local runs where every source uses absolute paths.
# export ANALYSIS_ML_DATA_DIR="${ANALYSIS_ML_OUTPUT_DIR}/data" # Use eos if running on lxplus

# Base directory used to resolve relative paths in `hdf5_config.sources` during
# `seesawml convert`. Not needed if every source uses absolute paths.
# export ANALYSIS_ML_NTUPLES_DIR="path/to/your/ntuples"

# Python version (default: 3.12)
export ANALYSIS_ML_PYTHON="3.12"

# Torch variant: cpu, cu132 (default), cu126 (older GPUs such as the V100), rocm102
export ANALYSIS_ML_TORCH="cu132"

# uv cache directory, see: https://docs.astral.sh/uv/concepts/cache/#cache-directory
# export UV_CACHE_DIR="path/to/.cache/uv"

source "${ANALYSIS_ML_CODE_DIR}/modules/SeeSawML/seesawml/utils/setup/setup.sh"
