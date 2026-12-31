# Environment of an analysis that uses SeeSawML. Copy this file into your repository, set the paths, and source it in
# every new shell. All variables: https://seesawml.docs.cern.ch/start/environment/

# Path to the analysis code directory (repository), with SeeSawML in modules/SeeSawML
export ANALYSIS_ML_CODE_DIR="path/to/your/analysis"
export ANALYSIS_ML_OUTPUT_DIR="path/to/your/output" # Use eos if running on lxplus

# YAML configs, `seesawml first-time-setup` writes the first ones
export ANALYSIS_ML_CONFIG_DIR="${ANALYSIS_ML_CODE_DIR}/ml_config"
export ANALYSIS_ML_RESULTS_DIR="${ANALYSIS_ML_OUTPUT_DIR}/results"
export ANALYSIS_ML_MODELS_DIR="${ANALYSIS_ML_RESULTS_DIR}/models"
export ANALYSIS_ML_LOGS_DIR="${ANALYSIS_ML_RESULTS_DIR}/logs"

# HDF5 files: output of `seesawml convert` and base of the relative paths in a dataset config
export ANALYSIS_ML_DATA_DIR="${ANALYSIS_ML_OUTPUT_DIR}/data"

# ROOT files: base of the relative paths in `hdf5_config.sources`
# export ANALYSIS_ML_NTUPLES_DIR="path/to/your/ntuples"

# Copy ROOT and HDF5 files to /tmp before reading them, for data on a slow remote filesystem such as eos
# export ANALYSIS_ML_USE_TMP="1"

# Path to the virtual environment, not needed in a container (default: .venv in the SeeSawML directory)
export ANALYSIS_ML_VENV_PATH="${ANALYSIS_ML_OUTPUT_DIR}/venv"

# Python version: 3.12, 3.13 or 3.14 (default)
export ANALYSIS_ML_PYTHON="3.14"

# Torch variant: cpu, cu132 (default), cu126 (older GPUs such as the V100), rocm102 (AMD GPUs)
export ANALYSIS_ML_TORCH="cu132"

# Local F9Columnar clone, instead of the version that SeeSawML pins
# export ANALYSIS_COLUMNAR_DEV="path/to/F9Columnar"

# Local SeeSawML plugin projects with your own models, tasks or processors, separated by spaces
# export ANALYSIS_PLUGIN_DIRS="path/to/your/plugin"

# One thread for each data loading worker, as in the batch jobs
export OMP_NUM_THREADS=1

# Temporary files, for a /tmp that is small or in memory
# export TMPDIR="${ANALYSIS_ML_OUTPUT_DIR}/tmp" && mkdir -p "${TMPDIR}"

# Caches of uv, `torch.compile` and Triton, by default they fill the home directory, and /tmp loses the compiled models
export UV_CACHE_DIR="${ANALYSIS_ML_OUTPUT_DIR}/cache/uv"
export TORCHINDUCTOR_CACHE_DIR="${ANALYSIS_ML_OUTPUT_DIR}/cache/torchinductor"
export TRITON_CACHE_DIR="${ANALYSIS_ML_OUTPUT_DIR}/cache/triton"

# Against a fragmented GPU memory, try it when a training runs out of memory although enough of it looks free
# export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

source "${ANALYSIS_ML_CODE_DIR}/modules/SeeSawML/seesawml/utils/setup/setup.sh"
