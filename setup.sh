export ANALYSIS_NAME="SeeSawAnalysis" # Name of the analysis (directory/repository name)
export ANALYSIS_DIR="$(pwd)"
export ANALYSIS_ML_VENV="${ANALYSIS_DIR}/venv" # Path to the virtual environment
# export ANALYSIS_ML_NTUPLES_DIR="HDF5 CONVERTER INPUT DIR" # Directory for HDF5 converter input, use eos if running with condor

export ANALYSIS_ML_CONFIG_DIR="${ANALYSIS_DIR}/seesaw/config"
export ANALYSIS_ML_DATA_DIR="${ANALYSIS_DIR}/data/fakes" # Use eos if running with condor
export ANALYSIS_ML_RESULTS_DIR="${ANALYSIS_DIR}/results"
export ANALYSIS_ML_MODELS_DIR="${ANALYSIS_ML_RESULTS_DIR}/models"
export ANALYSIS_ML_LOGS_DIR="${ANALYSIS_ML_RESULTS_DIR}/logs"

alias track='mlflow ui --backend-store-uri file://${ANALYSIS_ML_LOGS_DIR}/mlruns -p 5000'

ACTIVATE_SCRIPT="$ANALYSIS_ML_VENV/bin/activate"

if [ -f "$ACTIVATE_SCRIPT" ]; then
  echo "Activating ML virtual environment at $ANALYSIS_ML_VENV..."
  # shellcheck disable=SC1090
  source "$ACTIVATE_SCRIPT"
  seesaw_ml_setup
else
  echo "Warning: ML virtual environment not found at $ANALYSIS_ML_VENV"
  exit 1
fi
