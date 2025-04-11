export ANALYSIS_DIR="$(pwd)"
export ANALYSIS_ML_NTUPLES_DIR="$(pwd)"

export ANALYSIS_ML_CONFIG_DIR="${ANALYSIS_DIR}/seesaw/config"
export ANALYSIS_ML_DATA_DIR="${ANALYSIS_DIR}/data/fakes"
export ANALYSIS_ML_RESULTS_DIR="${ANALYSIS_DIR}/results"
export ANALYSIS_ML_MODELS_DIR="${ANALYSIS_ML_RESULTS_DIR}/models"
export ANALYSIS_ML_LOGS_DIR="${ANALYSIS_ML_RESULTS_DIR}/logs"

alias track="mlflow ui --backend-store-uri file://${ANALYSIS_ML_LOGS_DIR}/mlruns -p 5000"
