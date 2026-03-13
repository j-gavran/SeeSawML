#!/bin/bash
# Test environment configuration for SeeSawML tests.
# Source this file before running pytest.
#
# Usage:
#   source tests/test_config.sh
#   pytest tests/

TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SEESAWML_DIR="$(cd "${TESTS_DIR}/.." && pwd)"

export COLUMNS=200

# Path to the analysis code (parent of SeeSawML)
export ANALYSIS_ML_CODE_DIR="$(cd "${SEESAWML_DIR}/../.." && pwd)"

# Output directory for ML analysis (use a temporary test output dir)
export ANALYSIS_ML_OUTPUT_DIR="${TESTS_DIR}/output"

# Data directory (where test HDF5 files are written)
export ANALYSIS_ML_DATA_DIR="${ANALYSIS_ML_OUTPUT_DIR}/ml_data"

# Config directory points to test configs
export ANALYSIS_ML_CONFIG_DIR="${TESTS_DIR}/configs"

# Results directories
export ANALYSIS_ML_RESULTS_DIR="${ANALYSIS_ML_OUTPUT_DIR}/ml_results"
export ANALYSIS_ML_MODELS_DIR="${ANALYSIS_ML_RESULTS_DIR}/models"
export ANALYSIS_ML_LOGS_DIR="${ANALYSIS_ML_RESULTS_DIR}/logs"

source "${SEESAWML_DIR}/seesawml/utils/setup/setup.sh"
