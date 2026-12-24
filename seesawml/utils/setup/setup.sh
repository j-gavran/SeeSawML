#!/bin/bash

if ! command -v uv >/dev/null 2>&1; then
    echo "uv not found, installing..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# resolve SeeSawML project root from this script's location (seesawml/utils/setup/setup.sh)
# BASH_SOURCE works in bash; in zsh $0 is the sourced file path
if [ -n "${BASH_SOURCE[0]:-}" ]; then
    _seesawml_setup_script="${BASH_SOURCE[0]}"
else
    _seesawml_setup_script="$0"
fi
SEESAWML_DIR="$(cd "$(dirname "$_seesawml_setup_script")/../../.." && pwd)"
unset _seesawml_setup_script
echo "SeeSawML project root: ${SEESAWML_DIR}"

# project that uv operates on
SEESAWML_PROJECT_DIR="${SEESAWML_PROJECT_DIR:-$SEESAWML_DIR}"
if [ "$SEESAWML_PROJECT_DIR" != "$SEESAWML_DIR" ]; then
    echo "uv project root: ${SEESAWML_PROJECT_DIR}"
fi

# ANALYSIS_PLUGIN_DIRS: space-separated paths of local SeeSawML plugin projects
_install_plugins() {
    local rest="${ANALYSIS_PLUGIN_DIRS:-}" dir
    while [ -n "$rest" ]; do
        dir="${rest%% *}"                                         # first path
        case "$rest" in *' '*) rest="${rest#* }" ;; *) rest="" ;; esac
        if [ -n "$dir" ]; then
            echo "Installing the SeeSawML plugin in editable mode from ${dir}"
            uv pip install "$@" --no-deps -e "$dir"
        fi
    done
}

# detect if running inside the SeeSawML container (system-wide packages, no venv needed)
if [ -n "$SEESAWML_DOCKER" ]; then
    echo "Running inside SeeSawML container"

    # container must be run with --writable-tmpfs to allow system installs
    uv pip install --system --break-system-packages --no-cache --link-mode=copy -e "$SEESAWML_PROJECT_DIR" --no-deps

    if [ -n "$ANALYSIS_COLUMNAR_DEV" ]; then
        echo "Installing F9Columnar in editable mode from ${ANALYSIS_COLUMNAR_DEV}"
        uv pip install --system --break-system-packages --no-cache --link-mode=copy -e "$ANALYSIS_COLUMNAR_DEV"
    fi

    _install_plugins --system --break-system-packages --no-cache --link-mode=copy
else
    # use UV_PROJECT_ENVIRONMENT to set custom venv path, otherwise defaults to .venv in project dir
    if [ -n "$ANALYSIS_ML_VENV_PATH" ]; then
        export UV_PROJECT_ENVIRONMENT="$ANALYSIS_ML_VENV_PATH"
    fi

    # ANALYSIS_ML_TORCH: user can set this to specify which torch variant to install
    TORCH_EXTRA="torch-${ANALYSIS_ML_TORCH:-cu132}"
    # ANALYSIS_ML_PYTHON: python version to use (default: 3.14)
    PYTHON_VERSION="${ANALYSIS_ML_PYTHON:-3.14}"

    echo "Setting up ML environment with uv (Python ${PYTHON_VERSION}, ${TORCH_EXTRA})"

    VENV_PATH="${UV_PROJECT_ENVIRONMENT:-${SEESAWML_PROJECT_DIR}/.venv}"

    # append "<flag> <word>" to _uv_sync_args for each word in a space-separated list
    _add_sync_flag() {
        local flag="$1" rest="$2" word
        while [ -n "$rest" ]; do
            word="${rest%% *}"                                    # first word
            case "$rest" in *' '*) rest="${rest#* }" ;; *) rest="" ;; esac
            [ -n "$word" ] && _uv_sync_args+=("$flag" "$word")
        done
    }

    # dependency groups and extras to sync (space-separated lists from the env)
    _sync_groups="${SEESAWML_SYNC_GROUPS-dev docs}"
    _sync_extras="${SEESAWML_SYNC_EXTRAS-f9columnar}"

    _uv_sync_args=(--python "$PYTHON_VERSION" --extra "$TORCH_EXTRA")
    _add_sync_flag --group "$_sync_groups"

    # ANALYSIS_COLUMNAR_DEV: path to a local F9Columnar clone for editable development
    if [ -n "$ANALYSIS_COLUMNAR_DEV" ]; then
        # editable F9Columnar replaces the pinned one, so skip the f9columnar extra
        uv sync "${_uv_sync_args[@]}" --inexact --project "$SEESAWML_PROJECT_DIR"
        source "$VENV_PATH/bin/activate"

        echo "Installing F9Columnar in editable mode from ${ANALYSIS_COLUMNAR_DEV}"
        uv pip install -e "$ANALYSIS_COLUMNAR_DEV"
    else
        _add_sync_flag --extra "$_sync_extras"
        uv sync "${_uv_sync_args[@]}" --project "$SEESAWML_PROJECT_DIR"
        source "$VENV_PATH/bin/activate"
    fi
    unset _sync_groups _sync_extras _uv_sync_args
    unset -f _add_sync_flag

    _install_plugins
fi

unset -f _install_plugins

seesawml_setup

if [ -n "$ANALYSIS_ML_LOGS_DIR" ]; then
    function track {
        local port=5000
        while [[ $# -gt 0 ]]; do
            case "$1" in
                -p|--port)
                    port="$2"
                    shift 2
                    ;;
                *)
                    echo "Usage: track [-p PORT]"
                    return 1
                    ;;
            esac
        done

        local allowed_hosts="mlflow.internal:${port},localhost:${port},127.0.0.1:${port},0.0.0.0:${port}"
        if [ -n "$SEESAWML_DOCKER" ]; then
            local hostname=$(hostname -f 2>/dev/null || hostname)
            allowed_hosts="${allowed_hosts},${hostname}:${port}"
        fi

        mlflow ui --host 0.0.0.0 --allowed-hosts "$allowed_hosts" --backend-store-uri "sqlite:///${ANALYSIS_ML_LOGS_DIR}/mlruns/mlflow.sqlite" -p "$port"
    }

    echo "Use \`track -p <PORT>\` to start the MLFlow UI"
fi
