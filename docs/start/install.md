The installation does not require any containers or any ATLAS specific setup. It is a pure Python package that can be used in any environment with Python.

## Getting the Code

The package is aimed to be used as a submodule in other projects.

!!! note "Analysis Using SeeSawML"
    If the package has already been added as a submodule, you can skip this section and refer to the `README.md` file for usage instructions of the specific analysis. This applies for e.g. [`SeeSawAnalysis`](https://gitlab.cern.ch/atlas-dch-seesaw-analyses/SeeSawAnalysis) and [`ttHccAnalysis`](https://gitlab.cern.ch/atlas-physics/higp/bcquarks/ttHcc/histogramming/ttHccAnalysis).

To include it as a submodule, run the following command in your project directory:

```shell
git submodule add ssh://git@gitlab.cern.ch:7999/atlas-dch-seesaw-analyses/SeeSawML.git modules/SeeSawML
git submodule update --init --recursive
```

After this is done, you can start using the package in your project by writing YAML configuration files or importing the package in your Python code directly.

## Setting up the Environment

SeeSawML uses environment variables to set up paths for models and data. You can set the environment variables by sourcing
a setup script in every terminal session before using the package:

```shell
source <name_of_your_setup>.sh
```

An example is provided in the [`config.sh`](https://gitlab.cern.ch/atlas-dch-seesaw-analyses/SeeSawML/-/blob/main/config.sh?ref_type=heads) file in the root of the repository. You can modify it to fit your needs.

It should set the following environment variables:

- `ANALYSIS_ML_OUTPUT_DIR`: Path to the directory where output files (e.g. model weights, logs, plots) will be stored.
- `ANALYSIS_ML_CONFIG_DIR`: Path to the directory where configuration files are stored. This is usually a subdirectory in the code directory, e.g. `"${ANALYSIS_ML_CODE_DIR}/ml_config"`
- `ANALYSIS_ML_DATA_DIR`: Path to the directory where input data files (e.g. ROOT files, HDF5 files) are stored.
- `ANALYSIS_ML_RESULTS_DIR`: Path to the directory where results (e.g. plots, evaluation metrics) will be stored.
- `ANALYSIS_ML_MODELS_DIR`: Path to the directory where model weights (checkpoints) will be stored.
- `ANALYSIS_ML_LOGS_DIR`: Path to the directory where log files will be stored (`hydra`, `mlflow` and `stdout` logs).

Optionally, you can also set the following environment variables:

- `ANALYSIS_ML_VENV_PATH`: Path to the Python virtual environment to be used with the package. If not set, a new virtual environment will be created in the SeeSawML directory as `.venv` and the package will be installed there.
- `ANALYSIS_ML_USE_TMP`: If set to `"1"`, the package will use `/tmp` for staging files (it will copy files to `/tmp` before processing). This can help speed up file access if the data is stored on a remote filesystem (e.g. `eos`) and the local disk has enough space to store the staged files. If not set, files will be accessed directly from their original location.
- `ANALYSIS_ML_NTUPLES_DIR`: Path to the directory where ntuples (starting ROOT files) will be stored. This can also be set in the YAML configuration files directly.
- `ANALYSIS_ML_PYTHON`: Python version to be used with the package, e.g. `3.11` or `3.12` (default).
- `ANALYSIS_ML_TORCH`: PyTorch installation to be used with the package, e.g. `cpu`, `cu127`, `cu128` (default) or `cu130`.
- `ANALYSIS_COLUMNAR_DEV`: Path to the [F9Columnar](https://gitlab.cern.ch/ijs-f9-ljubljana/F9Columnar) repository clone. This is optional and only needed if you want to develop the columnar analysis code. If not set, the package will use the git version specified in the `pyproject.toml` file.

!!! Note "Setting Up Virtual Environment"
    It is recommended to set up `ANALYSIS_ML_VENV_PATH`. For example: `export ANALYSIS_ML_VENV_PATH="/data0/jang/analysis/seesawml_venv"`. If not set, `uv` will create a new virtual environment in the SeeSawML directory and install the package there.

!!! Tip
    If running on lxplus, it is recommended to set `ANALYSIS_ML_USE_TMP="1"` to speed up file access when working with data stored on `eos`.

## Installing Dependencies

Once the environment variables are set, the virtual environment is created automatically with `uv` and all the required packages are installed the first time you source the setup script. The script will create a Python virtual environment at the path specified by `ANALYSIS_ML_VENV_PATH` and install all required packages listed in the `pyproject.toml` file. If the virtual environment already exists, it will simply be activated.

!!! Info "Using the Setup Script"
    The setup script will create and/or use the virtual environment specified by the `ANALYSIS_ML_VENV_PATH` environment variable.
    It will do this by running the following command:
    ```shell
    source "${ANALYSIS_ML_CODE_DIR}/modules/SeeSawML/seesawml/utils/setup/setup.sh"
    ```

!!! Warning
    Virtual environment creation and activation is done automatically and it is **not** recommended to do this step manually.

After successfully setting all the environment variables, you should get the following output every time you source the setup script:

```
Setting up ML environment with uv (Python 3.12, torch-cu128)

                             Welcome to
  _____                  _____                      __  __   _
 / ____|                / ____|                    |  \/  | | |
| (___     ___    ___  | (___     __ _  __      __ | \  / | | |
 \___ \   / _ \  / _ \  \___ \   / _` | \ \ /\ / / | |\/| | | |
 ____) | |  __/ |  __/  ____) | | (_| |  \ V  V /  | |  | | | |____
|_____/   \___|  \___| |_____/   \__,_|   \_/\_/   |_|  |_| |______|

Documentation: https://seesawml.docs.cern.ch/
Repository: https://gitlab.cern.ch/atlas-dch-seesaw-analyses/SeeSawML

 Variable                  Description                Path / Status
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 ANALYSIS_ML_OUTPUT_DIR    Output                     /data0/jang/analysis
 ANALYSIS_ML_CONFIG_DIR    Configuration              /data0/jang/analysis/SeeSawAnalysis/ml_config
 ANALYSIS_ML_DATA_DIR      Data                       /data0/jang/columnar_analysis/data/fakes/hdf5/el
 ANALYSIS_ML_RESULTS_DIR   Results                    /data0/jang/analysis/ml_results
 ANALYSIS_ML_MODELS_DIR    Saved models               /data0/jang/analysis/ml_results/models
 ANALYSIS_ML_LOGS_DIR      Logs                       /data0/jang/analysis/ml_results/logs
 ANALYSIS_ML_NTUPLES_DIR   Ntuples                    Not set (optional)
 ANALYSIS_ML_USE_TMP       Use /tmp for file staging  Not set (optional)
 ANALYSIS_ML_PYTHON        Python environment         Not set (optional)
 ANALYSIS_ML_TORCH         PyTorch installation       Not set (optional)
 ANALYSIS_COLUMNAR_DEV     Columnar analysis utils    Not set (optional)

Python  3.12.11
PyTorch
  Version: 2.9.1+cu128
  CUDA:    12.8
  GPU:     NVIDIA GeForce RTX 4090

Use `track -p <PORT>` to start the MLFlow UI
```

And that is it! You are now ready to use SeeSawML in your analysis.

## Container Support

The Docker image is based on NVIDIA CUDA image with cuDNN on Ubuntu, pulled from CERN's registry mirror. It provides a GPU-ready environment with Python, system dependencies, and all Python packages installed system-wide via `uv`. PyTorch is installed with CUDA wheel support. The image sets `SEESAWML_DOCKER=1` so that downstream scripts can detect they are running inside a container.

Images are built in GitLab CI using Buildah (defined in `.ci-build.yaml`) and pushed to the CERN container registry tagged with both the commit SHA and latest. The build job only triggers when `Dockerfile`, `pyproject.toml`, or `uv.lock` change, and is restricted to the official project namespace.

!!! Note "Using the Container"
    The container includes only the dependencies. The repository must still be cloned and the environment variables configured as described above. The `setup.sh` script handles this automatically and should be sourced from within the container (it will also install the package itself with `uv`). This separation allows the source code to evolve independently of the image, avoiding the need to rebuild the container for every code change.

### Singularity Images

The containers are available at:

- `/ceph/grid/home/atlas/jang/containers/seesawml.sif` (IJS Ljubljana cluster)
- `/eos/user/j/jgavrano/containers/seesawml.sif` (CERN lxplus)

The easiest way to run it is to setup an alias in `.bashrc`:

```shell
alias seesawml="apptainer shell --nv --writable-tmpfs /ceph/grid/home/atlas/jang/containers/seesawml.sif"
```

Or on lxplus:

```shell
alias seesawml="apptainer shell --nv --writable-tmpfs --bind /eos,/afs,/cvmfs /eos/user/j/jgavrano/containers/seesawml.sif"
```

Running `seesawml` in the terminal will open an interactive shell session inside the container. The flags serve the following purposes:

- `--nv`: enables NVIDIA GPU passthrough.
- `--writable-tmpfs`: allows write access to the container's filesystem via a temporary in-memory overlay. Singularity images are read-only by default, so this flag is needed for any operation that writes to paths inside the container.
- `--bind`: mounts host directories (`/eos`, `/afs`, `/cvmfs`) into the container, granting access to shared filesystems on lxplus.
