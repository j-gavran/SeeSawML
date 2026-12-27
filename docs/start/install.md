The installation does not require any containers or any ATLAS specific setup. It is a pure Python package that can be used in any environment with Python.

## Getting the Code

The package is aimed to be used as a submodule in other projects.

!!! note "Analysis Using SeeSawML"
    If the package has already been added as a submodule, you can skip this section and refer to the `README.md` file for usage instructions of the specific analysis. This applies for e.g. [`SeeSawAnalysis`](https://gitlab.cern.ch/atlas-dch-seesaw-analyses/SeeSawAnalysis) and [`ttHccAnalysis`](https://gitlab.cern.ch/atlas-physics/higp/bcquarks/ttHcc/histogramming/ttHccAnalysis).

To include it as a submodule, run the following command in your project directory:

```shell
git submodule add ssh://git@gitlab.cern.ch:7999/ijs-f9-ljubljana/SeeSawML.git modules/SeeSawML
git submodule update --init --recursive
```

After this is done, you can start using the package in your project by writing YAML configuration files or importing the package in your Python code directly.

## Setting Up the Environment

Before installing, configure the [environment variables](environment.md). All paths SeeSawML needs are read from those variables, and the setup script below won't run correctly without them.

## Installing Dependencies

Once the environment variables are set, the virtual environment is created automatically with `uv` and all the required packages are installed the first time you source the setup script. The script will create a Python virtual environment at the path specified by `ANALYSIS_ML_VENV_PATH` and install all required packages listed in the `pyproject.toml` file. If the virtual environment already exists, it will simply be activated.

!!! Info "Using the Setup Script"
    The setup script will create and/or use the virtual environment specified by the `ANALYSIS_ML_VENV_PATH` environment variable.
    It will do this by running the following command:
    ```shell
    source "${ANALYSIS_ML_CODE_DIR}/modules/SeeSawML/seesawml/utils/setup/setup.sh"
    ```

!!! warning "Do not activate the venv manually"
    Virtual environment creation and activation is done automatically and it is **not** recommended to do this step manually.

After successfully setting all the environment variables, you should get the following output every time you source the setup script:

```
Setting up ML environment with uv (Python 3.12, torch-cu132)

                             Welcome to
  _____                  _____                      __  __   _
 / ____|                / ____|                    |  \/  | | |
| (___     ___    ___  | (___     __ _  __      __ | \  / | | |
 \___ \   / _ \  / _ \  \___ \   / _` | \ \ /\ / / | |\/| | | |
 ____) | |  __/ |  __/  ____) | | (_| |  \ V  V /  | |  | | | |____
|_____/   \___|  \___| |_____/   \__,_|   \_/\_/   |_|  |_| |______|

Documentation: https://seesawml.docs.cern.ch/
Repository: https://gitlab.cern.ch/ijs-f9-ljubljana/SeeSawML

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
  Version: 2.16.0+cu132
  CUDA:    13.2
  GPU:     NVIDIA GeForce RTX 4090

Use `track -p <PORT>` to start the MLFlow UI
```

And that is it! You are now ready to use SeeSawML in your analysis.

!!! important "New analysis"
    Write the configs of a new analysis into `ANALYSIS_ML_CONFIG_DIR` with [`seesawml first-time-setup --format {flat,jagged}`](run.md#seesawml-first-time-setup).

## Container Support

The Docker image is based on NVIDIA CUDA image with cuDNN on Ubuntu, pulled from CERN's registry mirror. It provides a GPU-ready environment with Python, system dependencies, and all Python packages installed system-wide via `uv`. PyTorch is installed with CUDA wheel support. The image sets `SEESAWML_DOCKER=1` so that downstream scripts can detect they are running inside a container.

Images are built in GitLab CI using Buildah (defined in `.ci-build.yaml`) and pushed to the CERN container registry tagged with both the commit SHA and latest. A second image, tagged `legacy_latest`, has an older PyTorch for GPUs that the current one no longer supports, such as the V100. The build jobs only trigger when `Dockerfile`, `pyproject.toml`, or `uv.lock` change, and is restricted to the official project namespace.

!!! Note "Using the Container"
    The container includes only the dependencies. The repository must still be cloned and the environment variables configured as described above. The `setup.sh` script handles this automatically and should be sourced from within the container (it will also install the package itself with `uv`). This separation allows the source code to evolve independently of the image, avoiding the need to rebuild the container for every code change.

### Singularity Images

Pre-built SIF images are available at:

- `/ceph/grid/home/atlas/jang/containers/seesawml.sif` (IJS Ljubljana cluster)
- `/eos/user/j/jgavrano/containers/seesawml.sif` (CERN lxplus)

The easiest way to run it is to setup an alias in `.bashrc`:

```shell
alias seesawml_singularity="apptainer shell --nv --writable-tmpfs /ceph/grid/home/atlas/jang/containers/seesawml.sif"
```

Or on lxplus:

```shell
alias seesawml_singularity="apptainer shell --nv --writable-tmpfs --bind /eos,/afs,/cvmfs /eos/user/j/jgavrano/containers/seesawml.sif"
```

Running `seesawml_singularity` in the terminal will open an interactive shell session inside the container. The flags serve the following purposes:

- `--nv`: enables NVIDIA GPU passthrough.
- `--writable-tmpfs`: allows write access to the container's filesystem via a temporary in-memory overlay. Singularity images are read-only by default, so this flag is needed for any operation that writes to paths inside the container.
- `--bind`: mounts host directories (`/eos`, `/afs`, `/cvmfs`) into the container, granting access to shared filesystems on lxplus.

### Pulling the Image

The image is built automatically by GitLab CI and pushed to the CERN container registry. Pull and run it directly with Singularity/Apptainer:

```shell
singularity exec --nv docker://gitlab-registry.cern.ch/ijs-f9-ljubljana/seesawml:latest bash
```

To build a local SIF file for offline use:

```shell
singularity pull seesawml.sif docker://gitlab-registry.cern.ch/ijs-f9-ljubljana/seesawml:latest
singularity pull legacy_seesawml.sif docker://gitlab-registry.cern.ch/ijs-f9-ljubljana/seesawml:legacy_latest   # for a V100
```

By default Singularity stores its cache in your home directory, which can quickly exhaust quota. Redirect it before pulling:

```shell
export SINGULARITY_CACHEDIR=/path/to/large/directory
export SINGULARITY_TMPDIR=/tmp/$USER/singularity
mkdir -p "${SINGULARITY_TMPDIR}"
```
