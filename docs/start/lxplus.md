A [Singularity container image](install.md#singularity-images) is available for running SeeSawML on lxplus without needing to set up a Python environment or install dependencies. However, it is still necessary to set the environment variables as described in the previous section, and to source the `setup.sh` script to ensure that the package is installed and the environment is properly configured.

!!! Tip
    Set `ANALYSIS_ML_USE_TMP="1"` to speed up file access when working with data stored on `eos`. This is especially beneficial on lxplus where accessing files directly from `eos` can be slow. By staging files to `/tmp`, you can significantly reduce the time taken for file I/O operations during training and inference.

## GPU Support

GPU support on lxplus is available through `ssh <user>@lxplus-gpu.cern.ch`.

## Condor Support

Jobs can be submitted with `condor_ml_sub <condor_args> -c <command> -a <command_args>` command. To get help for all the available arguments, use `condor_ml_sub --help`.

!!! Tip
    Resources scale automatically by CPU count (3 GB RAM + 20 GB disk per core). Make sure to request reasonable amount of resources for your job, otherwise it might get stuck in the queue for a long time waiting for resources to become available. For example, if you want to request 4 CPUs, use `--cpu 4`. If you need a GPU, use `--gpu 1` to request 1 GPU.

To monitor a running job, you can use `condor_q` to check its status. Additionally, if you want to access the terminal of the machine where the job is currently executing, use the following command:

```shell
condor_ssh_to_job -auto-retry <job_id>
```

This will open a terminal session directly into the execution environment of the job, allowing you to interact with it in real time.

To check slots that are matching and willing to run your job, you can use:

```shell
condor_q -analyze 2>&1 | tail -20
```

!!! Example "A Typical Workflow on lxplus"

    An example of a typical workflow on lxplus is described below.

    Start by setting the environment variables and sourcing the setup script as described in the previous sections (from inside the container). Then, you can submit jobs to the condor queue for each step of your analysis. The script will output the command needed to submit the job after it runs. You can then copy that command and paste it into the terminal (outside the container) to submit the job.

    1. Convert ROOT files to HDF5 files:

        Set `ANALYSIS_ML_NTUPLES_DIR` to an `eos` path where ROOT files can be found and run:

        ```shell
        condor_ml_sub -c convert_signal --cpu 4 -f espresso
        ```
        Converted HDF5 files will get saved to to `ANALYSIS_ML_DATA_DIR`.

    2. Perform feature normalization to get the scalers:

        Set `ANALYSIS_ML_DATA_DIR` to where HDF5 files from `convert_signal` can be found and run:

        ```shell
        condor_ml_sub -c scale_signal --cpu 4 -f espresso
        ```

    3. Train a model:

        ```shell
        condor_ml_sub -c train_signal --cpu 4 --gpu 1 -f workday
        ```

    The arguments passed to the above commands are examples and should be adjusted based on the dataset size, model complexity, and available resources.

    It is recommended to use condor only for model training, while data preprocessing steps (e.g. `convert_signal`, `scale_signal`) can be run directly on lxplus without condor, especially if the dataset is not too large.

!!! Note "Requesting Multiple GPUs"
    You can request multiple GPUs per job by setting `--gpu <num_gpus>` (up to 5). However, make sure that your job actually needs that many GPUs, otherwise the job might get stuck in the queue. There is a Grafana dashboard that provides information on the state of all GPUs [here](https://monit-grafana.cern.ch/d/6iiYTGLaK/cluster-gpus?orgId=5).

### Setting up Comet logger

MLFlow is not supported when running on lxplus. An alternative is to use Comet ML for experiment tracking and logging.
To make an account go to [https://www.comet.com/site/](https://www.comet.com/site/). After registering you will get an API key that you can add to `training_config.yaml`:

```yaml
experiment_config:
  comet_api_key: <key>
  comet_project_name: null
```

After this is set, you can monitor training from the web. If you want a custom project name, you can make it from the comet website by clicking on `+ New project` and specifying it in the `comet_project_name` field.
