# ARC

This guide covers running SeeSawML on the GPUs of [Vega](https://doc.vega.izum.si/) and
[Arnes](https://www.sling.si/en/arnes-hpc-cluster/) using [ARC](https://www.nordugrid.org/arc/arc7/).

## Setup

### 1. A grid proxy

```shell
export ATLAS_LOCAL_ROOT_BASE=/cvmfs/atlas.cern.ch/repo/ATLASLocalRootBase
source $ATLAS_LOCAL_ROOT_BASE/user/atlasLocalSetup.sh
voms-proxy-init -voms atlas
```

Check it with `arcproxy -I`. Without a valid proxy every submission fails.

### 2. Upload the container image once

Put the image on dCache storage and let the site cache it:

```shell
arccp -f seesawml.sif davs://dcache.sling.si:2880/atlas/jan/containers/seesawml.sif
arccp -f legacy_seesawml.sif davs://dcache.sling.si:2880/atlas/jan/containers/legacy_seesawml.sif   # for a V100
```

Point `--image-url` at your own copy. The first job downloads it, later jobs reuse the cached one (see `--image-cache check`).

### 3. Upload the dataset

[`seesawml rucio-dataset-upload`](run.md#seesawml-rucio-dataset-upload) uploads the HDF5 files of a directory as one
dataset. Check the names with `--dry-run` first:

```shell
setupATLAS && lsetup "rucio 35.6.0"
seesawml rucio-dataset-upload --data-dir $ANALYSIS_ML_DATA_DIR --tag ttHcc.v4 --revision 1 \
    --rse SIGNET_LOCALGROUPDISK --dry-run
```

Check what you got with:

```shell
rucio list-dids user.<nickname>:*        # the datasets in your scope
rucio list-files user.<nickname>:<dataset>   # the files in one of them
```

`user.<nickname>:<dataset>` is exactly what `--did` takes later. `seesawml arc` runs the same
`rucio list-files` to turn it into one staged input per file. It sets up rucio from cvmfs when your shell has none.

!!! warning "Several sources or folds"
    The directories of your machine do not exist in the job, all files of the dataset are in its working directory. A
    single source whose paths have a directory reads all of them. With more than one source, or with
    [`k_folding`](../config/dataset.md#k-folding), give each source its files by name and without a directory, else `arc`
    stops with an error. The names of an uploaded dataset hold the source and the fold:

    ```yaml
    data:
      folds_path: "ttHcc.v4.r1.0L_Run2.fold_{fold}.p*.hdf5"
    ```

    The rotation fills in `{fold}`, so `current_fold` chooses the files of every stage, as it does on your own machine.

### Removing a dataset

Files are not deleted directly. What holds a replica on an RSE is a rule, so removing the rule is
what frees the space. The reaper then deletes the files in its own time, usually within a few hours.

Find the rule, then delete it by its id:

```shell
rucio list-rules --did user.<nickname>:<dataset>
rucio delete-rule <rule id>
```

Or name the RSE instead of the id, which is easier when you know where it is but not which rule:

```shell
rucio delete-rule --rses SIGNET_LOCALGROUPDISK user.<nickname>:<dataset>
```

The RSE expression is required in that form. Without a rule id and without `--rses` the command
refuses to do anything. `--purge-replicas` deletes the files at once rather than leaving them for the
reaper, and `--all` reaches rules that belong to somebody else.

Deleting the last rule leaves the dataset in the catalogue with no replica anywhere. To remove the
entry as well:

```shell
rucio erase user.<nickname>:<dataset>
```

!!! warning "`erase` has a 24 hour grace period, and then it is final"
    It sets a lifetime of 24 hours rather than deleting at once. Within that window
    `rucio erase --undo user.<nickname>:<dataset>` cancels it. After it, the dataset is gone and
    cannot be recovered. `erase` does not take wildcards, so one dataset per command.

## Submitting Jobs

```shell
seesawml arc <subcommand> [arc flags] [-- hydra overrides]
```

Unlike `slurm` and `condor`, this submits the job and follows it to the end. Use `--dry-run` to write the files and stop.

!!! Example "Typical commands"

    ```shell
    # one A100, jobs of 2 hours that continue each other for at most 24 hours, piles staged from rucio
    seesawml arc train --walltime 2 --total 24 --did user.<nickname>:<dataset> -- \
        training_config.training.max_epochs=50

    # one job with the whole node and its four GPUs
    seesawml arc train --gpus 4 --walltime 48 --did user.<nickname>:<dataset>

    # an H100 at Arnes instead of an A100 at Vega
    seesawml arc train --gpu-type h100 --did user.<nickname>:<dataset>

    # evaluate a locally trained checkpoint
    seesawml arc test --did user.<nickname>:<dataset> --checkpoint models/best.ckpt

    # see what would be submitted, without submitting it
    seesawml arc train --did user.<nickname>:<dataset> --dry-run
    ```

| Flag | Meaning |
| --- | --- |
| `-t`, `--tag` | ARC job name, and the folder of the job in `$ANALYSIS_ML_OUTPUT_DIR/arc`. Defaults to the run name for `train`, `validate` and `test`, to the name of the chain for `chain`, else `seesawml_<subcommand>`. |
| `-C`, `--cluster` | Computing element, repeatable. ARC picks between the ones given. Default is all of the site that has the `--gpu-type`. |
| `--gpu-type` | `a100`, `h100` or `v100`. See [Choosing a GPU](#choosing-a-gpu). |
| `-g`, `--gpus` | GPUs to ask for on every node. See [More than one GPU](#more-than-one-gpu). |
| `-N`, `--nodes` | Nodes of one training, 1 by default. |
| `-c`, `--cpus` | Slots on every node, by default a share of the node that fits the GPUs. |
| `--walltime` | Hours of one job, for example `2`. Default 12. Also takes a unit, for example `"90 minutes"`. |
| `--total` | Hours of all jobs together, rounded up to whole jobs, for `train`, `train-kfold` and `chain`. See [Long trainings as short jobs](#long-trainings-as-short-jobs). |
| `--chain` | The [chain file](run.md#seesawml-chain) of `chain`, by its name without `.yaml`. For `train`, every step is a training with its own jobs. |
| `--memory` | RAM per slot in MB. Default 4000. |
| `--priority` | From 1 to 100. Slurm gets a nice value of 100 minus this, so the default of 100 is no penalty. Lower it for jobs that can wait. |
| `--image-url` | Where the container image is staged from. Upload it once with `arccp`. |
| `--image-cache` | `check` on the first job after uploading a rebuilt image, so the site restages it. |
| `--cache` | Cache policy for the staged dataset. `invariant` symlinks it, `check` copies every file. |
| `-d`, `--did` | Rucio dataset to stage, as `<scope>:<name>`. |
| `--no-prepared` | Do not carry the [scalers and class weights](#scalers-and-class-weights) into the job, for a config that needs none. |
| `--checkpoint` | Local checkpoint to copy into the job. `validate`, `test` and `onnx-export` load it, a training finds it as `/job/<file name>`. |
| `--poll` | Seconds between `arcstat` calls. |
| `--dry-run` | Write the job files, submit nothing. |

## Choosing a GPU

The GPU also chooses the site:

| `--gpu-type` | Site | GPUs of a node | `--gpus` | Image |
| --- | --- | --- | --- | --- |
| `a100` (default) | Vega | 4 A100 with 40 GB | 1 to 4 | `seesawml.sif` |
| `h100` | Arnes | 2 or 4 H100 with 80 GB | 1, 2 or 4 | `seesawml.sif` |
| `v100` | Arnes | 2 V100S with 32 GB | 1 or 2 | `legacy_seesawml.sif` |

The image of the V100S has an [older PyTorch](install.md#container-support), because the current one no longer supports
it. The V100S also has no bf16, so a training with `bf16-mixed` runs with `16-mixed` there. A training starts
after about 10 minutes on these nodes, because it compiles the model first, so give a job at least one hour.

Publications with results from Arnes [have to include](https://www.sling.si/en/arnes-hpc-cluster/) the sentence "The
authors acknowledge ARNES and the SLING consortium for providing access to the ARNES computing cluster."

## Long trainings as short jobs

A job of 24 hours can wait much longer for a GPU than one of 2 hours. With `--total` a training runs as one short job
after another, each of which continues from the checkpoint of the one before:

```shell
seesawml --config-name <config> arc train --tag part_full --walltime 2 --total 24 \
    --did user.<nickname>:<dataset>
```

A job saves the training before it ends. After a crash, the steps since the last `last.ckpt` are lost, see
[`periodic_checkpointing`](../config/training.md#periodic-checkpointing).

`--chain` sends several trainings at the same time, each with its own GPU and its own jobs. It takes a
[chain file](run.md#seesawml-chain) that holds only trainings, here `chain_config/sizes.yaml`, and every training gets
the name of its step:

```shell
seesawml --config-name <config> arc train --chain sizes --walltime 2 --total 24 \
    --did user.<nickname>:<dataset>
```

`seesawml arc train-kfold` does the same for the folds of [`k_folding`](../config/dataset.md#k-folding), without a chain
file. Every fold is a training of its own, `<tag>_fold<k>`.

## Tracking the jobs

The command shows this table until all jobs are done. Without a terminal it writes one line for every change:

```text
 Training     Job    State     For    Step              Loss     Left
 part_full    3/12   running   1:10   21400/43602 49%   1.3556   1.6 h
 sizes        1/12   running   0:48
   part_128          done             43602/43602 100%  1.3518
   part_192          running          31200/43602 71%   1.3601   0.3 h
   part_256          waiting
```

`For` is the time since the last change of the state. `Loss` and `Left` come with the first validation. Later, or from
another terminal:

```shell
seesawml arc status                      # show the table once
seesawml arc track                       # go on after Ctrl+C or a reboot
seesawml arc track part_full --total 36  # more time, or another try after a failure
seesawml arc kill part_full              # end the job, the results of the ones before it stay
seesawml arc clean part_full             # delete everything about it on this machine, also the results
```

There is no command for the download. The results of every job come back when it ends, and then the job is removed from
the site.

!!! note "Broken nodes"
    ARC has no option to leave out a node, and a broken one is always free, so it would get one job after another. A
    job therefore first checks its GPUs. If they do not work, it writes `BROKEN NODE` into `run.out`, and the next job
    is sent at once. The first one waits until that is in the queue, keeps it away from the node with
    `scontrol update ExcNodeList`, and ends. This takes a few minutes, at most 20, and does not count as a failure.
    The next job is sent only after 10 minutes, and can get the same node again, if the site has no `scontrol` or if no
    `seesawml arc track` runs at that time. After three broken nodes in a row it also waits 10 minutes, because then
    it is more likely the image that does not work.
    Report such a node to the support of the site.

`$ANALYSIS_ML_OUTPUT_DIR/arc/<tag>` holds everything:

| Path | Content |
| --- | --- |
| `batch/` | The job files, the wheel and the frozen config. All jobs of a training run the code and the config of the first one. |
| `job_<n>/` | The output `run.out` and the ARC logs of the n-th job. |
| `results.tar` | The results of the last job, which the next one continues from. |
| `output/` | The same results unpacked, at the end. |

A tag can only be used again after `seesawml arc clean <tag>`.

## Scalers and class weights

`seesawml prepare` fits feature scalers, quantile bins, class weights and the codebook of TokParT and writes them under
`$ANALYSIS_ML_RESULTS_DIR`. Every job takes them along:

```shell
seesawml prepare --config-name <config>     # once, on a login node
seesawml arc train --did user.<nickname>:<dataset>
```

## Preparing on the grid instead

When the piles only exist on the grid, run `prepare` there as well. It needs no GPU, so send it to
the `cpu` queue:

```shell
seesawml arc prepare --gpus 0 --did user.<nickname>:<dataset>
```

`--gpus 0` uses the `cpu` queue, so the job does not wait for a GPU it will not use. Copy the scalers into your local results directory, and the next training job
takes them along:

```shell
cp -r $ANALYSIS_ML_OUTPUT_DIR/arc/seesawml_prepare/output/results/. "$ANALYSIS_ML_RESULTS_DIR"
```

## Several commands in one job

`seesawml arc chain` sends the steps of a [chain file](run.md#seesawml-chain) as one job, for example the small sizes of
a scan, which would leave most of an A100 idle on their own:

```shell
seesawml --config-name all_part_config arc chain --chain sizes --did user.<nickname>:<dataset> --walltime 24
```

The scalers and weights you have already fitted go along, so the chain can leave out the `prepare` step.
The config of every step is frozen when you submit. The walltime is for all steps together. With `--gpus 4` the steps
with `vram` spread over the four cards, each on one of them. A step without `vram` runs alone on all four, or on as many
as its override `experiment_config.devices=2` says. The log of every step comes back under
`output/logs/chain`.

With `--total` the chain goes on in the next job: the steps that are done are skipped, and the trainings continue, each
from its own checkpoint. A step that failed, or that cannot continue, such as `test`, starts again in the next job.
A step `train-kfold` or `tune` cannot be used with `--total`. No step starts in the last 15 minutes of a job.

## More than one GPU

A job gets one GPU by default, and up to those of a whole node with `--gpus`. It starts when all of them are free on the
same node, so it can wait longer in the queue than several jobs with one GPU each. The GPUs
[divide the batch](../config/dataset.md#mixing), so the training takes the same steps as on one GPU.

The job counts the GPUs it was actually given, and writes this line to `run.out`:

```text
Asked for 4 GPU(s), the node gave 4, running 4 rank(s).
```

With fewer, a training or a chain ends there and is sent again, because a training can only continue on as many GPUs
as it started on. All other commands run on the GPUs they got.

`--nodes` trains one model on several nodes, each with `--gpus` GPUs:

```shell
seesawml arc train --gpu-type v100 --nodes 12 --did user.<nickname>:<dataset>
```

!!! warning "The network can be slower than the GPUs"
    After every step the GPUs exchange the gradients of the whole model. Within a node this is fast, but between the
    V100S nodes of Arnes it takes half a second for 25 million parameters. For several trainings, `--chain` gives each
    of them a GPU of its own and loses nothing.
