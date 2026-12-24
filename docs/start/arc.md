# ARC

This guide covers running SeeSawML on the [Vega HPC](https://doc.vega.izum.si/) using [ARC](https://www.nordugrid.org/arc/arc7/).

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
```

Point `--image-url` at your own copy. The first job downloads it, later jobs reuse the cached one (see `--image-cache check`).

### 3. Upload the dataset

Start by setting up `lsetup rucio` in an `el9` container. The dataset goes on `SIGNET_LOCALGROUPDISK`.

The dataset name is yours to choose. Give it as the first argument, before the files, and rucio
creates it and attaches everything you upload to it:

```shell
rucio upload --rse SIGNET_LOCALGROUPDISK --scope user.<nickname> --register-after-upload user.<nickname>:<dataset> ml_data/p*.hdf5
```

!!! Example "Jetclass piles dataset example"
    An example with my nickname and the jetclass piles:

    ```shell
    rucio upload --rse SIGNET_LOCALGROUPDISK --scope user.jgavrano --register-after-upload user.jgavrano:user.jgavrano.jetclass.hdf5.v1 jetclass/*
    ```

Without that argument the files are uploaded on their own and no dataset exists to submit against.
Check what you got with:

```shell
rucio list-dids user.<nickname>:*        # the datasets in your scope
rucio list-files user.<nickname>:<dataset>   # the files in one of them
```

`user.<nickname>:<dataset>` is exactly what `--did` takes later. `seesawml arc` runs the same
`rucio list-files` to turn it into one staged input per file.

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

Unlike `slurm` and `condor`, this submits the job. Use `--dry-run` to write the files and stop.

!!! Example "Typical commands"

    ```shell
    # one A100, 24 hours, piles staged from rucio, follow the job to the end
    seesawml arc train --did user.<nickname>:<dataset> -- training_config.training.max_epochs=50

    # ask for the whole node and four GPUs, submit and walk away
    seesawml arc train --gpus 4 --walltime "48 hours" --no-wait --did user.<nickname>:<dataset>

    # evaluate a locally trained checkpoint on two files
    seesawml arc test --did user.<nickname>:<dataset> --max-files 2 --checkpoint models/best.ckpt

    # a ROOT dataset rather than HDF5 piles, nothing extra to say
    seesawml arc plot --did user.<nickname>:<root dataset>

    # see what would be submitted, without submitting it
    seesawml arc train --did user.<nickname>:<dataset> --dry-run
    ```

| Flag | Meaning |
| --- | --- |
| `-t`, `--tag` | ARC job name. Defaults to the run name for `train`, `validate` and `test`, else `seesawml_<subcommand>`. |
| `-C`, `--cluster` | Computing element, repeatable. ARC picks between the ones given. Default is all four Vega ones. |
| `-q`, `--queue` | Queue on it. Follows `--gpus` on its own: `gpu`, or `cpu` when it is 0. |
| `-g`, `--gpus` | GPUs to ask for. See [More than one GPU](#more-than-one-gpu). |
| `-c`, `--cpus` | Slots. 32 gives one A100 and 32 cores, 64 asks for a whole node. |
| `--walltime` | Always write a unit. A bare number means minutes. |
| `--memory` | RAM per slot in MB. Default 8000. |
| `--disk` | Session directory scratch in MB. Default is whatever the node offers. |
| `--image-url` | Where the container image is staged from. Upload it once with `arccp`. |
| `--image-cache` | `check` on the first job after uploading a rebuilt image, so the site restages it. |
| `--cache` | Cache policy for the staged dataset. `invariant` symlinks it, `check` copies every file. |
| `-d`, `--did` | Rucio dataset to stage, as `<scope>:<name>`. |
| `--file-list` | Stage the names listed in this file instead of asking rucio. Still needs `--did`, for the scope. |
| `--max-files` | Stage only the first N files of the dataset. |
| `--data-glob` | Pattern the worker points `data.paths` at. Derived from the staged files when not given. |
| `--keep-data-paths` | Leave `data.paths` alone, for a config that already names files the job can reach. |
| `--prepared` | Carry the scalers and class weights from `$ANALYSIS_ML_RESULTS_DIR` into the job. |
| `--checkpoint` | Local checkpoint staged into the job. |
| `-i`, `--input` | Extra file to stage, as `TARGET=SOURCE`, repeatable. The target must be flat. |
| `-o`, `--output` | Extra file to bring back from the session directory, repeatable. Must be flat. |
| `-b`, `--bind` | Extra path to bind into the container, as `SRC[:DST]`, repeatable. |
| `--out-dir` | Where `arcget` writes `<arcid>/`. Default `$ANALYSIS_ML_OUTPUT_DIR/arc/out`. |
| `--poll` | Seconds between `arcstat` calls. |
| `--max-resubmit` | Times a failed job is submitted again before giving up. |
| `--dry-run` | Write the job files, submit nothing. |
| `--no-wait` | Submit and exit instead of tracking the job. |

## Scalers and class weights

`seesawml prepare` fits feature scalers, quantile bins and class weights and writes them under
`$ANALYSIS_ML_RESULTS_DIR`. `--prepared` carries them in:

```shell
seesawml prepare --config-name <config>     # once, on a login node
seesawml arc train --prepared --did user.<nickname>:<dataset>
```

## Preparing on the grid instead

When the piles only exist on the grid, run `prepare` there as well. It needs no GPU, so send it to
the `cpu` queue:

```shell
seesawml arc prepare --gpus 0 --did user.<nickname>:<dataset>
```

`--queue` follows `--gpus`, so `--gpus 0` already means the `cpu` queue and a CPU job never waits for
a GPU it will not use. The scalers come back inside `results.tar`. Unpack them into your local
results directory, and the next training job can use `--prepared`:

```shell
tar -xf <out-dir>/<arcid>/results.tar -C "$ANALYSIS_ML_RESULTS_DIR" --strip-components=2 output/results
```

## Tracking a job

With neither `--dry-run` nor `--no-wait`, the command follows the job and downloads the result when
it finishes. Otherwise it prints the four commands that do it by hand:

```shell
arcstat -j <joblist> <job id>    # what state it is in
arccat  -j <joblist> <job id>    # its output while it runs
arcget  -j <joblist> -D <dir> <job id>   # download it when it is done
arckill -j <joblist> <job id>    # stop it
```

The job list is per job rather than the shared `~/.arc/jobs.dat`, so your own `arcstat -a` is
unaffected.

Results come back as `<out-dir>/<arcid>/results.tar`, holding the whole `output` tree:
checkpoints, metrics and logs. `run.out` is next to it.

## More than one GPU

A job gets one A100 by default. The site offers a runtime environment for more, `ENV/MULTIGPU`, which
`--gpus 4` asks for along with a whole node. The site marks it as installed but not verified, so it
may hand back a single GPU anyway.

The job handles that. It counts the GPUs it was actually given and starts that many ranks, so asking
for four and receiving one still trains rather than failing. Look for this line in `run.out`:

```text
Asked for 4 GPU(s), the node gave 1, running 1 rank(s).
```

`experiment_config.devices` is set from that count on the node, not written into the frozen config at
submission time, for the same reason.
