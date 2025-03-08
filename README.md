# SeeSaw Machine Learning Repository

This repository contains machine learning analysis code for the SeeSaw project.

#### Table of contents

- [Setup](#setup)
  - [Installation](#installation)
  - [Formatting and linting](#formatting-and-linting)
  - [Type checking](#type-checking)
  - [pre-commit setup](#pre-commit-setup)
- [Converting to HDF5](#converting-to-hdf5)
- [How to run](#how-to-run)
  - [Hydra configuration](#hydra-configuration)
  - [Using MLFlow](#using-mlflow)
- [Plotting](#plotting)
- [Dataset configuration](#dataset-configuration)
  - [HDF5 structure](#hdf5-structure)
  - [Feature scaling](#feature-scaling)
  - [Dataset partitioning](#dataset-partitioning)
  - [Configuring features](#configuring-features)
- [Fake factor training](#fake-factor-training)
  - [Numerator/denominator training](#numeratordenominator-training)
  - [Ratio training](#ratio-training)
  - [Models](#models)
  - [Training parameters](#training-parameters)
  - [Warmup schedulers](#warmup-schedulers)
  - [Loss functions](#loss-functions)
- [Event mapping to flow latent space](#event-mapping-to-flow-latent-space)
- [Hyperparameter tuning](#hyperparameter-tuning)

## Setup

### Installation

Make a virtual environment:

```shell
python3 -m venv venv
```

Activate it:

```shell
source venv/bin/activate
```

And install the requirements with:

```shell
pip install -r requirements.txt
```

This will install the necessary packages and make [f9columnar](https://gitlab.cern.ch/ijs-f9-ljubljana/F9Columnar) available to you by `import`-ing.

### Formatting and linting

Formatting is done with [black](https://github.com/psf/black) and linting with [flake8](https://github.com/PyCQA/flake8). When in VSCode type `Ctrl+Shift+X` to open extensions. Type `@recommended` and install all workspace recommended extensions. To check the settings go to `.vscode/settings.json`.

### Type checking

All Python code should ideally be type-hinted and checked with [mypy](https://mypy.readthedocs.io/en/stable/).

To run it on the codebase, use:

```bash
mypy --install-types --ignore-missing-imports .
```

### pre-commit setup

To install pre-commit hooks, run:

```bash
pre-commit install
```

Now pre-commit will run automatically on git commit. To run pre-commit manually on all files, use:

```bash
pre-commit run --all-files
```

## Converting to HDF5

The conversion of root files from TNAnalysis (see [here](https://gitlab.cern.ch/atlas-dch-seesaw-analyses/SeeSawAnalysis/-/blob/main/analysis/SeeSaw/fakes/Fakes_ML_Preselection.py?ref_type=heads)) is done by the `hdf5_converter.py` script. For the input it needs a directory where root files are stored and the output HDF5 file location. The script produces a single HDF5 file with two datasets: `data` and `mc` each having multiple mini-datasets (piles). Input and output branches are configured separately for electrons and muons with the `hdf_el_config.yaml` and `hdf_mu_config.yaml` files. To add more branches to the HDF5 file, write a custom `Processor` class (it should include all the physics logic) and add it to the `ProcessorsGraph`. Examples for electron histograms and fake factors are in the `el_fake_{hists,factors}.py` files. You can run this script with:

```shell
python seesaw/fakes/hdf5_converter.py --<parameter> <your_value>
```

At IJS the preselection root files are stored on `ceph`:

- R21: `/ceph/grid/home/atlas/jdebevc/analysis/typeIIIseesaw/results/v1_fakes/SeeSaw/Fakes_ML_Preselection/jobs/download`
- R25: `/ceph/grid/home/atlas/jang/seesaw-ntuples/R25/SeeSaw/Fakes_ML_Preselection/jobs/download`

## How to run

### Hydra configuration

Parameter configuration is handled by [Hydra](https://hydra.cc/). It can be invoked with the following command from the top level directory:

```shell
python seesaw/fakes/fakes_trainer.py <config>
```

where `<config>` are the configuration settings passed to the main script from the `config` directory. For example, to run the numerator training on the Seesaw fakes dataset use:

```shell
python seesaw/fakes/fakes_trainer.py dataset_config=seesaw_dataset model_config=num
```

All the parameters can be changed from the command line. For example, to change the number of epochs to 10, use:

```shell
python seesaw/fakes/fakes_trainer.py model_config.training_config.max_epochs=10
```

Alternatively, you can also modify the `.yaml` configuration files directly.

### Using MLFlow

[MLFlow](https://mlflow.org/) is used to track the progress of training. `mlflow` server can be started with the following command: `mlflow ui`. The `mlflow` server is running on `http://127.0.0.1:5000` by default. Coresponding `experiment_name` and runs directory `save_dir` are set in `experiment_config` field.

## Plotting

The `Tracker` class is a simple class that can be used to track progress of training. It can be used to evaluate the performance of a model during training, and to visualize the results. The `Tracker` class is defined in the `tracker.py` file. It runs on evaluation mode every `check_metrics_n_epoch`. All plots made by the `Tracker` are saved to `tracker_path` directory and can be viewed with MLFlow under `artifacts` of the model.

## Dataset configuration

### HDF5 structure

HDF5 file loading is supported. The custom HDF5 file is made from mini-datasets (called piles). Each pile consists of a set of random events from the upstream root files. There are two separate datasets for MC and data saved in a single HDF5 file each consisting of more mini-datasets (piles).  

The code loads each pile into memory (in parallel by pytorch workers) and further splits it into batches of `batch_size` events.

HDF5 file is set in `files` field and should ideally be saved locally for faster loading (e.g. save it to `/data0` and not `/ceph`).

### Feature scaling

Feature scaling is performed separately before training on the whole dataset with the `dataset_scaling.py` script. The script will save the scaling parameters to a `.p` file that is loaded by the dataloader. This script needs to run before training. Feature scaling parameters can be set in the `feature_scaling` field of the dataset config. See [this](https://scikit-learn.org/stable/api/sklearn.preprocessing.html) for more information on scalers. To plot the scaling results use the `closure` flag and run the script again. Categorical features are also handled by this script as well (label encoding).

### Dataset partitioning

Dataset partitioning (splitting into train/val/train datasets) is done per number of piles. It is set with `split_n_piles`. The `split_n_piles` is a dictionary of three string keys (`train`, `val` and `test`), where the first two are the number of piles for training and validation datasets, and the third is the number of piles for the test dataset. If `split_n_piles` is not given or is `null` there is no partitioning and the whole dataset is used for training.

### Configuring features

Features (variables) are set with `column_names`. These are the same as in `hdf_<el,mu>_config.yaml`. Note that `weights` and `el_type` become labels and are removed from the feature matrix. The dataloader will load a `WeightedBatchType` object that contains the feature matrix (`X`), data/mc labels (`y`), weights (`w`), tight/loose labels (`y_lt`) and a `reports` dictionary. Reports contain useful information on what is happening with HDF5 file loading. It contains the following keys:  

- `worker_id`: worker id that is loading the pile
- `data_pile`: current data pile string name (e.g. `data/pile_<N>`)
- `mc_pile`: current mc pile string name (e.g. `mc/pile_<N>`)
- `batch_size`: expected number of events in the current batch (can be less)
- `total`: total number of events in the current pile
- `current`: current number of events loaded from the pile
- `column_names`: column names of the feature matrix in the loaded pile
- `use_data`: flag if data pile is used
- `use_mc`: flag if mc pile is used
- `use_loose`: flag if loose events are used
- `use_tight`: flag if tight events are used
- `data_label`: integer label for data events (0 or 1) set by `data_label` in `dataset_kwargs` field
- `mc_label`: integer label for mc events (1 or 0) set by `mc_label` in `dataset_kwargs` field
- `categ_column_idx`: array of indices of categorical columns in the feature matrix
- `numer_column_idx`: array of indices of numerical columns in the feature matrix
- `categories`: array of categories for each categorical column
- `scaler`: `FeatureScaler` object with the the `sklearn` scaler object
- `categ_scaler`: custom categorical `FeatureScaler` object

Each column in feature matrix can be further rescaled by a floating value. This is done by setting `column_names_rescale` dictionary. The keys are the column names and the values are the scaling factors. The scaling is done before the initial scaling with `dataset_scaling.py` script. This is useful to convert from MeV (original units) to GeV or to scale the columns to the same order of magnitude.

Features can further be split into categorical (discrete) and numerical features (continuous). This is done with the `categ_columns` field. For example:

```yaml
column_names:
  - el_pt
  - met
  - el_caloCluster_eta
  - weights
  - el_type
  - N_jets
categ_columns:
  - N_jets
```

This will then internally propagate categorical and numerical array of indices to the reports dictionary. The `categ_columns` field is optional. If not given, all columns are treated as numerical.

Training precision can be set with the `precsision` field in `experiment_config`. It can be `32-true` (default), `16-mixed`, `16-true`, `bf16-mixed`, `bf16-true` or `64-true`.

## Fake factor training

### Numerator/denominator training

First we train the numerator (`data - MC` for tight) and denominator (`data - MC` for loose) models. Configuration is done in `num.yaml` and `den.yaml` files.

### Ratio training

After numerator and denominator models are trained and saved, the ratio model can be trained. Configuration is done in `ratio.yaml` file. It needs the numerator and denominator checkpoint paths that can be set by `load_checkpoint` in `num.yaml` and `den.yaml` respectively. Other parameters are the same as previously described. To change data weighting to MC weighting use `use_data_in_ratio` in dataset config.

To do a histogram closure test with the trained ratio model on the test data, run:

```shell
python seesaw/fakes/ratio_closure.py
```

### Models

Model architecture is set in `architecture_config`. For `MLP`:

```yaml
architecture_config:
 model: MLP
 layers_dim: list[int]
 act: str
 batchnorm: bool
 batchnorm_input: bool
 dropout: float
```

where `layers_dim` is a list of integers representing the number of neurons in each layer, `act` is the activation function, `batchnorm` is a flag for batch normalization, `batchnorm_input` is a flag for batch normalization on the input layer and `dropout` is the dropout rate. And for `ResNet`:

```yaml
architecture_config:
  model: ResNet
  res_layers: list[list[int]]
  act: str
  batchnorm: bool
  batchnorm_input: bool
  dropout: float
```

where `layers_dim` is changed to `res_layers`. For example `[[x, y, z], [z, y, x]]` will return a residual network with two residual blocks containing two layers (`x->y->z->z->y->x`). The rest of the parameters are the same as for `MLP`.

Alternatively, `n_layers`, `n_hidden`, `num_blocks` and `block_size` can also be used to define the architecture. For example:

```yaml
architecture_config:
  model: MLP
  n_layers: int
  n_hidden: int
  act: str
  batchnorm: bool
  batchnorm_input: bool
  dropout: float
```

is the same as above for `MLP`. Note that `n_layers` acts as an alias for `num_blocks` in `ResNet` model.

For feature tokenzier transformer the configuration is:

```yaml
architecture_config:
  model: FTTransformer
  embedding_dim: int
  transformer_depth: int
  ff_hidden_mult: int
  heads: int
  dim_head: int
  attn_dropout: float
  ff_dropout: float
```

Additionally all `architecture_config` fields take a `compile` flag that is used to compile the model. For further details and default parameters see `build_network` function [here](seesaw/fakes/models/utils.py).

Note that the `architecture_config` can also take an `act_out` parameter that is used as the activation function for the output layer. In addition to the torch activations there are also `Softabs`, `Abs`, `MinusSoftabs` and `MinusAbs` available that are used for making the output positive or negative. These activations should only be used with `bce` loss. Additionally, the first two should use `data_label: 1` and `mc_label: 0` and the last two should use `data_label: 0` and `mc_label: 1` in the `dataset_kwargs` field. If this not set correctly, wrong sign will get propagated to the loss function silently.

### Training parameters

Training is done for `max_epochs` and early stopping is done at `early_stop_patience`.

Model is checkpointed to `model_save_path` with `model_name` prefix name.

Training parameters are set in `training_config`:

```yaml
training_config:
  loss: str
  optimizer: str
  optimizer_params:
    lr: float
    weight_decay: float
  max_epochs: int
  early_stop_patience: int
  standard_norm: bool
  minmax_norm: bool
  scheduler: dict | null
  warmup_scheduler: dict | null
  model_save_path: str
  model_name: str
```

For available optimizer see [torch.optim](https://pytorch.org/docs/stable/optim.html#algorithms). For available schedulers see [torch.optim.lr_scheduler](https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate). For example:

```yaml
scheduler:
 scheduler_name: ExponentialLR
 interval: epoch
 scheduler_params:
  gamma: 0.9
```

will reduce the learning rate by a factor of 0.9 every epoch. Additionally some schedulers can also use `reduce_lr_on_epoch` parameter that will multiply the learning rate by this factor every epoch. For example:

```yaml
scheduler:
  scheduler_name: CosineAnnealingWarmRestarts
  interval: step
  scheduler_params:
    T_0: 1330
  reduce_lr_on_epoch: 0.8
```

### Warmup schedulers

The `warmup_scheduler` is used to warmup the learning rate. There are two available warmup schedulers: `AttentionWarmup` and `SqrtExpWarmup`. For example:

```yaml
warmup_scheduler:
 scheduler_name: SqrtExpWarmup
 scheduler_params:
  lr_mul: 1.0
  a: 2.5e-3
  c: 0.5e-4
  freeze_step: null
```

will warmup the learning rate with a square root exponential function. The learning rate will be multiplied by `lr_mul` and the function parameters are `a` and `c`. The learning rate will be frozen after `freeze_step` steps. If `freeze_step` is `null` the learning rate will not be frozen. Similarly for `AttentionWarmup` that uses linear ramp up until `n_warmup_steps` and then an inverse square root decay.

### Loss functions

A loss can be set in `training_config` with `loss` field. For available loss functions see [this](seesaw/fakes/models/loss.py). Every loss has a dedicated density ratio formula that has to match the selected loss type. Available loss functions are:
`bce`, `logistic`, `lsif`, `kliep`, `square`, `exp`, `savage`, `tangent` and `bregman`. For a good default use `bce`.

## Event mapping to flow latent space

To map events to the flow latent space, first train a flow model using the `flow.yaml` configuration file. After the flow is trained and saved, add a checkpoint path to the `load_checkpoint` and set `use_flow_latent_space` to `true` in the dataset config. This will then map the events to the flow Gaussian latent space before training the numerator, denominator and ratio models as a form of preprocessing.

## Hyperparameter tuning

Hyperparameter tuning can be done with [optuna](https://optuna.org/). The configuration is set in `optuna_config` field. For example:

```yaml
n_trials: int
n_jobs: int
timeout: int
direction: minimize | maximize
pruning: str
sampler: str
monitor: str

study_name: seesawElectrons
storage: sqlite:///db.sqlite3
```

It can be enabled by setting `tuning_config: optuna` under `defaults` in `training_config.yaml`. For all possible values see optuna [trials](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.trial.Trial.html#optuna.trial.Trial). New tuning parameters can be added by specifying the full config path under the `hyperparameters` field. For example:

```yaml
hyperparameters:
  model_config.training_config.optimizer_params.lr:
    suggest_type: loguniform
    low: 1e-5
    high: 1e-2
```

Multiple tuning jobs can be launched in parallel by using

```shell
python seesaw/fakes/run_tuning.py --n_jobs <n_jobs>
```

where `<n_jobs>` is the number of parallel jobs.

Tuning can be visualized using `optuna-dashboard` with the following command:

```shell
optuna-dashboard sqlite:///db.sqlite3
```

and can be accessed on `http://localhost:8080/` by default.
