<div align="center">

# SeeSawML

**A machine learning toolkit for high energy physics analyses**

[![Documentation](https://img.shields.io/badge/docs-seesawml.docs.cern.ch-blue)](https://seesawml.docs.cern.ch/)
[![Pipeline](https://gitlab.cern.ch/ijs-f9-ljubljana/SeeSawML/badges/main/pipeline.svg)](https://gitlab.cern.ch/ijs-f9-ljubljana/SeeSawML/-/pipelines?ref=main)
[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-Apache%202.0-green)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19329083.svg)](https://doi.org/10.5281/zenodo.19329083)

[Documentation](https://seesawml.docs.cern.ch/) |
[Installation](https://seesawml.docs.cern.ch/start/install/) |
[Quickstart](https://seesawml.docs.cern.ch/start/quickstart/) |
[Commands](https://seesawml.docs.cern.ch/start/run/) |
[Configuration](https://seesawml.docs.cern.ch/config/)

</div>

SeeSawML trains neural networks on high energy physics data, from ROOT files to an ONNX model that runs in your analysis framework. It is built on PyTorch and Lightning. You describe the data, the model and the training in YAML, and run every step with one `seesawml` command.

## Features

- **Many datasets in one training.** Mix run periods, analysis channels or whole datasets in every step, each with its own feature scaling and class weights.
- **All parts of an event.** Jets, leptons and event-level features each get their own embedding.
- **Models for particle physics.** [Particle Transformer](https://seesawml.docs.cern.ch/models/particle_transformer/) and [Deep Sets](https://seesawml.docs.cern.ch/models/deep_sets/) for jets, leptons and other particles, and a [DNN](https://seesawml.docs.cern.ch/models/dnn/) for flat features.
- **Several tasks at once.** Classification, MC weight regression, masked particle modelling and [other auxiliary tasks](https://seesawml.docs.cern.ch/config/tasks/).
- **From one GPU to the grid.** Train on one GPU or on many with DDP, locally or on [HTCondor](https://seesawml.docs.cern.ch/start/lxplus/), [Slurm](https://seesawml.docs.cern.ch/start/slurm/) and [ARC](https://seesawml.docs.cern.ch/start/arc/), and follow the runs with MLflow or Comet.
- **Results you can use.** [ONNX export](https://seesawml.docs.cern.ch/config/onnx/), and plots of the inputs, the scores and the significance.

## Performance

- **Compiled end to end.** [`torch.compile`](https://seesawml.docs.cern.ch/config/backbone/) turns the model and all of its losses into one graph, which can also run as CUDA graphs.
- **Varlen attention.** Events of any length are packed one after the other, so attention needs no padding and no masks.
- **A Triton kernel.** FlashAttention for packed events, with the learned pairwise bias of the Particle Transformer built in.
- **Fast training.** Mixed precision, the Muon+AdamW optimizer and DDP.
- **Fast data loading.** HDF5 files that are already shuffled and packed, so a batch needs little work on the CPU.

## Installation

SeeSawML needs Python 3.12 or newer, and for training preferably a GPU. Add it to your analysis repository as a submodule:

```shell
git submodule add https://gitlab.cern.ch/ijs-f9-ljubljana/SeeSawML.git modules/SeeSawML
cp modules/SeeSawML/config.sh .
```

Set your paths in `config.sh`, then source it in every new shell:

```shell
source config.sh
```

The first time, this creates a virtual environment with [uv](https://docs.astral.sh/uv/) and installs everything. The [installation guide](https://seesawml.docs.cern.ch/start/install/) also covers containers, AMD GPUs and older NVIDIA GPUs.

## Quickstart

Write the configs of a new analysis, here for events with jets. Use `--format flat` if you only have event-level features.

```shell
seesawml first-time-setup --format jagged
```

Fill in every `???` in the new files, such as the paths of your ROOT files and the names of your classes. Then run the steps one after the other, each with `--config-name config_jagged`:

```shell
seesawml --config-name config_jagged prepare
```

| Command | What it does |
|---|---|
| `convert` | Converts ROOT files to HDF5, for faster training. Optional |
| `prepare` | Computes the feature scaling and the class weights |
| `train` | Trains the model |
| `test` | Evaluates a trained model |
| `onnx-export` | Exports the model to ONNX |
| `plot` | Plots the inputs and the scores of the model |

`seesawml --help` lists all commands, and `seesawml <command> --help` shows the options of one.

`test`, `onnx-export` and `plot` also need the path of your trained model, see the [quickstart](https://seesawml.docs.cern.ch/start/quickstart/).

Change any setting on the command line, without editing a file:

```shell
seesawml --config-name config_jagged train training_config.training.max_epochs=50
```

No data at hand? `seesawml download-dataset --list` shows public jet datasets that you can download, such as JetClass.

## Extending SeeSawML

Add your own models, tasks, processors and commands through the [registry](https://seesawml.docs.cern.ch/api/configuration/registry/), without changing SeeSawML. The [template repository](https://gitlab.cern.ch/ijs-f9-ljubljana/template-seesawml) is a complete example to start from.

Files are read with [F9Columnar](https://gitlab.cern.ch/ijs-f9-ljubljana/F9Columnar), our library for fast loading of ROOT, HDF5 and parquet files.

## Contributing

Bug reports and ideas are welcome as [issues](https://gitlab.cern.ch/ijs-f9-ljubljana/SeeSawML/-/issues), code as merge requests. Please run the checks first:

```shell
pre-commit install            # once, it checks the style and the types at every commit
source tests/test_config.sh   # paths for the tests
pytest tests/models           # the tests of the part that you changed
```

## Citation

If SeeSawML helped your work, please cite its [Zenodo record](https://doi.org/10.5281/zenodo.19329083):

```bibtex
@software{SeeSawML,
  author       = {Gavranovic, Jan},
  title        = {SeeSawML: A Machine Learning Toolkit for High Energy Physics Analyses},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.19329083},
  url          = {https://doi.org/10.5281/zenodo.19329083},
}
```

## License

Copyright 2024-2027 Jan Gavranovic and SeeSawML contributors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
