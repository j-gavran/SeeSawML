---
hide:
  - navigation
  - toc
---

<div class="seesawml-hero" markdown>

<div class="seesawml-hero__text" markdown>

# SeeSaw<span class="seesawml-hero__ml">ML</span>

<p class="seesawml-hero__tagline">A modular PyTorch toolkit for HEP analyses.</p>

Multi-source, multi-modal, multi-task training that runs end-to-end from ROOT or converted HDF5 inputs to an exported ONNX model, with every step driven by YAML.

[Installation :material-arrow-right:](start/install.md){ .md-button .md-button--primary }
[Quickstart](start/quickstart.md){ .md-button }
[:fontawesome-brands-gitlab: GitLab](https://gitlab.cern.ch/ijs-f9-ljubljana/SeeSawML){ .md-button }

</div>

![SeeSawML logo](images/seesawml_logo.png){ .seesawml-hero__logo .off-glb }

</div>

## From ROOT to ONNX

The basic workflow is five commands. Each command reads its settings from the YAML config.

<div class="seesawml-pipeline" markdown>

1.  [`convert`](start/run.md#seesawml-convert)

    Converts the inputs to HDF5. Optional.

2.  [`prepare`](start/run.md#seesawml-prepare)

    Computes the preprocessing statistics.

3.  [`train`](start/run.md#seesawml-train)

    Trains the model.

4.  [`onnx-export`](start/run.md#seesawml-onnx-export)

    Exports the model to ONNX.

5.  [`plot`](start/run.md#seesawml-plot)

    Plots the inputs and the scores of the model.

</div>

The [command reference](start/run.md) lists all commands and their flags.

## Start Here

<div class="seesawml-columns" markdown>

-   :material-rocket-launch-outline:{ .lg .middle } **New to SeeSawML?**

    Install the package, set the [environment variables](start/environment.md), then walk through the quickstart to run the full pipeline on your dataset.

    [Install](start/install.md) · [Quickstart](start/quickstart.md)

-   :material-server-network:{ .lg .middle } **Running on a cluster?**

    Submit jobs with HTCondor on lxplus, Slurm on NERSC Perlmutter, or ARC on the Vega and Arnes HPCs.

    [lxplus](start/lxplus.md) · [Slurm](start/slurm.md) · [ARC](start/arc.md)

-   :material-file-cog-outline:{ .lg .middle } **YAML configuration**

    Every command is driven by a YAML config. The reference covers each block, its defaults, and worked examples.

    [Framework](config/index.md) · [YAML](start/config_yaml.md)

</div>

## Highlights

<div class="seesawml-columns" markdown>

-   :material-source-merge:{ .lg .middle } **Multi-source training**

    Mix run periods, and analysis channels in one optimizer step. Per-source feature scalers, optional source conditioning, per-source class weighting, and per-source gradient rebalancing.

-   :material-shape-outline:{ .lg .middle } **Multi-modal inputs**

    Particle (jet, leptons, ...), and event-level features each get their own embedder and modality ID.

-   :material-target:{ .lg .middle } **Multi-task heads**

    Classification plus optional auxiliary objectives: 4-momentum regression, resonance mass regression, MC-weight regression, and more.

-   :material-graph-outline:{ .lg .middle } **Backbones**

    A [DNN](models/dnn.md) for flat features, [Deep Sets](models/deep_sets.md) and [Particle Transformer](models/particle_transformer.md). Plug-and-play, same composer interface. Easy to add your own backbone.

-   :material-database-arrow-right-outline:{ .lg .middle } **Data loading**

    Direct ROOT loading via uproot, or pre-converted HDF5 piles for faster I/O. Events of any length are packed one after the other, without padding between them.

-   :material-chart-line:{ .lg .middle } **Deployment & tracking**

    ONNX export, plots of any observable, MLflow / Comet logging, HTCondor job submission, and a Hydra-style overridable config tree.

</div>

## Documentation Map

<div class="seesawml-columns" markdown>

-   :material-school-outline:{ .lg .middle } **Getting Started**

    Install, environment variables, quickstart, lxplus notes, the YAML model.

    [Open](start/install.md)

-   :material-book-open-variant:{ .lg .middle } **Framework**

    Per-group YAML options with defaults and worked examples, the architecture notes for each backbone, and the evaluation references.

    [Config groups](config/index.md) · [Architectures](models/deep_sets.md) · [Evaluation](config/discriminants.md)

-   :material-api:{ .lg .middle } **API**

    Auto-generated module documentation from the source.

    [Open](api/training/train.md)

</div>

## Extending SeeSawML

You can register your own models, tasks, trackers, processors, and commands through the [registry](api/configuration/registry.md). The [template repository](https://gitlab.cern.ch/ijs-f9-ljubljana/template-seesawml) is a complete, runnable example to copy from.

## Contributing

All contributions are welcome. If you find a bug or have a feature request, please open an issue on the [GitLab repository](https://gitlab.cern.ch/ijs-f9-ljubljana/SeeSawML/-/issues/). If you would like to contribute code, fork the repository and submit a merge request. Please follow the existing code style, run the pre-commit hooks before submitting, and update the documentation when you add new features.

## Releases

Tags follow `vX.Y.Z`. Releases are made only for major (`X`) and minor (`Y`) updates - patch updates go to `main` without a formal release. Before starting a new study, check that you're on the latest release. The docs follow `main`, so some pages may describe features not yet in a tagged release. Those are flagged where applicable.

## Contributors

- Jan Gavranovic (project owner): [jan.gavranovic@cern.ch](mailto:jan.gavranovic@cern.ch)
- Lenart Jerala: [lenart.jerala@cern.ch](mailto:lenart.jerala@cern.ch)
