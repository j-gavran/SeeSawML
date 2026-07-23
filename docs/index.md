# Welcome to SeeSawML documentation

A modular PyTorch Lightning toolkit for HEP analyses. Multi-source, multi-modal, multi-task training that runs end-to-end from raw ROOT or converted HDF5 inputs to an exported ONNX model, with every step driven by YAML.

---

## Start here

<div class="grid cards" markdown>

-   :rocket: **New to SeeSawML?**

    ---

    Install the package, set the [environment variables](start/environment.md), then walk through the quickstart to run the full pipeline on your dataset.

    [Install](start/install.md) · [Quickstart](start/quickstart.md)

-   :cloud: **Running on lxplus?**

    ---

    Follow the lxplus-specific notes for EOS staging, condor submission, and the singularity environment.

    [lxplus guide](start/lxplus.md)

-   :gear: **YAML configuration**

    ---

    Every command is driven by a YAML config. The reference covers each block, its defaults, and worked examples.

    [Config reference](config/index.md) · [YAML](start/config_yaml.md)

-   :computer: **Command reference**

    ---

    Prepare: `convert` · `scale` · `quantiles` · `weights`<br>
    Train & evaluate: `train` · `test` · `closure`<br>
    Combine: `topk-model-average`<br>
    Export: `onnx-export`

    [Reference](start/run.md)

</div>

---

## Highlights

<div class="grid cards" markdown>

-   :busts_in_silhouette: **Multi-source training**

    Mix run periods, and analysis channels in one optimizer step. Per-source feature scalers, optional source conditioning, per-source class weighting, and per-source gradient rebalancing.

-   :link: **Multi-modal inputs**

    Particle (jet, leptons, ...), and event-level features each get their own embedder and modality ID. Optional field-attention pool for "what matters per object kind".

-   :dart: **Multi-task heads**

    Classification plus optional auxiliary objectives: 4-momentum regression, resonance mass regression, MC-weight regression, and more.

-   :wrench: **Backbones**

    [Deep Sets](models/deep_sets.md) and [Particle Transformer](models/particle_transformer.md). Plug-and-play, same composer interface.

-   :package: **Data loading**

    Direct ROOT loading via uproot, or pre-converted HDF5 piles for faster I/O. Variable-length packing or padded dense layout, both end-to-end.

-   :chart_with_upwards_trend: **Deployment & tracking**

    ONNX export with closure plotting, MLflow / Comet logging, HTCondor job submission, and a Hydra-style overridable config tree.

</div>

---

## Documentation map

<div class="grid cards" markdown>

-   :seedling: **Getting Started**

    Install, environment variables, quickstart, lxplus notes, the YAML model.

    [Open](start/install.md)

-   :microscope: **Models**

    Per-backbone architecture notes (Deep Sets, Particle Transformer, and more).

    [Open](models/deep_sets.md)

-   :bar_chart: **Evaluation**

    Discriminants, significance, ONNX export pipeline.

    [Open](evaluation/discriminants.md)

-   :notebook_with_decorative_cover: **Config Reference**

    Per-section YAML options, defaults, and worked examples.

    [Open](config/index.md)

-   :books: **API Reference**

    Auto-generated module documentation from the source.

    [Open](api/training/train.md)

</div>

---

## Extending SeeSawML

You can register your own models, tasks, trackers, processors, and commands through the [registry](api/configuration/registry.md). The [template repository](https://gitlab.cern.ch/ijs-f9-ljubljana/template-seesawml) is a complete, runnable example to copy from.

## Contributing

All contributions are welcome. If you find a bug or have a feature request, please open an issue on the [GitLab repository](https://gitlab.cern.ch/ijs-f9-ljubljana/SeeSawML/-/issues/). If you would like to contribute code, fork the repository and submit a merge request. Please follow the existing code style, run the pre-commit hooks before submitting, and update the documentation when you add new features.

## Releases

Tags follow `vX.Y.Z`. Releases are made only for major (`X`) and minor (`Y`) updates - patch updates go to `main` without a formal release. Before starting a new study, check that you're on the latest release. The docs follow `main`, so some pages may describe features not yet in a tagged release. Those are flagged where applicable.

## Contact

[jan.gavranovic@cern.ch](mailto:jan.gavranovic@cern.ch)
