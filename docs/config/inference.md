# `backbone_config.inference` and `onnx-export`

The block `backbone_config.inference` says how to wrap the trained model for one source
and one task. The wrapper is the deployable form of the model. Its keys are in the
[`backbone_config`](backbone.md#inference) page.

[`seesawml onnx-export`](../start/run.md#seesawml-onnx-export) reads the block and makes an ONNX graph out of
it. [`seesawml plot`](analysis.md) does not use the wrapper: it scores the events with the training forward of the
model, and composes a weight head with `analysis_config.plot.weight_task`.

## `onnx-export`

The command [`seesawml onnx-export`](../start/run.md#seesawml-onnx-export) writes two files for each source in
`source_names`: an ONNX graph for that source and one task, and a JSON metadata file next to it.

| Key | Default | Description |
|-----|---------|-------------|
| `source_names` | (required) | The sources to export, one graph each. Each must match a `name` in `dataset_config.sources`. Give a list, for example `[typeIIseesaw_2L_Run2, typeIIseesaw_2L_Run3]`, or a mapping from label to source, for example `{Run2: typeIIseesaw_2L_Run2}`. A list labels each source with its own name. The label names the files and goes into the metadata file as `source_label`. The export resolves each source to a `source_id` and writes both into the metadata file. |
| `source_id` | `null` | The id-keyed index of the source. `null` reads the ID of each source from the model. If you set it, it must agree with the ID of each source, or the export stops with an error. |
| `task` | (required) | The one task head to export. Must match a `name` or a `task_name` in `tasks_config.tasks`. The name goes into the metadata file as `task_name`. |
| `num_classes` | `null` | The number of classes. An integer puts the softmax into the graph. `null` gives the raw logits. See the table below. |
| `ml_mass` | `null` | A fixed mass hypothesis in GeV, written into the graph. The flat inputs must hold a column whose name contains `mlmass`, in any combination of capital and small letters. `null` gives no mass hypothesis. |

### What Comes Out of the Graph

`num_classes` and `weight_task` together decide the name of the output tensor and the
`output` field of the metadata file:

| `num_classes` | `weight_task` | Output tensor | Sidecar `output` |
|---|---|---|---|
| `null` | any | `logits` | `logits` |
| an integer | not set | `probs` | `probabilities` |
| an integer | set | `probs` | `physical_posterior` |

Without `weight_task`, a `num_classes` of more than 2 gives a softmax. A smaller value gives a
sigmoid, and the graph removes the last axis. With `weight_task`, the graph always gives a softmax
over the $K$ composed logits, also for two classes, so `probs` has the shape `(B, K)`.

The metadata file holds the class labels, the names of the input features, the maximum number of
objects of each modality, the resolved `source_name`, `source_id`, and `task_name`, the
per-class training yields of that source, and the commit hash of the SeeSawML checkout.
A composed export also holds the block `weight_correction`, which records the settings of
the composition. See [the ONNX metadata reference](onnx.md) for every field.

!!! warning "What the export needs"
    - Without `--checkpoints`, `backbone_config.checkpoint.load` must name the checkpoint file, and `save_path` must find it.
    - A model with jagged modalities needs [`composer.expected_max_tokens`](features.md#composer). The export pads the objects of each modality to that length, and it stops with an error when the block is absent or when it does not name a jagged modality.
    - The training yields must hold the chosen source, when the task has yields at all. A task with yields for other sources but not for this one stops the export with an error. A task with no yields is permitted, and the metadata file then holds no `training_yields`.

!!! note "A varlen model exports without a change"
    The graph runs on the dense path. A backbone trained on the varlen layout is rebuilt
    with `use_varlen=false` before the export, and the rebuild copies every trained weight.

!!! tip "Command line flags"
    `--checkpoints` selects run directories or checkpoint files. Glob patterns are allowed.
    `--checkpoint` selects the `best` or the `last` checkpoint of a run directory, and the default is `best`.
    `--sources` exports one graph for each source.
    `--output-dir` selects where the two files go. Without it they go to `<run directory>/onnx`.
    `--name` selects the base name of the two files. The default is the name of the run directory. The export adds the
    source and the task to it.
    `--opset` selects the ONNX opset version, and the default is `17`.
    The [command reference](../start/run.md#seesawml-onnx-export) shows an example for all the folds of a training.

!!! note "An empty class list gives a warning"
    The export reads the class names of the task from `tasks_config`. Without them the
    metadata file holds an empty `class_labels` map, and the export writes a warning. The graph
    itself still works.

## Composed Posterior

A classifier trained on events of very different MC weight does not give the physical
mixture of the classes. The wrapper corrects this in the graph when you set `weight_task`.
It multiplies the mean weight of each class into the output of the classifier:

$$
z_k - \log c_{sk} + \log\max\!\big(\bar w_k(x),\ \varepsilon\,f_{sk}\big)
$$

The softmax of that expression is the physical posterior
$\pi(k\mid x) \propto \bar w_k(x)\, q(k\mid x)$. Three things happen in the formula:

1. The wrapper removes $c_{sk}$, the per-source class weight that `class_weights: auto`
   put into the training loss. The wrapper knows the source, so it knows the constants.
   A classifier trained without `class_weights: auto` has no $c_{sk}$, and the term goes away.
2. The wrapper multiplies in $\bar w_k(x)$, the mean weight that the
   [weight head](tasks.md#weight-regression-heads) learned for the class.
3. The wrapper holds $\bar w_k(x)$ at a floor of $\varepsilon f_{sk}$, so the logarithm
   always has a positive argument.

The floor scale $f_{sk}$ comes from the head. It is $Z_{sk} = \mathbb{E}[W \mid s, k]$ for
[`mean_weight_regression`](tasks.md#mean_weight_regression), and
$\lambda_{sk} = \operatorname{median}|W|$ for
[`mdn_weight_regression`](tasks.md#mdn_weight_regression).

| Key | Default | Description |
|-----|---------|-------------|
| `weight_task` | `null` | The `task_name` of a `mean_weight_regression` or a `mdn_weight_regression` task, for example `weight_reg`. The composition runs when this key has a value. The head must carry a resolved floor scale: `standardize_by_z: true` or an explicit `z_per_class` for the direct-mean head, and `lambda_from_weights: true` for the MDN. |
| `composition_eps` | `1.0e-4` | The factor $\varepsilon$ of the floor. |

`seesawml plot` composes the same posterior with `analysis_config.plot.weight_task`, see [Model fields](analysis.md#model-fields).
