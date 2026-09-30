# DNN Config

Set by `model: DNN` in `backbone_config`. The DNN reads flat event-level features only, so a DNN run needs settings in the dataset, features, and backbone configs. This page lists all of them. The [DNN](../models/dnn.md) page explains the model.

## `backbone`

These keys are read only by the DNN.

| Key | Default | Description |
|-----|---------|-------------|
| `model` | (required) | `DNN` |
| `depth` | `4` | Number of feed-forward blocks. The minimum value is `1`. |
| `ff_block_variant` | `GELU` | Activation of each block. One of `GELU`, `ReLU`, `GeGLU`, `SwiGLU`. See [Activations](../models/dnn.md#activations). |
| `ff_hidden_mult` | `1.0` | Hidden width of each block, as a multiple of `composer.dim`. |
| `dropout` | `0.0` | Dropout inside each block, after the activation and after the output layer of the block. |
| `norm_type` | `LayerNorm` | Norm at the input of each block. One of `LayerNorm`, `RMSNorm`, `null`. `null` removes the norm. |
| `residual` | `true` | Add a skip connection around each block. See [The Skip Connection](../models/dnn.md#the-skip-connection). |
| `standardize_continuous` | `false` | Standardize the continuous columns with a running z-score before the projection of the embedder. Needs `skip_embedder: true`. See [Standardizing the Continuous Fields](#standardizing-the-continuous-fields). |

The width of the body is `composer.dim`. The shared keys `compile`, `compile_kwargs`, and `recompile_limit` of [`backbone`](backbone.md#backbone) apply as usual. The DNN has no token stream, so it does not read `attention`, `pooling`, `moe`, and `source_conditioning_mode`.

The DNN does not support [`backbone_config.pretrained`](backbone.md#pretrained). The model keeps the field encoders, but not the composer that `pretrained` copies the weights through.

### Standardizing the Continuous Fields

The fields of an event often have very different units, for example a momentum in MeV next to an angle. Without scaling, the widest column controls the first linear layer. `standardize_continuous: true` puts a `BatchNorm1d` without learned gain and bias in front of the projection of the embedder. It centres and scales each continuous column with running statistics, and it leaves the one-hot columns as they are. A `periodic` field gives two columns, its $\sin$ and its $\cos$.

The z-score learns its statistics during the training, so it needs no fitting step. A `transform: standard` field needs `seesawml scale` instead.

!!! note "The statistics are shared by all sources"
    The running statistics mix all the sources. During the training, each source batch is standardized with its own batch statistics, because the model runs one forward pass for each source. For statistics that are fitted for each source separately, use `transform: standard`.

## Dataset Config

Each modality in `collate.modalities` must have an embedder, and the DNN reads only one embedder. Thus each source collates only the flat modality. The metadata (`modalities_metadata`) stays as for the other backbones. `layout` and `max_lengths` apply only to jagged modalities, so a DNN run does not need them.

A categorical field needs the number of its categories, and `seesawml scale` counts them. Set `feature_scaling.categ_scaler_type` for each source that has a categorical field. Set `feature_scaling.numer_scaler_type` when a field uses `standard`, `minmax`, `logit`, or `standard_logit`. See [Feature Scaling](dataset.md#feature-scaling).

## Features Config

### `embedders`

The DNN reads exactly one embedder. The embedder must have `kind: event` and `n_tokens: 1`. A second embedder, a `particle` embedder, or a different `n_tokens` stops the run with an error.

`skip_embedder` switches the per-field encoders on and off:

| `skip_embedder` | How the fields reach the body | Continuous fields | Categorical fields |
|---|---|---|---|
| `false` (default) | Each field has its own encoder to `composer.dim`, and the encoded fields are combined into one vector. See [Combining the Fields](#combining-the-fields). | All the [transforms](features.md#transforms), also the learned `quantile_piecewise`, `learnable_piecewise`, and `learnable_periodic`. These are later combined. | `transform: none` or `table`, a learned table for each field. |
| `true` | There are no per-field encoders. The transformed values go side by side into one linear layer to `composer.dim`. | Only the fixed transforms: `none`, `log`, `log1p`, `tanh`, `periodic`, `standard`, `minmax`, `logit`, `standard_logit`. | Only `transform: onehot`. |

!!! warning "Only the one-hot works for categorical fields with `skip_embedder: true`"
    With `skip_embedder: true`, and so with `standardize_continuous: true`, a categorical field must use `transform: onehot`. A categorical field with `transform: none` or `table`, a learned continuous transform, or a `vector` field stops the run with an error. See [Skipping the Per-Field Embedder](features.md#skipping-the-per-field-embedder).

#### Combining the Fields

With `skip_embedder: false`, the [`field_fuser`](features.md#the-field-fuser-net) block of the embedder sets how the encoded fields become one vector:

- `fuse: sum` (the default) adds the encoded fields.
- `fuse: cat` concatenates the encoded fields, and a linear layer projects them back to `composer.dim`. The linear layer sees each field in its own slot, so it can weight the fields separately. `cat` needs every field in every batch.

After the combine, the fuser runs a small feed-forward net on the vector. Without a `field_fuser` block, the fields are summed and no net runs.

```yaml
embedders:
  events:
    kind: event
    field_fuser:
      fuse: cat
      activation: SwiGLU
      depth: 1
    fields: [...]
```

`field_fuser` does not work with `skip_embedder: true`, because the skipped fields keep their own widths. The two together stop the run with an error.

The composer can also combine the fields with attention. Set the [`field_attention_pool`](features.md#field-attention-pool) block of the composer, and a learned query attends over the encoded fields of the event. The pool learns which fields matter for each event, where `sum` and `cat` give each field the same fixed weight in every event. The pool replaces the combine of the embedder, so it cannot be set together with a `field_fuser` block, and it also needs `skip_embedder: false`. An embedder with only one field does not use the pool.

### `composer`

The DNN uses the field encoders and the optional attention pool of the composer. Set the composer keys as follows:

| Key | Value for the DNN |
|-----|-------------------|
| `dim` | The width of the body, for example `${backbone_config.embedding_dim}`. |
| `add_cls` | `false`. There is no token stream, so a CLS token has no effect. |
| `n_registers` | `0`, for the same reason. |
| `needs_kinematics` | `false`. |
| `field_attention_pool` | Optional. Combines the fields with attention, see [Combining the Fields](#combining-the-fields). |

### `stream_fuser`

Leave the `stream_fuser` block out. It routes side tokens around a token backbone, and the DNN makes no tokens.

## Preprocessing

Some transforms need a fitting step before `seesawml train`:

- `seesawml scale` fits `standard`, `minmax`, `logit`, and `standard_logit`, and counts the categories of the categorical fields.
- `seesawml quantiles` fits the bins of `quantile_piecewise`.

`seesawml prepare` runs both steps, and the weights step. See the [Command Reference](../start/run.md).

## Example

!!! example "A DNN on the fixed transforms, with the one-hot and the z-score"
    ```yaml
    # dataset_config: in each source
    collate:
      modalities:
        events: [tau_pt, tau_eta, tau_phi, njets, met, metphi]
      modalities_metadata: {...}  # as for the other backbones
    feature_scaling:
      categ_scaler_type: categorical  # counts the categories of `njets`

    # features_config
    embedders:
      events:
        kind: event
        n_tokens: 1
        skip_embedder: true  # no per-field encoders: the fields go side by side into one linear layer
        fields:
          - {name: tau_pt, kind: continuous, transform: log}
          - {name: tau_eta, kind: continuous, transform: none}
          - {name: tau_phi, kind: continuous, transform: periodic}
          - {name: njets, kind: categorical, transform: onehot}
          - {name: met, kind: continuous, transform: log}
          - {name: metphi, kind: continuous, transform: periodic}

    composer:
      dim: 128
      add_cls: false
      n_registers: 0
      needs_kinematics: false

    # backbone_config
    backbone:
      model: DNN
      depth: 4
      ff_block_variant: SwiGLU
      ff_hidden_mult: 2.0
      dropout: 0.1
      norm_type: LayerNorm
      residual: true
      standardize_continuous: true
      compile: true
      compile_kwargs:
        fullgraph: true
    ```

    Run `seesawml scale` (or `seesawml prepare`) before `seesawml train`, for the categories of `njets`. The continuous fields use fixed transforms and the z-score, so they need no fitting step.
