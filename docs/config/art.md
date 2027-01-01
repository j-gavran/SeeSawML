# ART Config

Set `model: ART` in `backbone_config`. How the model works is on the [architecture page](../models/art.md).

ART is a [ParticleTransformer](particle_transformer.md) with an embedding of its own. It takes the same keys, such as
[`particle_attention`](particle_transformer.md#backboneparticle_attention), [`attention`](backbone.md#backboneattention),
`depth` and `pooling`, and the keys on this page. In the `features_config`:

- `embedders` and `composer` are `null`.
- The [`stream_fuser`](features.md) has no `pre_backbone_groups`. Its `class_attn_groups` hold the `cls`, unless the
  pooling has a query of its own.

The task [`hidden_objects`](tasks.md#hidden-objects) and the ONNX export do not support ART yet.

## Preparing the data

Run [`seesawml codebook`](../start/run.md#seesawml-codebook) or `seesawml prepare` before the first training. `scale` and
`quantiles` have nothing to fit for ART and skip.

The dataset needs [`combine_varlen_objects`](dataset.md), which is on by default.

## `backbone`

| Key | Default | Description |
|-----|---------|-------------|
| `model` | (required) | `ART` |
| `tokens` | (required) | The objects, their features and the settings of the bins. See [`tokens`](#backbonetokens). |
| `object_blocks` | `0` | Number of residual SwiGLU blocks that mix the features of each object before the encoder. |
| `codebook` | written | The bins and categories. The training writes them into the config from the file of `seesawml codebook`, and the checkpoint keeps them. Set the path of a codebook file to give a model the tokens of another one. |
| `n_processes` | written | The number of `classes`, written together with the codebook. |

## `backbone.tokens`

| Key | Default | Description |
|-----|---------|-------------|
| `bins` | (required) | Number of bins of every continuous feature. |
| `alpha` | (required) | Tempering of the bins, in `[0, 1]`: their density follows $p^\alpha$. `1` gives bins with equal numbers of values, `0` bins of equal width. |
| `frame` | `null` | The kind whose leading object sets the standard frame: $\phi = 0$ and $\eta \geq 0$. It needs the features `eta` and `phi`. |
| `objects` | (required) | The kinds of objects, in the order of the event. See below. |

Every entry of `objects`:

| Key | Default | Description |
|-----|---------|-------------|
| `name` | (required) | Name of the kind, e.g. `lep`. The codebook names its features `<name>_<feature>`. |
| `sources` | (required) | The modalities that feed the kind, each `{modality: <name>, <feature>: <field>, ...}`. The objects of several modalities are merged and sorted by pT, so `pt` is always needed. |
| `features` | (required) | The features in their order. A feature is a field of the sources, or `type`, the index of the source, or `m`, the mass from the fields `energy`, `pt` and `eta`. |
| `categorical` | `[]` | Features that take a few values, e.g. a flavour tag. |
| `max_count` | (required) | Number of objects kept, the leading ones by pT. |
| `count_token` | `false` | Add the number of objects as a token. |
| `per_event` | `false` | One object per event from flat fields, e.g. the missing momentum. It takes one source and no `max_count`. |

!!! example "Leptons, jets and the missing momentum"
    ```yaml
    backbone:
      model: ART
      object_blocks: 2
      tokens:
        bins: 256
        alpha: 0.5
        frame: lep
        objects:
          - name: lep
            max_count: 2
            features: [type, pt, eta, phi]
            sources:
              - {modality: el, pt: el_pt, eta: el_eta, phi: el_phi}
              - {modality: mu, pt: mu_pt, eta: mu_eta, phi: mu_phi}
          - name: jet
            max_count: 15
            count_token: true
            features: [tag, pt, eta, phi, m]
            categorical: [tag]
            sources:
              - {modality: jet, pt: jet_pt, eta: jet_eta, phi: jet_phi, energy: jet_e, tag: jet_ftag_quantile}
          - name: met
            per_event: true
            features: [pt, phi]
            sources:
              - {modality: met, pt: met, phi: metphi}
    ```

A source can lack whole modalities, but needs every field of those it has. An event without objects of a kind has no
tokens for them.
