# Tokenized Particle Transformer Config

Set `model: TokenizedParticleTransformer` in `backbone_config`. How the model works is on the
[architecture page](../models/tokenized_particle_transformer.md).

TokParT is a [ParticleTransformer](particle_transformer.md) with an embedding of its own. It takes the same keys, such
as [`particle_attention`](particle_transformer.md#backboneparticle_attention),
[`attention`](backbone.md#backboneattention), `depth` and `pooling`, and the keys on this page. In the
`features_config`:

- `embedders` and `composer` are `null`, because the [`tokens`](#backbonetokens) block takes their place.
- The [`stream_fuser`](features.md) is the one of a ParticleTransformer. Its `pre_backbone_groups` name the modalities
  with one row per event, such as the missing momentum.

The [tasks](tasks.md) are the same too. [`hidden_objects`](tasks.md#hidden-objects) can also guess any field of the
objects in the `tokens` block. The ONNX export does not support TokParT yet.

## Preparing the data

Run [`seesawml codebook`](../start/run.md#seesawml-codebook) or `seesawml prepare` before the first training. `scale`
and `quantiles` have nothing to fit for TokParT and skip. The codebook is fitted on all training events. For large
datasets, set [`quantiles_n_max`](dataset.md#feature-scaling) in the sources: a few million events of each give good
bins.

## `backbone`

| Key | Default | Description |
|-----|---------|-------------|
| `model` | (required) | `TokenizedParticleTransformer` |
| `tokens` | (required) | The objects, their features and the settings of the bins. See [`tokens`](#backbonetokens). |
| `object_blocks` | `0` | Number of residual SwiGLU blocks that mix the features of each object before the encoder. |
| `codebook` | written | The bins and categories. The training writes them into the config from the file of `seesawml codebook`, and the checkpoint keeps them. Set the path of a codebook file to give a model the tokens of another one. |

## `backbone.tokens`

| Key | Default | Description |
|-----|---------|-------------|
| `bins` | (required) | Number of bins of every continuous feature. |
| `alpha` | (required) | Tempering of the bins, in `[0, 1]`: their density follows $p^\alpha$. `1` gives bins with equal numbers of values, `0` bins of equal width. |
| `objects` | (required) | The kinds of objects, see below. |

Every entry of `objects`:

| Key | Default | Description |
|-----|---------|-------------|
| `name` | (required) | Name of the kind, e.g. `lep`. The codebook names its features `<name>_<feature>`. |
| `features` | (required) | The features, one token each. A feature is a field of the modalities, or `m`, the mass from the fields `energy`, `pt` and `eta`. |
| `modalities` | (required) | The fields of every modality that feeds the kind, `{<modality>: {<feature>: <field>, ...}}`. The modalities of a kind share their tokens. |
| `categorical` | `[]` | The features that take a few values, e.g. a flavour tag. They have one token per value, not bins. |
| `per_event` | `false` | One object per event from flat fields, e.g. the missing momentum. |

Every modality in the [`collate.modalities`](dataset.md) of the sources needs a kind.

!!! example "Leptons, jets and the missing momentum"
    ```yaml
    features_config:
      embedders: null
      composer: null
      stream_fuser:
        pre_backbone_groups: [met]
        class_attn_groups: [cls]

    backbone_config:
      backbone:
        model: TokenizedParticleTransformer
        object_blocks: 2
        tokens:
          bins: 256
          alpha: 0.5
          objects:
            - name: lep
              features: [pt, eta, phi]
              modalities:
                el: {pt: el_pt, eta: el_eta, phi: el_phi}
                mu: {pt: mu_pt, eta: mu_eta, phi: mu_phi}
            - name: jet
              features: [tag, pt, eta, phi, m]
              categorical: [tag]
              modalities:
                jet: {tag: jet_ftag_quantile, pt: jet_pt, eta: jet_eta, phi: jet_phi, energy: jet_e}
            - name: met
              per_event: true
              features: [pt, phi]
              modalities:
                met: {pt: met, phi: metphi}
    ```

!!! example "Jets and their particles"
    The features of the jet are a `per_event` kind, so its modality `events` is in the `pre_backbone_groups`.

    ```yaml
    tokens:
      bins: 256
      alpha: 1  # d0 has long tails, which would take most of the bins with a smaller value
      objects:
        - name: jet
          per_event: true
          features: [pt, eta, mass]
          modalities:
            events: {pt: jet_pt, eta: jet_eta, mass: jet_mass}
        - name: part
          features: [deta, dphi, log_pt, d0, charge, is_electron]
          categorical: [charge, is_electron]
          modalities:
            part:
              deta: part_deta
              dphi: part_dphi
              log_pt: part_log_pt
              d0: part_d0
              charge: part_charge
              is_electron: part_is_electron
    ```

## Sources with different content

The sources of one training can [differ](dataset.md#sources-with-different-content), for example when only some jet
datasets have the impact parameters of the particles. A feature that a source lacks gets a token of its own, the same
one as a value that is NaN. `seesawml codebook` and the training log the fields that each source lacks. A field that no
source has stops them with an error.
