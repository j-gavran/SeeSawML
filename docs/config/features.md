# `features_config`

The features config defines how raw branches become tokens that the backbone ingests. It has three top-level sections, each handled by a different module:

| Section | Purpose |
|---|---|
| [`embedders`](#embedders) | One entry per modality. Says which fields are continuous / categorical and how to transform them into per-token embeddings. |
| [`composer`](#composer) | Joins per-modality outputs into a single token stream. It holds the shared token width, the CLS token, and the register tokens. |
| [`stream_fuser`](#stream_fuser) | Routes side-token groups around the backbone (prepend into main, class-attention tail, or pass-through). |

## From Fields to Tokens

The vocabulary used below:

- **field** - one input feature (e.g. `jet_pt`, `el_phi`, `met`).
- **modality** - a named collection of fields describing one object kind (e.g. `jet` = `jet_pt` + `jet_eta` + `jet_phi` + `jet_e` + `jet_ftag_quantile`).
- **token** - one instance of a modality (a specific jet in a specific event, the event's MET bundle, ...).

[TokParT](tokenized_particle_transformer.md) embeds its own tokens, so its features config sets `embedders: null` and `composer: null`.

Modalities are user-defined, not physics-defined. Every modality you list under `embedders` must also be a key in `dataset_config.collate.modalities` for at least one source.

<figure markdown="span">
  ![From raw fields to the tokens of the backbone](../images/embedding_full.svg){ width="900" }
  <figcaption>The path of one batch, from the raw fields to the tokens that the backbone reads.</figcaption>
</figure>

Read the figure from the bottom to the top:

1. **One field embedder for each field.** Each field goes through its [transform](#transforms) and then through its own encoder. The scalers of the fitted transforms sit here. A norm follows each encoder, so every field comes out at the shared width `E` and with the same size.
2. **The field fuse.** The per-field results become one token for each object. By default they are summed, each times its own gate. The key [`fuse`](#combining-the-fields) can choose another way.
3. **One modality embedder for each modality.** A [`particle`](#embedder-kinds) embedder gives `P x E` tokens, one for each of the `P` objects of the modality in the batch. An [`event`](#embedder-kinds) embedder gives `B x E`, and `n_tokens` expands it to `B x K x E`.
4. **The composer.** It projects every modality to the shared `dim`, stamps the modality tag on each token, and packs the objects of all the modalities, event by event, into the `T x E` stream of the backbone.

## `embedders`

Each key under `embedders` is a modality name. Each entry declares one of two embedder kinds and the list of fields it consumes.

### Per-Embedder Fields

| Key | Default | Description |
|-----|---------|-------------|
| `kind` | (required) | Embedder type. `particle` for jagged sequences (jets, electrons, muons), `event` for flat event-level features (MET bundle). See [Embedder kinds](#embedder-kinds). |
| `fields` | (required) | Ordered list of [field definitions](#fields). At least one entry. |
| `n_tokens` | `1` | **Event only.** Number of side tokens to emit per event. `1` is `(B, 1, dim)`. Higher values use a learned linear expansion `(B, dim) -> (B, n_tokens * dim)` reshaped to `(B, n_tokens, dim)`. |
| `fuse` | `gated_sum` | How the encoded fields of an object become one token. One of `gated_sum`, `sum`, `cat`, `auto_gate`. See [Combining the fields](#combining-the-fields). |
| `skip_embedder` | `false` | Drop the per-field encoders: concatenate the transformed values at their own widths and project once to `dim`. Required by the `onehot` transform. See [Skipping the per-field embedder](#skipping-the-per-field-embedder). |

!!! note "Mapped embedders take the pretrained settings"
    An embedder reused from a pretrained checkpoint through [`backbone_config.pretrained.embedder_map`](backbone.md#pretrained) takes the pretrained `fuse` and `skip_embedder` before the model is built, because those decide which tensors it copies. The gates of `gated_sum` and `auto_gate` are copied field by field, while `cat` needs the same fields in the same order. Its `fields` are never inferred: `seesawml prepare` reads them to fit the scalers, so declare them like the pretrained ones.

!!! note "Why two embedder kinds"
    `particle` produces one token for each object, `(T, dim)` for the `T` objects in the batch, and these tokens join the main self-attention sequence. `event` produces `(B, n_tokens, dim)` side tokens that feed the backbone through the [`stream_fuser`](#stream_fuser). Use `event` for any modality with a single token per event (MET, global counters, scalar properties).

#### Combining the Fields

Each field is first encoded on its own to the width `dim`, and normed. The norm gives all the fields the same size, so a field with large values cannot drown out the others. The key `fuse` chooses how the encoded fields of an object then become one token:

| `fuse` | How the fields are combined |
|---|---|
| `gated_sum` (default) | Adds the fields, each times its own gate between 0 and 2. |
| `sum` | Adds the fields as they are. |
| `cat` | Puts the fields side by side, and one linear layer projects them back to `dim`. |
| `auto_gate` | Adds the fields like `gated_sum`, but each field has 8 gates, one for each group of its dimensions, and a small net computes them. `dim` must be a multiple of 8. |

The gates read all the fields of the object. The training therefore finds out by itself which fields steer which others, for example to trust the impact parameters of a track less at a low transverse momentum. All the gates start at 1, which is the plain sum.

The sources can have different fields with all of them. A field that a source lacks counts as zero.

!!! tip "Give the encoders values of the order of 1"
    The norm keeps only the direction of an encoding, so values far from 1 are hard to tell apart. Use a transform that standardizes, for example `log_standard` instead of `log` for a momentum, or `asinh_standard` instead of `tanh` for an impact parameter.

!!! example "A jet embedder that puts its fields side by side"
    ```yaml
    jet:
      kind: particle
      fuse: cat
      fields:
        - {name: jet_pt, kind: continuous, transform: log_standard}
        - {name: jet_eta, kind: continuous, transform: standard}
        - {name: jet_phi, kind: continuous, transform: periodic}
    ```

#### Skipping the Per-Field Embedder

By default every field is encoded into `dim` on its own and normed, and then the fields are combined. `skip_embedder: true` replaces both steps, and `fuse` has no effect: each field contributes its transformed value at its natural width, the widths are concatenated, and a single `nn.Linear` projects the result to `dim`. No norm acts on a single field, and every source needs all the fields.

| Field | Concatenated width |
|---|---|
| `continuous`, `transform: periodic` | 2 - the $\sin$ and $\cos$ columns |
| `continuous`, any other fixed transform | 1 - the transformed scalar |
| `categorical`, `transform: onehot` | one column per category, plus the invalid slot |

!!! warning "Two kinds of field cannot be skipped"
    A skipped field must have a fixed width, so these two stop the run with an error:

    - A `continuous` field with `encoder: fourier`, or with `transform: quantile_piecewise` or `learnable_piecewise`. These are learned encoders of width `dim`.
    - A `categorical` field with `transform: none` or `table`. The table embedding is also an encoder of width `dim`. Use `transform: onehot` to skip it.

### Embedder Kinds

| `kind` | Output shape | Token role |
|---|---|---|
| `particle` | `(T, dim)`, one token per object in the batch | Main stream - packed event by event and attended over jointly. |
| `event` | `(B, n_tokens, dim)` | Side stream - routed by the stream fuser. |

### Fields

Each entry in `fields` defines one input feature.

| Key | Default | Description |
|-----|---------|-------------|
| `name` | (required) | Branch name. Must appear in `dataset_config.collate.modalities[<modality>]` for the dataset to deliver it. |
| `kind` | (required) | `continuous` or `categorical`. See [Field kinds](#field-kinds). |
| `transform` | `none` | Per-field preprocessing. See [Transforms](#transforms). |
| `asinh_scale` | `1.0` | The value $s$ of the `asinh_standard` transform, in the unit of the field. See [Transforms](#transforms). |
| `piecewise` | `{}` | Options for `quantile_piecewise` / `learnable_piecewise` transforms. See [Piecewise spec](#piecewise-options). |
| `encoder` | `linear` | How a `continuous` field is embedded after its transform, `linear` or `fourier`. See [Encoders](#encoders). |
| `fourier` | `{}` | Options for `encoder: fourier`. See [Fourier options](#fourier-options). |

#### Field Kinds

- `continuous` - one float for each token. The field goes through its [transform](#transforms), then through its [encoder](#encoders). The piecewise transforms bring their own learned encoder.
- `categorical` - one integer category ID for each token. With `transform: none` the field goes through a learned table that all sources share. The table has one row for each category that `seesawml scale` found in any source, so a category has the same row in all sources. A field must therefore mean the same in all sources. Give a field with another meaning its own name. With [`transform: onehot`](#transforms) the field gets one column for each category, plus one column for the invalid slot.

### Transforms

Per-field preprocessing applied before the encoder. Some transforms need a fitting step (`seesawml scale` or `seesawml quantiles`); the table flags which.

| `transform` | Requires fitting | Behaviour |
|---|---|---|
| `none` | no | Identity. Passes the raw scalar to the encoder. |
| `log` | no | $\ln(\max(x, 10^{-6}))$. The clamp keeps the log finite at zero. |
| `log1p` | no | $\ln(1 + \max(x, 0))$. The clamp guards against tiny negative values from upstream floating-point noise. |
| `tanh` | no | $\tanh(x)$. Bounded squashing to $(-1, 1)$. Use for signed features with long tails. Values far below 1 stay close together, `asinh_standard` spreads them. |
| `periodic` | no | Stack $[\sin(x), \cos(x)]$ - closed-form, no learnable parameters. Use for $\phi$ and other true angular features. |
| `standard` | `seesawml scale` | Z-score normalization $(x - \mu) / \sigma$. |
| `log_standard` | `seesawml scale` | Z-score normalization of the logarithm, $(\ln(\max(x, 10^{-6})) - \mu) / \sigma$. Use for strictly-positive heavy-tailed features (`pt`, `e`, `met`), whose tail would stretch the $\sigma$ of `standard`. |
| `asinh_standard` | `seesawml scale` | Z-score normalization of $\operatorname{asinh}(x / s)$, with $s$ from `asinh_scale`. It is linear for values far below $s$, and above it a logarithm that keeps the sign. Use for signed features with long tails, such as impact parameters. |
| `minmax` | `seesawml scale` | Min-max normalization to $[0, 1]$ from the same fitted scaler. |
| `logit`, `standard_logit` | `seesawml scale` | Logit transform (with optional standardization), useful for features in $(0, 1)$. |
| `quantile_piecewise` | `seesawml quantiles` | Quantile-binning + piecewise-linear ramps from pre-fitted edges. Adapted from [arxiv:2203.05556](https://arxiv.org/abs/2203.05556). |
| `learnable_piecewise` | no | Learnable bin edges instead of pre-fitted ones. Init from a uniform grid. |
| `onehot` | `seesawml scale` | `categorical` only. One column per category plus one for the invalid slot, and nothing learned. Needs [`skip_embedder: true`](#skipping-the-per-field-embedder), since the width is the category count rather than `dim`. |

!!! tip "Choosing a transform"
    Plain `log` is a robust default for strictly-positive heavy-tailed features (`pt`, `e`, `met`). Use `periodic` for $\phi$ and any other genuinely angular feature. Reach for `quantile_piecewise` when a feature's distribution has multiple modes or sharp tails - the encoder gets one ramp per quantile bin and can learn an arbitrary monotone-or-not mapping.

!!! example "An impact parameter in mm"
    ```yaml
    - {name: d0, kind: continuous, transform: asinh_standard, asinh_scale: 0.01}
    ```

    Set `asinh_scale` to the size of the smallest differences that matter, for example the resolution. Values far below it all end up close to each other. Run `seesawml scale` again after every change of it, because each value has its own fit.

!!! warning "Fitted transforms need scaler pickles"
    `standard`, `log_standard`, `asinh_standard`, `minmax`, `logit`, `standard_logit`, and `quantile_piecewise` all read pre-fitted state from disk at composer build time. The composer raises at startup with a clear error if the corresponding `seesawml scale` / `seesawml quantiles` run is missing for any source.

#### Piecewise Options

Options inside the field's `piecewise:` block. Used by `quantile_piecewise` and `learnable_piecewise`.

| Key | Default | Description |
|-----|---------|-------------|
| `n_bins` | `null` | Number of bins for `learnable_piecewise`. `null` gives 16 bins. Ignored by `quantile_piecewise`, where the bin count comes from the fitted edges. |
| `learn_bins` | `true` | Whether bin edges are learnable. Read only by `learnable_piecewise`. The edges of `quantile_piecewise` are always the fitted ones. |
| `act` | `null` | Optional activation applied after the final projection, by its PyTorch name: `GELU`, `ReLU`, etc. |
| `bins_per_source` | (auto) | Filled in by the composer from `seesawml quantiles` pickles. Do not set manually. |

### Encoders

The encoder turns the transformed value of a `continuous` field into a vector of width `dim`.

| `encoder` | Behaviour | A missing value (NaN or infinity) |
|---|---|---|
| `linear` (default) | One linear layer. | Becomes 0, which is the average of a standardized field. |
| `fourier` | One linear layer and an activation on the value, its sines and its cosines, $[x, \sin(2\pi c_i x), \cos(2\pi c_i x)]$. The frequencies $c_i$ start evenly spaced on a log scale from 0.05 to `max_frequency`. Adapted from [arxiv:2203.05556](https://arxiv.org/abs/2203.05556). | Has its own learned vector. |

The frequencies of `fourier` fit values of the order of 1, so use it with a transform that standardizes. The only field that goes in without its transform is an angle: with `transform: periodic`, the encoder reads the angle itself and takes the sines and cosines of its first harmonics, $[\sin(kx), \cos(kx)]$. An angle therefore has the same vector at $-\pi$ and $+\pi$.

!!! example "Fourier features for a momentum and an angle"
    ```yaml
    fields:
      - {name: jet_pt, kind: continuous, transform: log_standard, encoder: fourier}
      - {name: jet_eta, kind: continuous, transform: standard, encoder: fourier, fourier: {n_frequencies: 24}}
      - {name: jet_phi, kind: continuous, transform: periodic, encoder: fourier}
    ```

!!! warning "Not every $\Delta\phi$ is an angle"
    Use `periodic` only if the smallest and the largest value mean the same thing. The $\Delta\phi$ between a constituent and the axis of its jet stays close to 0 and never wraps, so `standard` fits it better.

#### Fourier Options

Options inside the field's `fourier:` block. Used by `encoder: fourier`.

| Key | Default | Description |
|-----|---------|-------------|
| `n_frequencies` | `16`, `4` for an angle | Number of $(\sin, \cos)$ pairs. The minimum value is `1`. |
| `max_frequency` | `1.0` | Highest frequency at the start. It sets how fine the encoder can resolve a value, much more than the number of frequencies does. If a field is mostly much smaller than 1, change its [transform](#transforms) before you raise this. Not for an angle. |
| `learn_frequencies` | `true` | When `false`, the frequencies stay at their start and only the linear layer is learned. Not for an angle, whose harmonics are always fixed. |
| `act` | `SiLU` | Activation after the linear layer, by its PyTorch name. `null` leaves it out. |

## `composer`

The composer owns the shared token dim, joins per-modality streams, and handles CLS / register tokens. Both `embedders` and `composer` are required at the top level - supplying one without the other raises at startup.

| Key | Default | Description |
|-----|---------|-------------|
| `dim` | (required) | Shared token embedding dim. Typically `${backbone_config.embedding_dim}` so the composer and backbone agree. |
| `add_cls` | `true` | Prepend a learned CLS side token. Required when the backbone uses `pooling.kind: class`. Set `false` when using `pooling.kind: cross`. |
| `n_registers` | `0` | Number of learned register tokens added to the side stream (Darcet et al., "Vision Transformers Need Registers"). Useful as backbone scratchpads. |
| `expected_max_tokens` | `null` | Map of modality name to the most objects of it in one event that the model sees in training, the [`max_length`](hdf5.md) of the piles. The model does not apply it. The [ONNX export](onnx.md) writes it as `max_objects`, the most objects that the graph gets at inference. A modality without an entry has no cap. |

!!! note "CLS, registers, and pooling"
    Token IDs `255` and `254` are reserved for `CLS` and registers respectively, so a single composer can fit up to 250 user modalities. The backbone reads the CLS token only with `pooling.kind: class`. With `pooling.kind: cross` the run stops with an error if `add_cls` is `true`, because cross-attention pooling replaces the CLS token.

## `stream_fuser`

Routes side-token groups around the backbone encoder. Each named group (event-level tokens, CLS, registers, additional event embeddings) can take one of three paths:

- Prepend: Concatenated onto the front of the main token stream before the backbone runs and split back into `side` afterwards. Use for groups that should see and be seen by every object token at every self-attention layer (typical for event-level features).
- Class-attention tail: Kept in `side` throughout the backbone. After the backbone returns, a CaiT-style class-attention block lets the group's tokens query the main stream. Use for pooled-readout tokens (CLS) that should only collect information at the end without perturbing per-token representations earlier.
- Pass-through: Stays in `side`, untouched. Use for register tokens.

| Key | Default | Description |
|-----|---------|-------------|
| `dim` | (required) | Shared token dim. Typically `${backbone_config.backbone_dim}` (which may differ from `composer.dim` when the backbone projects up). |
| `pre_backbone_groups` | `[event]` | Side-token group names to prepend onto the main stream. |
| `class_attn_groups` | `[cls]` | Side-token group names that get the class-attention tail. `[]` disables the tail. |
| `pass_through_groups` | `[registers]` | Side-token group names that stay in `side` untouched. Purely documentary - groups in neither of the first two lists are treated as pass-through automatically. |
| `class_attn_depths` | `1` | Number of class-attention layers per group. An integer broadcasts to every group in `class_attn_groups`. A `{group: depth}` map specifies per group and must cover every group listed. |
| `class_attention` | `null` | Shared class-attention block configuration. See [Class attention block](#class-attention-block). `null` uses the defaults of that table. It must be `null` without `class_attn_groups`. |

!!! warning "A group can take only one path"
    A name in both `pre_backbone_groups` and `class_attn_groups` raises at startup. Pick one path per group.

### Class Attention Block

These keys configure the CLS tail. Every group in `class_attn_groups` gets one tail, and all the tails share these keys. Adapted from [arxiv:2103.17239](https://arxiv.org/abs/2103.17239).

Every key works as the key of the same name in [`backbone.attention`](backbone.md#backboneattention). Read that table for what each one does. The defaults here are not the defaults there.

| Key | Default |
|-----|---------|
| `heads` | `8` |
| `dim_head` | `64` |
| `ff_hidden_mult` | `4` |
| `attn_dropout` | `0.1` |
| `ff_dropout` | `0.1` |
| `ff_block_variant` | `SwiGLU` |
| `norm_type` | `RMSNorm` |
| `qk_norm_type` | `null` |
| `drop_path_rate` | `0.0` |
| `layer_scale_init` | `null` |
| `varlen_backend` | `triton` |

Set `varlen_backend` to the value of `backbone.attention.varlen_backend`, so that the tail and the encoder use the same attention kernel.

## Putting It Together

!!! example "1L training with a CLS tail"
    ```yaml
    embedders:
      events:
        kind: event
        n_tokens: 1
        fields:
          - {name: met,    kind: continuous, transform: quantile_piecewise, piecewise: {}}
          - {name: metphi, kind: continuous, transform: periodic}

      jet:
        kind: particle
        fields:
          - {name: jet_e,             kind: continuous, transform: quantile_piecewise, piecewise: {}}
          - {name: jet_pt,            kind: continuous, transform: quantile_piecewise, piecewise: {}}
          - {name: jet_eta,           kind: continuous, transform: standard, encoder: fourier}
          - {name: jet_phi,           kind: continuous, transform: periodic}
          - {name: jet_ftag_quantile, kind: categorical}

      el:
        kind: particle
        fields:
          - {name: el_pt,  kind: continuous, transform: quantile_piecewise, piecewise: {}}
          - {name: el_eta, kind: continuous, transform: standard, encoder: fourier}
          - {name: el_phi, kind: continuous, transform: periodic}

      mu:
        kind: particle
        fields:
          - {name: mu_pt,  kind: continuous, transform: quantile_piecewise, piecewise: {}}
          - {name: mu_eta, kind: continuous, transform: standard, encoder: fourier}
          - {name: mu_phi, kind: continuous, transform: periodic}

    composer:
      dim: ${backbone_config.embedding_dim}
      add_cls: true
      n_registers: 4
      expected_max_tokens:
        jet: 15
        el: 1
        mu: 1

    stream_fuser:
      dim: ${backbone_config.backbone_dim}
      pre_backbone_groups: [events, registers]
      class_attn_groups:  [cls]
      class_attn_depths:
        cls: 2
      class_attention:
        heads: 8
        dim_head: 16
        ff_hidden_mult: 4
        attn_dropout: 0.05
        ff_dropout: 0.05
        ff_block_variant: SwiGLU
        norm_type: RMSNorm
        qk_norm_type: RMSNorm
    ```
