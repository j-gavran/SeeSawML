# `features_config`

The features config defines how raw branches become tokens that the backbone ingests. It has three top-level sections, each handled by a different module:

| Section | Purpose |
|---|---|
| [`embedders`](#embedders) | One entry per modality. Says which fields are continuous / categorical and how to transform them into per-token embeddings. |
| [`composer`](#composer) | Joins per-modality outputs into a single token stream. It holds the shared token width, the CLS token, the register tokens, and the optional field-attention pool. |
| [`stream_fuser`](#stream_fuser) | Routes side-token groups around the backbone (prepend into main, class-attention tail, or pass-through). |

## From Fields to Tokens

The vocabulary used below:

- **field** - one input feature (e.g. `jet_pt`, `el_phi`, `met`).
- **modality** - a named collection of fields describing one object kind (e.g. `jet` = `jet_pt` + `jet_eta` + `jet_phi` + `jet_e` + `jet_ftag_quantile`).
- **token** - one instance of a modality (a specific jet in a specific event, the event's MET bundle, ...).

Modalities are user-defined, not physics-defined. Every modality you list under `embedders` must also be a key in `dataset_config.collate.modalities` for at least one source.

<figure markdown="span">
  ![From raw fields to the tokens of the backbone](../images/embedding_full.svg){ width="900" }
  <figcaption>The path of one batch, from the raw fields to the tokens that the backbone reads.</figcaption>
</figure>

Read the figure from the bottom to the top:

1. **One field embedder for each field.** Each field goes through its [transform](#transforms) and then through its own encoder. The scalers of the fitted transforms sit here. Every field comes out at the shared width `E`.
2. **The field fuse.** The per-field results become one token for each object. `sum` adds them, `cat` concatenates them and projects the result back to `E`. The [`fuse_norm_type`](#per-embedder-fields) norm and the optional [`field_fuser`](#the-field-fuser-net) net follow.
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
| `per_field_norm` | `false` | RMSNorm each field's embedding before summing. Gives every field a unit-magnitude voice so a single high-variance field cannot dominate. |
| `per_field_weight` | `false` | Multiply each field's embedding by a learnable scalar (initialized to `1.0`) before summing. Lets the model learn explicit per-field importance weights. |
| `fuse_norm_type` | `null` | Norm applied to the summed embedding. `RMSNorm`, `LayerNorm`, or `null`. `null` applies no norm after the sum. |
| `field_fuser` | `null` | Optional per-modality feed-forward net applied after the fields are combined, plus a `sum`/`cat` combine mode. See [The field fuser net](#the-field-fuser-net). |
| `skip_embedder` | `false` | Drop the per-field encoders: concatenate the transformed values at their own widths and project once to `dim`. Required by the `onehot` transform. See [Skipping the per-field embedder](#skipping-the-per-field-embedder). |

!!! note "Mapped embedders take the pretrained settings"
    An embedder reused from a pretrained checkpoint through [`backbone_config.pretrained.embedder_map`](backbone.md#pretrained) takes the pretrained `per_field_norm`, `per_field_weight`, `fuse_norm_type`, `field_fuser` and `skip_embedder` before the model is built, because those decide the fuser tensors it copies. Its `fields` are never inferred: `seesawml prepare` reads them to fit the scalers, so declare them like the pretrained ones.

!!! note "Why two embedder kinds"
    `particle` produces one token for each object, `(T, dim)` for the `T` objects in the batch, and these tokens join the main self-attention sequence. `event` produces `(B, n_tokens, dim)` side tokens that feed the backbone through the [`stream_fuser`](#stream_fuser). Use `event` for any modality with a single token per event (MET, global counters, scalar properties).

#### The Field Fuser Net

By default a modality's fields are summed into one token and normed (`fuse_norm_type`). The optional `field_fuser:` block adds a small per-modality feed-forward net (default SwiGLU, built with [`select_ff_block`](../api/models/components/#seesawml.models.components.ff_blocks.select_ff_block)) right after the fields are combined. This restores a per-token non-linearity before the backbone sees the token.

| Key | Default | Description |
|-----|---------|-------------|
| `fuse` | `sum` | How to combine the per-field encodings. `sum` adds them and skips any field missing from the batch. `cat` concatenates them and projects back to `dim` with a learned linear. |
| `activation` | `SwiGLU` | Feed-forward variant. One of `SwiGLU`, `GeGLU`, `GELU`, `ReLU`. |
| `mult` | `4.0` | Hidden expansion inside each block. |
| `depth` | `1` | Number of stacked feed-forward blocks. |
| `residual` | `false` | Residual connection around each block, applied where the block's input and output widths match. |
| `dropout` | `0.0` | Dropout inside each block. |
| `norm_type` | `null` | Pre-norm inside the net. Left `null` by default to avoid stacking with `fuse_norm_type`. |
| `output_dropout` | `true` | Dropout after the final block's projection. |

!!! warning "Five constraints"
    - `fuse: cat` needs every configured field present in every batch. A modality whose field set varies by source cannot use `cat`. Use `sum`, which tolerates missing fields.
    - A modality cannot use a `field_fuser:` and the [field attention pool](#field-attention-pool) at the same time. The pool replaces the field combine, so the build raises if both are set.
    - Set `fuse_norm_type` or `field_fuser.norm_type`, not both. Two norms on the same token stop the run with an error.
    - The block takes only the keys of the table above, and `fuse` takes only `sum` or `cat`. Another key or another value stops the run with an error.
    - A modality cannot use a `field_fuser:` with [`skip_embedder: true`](#skipping-the-per-field-embedder). The skipped fields keep their own widths, so neither combine mode fits them, and the build raises if both are set.

!!! note
    This embedder-level `field_fuser:` is unrelated to the top-level [`stream_fuser`](#stream_fuser), which routes side tokens around the backbone.

!!! example "A jet embedder with a residual SwiGLU field_fuser"
    ```yaml
    jet:
      kind: particle
      field_fuser:
        fuse: sum
        activation: SwiGLU
        mult: 4.0
        depth: 1
        residual: false
      fields:
        - {name: jet_pt, kind: continuous, transform: quantile_piecewise, piecewise: {}}
        - {name: jet_eta, kind: continuous, transform: learnable_periodic, periodic: {n_frequencies: 24}}
        - {name: jet_phi, kind: continuous, transform: periodic}
    ```

#### Skipping the Per-Field Embedder

By default every field is encoded into `dim` on its own and the results are summed, so the first layer is forced to treat the fields additively. `skip_embedder: true` removes that layer: each field contributes its transformed value at its natural width, the widths are concatenated, and a single `nn.Linear` projects the result to `dim`. One shared projection replaces the per-field ones, and it sees the fields side by side rather than pre-summed.

| Field | Concatenated width |
|---|---|
| `continuous`, `transform: periodic` | 2 - the $\sin$ and $\cos$ columns |
| `continuous`, any other fixed transform | 1 - the transformed scalar |
| `categorical`, `transform: onehot` | one column per category, plus the invalid slot |

!!! warning "Three kinds of field cannot be skipped"
    A skipped field must have a fixed width, so these three stop the run with an error:

    - A `continuous` field with `transform: quantile_piecewise`, `learnable_piecewise`, or `learnable_periodic`. Those three transforms are learned encoders of width `dim`.
    - A `categorical` field with `transform: none` or `table`. The table embedding is also an encoder of width `dim`. Use `transform: onehot` to skip it.
    - A `vector` field.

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
| `kind` | (required) | `continuous`, `categorical`, or `vector`. See [Field kinds](#field-kinds). |
| `dim` | (required for `vector`) | Inner dimension of a `vector` field. Forwarded to the embedding `nn.Linear(dim, embed_dim)`. |
| `transform` | `none` | Per-field preprocessing. See [Transforms](#transforms). |
| `piecewise` | `{}` | Options for `quantile_piecewise` / `learnable_piecewise` transforms. See [Piecewise spec](#piecewise-options). |
| `periodic` | `{}` | Options for `learnable_periodic` transform. See [Periodic spec](#periodic-options). |

#### Field Kinds

- `continuous` - one float for each token. The field goes through its [transform](#transforms), then through one encoder. The plain transforms (`none`, `log`, `log1p`, `tanh`, `standard`, `log_standard`, `minmax`, `logit`, `standard_logit`, and `periodic`) use one linear layer. The piecewise and the learnable-periodic transforms bring their own learned encoder.
- `vector` - a row of floats of a fixed length for each token, for example a 4-momentum. Set `dim` to the length of the row. One linear layer embeds the row. A transform does not apply to this kind.
- `categorical` - one integer category ID for each token. With `transform: none` the field goes through a learned table that all sources share. The table has one row for each category that `seesawml scale` found in any source, so a category has the same row in all sources. A field must therefore mean the same in all sources. Give a field with another meaning its own name. With [`transform: onehot`](#transforms) the field gets one column for each category, plus one column for the invalid slot.

### Transforms

Per-field preprocessing applied before the encoder. Some transforms need a fitting step (`seesawml scale` or `seesawml quantiles`); the table flags which.

| `transform` | Requires fitting | Behaviour |
|---|---|---|
| `none` | no | Identity. Passes the raw scalar to the encoder. |
| `log` | no | $\ln(\max(x, 10^{-6}))$. The clamp keeps the log finite at zero. |
| `log1p` | no | $\ln(1 + \max(x, 0))$. The clamp guards against tiny negative values from upstream floating-point noise. |
| `tanh` | no | $\tanh(x)$. Bounded squashing to $(-1, 1)$. Use for signed heavy-tailed features (e.g. transverse / longitudinal impact parameters in mm). |
| `periodic` | no | Stack $[\sin(x), \cos(x)]$ - closed-form, no learnable parameters. Use for $\phi$ and other true angular features. |
| `standard` | `seesawml scale` | Z-score normalization $(x - \mu) / \sigma$. |
| `log_standard` | `seesawml scale` | Z-score normalization of the logarithm, $(\ln(\max(x, 10^{-6})) - \mu) / \sigma$. Use for strictly-positive heavy-tailed features (`pt`, `e`, `met`), whose tail would stretch the $\sigma$ of `standard`. |
| `minmax` | `seesawml scale` | Min-max normalization to $[0, 1]$ from the same fitted scaler. |
| `logit`, `standard_logit` | `seesawml scale` | Logit transform (with optional standardization), useful for features in $(0, 1)$. |
| `quantile_piecewise` | `seesawml quantiles` | Quantile-binning + piecewise-linear ramps from pre-fitted edges. Adapted from [arxiv:2203.05556](https://arxiv.org/abs/2203.05556). |
| `learnable_piecewise` | no | Learnable bin edges instead of pre-fitted ones. Init from a uniform grid. |
| `learnable_periodic` | no | Learnable-frequency Fourier features $[\sin(2\pi c_i x), \cos(2\pi c_i x)]$ with $c_i$ random-init from $\mathcal{N}(0, \sigma_{\text{init}}^2)$. Adapted from [arxiv:2203.05556](https://arxiv.org/abs/2203.05556). |
| `onehot` | `seesawml scale` | `categorical` only. One column per category plus one for the invalid slot, and nothing learned. Needs [`skip_embedder: true`](#skipping-the-per-field-embedder), since the width is the category count rather than `dim`. |

!!! tip "Choosing a transform"
    Plain `log` is a robust default for strictly-positive heavy-tailed features (`pt`, `e`, `met`). Use `periodic` for $\phi$ and any other genuinely angular feature. Reach for `quantile_piecewise` when a feature's distribution has multiple modes or sharp tails - the encoder gets one ramp per quantile bin and can learn an arbitrary monotone-or-not mapping. `learnable_periodic` is useful when a feature carries multiscale structure (e.g. $\eta$).

!!! warning "Fitted transforms need scaler pickles"
    `standard`, `log_standard`, `minmax`, `logit`, `standard_logit`, and `quantile_piecewise` all read pre-fitted state from disk at composer build time. The composer raises at startup with a clear error if the corresponding `seesawml scale` / `seesawml quantiles` run is missing for any source.

#### Piecewise Options

Options inside the field's `piecewise:` block. Used by `quantile_piecewise` and `learnable_piecewise`.

| Key | Default | Description |
|-----|---------|-------------|
| `n_bins` | `null` | Number of bins for `learnable_piecewise`. `null` gives 16 bins. Ignored by `quantile_piecewise`, where the bin count comes from the fitted edges. |
| `learn_bins` | `true` | Whether bin edges are learnable. Read only by `learnable_piecewise`. The edges of `quantile_piecewise` are always the fitted ones. |
| `act` | `null` | Optional activation applied after the final projection. `null`, `gelu`, `relu`, etc. |
| `bins_per_source` | (auto) | Filled in by the composer from `seesawml quantiles` pickles. Do not set manually. |

#### Periodic Options

Options inside the field's `periodic:` block. Used by `learnable_periodic`.

| Key | Default | Description |
|-----|---------|-------------|
| `n_frequencies` | `24` | Number of $(\sin, \cos)$ frequency pairs. The minimum value is `1`. The width before the projection to `embed_dim` is `2 * n_frequencies + 1`. The one extra column is the per-token invalid flag. |
| `sigma_init` | `0.1` | Std of the Gaussian used to initialize the learnable frequencies. Smaller = smoother features at init. |
| `learn_frequencies` | `true` | When `false`, frequencies stay at their init and only the projection is learned. |
| `act` | `null` | Optional activation after the projection. |

## `composer`

The composer owns the shared token dim, joins per-modality streams, and handles CLS / register tokens. Both `embedders` and `composer` are required at the top level - supplying one without the other raises at startup.

| Key | Default | Description |
|-----|---------|-------------|
| `dim` | (required) | Shared token embedding dim. Typically `${backbone_config.embedding_dim}` so the composer and backbone agree. |
| `add_cls` | `true` | Prepend a learned CLS side token. Required when the backbone uses `pooling.kind: class`. Set `false` when using `pooling.kind: cross`. |
| `n_registers` | `0` | Number of learned register tokens added to the side stream (Darcet et al., "Vision Transformers Need Registers"). Useful as backbone scratchpads. |
| `expected_max_tokens` | `null` | Map of modality name to the most objects of it in one event that the model sees in training, the [`max_length`](hdf5.md) of the piles. The model does not apply it. The [ONNX export](onnx.md) writes it as `max_objects`, the most objects that the graph gets at inference. A modality without an entry has no cap. |
| `field_attention_pool` | `null` | Optional cross-attention block replacing the per-modality sum-over-fields. See [Field attention pool](#field-attention-pool). |

!!! note "CLS, registers, and pooling"
    Token IDs `255` and `254` are reserved for `CLS` and registers respectively, so a single composer can fit up to 250 user modalities. The backbone reads the CLS token only with `pooling.kind: class`. With `pooling.kind: cross` the run stops with an error if `add_cls` is `true`, because cross-attention pooling replaces the CLS token.

### Field Attention Pool

By default each modality's per-field embeddings are summed. The optional `field_attention_pool` block replaces the sum with a per-modality cross-attention read - the model learns "for this kind of object, how should the fields blend together" rather than treating every field with equal weight at every event row.

The last four keys work as the keys of the same name in [`backbone.attention`](backbone.md#backboneattention). Their defaults here are not the defaults there, so read the table.

| Key | Default | Description |
|-----|---------|-------------|
| `heads` | (required) | Number of attention heads. |
| `dim_head` | (required) | Per-head dimension. |
| `depth` | `1` | Stacked Perceiver-style cross-attention layers. Layer 0's query is the row query, layer $i+1$'s query is the residual output of layer $i$. KV is the same field stack at every layer. This key is not the `depth` of the backbone, which counts encoder layers. |
| `dropout` | `0.1` | Attention dropout, and FFN dropout when `ff_block` is set. One key covers both, unlike `attn_dropout` and `ff_dropout` in the backbone. |
| `ff_block` | `null` | Optional post-attention FFN. `SwiGLU`, `GeGLU`, `GELU`, `ReLU`, or `null` to disable. The backbone spells this key `ff_block_variant`. |
| `ff_mult` | `4.0` | Hidden-dim multiplier for `ff_block`. Ignored when `ff_block: null`. The backbone spells this key `ff_hidden_mult`. |
| `norm_type` | `RMSNorm` | Pre-norm and final-norm type. |
| `qk_norm_type` | `null` | Q/K normalization inside the attention. |
| `talking_heads` | `false` | Mix the attention scores across the heads. This key needs `sdp_backend: null`. |
| `sdp_backend` | `null` | The SDPA kernels that PyTorch may use, with the keys of [`backbone.attention.sdp_backend`](backbone.md#backboneattentionsdp_backend). |

!!! tip "Per-modality query, shared QKV"
    The pool keeps one learnable query vector per modality (so jets and electrons can learn independent "what matters" patterns) but shares the QKV / output / FFN projections across modalities. This keeps the parameter count modest while letting each modality pick its own pooling voice.

!!! note "Single-field modalities auto-skip the pool"
    Embedders with fewer than two fields bypass the pool automatically. A pool over a single field would just be an MLP, which is not the intent. The same modality can therefore have one field in one source and two in another without manual gating.

!!! warning "Static-F contract"
    When the pool is on, every configured field of a pooled modality **must** be present in every batch. Missing fields raise `RuntimeError`. The legacy sum path keeps the silent-drop behaviour for backward compatibility, but the pool requires a static field count for the per-modality row query to remain well-defined.

!!! warning "The pool needs the per-field encoders"
    The pool attends over the per-field encodings, which [`skip_embedder: true`](#skipping-the-per-field-embedder) removes. A pooled modality with `skip_embedder: true` stops the run with an error.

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

!!! example "1L training with field-attention pooling and a CLS tail"
    ```yaml
    embedders:
      events:
        kind: event
        n_tokens: 1
        per_field_norm: true
        per_field_weight: true
        fields:
          - {name: met,    kind: continuous, transform: quantile_piecewise, piecewise: {}}
          - {name: metphi, kind: continuous, transform: periodic}

      jet:
        kind: particle
        per_field_norm: true
        per_field_weight: true
        fields:
          - {name: jet_e,             kind: continuous, transform: quantile_piecewise, piecewise: {}}
          - {name: jet_pt,            kind: continuous, transform: quantile_piecewise, piecewise: {}}
          - {name: jet_eta,           kind: continuous, transform: learnable_periodic, periodic: {n_frequencies: 24, sigma_init: 0.1}}
          - {name: jet_phi,           kind: continuous, transform: periodic}
          - {name: jet_ftag_quantile, kind: categorical}

      el:
        kind: particle
        per_field_norm: true
        fields:
          - {name: el_pt,  kind: continuous, transform: quantile_piecewise, piecewise: {}}
          - {name: el_eta, kind: continuous, transform: learnable_periodic, periodic: {n_frequencies: 24, sigma_init: 0.1}}
          - {name: el_phi, kind: continuous, transform: periodic}

      mu:
        kind: particle
        per_field_norm: true
        fields:
          - {name: mu_pt,  kind: continuous, transform: quantile_piecewise, piecewise: {}}
          - {name: mu_eta, kind: continuous, transform: learnable_periodic, periodic: {n_frequencies: 24, sigma_init: 0.1}}
          - {name: mu_phi, kind: continuous, transform: periodic}

    composer:
      dim: ${backbone_config.embedding_dim}
      add_cls: true
      n_registers: 4
      expected_max_tokens:
        jet: 15
        el: 1
        mu: 1
      field_attention_pool:
        heads: 4
        dim_head: 16
        depth: 1
        dropout: 0.1
        ff_block: SwiGLU
        ff_mult: 4.0
        norm_type: RMSNorm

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
