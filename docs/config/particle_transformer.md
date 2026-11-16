# Particle Transformer Config

Set `model: ParticleTransformer` in `backbone_config`.

## `backbone`

These keys are read only by ParticleTransformer. All models also share `source_conditioning_mode`, `compile`, `compile_kwargs`, and `recompile_limit`. See [`backbone`](backbone.md#backbone) for those keys.

| Key | Default | Description |
|-----|---------|-------------|
| `model` | (required) | `ParticleTransformer` |
| `depth` | `3` | Number of particle self-attention layers. |
| `layer_scale_init` | `null` | Initial value on each residual branch. Recommended: `null` for depth ≤ 4, `1e-4` for depth 5-18, `1e-5` for depth 24+. The builder also accepts this key under `backbone.attention`, but the value here wins. Adapted from [arxiv:2103.17239](https://arxiv.org/abs/2103.17239). |

## `backbone.particle_attention`

All pairwise channels (kinematic, MET, and flavor-tag) are computed without gradients and feed one shared embedding network configured under `pairwise_embedder`. Each modality entry declares its kinematic columns and quantities, plus optional `met` and `ftag` blocks that opt the modality into the static MET and flavor-tag channels.

The block is optional. Omit `particle_attention`, or omit its `modalities` list, and the model runs plain attention with no pairwise bias.

| Key | Default | Description |
|-----|---------|-------------|
| `pairwise_embedder` | defaults | The shared pairwise-bias embedder. See [the pairwise embedder](#pairwise-embedder). |
| `modalities` | (required) | List of modality entries. Each entry declares `modality`, `pt`, `eta`, `phi`, and optionally `energy` or `rest_mass`, plus `quantities` and the optional `met` and `ftag` blocks. |
| `met_injection` | `null` | MET token-injection path. See [MET injection](#met-injection). |
| `log_kind` | `log1p` | Log of the kinematic pair channels and of the MET `ln_m_t`, `log1p` or `log`. Values below `epsilon` clamp to `log(1e-6) = -13.8`. The signed Fox-Wolfram kernels always keep the signed `log1p`. |
| `kinematics_dtype` | `float32` | Precision of the pair kinematics, `float32` or `float64`. `float64` also takes the MET `ln_m_t` in its precise form, which keeps the transverse mass of a particle close to the MET in `phi`. Set `float64` for every new model. |
| `momentum_unit` | `GeV` | Unit of the `pt` and `energy` columns after every processor, `GeV` or `MeV` in any case. Rest masses and the ftag mass window are written in GeV and converted to this unit. Keep `GeV` if a [`ScaleBranchProcessor`](dataset.md#scalebranchprocessor) already converts the columns from MeV. |
| `met_unit` | `momentum_unit` | Unit of the MET `pt` column of the `met` blocks and of `met_injection`, `GeV` or `MeV` in any case. The column is converted to `momentum_unit` before the MET channels are computed. Set it when the MET comes in another unit than the particle momenta, e.g. `met` in GeV next to `jet_pt` in MeV. |

Per-modality entry keys:

| Key | Default | Description |
|-----|---------|-------------|
| `modality` | (required) | Modality name, must match an `embedders` block. |
| `pt`, `eta`, `phi` | (required) | Kinematic column names. |
| `energy` | `null` | Energy column. Wins over `rest_mass` when both are set. |
| `rest_mass` | `null` | Particle rest mass in GeV used to derive energy, converted with `momentum_unit`. `default` looks up the PDG mass for the modality type. |
| `quantities` | (required) | Kinematic pairwise observables for this modality. Available: `delta_r`, `kt`, `z`, `m2`, `m_t`, `fw_l1`, `fw_l2`, `fw_l3`, `fw_l4`. |
| `met` | `null` | MET pairwise channels for this modality. See [MET pairwise channels](#met-pairwise-channels). |
| `ftag` | `null` | Flavor-tag pairwise channels for this modality. See [flavor-tag channels](#flavor-tag-ftag-channels). |

Channel gating is per pair and OR-style: a channel is active for the pair $(i, j)$ when at least one of the two token modalities lists it. Inactive channels are zeroed before the shared embedder.

### Pairwise Embedder

The shared network is a masked batch norm over the raw channels, a `Linear` projection to `embedding_dim`, and a stack of feed-forward blocks (the same family as the encoder FFN), followed by one `Linear` head per encoder layer (with `per_layer_bias`) or a single shared head (optionally rescaled per layer with `per_layer_affine`).

| Key | Default | Description |
|-----|---------|-------------|
| `pairwise_embedder.embedding_dim` | `null` | Network width. `null` matches the backbone `embedding_dim`. |
| `pairwise_embedder.depth` | `2` | Number of stacked feed-forward blocks. Distinct from `backbone.depth`, which is the encoder layer count. |
| `pairwise_embedder.activation` | `SwiGLU` | Feed-forward block variant: `ReLU`, `GELU`, `GeGLU`, or `SwiGLU`. |
| `pairwise_embedder.mult` | `2.0` | Hidden multiplier inside each feed-forward block. |
| `pairwise_embedder.dropout` | `0.0` | Dropout inside the feed-forward blocks. |
| `pairwise_embedder.norm_type` | `null` | Pre-normalization inside each block (`RMSNorm` or `LayerNorm`). `null` adds no norm. |
| `pairwise_embedder.residual` | `true` | Residual connection around each stacked block. |
| `pairwise_embedder.input_norm` | `true` | Standardise the raw pairwise channels with a masked batch norm. Training also normalises with the running statistics (a cumulative average), so training and evaluation apply the same transform. See [the model page](../models/particle_transformer.md#the-shared-pairwise-embedder). |
| `pairwise_embedder.per_layer_bias` | `false` | One head projection per attention layer instead of a single shared bias. More expressive, more memory. |
| `pairwise_embedder.per_layer_affine` | `false` | Keep the single shared head but give every attention layer its own per-head scale and shift (`scale[l] * bias + shift[l]`, starting at 1 and 0), so each layer can re-weight the shared pair bias for only `2 * depth * heads` extra numbers. |
| `pairwise_embedder.zero_init_head` | `false` | Start the head projections at zero, so the pair bias is exactly zero until the embedder has learned one. For a network seeded by [`backbone_config.pretrained`](backbone.md#pretrained) that never saw these pair channels. |

### MET Pairwise Channels

Adding a `met` block to a modality entry contributes static MET pair channels to the shared embedder for that modality's tokens. For each MET quantity the pair gets two symmetric channels, the sum and the absolute difference of the two per-particle values. MET is event-level, so every modality that declares the block must declare it identically.

| Key | Default | Description |
|-----|---------|-------------|
| `met.event_modality` | `events` | Modality name carrying the event-level MET fields (e.g. `met`). |
| `met.pt` | `met` | Column name for the MET magnitude. |
| `met.phi` | `metphi` | Column name for the MET azimuthal angle. |
| `met.quantities` | all three | MET-particle features to compute. Available: `cos_dphi`, `sin_dphi`, `ln_m_t`. Each contributes two pairwise channels. |

### Flavor-Tag (ftag) Channels

Adding an `ftag` block to a modality entry contributes static per-pair flavor channels to the shared embedder. All channels are built from one fixed per-bin charm weight `w[bin]` applied to the per-jet PCFT quantile. There are no learnable parameters in the channels themselves, the shared embedder learns how to read them. Modalities that declare the block must declare it identically, except `flavor` which is naturally per-modality.

| Key | Default | Description |
|-----|---------|-------------|
| `ftag.flavor` | (required) | Per-jet quantile column feeding the channels, e.g. `jet_ftag_quantile`. |
| `ftag.quantities` | all three | Per-pair channels to include: `ftag_min` is `min(w_i, w_j)`, `ftag_prod` is `w_i * w_j`, and `ftag_mass_window` is `w_i * w_j` times a Gaussian on the pair mass. |
| `ftag.ftag_mass_mu` | `110.0` | Gaussian mass-window center in GeV, fixed, converted with `momentum_unit`. Used by `ftag_mass_window`. |
| `ftag.ftag_mass_sigma` | `25.0` | Gaussian mass-window width in GeV, fixed, converted with `momentum_unit`. The value must be more than `0.0`. |
| `ftag.ftag_num_bins` | `8` | Number of quantile bins. The bin index is `quantile + 1`, so a `-1` "untagged" value maps to the first bin. A quantile must therefore be `-1` or more, and `ftag_num_bins - 2` or less. |
| `ftag.prior_weights` | `null` | Optional `{quantile_bin: weight}` map setting individual bins, e.g. a charm prior. Bins left out use the neutral `0.5`. Each weight must be `0.0` or more, and `1.0` or less. A bin outside the quantile range stops the run with an error. |
| `ftag.zero_bins` | `null` | Optional list of quantile bins forced to exactly `0`, excluding their jets from the channels (e.g. `[-1, 0]`). A bin outside the quantile range stops the run with an error. |

!!! note "Why a per-bin weight"
    The PCFT quantile is an ordered working-point index, not a charm probability, and it is not monotone in charm content. A per-bin weight table encodes the right weight for each bin instead of assuming a linear scale.

!!! tip "Setting the per-bin weights"
    Each bin's weight is fixed at construction. Bins left out of `prior_weights` use the neutral `0.5`, so pass a charm-shaped map to weight the central charm working points high and the light and b working points low. To drop specific bins entirely, list them in `zero_bins`: those bins get exactly `0`, so any pair involving one of their jets contributes nothing to the flavor channels. The shared embedder still learns how the channels translate into attention biases, only the per-jet weights are static.

### MET Injection

The `met_injection` block enables the separate token-injection path: per-particle MET features are embedded by a small MLP and combined with the particle tokens before the attention blocks. It is independent of the per-modality `met` pairwise channels, either can be used without the other.

| Key | Default | Description |
|-----|---------|-------------|
| `met_injection.event_modality` | `events` | Modality name carrying the event-level MET fields. |
| `met_injection.pt` | `met` | Column name for the MET magnitude. |
| `met_injection.phi` | `metphi` | Column name for the MET azimuthal angle. |
| `met_injection.quantities` | all three | MET-particle features fed to the injection embedder. |
| `met_injection.mode` | `add` | `add` or `gate`. |
| `met_injection.gate_init_bias` | `0.0` | Initial bias of the gate MLP's final layer in `gate` mode. `0.0` gives an initial gate of 0.5. |
| `met_injection.embedding_dim` | `null` | Output width of the injection embedder. `null` matches the backbone `embedding_dim`. |
| `met_injection.hidden_dim` | `32` | Hidden width of the injection embedder MLP. |

!!! example "particle_attention with three modalities, MET and flavor-tag channels"
    ```yaml
    backbone:
      particle_attention:
        pairwise_embedder:
          embedding_dim: 128
          depth: 2
          activation: SwiGLU
          mult: 2.0
          dropout: 0.0
          norm_type: RMSNorm
          residual: true
          input_norm: true
          per_layer_bias: false

        modalities:
          - modality: jet
            pt: jet_pt
            eta: jet_eta
            phi: jet_phi
            energy: jet_e
            ftag:
              flavor: jet_ftag_quantile
              ftag_mass_mu: 125.0
              ftag_mass_sigma: 30.0
              ftag_num_bins: 8
              # Per-bin charm weights (bin -> weight). Omitted bins use 0.5.
              prior_weights: {1: 0.7, 2: 0.85, 3: 0.95}
              # Bins forced to exactly 0 (untagged, light, and b excluded).
              zero_bins: [-1, 0, 4, 5, 6]
              quantities: [ftag_min, ftag_prod, ftag_mass_window]
            met: &met
              event_modality: met
              pt: met
              phi: metphi
              quantities: [cos_dphi, sin_dphi, ln_m_t]
            quantities: [delta_r, kt, z, m2, m_t]

          - modality: el
            pt: el_pt
            eta: el_eta
            phi: el_phi
            rest_mass: default
            met: *met
            quantities: [delta_r, kt, z, m2, m_t]

          - modality: mu
            pt: mu_pt
            eta: mu_eta
            phi: mu_phi
            rest_mass: default
            met: *met
            quantities: [delta_r, kt, z, m2, m_t]

        # Optional MET token injection
        met_injection:
          event_modality: met
          pt: met
          phi: metphi
          quantities: [cos_dphi, sin_dphi, ln_m_t]
          mode: add
    ```

    Use `energy` when the branch stores $E$ directly. Use `rest_mass: default` to have
    SeeSawML look up the PDG mass for the modality type (electron or muon). The two
    options are mutually exclusive.

## `backbone.moe`

Replace the FFN inside selected encoder layers with a mixture-of-experts FFN. Only `ParticleTransformer` reads this block. Add `moe` to enable it, omit it to keep the standard shared FFN on every layer.

<figure markdown="span">
  [![One FFN compared with a mixture of experts](../images/moe.png){ width="800" }](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mixture-of-experts)
  <figcaption>A dense layer keeps one FFN. A mixture-of-experts layer keeps several expert FFNs in its place, and each token goes to a subset of them. The figure shows a decoder, but SeeSawML makes the same replacement in an encoder layer.</figcaption>
</figure>

Each entry under `blocks` picks a `kind` and the encoder `layers` it replaces:

- `modality` gives each modality its own FFN and routes every token to its modality's expert by exact modality-id match. No learned router and no auxiliary loss.
- `learned` is a top-k mixture with a learned router and a load-balancing auxiliary loss. It follows the sparsely-gated mixture of [arxiv:1701.06538](https://arxiv.org/abs/1701.06538) and the Switch Transformer of [arxiv:2101.03961](https://arxiv.org/abs/2101.03961). The auxiliary loss, the capacity limit, and the router jitter all come from the Switch Transformer.

| Key | Default | Description |
|-----|---------|-------------|
| `aux_coef` | `1.0` | Outer scale on the learned-MoE auxiliary loss added to the training loss. |
| `dropout` | `0.0` | Default expert dropout for every block. A block may override it with its own `dropout`. See the note below. |
| `blocks` | one learned block | List of per-block configs (see below). Without this list the parser makes one `learned` block out of the other keys of `moe`. See the note below. |

!!! note "The short form of the moe block"
    Write the keys of a single `learned` block directly under `moe` and leave out the `blocks` list. `moe: {n_experts: 8, layers: [0, 1]}` and a `blocks` list with the one block give the same model. Use the `blocks` list for two or more blocks.

### `backbone.moe.blocks`

Keys read by every block:

| Key | Default | Description |
|-----|---------|-------------|
| `kind` | `learned` | `modality` (one FFN per modality, no router) or `learned` (top-k router with aux loss). |
| `layers` | (required) | Encoder layer indices this block replaces, e.g. `[0, 1, 2, 3]`. Each index must be `0` or more, and less than `backbone.depth`. An index outside that range stops the run with an error. |
| `expert_hidden_dim` | `4 x embedding_dim` | Hidden width of each expert FFN. |
| `dropout` | `moe.dropout` | Per-block expert dropout. Falls back to the top-level `moe.dropout` when unset. |
| `disable_drop_path` | `true` | Zero the DropPath (stochastic depth) on the replaced layers. |
| `disable_layer_dropout` | `true` | Zero the attention dropout on the replaced layers. |

Learned-only keys (ignored when `kind: modality`):

| Key | Default | Description |
|-----|---------|-------------|
| `n_experts` | (required) | Number of parallel expert FFNs. |
| `top_k` | `2` | Experts each token is routed to. |
| `routing_mode` | `token_choice` | `token_choice` (each token picks its top experts) or `expert_choice` (each expert picks its top tokens, perfect balance, no aux loss). With `expert_choice` no expert reads some of the tokens. The residual connection carries those tokens through the layer. Expert choice is from [arxiv:2202.09368](https://arxiv.org/abs/2202.09368). |
| `capacity_factor` | `1.25` | Token-choice only. Per-expert token-budget slack. Tokens beyond capacity are dropped and carried by the residual. |
| `aux_loss_coef` | `0.01` | Weight on the load-balancing aux loss inside the block. The loss is the one of [arxiv:2101.03961](https://arxiv.org/abs/2101.03961). |
| `router_jitter_eps` | `0.01` | Multiplicative router-input jitter during training. |
| `z_loss_coef` | `0.001` | Router z-loss, penalizes large router logits for stability. Adapted from [arxiv:2202.08906](https://arxiv.org/abs/2202.08906) (ST-MoE). |

Modality-only keys (ignored when `kind: learned`):

| Key | Default | Description |
|-----|---------|-------------|
| `modality_ids` | from composer | Explicit list of modality ids to build experts for. Defaults to every modality the composer registered. |

!!! example "Modality experts on early layers, learned experts on late layers"
    ```yaml
    backbone:
      moe:
        aux_coef: 1.0
        dropout: 0.1 # default expert dropout for every block

        blocks:
          - kind: modality
            layers: [0, 1, 2, 3]
            expert_hidden_dim: 512

          - kind: learned
            layers: [6, 7]
            n_experts: 8
            top_k: 2
            expert_hidden_dim: 512
            dropout: 0.0 # override: no dropout on the learned block
    ```
