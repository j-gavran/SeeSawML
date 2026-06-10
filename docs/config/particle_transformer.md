# Particle Transformer Config

`model: ParticleTransformer` in `backbone_config`. See [backbone_config](backbone.md) for `checkpoint`, `inference`, `backbone.pooling`, `backbone.attention`, and `backbone.attention.sdp_backend` fields shared by all models.

## `backbone`

| Key | Default | Description |
|-----|---------|-------------|
| `model` | (required) | `ParticleTransformer` |
| `depth` | (required) | Number of particle self-attention layers. |
| `layer_scale_init` | `null` | CaiT-style LayerScale initial value on each residual branch. Recommended: `null` for depth ≤ 4, `1e-4` for depth 5-18, `1e-5` for depth 24+. |
| `source_conditioning_mode` | `additive` | `additive`, `film`, or `null`. |
| `modality_dropout_p` | `0.0` | Per-event modality dropout probability. |
| `compile` | `true` | `torch.compile` the backbone. |
| `compile_kwargs.fullgraph` | `true` | No Python control flow through the model. |
| `compile_kwargs.dynamic` | `true` | Allow variable sequence lengths. |

## `backbone.particle_attention`

| Key | Default | Description |
|-----|---------|-------------|
| `embedding_dim` | (required) | Width of the pairwise feature embedding network. |
| `depth` | `2` | Number of `Linear → SiLU` blocks in every pairwise-bias MLP (pairwise features, MET, and ftag). This is the depth of the bias embedders, distinct from `backbone.depth`, which is the encoder layer count. |
| `input_affine` | `false` | Prepend a mask-safe learnable per-channel affine (scale and bias, no running statistics) to the raw pairwise features before each bias MLP. |
| `bias_norm` | `false` | Normalize the hidden activations of every pairwise-bias MLP. Uses the same norm as `backbone.attention.norm_type` (`RMSNorm` or `LayerNorm`). |
| `modalities` | (required) | List of modality entries. Each entry declares `modality`, `pt`, `eta`, `phi`, and optionally `energy` or `rest_mass`, plus `quantities`. |
| `quantities` | - | Per-modality list of pairwise observables. Available: `delta_r`, `kt`, `z`, `m2`, `m_t2`, `fw_l1`, `fw_l2`, `fw_l3`, `fw_l4`. |
| `per_layer_bias` | `false` | Recompute pairwise bias at every attention layer. More expressive, more memory. |

!!! note "When to use `input_affine`"
    The pairwise observables sit on very different scales, for example `m2` is large while `z` is near zero. `input_affine` gives the bias MLP a learnable per-channel rescale of those features as a starting point. It carries no running statistics, so unlike batch norm it is safe with padded pairs and per-modality channel gating. It starts as the identity, so turning it on does not change the model at initialization.

### MET injection

| Key | Default | Description |
|-----|---------|-------------|
| `met.event_modality` | (required) | Modality name carrying MET features (e.g. `met`). |
| `met.pt` | (required) | Branch name for MET magnitude. |
| `met.phi` | (required) | Branch name for MET azimuthal angle. |
| `met.quantities` | (required) | MET-particle features to compute. Available: `cos_dphi`, `sin_dphi`, `ln_m_t`. |
| `met.modalities` | (required) | Which particle modalities receive MET injection. |
| `met.injection_mode` | `gate` | `gate` (recommended) or `add`. |
| `met.pairwise_symmetric` | `true` | Add symmetric MET pairwise attention bias. |

### Flavor-tag (ftag) bias

A standalone learnable per-head attention bias built from the per-jet flavor-tag PCFT quantile. One learnable weight `w[bin]` is trained per quantile bin and used to build the selected per-pair quantities. Adding the `ftag` block enables the bias.

| Key | Default | Description |
|-----|---------|-------------|
| `ftag.flavor` | (required) | Per-jet quantile column feeding the bias, e.g. `jet_ftag_quantile`. |
| `ftag.quantities` | all three | Per-pair features to include: `ftag_min` is `min(w_i, w_j)`, `ftag_prod` is `w_i * w_j`, and `ftag_mass_window` is `w_i * w_j` times a Gaussian on the pair mass. |
| `ftag.modalities` | all participating | Particle modalities the bias gates to, e.g. `[jet]`. |
| `ftag.ftag_mass_mu` | `110.0` | Gaussian mass-window center in GeV, learnable. Used by `ftag_mass_window`. |
| `ftag.ftag_mass_sigma` | `25.0` | Gaussian mass-window width in GeV, learnable. |
| `ftag.bin_weights_learnable` | `true` | Train the per-bin weight. Set `false` to freeze the prior as a fixed flavor map. |
| `ftag.ftag_num_bins` | `8` | Number of quantile bins. The bin index is `quantile + 1`, so a `-1` "untagged" value maps to the first bin. |
| `ftag.hidden_dim` | backbone `embedding_dim` | Hidden width of the ftag embedder. |
| `ftag.prior_weights` | `null` | Optional `{quantile_bin: weight}` map warm-starting individual bins. Bins left out start at the neutral `0.5`. |
| `ftag.zero_bins` | `null` | Optional list of quantile bins forced to exactly `0` and frozen, excluding their jets from the bias (e.g. `[-1, 0]`). |

!!! note "Why a per-bin weight"
    The PCFT quantile is an ordered working-point index, not a charm probability, and it is not monotone in charm content. A learnable per-bin weight lets the model find the right weight for each bin instead of assuming a linear scale.

!!! tip "Warm-starting the per-bin weights"
    Each bin's weight starts at a neutral `0.5`, which the model is free to move in either direction. Because the weights are read through a learnable embedder, there is no built-in pressure for any (e.g. charm) bins to grow and light or b bins to shrink. Pass `prior_weights` to give the model a charm-shaped starting point, for example weight the central charm working points high and the light and b working points low. The weights keep training from there unless you also set `bin_weights_learnable: false`, which freezes the prior as a fixed flavor map. To drop specific bins entirely, list them in `zero_bins`: those bins are forced to exactly `0` and frozen, so any pair involving one of their jets contributes nothing to the bias.

!!! example "particle_attention with three modalities and optional MET injection"
    ```yaml
    backbone:
      particle_attention:
        embedding_dim: 128
        depth: 2
        input_affine: false

        modalities:
          - modality: jet
            pt: jet_pt
            eta: jet_eta
            phi: jet_phi
            energy: jet_e
            quantities: [delta_r, kt, z, m2]

          - modality: el
            pt: el_pt
            eta: el_eta
            phi: el_phi
            rest_mass: default
            quantities: [delta_r, kt, z, m2]

          - modality: mu
            pt: mu_pt
            eta: mu_eta
            phi: mu_phi
            rest_mass: default
            quantities: [delta_r, kt, z, m2]

        # Optional MET injection
        met:
          event_modality: met
          pt: met
          phi: metphi
          quantities: [cos_dphi, sin_dphi, ln_m_t]
          modalities: [jet, el, mu]
          pairwise_symmetric: true

        # Optional flavor-tag bias
        ftag:
          flavor: jet_ftag_quantile
          quantities: [ftag_min, ftag_prod, ftag_mass_window]
          modalities: [jet]
          ftag_mass_mu: 110.0
          ftag_mass_sigma: 25.0
          # Optional charm prior (bin -> weight). Omitted bins start at 0.5.
          prior_weights: {1: 0.5, 2: 0.8, 3: 0.95, 4: 0.3, 5: 0.1, 6: 0.02}
          # Optional bins forced to exactly 0 and frozen (untagged + light excluded).
          zero_bins: [-1, 0]
    ```

    Use `energy` when the branch stores $E$ directly. Use `rest_mass: default` to have
    SeeSawML look up the PDG mass for the modality type (electron or muon). The two
    options are mutually exclusive.

## `backbone.moe`

Replace the FFN inside selected encoder layers with a mixture-of-experts FFN. Only `ParticleTransformer` reads this block. Add `moe` to enable it, omit it to keep the standard shared FFN on every layer.

Each entry under `blocks` picks a `kind` and the encoder `layers` it replaces:

- `modality` gives each modality its own FFN and routes every token to its modality's expert by exact modality-id match. No learned router and no auxiliary loss.
- `learned` is a top-k mixture with a learned router and a load-balancing auxiliary loss.

| Key | Default | Description |
|-----|---------|-------------|
| `aux_coef` | `1.0` | Outer scale on the learned-MoE auxiliary loss added to the training loss. |
| `dropout` | `0.0` | Default expert dropout for every block. A block may override it with its own `dropout`. See the note below. |
| `blocks` | `[]` | List of per-block configs (see below). |

### `backbone.moe.blocks`

Keys read by every block:

| Key | Default | Description |
|-----|---------|-------------|
| `kind` | `learned` | `modality` (one FFN per modality, no router) or `learned` (top-k router with aux loss). |
| `layers` | (required) | Encoder layer indices this block replaces, e.g. `[0, 1, 2, 3]`. |
| `expert_hidden_dim` | `4 x embedding_dim` | Hidden width of each expert FFN. |
| `dropout` | `moe.dropout` | Per-block expert dropout. Falls back to the top-level `moe.dropout` when unset. |
| `disable_drop_path` | `true` | Zero the DropPath (stochastic depth) on the replaced layers. |
| `disable_layer_dropout` | `true` | Zero the attention dropout on the replaced layers. |

Learned-only keys (ignored when `kind: modality`):

| Key | Default | Description |
|-----|---------|-------------|
| `n_experts` | (required) | Number of parallel expert FFNs. |
| `top_k` | `2` | Experts each token is routed to. |
| `routing_mode` | `token_choice` | `token_choice` (each token picks its top experts) or `expert_choice` (each expert picks its top tokens, perfect balance, no aux loss). |
| `capacity_factor` | `1.25` | Token-choice only. Per-expert token-budget slack. Tokens beyond capacity are dropped and carried by the residual. |
| `aux_loss_coef` | `0.01` | Weight on the load-balancing aux loss inside the block. |
| `router_jitter_eps` | `0.01` | Multiplicative router-input jitter during training. |
| `z_loss_coef` | `0.001` | Router z-loss, penalizes large router logits for stability. |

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
