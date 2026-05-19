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
| `modalities` | (required) | List of modality entries. Each entry declares `modality`, `pt`, `eta`, `phi`, and optionally `energy` or `rest_mass`, plus `quantities`. |
| `quantities` | - | Per-modality list of pairwise observables. Available: `delta_r`, `kt`, `z`, `m2`, `m_t2`, `fw_l1`, `fw_l2`, `fw_l3`, `fw_l4`. |
| `per_layer_bias` | `false` | Recompute pairwise bias at every attention layer. More expressive, more memory. |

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

!!! example "particle_attention with three modalities and optional MET injection"
    ```yaml
    backbone:
      particle_attention:
        embedding_dim: 128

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
    ```

    Use `energy` when the branch stores $E$ directly. Use `rest_mass: default` to have
    SeeSawML look up the PDG mass for the modality type (electron or muon). The two
    options are mutually exclusive.
