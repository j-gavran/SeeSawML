# Deep Sets Config

`model: DeepSets` in `backbone_config`. See [backbone_config](backbone.md) for `checkpoint` and `inference` fields shared by all models.

## `backbone`

| Key | Default | Description |
|-----|---------|-------------|
| `model` | (required) | `DeepSets` |
| `embedding_dim` | (required) | Per-token width fed to the phi encoder. |
| `ff_block_variant` | `SwiGLU` | FFN activation for phi and rho blocks. One of `SwiGLU`, `GeGLU`, `GELU`, `ReLU`. |
| `norm_type` | `LayerNorm` | Normalization inside phi blocks and the final pre-pool norm. One of `LayerNorm`, `RMSNorm`, `SetNorm`. |
| `use_residual` | `true` | Residual connection around each phi FFN block. `false` for strict classical Deep Sets. |
| `layer_scale_init` | `null` | CaiT-style LayerScale initial value on each phi block. `null` disables. |
| `set_pooling` | `mean` | How to collapse per-token features to one per-event vector. One of `mean`, `sum`, `max`, `attention`. |
| `source_conditioning_mode` | `additive` | `additive`, `film`, or `null`. |
| `modality_dropout_p` | `0.0` | Per-event modality dropout probability. |
| `compile` | `true` | `torch.compile` the backbone. |
| `compile_kwargs.dynamic` | `false` | Set `true` if sequence length varies at runtime. |

## `backbone.encoder`

Phi encoder - per-token MLP stack, no cross-token mixing.

| Key | Default | Description |
|-----|---------|-------------|
| `layers` | `3` | Number of `DeepSetsBlock` layers. |
| `hidden_dim` | `null` | FFN hidden width inside each block. `null` defaults to `embedding_dim`. |
| `dropout` | `0.0` | Dropout inside FFN blocks. |
| `out_dim` | `null` | Output width of the phi stack (pooled vector dimension). `null` defaults to `embedding_dim`. |

## `backbone.decoder`

Rho decoder - post-pool MLP applied to the pooled event vector.

| Key | Default | Description |
|-----|---------|-------------|
| `layers` | `2` | Number of decoder layers. `0` makes the decoder an identity (heads consume pooled features directly). |
| `hidden_dim` | `null` | Hidden width of each decoder layer. `null` defaults to `encoder.out_dim`. |
| `dropout` | `0.0` | Dropout inside decoder layers. |
| `out_dim` | `null` | Output width fed to every task head. `null` defaults to `encoder.out_dim`. |

## `backbone.pooling`

Only consulted when `set_pooling: attention`.

| Key | Default | Description |
|-----|---------|-------------|
| `mode` | `shared` | `shared` produces one pooled vector for all heads. `per_task` produces one per task head. `multi_query` gives each head its own block of `n_queries` queries, combined into one vector. `per_task` and `multi_query` require `kind: cross`. |
| `kind` | - | Must be set to `cross` when `mode` is `per_task` or `multi_query`. |
| `n_queries` | `4` | Number of pooling queries per task. Only read when `mode: multi_query`. |
| `combine` | `concat` | How a task's `n_queries` views are merged. `concat` projects them with a learned linear layer. `mean` averages them. Only read when `mode: multi_query`. |
| `query_dropout` | `0.0` | Probability of zeroing each query view before the combiner during training. Off at eval. Only read when `mode: multi_query`. |

The per-task vectors pass through the rho decoder before the heads, the same as `per_task`.

## `backbone.attention`

Only used when `set_pooling: attention`. Same fields as [Particle Transformer attention](particle_transformer.md#backboneattention).
