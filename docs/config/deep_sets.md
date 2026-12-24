# Deep Sets Config

Set by `model: DeepSets` in `backbone_config`.

!!! note "DeepSets pads the events itself"
    The dataloader packs the objects for every model. DeepSets pads the events of a batch to the longest one before the phi encoder, so the packing makes it no faster, and `varlen_backend` in `backbone.attention` has no effect.

## `backbone`

These keys are read only by DeepSets.

| Key | Default | Description |
|-----|---------|-------------|
| `model` | (required) | `DeepSets` |
| `embedding_dim` | (required) | Per-token width fed to the phi encoder. |
| `ff_block_variant` | `SwiGLU` | FFN activation for phi and rho blocks. One of `SwiGLU`, `GeGLU`, `GELU`, `ReLU`. |
| `norm_type` | `LayerNorm` | Normalization inside phi blocks and the final pre-pool norm. One of `LayerNorm`, `RMSNorm`, `SetNorm`. `SetNorm` needs `set_pooling: max` or `attention`. |
| `use_residual` | `true` | Residual connection around each phi FFN block. `false` for strict classical Deep Sets. |
| `layer_scale_init` | `null` | CaiT-style LayerScale initial value on each phi block. `null` disables. |
| `set_pooling` | `mean` | How to collapse per-token features to one per-event vector. One of `mean`, `sum`, `max`, `attention`. |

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

The model reads this block only with `set_pooling: attention`. The keys are the same as the shared [`backbone.pooling`](backbone.md#backbonepooling) keys. Three conditions are different for DeepSets:

- `set_pooling` selects the readout, not `kind`. DeepSets reads `kind` only for the check below.
- `mode: per_task` and `mode: multi_query` need `kind: cross`. Set that key together with the mode, or the run stops with an error.
- The rho decoder runs on the per-task vectors before the task heads.

## `backbone.attention`

Only used when `set_pooling: attention`. Consult [`backbone.attention`](backbone.md#backboneattention) for valid keys.
