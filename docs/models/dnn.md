# DNN

The DNN is a feed-forward network for flat features. Use it when each event is one row of numbers (for example `met`, `mll` and the jet counts) and there is no list of objects. It is the simplest backbone in SeeSawML.

The model has three steps:

1. **Embed.** The per-source scalers of the composer scale the fields. Then the `event` embedder transforms each field and encodes all the fields into one vector of width `composer.dim`. The embedder does this in one of two ways:
    - With `skip_embedder: false` (the default), each field has its own encoder, and the encoded fields are summed, each times its own gate.
    - With `skip_embedder: true`, there are no per-field encoders. The transformed values go side by side into one linear layer. Optionally, `standardize_continuous: true` puts a running z-score on the continuous columns before this layer.
2. **Body.** A stack of `depth` feed-forward blocks reads the vector. Each block is `Norm -> Linear -> activation -> Linear`. A skip connection adds the input of the block to its output, $x + \mathrm{FFN}(\mathrm{Norm}(x))$.
3. **Heads.** Each task head reads the output vector. The heads norm their input, so the body has no norm at the end.

The model makes no token stream. It has no attention between objects, no token pooling, no CLS token and no source conditioning. The [DNN Config](../config/dnn.md) page lists all the settings of a DNN run.

### Activations

The activation of the blocks:

- `GELU` and `ReLU` are the plain activations.
- `GeGLU` and `SwiGLU` are gated linear units. The first linear layer makes two halves. One half goes through the activation (GELU or SiLU) and then multiplies the other half. The gate doubles the width of the first linear layer, so a gated block has more weights at the same `ff_hidden_mult`.

### The Skip Connection

With `residual: true`, each block learns a correction to its input. The skip connection also gives the gradient a direct path to the first layers, so a deep stack trains well. With `residual: false`, each block replaces its input, as in a plain multilayer network.
