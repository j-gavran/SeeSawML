
# Preprocessing and Embeddings

The SeeSawML preprocessing pipeline transforms raw physics variables into dense embedding vectors before they enter the main model architecture. The pipeline has four stages, each configurable independently:

1. **Feature Scaling** - normalizes raw numerical and categorical features inside the model.
2. **Embedders** -   maps each scalar feature to a learned vector of dimension $E$.
3. **Reducers** -  collapses the per-feature embedding tensor along the feature axis.
4. **Mixers** (jagged only) -  lets features interact *before* reduction.

All four stages are part of the `nn.Module` graph and are trained jointly with the rest of the model. The full flow is:

```
raw features -> NNDatasetScaler -> Embedder -> (Mixer) -> Reducer -> PostEmbeddings -> model
```

<figure markdown="span">
  [![Embedding NN](../images/mlp_emb.png){ width="800" }](https://towardsdatascience.com/improving-tabtransformer-part-1-linear-numerical-embeddings-dbc3be3b5bb5/)
  <figcaption>Embeddings with both numerical and categorical features.</figcaption>
</figure>

## Feature Scaling

Feature scaling is the first operation applied to raw input tensors. It runs inside the model as a non-trainable `nn.Module` (`NNDatasetScaler`) that wraps pre-fitted sklearn scalers as frozen PyTorch buffers. Because it is part of the model graph, scaling is automatically applied during both training and inference (including ONNX export) without any external preprocessing step.

The scaler is configured per dataset (events, jets, electrons, muons, ...) in the **dataset config** under the `feature_scaling` field:

```yaml
# dataset_config.yaml
feature_scaling:
  numer_scaler_type: standard       # numerical scaler type (see table below)
  categ_scaler_type: categorical    # categorical scaler type
  save_path: null                   # path to save/load fitted scalers (null = default)
  n_max: null                       # max events for fitting (null = all)
  scaler_params:                    # extra kwargs passed to sklearn scaler
    partial_fit: true
    copy: true
```

Setting `numer_scaler_type: null` disables numerical scaling; setting `categ_scaler_type: null` disables categorical scaling.

### Numerical Scalers

| Scaler | Config value | Transform | Notes |
|--------|-------------|-----------|-------|
| **Standard** | `standard` | $(X - \mu) / \sigma$ | Zero-mean, unit-variance. Uses sklearn `StandardScaler`. |
| **MinMax** | `minmax` | $(X - X_\min) / (X_\max - X_\min) \cdot r + r_\min$ | Scales to a target range (default $[0, 1]$). Uses sklearn `MinMaxScaler`. |
| **Logit** | `logit` | $\text{logit}(\text{clamp}(\text{minmax}(X)))$ | MinMax to $[0,1]$, then logit transform with smoothing parameter $\alpha$. Useful for features with heavy tails. |
| **Standard-Logit** | `standard_logit` | $(\text{logit}(\text{clamp}(\text{minmax}(X))) - \mu) / \sigma$ | Logit followed by standardization. Combines bounded and centered scaling. |

### Categorical Scaler

Categorical features are re-indexed by `NNCategoricalScaler` which maps original category values to sequential integer indices suitable for `nn.Embedding` lookup. The invalid category token (`-2147483648`) is preserved through both forward and inverse transforms.

## Embedders

Embedders transform individual scalar features into dense vectors of dimension $E$ (`embedding_dim`). Numerical and categorical features use separate embedding modules, and their outputs are concatenated along the feature axis before reduction.

### Numerical Embeddings

There are three numerical embedding strategies, selected via the `embeddings` config:

#### 1. Broadcast Linear (default)

Each feature $x_i$ is mapped to $E$ dimensions by a shared-weight broadcast:

$$x_i \mapsto x_i \cdot \mathbf{w}_i + \mathbf{b}_i$$

where $\mathbf{w}_i, \mathbf{b}_i \in \mathbb{R}^E$ are learnable parameters per feature. This is the default when neither `numer_feature_wise_linear` nor `ple` is set.

- Flat input: $(B, F) \to (B, F, E)$
- Jagged input: $(B, P, F) \to (B, P, F, E)$

Weights are initialized from $\mathcal{N}(0, 0.02)$ and biases from zero.

#### 2. Feature-Wise Linear

Enabled by setting `numer_feature_wise_linear: true`. Each feature gets its own independent `nn.Linear(1, E)` layer instead of a shared broadcast multiply. This gives each feature a fully independent affine transform with separate weight matrices, allowing richer per-feature representations at the cost of more parameters.

#### 3. Piecewise Linear Encoding (PLE)

Enabled by setting the `ple` field. PLE discretizes each continuous feature into bin occupancy fractions, then projects the bin vector to $E$ dimensions via a linear layer. This allows the model to learn non-linear relationships between feature values and their representations. See [arXiv:2203.05556](https://arxiv.org/abs/2203.05556).

Three binning schemes are available:

| Scheme | Config | Description |
|--------|--------|-------------|
| **Quantile** (default) | `ple: {}` or `ple: true` | Bins precomputed from training data quantiles. Run `calculate_quantiles` before training. |
| **Learnable** | `ple: {learn_bins: true}` | Bin edges are `nn.Parameter`s optimized during training. Features should be normalized to $[0, 1]$. |
| **Uniform** | `ple: {uniform_bins: true}` | Fixed uniform bins on $[0, 1]$. Features should be normalized to $[0, 1]$. |

!!! Tip "Computing Quantile Bins"
    Quantile bins must be precomputed using the `calculate_quantiles` command before training. Enable it by setting the number of bins in `dataset_config.ple_bins`. The bins are saved as a pickle file indexed by a hash of the dataset configuration.

**PLE configuration options** (under `embeddings.ple`):

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `learn_bins` | `bool` | `false` | Use learnable bin edges (mutually exclusive with `uniform_bins`). |
| `uniform_bins` | `bool` | `false` | Use fixed uniform bins (mutually exclusive with `learn_bins`). |
| `act` | `str | null` | `null` | Activation function after the linear projection (e.g. `GELU`, `ReLU`). |
| `dropout` | `float` | `0.0` | Dropout rate applied after the PLE layer. |
| `norm_type` | `str | null` | `null` | Normalization after the PLE layer. Options: `RMSNorm`, `LayerNorm`, or `null` (disabled). |

### Categorical Embeddings

Categorical features are embedded using standard PyTorch `nn.Embedding` layers. Each categorical feature gets its own embedding table of size $(N_\text{categories} + 1) \times E$, where the extra row at index 0 is a padding embedding (via `padding_idx=0`). Input indices are shifted by +1 so that original index 0 maps to embedding row 1, and invalid/negative values are clamped to 0 (the padding row).

- Flat: input $(B, F_\text{cat})$, output $(B, F_\text{cat}, E)$.
- Jagged:  input $(B, P, F_\text{cat})$, output $(B, P, F_\text{cat}, E)$.

### Embedding Configuration Options

These options go under `architecture_config.embeddings` (for jagged models) or `architecture_config.flat_embeddings` (for flat features in hybrid models):

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `numer_feature_wise_linear` | `bool` | `false` | Use per-feature `nn.Linear` instead of broadcast multiply for numerical features. |
| `ple` | `dict | null` | `null` | PLE configuration dictionary. `null` disables PLE. See PLE options above. |

### Disabling Embeddings

For flat models only, embeddings can be disabled entirely by setting `disable_embeddings: true` at the `architecture_config` level (not inside `embeddings`). Raw features are concatenated and passed directly to the model.

### Conv1d Embedding (Jagged Shortcut)

Setting `conv1d_embedding: true` under `embeddings` bypasses the entire per-feature embed-then-reduce pipeline. Instead, the raw feature vector $(B, P_k, F_k)$ is normalized and projected directly to $(B, P_k, E)$ via a pointwise `Conv1d(F_k, E, kernel_size=1)` followed by GELU activation. This is a lightweight alternative when per-feature embeddings are not needed.

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `conv1d_embedding` | `bool` | `false` | Enable Conv1d shortcut (jagged only). Disables per-feature embeddings and PLE. |
| `conv1d_norm_type` | `str` | `rmsnorm` | Normalization before Conv1d. Options: `batchnorm`, `layernorm`, `rmsnorm`, `setnorm`. |

## Reducers

After embedding, each feature has been mapped to a vector of dimension $E$, giving a tensor of shape $(B, F, E)$ for flat or $(B, P, F, E)$ for jagged inputs. The **reducer** collapses the feature dimension $F$ into a single vector per token, producing $(B, E)$ or $(B, P, E)$ respectively. This is necessary because downstream model layers (attention blocks, MLPs) expect a single vector per input position, not a matrix of per-feature vectors.

### Flat Reducers

Configured via `architecture_config.embeddings.reduction` (or `architecture_config.flat_embeddings.reduction` for flat features in hybrid models).

| Reduction | Description | Output shape |
|-----------|-------------|-------------|
| `mean` | Average over the feature dimension. | $(B, E)$ |
| `reshape` | Reshape $(B, F, E) \to (B, F \cdot E)$, then linear projection to $E$. | $(B, E)$ |
| `conv1d` | 1D convolution with 1 output channel over the embedding dimension, producing one scalar per feature. | $(B, F)$ |
| `attn` | Learned attention pooling: a small MLP scores each feature, softmax produces weights, weighted sum over features. Uses pre-norm (RMSNorm) and optional dropout. | $(B, E)$ |
| `res_attn` | Same as `attn` but adds a residual connection from the mean of the pre-norm input. The residual scale is a learnable parameter. | $(B, E)$ |
| `linear` | Bypasses per-feature embeddings entirely. Raw features are concatenated and projected through a single `nn.Linear(F, E)`, then `post_embeddings` is applied if configured. A lightweight alternative when per-feature embeddings are not needed. | $(B, E)$ |
| `none` / `null` | No reduction. Output retains shape $(B, F, E)$. Use this when the downstream model expects per-feature vectors (e.g. `FlatDeepSets`). | $(B, F, E)$ |

!!! Info "Attention Pooling Details"
    The attention pooling reducer (`attn` / `res_attn`) uses the following architecture:

    1. Normalize input with RMSNorm (or LayerNorm)
    2. Score each feature: `Linear(E, H) -> GELU -> Linear(H, 1)` where $H = E$ by default
    3. Softmax over the feature dimension to get attention weights
    4. Weighted sum: $\text{output} = \sum_f w_f \cdot x_f$

    The `res_attn` variant adds: $\text{output} = \text{output} + \alpha \cdot \text{mean}(x_\text{pre-norm})$ where $\alpha$ is a learnable scalar initialized to 1.0.

### Jagged Reducers

Configured via `architecture_config.embeddings.reduction`. Operates per object, reducing $(B, P, F, E) \to (B, P, E)$.

| Reduction | Description | Output shape |
|-----------|-------------|-------------|
| `mean` | Masked mean over the feature dimension. Padded objects are excluded. | $(B, P, E)$ |
| `reshape` | Reshape $(B, P, F, E) \to (B, P, F \cdot E)$, then linear projection to $E$. Wrapped in `MaskedSequential` to zero out padded positions. | $(B, P, E)$ |
| `conv1d` | Uses `Conv1dJaggedEmbedding`: normalize features, then pointwise `Conv1d(F, E, kernel_size=1)` with GELU. Activated by setting `conv1d_embedding: true`, which bypasses per-feature embeddings entirely (the jagged equivalent of flat `linear`). Supports multiple normalization types via `conv1d_norm_type`. | $(B, P, E)$ |
| `conv2d` | 2D convolution with 1 output channel, reducing the feature dimension via `Conv2d(F, 1, kernel_size=1)`. Wrapped in `MaskedSequential`. | $(B, P, E)$ |
| `attn` | Learned attention pooling over features, same architecture as flat but operating on the $(B, P, F, E)$ tensor. Masking-aware: padded objects get $-\infty$ scores. | $(B, P, E)$ |
| `res_attn` | Attention pooling with mean-residual connection and learnable scale, same as flat variant. | $(B, P, E)$ |

After reduction, all object types are concatenated along the particle dimension: $K \times (B, P_k, E) \to (B, \sum_k P_k, E)$ to form the final sequence fed into the model.

## Mixers

Mixers are an optional stage inserted **between embedding and reduction** for jagged models only. They allow features within each object to interact before the reduction bottleneck collapses the feature dimension. Without a mixer, each feature is embedded independently and the reducer is the only place where cross-feature information can flow.

Configured via `architecture_config.embeddings.mixer` (or the top-level `architecture_config.mixer` depending on model). Two modes are available:

### MLP-Mixer

An MLP-Mixer block operating on the $(B, P, F, E)$ tensor with alternating token-mixing and channel-mixing sub-layers:

1. **Token-mixing**: Transpose to $(B, P, E, F)$, apply MLP over $F$, transpose back. This mixes information across features.
2. **Channel-mixing**: Apply MLP over $E$. This refines the embedding dimension.

Both sub-layers use pre-norm residual connections. Padded objects are zeroed out after each layer.

```yaml
mixer:
  mode: mlp          # select MLP-Mixer
  num_layers: 1      # number of mixer layers
  feature_expansion: 2.0   # hidden dim = F * feature_expansion
  channel_expansion: 2.0   # hidden dim = E * channel_expansion
  norm_type: RMSNorm       # RMSNorm or LayerNorm
  dropout: 0.1
```

### Intra-Object Transformer

A standard transformer operating on the $F$ feature embeddings within each object as a sequence. Uses the project's `Attention` and feed-forward blocks for consistency with the main transformer stack.

Each layer applies:

1. **Self-attention** over $F$ features (with pre-norm)
2. **Feed-forward network** over $E$ (with pre-norm residual)

The batch and object dimensions are merged before attention: $(B, P, F, E) \to (B \cdot P, F, E)$, so attention is computed independently per particle.

```yaml
mixer:
  mode: attn          # select intra-object transformer
  num_layers: 1       # number of transformer layers
  num_heads: 4        # attention heads (embedding_dim must be divisible by num_heads)
  channel_expansion: 2.0   # FFN hidden dim = E * channel_expansion
  norm_type: RMSNorm
  dropout: 0.1
  ff_block_variant: SwiGLU  # feed-forward block type
```

### Mixer Configuration Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `mode` | `str` | `mlp` | Mixer mode: `mlp` for MLP-Mixer, `attn` for intra-object transformer. |
| `num_layers` | `int` | `1` | Number of mixer layers. |
| `num_heads` | `int` | `4` | Number of attention heads (`attn` mode only). `embedding_dim` must be divisible by `num_heads`. |
| `feature_expansion` | `float` | `2.0` | Hidden dimension expansion for token-mixing MLP (`mlp` mode only). |
| `channel_expansion` | `float` | `2.0` | Hidden dimension expansion for channel-mixing MLP / FFN. |
| `norm_type` | `str` | `RMSNorm` | Normalization: `RMSNorm` or `LayerNorm`. |
| `dropout` | `float` | `0.1` | Dropout probability. |
| `ff_block_variant` | `str` | `SwiGLU` | Feed-forward block type (`attn` mode only). |

## Post-Embedding Layers

Optional layers applied after reduction (or after embedding if reduction is `none`). Configured under `architecture_config.post_embeddings`:

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `act` | `str | null` | `null` | Activation function (e.g. `GELU`, `ReLU`). |
| `norm_type` | `str | null` | `null` | Normalization after post-embedding layers. Options: `RMSNorm`, `LayerNorm`, or `null` (disabled). |
| `dropout` | `float` | `0.0` | Dropout rate. |

!!! Note "How `embedding_dim` is Determined"
    The `embedding_dim` controls the output size of the preprocessor and the input size of the model's first hidden layer. It is set at the `architecture_config` level and flows through the preprocessor config to the model:

    - `MLP`, `ResNet`, `EnsembleNet`: Uses `embeddings.embedding_dim` if set, otherwise falls back to `n_hidden` from the architecture config. The model reads `preprocessor_config.embedding_dim` to size its hidden layers.
    - `FlatDeepSets`, `JaggedDeepsets`: Uses `embedding_dim` from the architecture config, falling back to `n_hidden`.
    - `EventTransformer`, `SetTransformer`, `ParticleTransformer`, `CANDY`: Uses `embedding_dim` from the architecture config, which is shared with the attention encoder configuration.

    In all cases, `embedding_dim` is set once in `utils.py` when building the preprocessor config and the models read it directly from the config.

## YAML Configuration Example

```yaml
architecture_config:
  model: ParticleTransformer

  embedding_dim: &embedding_dim 64

  # Jagged embeddings (jets, electrons, muons, ...)
  embeddings:
    reduction: res_attn
    # numer_feature_wise_linear: false
    # conv1d_embedding: false

    ple:
      learn_bins: false
      uniform_bins: false
      act: GELU
      dropout: 0.1
      norm_type: RMSNorm

  # Optional: intra-object mixer before reduction
  mixer:
    mode: mlp
    num_layers: 1
    feature_expansion: 2.0
    channel_expansion: 2.0
    norm_type: RMSNorm
    dropout: 0.1

  # Flat embeddings (event-level features)
  flat_embeddings:
    reduction: res_attn

  flat_embeddings_fuse:
    mode: gate

  # Post-embedding layers (applied after reduction)
  post_embeddings:
    act: GELU
    norm_type: null
    dropout: 0.1

  # disable_embeddings: false  # flat models only
```
