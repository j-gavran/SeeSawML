
# Transformers

## Feature Tokenizer Transformer

Implementation of [https://arxiv.org/abs/2106.11959](https://arxiv.org/abs/2106.11959) for tabular datasets. The model is used for flat input features only. Each feature is first embedded using the embedding module and then passed through a series of transformer encoder layers. The output of the transformer is then pooled or a cls token is used and passed through a final MLP for classification.

<figure markdown="span">
  [![Embedding NN](../images/ftt.png){ width="900" }](https://towardsdatascience.com/improving-tabtransformer-part-1-linear-numerical-embeddings-dbc3be3b5bb5/)
  <figcaption>Feature tokenizer transformer architecture.</figcaption>
</figure>

- `model: EventTransformer`: Specifies the model architecture.
- `embedding_dim: int`: Dimension of the embedding, by default `32`.
- `transformer_depth: int`: Number of transformer encoder layers, by default `6`.
- `heads: int`: Number of attention heads, by default `8`.
- `dim_head: int`: Dimension of each attention head, by default `16`.
- `attn_dropout: float`: Dropout rate for attention weights, by default `0.1`.
- `norm_type: str`: Type of normalization used in attention pre-norm and feed-forward pre-norm layers. Allowed values are `"LayerNorm"` and `"RMSNorm"`, by default `"RMSNorm"`.
- `qk_norm_type: str | null`: Type of per-head normalization applied to queries and keys before computing attention scores. Allowed values are `"LayerNorm"` and `"RMSNorm"`. Set to `null` to disable, by default `"RMSNorm"`.
- `talking_heads: bool`: Enables talking-head projections across attention heads (pre/post softmax), by default `false`.
- `drop_path_rates: list[float] | null`: Per-layer stochastic depth rates for attention/FF residual branches. Length must match transformer depth. By default `null` (all zeros).
- `remove_first_attn_residual: bool`: Whether to remove the residual connection from the first attention layer, by default `false`.
- `remove_first_attn_layernorm: bool`: Whether to remove the layer normalization from the first attention layer, by default `false`.
- `ff_hidden_mult: int`: Multiplier for the hidden dimension of the feedforward layers, by default `4`.
- `ff_dropout: float`: Dropout rate for feedforward layers, by default `0.1`.
- `use_cls_token: bool`: Whether to use a cls token for classification, by default `true`. If `false`, mean pooling is used.

!!! Info "Pre-norm Transformer"

    All the implemented models use pre-norm transformer architecture where layer normalization is applied before the attention and feedforward layers. This has been shown to improve training stability and performance compared to post-norm transformers originally proposed in the "Attention is All You Need" paper.

## Set Transformer

Implementation of Set Transformer model from [https://arxiv.org/abs/1810.00825](https://arxiv.org/abs/1810.00825). The model is used for jagged input features. Each object (e.g. jet, electron, etc.) is first embedded using the jagged embedding module described above and then passed through a series of Set Transformer encoder layers. The output of the transformer is then pooled and passed through a final MLP for classification. The model is permutation invariant to the order of the input objects.

Set transformer aggregates features by applying multihead attention (MHA) on a learnable set of $k$ seed vectors $S \in \mathbb{R}^{k \times d}$. Pooling by Multihead Attention (PMA) with $k$ seed vectors is defined as
$\mathrm{MHA}(S, Z, Z)$, where $Z \in \mathbb{R}^{n \times d}$ is the encoder output. If $k=1$, the output is pooled to a single vector, otherwise the output is of shape $k \times d$.

Set transformer is build with an encoder and a decoder. The encoder, $X \rightarrow Z \in \mathbb{R}^{n \times d}$, consists of multiple attention blocks. After the encoder transforms data $X$ into features $Z$ and PMA performs pooling into representation $P\in \mathbb{R}^{k \times d}$, the decoder aggregates them into a single or a set of vectors which is fed into a feed-forward network to get final output.

The final model can be summarized as (omitting batch dimension):
$$
\mathrm{Encoder}:\quad \mathrm{MHA}(X, X, X) \rightarrow Z \in \mathbb{R}^{n \times d}
$$
$$
\mathrm{Pooling}:\quad \mathrm{PMA}(S, Z, Z) \rightarrow P \in \mathbb{R}^{k \times d}
$$
$$
\mathrm{Decoder}:\quad \mathrm{MHA}(P, P, P) \rightarrow Y \in \mathbb{R}^{k \times d} \text{ if } k>1 \text{ else } Y = P
$$
$$
\mathrm{Reshaping}:\quad Y \rightarrow Y^\prime \in \mathbb{R}^{1\times k \cdot d} (\text{ or pooled } \mathbb{R}^{1\times d}) \text{ if } k>1 \text{ else } Y^\prime = Y
$$
$$
\mathrm{Prediction}:\quad \mathrm{FFN}(Y^\prime) \rightarrow \mathrm{output} \in \mathbb{R}^{1 \times o}
$$

### Configuration Options

- `model: SetTransformer`: Specifies the model architecture.
- `embedding_dim: int`: Dimension of the embedding, by default `64`.
- `heads: int`: Number of attention heads, by default `8`.
- `dim_head: int`: Dimension of each attention head, by default `16`.
- `attn_dropout: float`: Dropout rate for attention weights, by default `0.0`.
- `use_setnorm: bool`: Whether to use [SetNorm](https://arxiv.org/abs/2206.11925) (permutation-equivariant normalization over the full set of objects), by default `true`. If `false`, standard `LayerNorm` is used instead.
- `ff_hidden_mult: int`: Multiplier for the hidden dimension of the feedforward layers, by default `4`.
- `ff_dropout: float`: Dropout rate for feedforward layers, by default `0.0`.
- `seed_strategy: str`: Strategy for selecting number of seed vectors (`pooling`, `particles` or `objects`), by default `pooling`.
- `set_predictor: dict[str | Any]`: Configuration for the final set predictor MLP.
    - `depth: int`: Number of hidden layers.
    - `act`: str`: Activation function to use.
    - `mean_pooling: bool`: Whether to use mean pooling before the MLP, by default `false`. If `false` reshapes the output before feeding to MLP.
- `encoder_depth: int`: Number of encoder layers, by default `2`.
- `decoder_depth: int`: Number of decoder layers, if number of seed vectors is greater than 1, by default `2`.
- `add_particle_types: bool`: Whether to add particle type embeddings to jagged features, by default `false`.
- `first_attn_no_residual: bool`: Whether to remove the residual connection from the first attention layer, by default `false`.

!!! Note "Seed vectors"
    The number of seed vectors $k$ in the implementation depends on the `seed_strategy`:

    - `pooling`: $k=1$ for single output.
    - `particles`: $k$ is set to the maximum number of particles across all objects.
    - `objects`: $k$ is set to the number of objects (e.g., jets, electrons, etc.).

    If $k>1$ a decoder layer is constructed after the encoder using `encoder_depth` that has the same structure as the encoder.

## Particle Transformer

Implementation of particle transformer as described in [https://arxiv.org/abs/2202.03772](https://arxiv.org/abs/2202.03772). The model uses pairwise interactions between particles to capture complex relationships in the data through a modified attention mechanism that incorporates physics-motivated features. The model can also be viewed as a graph neural network on a fully-connected graph, in which each node corresponds to a particle, and the interactions are the edge features.

<figure markdown="span">
  [![ParT Architecture](../images/part.png){ width="800" }](https://arxiv.org/abs/2202.03772)
  <figcaption>Overview of the Particle Transformer model.</figcaption>
</figure>

The Particle Transformer consists of two main stages:

1. **Particle Attention Blocks**: Process all particles (jets and leptons) together using self-attention enhanced with pairwise interaction features. These blocks learn to model relationships between all particles in the event.

2. **Class Attention Blocks**: A learnable CLS token attends to the encoded particle representations to aggregate information for the final classification. This is similar to the CLS token in BERT-like architectures.

### Pairwise Interaction Features

For each pair of particles $i$ and $j$ with 4-momenta $p_i$ and $p_j$, SeeSawML computes a compact set of physics-motivated observables and embeds them into the attention bias. Following the original [Particle Transformer paper](https://arxiv.org/abs/2202.03772), these features let attention see more than just learned token embeddings. In the implementation, angular distances are built from rapidity $y$ derived from $(E, p_z)$ rather than directly from pseudorapidity $\eta$.

- **$\Delta R$**: Angular separation in the $(y, \phi)$ plane:
$$
\Delta R = \sqrt{(y_i - y_j)^2 + (\phi_i - \phi_j)^2}
$$

- **$k_T$**: Relative transverse momentum, commonly used in sequential jet clustering:
$$
k_T = \min(p_{\mathrm{T},i}, p_{\mathrm{T},j}) \cdot \Delta R
$$

- **$z$**: Momentum-sharing fraction:
$$
z = \frac{\min(p_{\mathrm{T},i}, p_{\mathrm{T},j})}{p_{\mathrm{T},i} + p_{\mathrm{T},j}}
$$

- **$m^2$**: Squared invariant mass of the pair:
$$
m^2 = (E_i + E_j)^2 - ||\vec{p}_i + \vec{p}_j||^2
$$

- **$m_T^2$**: Squared transverse mass, which isolates azimuthal recoil in the transverse plane:
$$
m_T^2 = 2 p_{\mathrm{T},i} p_{\mathrm{T},j} (1 - \cos \Delta \phi_{ij})
$$

- **Fox-Wolfram kernels**: Energy-weighted Legendre kernels for $l=1,\ldots,4$:
$$
\mathrm{FW}_l(i, j) = |\vec{p}_i| |\vec{p}_j| P_l(\cos \theta_{ij})
$$

The first five observables summarize local two-body kinematics: opening angle, soft-vs-hard scale, momentum sharing, invariant mass, and transverse recoil. The Fox-Wolfram kernels add low-order event-shape structure, helping the model distinguish pencil-like, back-to-back, and more isotropic momentum flow. This is the main motivation for including them: they provide a compact basis for global topology without hard-coding a single event-shape scalar.

Before the embedding network, positive-definite observables are transformed with `log1p` for numerical stability and dynamic-range compression. The signed Fox-Wolfram kernels use a signed logarithm, $\operatorname{sign}(x)\log(1 + |x|)$, so the odd/even Legendre structure remains visible to the network.

These features are computed for all particle pairs and then passed through a small embedding network to produce pairwise bias terms that are added to the attention scores:

$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + B_{\mathrm{pair}}\right)V$$

where $B_{\mathrm{pair}} \in \mathbb{R}^{N \times N \times H}$ contains the learned pairwise biases for each attention head $H$.

References and motivation:

- [Huilin Qu, Congqiao Li, Sitian Qian, "Particle Transformer for Jet Tagging"](https://arxiv.org/abs/2202.03772), which motivates injecting pairwise physics observables directly into the attention bias.
- [G. C. Fox and S. Wolfram, "Observables for the Analysis of Event Shapes in $e^+e^-$ Annihilation and Other Processes"](https://doi.org/10.1103/PhysRevLett.41.1581), the original Fox-Wolfram event-shape construction.

### Configuration Options

- `model: ParticleTransformer`: Specifies the model architecture.
- `embedding_dim: int`: Dimension of the embedding, by default `64`.
- `heads: int`: Number of attention heads, by default `8`.
- `dim_head: int`: Dimension of each attention head, by default `16`.
- `attn_dropout: float`: Dropout rate for attention weights, by default `0.0`.
- `norm_type: str`: Type of normalization used in attention pre-norm and feed-forward pre-norm layers. Allowed values are `"LayerNorm"` and `"RMSNorm"`, by default `"RMSNorm"`.
- `qk_norm_type: str | null`: Type of per-head normalization applied to queries and keys before computing attention scores. Allowed values are `"LayerNorm"` and `"RMSNorm"`. Set to `null` to disable, by default `"RMSNorm"`.
- `talking_heads: bool`: Enables talking-head projections for particle self-attention blocks, by default `false`.
- `drop_path_rates: list[float] | null`: Per-layer stochastic depth rates for particle attention blocks. Length must match `particle_blocks`. By default `null` (all zeros).
- `talking_heads` is applied only in stage-1 particle self-attention blocks (not class-attention blocks).
- `drop_path_rates` is also applied only to stage-1 particle blocks; class-attention blocks use `0.0`.
- `ff_dropout: float`: Dropout rate for feedforward layers, by default `0.0`.
- `ff_hidden_mult: int`: Multiplier for the hidden dimension of the feedforward layers, by default `4`.
- `particle_blocks: int`: Number of particle transformer blocks (stage 1), by default `3`.
- `class_blocks: int`: Number of classification (cls) transformer blocks (stage 2), by default `2`.
- `add_particle_types: bool`: Whether to add particle type embeddings to jagged features, by default `false`.
- `first_attn_no_residual: bool`: Whether to remove the residual connection from the first attention layer, by default `false`.
- `particle_attention: dict[str, Any]`: Configuration for particle attention layers.
    - `embedding_layers: int | list[int]`: Number of hidden layers in the pairwise embedding network. If a list is provided, it specifies the number of units per layer. By default `2`.
    - `embedding_dim: int | None`: Number of hidden units per layer if `embedding_layers` is specified as an integer. If `null`, must provide a list. By default `48`.
    - `objects: list[str] | None`: List of object names to compute pairwise interactions for. If `null`, uses all objects. By default `null`. Possible object names are those defined in the dataset configuration (e.g., `jets`, `electrons`, `muons`).
    - `quantities: list[str] | None`: List of pairwise quantities to compute. If `null`, uses all available quantities (`delta_r`, `kt`, `z`, `m2`, `m_t`, `fw_l1`, `fw_l2`, `fw_l3`, `fw_l4`). By default `null`.

!!! Note "Computational Considerations"
    Pairwise feature computation scales as $O(N^2)$ where $N$ is the total number of particles per event. For events with many objects (e.g., 20+ jets), this can be memory-intensive.

    During ONNX export, pairwise modules automatically switch from the faster triangular implementation to an ONNX-compatible full $N \times N$ broadcast path. This avoids `tril_indices` in the exported graph while preserving the same pairwise tensors.

!!! Note
    For pairwise features if numerical feature scaling is enabled the dataloader will provide the forward method an additional unscaled tensor of the original numerical jagged features. The model will then compute pairwise features using the unscaled features and pass them through the embedding network. This is to prevent issues with scaling of pairwise features.

    To disable this feature, use PLE encoding for numerical features instead of scaling, and set numerical scaler to `null` in the configuration. This way the original numerical features will be passed to the model without scaling and can be used for pairwise feature computation since PLE is part of the jagged preprocessor.

## Low-Rank Bias Particle Transformer

A variant of the [Particle Transformer](#particle-transformer) that replaces the explicit $O(N^2)$ pairwise feature computation with a learned low-rank factorization fused directly into the flash attention kernel. This makes it compatible with variable-length (varlen) inputs while still capturing content-dependent pairwise interactions between particles.

### Low-Rank Pairwise Bias

In standard attention, the score between particles $i$ and $j$ is purely content-to-content: $q_i \cdot k_j$. The low-rank bias augments this with an additional pairwise term:

$$A_{ij}^{(h)} = \frac{q_i^{(h)} \cdot k_j^{(h)} + U_{ij}^{(h)}}{\sqrt{d + R}}$$

where the pairwise bias $U_{ij}^{(h)}$ is factorized as:

$$U_{ij}^{(h)} = \sum_{l=1}^{R} p_{i,l}^{(h)} \cdot r_{j,l}^{(h)} = p_i^{(h)} \cdot r_j^{(h)}$$

Two MLPs, $P$ and $R$, map each particle's raw numerical features to $R$-dimensional factors per head:

$$p_i^{(h)} = \mathrm{MLP}_P^{(t_i)}(x_i^{\mathrm{raw}}) \in \mathbb{R}^R, \qquad r_j^{(h)} = \mathrm{MLP}_R^{(t_j)}(x_j^{\mathrm{raw}}) \in \mathbb{R}^R$$

This is a rank-$R$ approximation of a full $N \times N$ interaction matrix, computed in $O(NR)$ instead of $O(N^2)$.

### Concatenation Trick

Instead of materializing the bias matrix, the factors are concatenated onto $Q$ and $K$:

$$\tilde{q}_i = [q_i \,\|\, p_i] \in \mathbb{R}^{d+R}, \qquad \tilde{k}_j = [k_j \,\|\, r_j] \in \mathbb{R}^{d+R}$$

The standard dot product then computes content attention plus pairwise bias in a single operation:

$$\tilde{q}_i \cdot \tilde{k}_j = q_i \cdot k_j + p_i \cdot r_j$$

This is fully compatible with flash attention. The value tensor $V$ is zero-padded to match the enlarged head dimension $d + R$ and the output is sliced back to $d$ after attention.

### Per-Type Factorization

Different object types (jets, electrons, muons, ...) have different raw feature spaces $x^{(t)} \in \mathbb{R}^{d_t}$. Each type gets its own MLP pair mapping to the same $R$-dimensional output space. Cross-type interactions are naturally supported since the dot product $p_i^{(t_i)} \cdot r_j^{(t_j)}$ is well-defined for any pair of types.

The bias factors are computed once from raw features and reused across all particle attention layers.

### Bias Gate

Each low-rank particle attention block has an optional learnable gate parameter `self.bias_gate` with shape `[1, H, R]`, where $H$ is the number of heads and $R$ is the low-rank dimension.

In the block forward pass, only the $p$ factors are gated before attention:

$$
p^{\mathrm{scaled}}_{i,l,h} = g_{h,l} \cdot p_{i,l,h}, \qquad r_{j,l,h}\ \text{unchanged}
$$

so the pairwise term becomes:

$$
\sum_{l=1}^{R} p^{\mathrm{scaled}}_{i,l,h} r_{j,l,h}
= \sum_{l=1}^{R} g_{h,l}\, p_{i,l,h} r_{j,l,h}
$$

This gives the model a per-head, per-rank control of how strongly the low-rank bias contributes relative to the content term $q_i \cdot k_j$. The gate is initialized by `bias_gate_init` (default `0.1`), so bias contribution starts small and can be increased or suppressed during training.

### Configuration Options

The Low-Rank Bias Particle Transformer shares all configuration options with the [Particle Transformer](#particle-transformer) (except `particle_attention`, which is replaced by the low-rank bias mechanism) and adds the following:

- `model: LowRankBiasParticleTransformer`: Specifies the model architecture.
- `embedding_dim: int`: Dimension of the embedding, by default `64`.
- `heads: int`: Number of attention heads, by default `8`.
- `dim_head: int`: Dimension of each attention head, by default `16`.
- `attn_dropout: float`: Dropout rate for attention weights, by default `0.0`.
- `norm_type: str`: Type of normalization used in attention pre-norm and feed-forward pre-norm layers. Allowed values are `"LayerNorm"` and `"RMSNorm"`, by default `"RMSNorm"`.
- `qk_norm_type: str | null`: Type of per-head normalization applied to queries and keys before computing attention scores. Allowed values are `"LayerNorm"` and `"RMSNorm"`. Set to `null` to disable, by default `"RMSNorm"`.
- `drop_path_rates: list[float] | null`: Per-layer stochastic depth rates for particle attention blocks. Length must match `particle_blocks`. By default `null` (all zeros).
- `ff_dropout: float`: Dropout rate for feedforward layers, by default `0.0`.
- `ff_hidden_mult: int`: Multiplier for the hidden dimension of the feedforward layers, by default `4`.
- `particle_blocks: int`: Number of particle transformer blocks (stage 1), by default `3`.
- `class_blocks: int`: Number of classification (cls) transformer blocks (stage 2), by default `2`.
- `first_attn_no_residual: bool`: Whether to remove the residual connection from the first attention layer, by default `false`.
- `first_attn_no_layernorm: bool`: Whether to remove the layer normalization from the first attention layer, by default `false`.
- `logits_norm_type: str`: Normalization type for the final logits MLP. Allowed values are `"LayerNorm"` and `"RMSNorm"`, by default `"RMSNorm"`.
- `rank: int`: Number of low-rank factors $R$ for the pairwise bias, by default `4`. Must satisfy `dim_head + rank` being a multiple of 8 (flash attention constraint).
- `low_rank_bias_norm_type: str`: Normalization type used inside the low-rank bias MLPs. Allowed values are `"RMSNorm"` and `"LayerNorm"`, by default `"RMSNorm"`.
- `bias_gate_init`: float: Initial bias for the gate controlling the low-rank bias contribution, by default `0.1`. This controls the starting influence of the low-rank bias on attention scores.

!!! Warning "Flash Attention Constraint"
    The effective head dimension `dim_head + rank` must be a multiple of 8 for flash attention compatibility. For example, `dim_head: 12` with `rank: 4` gives `16`, which is valid. The model raises a clear error at initialization if this constraint is violated, with suggestions for valid `rank` values.

!!! Note "Varlen Only"
    This model only supports variable-length (varlen) inputs. Padded batched inputs are not supported. The pairwise feature computation from the base Particle Transformer (`particle_attention` config) is not available — the low-rank bias replaces it entirely.

## MET Injection

MET (Missing Transverse Energy) injection integrates event-level MET information into the [Particle Transformer](transformers.md#particle-transformer) at the per-particle level. This allows the model to learn relationships between each reconstructed particle and the missing transverse energy vector, which is particularly useful in analyses involving neutrinos or other invisible particles.

MET enters the model through three pathways:

1. **Per-particle MET features**: For each particle, physics-motivated quantities are computed from the angular and momentum relationship between that particle and the MET vector.
2. **Embedding and injection**: The MET features are embedded through a small network and injected into the particle embeddings before the attention blocks.
3. **Pairwise attention bias** (optional): An additional attention bias term derived from the MET embeddings, capturing how pairs of particles relate to MET jointly.

### MET-Particle Features

For each particle $i$ with transverse momentum $p_T^i$ and azimuthal angle $\phi^i$, and MET with $(p_T^\mathrm{miss}, \phi^\mathrm{miss})$, the following quantities can be computed:

- **$\cos(\Delta\phi)$**: Cosine of the azimuthal opening angle between the particle and MET, $\cos(\phi^i - \phi^\mathrm{miss})$. Bounded in $[-1, 1]$.
- **$\sin(\Delta\phi)$**: Sine of the azimuthal opening angle. Preserves the sign of the angular separation.
- **$\ln m_T$**: Logarithm of the transverse mass between the particle and MET:

$$\ln m_T^{(i)} = \tfrac{1}{2}\,\ln\!\bigl(2\,p_T^i\,p_T^\mathrm{miss}\,(1 - \cos\Delta\phi_i)\bigr)$$

These features are computed without learnable parameters (`@torch.no_grad`); gradients begin at the downstream embedding network.

### Injection Modes

The embedded MET features are injected into the particle embeddings $x_i$ before the particle attention blocks. Two modes are available:

- **Add mode** (`add`): Direct addition $\tilde{x}_i = x_i + v_i$ where $v_i$ is the MET embedding. No additional learnable parameters.
- **Gate mode** (`gate`, recommended): A learned per-particle, per-dimension gate controls how much MET information is added:

$$\tilde{x}_i = x_i + \sigma\!\bigl(\mathrm{MLP}([x_i;\, v_i])\bigr) \odot v_i$$

The gate $\sigma(\cdot) \in (0, 1)^D$ allows the model to selectively incorporate MET information depending on the particle context. The initial gate value is controlled by `gate_init_bias` (default 0.0 gives an initial gate of 0.5).

!!! Info "Padded Particles"
    Padded (non-existent) particles automatically receive zero MET embeddings, making injection a no-op for those positions in both modes.

### MET Pairwise Attention Bias

When enabled, an additional attention bias is computed for each pair of particles $(i, j)$ based on their MET embeddings $v_i$ and $v_j$. In symmetric mode (default), the pair features are:

$$f_{ij} = \bigl[v_i + v_j \;\big\|\; |v_i - v_j|\bigr]$$

These are passed through a small embedding network (same architecture as the particle-particle pairwise embedder) to produce per-head bias terms that are added to the standard pairwise attention bias.

!!! Note "Combined Attention Bias"
    When MET pairwise bias is enabled, the total attention bias is the sum of the particle-particle pairwise bias and the MET pairwise bias. Both are computed once and reused across all particle attention layers.

### Configuration Options

MET injection is configured under the `particle_attention.met` field in the Particle Transformer model configuration:

- `enabled: bool`: Whether to enable MET injection, by default `false`.
- `quantities: list[str]`: List of MET-particle features to compute. Options are `cos_dphi`, `sin_dphi`, `ln_m_t`. By default all three.
- `injection_mode: str`: Mode of injection into particle embeddings. Options are `gate` or `add`, by default `gate`.
- `gate_init_bias: float`: Initial bias for the gate MLP's final layer, controlling starting gate value, by default `0.0`.
- `embedding_dim: int`: Hidden dimension of the MET feature embedding network, by default `64`.
- `pairwise_bias: bool`: Whether to enable MET pairwise attention bias, by default `false`.
- `pairwise_dim: int`: Hidden dimension of the MET pairwise embedding network, by default `32`.
- `pairwise_symmetric: bool`: Whether to use symmetric pair features for the MET pairwise bias, by default `true`.

!!! Warning "Input Requirements"
    MET injection requires that the event-level input tensor (`X_events`) contains columns named `met` (MET magnitude) and `metphi` (MET azimuthal angle). These are detected automatically from the dataset column configuration. If either column is missing, MET injection is silently disabled.

## Normalization

### Layer Normalization (`norm_type`)

The `norm_type` parameter controls the normalization applied in attention pre-norm and feed-forward pre-norm layers. It is available in the [Feature Tokenizer Transformer](#feature-tokenizer-transformer) and [Particle Transformer](#particle-transformer) models. Allowed values are:

- `"RMSNorm"` (default): Root Mean Square normalization — normalizes by the RMS of activations without centering. Slightly cheaper than LayerNorm and empirically equivalent or better in transformer training.
- `"LayerNorm"`: Standard layer normalization with learned affine parameters.
- `"SetNorm"`: Permutation-equivariant normalization that computes statistics across the full set of objects per sample ([Set Norm](https://arxiv.org/abs/2206.11925)). Only allowed in models that support masked normalization (e.g. the [Set Transformer](#set-transformer) uses this via `use_setnorm`).

### QK Normalization (`qk_norm_type`)

The `qk_norm_type` parameter controls per-head normalization of queries and keys before computing attention scores. This technique, known as [QK-Norm](https://arxiv.org/abs/2302.05442), prevents attention logit growth that can destabilize training at scale. It is available in the [Feature Tokenizer Transformer](#feature-tokenizer-transformer) and [Particle Transformer](#particle-transformer) models. Allowed values are:

- `"RMSNorm"` (default): RMS normalization applied independently per head to Q and K.
- `"LayerNorm"`: Standard layer normalization per head.
- `null`: Disable QK normalization entirely.

QK normalization is applied inside the `Attend` module after the Q/K projections and before the dot-product, so it is orthogonal to the pre-norm `norm_type` choice.

## Scaled Dot-Product Attention

SDP (scaled dot product) attention backends can be used to optimize memory usage and speed of attention computation. Depending on the hardware and input sizes, different backends may provide better performance. It is recommended to experiment with different combinations to find the optimal configuration for a given use case.

Available options are:

- `MATH` is the PyTorch C++ attention implementation.
- `FLASH_ATTENTION` is the attention implementation from the flash attention paper.
- `EFFICIENT_ATTENTION` is the implementation from the facebook xformers library.
- `CUDNN_ATTENTION` is the implementation from the Nvidia CuDNN library.

SDP can be configured in any transformer model configurations under the `architecture_config.sdp_backend` field. For example:

- `sdp_backend: dict[str, bool] | None`: Specifies the backend for scaled dot-product attention, by default `null`.
    - `enable_math: bool`: Whether to enable math kernel, by default `false`.
    - `enable_flash: bool`: Whether to enable flash attention, by default `false`.
    - `enable_mem_efficient: bool`: Whether to enable memory efficient attention, by default `false`.
    - `enable_cudnn: bool`: Whether to enable cuDNN attention, by default `false`.

See [PyTorch documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) for more details.

!!! Note "Talking Heads and SDPA"
    `talking_heads: true` is not compatible with `sdp_backend` kernels. Talking heads requires the manual attention path.

## CANDY: Rank-3 (Triplet) Attention

**CANDY** (Cross-order Attention for N-body DYnamics) extends the [Particle Transformer](#particle-transformer) with **rank-3 attention** — a mechanism that scores all distinct ordered triplets of particles $(i, j, k)$ in addition to the standard pairwise (rank-2) attention.

### Motivation

Standard transformer attention computes pairwise scores $A_{ij}$, which captures 2-body interactions (e.g. $H \to b\bar{b}$). Many HEP processes involve 3-body vertices:

- **Top quark decay:** $t \to Wb \to q\bar{q}'b$ produces 3 particles whose invariant mass peaks at $m_t$.
- **Dalitz structure:** The phase-space distribution of 3-body decays encodes spin and CP information.
- **Combinatorial assignment:** Deciding which jets belong to which parent requires simultaneous evaluation of triplet hypotheses.

Rank-3 attention computes scores $A_{ijk}$ over all distinct ordered triplets, with softmax normalisation over the $(j, k)$ pair space for each query index $i$.

### Architecture

CANDY appends rank-3 blocks after the standard rank-2 particle attention stack:

```
Input: (B, N, D) particles + padding mask
  │
  ├─ [ParT rank-2 blocks]        ← standard pairwise attention (particle_blocks)
  │
  ├─ [Rank-3 particle blocks]    ← HigherOrderAttentionBlock × num_blocks
  │      └─ Triplet bias from kinematics (if enabled)
  │
  ├─ [Rank-3 class blocks]       ← Rank3ClassAttentionBlock (if class_attention)
  │
  └─ Classification head
```

Each `HigherOrderAttentionBlock` contains a combined rank-2 + rank-3 attention module followed by a feed-forward network (SwiGLU default), with pre-norm, stochastic depth, and residual connections.

### Distinct-Triplet Constraint

For $N$ particles, valid triplets satisfy three constraints:

- $j < k$ — avoids double-counting (scoring is symmetric in $j, k$)
- $i \neq j$ — all three indices distinct
- $i \neq k$ — all three indices distinct

The number of valid triplets per query index $i$ is $\binom{N-1}{2}$. A boolean mask of shape $(N, N, N)$ is precomputed and cached:

$$\text{mask}[i, j, k] = (i = j) \lor (i = k) \lor (j \geq k)$$

Masked entries are filled with $-\infty$ before softmax, collapsing to zero after `nan_to_num`.

### Scoring Functions

All scoring functions are **symmetric in $(j, k)$** and operate on normalised queries $Q$ and keys $\bar{K}$ (via LayerNorm or RMSNorm). The `scoring` config option selects among:

#### Hadamard (`"hadamard"`)

Element-wise trilinear product with a learned interaction kernel:

$$A_{ijk} = \sqrt{d}\;\bigl(Q_i\, W_{\text{had}}\bigr) \odot \bar{K}_j \odot \bar{K}_k$$

where $W_{\text{had}} \in \mathbb{R}^{H \times d \times d}$ is Xavier-initialised with gain $1/\sqrt{d}$.

#### ESP — Element-Sum Product (`"esp"`, default)

Combines an additive (sum) term with the Hadamard (product) term:

$$A_{ijk} = s_{\text{sum}} \bigl[\langle Q\,W_{\text{esp}},\, \bar{K}_j\rangle + \langle Q\,W_{\text{esp}},\, \bar{K}_k\rangle\bigr] + s_{\text{had}} \sqrt{d}\;\bigl(Q\,W_{\text{had}} \odot \bar{K}_j \odot \bar{K}_k\bigr)$$

The sum term decomposes as $O(N^2)$ 4D dot products without materialising a 5D tensor. Per-head learned scales $s_{\text{sum}}$ and $s_{\text{had}}$ balance variance; $s_{\text{had}}$ is initialised to $\sqrt{2/d}$ so both terms have equal magnitude at init.

#### Strassen (`"strassen"`)

Lightweight additive scoring using three pairwise dot products:

$$A_{ijk} = \langle Q_i, \bar{K}_j \rangle + \langle \bar{K}_j, \bar{K}_k \rangle + \langle Q_i, \bar{K}_k \rangle$$

Implemented via broadcasting of 4D einsums — no 5D tensor materialised. Rotation-equivariant but not rotation-invariant.

#### Sum-of-Determinants (`"sum_of_dets"`)

Rotation-invariant scoring via antisymmetric 2D wedge products. Requires **even `dim_head`**. Each head dimension is split into $P = d/2$ planes, and the score is a cyclic contraction of 2D wedge products:

$$w_p(a, b) = a_{2p}\,b_{2p+1} - a_{2p+1}\,b_{2p}$$

$$A_{ijk} = \sum_{p=1}^{P} \bigl[w_p(Q_i, \bar{K}_j) \cdot w_p(\bar{K}_j, \bar{K}_k) - w_p(\bar{K}_j, \bar{K}_k) \cdot w_p(Q_i, \bar{K}_k) - w_p(Q_i, \bar{K}_k) \cdot w_p(Q_i, \bar{K}_j)\bigr]$$

Wedge products are rescaled by $\sqrt{d}$ (normalised vectors have $O(1/\sqrt{d})$ variance), and the full score receives an additional $1/\sqrt{d}$ factor. This scoring function is more expensive but provides Lorentz-invariant structure.

### Value Aggregation

The `value_mode` config option selects the aggregation strategy:

#### Minimal (`"minimal"`, default)

Avoids materialising the full $(B, H, N, N, N, d)$ output tensor by marginalising the rank-3 weights over $(j, k)$:

$$\text{out}_i = \sum_n \biggl(\sum_k \alpha_{i,n,k}\biggr) v_n + \sum_n \biggl(\sum_j \alpha_{i,j,n}\biggr) v_n$$

The two marginals $\alpha_j = \alpha.\text{sum}(\text{dim}=-1)$ and $\alpha_k = \alpha.\text{sum}(\text{dim}=-2)$ differ because the $j < k$ constraint breaks symmetry. This decomposition is **exact** and reduces memory from $O(N^3)$ to $O(N^2)$.

#### Rich (`"rich"`)

Uses an MLP to combine value pairs before aggregation:

$$\phi_{\mathrm{in}} = \bigl[v_j + v_k \;;\; v_j \odot v_k \;;\; |v_j - v_k|\bigr] \quad \in \mathbb{R}^{3d}$$

$$\text{out}_i = \sum_{j < k} \alpha_{ijk} \cdot \text{MLP}(\phi_{\mathrm{in}})$$

The MLP is `Linear(3d→d) → GELU → Linear(d→d)`, shared across heads.

### Rank-2 + Rank-3 Mixing

The `mixing` config option controls how rank-2 and rank-3 outputs are combined:

#### Gated Residual (`"gated_residual"`, default)

$$\text{out} = \text{out}_{\text{r2}} + \gamma \odot \text{out}_{\text{r3}}$$

where $\gamma = \sigma(W_g x + b_g)$ is a per-particle, per-head learned gate of shape $(B, H, N, 1)$. The gate bias is initialised to `gate_init_bias` (default $-1.5$, so $\sigma \approx 0.18$) — rank-3 contribution starts small and opens gradually during training.

#### Product-of-Experts (`"product_of_experts"`)

Rank-2 and rank-3 logits are summed before a single softmax:

$$\alpha_{ijk} \propto \exp\bigl(\text{logit}_{\text{r2}}[i,j] + \text{logit}_{\text{r2}}[i,k] + \text{logit}_{\text{r3}}[i,j,k]\bigr)$$

Mathematically equivalent to multiplying expert probabilities then renormalizing, but numerically more stable (`softmax(a+b) ∝ softmax(a) ⊙ softmax(b)`).

### Attention Bias: Pairwise + Triplet

The raw rank-3 score can be augmented with physics-informed bias:

$$S_{ijk} \leftarrow S_{ijk} + \lambda_2 (U_{ij} + U_{ik} + U_{jk}) + \lambda_3 B^{(3)}_{ijk}$$

where:

- **$U_{ij}$** is the pairwise bias from the rank-2 embedding, broadcast over the three $(i,j)$, $(i,k)$, $(j,k)$ index pairs.
- **$B^{(3)}_{ijk}$** is the pure rank-3 triplet bias from kinematic features (see [Triplet Physics Features](#triplet-physics-features)).
- **$\lambda_2, \lambda_3$** are per-head learned scalars. $\lambda_2$ starts at 0 (pairwise bias already optimised by preceding rank-2 layers) and $\lambda_3$ starts at $0.1$ (triplet physics bias starts mildly active).

### Triplet Physics Features

When `triplet_bias: true`, physics features are computed from particle 4-momenta for all triplets and embedded into per-head bias via an MLP. 4-momenta are constructed from $(p_T, \eta, \phi, E)$ as:

$$p^\mu = (E,\; p_T \cos\phi,\; p_T \sin\phi,\; p_T \sinh\eta)$$

The available quantities (configured via `triplet_bias_quantities`) are:

| Quantity | Formula | Physics |
|----------|---------|---------|
| `ln_m_ijk` | $\frac{1}{2} \ln(1 + \max(m^2_{ijk}, \epsilon))$ | Log triplet invariant mass; compresses GeV$^2$ range |
| `dalitz_1` | $\min\!\bigl(\frac{m^2_{ij}}{m^2_{ijk}},\, \frac{m^2_{ik}}{m^2_{ijk}},\, \frac{m^2_{jk}}{m^2_{ijk}}\bigr)$ | Smallest normalised pairwise mass in the triplet |
| `dalitz_2` | Middle value of the three ratios | Completes the Dalitz triangle parametrisation |
| `stp` | $\epsilon_{\mu\nu\rho}\, p^\mu_i\, p^\nu_j\, p^\rho_k$ | Scalar triple product (parity-odd); sensitive to CP violation |
| `helicity_angle` | $\cos\theta_h$ of $j$ in the $(j,k)$ rest frame | Spin correlations between the $(j,k)$ pair and particle $i$ |

The triplet invariant mass avoids materialising a $(B, N, N, N, 4)$ tensor by decomposing as:

$$m^2_{ijk} = m^2_{ij} + m^2_{ik} + m^2_{jk} - m^2_i - m^2_j - m^2_k$$

#### Triplet Feature Embedders

Two embedder variants are available:

- **Conv1d-based** (`TripletFeaturesEmbedder`): Flattens to $(B, C, N^3)$ and uses Conv1d via cuDNN. Reuses the `PairwiseFeaturesEmbeddingModule`.
- **Linear-based** (`LinearTripletFeaturesEmbedder`, `use_linear_embedder: true`): Architecture is `MaskedBN → Linear → MaskedBN → GELU → Linear` on $(BN^3, C)$ via cuBLAS. ~20% faster than Conv1d.

Both produce a $(B, H, N, N, N)$ bias tensor, masked to 0 at padded/invalid positions.

### Rank-3 Class Attention

When `class_attention: true`, the classification CLS token queries all particle **pairs** (not triplets) in an $O(N^2)$ readout:

$$\alpha_{jk} = \text{softmax}_{j < k}\!\bigl(S(q_{\text{cls}}, k_j, k_k)\bigr)$$

$$\text{out}_{\text{cls}} = \sum_{j < k} \alpha_{jk}\, (v_j + v_k)$$

The same four scoring functions and two value modes are available. This is composed with standard rank-2 class attention in a `Rank3ClassAttentionBlock`:

$$\text{cls} \leftarrow \text{cls} + \text{ClassAttn}(\text{cls}, x) + \gamma \cdot \text{Rank3ClassAttn}(\text{cls}, x)$$
$$\text{cls} \leftarrow \text{cls} + \text{FFN}(\text{cls})$$

This gives the CLS readout explicit access to pair-level information — e.g. which two jets are most consistent with a resonance.

### $p_T$-Hard Routing

For large $N$, $O(N^3)$ attention is prohibitive. Routing selects the top-$k$ highest-$p_T$ particles, runs rank-3 on the subset ($O(k^3)$), and scatters results back:

1. **Gather:** Top-$k$ particles by $p_T$
2. **Rank-3 blocks:** Operate on $k$ particles
3. **Scatter-back:** Gated addition $x_i \leftarrow x_i + \text{gate}(r_j) \cdot r_j$ where $r_j$ is the rank-3 output

The scatter-back gate is initialised with bias $-3.0$ ($\sigma \approx 0.05$), so rank-3 corrections start nearly off and gradually increase if beneficial.

### Gradient Checkpointing

When `gradient_checkpointing: true`, rank-3 blocks are wrapped in `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`. This trades ~30% compute overhead for ~60% memory reduction — useful when the 5D intermediates dominate GPU memory during training.

### Score Clamping

Before applying masks, rank-3 scores are clamped to $[-C, C]$ (default $C = 15$) to prevent overflow in `exp()`, especially in bf16. The pipeline is:

1. Clamp scores to $[-C, C]$
2. Apply distinct-triplet mask → $-\infty$
3. Apply padding mask → $-\infty$
4. Flatten to $(B, H, N, N^2)$, softmax, `nan_to_num`, reshape

### ONNX Export

The distinct-triplet mask is normally cached as a non-persistent buffer. Since ONNX tracing cannot follow the Python branch that rebuilds it when $N$ changes, the `prepare_model_for_export()` function in `seesawml/inference/onnx/export.py` sets `onnx_safe = True` on all `Rank3Attend` and `Rank3ClassAttend` modules, forcing the mask to be recomputed from `torch.arange` every forward pass.

ONNX vs PyTorch numerical agreement uses wider tolerances than rank-2 (atol 1e-4, rtol 1e-3) due to accumulated rounding error in 5D einsums and $N^2$-wide softmax.

!!! Warning "Padded Input Only"
    CANDY requires **padded** tensor layout $(B, N, D)$. Variable-length (varlen) inputs are not supported due to 5D indexing in the triplet mask.

### Configuration Options

- `model: CANDY`: Specifies the model architecture. Inherits all [Particle Transformer](#particle-transformer) options.
- `rank3: dict[str, Any]`: Rank-3 attention configuration.
    - `enabled: bool`: Master switch, by default `false`.
    - `num_blocks: int`: Number of `HigherOrderAttentionBlock` layers, by default `1`.
    - `scoring: str`: Scoring function — `"hadamard"`, `"esp"`, `"strassen"`, or `"sum_of_dets"`, by default `"esp"`.
    - `value_mode: str`: `"minimal"` (marginalised, $O(N^2)$) or `"rich"` (MLP), by default `"minimal"`.
    - `mixing: str`: `"gated_residual"` or `"product_of_experts"`, by default `"gated_residual"`.
    - `gate_init_bias: float`: Sigmoid bias for the rank-3 gate ($\sigma \approx 0.18$ at default), by default `-1.5`.
    - `learnable_temperature: bool`: Per-head learnable temperature scaling, by default `false`.
    - `triplet_bias: bool`: Compute physics bias from kinematics, by default `true`.
    - `triplet_bias_dim: int`: Hidden MLP dimension for the triplet bias embedder, by default `64`.
    - `triplet_bias_quantities: list[str]`: Which kinematic features to compute. Options are `"ln_m_ijk"`, `"dalitz_1"`, `"dalitz_2"`, `"stp"`, `"helicity_angle"`, by default `["ln_m_ijk", "dalitz_1", "dalitz_2"]`.
    - `use_linear_embedder: bool`: Use Linear-based embedder (~20% faster), by default `false`.
    - `lazy_init_scale: float`: Std for near-zero output projection init, by default `0.0`.
    - `score_clamp: float`: Clamp score magnitudes before softmax, by default `15.0`.
    - `separate_rank3_keys: bool`: Use separate key projection for rank-3 (vs sharing with rank-2), by default `false`.
    - `class_attention: bool`: Enable rank-3 class attention ($O(N^2)$ pair readout), by default `false`.
    - `class_value_mode: str`: Value mode for class attention, by default `"minimal"`.
    - `gradient_checkpointing: bool`: Trade compute for memory (~60% savings, ~30% overhead), by default `false`.
- `routing: dict[str, Any] | null`: $p_T$-hard routing configuration, by default `null`.
    - `rank3_k: int`: Number of top-$p_T$ particles to select, by default `16`.
    - `gate_init_bias: float`: Scatter-back gate initial bias, by default `-3.0`.

!!! Note "Computational Considerations"
    Rank-3 attention scales as $O(N^3)$ in the number of particles. With $p_T$-hard routing this reduces to $O(k^3)$ where $k$ is the number of selected particles. For typical HEP events with $N \sim 20\text{-}30$ particles and `rank3_k: 16`, this is tractable on modern GPUs. Enable `gradient_checkpointing` for training with larger $N$ or more rank-3 blocks.

??? info "Initialisation Constants"

    | Constant | Value | Rationale |
    |----------|-------|-----------|
    | $W_{\text{had}}$ gain | $1/\sqrt{d}$ | Match activation variance under Xavier |
    | $s_{\text{had}}$ (ESP) | $\sqrt{2/d}$ | Equalise Hadamard vs sum term magnitude at init |
    | $\lambda_2$ | 0 | Pairwise bias inactive at init to avoid fighting rank-2 |
    | $\lambda_3$ | 0.1 | Triplet bias starts mildly active |
    | Gate bias (particle) | $-1.5$ | $\sigma(-1.5) \approx 0.18$ — rank-3 contribution starts small |
    | Gate bias (routing) | $-3.0$ | $\sigma(-3.0) \approx 0.05$ — scatter-back starts nearly off |
    | Score clamp $C$ | 15.0 | Prevents `exp()` overflow in bf16 |
    | Wedge rescale | $\sqrt{d}$ | Normalised vectors have $O(1/\sqrt{d})$ component variance |
    | Sum-of-dets extra scale | $1/\sqrt{d}$ | Raw score variance is $O(d^3)$ before normalisation |
