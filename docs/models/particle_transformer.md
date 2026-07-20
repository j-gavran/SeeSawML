
# Particle Transformer

The model uses pairwise interactions between particles to capture complex relationships in the data through a modified attention mechanism that incorporates physics-motivated features. The model can also be viewed as a graph neural network on a fully-connected graph, in which each node corresponds to a particle, and the interactions are the edge features.

<figure markdown="span">
  [![ParT Architecture](../images/part.png){ width="800" }](https://arxiv.org/abs/2202.03772)
  <figcaption>Overview of the Particle Transformer model.</figcaption>
</figure>

The Particle Transformer consists of two main stages:

1. **Particle Attention Blocks**: Process all particles (jets and leptons) together using self-attention enhanced with pairwise interaction features. These blocks learn to model relationships between all particles in the event.

2. **Class Attention Blocks**: A learnable CLS token attends to the encoded particle representations to aggregate information for the final classification. This is similar to the CLS token in BERT-like architectures.

## Pairwise Interaction Features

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

- Fox-Wolfram kernels (experimental): Momentum-weighted Legendre kernels for $l=1,\ldots,4$:
$$
\mathrm{FW}_l(i, j) = \|\vec{p}_i\| \|\vec{p}_j\|\, P_l\left(\frac{\vec{p}_i \cdot \vec{p}_j}{\|\vec{p}_i\| \|\vec{p}_j\|}\right)
$$

where $\vec{p}_i = (p_x, p_y, p_z)_i$ is the 3-momentum and $\|\cdot\|$ denotes the Euclidean norm.

The first five observables summarize local two-body kinematics: opening angle, soft-vs-hard scale, momentum sharing, invariant mass, and transverse recoil. The Fox-Wolfram kernels add low-order event-shape structure, helping the model distinguish pencil-like, back-to-back, and more isotropic momentum flow. This is the main motivation for including them: they provide a compact basis for global topology without hard-coding a single event-shape scalar.

Before the embedding network, positive-definite observables are transformed with `log1p` for numerical stability and dynamic-range compression. The signed Fox-Wolfram kernels use a signed logarithm, $\operatorname{sign}(x)\log(1 + |x|)$, so the odd/even Legendre structure remains visible to the network.

These features are computed for all particle pairs and stacked together with the optional [MET](#met-pairwise-channels) and [flavor-tag](#flavor-tag-channels) channels. The full channel stack passes through one shared embedding network to produce pairwise bias terms that are added to the attention scores:

$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + B_{\mathrm{pair}}\right)V$$

where $B_{\mathrm{pair}} \in \mathbb{R}^{N \times N \times H}$ contains the learned pairwise biases for each attention head $H$.

### The shared pairwise embedder

All pairwise channels are computed without gradients, so the embedder holds the only learnable parameters on this path. Its trunk is an optional per-channel affine on the raw channels, a `Linear` projection to the trunk width, and a configurable stack of feed-forward blocks (the same `ReLU` / `GELU` / `GeGLU` / `SwiGLU` family as the encoder FFN, with optional pre-norm, dropout, and residual connections). One `Linear` head per attention layer (or a single shared head) maps the trunk output to the per-head biases.

Each channel is gated per pair by modality membership. A channel is active for the pair $(i, j)$ when at least one of the two tokens' modalities declares it, and inactive channels are zeroed before the embedder. This is how, for example, flavor-tag channels apply only to pairs that involve a jet.

## MET Features

MET (Missing Transverse Energy) information enters the Particle Transformer at the per-particle level. This allows the model to learn relationships between each reconstructed particle and the missing transverse energy vector, which is particularly useful in analyses involving neutrinos or other invisible particles.

MET enters the model through two independent pathways:

1. **Pairwise channels**: Per-particle MET quantities form symmetric pair channels in the shared pairwise embedder, alongside the kinematic observables.
2. **Token injection** (optional): The MET quantities are embedded through a small network and added to the particle embeddings before the attention blocks.

### MET-Particle Features

For each particle $i$ with transverse momentum $p_T^i$ and azimuthal angle $\phi^i$, and MET with $(p_T^\mathrm{miss}, \phi^\mathrm{miss})$, the following quantities can be computed:

- **$\cos(\Delta\phi)$**: Cosine of the azimuthal opening angle between the particle and MET, $\cos(\phi^i - \phi^\mathrm{miss})$. Bounded in $[-1, 1]$.
- **$\sin(\Delta\phi)$**: Sine of the azimuthal opening angle. Preserves the sign of the angular separation.
- **$\ln m_T$**: Logarithm of the transverse mass between the particle and MET:

$$\ln m_T^{(i)} = \tfrac{1}{2}\,\ln\!\bigl(2\,p_T^i\,p_T^\mathrm{miss}\,(1 - \cos\Delta\phi_i)\bigr)$$

These features are computed without learnable parameters (`@torch.no_grad`). Gradients begin at the downstream embedding networks.

### MET Pairwise Channels

For each pair of particles $(i, j)$ with per-particle MET features $f_i$ and $f_j$, every MET quantity contributes two symmetric channels:

$$f_{ij} = \bigl[f_i + f_j \;\big\|\; |f_i - f_j|\bigr]$$

The channels join the kinematic observables in the shared pairwise embedder, so MET pairs need no embedding network of their own. They are declared per modality, so for example only jets and leptons can carry them while other token types skip them through the per-pair channel gate.

### Token Injection

The injection path is configured separately (the `met_injection` block) and embeds the per-particle MET features into the particle embeddings $x_i$ before the attention blocks. Two modes are available:

- **Add mode** (`add`): Direct addition $\tilde{x}_i = x_i + v_i$ where $v_i$ is the MET embedding.
- **Gate mode** (`gate`): A learned per-particle, per-dimension gate controls how much MET information is added:

$$\tilde{x}_i = x_i + \sigma\!\bigl(\mathrm{MLP}([x_i;\, v_i])\bigr) \odot v_i$$

The gate $\sigma(\cdot) \in (0, 1)^D$ allows the model to selectively incorporate MET information depending on the particle context. The initial gate value is controlled by `gate_init_bias` (default 0.0 gives an initial gate of 0.5).

!!! info "Padded Particles"
    Padded (non-existent) particles automatically receive zero MET embeddings, making injection a no-op for those positions in both modes.

## Flavor-Tag Channels

The flavor-tag channels feed per-jet tagger information into the pairwise attention bias. Each jet carries a flavor-tag quantile bin (e.g. a PCFT working-point index), which a fixed table maps to a per-jet weight $w \in [0, 1]$. The table is set in the config: selected bins get explicit weights (for example a charm prior), bins forced to zero are excluded entirely, and the rest stay at a neutral 0.5.

From the per-jet weights, up to three symmetric per-pair channels are built:

- **`ftag_min`**: $\min(w_i, w_j)$
- **`ftag_prod`**: $w_i \, w_j$
- **`ftag_mass_window`**: the gate times a Gaussian window on the pair invariant mass:

$$w_i \, w_j \, \exp\!\left(-\frac{(m_{ij} - \mu)^2}{2\sigma^2}\right)$$

with fixed center $\mu$ and width $\sigma$.

## Normalization

### Layer Normalization (`norm_type`)

The `norm_type` parameter controls the normalization applied in attention pre-norm and feed-forward pre-norm layers. Allowed values are:

- `"RMSNorm"` (default): Root Mean Square normalization - normalizes by the RMS of activations without centering. Slightly cheaper than LayerNorm and empirically equivalent or better in transformer training.
- `"LayerNorm"`: Standard layer normalization with learned affine parameters.

### QK Normalization (`qk_norm_type`)

The `qk_norm_type` parameter controls per-head normalization of queries and keys before computing attention scores. This technique, known as [QK-Norm](https://arxiv.org/abs/2302.05442), prevents attention logit growth that can destabilize training at scale. Allowed values are:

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

SDP can be configured under `backbone.attention.sdp_backend`. When `null` (default), the manual einsum attention runs instead of SDPA - at the small sequence lengths typical for event data this is often faster than the fused kernels.

| Key | Default | Description |
|-----|---------|-------------|
| `enable_math` | `false` | PyTorch C++ math kernel. |
| `enable_flash` | `false` | Flash Attention kernel. |
| `enable_mem_efficient` | `false` | Memory-efficient attention (xFormers). |
| `enable_cudnn` | `false` | cuDNN attention kernel. |

See [PyTorch documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) for more details.

!!! note "Talking Heads and SDPA"
    `talking_heads: true` is not compatible with `sdp_backend` kernels. Talking heads requires the manual attention path.

## Variable-Length Attention

With `collate.layout: varlen` in the dataset config, events are packed end to end into one `(T, D)` buffer with `cu_seqlens` boundaries instead of being padded to a common length. The model never converts back to the padded layout - embedding, attention, MET injection, and pooling all work directly on the pack.

Attention on the packed layout runs through the kernel named by [`backbone.attention.varlen_backend`](../config/backbone.md#backboneattentionvarlen_backend). The default `triton` backend is an in-house flash-attention kernel with support for the trainable additive pairwise bias, including its gradient. The bias stays in per-sample local coordinates: the kernel maps each packed token to its sample and local position and reads the matching bias entry, so rows past an event's own length are never touched.

!!! note "Same weights, both layouts"
    The dense and varlen paths share the same modules and parameters, so a checkpoint trained on the varlen layout runs unchanged on the dense path. This is what [ONNX export](../evaluation/onnx.md) relies on: training uses the packed Triton kernel, the exported graph uses dense SDPA.

## References

- Huilin Qu, Congqiao Li, Sitian Qian, ["Particle Transformer for Jet Tagging"](https://arxiv.org/abs/2202.03772), which motivates injecting pairwise physics observables directly into the attention bias.
- G. C. Fox and S. Wolfram, ["Observables for the Analysis of Event Shapes in $e^+e^-$ Annihilation and Other Processes"](https://doi.org/10.1103/PhysRevLett.41.1581), the original Fox-Wolfram event-shape construction.
