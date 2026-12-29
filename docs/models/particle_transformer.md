# Particle Transformer

The model uses pairwise interactions between particles to capture complex relationships in the data through a modified attention mechanism that incorporates physics-motivated features. The model can also be viewed as a graph neural network on a fully-connected graph, in which each node corresponds to a particle, and the interactions are the edge features.

<figure markdown="span">
  [![ParT Architecture](../images/part.png){ width="800" }](https://arxiv.org/abs/2202.03772)
  <figcaption>Overview of the original Particle Transformer model.</figcaption>
</figure>

The Particle Transformer consists of two main stages:

1. **Particle Attention Blocks**: Process all particles (jets and leptons) together using self-attention enhanced with pairwise interaction features. These blocks learn to model relationships between all particles in the event.

2. **Class Attention Blocks**: A learnable CLS token attends to the encoded particle representations to aggregate information for the final classification. This is similar to the CLS token in BERT-like architectures. Note that this can be replaced with an attention pooling layer.

## Pairwise Interaction Features

For each pair of particles $i$ and $j$ with 4-momenta $p_i$ and $p_j$, SeeSawML computes a compact set of physics-motivated observables and embeds them into the attention bias. Following the original [arxiv:2202.03772](https://arxiv.org/abs/2202.03772), these features let attention see more than just learned token embeddings. In the implementation, angular distances are built from rapidity $y$ derived from $(E, p_z)$ rather than directly from pseudorapidity $\eta$.

The following quantities can be computed for each pair of particles:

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

where $\vec{p}_i = (p_x, p_y, p_z)_i$ is the 3-momentum and $\|\cdot\|$ denotes the Euclidean norm. For an overview see [this](https://doi.org/10.1103/PhysRevLett.41.1581).

The first five observables summarize local two-body kinematics: opening angle, soft-vs-hard scale, momentum sharing, invariant mass, and transverse recoil.

Before the embedding network, positive-definite observables are transformed with `log1p` for numerical stability and dynamic-range compression. The signed Fox-Wolfram kernels use a signed logarithm, $\operatorname{sign}(x)\log(1 + |x|)$, so the odd/even Legendre structure remains visible to the network.

These features are computed for all particle pairs and stacked together with the optional [MET](#met-pairwise-channels) and [flavor-tag](#flavor-tag-channels) channels. The full channel stack passes through one shared embedding network to produce pairwise bias terms that are added to the attention scores:

$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + B_{\mathrm{pair}}\right)V$$

where $B_{\mathrm{pair}} \in \mathbb{R}^{N \times N \times H}$ contains the learned pairwise biases for each attention head $H$.

### The Shared Pairwise Embedder

Because the model calculates all the pairwise channels without gradients, only the embedder has learnable parameters on this path.

The body of the embedder has these parts:

1. A masked batch norm over the raw channels (`input_norm`, on by default). For the channel $c$ of the pair $(i, j)$ it calculates

    $$
    y_{ijc} = \gamma_c\, \frac{x_{ijc} - \mu_c}{\sqrt{\sigma^2_c + \epsilon}} + \beta_c
    $$

    The mean $\mu_c$ and the variance $\sigma^2_c$ run over the pairs that count for that channel: a pair whose modalities leave the channel inactive never enters them (see the gating note below). The norm then learns one scale $\gamma_c$ and one offset $\beta_c$ for each channel, as any batch norm with an affine does.

    The channels need this because they sit on very different scales.

2. A `Linear` layer. This layer projects the channels to the width of the body.
3. A stack of feed-forward blocks. The blocks use the same `ReLU`, `GELU`, `GeGLU`, and `SwiGLU` variants as the encoder FFN. The pre-norm, the dropout, and the residual connections are optional.

A `Linear` projection then makes the bias values for the attention heads. The embedder has one projection for each attention layer, or one shared projection for all the layers.

Each channel is gated per pair by modality membership. A channel is active for the pair $(i, j)$ when at least one of the two token modalities declares it. Inactive channels are zeroed before the embedder, and the gate also goes to the input norm, so an inactive channel stays out of that channel's statistics and stays exactly zero rather than being shifted off zero by the norm's offset. This is how, for example, flavor-tag channels apply only to pairs that involve a jet.

## MET Features

MET information enters the Particle Transformer at the per-particle level. This allows the model to learn relationships between each reconstructed particle and the missing transverse energy vector, which is particularly useful in analyses involving neutrinos or other invisible particles.

MET enters the model through two independent pathways:

1. Pairwise channels: Per-particle MET quantities form symmetric pair channels in the shared pairwise embedder, alongside the kinematic observables.
2. Token injection: The MET quantities are embedded through a small network and added to the particle embeddings before the attention blocks.

### MET-Particle Features

For each particle $i$ with transverse momentum $p_T^i$ and azimuthal angle $\phi^i$, and MET with $(p_T^\mathrm{miss}, \phi^\mathrm{miss})$, the following quantities can be computed:

- **$\cos(\Delta\phi)$**: Cosine of the azimuthal opening angle between the particle and MET, $\cos(\phi^i - \phi^\mathrm{miss})$. Bounded in $[-1, 1]$.
- **$\sin(\Delta\phi)$**: Sine of the azimuthal opening angle. Preserves the sign of the angular separation.
- **$\ln m_T$**: Logarithm of the transverse mass between the particle and MET:

$$\ln m_T^{(i)} = \tfrac{1}{2}\,\ln\!\bigl(2\,p_T^i\,p_T^\mathrm{miss}\,(1 - \cos\Delta\phi_i)\bigr)$$

These features are computed without learnable parameters. Gradients begin at the downstream embedding networks.

### MET Pairwise Channels

For each pair of particles $(i, j)$ with per-particle MET features $f_i$ and $f_j$, every MET quantity contributes two symmetric channels:

$$f_{ij} = \bigl[f_i + f_j \;\big\|\; |f_i - f_j|\bigr]$$

The channels join the kinematic observables in the shared pairwise embedder, so MET pairs need no embedding network of their own. They are declared per modality, so for example only jets and leptons can carry them while other token types skip them through the per-pair channel gate.

### Token Injection

The injection path is configured separately and embeds the per-particle MET features into the particle embeddings $x_i$ before the attention blocks. Two modes are available:

- Add mode: Direct addition $\tilde{x}_i = x_i + v_i$ where $v_i$ is the MET embedding.
- Gate mode: A learned per-particle, per-dimension gate controls how much MET information is added:

$$\tilde{x}_i = x_i + \sigma\!\bigl(\mathrm{MLP}([x_i;\, v_i])\bigr) \odot v_i$$

The gate $\sigma(\cdot) \in (0, 1)^D$ allows the model to selectively incorporate MET information depending on the particle context. The initial gate value can be set (default 0.0 gives an initial gate of 0.5).

## Flavor-Tag Channels

The flavor-tag channels feed per-jet tagger information into the pairwise attention bias. Each jet carries a flavor-tag quantile bin (e.g. a PCFT working-point index), which a fixed table maps to a per-jet weight $w \in [0, 1]$. The table is set in the config: selected bins get explicit weights (for example a charm prior), bins forced to zero are excluded entirely, and the rest stay at a neutral 0.5.

From the per-jet weights, up to three symmetric per-pair channels can be built:

- Minimum: $\min(w_i, w_j)$
- Product: $w_i \, w_j$
- Window: The gate times a Gaussian window on the pair invariant mass:

$$w_i \, w_j \, \exp\!\left(-\frac{(m_{ij} - \mu)^2}{2\sigma^2}\right)$$

with fixed center $\mu$ and width $\sigma$.

## Hidden Objects

With the [`hidden_objects`](../config/tasks.md#hidden_objects) task, the model also learns to guess objects that it does not see. Every training step then runs the encoder a second time:

1. Each object is hidden with a fixed probability. The prepended event tokens and the objects without pair features always stay.
2. The embedding of a hidden object is replaced by $h_p + t_m$. The vector $h_p$ is learned for its place $p$ in the event, and $t_m$ is the type vector that all tokens of its modality have. So the model still knows that there is, for example, a third jet.
3. The bias of every pair with a hidden object is replaced by a learned number for each layer and head, because the pair features would give the object away.
4. Small networks guess the features of the hidden object from its state after the encoder, each as a classification over bins. They run one after the other, and each also reads the true bins of the features before it:

$$p(f, p_T, \eta, \phi, m) = p(f)\; p(p_T \mid f)\; p(\eta \mid f, p_T)\; p(\phi \mid f, p_T, \eta)\; p(m \mid f, p_T, \eta, \phi)$$

where $f$ is the flavor tag. The task can leave out features and can add other input features of the objects, for example the charge, which are guessed last. Both passes use the same layers, embeddings and pair features. The other tasks read only the first pass, which sees all objects, and it is the only one that runs outside the training.

## Variable-Length Attention

Events do not all contain the same number of particles. There are two ways to put events of different lengths into one batch.

- Padding: The batch is a `(B, N, D)` tensor. `N` is the length of the longest event. The shorter events get pad tokens (longer get truncated), and a mask tells the model which tokens are real.
- Packing: The batch is one `(T, D)` tensor. The events come one after the other, and there are no pad tokens. A `cu_seqlens` tensor gives the start of each event.

<figure markdown="span">
  [![Padding compared with packing](../images/varlen_diagram.png){ width="1500" }](https://docs.pytorch.org/tutorials/intermediate/variable_length_attention_tutorial.html)
  <figcaption>The same four events in the two layouts.</figcaption>
</figure>

The four events in the diagram hold 30 particles in total. The padded batch keeps 40 token positions, because the longest event has 10 particles. 10 of those positions are pad tokens, and the model does work on them that it then throws away. The packed batch keeps only the 30 real tokens.

SeeSawML packs every batch, and the model keeps the pack from the first layer to the last one. The embedders, the attention, the MET injection, and the pooling all work on the packed tokens. In a training, some filler rows follow the last event, about 5% of the pack. They give all batches the same sizes, see [Filler rows](../config/backbone.md#filler-rows).

The pairwise features are computed for the pairs of real particles only. The collate counts those pairs on the CPU and ships the number as `combined_num_pairs` (part of the `combine_varlen_objects` metadata), so the model never has to ask the GPU how many pairs there are, and no tensor size depends on a value on the GPU.

The pair bias stays packed as well. It has one row for every pair, and the `triton` kernel looks up the row of two tokens while it computes their score. It needs no `(B, H, N, N)` table, which would be mostly empty when the events have very different lengths. The `math` kernel pads the events and builds this table from the rows. Prepended event tokens have no pairs, so their bias is zero.

### The Attention Kernel

Attention on the packed layout runs through the kernel named by [`backbone.attention.varlen_backend`](../config/backbone.md#backboneattentionvarlen_backend). The default `triton` backend is an in-house flash-attention kernel. It and the slow plain-torch `math` backend are the only ones that accept the trainable additive pairwise bias. If the bias is not used, all backends are available. Off CUDA, such as on a CPU or in the ONNX export, every backend runs `math`.

!!! warning "Limitations of the packed layout"
    The packed layout has some limitations. The table below lists the known ones and what to do about them.

    | Limit | What to do |
    |-------|------------|
    | `talking_heads` does not run on the pack. | Keep the key `false`. The [field attention pool](../config/features.md#field-attention-pool) can use its own `talking_heads`, because it works on the fields of one object. |
    | `torch.compile` cannot hold the `kernels` and SDPA varlen backends in the graph. | Use the `triton` backend (a custom op, `fullgraph=true` works), or set `fullgraph=false`. Always set `dynamic=true`. |

!!! note "The same modules in the ONNX graph"
    The [ONNX export](../config/onnx.md) runs the packed modules of the training on one event. Off CUDA every varlen backend runs the PyTorch math path, so the graph needs no Triton kernel.
