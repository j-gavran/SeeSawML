# CANDY: Rank-3 (Triplet) Attention

!!! Danger "Experimental"
    This is an **experimental** model. It is not recommended for analysis use. Contact [lenart.jerala@cern.ch](mailto:lenart.jerala@cern.ch) for more information.

**CANDY** (Cross-order Attention for N-body DYnamics) extends the [Particle Transformer](particle_transformer.md) with **rank-3 attention** - a mechanism that scores all distinct ordered triplets of particles $(i, j, k)$ in addition to the standard pairwise (rank-2) attention.

## Motivation

Standard transformer attention computes pairwise scores $A_{ij}$, which captures 2-body interactions (e.g. $H \to b\bar{b}$). Many HEP processes involve 3-body vertices:

- **Top quark decay:** $t \to Wb \to q\bar{q}'b$ produces 3 particles whose invariant mass peaks at $m_t$.
- **Dalitz structure:** The phase-space distribution of 3-body decays encodes spin and CP information.
- **Combinatorial assignment:** Deciding which jets belong to which parent requires simultaneous evaluation of triplet hypotheses.

Rank-3 attention computes scores $A_{ijk}$ over all distinct ordered triplets, with softmax normalisation over the $(j, k)$ pair space for each query index $i$.

## Architecture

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

## Distinct-Triplet Constraint

For $N$ particles, valid triplets satisfy three constraints:

- $j < k$ - avoids double-counting (scoring is symmetric in $j, k$)
- $i \neq j$ - all three indices distinct
- $i \neq k$ - all three indices distinct

The number of valid triplets per query index $i$ is $\binom{N-1}{2}$. A boolean mask of shape $(N, N, N)$ is precomputed and cached:

$$\text{mask}[i, j, k] = (i = j) \lor (i = k) \lor (j \geq k)$$

Masked entries are filled with $-\infty$ before softmax, collapsing to zero after `nan_to_num`.

## Scoring Functions

All scoring functions are **symmetric in $(j, k)$** and operate on normalised queries $Q$ and keys $\bar{K}$ (via LayerNorm or RMSNorm). The `scoring` config option selects among:

### Hadamard (`"hadamard"`)

Element-wise trilinear product with a learned interaction kernel:

$$A_{ijk} = \sqrt{d}\;\bigl(Q_i\, W_{\text{had}}\bigr) \odot \bar{K}_j \odot \bar{K}_k$$

where $W_{\text{had}} \in \mathbb{R}^{H \times d \times d}$ is Xavier-initialised with gain $1/\sqrt{d}$.

### ESP - Element-Sum Product (`"esp"`, Default)

Combines an additive (sum) term with the Hadamard (product) term:

$$A_{ijk} = s_{\text{sum}} \bigl[\langle Q\,W_{\text{esp}},\, \bar{K}_j\rangle + \langle Q\,W_{\text{esp}},\, \bar{K}_k\rangle\bigr] + s_{\text{had}} \sqrt{d}\;\bigl(Q\,W_{\text{had}} \odot \bar{K}_j \odot \bar{K}_k\bigr)$$

The sum term decomposes as $O(N^2)$ 4D dot products without materialising a 5D tensor. Per-head learned scales $s_{\text{sum}}$ and $s_{\text{had}}$ balance variance; $s_{\text{had}}$ is initialised to $\sqrt{2/d}$ so both terms have equal magnitude at init.

### Strassen (`"strassen"`)

Lightweight additive scoring using three pairwise dot products:

$$A_{ijk} = \langle Q_i, \bar{K}_j \rangle + \langle \bar{K}_j, \bar{K}_k \rangle + \langle Q_i, \bar{K}_k \rangle$$

Implemented via broadcasting of 4D einsums - no 5D tensor materialised. Rotation-equivariant but not rotation-invariant.

### Sum-of-Determinants (`"sum_of_dets"`)

Rotation-invariant scoring via antisymmetric 2D wedge products. Requires **even `dim_head`**. Each head dimension is split into $P = d/2$ planes, and the score is a cyclic contraction of 2D wedge products:

$$w_p(a, b) = a_{2p}\,b_{2p+1} - a_{2p+1}\,b_{2p}$$

$$A_{ijk} = \sum_{p=1}^{P} \bigl[w_p(Q_i, \bar{K}_j) \cdot w_p(\bar{K}_j, \bar{K}_k) - w_p(\bar{K}_j, \bar{K}_k) \cdot w_p(Q_i, \bar{K}_k) - w_p(Q_i, \bar{K}_k) \cdot w_p(Q_i, \bar{K}_j)\bigr]$$

Wedge products are rescaled by $\sqrt{d}$ (normalised vectors have $O(1/\sqrt{d})$ variance), and the full score receives an additional $1/\sqrt{d}$ factor. This scoring function is more expensive but provides Lorentz-invariant structure.

## Value Aggregation

The `value_mode` config option selects the aggregation strategy:

### Minimal (`"minimal"`, Default)

Avoids materialising the full $(B, H, N, N, N, d)$ output tensor by marginalising the rank-3 weights over $(j, k)$:

$$\text{out}_i = \sum_n \biggl(\sum_k \alpha_{i,n,k}\biggr) v_n + \sum_n \biggl(\sum_j \alpha_{i,j,n}\biggr) v_n$$

The two marginals $\alpha_j = \alpha.\text{sum}(\text{dim}=-1)$ and $\alpha_k = \alpha.\text{sum}(\text{dim}=-2)$ differ because the $j < k$ constraint breaks symmetry. This decomposition is **exact** and reduces memory from $O(N^3)$ to $O(N^2)$.

### Rich (`"rich"`)

Uses an MLP to combine value pairs before aggregation:

$$\phi_{\mathrm{in}} = \bigl[v_j + v_k \;;\; v_j \odot v_k \;;\; |v_j - v_k|\bigr] \quad \in \mathbb{R}^{3d}$$

$$\text{out}_i = \sum_{j < k} \alpha_{ijk} \cdot \text{MLP}(\phi_{\mathrm{in}})$$

The MLP is `Linear(3d→d) → GELU → Linear(d→d)`, shared across heads.

## Rank-2 + Rank-3 Mixing

The `mixing` config option controls how rank-2 and rank-3 outputs are combined:

### Gated Residual (`"gated_residual"`, Default)

$$\text{out} = \text{out}_{\text{r2}} + \gamma \odot \text{out}_{\text{r3}}$$

where $\gamma = \sigma(W_g x + b_g)$ is a per-particle, per-head learned gate of shape $(B, H, N, 1)$. The gate bias is initialised to `gate_init_bias` (default $-1.5$, so $\sigma \approx 0.18$) - rank-3 contribution starts small and opens gradually during training.

### Product-of-Experts (`"product_of_experts"`)

Rank-2 and rank-3 logits are summed before a single softmax:

$$\alpha_{ijk} \propto \exp\bigl(\text{logit}_{\text{r2}}[i,j] + \text{logit}_{\text{r2}}[i,k] + \text{logit}_{\text{r3}}[i,j,k]\bigr)$$

Mathematically equivalent to multiplying expert probabilities then renormalizing, but numerically more stable (`softmax(a+b) ∝ softmax(a) ⊙ softmax(b)`).

## Attention Bias: Pairwise + Triplet

The raw rank-3 score can be augmented with physics-informed bias:

$$S_{ijk} \leftarrow S_{ijk} + \lambda_2 (U_{ij} + U_{ik} + U_{jk}) + \lambda_3 B^{(3)}_{ijk}$$

where:

- **$U_{ij}$** is the pairwise bias from the rank-2 embedding, broadcast over the three $(i,j)$, $(i,k)$, $(j,k)$ index pairs.
- **$B^{(3)}_{ijk}$** is the pure rank-3 triplet bias from kinematic features (see [Triplet Physics Features](#triplet-physics-features)).
- **$\lambda_2, \lambda_3$** are per-head learned scalars. $\lambda_2$ starts at 0 (pairwise bias already optimised by preceding rank-2 layers) and $\lambda_3$ starts at $0.1$ (triplet physics bias starts mildly active).

## Triplet Physics Features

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

### Triplet Feature Embedders

Two embedder variants are available:

- **Conv1d-based** (`TripletFeaturesEmbedder`): Flattens to $(B, C, N^3)$ and uses Conv1d via cuDNN. Reuses the `PairwiseFeaturesEmbeddingModule`.
- **Linear-based** (`LinearTripletFeaturesEmbedder`, `use_linear_embedder: true`): Architecture is `MaskedBN → Linear → MaskedBN → GELU → Linear` on $(BN^3, C)$ via cuBLAS. ~20% faster than Conv1d.

Both produce a $(B, H, N, N, N)$ bias tensor, masked to 0 at padded/invalid positions.

## Rank-3 Class Attention

When `class_attention: true`, the classification CLS token queries all particle **pairs** (not triplets) in an $O(N^2)$ readout:

$$\alpha_{jk} = \text{softmax}_{j < k}\!\bigl(S(q_{\text{cls}}, k_j, k_k)\bigr)$$

$$\text{out}_{\text{cls}} = \sum_{j < k} \alpha_{jk}\, (v_j + v_k)$$

The same four scoring functions and two value modes are available. This is composed with standard rank-2 class attention in a `Rank3ClassAttentionBlock`:

$$\text{cls} \leftarrow \text{cls} + \text{ClassAttn}(\text{cls}, x) + \gamma \cdot \text{Rank3ClassAttn}(\text{cls}, x)$$
$$\text{cls} \leftarrow \text{cls} + \text{FFN}(\text{cls})$$

This gives the CLS readout explicit access to pair-level information - e.g. which two jets are most consistent with a resonance.

## $p_{\mathrm{T}}$-Hard Routing

For large $N$, $O(N^3)$ attention is prohibitive. Routing selects the top-$k$ highest-$p_{\mathrm{T}}$ particles, runs rank-3 on the subset ($O(k^3)$), and scatters results back:

1. **Gather:** Top-$k$ particles by $p_{\mathrm{T}}$
2. **Rank-3 blocks:** Operate on $k$ particles
3. **Scatter-back:** Gated addition $x_i \leftarrow x_i + \text{gate}(r_j) \cdot r_j$ where $r_j$ is the rank-3 output

The scatter-back gate is initialised with bias $-3.0$ ($\sigma \approx 0.05$), so rank-3 corrections start nearly off and gradually increase if beneficial.

## Gradient Checkpointing

When `gradient_checkpointing: true`, rank-3 blocks are wrapped in `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`. This trades ~30% compute overhead for ~60% memory reduction - useful when the 5D intermediates dominate GPU memory during training.

## Score Clamping

Before applying masks, rank-3 scores are clamped to $[-C, C]$ (default $C = 15$) to prevent overflow in `exp()`, especially in bf16. The pipeline is:

1. Clamp scores to $[-C, C]$
2. Apply distinct-triplet mask → $-\infty$
3. Apply padding mask → $-\infty$
4. Flatten to $(B, H, N, N^2)$, softmax, `nan_to_num`, reshape

## ONNX Export

The distinct-triplet mask is normally cached as a non-persistent buffer. Since ONNX tracing cannot follow the Python branch that rebuilds it when $N$ changes, the `prepare_model_for_export()` function in `seesawml/inference/onnx/export.py` sets `onnx_safe = True` on all `Rank3Attend` and `Rank3ClassAttend` modules, forcing the mask to be recomputed from `torch.arange` every forward pass.

ONNX vs PyTorch numerical agreement uses wider tolerances than rank-2 (atol 1e-4, rtol 1e-3) due to accumulated rounding error in 5D einsums and $N^2$-wide softmax.

!!! warning "Padded Input Only"
    CANDY requires **padded** tensor layout $(B, N, D)$. Variable-length (varlen) inputs are not supported due to 5D indexing in the triplet mask.

## Configuration Options

- `model: CANDY`: Specifies the model architecture. Inherits all [Particle Transformer](particle_transformer.md) options.
- `rank3: dict[str, Any]`: Rank-3 attention configuration.
    - `enabled: bool`: Master switch, by default `false`.
    - `num_blocks: int`: Number of `HigherOrderAttentionBlock` layers, by default `1`.
    - `scoring: str`: Scoring function - `"hadamard"`, `"esp"`, `"strassen"`, or `"sum_of_dets"`, by default `"esp"`.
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
- `routing: dict[str, Any] | null`: $p_{\mathrm{T}}$-hard routing configuration, by default `null`.
    - `rank3_k: int`: Number of top-$p_{\mathrm{T}}$ particles to select, by default `16`.
    - `gate_init_bias: float`: Scatter-back gate initial bias, by default `-3.0`.

!!! note "Computational Considerations"
    Rank-3 attention scales as $O(N^3)$ in the number of particles. With $p_{\mathrm{T}}$-hard routing this reduces to $O(k^3)$ where $k$ is the number of selected particles. For typical HEP events with $N \sim 20\text{-}30$ particles and `rank3_k: 16`, this is tractable on modern GPUs. Enable `gradient_checkpointing` for training with larger $N$ or more rank-3 blocks.

!!! info "Initialisation Constants"

    | Constant | Value | Rationale |
    |----------|-------|-----------|
    | $W_{\text{had}}$ gain | $1/\sqrt{d}$ | Match activation variance under Xavier |
    | $s_{\text{had}}$ (ESP) | $\sqrt{2/d}$ | Equalise Hadamard vs sum term magnitude at init |
    | $\lambda_2$ | 0 | Pairwise bias inactive at init to avoid fighting rank-2 |
    | $\lambda_3$ | 0.1 | Triplet bias starts mildly active |
    | Gate bias (particle) | $-1.5$ | $\sigma(-1.5) \approx 0.18$ - rank-3 contribution starts small |
    | Gate bias (routing) | $-3.0$ | $\sigma(-3.0) \approx 0.05$ - scatter-back starts nearly off |
    | Score clamp $C$ | 15.0 | Prevents `exp()` overflow in bf16 |
    | Wedge rescale | $\sqrt{d}$ | Normalised vectors have $O(1/\sqrt{d})$ component variance |
    | Sum-of-dets extra scale | $1/\sqrt{d}$ | Raw score variance is $O(d^3)$ before normalisation |
