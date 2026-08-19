# CANDY Config

Set `model: CANDY` in `backbone_config`.

!!! Note "Rank-3 Attention"
    CANDY inherits all [Particle Transformer](particle_transformer.md) config fields and adds `backbone.particle_attention.rank3` for the rank-3 attention blocks.

## `backbone.particle_attention.rank3`

| Key | Default | Description |
|-----|---------|-------------|
| `enabled` | `false` | Master switch for rank-3 attention. |
| `layers` | (required) | List of encoder layer indices to replace with rank-3 blocks (e.g. `[4, 5]`). |
| `scoring` | `esp` | Scoring function. One of `esp`, `hadamard`, `strassen`, `sum_of_dets`. |
| `value_mode` | `minimal` | `minimal` marginalises over $(j,k)$ pairs ($O(N^2)$ memory). `rich` uses an MLP to combine value pairs. |
| `mixing` | `gated_residual` | How rank-2 and rank-3 outputs are combined. `gated_residual` adds a learned gate; `product_of_experts` sums logits before softmax. |
| `gate_init_bias` | `-1.5` | Initial sigmoid bias for the rank-3 gate ($\sigma \approx 0.18$). Use `--3.0` ($\sigma \approx 0.05$) to start rank-3 nearly off. |
| `learnable_temperature` | `false` | Per-head learnable temperature scaling on rank-3 scores. |
| `score_clamp` | `15.0` | Clamp rank-3 scores to $[-C, C]$ before softmax to prevent overflow in bf16. Raise for `sum_of_dets`. |
| `separate_rank3_keys` | `false` | Use a separate key projection for rank-3 (vs. sharing with rank-2). |
| `lazy_init_scale` | `0.0` | Std for near-zero output projection init. `0.01` damps rank-3 output at the start. |
| `gradient_checkpointing` | `false` | Recompute rank-3 intermediates on backward (~30% overhead, ~60% memory saving). |

## Triplet Physics Bias

| Key | Default | Description |
|-----|---------|-------------|
| `triplet_bias` | `true` | Compute physics kinematic features for all triplets and embed them as attention bias. |
| `triplet_bias_dim` | `64` | Hidden dimension of the triplet bias MLP. |
| `triplet_bias_quantities` | `[ln_m_ijk, dalitz_1, dalitz_2]` | Which kinematic features to compute. Available: `ln_m_ijk`, `dalitz_1`, `dalitz_2`, `stp`, `helicity_angle`. |
| `use_linear_embedder` | `false` | Use a `nn.Linear`-based embedder (~20% faster than the default Conv1d). |

## $p_{\mathrm{T}}$-Hard Routing

| Key | Default | Description |
|-----|---------|-------------|
| `routing.enabled` | `false` | Enable $p_{\mathrm{T}}$-hard routing to reduce $O(N^3)$ to $O(k^3)$. |
| `routing.rank3_k` | `8` | Number of highest-$p_{\mathrm{T}}$ particles to select for rank-3. |
| `routing.gate_init_bias` | `-3.0` | Scatter-back gate initial bias ($\sigma \approx 0.05$ - nearly off at init). |

## Rank-3 Class Attention

| Key | Default | Description |
|-----|---------|-------------|
| `class_attention` | `false` | Enable rank-3 class attention: CLS queries all particle pairs ($O(N^2)$) instead of individual particles. |
| `class_value_mode` | `minimal` | Value mode for the rank-3 class attention block. |
