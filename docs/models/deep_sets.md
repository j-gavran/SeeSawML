# Deep Sets

The Deep Sets backbone handles set-structured data where the order of elements does not matter. This makes it well-suited for particle physics events represented as sets of particles.

The model is permutation-invariant: the same result regardless of how particles are ordered in the input. It implements the classical $\rho(\Sigma(\phi(x_i)))$ factorisation:

1. **Phi encoder** $\phi$ - a per-token MLP stack applied independently to each set element. No cross-token mixing, so set equivariance is preserved throughout.
2. **Pooling** $\Sigma$ - collapses the per-token representations to a single per-event vector. Four modes are supported: mean, sum, max, and attention.
3. **Rho decoder** $\rho$ - a post-pool MLP that maps the pooled vector to a shared representation consumed by all per-task heads.

### SetNorm

`norm_type: SetNorm` is a set-equivariant normalisation that subtracts the masked set mean before normalising. Unlike `LayerNorm` (which normalises per token) or `RMSNorm` (which normalises per token without centering), `SetNorm` centres tokens relative to their set context while remaining equivariant.

Use `SetNorm` only with `set_pooling: max` or `attention`. The last norm comes before the pool and subtracts the mean of each event, so a mean or sum pool would give every event the same vector. The model stops with an error for these two pools.

### Attention Pooling

When `set_pooling: attention`, an `AttentionPooling` module replaces scalar pooling with a cross-attention readout. A set of learned query vectors attends over the phi-encoded tokens, producing a per-event summary that can focus on different parts of the set. Three modes are available via `pooling_config.mode`:

- `"shared"` - one query vector shared across all tasks. Output shape: `(B, D)`.
- `"per_task"` - one query per task. Output shape: `(B, num_tasks, D)`. Each task head receives its own slice.
- `"multi_query"` - a block of `n_queries` queries per task, each block combined into one vector by the `combine` strategy (`concat` or `mean`). Output shape: `(B, num_tasks, D)`. With a single task this is one richer shared readout.

## References

- [arxiv:1703.06114](https://arxiv.org/abs/1703.06114)
- [arxiv:2206.11925](https://arxiv.org/abs/2206.11925)
