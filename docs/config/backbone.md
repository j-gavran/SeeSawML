# `backbone_config`

Used by: `train`, `validate`, `test`, `onnx-export`, `closure`.

## `checkpoint`

| Key | Default | Description |
|-----|---------|-------------|
| `save_path` | `$ANALYSIS_ML_MODELS_DIR/checkpoints/<run_name>` | Directory where checkpoints are saved. |
| `load` | `null` | Filename of the `.ckpt` to load, relative to `save_path` (or absolute path). |
| `continue_training` | `false` | `true` resumes optimizer, scheduler, and step count. `false` loads weights only and starts a fresh run. |
| `resume_if_exists` | `false` | `true` starts fresh instead of erroring when `load` is missing on disk (idempotent resume). Set automatically by [`seesawml slurm --n-resubmit`](../start/slurm.md#self-resubmitting-chains) so the first chain link starts fresh and later links resume. |

## `backbone`

| Key | Default | Description |
|-----|---------|-------------|
| `model` | (required) | Backbone class. One of `ParticleTransformer`, `CANDY`, `DeepSets`. |
| `source_conditioning_mode` | `additive` | How the source ID is mixed into token features. `additive` adds a learned per-source vector. `film` applies learned (gamma, beta) FiLM modulation. `null` disables. |
| `compile` | `true` | Wrap the backbone with `torch.compile`. |
| `compile_kwargs` | - | Arguments passed to `torch.compile`. See below. |

!!! tip "Full graph and dynamic settings"
    For a dense `ParticleTransformer`, set `compile_kwargs.fullgraph=true` and `compile_kwargs.dynamic=true`. For `DeepSets`, set `compile_kwargs.fullgraph=true` and `compile_kwargs.dynamic=false` to get the best performance.

    On the varlen layout the attention kernel runs outside the compiled graph, so the builder forces `fullgraph=false` and `dynamic=true` (with a warning) whatever the config says.

### `backbone.pooling`

| Key | Default | Description |
|-----|---------|-------------|
| `kind` | `class` | `class` uses a CLS token with class-attention tail. `cross` uses learnable cross-attention queries. |
| `mode` | `shared` | How the cross-attention queries feed the task heads. `shared` produces one pooled vector for all heads. `per_task` gives each head its own single query. `multi_query` gives each head its own block of `n_queries` queries, combined into one richer vector. `per_task` and `multi_query` require `kind: cross`. |
| `n_queries` | `4` | Number of pooling queries per task. Only read when `mode: multi_query`. |
| `combine` | `concat` | How a task's `n_queries` views are merged into one vector. Only read when `mode: multi_query`. `concat` flattens the views and projects back with a learned linear layer. `mean` averages them with no extra parameters. |
| `query_dropout` | `0.0` | Probability of zeroing each query view before the combiner during training. Stops one query from doing all the work while the rest feed the combiner noise. Off at eval. Only read when `mode: multi_query`. |

!!! warning "Class pooling is dense-only"
    The class-attention tail is not supported on the varlen layout - a varlen source with `kind: class` and configured class-attention groups raises at the first forward. Use `kind: cross` for varlen models.

!!! note "Choosing a pooling mode"
    `shared` is the simplest readout and a good default (used with CLS token). `multi_query` keeps one combined vector per head but lets the pool attend with several queries, so it can gather more of the event before the head sees it. With a single task it is one richer shared readout. With several tasks each head gets its own `n_queries` queries, so the pool allocates `n_tasks * n_queries` queries in total. Use `per_task` when the tasks are very different and each needs its own single-query view.

    The pooling queries are initialized orthogonally so they start distinct rather than as twins. To keep every query useful with `combine: concat`, set a small `query_dropout` (e.g. `0.1`) so no single query can do all the work while the others feed the projection noise.

### `backbone.attention`

| Key | Default | Description |
|-----|---------|-------------|
| `embedding_dim` | (required) | Width of each attention layer. |
| `heads` | - | Number of attention heads. |
| `dim_head` | - | Dimension per head. |
| `attn_dropout` | `0.0` | Dropout on attention weights. |
| `ff_hidden_mult` | `4` | FFN hidden width as a multiple of `embedding_dim`. |
| `ff_dropout` | `0.0` | Dropout inside FFN blocks. |
| `ff_block_variant` | `SwiGLU` | FFN activation. One of `SwiGLU`, `GeGLU`, `GELU`, `ReLU`. |
| `norm_type` | `RMSNorm` | Pre-norm type. One of `RMSNorm`, `LayerNorm`. |
| `qk_norm_type` | `RMSNorm` | Per-head QK normalization. One of `RMSNorm`, `LayerNorm`, `null`. |
| `gated` | `false` | Elementwise sigmoid gate on the attention output. Each head's SDPA output is multiplied by `sigmoid(x W_g)` computed from the pre-normed query-side input, so a token can scale down (or shut off) what attention writes into its residual stream. Adds one `dim x inner_dim` linear per layer. |
| `drop_path_rate` | `0.0` | Stochastic depth drop probability, linearly scaled across layers. |
| `first_attn_no_residual` | `false` | Remove residual on the first attention block. Can help with convergence at high depth. |
| `gradient_checkpointing` | `false` | Recompute activations on backward pass (~30% overhead, ~60% memory saving). |
| `varlen_backend` | `triton` | Attention kernel for the varlen layout. See [varlen_backend](#backboneattentionvarlen_backend). |
| `sdp_backend` | `null` | SDPA kernel selection for the dense layout. See [sdp_backend](#backboneattentionsdp_backend). `null` uses the manual einsum attention, which is faster at small sequence lengths. |

### `backbone.attention.varlen_backend`

Only read when the source uses `collate.layout: varlen`. Exactly one kernel runs - there is no fallback and no auto-switching. An input the pinned kernel cannot handle raises instead of silently switching kernels.

| Value | Kernel | Notes |
|-------|--------|-------|
| `triton` | In-house flash-bias Triton kernel | The default. The only backend with pairwise-bias support. Bit-deterministic backward, any dtype, accepts zero-length samples. |
| `kernels` | Tri Dao's FlashAttention-2, prebuilt from the Hugging Face Hub via the `kernels` package | fp16/bf16 only. No nested-tensor wrapping on the hot path. |
| `flash` | Stock SDPA FlashAttention on nested jagged tensors | fp16/bf16 only, rejects zero-length samples. |
| `mem_efficient` | Stock SDPA memory-efficient kernel | Also takes fp32, rejects zero-length samples. |
| `cudnn` | Stock SDPA cuDNN kernel | See the warning below. |
| `math` | Stock SDPA composite reference | Any dtype and lengths, slow. |

!!! warning "cuDNN hangs on nested tensors"
    `cudnn` hangs (it does not error) on nested jagged tensors on torch 2.12 with an RTX 4090. Verify it works on your torch and GPU combination before pinning it - a hung kernel freezes the training job silently.

!!! note "The pairwise bias needs triton"
    Every backend except `triton` is bias-free. A `ParticleTransformer` with `particle_attention` configured raises on the varlen layout unless `varlen_backend: triton`.

### `backbone.attention.sdp_backend`

Only read on the dense layout (`collate.layout: padding`). Selects which SDPA kernels PyTorch may use. With `sdp_backend: null`, or with every key `false`, the manual einsum attention runs instead - at the small sequence lengths typical for event data this is often faster than the fused kernels.

| Key | Default | Description |
|-----|---------|-------------|
| `enable_cudnn` | `false` | cuDNN attention kernel. |
| `enable_mem_efficient` | `false` | Memory-efficient attention (xFormers). |
| `enable_flash` | `false` | Flash Attention. Not compatible with pairwise bias - leave `false` for ParticleTransformer. |
| `enable_math` | `false` | PyTorch C++ math kernel. |

## `inference`

Used by `seesawml closure` and `seesawml onnx-export`.

| Key | Default | Description |
|-----|---------|-------------|
| `source_name` | (required) | Must match a `name` in `dataset_config.sources`. |
| `task` | (required) | Must match a `name` in `tasks_config.tasks`. |
| `num_classes` | (required) | Number of output classes. Set `null` for raw logits (closure); set `N` to bake softmax into the ONNX graph. |
| `ml_mass` | `null` | Parametric mass hypothesis in GeV. `null` disables mass parametrization. |
