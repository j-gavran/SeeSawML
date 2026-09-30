# `backbone_config`

Used by: `train`, `validate`, `test`, `onnx-export`, `closure`.

## `checkpoint`

| Key | Default | Description |
|-----|---------|-------------|
| `save_path` | `$ANALYSIS_ML_MODELS_DIR/checkpoints/<run_name>` | Directory where checkpoints are saved. |
| `load` | `null` | Filename of the `.ckpt` to load, relative to `save_path` (or absolute path). |
| `continue_training` | `false` | `true` resumes optimizer, scheduler, and step count. `false` loads weights only and starts a fresh run. |
| `resume_if_exists` | `false` | `true` starts fresh instead of erroring when `load` is missing on disk (idempotent resume). Set automatically by [`seesawml slurm --n-resubmit`](../start/slurm.md#self-resubmitting-chains) so the first chain link starts fresh and later links resume. |

## `pretrained`

Start a new run with the weights of another run's checkpoint. The model is built from the current config, the listed parts are copied from the pretrained checkpoint, and a new run starts (fresh optimizer, scheduler, and step count). Use it to finetune: a transformer trained on one dataset keeps its attention encoder and pooling while the input embedders and the heads of the new dataset start from scratch. Use it with [`training.finetune`](training.md#trainingfinetune) to hold the copied parts still at first. The architecture of the copied parts is read from the checkpoint.

| Key | Default | Description |
|-----|---------|-------------|
| `path` | (required) | Absolute path of the pretrained `.ckpt`. |
| `transfer` | `[]` | Top-level blocks of the model to copy: `main_encoder`, `pool`, `query_combiner`, `pairwise_embedder`, `token_conditioning`, `heads`, `composer`. Every tensor of a listed block must exist with the same shape on both sides. Everything not listed keeps its fresh initialisation. |
| `embedder_map` | `{}` | Reuse a pretrained embedder for a modality of this run: e.g. `jet: {from: events, fields: {jet_e: jet_energy}}` gives the `jet` embedder the weights of the pretrained `events` embedder. Fields are matched by name, `fields` renames the ones that differ (`jet_e` takes `jet_energy`), and a field the pretrained embedder does not have starts fresh. The fuser settings (`per_field_norm`, `per_field_weight`, `fuse_norm_type`, `field_fuser`, `skip_embedder`) come from the checkpoint too, the field list stays yours. The short form `jet: events` renames nothing. |

!!! warning "Two blocks change their meaning with the data"
    `token_conditioning` can only be transferred when the current run declares exactly the pretrained embedders in the same order: its rows are the modality ids, which are the declaration order. `pairwise_embedder` can only be transferred when the pairwise channels are the same. For a new dataset leave both out of `transfer`: copy the rows you want through `embedder_map`, and let the pair bias start from zero with [`pairwise_embedder.zero_init_head`](particle_transformer.md#pairwise-embedder).

!!! example "A jet tagger encoder on an event classifier"
    The JetClass model embeds constituents (`part`) and one jet-level token (`events`). The event-level run embeds jets, leptons, and MET. The jet-level embedder of the pretrained model is what an event-level jet needs, the constituent one is not.
    ```yaml
    pretrained:
      path: /path/to/jetclass.ckpt
      transfer: [main_encoder, pool, query_combiner]
      embedder_map:
        jet: {from: events, fields: {jet_e: jet_energy}}
    ```

`pretrained` and `checkpoint.load` together stop the run, unless `continue_training: true` resumes a finetune run (the transfer is then not applied again, which is what a [self-resubmitting chain](../start/slurm.md#self-resubmitting-chains) needs).
## `backbone`

| Key | Default | Description |
|-----|---------|-------------|
| `model` | (required) | Backbone class. One of `DNN`, `DeepSets`, `ParticleTransformer`, `CANDY`. |
| `source_conditioning_mode` | `additive` | How the source ID is mixed into token features. `additive` adds a learned per-source vector. `null` disables. |
| `compile` | `true` | Wrap the backbone with `torch.compile`. |
| `compile_kwargs` | - | Arguments passed to `torch.compile`. See below. |
| `recompile_limit` | `8` | Maximum number of times recompilation is allowed. |

!!! tip "Full graph and dynamic settings"
    For a dense `ParticleTransformer`, set `compile_kwargs.fullgraph=true` and `compile_kwargs.dynamic=true`. For `DeepSets`, set `compile_kwargs.fullgraph=true` and `compile_kwargs.dynamic=false` to get the best performance.

    On the varlen layout the builder forces `dynamic=true` (with a warning) whatever the config says. The `triton` attention kernel is a custom op that stays inside the compiled graph, so `fullgraph=true` works with it and the whole step is one graph. The other varlen backends run outside the graph, so the builder forces `fullgraph=false` for them.

    For more information on `torch.compile`, see [PyTorch compile](https://docs.pytorch.org/docs/stable/generated/torch.compile.html).

### `backbone.pooling`

| Key | Default | Description |
|-----|---------|-------------|
| `kind` | `class` | `class` reads one side-token group after the backbone and builds no pooling module. By default that is a CLS token with a class-attention tail (from [arxiv:2103.17239](https://arxiv.org/abs/2103.17239)); with `group` it is any group the [stream fuser](features.md#stream_fuser) prepended onto the main stream, which is the global-token readout described below. `cross` uses learnable cross-attention queries. |
| `group` | `cls` | Which side-token group `kind: class` reads. The group's tokens are averaged, so a one-token group is read as is. Only `kind: class` may set it. |
| `mode` | `shared` | How the cross-attention queries feed the task heads. `shared` produces one pooled vector for all heads. `per_task` gives each head its own single query. `multi_query` gives each head its own block of `n_queries` queries, combined into one richer vector. `per_task` and `multi_query` require `kind: cross`. |
| `n_queries` | `4` | The number of pooling queries for each task. The minimum value is `1`. Use this key only with `mode: multi_query`. |
| `combine` | `concat` | How the model merges the `n_queries` views of a task into one vector. `concat` puts the views in one row, then projects them with a learned linear layer. `mean` calculates the average of the views and adds no parameters. Use this key only with `mode: multi_query`. |
| `query_dropout` | `0.0` | The probability to set each query view to zero before the combiner. This keeps all the queries in use. Use this key only with `mode: multi_query`. |

!!! warning "Do not keep the multi-query keys with a different mode"
    The keys `n_queries`, `combine`, and `query_dropout` are permitted only with `mode: multi_query`. If you set one of these keys with a different mode, the run stops with an error. Remove these keys when you change the mode.

!!! note "Short form of the pooling block"
    Write `pooling: cross` in place of `pooling: {kind: cross}`. The other keys keep their default values.

!!! warning "Cross pooling replaces the CLS token"
    `kind: cross` and a CLS token are not compatible. Set `add_cls: false` in the [composer](features.md#composer) when you use `kind: cross`. If the composer makes a CLS token, the run stops with an error.

!!! warning "The class-attention tail is dense-only"
    The class-attention tail is not supported on the varlen layout - a varlen source with `kind: class` and configured class-attention groups raises at the first forward. The global-token readout below has no tail, so it runs on both layouts.

!!! note "The global-token readout"
    Give the [stream fuser](features.md#stream_fuser) a `pre_backbone_groups` entry and point `group` at it. That token is placed at the front of the main stream, so it attends with every particle in every encoder layer, and `kind: class` then reads it straight out with no pooling module and no class-attention tail. The global token gathers the event during the backbone rather than in one pooling step afterwards, so it costs no extra parameters.

    ```yaml
    # features config
    composer:
      add_cls: true
    stream_fuser:
      pre_backbone_groups: [events, cls]
      class_attn_groups: []

    # backbone config
    backbone:
      pooling:
        kind: class
        mode: shared
        group: cls
    ```

    A config deriving from one that pools with `mode: multi_query` has to unset the cross-pool keys, since they are only valid with that mode. Set `n_queries`, `combine` and `query_dropout` to `null` and they count as absent.

!!! note "Choosing a pooling mode"
    `shared` is the simplest readout and a good default (used with CLS token). `multi_query` keeps one combined vector per head but lets the pool attend with several queries, so it can gather more of the event before the head sees it. With a single task it is one richer shared readout. With several tasks each head gets its own `n_queries` queries, so the pool allocates `n_tasks * n_queries` queries in total. Use `per_task` when the tasks are very different and each needs its own single-query view.

    The pooling queries are initialized orthogonally so they start distinct rather than as twins. To keep every query useful with `combine: concat`, set a small `query_dropout` (e.g. `0.1`) so no single query can do all the work while the others feed the projection noise.

### `backbone.attention`

| Key | Default | Description |
|-----|---------|-------------|
| `embedding_dim` | `64` | Width of each attention layer. |
| `heads` | `8` | Number of attention heads. |
| `dim_head` | `8` | Dimension per head. |
| `attn_dropout` | `0.0` | Dropout on attention weights. The value must be in `[0.0, 1.0)`. |
| `ff_hidden_mult` | `4` | FFN hidden width as a multiple of `embedding_dim`. |
| `ff_dropout` | `0.1` | Dropout inside FFN blocks. |
| `ff_block_variant` | `SwiGLU` | FFN activation. One of `SwiGLU`, `GeGLU`, `GELU`, `ReLU`. |
| `norm_type` | `RMSNorm` | Pre-norm type. One of `RMSNorm`, `LayerNorm`, `null`. `null` removes the pre-norm. |
| `qk_norm_type` | `RMSNorm` | Per-head QK normalization. One of `RMSNorm`, `LayerNorm`, `null`. Adapted from [arxiv:2302.05442](https://arxiv.org/abs/2302.05442). |
| `gated` | `false` | Elementwise sigmoid gate on the attention output. Each head's SDPA output is multiplied by `sigmoid(x W_g)` computed from the pre-normed query-side input, so a token can scale down (or shut off) what attention writes into its residual stream. Adds one `dim x inner_dim` linear per layer. Adapted from [arxiv:2505.06708](https://arxiv.org/abs/2505.06708). |
| `talking_heads` | `false` | Mix the attention scores across the heads before and after the softmax. Two learned `heads x heads` layers do the mix. Use this key only on the dense layout, and only with `sdp_backend: null`. Adapted from [arxiv:2003.02436](https://arxiv.org/abs/2003.02436). |
| `drop_path_rate` | `0.0` | Stochastic depth drop probability, linearly scaled across layers. Adapted from [arxiv:2012.12877](https://arxiv.org/abs/2012.12877) (DeiT) and [arxiv:2103.17239](https://arxiv.org/abs/2103.17239) (CaiT). |
| `drop_path_rates` | `null` | One drop probability for each layer, as a list. This list replaces the linear schedule of `drop_path_rate`. The number of values must be equal to `depth`. |
| `first_attn_no_residual` | `false` | Remove residual on the first attention block. Can help with convergence at high depth. |
| `first_attn_no_layernorm` | `false` | Remove the pre-norm on the first attention block. The first block then reads the embedded tokens without a normalization step. |
| `gradient_checkpointing` | `false` | Recompute activations on backward pass (~30% overhead, ~60% memory saving). See [PyTorch checkpointing](https://docs.pytorch.org/docs/stable/checkpoint.html). |
| `varlen_backend` | `triton` | Attention kernel for the varlen layout. See [varlen_backend](#backboneattentionvarlen_backend). |
| `sdp_backend` | `null` | SDPA kernel selection for the dense layout. See [sdp_backend](#backboneattentionsdp_backend). `null` uses the manual einsum attention, which is faster at small sequence lengths. |

### `backbone.attention.varlen_backend`

Only read when the source uses `collate.layout: varlen`. Exactly one kernel runs - there is no fallback and no auto-switching.

| Value | Kernel | Notes |
|-------|--------|-------|
| `triton` | In-house flash-bias Triton kernel | The default. **The only backend with pairwise-bias support**. Bit-deterministic backward, any dtype, accepts zero-length samples. Fast for small sequence lengths (up to 128). |
| `kernels` | Tri Dao's FlashAttention-2, prebuilt from the Hugging Face Hub via the `kernels` package | fp16/bf16 only. No nested-tensor wrapping. |
| `flash` | SDPA FlashAttention on nested jagged tensors | fp16/bf16 only, rejects zero-length samples. |
| `mem_efficient` | SDPA memory-efficient kernel | Also takes fp32, rejects zero-length samples. |
| `cudnn` | SDPA cuDNN kernel | See the warning below. |
| `math` | SDPA composite reference | Any dtype and lengths, slow. |

!!! warning "cuDNN hangs on nested tensors"
    `cudnn` hangs (it does not error) on nested jagged tensors with an RTX 4090. Verify it works on your torch and GPU combination before pinning it - a hung kernel freezes the training job silently.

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
| `source_id` | `null` | The source ID that the wrapper sets on all inference events. `null` reads the ID of `source_name` from the model. If you set this key and the model has an ID for the same name, the two values must agree. If they do not agree, the run stops with an error. |
| `task` | (required) | Must match a `name` in `tasks_config.tasks`. |
| `num_classes` | `null` | Number of output classes. Set `null` for raw logits (closure), set `N` to bake softmax into the ONNX graph. |
| `ml_mass` | `null` | Parametric mass hypothesis in GeV. `null` disables mass parametrization. |
| `modality_overrides` | `{}` | Changes to the ONNX inputs of the particle modalities. See [modality overrides](#inferencemodality_overrides). |
| `weight_task` | `null` | The name of a weight regression task. The graph then multiplies the classifier output by the conditional mean weight of the task. See [composed posterior](inference.md#composed-posterior). |
| `composition_eps` | `1.0e-4` | The floor factor for the conditional mean weight. The value must be more than `0.0`. The model reads this key only with `weight_task`. See [composed posterior](inference.md#composed-posterior). |
| `constant_wbar` | `false` | Use one constant weight for each class in place of the learned conditional mean weight. Set `weight_task` also. If you do not set `weight_task`, the run stops with an error. See [composed posterior](inference.md#composed-posterior). |

### `inference.modality_overrides`

Each key is the name of a particle embedder in `features_config.embedders`. An entry for an event embedder, or for a name that is not an embedder, stops the run with an error.

| Key | Default | Description |
|-----|---------|-------------|
| `onnx_input` | `null` | The name of the ONNX input tensor for this modality. `null` gives the name `X_<modality>`. Set this key when the C++ side expects a different name, for example `X_jets` for the modality `jet`. |
| `valid_type_field` | `null` | The name of the column that holds the object type, for example `jet_type`. The graph makes the valid mask from this column. Set `valid_type_values` also. |
| `valid_type_values` | `null` | The list of type values that the graph keeps as valid objects. Set `valid_type_field` also. |

!!! warning "Set the two type keys together"
    Set `valid_type_field` and `valid_type_values` together, or omit both keys. One key without the other stops the run with an error. If you omit both keys, the last column of the input tensor is a boolean mask of the valid objects.
