# `backbone_config`

Used by: `train`, `validate`, `test`, `onnx-export`, `plot`.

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
| `transfer` | `[]` | Top-level blocks of the model to copy: `main_encoder`, `stream_fuser`, `pool`, `query_combiner`, `pairwise_embedder`, `token_conditioning`, `composer_projection`, `heads`, `composer`. `composer.cls` copies the class token alone. Every tensor of a listed block must exist with the same shape on both sides. Everything not listed keeps its fresh initialisation. A model whose composer is narrower than the backbone has a `composer_projection`, copy it together with the embedders. |
| `embedder_map` | `{}` | Reuse a pretrained embedder for a modality of this run: e.g. `jet: {from: events, fields: {jet_e: jet_energy}}` gives the `jet` embedder the weights of the pretrained `events` embedder. Fields are matched by name, `fields` renames the ones that differ (`jet_e` takes `jet_energy`), and a field the pretrained embedder does not have starts fresh. What was fitted to the data is not copied: a `quantile_piecewise` field uses the bins of this run, with the same `quantile_bins` as in the pretrained run, and the table of a `categorical` field is copied category by category, so a new category starts fresh. The fuser settings (`per_field_norm`, `per_field_weight`, `fuse_norm_type`, `field_fuser`, `skip_embedder`) come from the checkpoint too, the field list stays yours. The short form `jet: events` renames nothing. |

!!! warning "Three blocks change their meaning with the data"
    `token_conditioning` can only be transferred when the current run declares exactly the pretrained embedders in the same order: its rows are the modality ids, which are the declaration order. `pairwise_embedder` can only be transferred when the pairwise channels are the same. `composer` brings the scalers and the quantile bins of the pretrained sources along, so it needs the same source names and the same categories, and the ones fitted for this run are not used. For a new dataset leave all three out of `transfer`: copy the embedders and their modality rows through `embedder_map`, the class token with `composer.cls`, and let the pair bias start from zero with [`pairwise_embedder.zero_init_head`](particle_transformer.md#pairwise-embedder).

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
| `model` | (required) | Backbone class. One of `DNN`, `DeepSets`, `ParticleTransformer`. |
| `source_conditioning_mode` | `additive` | How the source ID is mixed into token features. `additive` adds a learned per-source vector. `null` disables. |
| `compile` | `false` | Compile the backbone with `torch.compile`, and in training the losses with it. |
| `compile_kwargs` | - | Arguments passed to `torch.compile`. See below. |
| `recompile_limit` | `8` | Maximum number of times recompilation is allowed. |

!!! tip "Full graph and dynamic settings"
    For `ParticleTransformer` and `DeepSets`, set `compile_kwargs.fullgraph=true` and `compile_kwargs.dynamic=true`. Both read packed objects. With `dynamic=false`, the model would compile again for every new batch size, up to the `recompile_limit`, so the builder overrides it with a warning. A training has a few sizes, but the batches of the plots can have any. A `DNN` reads flat fields only and takes the `compile_kwargs` as they are.

    The `triton` attention kernel is a custom op that stays inside the compiled graph, so `fullgraph=true` works with it and the whole step is one graph. Of the other backends only `math` does the same: for the rest the builder forces `fullgraph=false`.

    In training, one call of this graph runs the model and the losses on the batches of all sources. Each call takes Python some milliseconds, forward and backward, so a call per source would keep the GPU waiting. The `ParticleTransformer` embeds each source on its own and then takes all their events through its layers in one pass, which also takes the GPU less time and compiles faster. Validation, test and plots call the model once per source.

    For more information on `torch.compile`, see [PyTorch compile](https://docs.pytorch.org/docs/stable/generated/torch.compile.html).

!!! tip "CUDA graphs"
    A step of a small network launches thousands of short kernels, and the GPU then waits for Python. `compile_kwargs.mode=reduce-overhead` records the network as CUDA graphs and launches each as a whole.

    A CUDA graph has fixed sizes, which the [filler rows](#filler-rows) give. It needs the `triton` kernels. With another `varlen_backend`, the builder drops the mode with a warning. The inference server of the plots compiles without it, because its batches have any number of events.

### Filler rows

The objects of a batch are packed event after event. In a training, the dataloader adds filler rows after the last event, so all batches of a source have the same sizes. With 4096 events these are about 6% of the pack, with fewer events more. For piles, it takes the sizes from the objects per event of about eight piles of the source, before the first batch. For other files the sizes grow in the first steps, and a compiled model is slow each time. The filler starts at the row `cu_seqlens[-1]`. No attention kernel reads it, and it changes no output and no gradient. SeeSawML switches it on by itself, with the option `fill` of the F9Columnar collate.

A backbone, a task or a tracker of your own must leave these rows out of whatever it sums or averages over the objects. `real_rows` and `pad_sequences` in `seesawml.utils.varlen_ops` do this. For CUDA graphs, a backbone or a loss must also not read values back from the GPU, such as with `.item()` or `.tolist()`.

### `backbone.pooling`

| Key | Default | Description |
|-----|---------|-------------|
| `kind` | `class` | `class` reads one side-token group after the backbone and builds no pooling module. By default that is a CLS token with a class-attention tail (from [arxiv:2103.17239](https://arxiv.org/abs/2103.17239)); with `group` it is any group the [stream fuser](features.md#stream_fuser) prepended onto the main stream, which is the global-token readout described below. The stream fuser must have the group in `pre_backbone_groups` or `class_attn_groups`, because the group sees the particles only there. If not, the run stops with an error. `cross` uses learnable cross-attention queries. |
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
| `attn_dropout` | `0.0` | Dropout on the output of the attention, before the gate and the projection. The varlen kernels have no dropout on the attention weights. The value must be in `[0.0, 1.0]`. |
| `ff_hidden_mult` | `4` | FFN hidden width as a multiple of `embedding_dim`. |
| `ff_dropout` | `0.1` | Dropout inside FFN blocks. |
| `ff_block_variant` | `SwiGLU` | FFN activation. One of `SwiGLU`, `GeGLU`, `GELU`, `ReLU`. |
| `norm_type` | `RMSNorm` | Pre-norm type. One of `RMSNorm`, `LayerNorm`, `null`. `null` removes the pre-norm. |
| `qk_norm_type` | `RMSNorm` | Per-head QK normalization. One of `RMSNorm`, `LayerNorm`, `null`. Adapted from [arxiv:2302.05442](https://arxiv.org/abs/2302.05442). |
| `gated` | `false` | Elementwise sigmoid gate on the attention output. Each head's SDPA output is multiplied by `sigmoid(x W_g)` computed from the pre-normed query-side input, so a token can scale down (or shut off) what attention writes into its residual stream. Adds one `dim x inner_dim` linear per layer. Adapted from [arxiv:2505.06708](https://arxiv.org/abs/2505.06708). |
| `talking_heads` | `false` | Mix the attention scores across the heads before and after the softmax. Two learned `heads x heads` layers do the mix. Only the `DeepSets` attention pool can use this key, with `sdp_backend: null`. `ParticleTransformer` stops with an error, because no varlen kernel can mix the heads. Adapted from [arxiv:2003.02436](https://arxiv.org/abs/2003.02436). |
| `drop_path_rate` | `0.0` | Stochastic depth drop probability, linearly scaled across layers. Adapted from [arxiv:2012.12877](https://arxiv.org/abs/2012.12877) (DeiT) and [arxiv:2103.17239](https://arxiv.org/abs/2103.17239) (CaiT). |
| `drop_path_rates` | `null` | One drop probability for each layer, as a list. This list replaces the linear schedule of `drop_path_rate`. The number of values must be equal to `depth`. |
| `first_attn_no_residual` | `false` | Remove residual on the first attention block. Can help with convergence at high depth. |
| `first_attn_no_layernorm` | `false` | Remove the pre-norm on the first attention block. The first block then reads the embedded tokens without a normalization step. |
| `gradient_checkpointing` | `false` | Recompute activations on backward pass (~30% overhead, ~60% memory saving). See [PyTorch checkpointing](https://docs.pytorch.org/docs/stable/checkpoint.html). |
| `varlen_backend` | `triton` | Attention kernel of the `ParticleTransformer`. See [varlen_backend](#backboneattentionvarlen_backend). |
| `sdp_backend` | `null` | SDPA kernels of the `DeepSets` attention pool. See [sdp_backend](#backboneattentionsdp_backend). |

### `backbone.attention.varlen_backend`

The attention kernel of the `ParticleTransformer` encoder and of its cross-attention pool. The class-attention tail has its own [`varlen_backend`](features.md#class-attention-block). On CUDA exactly one kernel runs - there is no fallback and no auto-switching. Off CUDA, such as on a CPU or in the ONNX export, every backend runs the `math` kernel, as no other kernel runs there.

| Value | Kernel | Notes |
|-------|--------|-------|
| `triton` | In-house flash-bias Triton kernel | The default. One of the two backends with pairwise-bias support, with `math`. Bit-deterministic backward, any dtype, accepts zero-length samples. Fast for small sequence lengths (up to 128). |
| `kernels` | Tri Dao's FlashAttention-2, prebuilt from the Hugging Face Hub via the `kernels` package | fp16/bf16 only. No nested-tensor wrapping. |
| `flash` | SDPA FlashAttention on nested jagged tensors | fp16/bf16 only, rejects zero-length samples. |
| `mem_efficient` | SDPA memory-efficient kernel | Also takes fp32, rejects zero-length samples. |
| `cudnn` | SDPA cuDNN kernel | See the warning below. |
| `math` | Plain-torch reference: pads each sequence, runs SDPA with the bias, unpads | Takes the pairwise bias. Any dtype and lengths, slow. |

!!! warning "cuDNN hangs on nested tensors"
    `cudnn` hangs (it does not error) on nested jagged tensors with an RTX 4090. Verify it works on your torch and GPU combination before pinning it - a hung kernel freezes the training job silently.

!!! note "The pairwise bias needs triton or math"
    Every backend except `triton` and `math` is bias-free. A `ParticleTransformer` with `particle_attention` configured raises on CUDA unless `varlen_backend` is `triton` or `math`.

### `backbone.attention.sdp_backend`

Selects the SDPA kernels that PyTorch may use in the attention pool of `DeepSets` (`set_pooling: attention`). The `ParticleTransformer` does not read this key. With `sdp_backend: null`, or with every key `false`, plain matrix products run instead. This is often faster at the small sequence lengths of event data.

| Key | Default | Description |
|-----|---------|-------------|
| `enable_cudnn` | `false` | cuDNN attention kernel. |
| `enable_mem_efficient` | `false` | Memory-efficient attention (xFormers). |
| `enable_flash` | `false` | Flash Attention. It takes no mask, so the run stops if this is the only kernel that you enable. |
| `enable_math` | `false` | PyTorch C++ math kernel. |

## `inference`

Used by `seesawml onnx-export`.

| Key | Default | Description |
|-----|---------|-------------|
| `source_names` | (required) | The sources to export, one graph each. Each must match a `name` in `dataset_config.sources`. See [`onnx-export`](inference.md#onnx-export). |
| `source_id` | `null` | The source ID that the wrapper sets on all inference events. `null` reads the ID of each source from the model. If you set this key and the model has an ID for the same name, the two values must agree. If they do not agree, the run stops with an error. |
| `task` | (required) | The `task_name` of a task in `tasks_config.tasks`, or its `name` when it has no `task_name`. |
| `num_classes` | `null` | Number of output classes. Set `null` for raw logits, set `N` to bake softmax into the ONNX graph. |
| `ml_mass` | `null` | Parametric mass hypothesis in GeV. `null` disables mass parametrization. |
| `weight_task` | `null` | The name of a weight regression task. The graph then multiplies the classifier output by the conditional mean weight of the task. See [composed posterior](inference.md#composed-posterior). |
| `composition_eps` | `1.0e-4` | The floor factor for the conditional mean weight. The value must be more than `0.0`. The model reads this key only with `weight_task`. See [composed posterior](inference.md#composed-posterior). |
