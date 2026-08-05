# `tasks_config`

Used by: `train`, `validate`, `test`, `onnx-export`.

A task is a self-contained learning objective: it owns its own output head, its own loss, and its own metrics. The trainer combines tasks into a single objective

$$
\mathcal{L}_{\text{total}} \;=\; \sum_t \lambda_t \cdot \mathcal{L}_t
$$

where each $\mathcal{L}_t$ is computed by one entry under `tasks` below.

## Top-level

| Key | Default | Description |
|-----|---------|-------------|
| `classes` | (required if any task references `*classes`) | Ordered list of class names. Shared by classification and any signal-anchored regression task. |
| `tasks` | (required) | List of task definitions. Each entry instantiates one [`Task`](../api/models/tasks/#seesawml.models.tasks.base.Task) subclass via the `name` (or `kind`) field. |

!!! tip "YAML anchors for `classes`"
    Define `classes` once at top level under an anchor (`classes: &classes [...]`) and reference it from each task with `*classes`. This keeps the classification class list and any `signal_class_names` in `resonance_regression` consistent.

## Registered task kinds

Set `name` (or its alias `kind`) on each entry to select which task to build. The full registry:

| `name` | Class | Purpose |
|---|---|---|
| `classification` | [`ClassificationTask`](../api/models/tasks/#seesawml.models.tasks.classification.ClassificationTask) | Main supervised objective. Multiclass softmax or binary logit. |
| `energy_momentum` | [`EnergyMomentumTask`](../api/models/tasks/#seesawml.models.tasks.auxiliary.EnergyMomentumTask) | Regress per-event total visible 4-momentum. |
| `resonance_regression` | [`ResonanceRegressionTask`](../api/models/tasks/#seesawml.models.tasks.auxiliary.ResonanceRegressionTask) | Regress an invariant-mass resonance on signal events. |
| `mean_weight_regression` | [`MeanWeightRegressionTask`](../api/models/tasks/#seesawml.models.tasks.weight_regression.MeanWeightRegressionTask) | Direct regression of the class-conditional mean signed MC weight, by MSE or opt-in beta-NLL. Composes the [physical posterior at inference](inference.md#composed-posterior). |
| `mdn_weight_regression` | [`MDNWeightRegressionTask`](../api/models/tasks/#seesawml.models.tasks.weight_regression_mdn.MDNWeightRegressionTask) | Mixture density of the signed MC weight in per-(source, class) asinh units; its closed-form mean composes the same posterior. |
| `phi_rotation_consistency` | [`PhiRotationConsistencyTask`](../api/models/tasks/#seesawml.models.tasks.auxiliary.PhiRotationConsistencyTask) | InfoNCE invariance under a per-event $\phi$ rotation. |
| `pt_smearing_consistency` | [`PtSmearingConsistencyTask`](../api/models/tasks/#seesawml.models.tasks.auxiliary.PtSmearingConsistencyTask) | InfoNCE invariance under multiplicative $p_T$ noise. |
| `particle_dropout_consistency` | [`ParticleDropoutConsistencyTask`](../api/models/tasks/#seesawml.models.tasks.auxiliary.ParticleDropoutConsistencyTask) | InfoNCE invariance under random per-particle dropout. |

!!! danger "Experimental features"
    The three consistency tasks are experimental and may change or be removed in future releases. Use with caution and report any issues.

## Common task fields

These keys are accepted on every task entry.

| Key | Default | Description |
|-----|---------|-------------|
| `name` | (required) | Task kind. Looks up the `Task` subclass in the registry. `kind` is accepted as a synonym. |
| `task_name` | `null` | Per-instance label. Use this when the same task kind appears more than once (e.g. two `resonance_regression` heads), so checkpoints, logged metrics, and head names stay distinguishable. Defaults to the class's `name` attribute. |
| `lambda` | `1.0` | Per-task loss weight applied at multi-task aggregation. |
| `learnable_weight` | `false` | Learn per-task uncertainty weighting (Kendall et al. style). Overrides `lambda` when enabled. Supported by `classification` and the three consistency tasks. The regression auxiliaries (`energy_momentum`, `resonance_regression`, `mean_weight_regression`, `mdn_weight_regression`) currently reject this. |
| `compile` | `false` | Wrap the task's `loss(...)` callable with `torch.compile`. |
| `compile_kwargs` | `{}` | Extra kwargs forwarded to `torch.compile` (e.g. `fullgraph: true`). Ignored unless `compile: true`. |
| `head` | `null` | Per-task projection head block. See [`head`](#head). When `null`, defaults are used. |

!!! note "Multi-task auto-weighting"
    With `learnable_weight: true` the task adds a learnable `log_sigma_sq` scalar and the contribution becomes $e^{-s_t}\mathcal{L}_t + \tfrac{1}{2} s_t$. The `lambda` field is then ignored.

## `head`

The projection head sits between the backbone's pooled per-event features `(B, embedding_dim)` and the task logits `(B, output_dim)`. Its body is a stack of feed-forward blocks built by [`select_ff_block`](../api/models/components/#seesawml.models.components.ff_blocks.select_ff_block), the same blocks used inside the transformer, so you choose the activation, width, depth, and residual connections from YAML. The head is identical in structure across all tasks, only `output_dim` changes.

| Key | Default | Description |
|-----|---------|-------------|
| `n_layers` | `1` | Number of feed-forward blocks in the head body. `0` is allowed and gives a pure norm plus linear head (a linear probe). |
| `hidden_dim` | `embedding_dim` | Output width of the feed-forward body, which feeds the final linear projection. Defaults to the backbone's embedding dim when omitted. |
| `mult` | `4.0` | Hidden expansion inside each block. The intermediate width is `mult` times the embedding dim. |
| `activation` | `GELU` | Feed-forward variant. One of `SwiGLU`, `GeGLU`, `GELU`, or `ReLU`. |
| `dropout` | `0.0` | Dropout applied inside each block. |
| `norm_type` | `RMSNorm` | Per-block pre-norm. `RMSNorm`, `LayerNorm`, or `none`. |
| `residual` | `false` | Add a residual connection around each block whose input and output widths match. |
| `output_dropout` | `true` | Apply dropout after the final block's projection. |
| `act_out` | `null` | Output activation. `null` returns raw logits (correct for `ce` and BCE-with-logits losses). |
| `init_std` | `0.02` | Std for truncated-normal initialization of the final projection. Bias is zero-initialized. |
| `detach_features` | `false` | Feed the head `pooled.detach()`, so the head's gradient never reaches the shared backbone. The trainer clips such a head's parameters as a separate group. |
| `embedding_residual` | `false` | Add a LayerNorm'd masked mean of the post-composer embedding tokens to the head's input, giving the head a view of the inputs upstream of the encoder. |
| `detach_embedding_residual` | `true` | Detach that residual. With `detach_features` this makes the head a pure probe. Set to `false` to let the head's loss train the embedders through the residual. |

!!! note "Head input options apply to every task"
    `detach_features`, `embedding_residual` and `detach_embedding_residual` are wrappers around the built head, so any task can use them. `embedding_residual` needs a backbone that supplies the pool -- `ParticleTransformer` and `DeepSets` both do.

!!! note "Residual connections"
    A residual is added only around blocks whose input and output widths are equal. When `hidden_dim` differs from the backbone embedding dim, the last block changes width and runs without a residual, while the earlier blocks keep theirs.

!!! example "Deeper SwiGLU head with residual connections"
    With `hidden_dim` left at the embedding dim, every block keeps the same width, so all three carry a residual.
    ```yaml
    head:
      n_layers: 3
      activation: SwiGLU
      mult: 4.0
      dropout: 0.1
      norm_type: RMSNorm
      residual: true
      act_out: null
    ```

## Classification

The main supervised task. Multiclass when `len(classes) > 2`, binary otherwise.

| Key | Default | Description |
|-----|---------|-------------|
| `classes` | (required) | Class list for this task. Length sets `n_classes`. Falls back to the top-level `classes`. |
| `n_classes` | (required if `classes` absent) | Plain integer alternative when class names aren't needed. |
| `loss` | (falls back to global `training.loss`) | Loss block, see [`loss`](#loss). |
| `class_weights` | `null` | Per-class loss reweighting. `auto` computes power-scaled inverse-frequency weights per source from the count pickles produced by `seesawml weights --class`. When a weight head is composed at inference, the wrapper removes this known tilt, so `auto` is also the right choice for MC-weighted models. A `{class_name: weight}` dict applies an explicit shared-across-sources weight vector through `loss_params.weight`. |
| `class_weight_power` | `1.0` | Exponent for `auto` mode. `1.0` = inverse frequency (equal gradient mass per class), `0.5` = sqrt scaling, `0.0` = uniform. |
| `use_mc_weights` | `false` | Multiply the per-event loss by the MC weight `view.w`. Pair with the per-source per-class normalization pickles from `seesawml weights --mc` to keep the average normalized weight $\sim 1$ inside each cell. |

!!! warning "Don't double up class weights"
    Setting `class_weights` together with `loss.loss_params.weight` raises at construction time. Both branches add a class weight inside `loss`, so combining them applies the weights twice.

!!! note "Global `source_weights` lives elsewhere"
    Cross-source gradient rebalancing is configured under `training.source_weights` in the training config because it applies to every task, not just classification.

### `loss`

| Key | Default | Description |
|-----|---------|-------------|
| `loss_name` | `ce` | Loss function. `ce` = cross-entropy, `sigmoid_focal` = binary focal loss, `multiclass_focal` = multiclass focal loss, or any supported class name exposed by the [losses module](../api/training/losses/#seesawml.training.losses). |
| `loss_params` | `{}` | Kwargs forwarded to the loss, e.g. `label_smoothing` for `ce` or `gamma` for the focal losses. `weight` (an explicit per-class weight vector) is mutually exclusive with task-level `class_weights`. |

## Auxiliary regression tasks

The auxiliary regression heads below share a common shape: a small Gaussian likelihood
in a transformed target space. Each head emits two scalars per output component, a mean
`mu` and a raw scale `rho`. The scale is mapped to a strictly-positive standard deviation
through

$$
\sigma = \operatorname{softplus}(\rho) + \sigma_{\min}
$$

where $\sigma_{\min}$ is the configurable `sigma_min` floor (default `1.0e-3`). The loss on each component is then the Gaussian negative log-likelihood

$$
\mathrm{NLL}(t, \mu, \sigma) = \tfrac{1}{2}\left(\frac{t - \mu}{\sigma}\right)^{2} + \log \sigma
$$

with $t$ the (transformed) target.

This lets the head down-weight events whose target it cannot predict precisely, instead of penalizing every event equally as a plain MSE would. The targets are computed on the fly from `view.inputs` / `view.w`, so no extra columns are needed in the dataset config.

### `energy_momentum`

Predict the per-event sum of visible 4-momentum `(E, px, py, pz)` (or `(E, |pT|, pz)` when `phi_invariant: true`). The target is built from the listed modality kinematic fields in `view.inputs`.

| Key | Default | Description |
|-----|---------|-------------|
| `modalities` | `[jet, el, mu]` with the standard `*_pt`/`*_eta`/`*_phi` fields and `default` rest masses for leptons | List of per-modality kinematic specs. Each entry is a mapping with `modality`, `pt`, `eta`, `phi`, optional `energy`, optional `rest_mass`, optional `valid`. See [Modality kinematic spec](#modality-kinematic-spec). |
| `phi_invariant` | `false` | Collapse `(px, py)` into $\lvert p_T \rvert$, giving a 3-component target invariant under a global $\phi$ rotation. Pair with `phi_rotation_consistency` if you want a fully azimuthally symmetric setup. |
| `sigma_min` | `1.0e-3` | Floor added to `softplus(rho)` so $\sigma$ stays strictly positive. |

The target is computed in `sign(x) * log1p(|x|)` space, so the loss is well-conditioned for both the strictly-positive $E$ and the signed momentum components.

#### Modality kinematic spec

| Key | Default | Description |
|-----|---------|-------------|
| `modality` | (required) | Modality name as it appears in `view.inputs`. |
| `pt`, `eta`, `phi` | (required) | Branch names of the kinematic components inside that modality. |
| `energy` | `null` | Branch name of the stored energy. When omitted, energy is derived from $(p_T, \eta)$ and `rest_mass`. |
| `rest_mass` | `null` | Particle rest mass in GeV. Accepts a number or the string `default` (looked up in the [`DEFAULT_PARTICLE_MASSES` table](../api/utils/constants/#seesawml.utils.constants) via the short-name table). When `null` and `energy` is `null`, the massless approximation $E = p_T \cosh \eta$ is used. |
| `valid` | `valid` | Per-particle mask field. Set to `null` to treat every entry as valid. |

!!! example "Default `energy_momentum` configuration"
    ```yaml
    - name: energy_momentum
      lambda: 0.05
      phi_invariant: true
      modalities:
        - {modality: jet, pt: jet_pt, eta: jet_eta, phi: jet_phi, energy: jet_e}
        - {modality: el,  pt: el_pt,  eta: el_eta,  phi: el_phi,  rest_mass: default}
        - {modality: mu,  pt: mu_pt,  eta: mu_eta,  phi: mu_phi,  rest_mass: default}
      head:
        n_layers: 2
        hidden_dim: 128
    ```

### `resonance_regression`

Regress a known invariant-mass resonance on signal events. The head emits one `(mu, sigma)` per event and the loss has two branches: an **anchor** term pulling `mu` toward $\log(1 + m_{\text{target}})$ on signal events, and an optional **consistency** term pulling `mu` toward the precomputed event-level invariant mass on the same signal events.

| Key | Default | Description |
|-----|---------|-------------|
| `target_mass_gev` | (required) | Resonance mass in GeV (e.g. `125.0` for $H$). |
| `signal_class_names` | `null` | Class names that count as signal. Resolved against the shared `classes` list. Use this **or** `signal_class_indices`, not both. |
| `signal_class_indices` | `null` | Integer indices of the signal classes. Direct alternative to `signal_class_names` when the class list isn't shared. |
| `signal_weight` | `1.0` | Coefficient on the mass-anchor term. Set to `0.0` for consistency-only mode. |
| `consistency_field` | `null` | Branch name of the precomputed event-level invariant mass (e.g. `mcc`, `mbb`, `mll`). Set to `null` to disable the consistency branch entirely. |
| `consistency_modality` | `events` | Modality in `view.inputs` that holds `consistency_field`. |
| `consistency_weight` | `0.5` | Coefficient on the consistency term. Ignored when `consistency_field` is `null` or zero. |
| `sigma_min` | `1.0e-3` | Floor added to `softplus(rho)`. |

Both branches operate in `log1p`-mass space and are restricted to signal events, so background events (whose `consistency_field` has no physical resonance interpretation) never contribute to the loss.

!!! example "Two resonance regression heads in one config"
    Use `task_name` to disambiguate when the same kind appears twice.

    ```yaml
    - name: resonance_regression
      task_name: resonance_mcc
      lambda: 0.01
      signal_class_names: [ttH_cc]
      target_mass_gev: 125.0
      consistency_field: mcc
      consistency_modality: cc_pair

    - name: resonance_regression
      task_name: resonance_mbb
      lambda: 0.01
      signal_class_names: [ttH_bb]
      target_mass_gev: 125.0
      consistency_field: mbb
      consistency_modality: bb_pair
    ```

## Weight-regression heads

Learn the class-conditional mean MC weight $\bar w_k(x) = \mathbb{E}[W \mid x, K{=}k]$.
At inference the [`InferenceWrapper` composition](inference.md#composed-posterior)
multiplies it into the classifier posterior, giving the physical posterior
$\pi(k\mid x) \propto \bar w_k(x)\, q(k\mid x)$.

A classifier trained on cross-entropy counts every event once, but MC weights vary by
orders of magnitude between and within classes (k-factor slices, campaigns,
negative-weight NLO events), so the classifier posterior is not the physical mixture.
Predicting the mean weight per event and folding it in at inference recovers the
physical answer without changing how the classifier trains.

Two task kinds provide the mean: [`mean_weight_regression`](#mean_weight_regression)
regresses it directly, [`mdn_weight_regression`](#mdn_weight_regression) fits the full
conditional density in asinh space and reads the mean off in closed form. The wrapper,
the trackers, and the ONNX export consume either one the same way, and the training
pre-pass resolves the statistics the selected head needs from the
[`seesawml weights --mc`](../start/run.md#seesawml-weights) caches.

<figure markdown="span">
  ![Weight regression wiring](../images/weight_regression.png){ width="800" }
  <figcaption>How the weight head hangs off the shared model. Solid arrows carry
  gradient, dotted arrows are detached, dashed arrows run only at inference.</figcaption>
</figure>

With the probe settings used in the examples below (`detach_features: true`,
`embedding_residual: true` in the [`head`](#head) block), only the classifier trains the
backbone: the weight head reads the pooled features through detached connections.

### `mean_weight_regression`

The head emits one raw number per class, the conditional mean of the **signed** weight,
and only the realized class's column enters the loss. With the default
`standardize_by_z: true` the target is $W / Z_{sk}$, where
$Z_{sk} = \mathbb{E}[W\mid s,k]$ is frozen from the MC-weight pickles by the training
pre-pass, so the head output $g$ learns $O(1)$ numbers and the readout multiplies $Z$ back:

$$
\mathcal{L}_{\mathrm{MSE}} = \big(g[y] - W/Z_y\big)^2,
\qquad
\bar w_k(x) = Z_{sk}\, g_k(x).
$$

With `nll: true` the head emits $2K$ values (means and log-variances) and trains with
beta-NLL ([Seitzer et al.](https://arxiv.org/abs/2203.09168)) instead of MSE; the
composition still reads only the $K$ means.

| Key | Default | Description |
|-----|---------|-------------|
| `classes` | (falls back to top-level `classes`) | Class list. Its length $K$ **must** equal the classification task's. |
| `n_classes` | -- | Alternative to `classes` when the names are not needed. Must be $\ge 2$. |
| `lambda` | `1.0` | Per-task loss weight. |
| `standardize_by_z` | `true` | Target is $W/Z_{sk}$. Set `false` to regress the raw signed $W$; composition then requires an explicit finite, positive $Z$ table. |
| `nll` | `false` | Emit $2K$ and train with beta-NLL instead of MSE. `loss: nll` / `loss: beta_nll` and the legacy `heteroscedastic: true` select the same mode. |
| `beta` | `0.5` | Beta-NLL exponent, in $[0, 1]$. Read only when `nll` is on. |
| `task_name` | `mean_weight_regression` | Name override. Set it to `weight_reg` to match the `weight_task` key used by the wrapper and the trackers. |
| `head` | `null` | Projection head block, see [`head`](#head). `output_dim` is $K$, or $2K$ in `nll` mode, and `act_out` must stay `null`. |

The pre-pass writes the resolved $Z$ tables into the saved config as `z_per_class`
(pooled) and `z_per_source_class`. Per-class $Z$ differs by era, so era-conditioned
models use the per-source rows.

!!! example "A weighted two-task config"
    ```yaml
    tasks:
      - name: classification
        lambda: 1.0
        classes: *classes
        loss:
          loss_name: ce
        class_weights: auto
        head: *head

      - kind: mean_weight_regression
        task_name: weight_reg
        lambda: 1.0
        classes: *classes
        standardize_by_z: true
        nll: false
        head:
          n_layers: 2
          act_out: null
          detach_features: true
          embedding_residual: true
    ```

### `mdn_weight_regression`

The MDN fits the signed weight in $t=\operatorname{asinh}(W/\lambda_{sk})$ space with
$M$ Gaussian components per class, where $\lambda_{sk}=\operatorname{median}|W|$ is
resolved per source and class by the training pre-pass. The density loss handles
negative NLO weights without using them as loss multipliers, and the physical
conditional mean and variance are analytic:

$$
\mathbb{E}[W\mid x,k]
=\lambda_{sk}\sum_m \pi_{km}\sinh(\mu_{km})e^{\sigma_{km}^2/2},
\qquad
\operatorname{Var}(W\mid x,k)
=\lambda_{sk}^2\operatorname{Var}(\sinh t\mid x,k).
$$

Monitoring exports the variance as `modeled_variance_<class>`.

| Key | Default | Description |
|-----|---------|-------------|
| `classes` | (falls back to top-level `classes`) | Class list; its length is the classifier width $K$. |
| `n_classes` | -- | Alternative to `classes`; must be $\ge 2$. |
| `lambda` | `1.0` | Per-task loss weight. |
| `n_components` | `8` | Gaussian components per class. |
| `sigma_eps` | `0.05` | Positive component-scale floor in asinh units. |
| `sigma_max` | `6.0` | Component-scale ceiling for the moment readout; bounds the $e^{\sigma^2/2}$ amplification. The NLL sees the uncapped scale, so watch the `sigma_at_cap_frac` metric (fraction of component scales above the cap). |
| `entropy_floor` | disabled | Optional `{tau, anneal_epochs}` training-only entropy bonus. Its coefficient anneals linearly from `tau` to zero. |
| `lambda_from_weights` | (required, set `true`) | Resolve $\lambda_{sk}$, the mean initialization, and the label-shift $Z$ from the MC-weight caches; the resolved tables are frozen into the saved config. Raises when a `(source, class)` cell has no events. |
| `task_name` | `mdn_weight_regression` | Name override used by wrapper/tracker `weight_task`. |
| `head` | `null` | Projection head block. Output width is $3KM$ (mixture logits, means, raw scales), and `act_out` must remain `null`. |

!!! example "MDN alternative"
    ```yaml
    - kind: mdn_weight_regression
      task_name: weight_reg
      classes: *classes
      n_components: 8
      sigma_eps: 0.05
      sigma_max: 6.0
      lambda_from_weights: true
      entropy_floor:
        tau: 0.01
        anneal_epochs: 10
      head:
        n_layers: 2
        act_out: null
        detach_features: true
        embedding_residual: true
    ```

!!! warning "Composition needs an unweighted count posterior"
    `class_weights: auto` is fine because the wrapper removes its stored tilt exactly.
    `use_mc_weights`, manual loss weights, label smoothing, and focal training losses
    are not removable this way and trigger a warning when a weight head is composed.

## Consistency tasks

The three consistency tasks measure backbone invariance to a controlled augmentation by running a **second forward pass** with augmented inputs and applying a SimCLR-style InfoNCE loss on the projection-head outputs. The trainer detects this protocol via the `requires_aux_pass` class attribute and routes the task through its `consistency_loss` path. They share a common shape:

| Key | Default | Description |
|-----|---------|-------------|
| `projection_dim` | `64` | Output dimension of the projection head. Equivalent to `output_dim`. |
| `temperature` | `0.1` | InfoNCE temperature. Lower = sharper softmax, harder negatives. Must be `> 0`. |

The InfoNCE loss is the symmetric average of the two cross-entropies on the per-batch $(B \times B)$ cosine-similarity matrix between original and augmented projections, divided by `temperature`. Validation and test stages additionally report two diagnostics: `align_cos_sim` (mean cosine similarity, approaches `1.0` under exact invariance) and `top1_align_acc` (positive-vs-negative top-1 separability).

!!! warning "Augmentation cost"
    Each consistency task adds one extra backbone forward pass per step on top of the original pass. Stacking three consistency tasks roughly quadruples the per-step backbone FLOPs. Start with one task at a time.

!!! tip "Picking `temperature`"
    `0.1` is a reasonable default. Push it down (e.g. `0.05`) only if the model is collapsing to a constant representation (`top1_align_acc` near `1/B`). Push it up (`0.2`-`0.5`) if the loss is too sharp and the head outputs saturate.

### `phi_rotation_consistency`

Rotate every $\phi$ field (jets, leptons, MET) by the **same** per-event random angle. The backbone representation should be exactly invariant because $pp$ collisions are azimuthally symmetric.

| Key | Default | Description |
|-----|---------|-------------|
| `phi_fields` | `{jet: jet_phi, el: el_phi, mu: mu_phi}` | Per-modality name of the $\phi$ branch to rotate. Modalities not present in `view.inputs` are silently skipped. |
| `rotate_met` | `true` | Also rotate `metphi` under the `events` modality. Keep `true` when MET is part of the event representation. |

### `pt_smearing_consistency`

Apply multiplicative Gaussian noise $\mathcal{N}(1, \sigma_{p_T}^2)$ to every visible particle's $p_T$, and scale energies by the same factor where the dataset carries them. Trains resolution-aware robustness.

| Key | Default | Description |
|-----|---------|-------------|
| `sigma_pt` | `0.05` | Std of the multiplicative noise. Must be `>= 0`. |
| `pt_fields` | `{jet: jet_pt, el: el_pt, mu: mu_pt}` | Per-modality name of the $p_T$ branch. |
| `e_fields` | `{jet: jet_e}` | Per-modality name of the energy branch to scale by the same factor. Omit modalities whose energy is computed on the fly from $p_T$ and $\eta$. |

!!! note "Why scale energies"
    Without scaling energies by the same factor, the relation $E \approx p_T \cosh \eta$ would no longer hold for jets. The model can detect this $(E, p_T)$ inconsistency and the augmentation stops being a physical perturbation. Configure `e_fields` for every modality that carries an explicit energy column.

### `particle_dropout_consistency`

Independently drop each particle with probability `dropout_p` (sets its `valid` mask entry to `False`). Trains robustness to occasional reconstruction failures on soft particles.

| Key | Default | Description |
|-----|---------|-------------|
| `dropout_p` | `0.1` | Per-particle drop probability. Must be in $[0, 1)$. |
| `modalities` | `[jet, el, mu]` | Modalities to drop from. Only modalities with a `valid` mask are affected, otherwise silently skipped. |

!!! note "Never drops every particle in an event"
    Events that would lose every particle in a modality are rescued by restoring the original `valid` mask for that event. The model would otherwise see an entirely empty modality with no signal at all, which is degenerate rather than a small perturbation.

## Putting it together

!!! example "Multi-task config with classification + one auxiliary"
    ```yaml
    classes: &classes
      - ttH_cc
      - ttH_bb
      - ttZ_cc
      - ttZ_bb
      - ttbar_bb_HF1b1B
      - ttbar_bb_HF2bNo1B
      - ttbar_enhanced_HF1c1C
      - ttbar_enhanced_HF2cNo1C
      - ttbar_enhanced_HFlight

    tasks:
      - name: classification
        lambda: 1.0
        classes: *classes
        loss:
          loss_name: ce
          loss_params:
            label_smoothing: 0.05
        class_weights: auto
        class_weight_power: 1.0
        head:
          n_layers: 2
          hidden_dim: 256
          dropout: 0.1

      - name: resonance_regression
        task_name: resonance_mcc
        lambda: 0.01
        signal_class_names: [ttH_cc]
        target_mass_gev: 125.0
        consistency_field: mcc
        consistency_modality: cc_pair
        head:
          n_layers: 1
          hidden_dim: 128
    ```
