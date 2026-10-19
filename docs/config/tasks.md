# `tasks_config`

A task is a self-contained learning objective: it owns its own output head, its own loss, and its own metrics. The trainer combines tasks into a single objective

$$
\mathcal{L}_{\text{total}} \,=\, \sum_t \lambda_t \cdot \mathcal{L}_t
$$

where each $\mathcal{L}_t$ is computed by one entry under `tasks` below.

## Top-Level

| Key | Default | Description |
|-----|---------|-------------|
| `classes` | (required if any task references `*classes`) | Ordered list of class names. Shared by classification and any signal-anchored regression task. |
| `tasks` | (required) | List of task definitions. Each entry instantiates one `Task` subclass via the `name` (or `kind`) field. |

## Registered Task Kinds

Set `name` (or its alias `kind`) on each entry to select which task to build. The full registry:

| `name` | Purpose |
|---|---|
| `classification` | Main supervised objective. Multiclass softmax or binary logit. |
| `energy_momentum` | Regress per-event total visible 4-momentum. |
| `resonance_regression` | Regress an invariant-mass resonance on signal events. |
| `mean_weight_regression` | Regress the mean signed MC weight of each class directly. The loss is MSE, or beta-NLL when you set `nll: true`. The head then composes the [physical posterior at inference](inference.md#composed-posterior). |
| `mdn_weight_regression` | Fit a mixture density of the signed MC weight. The fit works in asinh units, with one scale for each pair of source and class. The mean of the mixture has a closed form, and it composes the same posterior as `mean_weight_regression`. |

## Common Task Fields

These keys are accepted on every task entry.

| Key | Default | Description |
|-----|---------|-------------|
| `name` | (required) | Task kind. Looks up the `Task` subclass in the registry. `kind` is accepted as a synonym. |
| `task_name` | `null` | Per-instance label. Use this when the same task kind appears more than once (e.g. two `resonance_regression` heads), so checkpoints, logged metrics, and head names stay distinguishable. Defaults to the class's `name` attribute. |
| `lambda` | `1.0` | Per-task loss weight applied at multi-task aggregation. |
| `learnable_weight` | `false` | Learn per-task uncertainty weighting. Overrides `lambda` when enabled. Supported by `classification`. Adapted from [arxiv:1705.07115](https://arxiv.org/abs/1705.07115). |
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
| `embedding_residual` | `false` | Add a LayerNorm masked mean of the post-composer embedding tokens to the head's input, giving the head a view of the inputs upstream of the encoder. |
| `detach_embedding_residual` | `true` | Detach that residual. With `detach_features` this makes the head a pure probe. Set to `false` to let the head's loss train the embedders through the residual. |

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
| `class_weights` | `null` | Per-class loss reweighting. `auto` computes power-scaled inverse-frequency weights per source from the count pickles produced by `seesawml weights --class`. A `{class_name: weight}` dict applies an explicit shared-across-sources weight vector through `loss_params.weight`. |
| `class_weight_power` | `1.0` | Exponent for `auto` mode. `1.0` = inverse frequency (equal gradient mass per class), `0.5` = sqrt scaling, `0.0` = uniform. |
| `use_2d_weights` | `false` | Multiply the per-event loss by the 2D weight `w_2d` of [`Weights2DProcessor`](dataset.md#weights2dprocessor). `collate.modalities_metadata.events` must declare `w_2d`. See [2D weights](dataset.md#2d-weights). |

### `loss`

| Key | Default | Description |
|-----|---------|-------------|
| `loss_name` | `ce` | Loss function. `ce` = cross-entropy, `sigmoid_focal` = binary focal loss, `multiclass_focal` = multiclass focal loss, `factorized_ce` = cross-entropy with a separate weight on the split between the signal classes (see [factorized cross-entropy](#factorized-cross-entropy)), or any supported class name exposed by the [losses module](../api/training/losses/#seesawml.training.losses). |
| `loss_params` | `{}` | Kwargs forwarded to the loss, e.g. `label_smoothing` for `ce`, `gamma` for the focal losses, or `signal_classes` and `weight` for `factorized_ce`. |

#### Factorized Cross-Entropy

A search for a particle of unknown mass can train one class for each simulated mass point, plus the background
classes. The cross-entropy of an event of class $y$ splits into two terms:

$$
-\log p_y = -\log p_G - \log \frac{p_y}{p_G},
$$

where $p_y$ is the softmax probability of the class $y$, $G$ is the group of $y$ (the signal classes or the
background classes), and $p_G$ is the sum of the probabilities of the classes in $G$. The first term separates the signal from the background. The second term picks the
class inside the group. Neighbouring mass points look alike, so the second term stays large and takes most of the
training.

`factorized_ce` multiplies the second term of the signal events by $\mu$, `weight`:

$$
\ell = -\log p_G - \mu \log \frac{p_y}{p_G} \quad \text{(signal event)}, \qquad
\ell = -\log p_y \quad \text{(background event)}.
$$

A small $\mu$ puts more of the training on the separation from the background. For every $\mu > 0$ the loss is
smallest at the true class probabilities, so the outputs keep their meaning. `weight: 1` is the plain
cross-entropy.

| Key | Default | Description |
|-----|---------|-------------|
| `signal_classes` | (required) | The signal classes, by name. All other classes are the background. The task must have 3 or more classes, with at least one signal and one background class. |
| `weight` | `1.0` | The weight $\mu$ of the split between the signal classes. It must be above 0. It is not a class weight: `factorized_ce` takes no manual `class_weights` dict, use `class_weights: auto`. |

```yaml
tasks:
  - name: classification
    classes: [signal_500, signal_600, signal_700, background]
    loss:
      loss_name: factorized_ce
      loss_params:
        signal_classes: [signal_500, signal_600, signal_700]
        weight: 0.03
```

To choose $\mu$, train with a few values, for example 0.01, 0.03 and 0.1. Compare the background rejection of each
mass point, with a [`BackgroundRejection`](trackers.md#registered-tracker-kinds) tracker and one `signal_groups`
entry per mass point (`signal: [signal_500]`, `background: [background]`). Do not compare the validation loss: it
changes with $\mu$.

## Auxiliary Regression Tasks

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
| `modalities` | `[jet, el, mu]` with the standard `*_pt`/`*_eta`/`*_phi` fields and `default` rest masses for leptons | List of per-modality kinematic specs. Each entry is a mapping with `modality`, `pt`, `eta`, and `phi`, plus the optional `energy`, `rest_mass`, and `valid`. `rest_mass` takes a number in GeV or the string `default`, which reads the PDG mass of the modality. The example below shows the shape. |
| `phi_invariant` | `false` | Collapse `(px, py)` into $\lvert p_T \rvert$, giving a 3-component target invariant under a global $\phi$ rotation. |
| `sigma_min` | `1.0e-3` | Floor added to `softplus(rho)` so $\sigma$ stays strictly positive. |
| `momentum_unit` | `particle_attention.momentum_unit`, else `GeV` | Unit of the momentum columns, `GeV` or `MeV` in any letter case. The rest masses are written in GeV and converted to it. With a particle transformer leave it out: the task takes the backbone's [`momentum_unit`](particle_transformer.md#backboneparticle_attention), because both read the same columns, and a different value stops the run. |

The target is computed in `sign(x) * log1p(|x|)` space, so the loss is well-conditioned for both the strictly-positive $E$ and the signed momentum components.

| Key | Default | Description |
|-----|---------|-------------|
| `modality` | (required) | Modality name as it appears in `view.inputs`. |
| `pt`, `eta`, `phi` | (required) | Branch names of the kinematic components inside that modality. |
| `energy` | `null` | Branch name of the stored energy. When omitted, energy is derived from $(p_T, \eta)$ and `rest_mass`. |
| `rest_mass` | `null` | Particle rest mass in GeV, converted with `momentum_unit`. Accepts a number or the string `default` (looked up in the [`DEFAULT_PARTICLE_MASSES` table](../api/utils/constants/#seesawml.utils.constants) via the short-name table). When `null` and `energy` is `null`, the massless approximation $E = p_T \cosh \eta$ is used. |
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

Regress a known invariant-mass resonance on signal events. The head emits one `(mu, sigma)` per event and the loss has two branches: an anchor term pulling `mu` toward $\log(1 + m_{\text{target}})$ on signal events, and an optional consistency term pulling `mu` toward the precomputed event-level invariant mass on the same signal events.

| Key | Default | Description |
|-----|---------|-------------|
| `target_mass_gev` | (required) | Resonance mass in GeV (e.g. `125.0` for $H$). |
| `signal_class_names` | `null` | Class names that count as signal. Resolved against the shared `classes` list. Use this or `signal_class_indices`, not both. |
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

## Weight-Regression Heads

Learn the class-conditional mean MC weight $\bar w_k(x) = \mathbb{E}[W \mid x, K{=}k]$.
At inference it is multiplied into the classifier posterior, giving the physical posterior
$\pi(k\mid x) \propto \bar w_k(x)\, q(k\mid x)$.

A classifier trained on cross-entropy counts every event once, but MC weights vary by
orders of magnitude between and within classes (k-factor slices, campaigns,
negative-weight NLO events), so the classifier posterior is not the physical mixture.
Predicting the mean weight per event and putting it in at inference recovers the
physical answer without changing how the classifier trains.

Two task kinds provide the mean: [`mean_weight_regression`](#mean_weight_regression)
regresses it directly, [`mdn_weight_regression`](#mdn_weight_regression) fits the full
conditional density in asinh space and reads the mean off in closed form.

<figure markdown="span">
  ![Weight regression wiring](../images/weight_regression.png){ width="800" }
  <figcaption>How the weight head uses the shared model. Solid arrows carry
  gradient, dotted arrows are detached, dashed arrows run only at inference.</figcaption>
</figure>

With the settings used in the examples above (`detach_features: true`,
`embedding_residual: true` in the [`head`](#head) block), only the classifier trains the
backbone: the weight head reads the pooled features through detached connections.

### `mean_weight_regression`

The head uses one raw number per class, the conditional mean of the signed weight,
and only the column of the event's true class enters the loss. With the default
`standardize_by_z: true` the target is $W / Z_{sk}$, where
$Z_{sk} = \mathbb{E}[W\mid s,k]$ is frozen from the MC-weight pickles by the training
pre-pass, so the head output $g$ learns $O(1)$ numbers and the readout multiplies $Z$ back:

$$
\mathcal{L}_{\mathrm{MSE}} = \big(g[y] - W/Z_y\big)^2,
\qquad
\bar w_k(x) = Z_{sk}\, g_k(x).
$$

With `exp_mean: true` the head output is read as the logarithm of that mean instead, and
every readout exponentiates it:

$$
\bar w_k(x) = Z_{sk}\,\exp g_k(x).
$$

With `nll: true` the head returns $2K$ values (means and log-variances) and trains with
beta-NLL (see [this](https://arxiv.org/abs/2203.09168)) instead of MSE, the
composition still reads only the $K$ means.

| Key | Default | Description |
|-----|---------|-------------|
| `classes` | (falls back to top-level `classes`) | Class list. Its length $K$ **must** equal the classification task's. |
| `n_classes` | - | Alternative to `classes` when the names are not needed. Must be $\ge 2$. |
| `lambda` | `1.0` | Per-task loss weight. |
| `standardize_by_z` | `true` | Target is $W/Z_{sk}$. Set `false` to regress the raw signed $W$, composition then requires an explicit finite, positive $Z$ table. |
| `exp_mean` | `false` | Read the head output as $\log \bar w$ and exponentiate it, pinning $\bar w > 0$. Off by default: a checkpoint trained without it emits the mean itself. |
| `max_weight_ratio` | `null` | Cap $\lvert W\rvert$ in the target at this many times $Z_{sk}$. Use it when a few very heavy events (for example a low-statistics MC slice) hold much of a class's weight: without the cap they decide the mean, and the head learns noise. The predicted mean is then too low only where the capped events are. Needs `standardize_by_z: true`. |
| `nll` | `false` | Emit $2K$ and train with beta-NLL instead of MSE. `loss: nll` / `loss: beta_nll` select the same mode. |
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

| Key | Default | Description |
|-----|---------|-------------|
| `classes` | (falls back to top-level `classes`) | Class list, its length is the classifier width $K$. |
| `n_classes` | - | Alternative to `classes`, must be $\ge 2$. |
| `lambda` | `1.0` | Per-task loss weight. |
| `n_components` | `8` | Gaussian components per class. |
| `sigma_eps` | `0.05` | Positive component-scale floor in asinh units. |
| `sigma_max` | `6.0` | Component-scale ceiling for the moment readout, bounds the $e^{\sigma^2/2}$ amplification. The NLL sees the uncapped scale, so watch the `sigma_at_cap_frac` metric (fraction of component scales above the cap). |
| `entropy_floor` | disabled | Optional `{tau, anneal_epochs}` training-only entropy bonus. Its coefficient anneals linearly from `tau` to zero. |
| `max_weight_ratio` | `null` | Cap $\lvert W\rvert$ in the target at this many times $\lambda_{sk}=\operatorname{median}\lvert W\rvert$. Use it when a few very heavy events hold much of a class's weight: the wide components that fit them carry $e^{\sigma^2/2}$ into the mean and push it too high. The predicted mean is then too low only where the capped events are. The reference is the median, not the mean of `mean_weight_regression`, so the same cut needs a larger number here: a class whose mean is $10\times$ its median needs $200$ for the cut that `20` gives the mean head. |
| `lambda_from_weights` | (required, set `true`) | Resolve $\lambda_{sk}$ and the mean initialization from the MC-weight caches, the resolved tables are frozen into the saved config. Raises when a `(source, class)` element has no events. |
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
    `class_weights: auto` is fine because the wrapper removes its stored bias exactly at inference.
    [`factorized_ce`](#factorized-cross-entropy) is fine too, its minimum is the true class posterior.
    A classifier trained with `use_2d_weights`, manual class weights, label smoothing or focal loss
    makes the wrapper and the composed trackers raise.

## Putting It Together

!!! example "Every task kind in one config"
    The two weight heads are alternatives, so `mdn_weight_regression` stays commented out.
    Pick one of them, or neither.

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
      # 1. the main classifier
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

      # 2. auxiliary: the total visible 4-momentum of the event
      - name: energy_momentum
        lambda: 0.05
        phi_invariant: true
        sigma_min: 1.0e-3
        modalities:
          - {modality: jet, pt: jet_pt, eta: jet_eta, phi: jet_phi, energy: jet_e}
          - {modality: el,  pt: el_pt,  eta: el_eta,  phi: el_phi,  rest_mass: default}
          - {modality: mu,  pt: mu_pt,  eta: mu_eta,  phi: mu_phi,  rest_mass: default}
        head:
          n_layers: 2
          hidden_dim: 128

      # 3. auxiliary: the mass of a resonance, on the signal events only
      - name: resonance_regression
        task_name: resonance_mcc
        lambda: 0.01
        signal_class_names: [ttH_cc]
        target_mass_gev: 125.0
        signal_weight: 1.0
        consistency_field: mcc
        consistency_modality: cc_pair
        consistency_weight: 0.5
        head:
          n_layers: 1
          hidden_dim: 128

      # 4. the weight head, for the composed posterior at inference
      - name: mean_weight_regression
        task_name: weight_reg
        lambda: 1.0
        classes: *classes
        standardize_by_z: true
        exp_mean: false
        nll: false
        head:
          n_layers: 2
          act_out: null
          detach_features: true
          embedding_residual: true

      # 4b. the other weight head. Use this one or the one above, not both.
      # - name: mdn_weight_regression
      #   task_name: weight_reg
      #   lambda: 1.0
      #   classes: *classes
      #   n_components: 8
      #   sigma_eps: 0.05
      #   sigma_max: 6.0
      #   lambda_from_weights: true
      #   entropy_floor:
      #     tau: 0.01
      #     anneal_epochs: 10
      #   head:
      #     n_layers: 2
      #     act_out: null
      #     detach_features: true
      #     embedding_residual: true
    ```
