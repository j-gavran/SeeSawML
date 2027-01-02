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
| `hidden_objects` | Guess hidden objects of an event from the others, to train the encoder also without labels. |

## Common Task Fields

These keys are accepted on every task entry.

| Key | Default | Description |
|-----|---------|-------------|
| `name` | (required) | Task kind. Looks up the `Task` subclass in the registry. `kind` is accepted as a synonym. |
| `task_name` | `null` | Per-instance label. Use this when the same task kind appears more than once (e.g. two `resonance_regression` heads), so checkpoints, logged metrics, and head names stay distinguishable. Defaults to the class's `name` attribute. |
| `lambda` | `1.0` | Per-task loss weight applied at multi-task aggregation. |
| `learnable_weight` | `false` | Learn per-task uncertainty weighting, `lambda` stays a factor on top. Supported by `classification`. Adapted from [arxiv:1705.07115](https://arxiv.org/abs/1705.07115). |
| `compile` | `false` | Wrap the task's `loss(...)` callable with `torch.compile`. In training, a compiled [backbone](backbone.md#backbone) compiles the losses anyway. |
| `compile_kwargs` | `{}` | Extra kwargs forwarded to `torch.compile` (e.g. `fullgraph: true`). Ignored unless `compile: true`. |
| `head` | `null` | Per-task projection head block. See [`head`](#head). When `null`, defaults are used. |

!!! note "Multi-task auto-weighting"
    With `learnable_weight: true` the task adds a learnable `log_sigma_sq` scalar and the contribution becomes $\lambda_t \left(e^{-s_t}\mathcal{L}_t + \tfrac{1}{2} s_t\right)$.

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
| `embedding_residual` | `false` | Add the mean of the post-composer embedding tokens, after a LayerNorm, to the head's input, giving the head a view of the inputs upstream of the encoder. |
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
in a transformed target space. Each head returns two scalars per output component, a mean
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

Predict the per-event sum of visible 4-momentum `(E, px, py, pz)` (or `(E, |pT|, pz)` when `phi_invariant: true`). The target is built from the kinematic fields of the listed modalities, before they are scaled.

| Key | Default | Description |
|-----|---------|-------------|
| `modalities` | `[jet, el, mu]` with the standard `*_pt`/`*_eta`/`*_phi` fields and `default` rest masses for leptons | List of per-modality kinematic specs. Each entry is a mapping with `modality`, `pt`, `eta`, and `phi`, plus the optional `energy` and `rest_mass`. `rest_mass` takes a number in GeV or the string `default`, which reads the PDG mass of the modality. The example below shows the shape. |
| `phi_invariant` | `false` | Collapse `(px, py)` into $\lvert p_T \rvert$, giving a 3-component target invariant under a global $\phi$ rotation. |
| `sigma_min` | `1.0e-3` | Floor added to `softplus(rho)` so $\sigma$ stays strictly positive. |
| `momentum_unit` | `particle_attention.momentum_unit`, else `GeV` | Unit of the momentum columns, `GeV` or `MeV` in any letter case. The rest masses are written in GeV and converted to it. With a particle transformer leave it out: the task takes the backbone's [`momentum_unit`](particle_transformer.md#backboneparticle_attention), because both read the same columns, and a different value stops the run. |

The target is computed in `sign(x) * log1p(|x|)` space, so the loss is well-conditioned for both the strictly-positive $E$ and the signed momentum components.

| Key | Default | Description |
|-----|---------|-------------|
| `modality` | (required) | Modality name, as in the [dataset config](dataset.md). |
| `pt`, `eta`, `phi` | (required) | Branch names of the kinematic components inside that modality. |
| `energy` | `null` | Branch name of the stored energy. When omitted, energy is derived from $(p_T, \eta)$ and `rest_mass`. |
| `rest_mass` | `null` | Particle rest mass in GeV, converted with `momentum_unit`. Accepts a number or the string `default` (looked up in the [`DEFAULT_PARTICLE_MASSES` table](../api/utils/constants/#seesawml.utils.constants) via the short-name table). When `null` and `energy` is `null`, the massless approximation $E = p_T \cosh \eta$ is used. |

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

Regress a known invariant-mass resonance on signal events. The head returns one `(mu, sigma)` per event and the loss has two branches: an anchor term pulling `mu` toward $\log(1 + m_{\text{target}})$ on signal events, and an optional consistency term pulling `mu` toward the precomputed event-level invariant mass on the same signal events.

| Key | Default | Description |
|-----|---------|-------------|
| `target_mass_gev` | (required) | Resonance mass in GeV (e.g. `125.0` for $H$). |
| `signal_class_names` | `null` | Class names that count as signal. Resolved against the shared `classes` list. Use this or `signal_class_indices`, not both. |
| `signal_class_indices` | `null` | Integer indices of the signal classes. Direct alternative to `signal_class_names` when the class list isn't shared. |
| `signal_weight` | `1.0` | Coefficient on the mass-anchor term. Set to `0.0` for consistency-only mode. |
| `consistency_field` | `null` | Branch name of the precomputed event-level invariant mass (e.g. `mcc`, `mbb`, `mll`). Set to `null` to disable the consistency branch entirely. |
| `consistency_modality` | `events` | Modality that holds `consistency_field`. |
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

The task [`mean_weight_regression`](#mean_weight_regression) regresses this mean.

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

With `binned_mean: true` the head returns $n$ logits for each class, one for each of its bins
$b_{k1} < \dots < b_{kn}$, with $n$ = `weights_calc.n_w_quantile_bins`. It trains with the
two-hot loss of DreamerV3 (see [this](https://arxiv.org/abs/2301.04104)), which there
predicts rewards and returns of very different sizes. A softmax over the logits of class $k$
gives the probabilities $p_{kj}(x)$ of its bins, and the mean is the expectation over the bins:

$$
\bar w_k(x) = Z_{sk} \sum_j p_{kj}(x)\, b_{kj}.
$$

The target $t = W/Z_{sy}$ of an event of class $y$ lies between two adjacent bins,
$b_{yj} \le t \le b_{y,j+1}$. The two-hot encoding $\tau$ splits the event over these two bins,
linearly by distance, and is zero for all other bins:

$$
\tau_j = \frac{b_{y,j+1} - t}{b_{y,j+1} - b_{yj}},
\qquad
\tau_{j+1} = \frac{t - b_{yj}}{b_{y,j+1} - b_{yj}}.
$$

The expectation of $\tau$ over the bins is $t$ itself, so the mean stays exact even in wide
bins. A target outside the bins moves to the nearest end bin. The loss is the cross-entropy of
$\tau$ and the bin probabilities of the true class:

$$
\mathcal{L} = -\sum_j \tau_j \log p_{yj}(x).
$$

The loss reads only the bin probabilities, not the bin values. Its gradient with respect to a
logit is $p_{yj} - \tau_j$, between $-1$ and $1$ for any size of $W$. With MSE the gradient
grows with $t - \bar w$, so a few heavy events decide the updates. The expected loss is smallest
at $p_{yj}(x) = \mathbb{E}[\tau_j \mid x, y]$, so the expectation over the bins is
$\mathbb{E}[t \mid x, y]$. The head therefore still learns the conditional mean, not the median
or the mode.

Each class has its own bins $b_{kj}$. With the default `w_bin_spacing: quantile` they sit at
the quantiles of its target $W/Z_{sk}$, so each bin holds about the same number of events. A
class therefore has no bins beyond its own targets, and the loss constrains every bin. With
`w_bin_spacing: equidistant` the $n$ bins are evenly spaced from the smallest to the largest
target of the class. `seesawml weights --mc` stores the quantiles of $W$ of each class and
source, `weights_calc.n_w_quantile_bins` of them (see
[the MC cache](dataset.md#computing-the-cached-weight-statistics)). The training pre-pass
divides them by $Z_{sk}$ and takes the same number of quantiles of all sources together, or
for equidistant bins only their smallest and largest value. It writes the bins into the saved
config as `w_bins`, so a checkpoint loads without the pickles.

| Key | Default | Description |
|-----|---------|-------------|
| `classes` | (falls back to top-level `classes`) | Class list. Its length $K$ **must** equal the classification task's. |
| `n_classes` | - | Alternative to `classes` when the names are not needed. Must be $\ge 2$. |
| `lambda` | `1.0` | Per-task loss weight. |
| `standardize_by_z` | `true` | Target is $W/Z_{sk}$. Set `false` to regress the raw signed $W$, composition then requires an explicit finite, positive $Z$ table. |
| `exp_mean` | `false` | Read the head output as $\log \bar w$ and exponentiate it, pinning $\bar w > 0$. Off by default: a checkpoint trained without it returns the mean itself. |
| `max_weight_ratio` | `null` | Cap $\lvert W\rvert$ in the target at this many times $Z_{sk}$. Use it when a few very heavy events (for example a low-statistics MC slice) hold much of a class's weight: without the cap they decide the mean, and the head learns noise. The predicted mean is then too low only where the capped events are. Needs `standardize_by_z: true`. |
| `nll` | `false` | Return $2K$ and train with beta-NLL instead of MSE. `loss: nll` / `loss: beta_nll` select the same mode. |
| `beta` | `0.5` | Beta-NLL exponent, in $[0, 1]$. Read only when `nll` is on. |
| `binned_mean` | `false` | Return one logit for each bin of each class and train with the two-hot cross-entropy. Not with `nll` or `exp_mean`, and it turns off `max_weight_ratio`. See: [arxiv:2301.04104](https://arxiv.org/abs/2301.04104). |
| `w_bin_spacing` | `quantile` | The bins of each class in `binned_mean` mode: `quantile` at the quantiles of its target, `equidistant` evenly spaced from its smallest to its largest target. |
| `task_name` | `mean_weight_regression` | Name override. Set it to `weight_reg` to match the `weight_task` key used by the wrapper and the trackers. |
| `head` | `null` | Projection head block, see [`head`](#head). `output_dim` is $K$, $2K$ in `nll` mode or $K$ times the number of bins in `binned_mean` mode, and `act_out` must stay `null`. |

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

!!! warning "Composition needs an unweighted count posterior"
    `class_weights: auto` is fine because the wrapper removes its stored bias exactly at inference.
    [`factorized_ce`](#factorized-cross-entropy) is fine too, its minimum is the true class posterior.
    A classifier trained with `use_2d_weights`, manual class weights, label smoothing or focal loss
    makes the wrapper and the composed trackers raise.

## Hidden Objects

Hide some objects of every event and guess them from the others. No labels are needed for it, and a model that can do it has learned how the objects of an event belong together. The task trains the encoder next to the other tasks and has no output of its own.

### `hidden_objects`

In training, the encoder of the [Particle Transformer](../models/particle_transformer.md#hidden-objects) runs a second time, on the events without the hidden objects. Small networks then guess the flavor tag, `pt`, `eta`, `phi` and `mass` of every hidden object, or the features you choose. Each guess is a classification over bins, and the loss is the mean cross-entropy of all guesses.

The task needs the `ParticleTransformer` or the `TokenizedParticleTransformer`, with [`particle_attention`](particle_transformer.md#backboneparticle_attention) and at least one other task next to it. It takes `lambda` and `task_name` from the [common fields](#common-task-fields), and these keys:

| Key | Default | Description |
|-----|---------|-------------|
| `share` | `0.3` | Probability to hide an object, at most `0.5`. The objects are drawn again in every step. |
| `hidden_dim` | `128` | Width of the small networks that guess. |
| `bins` | `{}` | Bins of the guessed features, one block for each. `null` leaves out one of `pt`, `eta`, `phi` and `mass`. Any other name is an input feature of the objects and is guessed as well. |

The keys of such a block. A key you leave out keeps its default.

| Key | `pt` | `eta` | `phi` | `mass` | Description |
|-----|------|-------|-------|--------|-------------|
| `n_bins` | `64` | `64` | `64` | `64` | Number of bins. |
| `start` | `5.0` | `-5.0` | $-\pi$ | `1.0` | Start of the first bin, in GeV for `pt` and `mass`. Smaller values also go into this bin. |
| `stop` | `3000.0` | `5.0` | $\pi$ | `500.0` | End of the last bin, in GeV for `pt` and `mass`. Larger values also go into this bin. |
| `log` | `true` | `false` | `false` | `true` | Bins of the same ratio, not of the same width. Needs a `start` above zero. |

An input feature has no defaults, so its block needs `n_bins`, `start` and `stop`. The values are the ones before the scaling. The features are guessed in the order `pt`, `eta`, `phi`, `mass`, then the input features in the order of the config. A modality or a source without the feature is left out.

The flavor tag is guessed for the modalities with an `ftag` block and has its `ftag_num_bins` classes. The mass is guessed for the modalities with an `energy` column, because a fixed `rest_mass` leaves nothing to guess.

!!! example "Finer bins in a smaller range"
    ```yaml
    - name: hidden_objects
      lambda: 1.0
      share: 0.3
      bins:
        pt: {n_bins: 100, start: 20.0, stop: 1000.0, log: true}
        eta: {start: -2.5, stop: 2.5}
    ```

!!! example "The particles of a jet"
    The directions are guessed from the jet axis, and the type before the direction. A flag is a feature with two bins.
    ```yaml
    - name: hidden_objects
      bins:
        pt: {start: 0.5, stop: 1000.0}
        eta: null
        phi: null
        mass: null
        part_is_photon: {n_bins: 2, start: -0.5, stop: 1.5}
        part_charge: {n_bins: 3, start: -1.5, stop: 1.5}
        part_deta: {n_bins: 64, start: -0.8, stop: 0.8}
        part_dphi: {n_bins: 64, start: -0.8, stop: 0.8}
    ```

!!! note "Only the training changes"
    A training step takes up to about twice as long. Validation, test and the [ONNX export](onnx.md) leave the task out, so the trained model is as fast as one without it, and `val_metrics/loss` is the loss of the other tasks.

!!! warning "Event inputs can give the answer away"
    An event-level input that is computed from the objects, such as the number of jets or the sum of their momenta, still knows the hidden ones.

## Putting It Together

!!! example "Every task kind in one config"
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

      # 4b. the same weight head with two-hot bins. Use this one or the one above, not both.
      # - name: mean_weight_regression
      #   task_name: weight_reg
      #   lambda: 1.0
      #   classes: *classes
      #   standardize_by_z: true
      #   binned_mean: true
      #   w_bin_spacing: quantile
      #   head:
      #     n_layers: 2
      #     act_out: null
      #     detach_features: true
      #     embedding_residual: true

      # 5. hidden objects, to train the encoder also without labels
      - name: hidden_objects
        lambda: 1.0
        share: 0.3
    ```
