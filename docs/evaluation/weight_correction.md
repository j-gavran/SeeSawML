# MC-Weight Correction

Used by: `train`, `closure`, `onnx-export`.

## Why

Monte-Carlo events carry a per-event weight $W$ that makes the simulation match the physical cross
section. The obvious way to teach a classifier about it — folding $W$ into a *weighted* cross-entropy
— breaks for NLO samples: real-virtual subtraction produces **negative** weights, and the signed-weighted
loss is unbounded below (a negative-weight event drives $-W\log q \to -\infty$ as $q\to1$).

The **factorized MC-weight correction** never weights the loss. It splits the job into two well-posed
heads and recombines them only at inference:

- an **unweighted** classifier learns the raw sampling posterior $q(k\mid x)$ (plain CE), and
- a **class-conditional weight regression** learns the conditional mean $\bar w_k(x) = \mathbb{E}[W\mid x, K{=}k]$
  by plain MSE (the signed $W$ is the *target*, never a multiplier).

## How it works

The two heads compose into the physical posterior

$$
\pi(k \mid x) \;=\; \frac{q(k \mid x)\,\bar w_k(x)}{\sum_j q(j \mid x)\,\bar w_j(x)}.
$$

The per-class normalization $Z_k := \mathbb{E}[W \mid K{=}k]$ (the signed-weight mean, computed by exact
arithmetic — not ML) sets the scale: the head is trained on the standardized target $W/Z_k$ (so it learns
$\approx 1$) and the inference floor $\varepsilon Z_k$ keeps the composed numerator positive. $Z_k$ is
resolved and baked onto the checkpoint automatically at train time, so evaluation and export recover the
same value.

Two modes: `full` uses the feature-dependent weight head; `const_z` is the $\bar w_k \equiv Z_k$ limit,
$\pi = \operatorname{softmax}(z + \log Z)$, a constant per-class shift of the classifier logits.

!!! note "Scope of the claim"
    Equality with a weighted cross-entropy holds for the **population estimands** on $\{\bar w \ge 0\}$. At
    finite sample the factorized route buys well-posed (non-negative) objectives, confines the irreducible
    weight noise to one bounded regression, and is fully testable (see [Monitoring](#monitoring)). It does
    **not** claim universal finite-sample dominance over weighted CE.

!!! warning "The classifier must be unweighted"
    The composition is only correct when the classifier learned the raw sampling posterior $q(k\mid x)$ — so
    train the `classification` head with plain CE, **no** `use_mc_weights`, `class_weights`,
    `per_source_class_weight`, or focal on that head. Class weights and the MC-weight correction solve
    different problems: class weights reshape the *training prior* of the CE loss, whereas the composition
    multiplies the unweighted posterior by $\bar w_k(x)$. Applying both double-counts $W$. SeeSawML warns
    loudly (it never silently suppresses the correction).

## Setup

!!! note "Prerequisite: MC-weight pickles"
    $Z_k$ is read from the per-source MC-weight pickles that [`seesawml weights`](../start/run.md#seesawml-weights)
    writes (the same ones the classifier's `use_mc_weights` normalization uses). Run it before training if you
    don't already have them, or the pre-pass fails at build time with a missing-pickle error.

**1. Configure two tasks** — an unweighted `classification` head and a `mean_weight_regression` head with
the **same** class list ($K \ge 2$):

```yaml
classes: &classes [ttH_cc, ttH_bb, ttbar_cc, ttbar_bb, ttbar_light]

tasks:
  - name: classification          # q(k|x) — MUST be unweighted
    task_name: cls
    classes: *classes
    use_mc_weights: false
    loss: {loss_name: ce}
  - name: mean_weight_regression  # E[W | x, K=k]
    task_name: wreg
    classes: *classes
    standardize_by_z: true
```

See the [`mean_weight_regression` task reference](../config/tasks.md#mean_weight_regression).

**2. Train** with [`seesawml train`](../start/run.md#seesawml-train). $Z_k$ is resolved and baked
automatically (see [Weight-regression staged training](../config/training.md#weight-regression-staged-training)
for the optional decoupled-training flag).

**3. Evaluate** by adding a `weight_correction` block to the closure `inference_config` — its presence
turns the correction on (there is no `enabled` flag; omit the block to disable):

```yaml
inference_config:
  source_name: 1L_Run2
  task: cls
  num_classes: null            # raw logits out (as always for closure)
  weight_correction:
    mode: full                 # full | const_z
    classifier_task: cls
    weight_task: wreg
    # z_per_class omitted -> recovered from the checkpoint
```

**4. Export** with [`seesawml onnx-export`](../start/run.md#seesawml-onnx-export): the same block makes the
graph emit the composed posterior, features-only, with provenance in the metadata sidecar. See the
[inference config](../config/inference.md#weight_correction-closure) and [ONNX](onnx.md#weight-correction-provenance)
references.

## Monitoring

Three validation trackers report during training (register under `trackers_config`):

| Tracker | What it checks |
|---|---|
| **Weight-head closure** | Binned $\langle\bar w_k\rangle$ vs $\langle W\rangle$ per class. **This is the pass/fail metric** — the composition is correct exactly when these agree. |
| **Floored-fraction map** | Fraction of events floored at $\varepsilon Z_k$ per class (a large fraction flags a class dominated by the floor). |
| **Composed-posterior reliability** | Weighted empirical class fraction vs predicted $\pi$ — end-to-end calibration. |

Enable them under `trackers_config`; the weight-head trackers bind to the `mean_weight_regression` task, the reliability tracker to the classifier (it reads both heads):

```yaml
trackers:
  weight_head_closure:               # THE pass/fail metric
    kind: weight_head_closure
    task: wreg
    n_classes: 5
    n_bins: 20
    plot: true
  floored_fraction:
    kind: floored_fraction
    task: wreg
    n_classes: 5
    plot: true
  composed_posterior_reliability:
    kind: composed_posterior_reliability
    task: cls
    weight_task: wreg
    n_classes: 5
    plot: true
```

!!! danger "$R^2$ is not a pass/fail gate"
    With perfect closure $R^2 \approx 0$ is *expected* — the residual is the irreducible per-event weight
    variance. Use the weight-head closure tracker, not $R^2$.

## References

- M. Saerens, P. Latinne, C. Decaestecker, *Adjusting the outputs of a classifier to new a priori
  probabilities* (Neural Computation 14, 2002) — the prior-shift result behind the `const_z` limit.
- R. Frederix, S. Frixione, *Merging meets matching in MC@NLO* — the FxFx negative weights that motivate
  avoiding a signed-weighted loss.
