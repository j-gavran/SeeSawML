# ML Discriminants

Discriminator variables computed from classifier outputs for signal-vs-background separation and model evaluation.
Supports both binary ($C = 2$, sigmoid) and multiclass ($C > 2$, softmax) classifiers.

---

## Notation

All probabilities are clamped to $[\varepsilon,\; 1 - \varepsilon]$ with $\varepsilon = 10^{-12}$.

| Symbol | Definition |
|:------:|:-----------|
| $z$ | Raw model logit(s) |
| $p$ | Binary sigmoid probability: $p = \sigma(z) = (1 + e^{-z})^{-1}$ |
| $p_k$ | Multiclass softmax probability: $p_k = e^{z_k} / \sum_{j} e^{z_j}$ |
| $S$, $B$ | Index sets for signal / background classes |
| $p_S$ | Summed signal probability: $p_S = \sum_{k \in S} p_k$ |
| $p_B$ | Summed background probability: $p_B = \sum_{k \in B} p_k$ |
| $w_i$ | MC event weight sum for class $i$: $w_i = \sum_{\text{events}\,\in\,i} w$ |
| $\pi_i$ | Physics prior for class $i$: $\pi_i = w_i / \sum_j w_j$ |

---

## Configuration

Discriminants are set in [`analysis_config.plot.discriminants`](analysis.md#discriminants) and computed during `seesawml plot`.
The key of an entry is the name of the field, and `kind` is the
discriminant type. `kind` defaults to the key. A histogram of `analysis_config.plot.histograms` then plots the field
`<task>_<name>`.

```yaml
discriminants:
  # no class names needed
  entropy: {}

  # two entries of one kind need their own names
  signal_vs_top: {kind: conditional_signal_probability, signal_classes: [ttH_cc], background_classes: [ttbar_bb_HF1b1B]}

histograms:
  classification_entropy: {hist_bins: 50, hist_range: [0, 2], xlabel: Entropy}
  classification_signal_vs_top: {hist_bins: 50, hist_range: [0, 1], xlabel: "Conditional signal probability"}
```

`MLScoreProcessor` reads a binary head as the two classes $[0, z]$, the form of the training. Their softmax is
$[1 - \sigma(z), \sigma(z)]$, so the multiclass discriminants below work for a binary head too, and the binary
kinds are not used by the plot.

**Discriminant kwargs**

| Kwarg | Type | Used by | Description |
|:------|:-----|:--------|:------------|
| `class_name` | `str` | one-vs-rest | Single target class name |
| `signal_classes` | `list[str]` | group, prior-corrected, conditional | Classes treated as signal |
| `background_classes` | `list[str]` | group, prior-corrected, conditional | Classes treated as background (auto-filled as complement of `signal_classes` when omitted) |
| `classes` | `list[str]` | largest score | Classes compared, the field is the label index of the winning class |

!!! Note "Note on Class Names"
    Class names must match training classes defined in the dataset config `classes` list, not plotting sample/dataset names.

---

## Binary Discriminants

For binary classifiers with sigmoid output $p = \sigma(z)$.

**`binary_logits`**

Raw logit, no activation applied.

$$D = z$$

**`binary_probability`**

Sigmoid probability.

$$D = p$$

**`binary_density_ratio`**

Signal-to-background density ratio (likelihood ratio proxy).

$$D = \frac{p}{1 - p}$$

**`binary_log_density_ratio`**

Log density ratio. Equivalent to the logit when no prior correction is applied.

$$D = \log\!\left(\frac{p}{1 - p}\right)$$

**`prior_corrected_binary_density_ratio`**

Physics-prior-corrected density ratio. Training with balanced class weights makes the
training prior uniform, so the only correction needed is the true physics prior ratio.

- **Kwargs:** `signal_classes`, `background_classes`

$$
D = \frac{p}{1 - p} \;\times\; \frac{w_\mathrm{sig}}{w_\mathrm{bkg}}
$$

where $w_\mathrm{sig} = \sum_{i \in S} w_i$ and $w_\mathrm{bkg} = \sum_{j \in B} w_j$.

**`prior_corrected_binary_log_density_ratio`**

Log of the prior-corrected density ratio. Equivalent to shifting the raw logit by a constant physics-prior offset.

- **Kwargs:** `signal_classes`, `background_classes`

$$
D = \log\!\left(\frac{p}{1 - p}\right) + \log\!\left(\frac{w_\mathrm{sig}}{w_\mathrm{bkg}}\right)
$$

**`bernoulli_entropy`**

Bernoulli predictive entropy. Maximised at $p = 0.5$ (maximum uncertainty).

$$H = -\,p\log p \;-\; (1-p)\log(1-p)$$

---

## Multiclass Discriminants - Single Class

For multiclass classifiers with softmax output $p_k$.

**`one_vs_rest_ratio`**

Odds of class $i$ against all other classes.

- **Kwargs:** `class_name`

$$D = \frac{p_i}{1 - p_i}$$

**`one_vs_rest_log_ratio`**

Log odds of class $i$ against all other classes.

- **Kwargs:** `class_name`

$$D = \log\!\left(\frac{p_i}{1 - p_i}\right)$$

---

## Multiclass Discriminants - Class Groups

**`group_vs_rest_ratio`**

Signal group odds against all remaining classes.

- **Kwargs:** `signal_classes`

$$D = \frac{p_S}{1 - p_S}$$

**`group_vs_rest_log_ratio`**

Log of `group_vs_rest_ratio`.

- **Kwargs:** `signal_classes`

$$D = \log\!\left(\frac{p_S}{1 - p_S}\right)$$

**`groups_ratio`**

Signal-to-background group odds, using only the specified subsets.

- **Kwargs:** `signal_classes`, `background_classes`

$$D = \frac{p_S}{p_B}$$

**`groups_log_ratio`**

Log of `groups_ratio`.

- **Kwargs:** `signal_classes`, `background_classes`

$$D = \log\!\left(\frac{p_S}{p_B}\right)$$

**`prior_corrected_groups_ratio`**

Physics-prior-weighted group ratio. Each class probability is scaled by
its MC event weight sum before summing over the group:

- **Kwargs:** `signal_classes`, `background_classes`

$$
D = \frac{\displaystyle\sum_{i \in S} w_i \, p_i}
         {\displaystyle\sum_{j \in B} w_j \, p_j}
$$

**`prior_corrected_groups_log_ratio`**

Log of `prior_corrected_groups_ratio`.

- **Kwargs:** `signal_classes`, `background_classes`

$$
D = \log\!\left(
  \frac{\displaystyle\sum_{i \in S} w_i \, p_i}
       {\displaystyle\sum_{j \in B} w_j \, p_j}
\right)
$$

**`conditional_signal_probability`**

Signal purity within the selected signal + background subset. Useful when only a subset of classes is relevant for the analysis region.

- **Kwargs:** `signal_classes`, `background_classes`

$$D = \frac{p_S}{p_S + p_B}$$

---

## Multiclass Discriminants - Largest Score

These give the label index of one class per event, for regions that hold the events in which a class has the
largest score. A region of the plot selects one class with equal bounds, `{classification_corrected_prior_free_argmax: [i, i]}`.

**`argmax`**

The most probable class of `classes`.

- **Kwargs:** `classes`

$$D = \arg\max_{k \in C} \; p_k$$

**`prior_free_argmax`**

The largest probability per unit of yield, with $w_k$ the MC event weight sum of class $k$ in training. The
physical posterior of a weight head is $p_k \propto w_k f_k(x)$, with $f_k$ the weighted density of class $k$, so
this is the class of the largest $f_k(x)$: every class is equally likely before the event is seen. `argmax` of the
same output keeps the yields, so the classes with large yields take most of the events.

- **Kwargs:** `classes`

$$D = \arg\max_{k \in C} \; \frac{p_k}{w_k}$$

The plot computes it only on the `<task>_corrected` output, the scores corrected by the weight head. The classifier
alone holds no yields to divide out, and a model without a weight head stops the plot with an error.

**`event_counts_argmax`**

The largest probability per unit of mean MC event weight, with $Z_k = \mathbb{E}[W \mid k]$ the mean MC event weight
of class $k$ in the source, the `z_per_class` of the weight head. The yield of a class is $w_k = N_k Z_k$, with $N_k$
its number of MC events, so this weights every class by its number of MC events instead of its yield. It sits between
`argmax` (every class weighted by its yield) and `prior_free_argmax` (every class equally likely), and it shows how
the region choice would look with the class balance of the MC samples.

- **Kwargs:** `classes`

$$D = \arg\max_{k \in C} \; \frac{p_k}{Z_k}$$

Like `prior_free_argmax`, the plot computes it only on the `<task>_corrected` output, and it needs a mean weight head
(`mean_weight_regression`), whose $Z_k$ the plot reads from the checkpoint. An MDN head (`mdn_weight_regression`)
keeps the median $|W|$ of each class instead of the mean, so it stops the plot with an error.

---

## Multiclass Discriminants - Summary Statistics

**`top1_probability`**

Maximum class probability (confidence of the top prediction).

$$D = \max_k \; p_k$$

**`margin_top2`**

Margin between the two highest class probabilities. Large margin indicates a confident, unambiguous classification.

$$D = p_{(1)} - p_{(2)}$$

**`entropy`**

Predictive entropy over all classes. Minimised when the model is confident in one class.

$$H = -\sum_k p_k \log p_k$$
