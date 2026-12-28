# `analysis_config`

`analysis_config` is an optional group for the analysis steps after the training. SeeSawML reads its blocks `plot`
and [`cut_scan`](#cut_scan). Other blocks are free for the scripts of the analysis.

## `plot`

[`seesawml plot`](../start/run.md#seesawml-plot) fills histograms of any field and draws them. A field can be an
input column, the output of a processor, or a score of the trained model. The command reads every format that
F9Columnar reads: ROOT files, HDF5 piles, and the other readers of `data.reader`.

### Keys

| Key | Default | Description |
|-----|---------|-------------|
| `inputs` | (required) | The inputs to read, see [Inputs](#inputs). |
| `histograms` | (required) | The observables to fill, see [Histograms](#histograms). |
| `stages` | `null` | The stages to read: a list of `train`, `val` and `test`, of the training split of the checkpoint. The command runs one event loop for each stage. `null` reads all the events. |
| `checkpoints` | `null` | The checkpoints that score the events. One checkpoint is one model. Several checkpoints are the folds of a k-fold training, see [K-fold scoring](#k-fold-scoring). `null` plots the inputs only. |
| `fold_field` | `eventNumber` | The integer field that gives the fold of an event, `fold_field % n_folds`. It can be a field that a processor of the input writes, such as `eventModulo` of `EventModuloProcessor`. |
| `task` | `null` | The classification task to score. `null` takes the task of the training trackers' composition (`trackers_config.composition`, which the checkpoint keeps), else the only classification task. |
| `weight_task` | `null` | The weight head that composes the physical posterior, see [Model fields](#model-fields). `null` takes the one of the trackers' composition. |
| `compile` | `false` | Compile the model with `torch.compile` and the `compile_kwargs` and `recompile_limit` of the training. The model compiles in the server process on its first batch. The folds of a k-fold training share one compiled `forward`, and torch counts its recompiles over all of them, so the limit is that of the training times the number of folds. |
| `precision` | `null` | The precision of the training: `bf16-mixed` or `16-mixed` autocast the model on the server, `null`, `32` or `32-true` run it in float32. The checkpoint does not keep its precision, so set it here. |
| `accelerator`, `devices` | `auto` | The devices of the inference server, with the values of `experiment_config`. |
| `discriminants` | `null` | Extra model fields, see [Discriminants](#discriminants). |
| `weight_field` | `w` | The field that weights each MC fill. `WeightsProcessor` writes `w`, and the piles hold it. A group whose name starts with `data` is filled without weights. |
| `extra_fields` | `[]` | More columns to read. The reader always reads the collate fields, the weight, and the fields of the histograms and regions. Add here the columns that your processors need. |
| `preprocessing_overrides` | `{}` | Loader settings for every input, with the keys of [`preprocessing_overrides`](dataset.md#preprocessing-overrides): `num_workers`, `step_size`, `prefetch_factor`, `multiprocessing_context`. |
| `processors` | `null` | One chain of processors that runs after the scoring, in the format of the `processors` blocks. Use it for observables that no column holds. A processor that runs a model, such as `FakeFactorProcessor` with [neural fake factors](../api/analysis/processors.md), gets it on the inference server of the plot. |
| `regions` | `null` | The selections, see [Regions](#regions). `null` gives one region `all`. |
| `region_histograms` | `null` | Histograms that a region draws differently, for example with the binning of a fit, see [Per-region histograms](#per-region-histograms). |
| `expand` | `null` | Copy the entries whose name holds a placeholder once for each value, see [Copies for each value](#copies-for-each-value). |
| `blind_regions` | `null` | Regions whose data stays hidden, see [Blinding](#blinding). The data events in any of them are not filled in any region. |
| `meta_groups` | `null` | Boolean fields that move events into a group of their own, see [`FakeFactorProcessor`](../api/analysis/processors.md). |
| `combine` | `false` | Also plot the sum of all the inputs, in `combined/`. |
| `combined_com` | `null` | The centre-of-mass label of the `combined/` plots, for example `13+13.6` for Run 2 plus Run 3. Without it they show 13 TeV. |

The plot controls are in [Plot controls](#plot-controls).

### Inputs

An input is a set of files that the command reads in one event loop and plots on its own. With checkpoints, each
input starts as a training source of the checkpoints. It keeps the collate config and the id of that source, so the
model scores the input as that source, with the inputs of its training.

| Key | Default | Description |
|-----|---------|-------------|
| `source` | the only training source | The training source of the checkpoints, whose collate, id, conditioning and scalers score the input. Give it when the model trained on several sources. Only with checkpoints. |
| `data` | the training `data` | A new `data` block. Use it to read other files, for example the ROOT ntuples instead of the training piles. Without checkpoints it is required. |
| `processors` | the training `processors` | A new `processors` block. It must start with `CheckpointProcessor: {name: input}`. Without checkpoints it is required. |
| `collate` | the training `collate` | Only without checkpoints: the modalities to read, for example the jagged lepton fields that the processors need. Without it the reader reads only the fields of the plot. With checkpoints the collate comes from the checkpoint. |
| `title` | the input name | The title of the plots. |
| `com` | `13.0` | The centre-of-mass energy in TeV, for the plot label. |

One checkpoint gives its training split to the inputs. A k-folded checkpoint sets the divisor and the splits of
every `StageSplitProcessor` of an input to its fold, and a `data.folds_path` reads its fold directories. Without
k-folding, the inputs get the `StageSplitProcessor` settings of the training source. So the stage `test` holds the
events that the model did not train on.

Two inputs of one source, for example two trigger channels:

```yaml
inputs:
  SLT_2L:
    source: typeIIseesaw_2L
    data: {reader: root, key: NOSYS/physics, paths: ["${oc.env:ANALYSIS_ML_NTUPLES_DIR}/SLT_Pre_2L/hist/*.Nominal.root"], step_size: 16384, num_workers: 24}
    title: 2L SLT
  DLT_2L:
    source: typeIIseesaw_2L
    data: {reader: root, key: NOSYS/physics, paths: ["${oc.env:ANALYSIS_ML_NTUPLES_DIR}/DLT_Pre_2L/hist/*.Nominal.root"], step_size: 16384, num_workers: 24}
    title: 2L DLT
combine: true
```

Two sources of one model, for example Run 2 and Run 3:

```yaml
inputs:
  run2: {com: 13.0}
  run3: {com: 13.6}
combine: true
```

### Model fields

With `checkpoints`, the command loads the checkpoints and scores every event. The model must know the `source` of
every input.

Each chunk is collated with the collate config that the checkpoint saved for that source, without
augmentations. The model runs on the inference server, on `accelerator` and `devices`, with the autocast of
`precision`.

The fields of the classification task `<task>` (for example `classification`):

| Field | Description |
|-------|-------------|
| `<task>_<class>` | The softmax probability of each class. A binary head gives one logit $z$, and its two classes get $1 - \sigma(z)$ and $\sigma(z)$, as in training. |
| `<task>_<name>` | Each discriminant of `discriminants`. |
| `<task>_corrected_<class>` | With a weight task: the physical posterior $\pi(k \mid x) \propto \bar w_k(x)\, q(k \mid x)$, see below. |
| `<task>_corrected_<name>` | With a weight task: each discriminant of the physical posterior. |

The weight task is a weight head, for example `weight_reg`: `weight_task`, else the one of the trackers'
composition in the checkpoint. The command then composes the classifier and the head with
`WeightRegressionManager`, the same as [`InferenceWrapper`](inference.md#composed-posterior) and the trackers with
`remove_priors`, with the `composition_eps` of the trackers. One forward pass gives both the classifier and the
composition.

### K-fold scoring

A k-fold training (`seesawml train-kfold`) gives one model per fold. The model of fold $k$ did not train on the
events of fold $k$. With one checkpoint per fold in `checkpoints`, the plot loads all the models, and every event
gets the score of the model of its fold. So all the events can be plotted, and no event is scored by a model that trained on it.

```yaml
stages: null
checkpoints:
  - ${oc.env:ANALYSIS_ML_MODELS_DIR}/checkpoints/my_run_fold0/my_run_fold0_epoch=3.ckpt
  - ${oc.env:ANALYSIS_ML_MODELS_DIR}/checkpoints/my_run_fold1/my_run_fold1_epoch=4.ckpt
  # ... one per fold
```

### Discriminants

`discriminants` maps a field name to a discriminant of [Discriminants](discriminants.md). `kind` is the
discriminant type and defaults to the name:

```yaml
discriminants:
  one_vs_rest_log_ratio: {class_name: signal}
  prior_ratio: {kind: prior_corrected_groups_log_ratio, signal_classes: [signal], background_classes: [background]}
```

The `prior_corrected_*` kinds read the class yields that the checkpoint saved for the source. The physical posterior
already holds the class yields, so the `_corrected` output gets no `prior_corrected_*` field. The `prior_free_*` kinds
divide the same yields out of the physical posterior, so only the `_corrected` output gets them, and they need a
weight head.

`prior_free_argmax` gives the regions of the largest score with every class equally likely, one region per class.
The field holds the label index of the class in training, here `ttH_cc` is 0, `ttH_bb` 1 and `ttbar` 2:

```yaml
discriminants:
  prior_free_argmax: {kind: prior_free_argmax, classes: [ttH_cc, ttH_bb, ttbar]}
regions:
  SR_ttH_cc: {classification_corrected_prior_free_argmax: [0, 0]}
  SR_ttH_bb: {classification_corrected_prior_free_argmax: [1, 1]}
  CR_ttbar: {classification_corrected_prior_free_argmax: [2, 2]}
```

### Histograms

Each entry of `histograms` is one observable. The keys are the keys of F9Columnar `PlotConfig`. `var_name` is the
field to fill and defaults to the entry name. The binning is `hist_bins` with `hist_range`, or `hist_edges`, with
`log_hist_bins: true` for log bins. The other keys only change the plot: `xlabel`, `ylabel`, `xscale`, `yscale`,
`xlim`, `ylim`, `underflow`, `overflow`, `mc_only`, `data_only`, `title`. An entry set to `null` is not filled. A
config uses this to remove a histogram that its defaults give, because Hydra merges the `histograms` of the defaults
into it and cannot remove a key otherwise.

```yaml
histograms:
  mll: {hist_bins: 50, hist_range: [0, 1000], xlabel: "$m_{ll}$ [GeV]"}
  classification_signal: {hist_bins: 50, hist_range: [0, 1], xlabel: "p(signal)"}
  jet_pt: {hist_bins: 50, hist_range: [0, 5.0e5], xlabel: "jet $p_T$ [MeV]"}
```

A jagged field, for example `jet_pt`, fills one entry for each object, with the weight of its event. The
histograms keep the events outside the range in their flow bins. `underflow: false` and `overflow: false` add the
flow bins to the first and the last bin of the plot.

### Regions

A region selects events with windows on flat fields. A window works as:

- `[low, high]` keeps `low <= x < high`, and `null` leaves that side open.
- Equal bounds keep one value: `nzbosonslep: [0, 0]` keeps `nzbosonslep == 0`.
- An undefined value fails every window. The ntuples write `-inf` for a quantity with no value, for example the
  same-sign mass of an event with no same-sign pair. Such a value is also not filled into a histogram.

A region is a mapping of windows, and an event is in the region when it is in every window. A region can also be a
list of such mappings, called blocks. Then an event is in the region when it is in one of the blocks. Use a list for
a cut that applies to some events only, for example to the ee events of a 2L region:

```yaml
regions:
  all: {}
  high_mll: {mll: [200, null]}
  DBCR2L:
    - {lep_charge: [2, 2], mllSS1: [200, 300], nelectrons: [0, 2]}
    # ee events also need MET >= 30 GeV
    - {lep_charge: [2, 2], mllSS1: [200, 300], nelectrons: [2, 2], met: [30, null]}
```

Each region gets its own PDF and yields table. A region can cut on any field: a column of the files, a field of
`processors`, or a model field such as `classification_corrected_signal`.

### Blinding

`blind_regions` lists the regions whose data must stay hidden, for example the signal regions. A data event that is
in any of them is dropped before the filling, so it is in no region at all. A region that overlaps a signal region,
such as `all`, still shows data, but without the signal-region events. Blinding only the plots of the signal region
would show these events in the overlapping regions.

The MC, the signals and the meta groups, for example the fake estimate, are filled as before. The data of the blinded
regions is never in `hists.p`, so `--plot-only` cannot show it. A histogram draws data only without `mc_only: true`.

A blinded region is drawn with `mc_only: true`: no data and no data ratio, but the S/B and $Z$ panels of `plot_sb` and
`plot_z`. A region inside a blinded region, for example the `ee` part of a signal region, has no data either. List it
in `blind_regions` too, so that it is drawn in the same way.

```yaml
regions:
  VR2L: {lep_charge: [2, 2], mllSS1: [300, null], pt2lSS1: [200, 300]}
  SR2L: {lep_charge: [2, 2], mllSS1: [300, null], pt2lSS1: [300, null]}
  SR2L_ee: {lep_charge: [2, 2], mllSS1: [300, null], pt2lSS1: [300, null], nelectrons: [2, 2]}
blind_regions: [SR2L, SR2L_ee]
```

### Per-region histograms

`histograms` gives every region the same histograms. `region_histograms` changes a histogram in some regions only,
for example to draw the mass with the binning of the fit in each region:

```yaml
histograms:
  mllSS1: {hist_bins: 40, hist_range: [0.0, 2000.0], xlabel: "Same-sign $m_{ll}$ [GeV]"}
region_histograms:
  SR2L: {mllSS1: {hist_edges: [300, 400, 500, 600, 700, 800, 2200], overflow: true}}
  VR2L: {mllSS1: {hist_edges: [300, 350, 400, 500, 800], overflow: true}}
```

Each entry takes the `PlotConfig` keys of [Histograms](#histograms) and replaces those keys only. `hist_edges`
replaces `hist_bins` and `hist_range`, and the reverse. The binning applies when the histograms are filled, so a new
binning needs a new event loop, not only `--plot-only`. The field of a histogram, `var_name`, is the same in every
region. An entry set to `null` is dropped, as in [Histograms](#histograms).

### Copies for each value

Some entries differ only by one value, for example one discriminant, one histogram and one region for each signal
mass. Write such an entry once, with a placeholder in its name, and list the values in `expand`:

```yaml
expand:
  mass: [500, 600, 700]
discriminants:
  log_ratio_m{mass}:
    kind: groups_log_ratio
    signal_classes: ["signal_{mass}"]
    background_classes: [ttbar, diboson]
histograms:
  classification_corrected_log_ratio_m{mass}: {hist_bins: 45, hist_range: [-20.0, 25.0], xlabel: "$\\ln(s_{{mass}}/b)$"}
```

The plot gets one copy of each entry for each value: `log_ratio_m500`, `log_ratio_m600` and `log_ratio_m700`. A copy
has the value in its name and in everything below it, so the discriminant `log_ratio_m600` reads `signal_600`. The
rule holds for every block of `plot`: the regions, `region_histograms`, `sample_labels`, and the names in a list such
as `blind_regions`. `{{mass}}` in a label keeps the braces of the LaTeX: `s_{{mass}}` becomes `s_{600}`.

A placeholder in a value of an entry whose name does not hold it is an error, because nothing would replace it. A
copy with the name of another entry is an error too. YAML reads `{` inside `[...]` and `{...}` as a new mapping, so
quote a name with a placeholder there: `["signal_{mass}"]`.

### Groups

The groups are the entries of the stacked plots:

- From ROOT files and the other file readers, a group is a sample: the file name up to the first dot. So
  `ttZ.Nominal.root` gives the group `ttZ`, and the same sample in two directories is one group. For other file names
  set `sample_pattern`.
- From piles, a group is a class of the pile metadata, split by `y`. The piles mix all the samples.

A group with no events gets no entry. A group whose name starts with `data` is drawn as data. A meta group of
`meta_groups` collects events of all the samples, see [`FakeFactorProcessor`](../api/analysis/processors.md).

### Plot controls

| Key | Default | Description |
|-----|---------|-------------|
| `sample_pattern` | `null` | A regular expression with one group, the sample in the file name. For example `'\.(\w+)\.root$'` gives `ttZ` for `user.name.v1.ttZ.root`. `null` takes the file name up to the first dot. |
| `sample_datasets` | `null` | Merge groups into one entry: `{entry: [group, ...]}`. Only the listed groups are drawn. An entry sums the groups of it that an input has, so a group that one input lacks, such as a sample of only one run, does not hide the entry. `null` draws each group as its own entry. For piles, keep `null` or list the class names. |
| `plot_signals` | `null` | The groups that are drawn as signals, for example `signal_500`. A signal group is drawn on its own and not in its `sample_datasets` entry. |
| `histogram_signals` | `null` | The signals of the pages of one histogram, in place of `plot_signals`: `{histogram: [signal, ...]}`. Use it when each signal has its own score, for example `classification_corrected_log_ratio_m{mass}: ["signal_{mass}"]` with [Copies for each value](#copies-for-each-value). A page shows no signal of other pages, so a signal is never stacked with the backgrounds. An entry set to `null` is dropped, as in [Histograms](#histograms). |
| `sample_labels` | `null` | The legend name of an entry: `{entry: name}`, for the `sample_datasets` entries, the signals and `data`. Matplotlib math text works, for example `"$t\bar{t}$"`. An entry without a name gets the one of F9Columnar `switch_on_label`. |
| `sample_colors` | `null` | The colour of an entry: `{entry: colour}`, any Matplotlib colour such as `"#56B4E9"`, or a colour name of F9Columnar `get_color`. The names `AtlasCvdVermilion`, `AtlasCvdSkyBlue`, `AtlasCvdOrange`, `AtlasCvdYellow`, `AtlasCvdBluishGreen`, `AtlasCvdReddishPurple` and `AtlasCvdBlue` are the colours that ATLAS recommends so that readers with colour vision deficiency can tell the entries apart (the Okabe-Ito palette). Give vermilion to the signal. `AtlasCvdGray`, `AtlasCvdPurple`, `AtlasCvdRed`, `AtlasCvdBrown` and `AtlasCvdPink` are extra colours for an eighth to a twelfth entry. Colour-blind readers can confuse `AtlasCvdRed` with `AtlasCvdBrown` and with vermilion, so do not put them on neighbouring entries. An entry without a colour gets the one of `switch_on_label`, or a colour of the cycle, which can change from page to page because the stack is sorted by yield. |
| `per_signal_plots` | `false` | Also draw one PDF for each signal, with only that signal. With one signal there is no such PDF, because it would be a copy of the PDF of the region. |
| `plot_sb` | `false` | Add the signal over background panel. |
| `plot_z` | `false` | Add the Asimov significance panel. |
| `z_mode` | `per_bin` | `per_bin` shows the local $Z$ of each bin. `integrated` shows the cumulative $Z$. |
| `apply_z_scale` | `true` | With k-folding, scale $Z$ to the events of all the folds. A stage that holds $m$ of $n$ folds shows $Z \sqrt{n/m}$, because $Z$ grows with the square root of the number of events. |
| `neff_threshold` | `null` | Merge bins until each bin of the summed background has $N_\text{eff} = (\sum w)^2 / \sum w^2$ above this number. |
| `sb_threshold` | `null` | Merge bins until each bin has a signal plus background yield above this number. |
| `draw_workers` | `1` | The number of processes that draw the PDFs. `-1` starts a process per CPU core. `1` draws them in the main process, with a bar for the pages of each PDF. |

### Outputs

The output directory is `<ANALYSIS_ML_RESULTS_DIR>/plots/<run_name>/<stage>/<input>/`, with `all` for the stage
when `stages: null`, and `combined` for the input name of the sum. It holds:

- `<region>.pdf`, one page for each histogram, and `<region>_yields.txt`.
- `<region>_<signal>.pdf` and its yields table, with `per_signal_plots` and two or more signals.
- `hists.p`, the histograms `{group: {region: {"nominal": {observable: Hist}}}}`.
- `graph.pdf`, the processors graph.

A histogram without entries in the shown samples gets no page, and a region without entries gets no PDF and no
yields table. The log names each of them.

`seesawml plot --plot-only --run-name <name>` reads the `hists.p` files of that run and draws the plots again. It
does not run the event loops, so a change of the plot controls or of the labels takes seconds.

## `cut_scan`

[`seesawml cut-scan`](../start/run.md#seesawml-cut-scan) finds the score cut of the signal region of each signal
mass. The signal region keeps the events at or above the cut, and the validation region keeps the events below it.

The command reads the `hists.p` of a [`seesawml plot`](#plot) run, so the model scores every event once and the scan
takes seconds. Give it the same config and `--run-name` as the plot.

### How the scan works

The cut is the highest edge of the score histogram that keeps `signal_fraction` of the signal of the mass in the
region, 95 % by default. The scan reads only the signal, so a single background event of large weight cannot move the
cut. The fit bins the signal region afterwards, so a looser cut only adds low-score bins with little signal.

Every cut is an edge of the score histogram, so give the scanned regions a fine binning with
[Per-region histograms](#per-region-histograms).

### Keys

| Key | Default | Description |
|-----|---------|-------------|
| `observable` | (required) | The score histogram of the plot. With `{mass}` each mass reads its own score, for example `classification_corrected_log_ratio_m{mass}`. |
| `regions` | (required) | The regions to scan: `{column: region}`. Each region has one block, for example one channel. |
| `masses` | (required) | The signal masses. |
| `signal` | (required) | The plot entry of each mass, with `{mass}`, for example `signal_{mass}`. |
| `inputs` | (required) | The scans to make: `{name: [plot input, ...]}`. Each scan sums the histograms of its plot inputs, for example `{Run2: [DLT_2L_Run2, SLT_2L_Run2]}`. |
| `signal_fraction` | `0.95` | The fraction of the signal of a mass that the signal region keeps. |

!!! example "The cut of each mass in two channels, each mass with its own score"
    ```yaml
    plot:
      expand:
        mass: [500, 600]
      discriminants:
        log_ratio_m{mass}:
          kind: groups_log_ratio
          signal_classes: ["signal_{mass}"]
          background_classes: [diboson, ttbar]
      histograms:
        classification_corrected_log_ratio_m{mass}: {hist_bins: 45, hist_range: [-20.0, 25.0]}
      regions:
        ML_SR2L_ee: {nelectrons: [2, 2]}
        ML_SR2L_mm: {nmuons: [2, 2]}
      # bins of 0.25 for the scan
      region_histograms:
        ML_SR2L_ee: {"classification_corrected_log_ratio_m{mass}": &fine {hist_bins: 180, hist_range: [-20.0, 25.0]}}
        ML_SR2L_mm: {"classification_corrected_log_ratio_m{mass}": *fine}

    cut_scan:
      observable: classification_corrected_log_ratio_m{mass}
      regions: {ee: ML_SR2L_ee, mm: ML_SR2L_mm}
      masses: ${analysis_config.plot.expand.mass}
      signal: signal_{mass}
      inputs: {Run2: [DLT_2L_Run2, SLT_2L_Run2]}
    ```

    The scan of the mass 600 reads `classification_corrected_log_ratio_m600`.

### Outputs

Each scan of `inputs` writes its cuts to `<ANALYSIS_ML_RESULTS_DIR>/plots/<run_name>/<stage>/cut_scan_<name>.json`
and to the log. The file has a line for each mass, `{mass: {region: cut}}`, and `null` for a mass without signal in
the region:

```json
{
  "500": {"ee": 5.25, "mm": 4.0}
}
```
