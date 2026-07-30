# How to work on SeeSawML

**Core principles:**

These principles take priority over every rule below.

1. Prefer simple, explicit, human-readable code.
2. Match the existing codebase. Do not rewrite unrelated code to fit your own style.
3. Change only what is needed.
4. If multiple reasonable interpretations exist, ask. Otherwise state your assumptions and continue.
5. Verify every change before presenting it.

When a specific rule below conflicts with these principles, follow the principles.

## What this is

A PyTorch Lightning toolkit for HEP analyses, vendored as a submodule of an analysis repo
(`modules/SeeSawML`) and driven end to end from YAML: ROOT or HDF5 in, trained checkpoint and ONNX
graph out. Multi-source (run periods, analysis channels), multi-modal (jets, leptons, event-level
features), multi-task (classification plus auxiliary heads).

## Setup and running

Before doing anything, ask the user for the setup script of the analysis repo that vendors
SeeSawML. It is a `.sh` file that exports the `ANALYSIS_ML_*` variables and ends by sourcing
`seesawml/utils/setup/setup.sh`, which syncs and activates the venv with `uv`. Source it at the
start of your work so your environment matches the user's. `config.sh` in the project root is the
template such a script is copied from.

The **basic** workflow is:

```bash
source /path/to/analysis/setup.sh   # exports ANALYSIS_ML_*, creates or activates the venv
seesawml info                       # registered backbones, tasks, trackers, processors, plugins
seesawml convert                    # ROOT to HDF5 piles, skip when loading ROOT directly
seesawml prepare                    # scale, then weights, then quantiles
seesawml train                      # checkpoints to ANALYSIS_ML_MODELS_DIR
seesawml onnx-export                # .onnx plus a metadata json
seesawml closure                    # inference over ROOT files, discriminant plots
```

Required variables: `ANALYSIS_ML_OUTPUT_DIR`, `ANALYSIS_ML_CONFIG_DIR` (this is where the
YAML configs are stored!), `ANALYSIS_ML_RESULTS_DIR`, `ANALYSIS_ML_MODELS_DIR`, `ANALYSIS_ML_LOGS_DIR`.
Usually also set: `ANALYSIS_ML_VENV_PATH` (keeps the venv out of the shared submodule),
`ANALYSIS_ML_DATA_DIR` (HDF5 piles), and `ANALYSIS_ML_NTUPLES_DIR` (base for relative ROOT paths).
The full table is in `docs/start/environment.md`, the per-command flags in `docs/start/run.md`.

`--config-name <stem>` is a global flag and goes before the command name, Hydra overrides go after
it: `key=value` overrides, `+key=value` adds, `~key` removes. Debugging without data:
`seesawml yaml-config --save-path /tmp/resolved.yaml` resolves the whole tree and catches a missing
group or a bad interpolation, `seesawml info` shows what actually registered. Datasets, source
processors and collation come from F9Columnar, not from here. `ANALYSIS_COLUMNAR_DEV` points the
venv at a local clone when both are being developed together.

`pyproject.toml` carries the machine-checkable rules: `ruff`, `mypy` and `pytest` are configured
there, and the `ignore` list marks defaults we deliberately disagree with. Read it first. This file
is the half a linter cannot check.

## Working contract

**The goal everywhere: simple, explicit, human-readable code.** If a comment is needed to make a
line readable, rewrite the line.

- **One component at a time.** Nothing speculative: no future components "for convenience", no
  config nobody asked for, no helper with one caller.
- **Ask instead of assuming.** If multiple interpretations exist, present them and name exactly
  what is unclear - do not pick one silently. If a simpler approach exists than the one asked for,
  say so, push back when warranted. A wrong guess costs more than a question.
- Before code: what it is, where it fits, what the reference implementation does, what is
  ambiguous. After code: walk through it, justify decisions, say what was left out. Then stop.
- For multi-step work, state a short plan with a verification per step, then loop until every
  check passes. Strong "done" criteria let you work independently, "make it work" does not.
- **Never commit or push.** Ask, and let the author do it.

### Surgical changes

- Every changed line traces to the request. Do not "improve" adjacent code, comments or
  formatting along the way, match the surrounding style even where you would write it differently.
- Remove the imports, variables and functions that *your* change orphaned. Pre-existing dead code:
  mention it, do not delete it.

## Code shape

### Before changing code

- Read the surrounding module first.
- Follow existing patterns unless they conflict with this document.
- Extend existing code instead of introducing parallel implementations.
- If a change is large enough to require a design review, break it into smaller pieces that can be
  reviewed independently.
- Prefer base classes and multiple files over a single file with many classes.
- **Never secrifice performance for readability.** If a change makes the code slower, it must be justified and
  benchmarked. The goal is to make the code readable and maintainable without sacrificing performance!

### Code style

- **Explicit `for` loops over comprehensions whenever logic is involved.** A trivial single-clause
  comprehension (`[x.name for x in items]`) is fine. Anything with arithmetic, nesting or
  conditions becomes a loop a reader can step through:

  ```python
  out = []
  for index, (first, second) in enumerate(layout.ratios):
      ratio = logits[..., index].exp() * mean_weight[..., first] / (mean_weight[..., second] + eps)
      out.append(ratio)
  ```

- No clever one-liners: no `einsum` where the formula can be written out, no
  `next(iter(x.values()))` where a named lookup will do.
- Short explicit code beats long explained code.
- Add an abstraction only when it removes complexity that already exists. A base class with one
  subclass is indirection, not abstraction.
- No dead code, no unused parameters, no "might need it later".
- The same rules apply to configs: explicit, readable, nothing unused, short comments that explain
  why, not what.
- Every YAML key becomes an `__init__` keyword argument with an explicit cast: `int(channels)`,
  `float(band)`, `str(modality)`, `bool(floor)`. No implicit coercion.
- Validate in `__init__`, where the value is read, not at first use.

### Docstrings

- Use Numpy style docstrings, not Google style. `numpydoc` is the reference.
- One or two lines, imperative mood, single backticks only. Say what comes back, for
  tensors, the shape.
- Longer docstrings only for a class whose *purpose* needs explaining: why it exists and what it
  is not.
- A `Parameters` block only for arguments that genuinely need it (masks, conventions, shapes).
  Never restate the signature.
- No module docstring unless it says something no class in the file owns.
- Avoid semicolons. A period is a full stop, a semicolon is a pause. If you need one, split the
  sentence.
- Avoid em dashes. They are a pause, not a connector. If you need one, split the sentence.
- **Prefer explaining what you did in short comments above/next to the line, rather than in a long docstring.**

### Modules and imports

- **`__init__.py` stays empty.** No re-exports, import full paths.
- Use `from __future__ import annotations` only when the file actually needs it, for a forward
  reference in an annotation. Never as boilerplate in every file.
- One module, one job: losses in `training/losses.py`, optimizers in `training/optimizers.py`.
  If a file needs "and" to describe it, split it.

### Errors and logging

- `logging.info` directly - no module-level logger. Use f-strings, in log calls.
- Error messages name the thing, give both values, and say the fix. Never a bare
  `"channel mismatch"`:

  ```python
  raise ValueError(
      f"{name}: backbone has {model.channels} bootstrap channels but the tracker was built "
      f"for {self.channels}. Point them at the same value in the config."
  )
  ```

- Raise rather than return `None`.
- No error handling for scenarios that cannot happen, avoid `try`/`except` unless it is genuinely
  necessary, and never a broad `except` - the one exception is around plotting, because a plot
  glitch must never kill a training run, and even there it logs a warning.
- Do not use `assert` (unless in tests) for runtime checks. Use `if` and raise an exception with a clear message.

### Typing

- Every function MUST be annotated (the code is checked by `mypy`).

### Tests

- Turn the task into a check before coding. A bug fix starts with a test that reproduces it,
  "add validation" means writing tests for the invalid inputs and making them pass.
- `pytest` in `tests/`, one directory per area (`attention/`, `models/`, `tasks/`, `training/`,
  `inference/`, `dataset/`). `tests/conftest.py` sets the `ANALYSIS_ML_*` variables itself, so an
  active venv is all a local run needs. CI sources `tests/test_config.sh`.
- Test the edges that bite: one source vs many, a modality with no objects, a batch of one, padded
  vs varlen layout, zero and negative weights.
- CI runs one job per test file (`.gitlab/.ci-test.yaml`). A new test file has to be added to that
  matrix or it never runs.

## Docs

- Every module is pulled into a page under `docs/api/<area>/` by a `::: seesawml.<module>` block,
  several modules to a page where they share an area. A new module means adding that block, plus a
  `zensical.toml` nav entry when the page itself is new.
- New YAML keys are documented in `docs/config/<group>.md`, new commands and flags in
  `docs/start/run.md`. Neither is done until its table row exists.
- Always document the *why* of a change, not just the *what*. A new config key or command is not
  enough on its own: say why it exists, what it does, and what the user should do with it.
- Write for a non-expert: simple, explicit, human-readable language. Avoid jargon, acronyms, and
  technical terms that are not widely understood, and provide examples when a concept needs them.

## Before presenting anything

- `ruff check`, `ruff format`, `mypy`, and the relevant `pytest` all pass - all four, every time.
- Then reread the diff as a stranger would: any comment over two lines? Any docstring restating a
  signature? Any comprehension a loop would read better as? Could 200 lines have been 50? Does every
  changed line trace to the request?

## Merge request (MR) requirements and gitlab workflow

- Commit often - do not wait until the end to push a large change. Each commit should be a self-contained
  unit of work that can be reviewed independently.
- MR title format: brief description
- Keep diffs small and focused
- Tests **required** for new features
- Description in the MR: why was it needed, what it is, where it fits, what the implementation does, what is
  ambiguous. Keep it short and informative, not a long essay. The reviewer should be able to read it and
  understand the change without having to read the code itself.
